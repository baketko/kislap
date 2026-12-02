"""The P7 gate: "read these files, fix the failing test, explain the change".

This is the end-to-end contract from ``docs/MASTER_LOOP.md``. It is written
with a scripted model so it runs on the phone with no weights, but nothing
else is faked:

* the files are real files on disk,
* the failing test is a real ``unittest`` process inside the sandbox,
* the fix is a real edit made through the ``write_file`` tool,
* the proof is a real second test run, registered with the verifier,
* the explanation is checked by Verified Mode against that run.

The scripted model reacts to what it is shown (it reads the tool results), so
this also proves the loop feeds results back rather than replaying a script.
Every step lands in ``result.loop.trace``, which is what makes the run
replayable.
"""
import json
import os
import shutil
import tempfile
import unittest

from kislap.core.session import Session, SessionConfig
from kislap.core.tools import TOOL_CALL_CLOSE, TOOL_CALL_OPEN
from kislap.core.verify import Verifier
from kislap.core.workspace import workspace_tools

BROKEN = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
TEST = ("import unittest\n"
        "from mathutil import add\n\n"
        "class TestAdd(unittest.TestCase):\n"
        "    def test_adds(self):\n"
        "        self.assertEqual(add(2, 3), 5)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n")

TEST_COMMAND = "python3 -m unittest test_mathutil"


def call(tool, **args):
    return (TOOL_CALL_OPEN + "\n"
            + json.dumps({"tool": tool, "args": args}) + "\n"
            + TOOL_CALL_CLOSE)


class ReactingModel:
    """A model that decides its next move from the transcript it is shown."""

    def __init__(self):
        self.steps = []
        self._read = False
        self._saw_red = False
        self._wrote = False
        self._saw_green = False

    def tool_output(self, messages):
        for message in reversed(messages):
            if message.get("role") == "tool":
                return message.get("content", "")
        return ""

    def __call__(self, messages):
        last = self.tool_output(messages)
        if not self.steps:
            self.steps.append("list_dir")
            return call("list_dir", path=".")
        if not self._read:
            self._read = True
            self.steps.append("read_file")
            return call("read_file", path="mathutil.py")
        if "a - b" in last and not self._saw_red:
            self.steps.append("run_red")
            return call("run_command", command=TEST_COMMAND)
        if "FAILED" in last or "AssertionError" in last:
            self._saw_red = True
        if self._saw_red and not self._wrote:
            self._wrote = True
            self.steps.append("write_file")
            return call("write_file", path="mathutil.py", content=FIXED)
        if self._wrote and not self._saw_green:
            if "exit=0" in last:
                self._saw_green = True
            else:
                self.steps.append("run_green")
                return call("run_command", command=TEST_COMMAND)
        self.steps.append("answer")
        # Verified Mode requires the claim to name its evidence: the file it
        # changed, and the run that proves the change.
        return ("I changed mathutil.py from subtraction to addition. "
                "The suite passes [unittest test_mathutil].")


class GateCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        for name, text in (("mathutil.py", BROKEN), ("test_mathutil.py", TEST)):
            with open(os.path.join(self.root, name), "w", encoding="utf-8") as fh:
                fh.write(text)
        self.verifier = Verifier()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)


class TestP7Gate(GateCase):
    def run_gate(self):
        model = ReactingModel()
        tools = workspace_tools(self.root, write=True, run=True,
                                verifier=self.verifier)
        session = Session(model, tools=tools, verifier=self.verifier,
                          config=SessionConfig(verified=True))
        return model, session.run("the test in test_mathutil.py fails; fix it")

    def test_the_whole_task_completes(self):
        model, result = self.run_gate()
        self.assertEqual(result.loop.stop_reason, "answer")
        self.assertEqual(
            model.steps,
            ["list_dir", "read_file", "run_red", "write_file", "run_green", "answer"],
        )

    def test_the_file_is_actually_fixed_on_disk(self):
        self.run_gate()
        with open(os.path.join(self.root, "mathutil.py"), encoding="utf-8") as fh:
            self.assertEqual(fh.read(), FIXED)

    def test_the_red_run_and_the_green_run_are_both_in_the_trace(self):
        _, result = self.run_gate()
        runs = [r for r in result.loop.tool_results if r.tool == "run_command"]
        self.assertEqual(len(runs), 2)
        self.assertIn("FAILED", runs[0].content)
        self.assertIn("exit=1", runs[0].content)
        self.assertIn("OK", runs[1].content)
        self.assertIn("exit=0", runs[1].content)

    def test_verified_mode_accepts_the_explanation(self):
        _, result = self.run_gate()
        self.assertTrue(result.ok, result.problems())
        self.assertTrue(result.verified, result.problems())
        self.assertEqual(result.repairs, [])  # no repair was needed

    def test_the_check_came_from_the_real_run(self):
        self.run_gate()
        self.assertEqual(self.verifier.checks.get("unittest test_mathutil"), True)

    def test_a_claim_without_the_run_is_flagged(self):
        verifier = Verifier()
        tools = workspace_tools(self.root, write=True, run=True, verifier=verifier)
        session = Session(lambda m: "The tests pass.", tools=tools,
                          verifier=verifier, config=SessionConfig(
                              verified=True, max_repairs=0))
        result = session.run("do it")
        self.assertFalse(result.ok)
        self.assertIn("evidence", result.problems()[0].lower())

    def test_a_claim_citing_a_failed_run_is_flagged(self):
        # Run the red suite first, so the check exists and is False.
        verifier = Verifier()
        tools = workspace_tools(self.root, write=True, run=True, verifier=verifier)
        from kislap.core.tools import ToolCall
        tools.dispatch(ToolCall(id="t", tool="run_command",
                                args={"command": TEST_COMMAND}))
        self.assertFalse(verifier.checks["unittest test_mathutil"])
        session = Session(
            lambda m: "The suite passes [unittest test_mathutil].",
            tools=tools, verifier=verifier,
            config=SessionConfig(verified=True, max_repairs=0))
        result = session.run("did it pass?")
        self.assertFalse(result.ok)
        self.assertIn("failed", result.problems()[0])

    def test_the_run_is_replayable(self):
        _, result = self.run_gate()
        trace = json.loads(json.dumps(result.to_json()))
        kinds = [entry["kind"] for entry in trace["loop"]["trace"]]
        self.assertIn("model", kinds)
        self.assertIn("tool", kinds)
        self.assertGreaterEqual(kinds.count("tool"), 5)
        # Every tool result is in the trace, with its name and verdict.
        traced = [e for e in trace["loop"]["trace"] if e["kind"] == "tool"]
        self.assertTrue(all("call" in e and "result" in e for e in traced))
        self.assertEqual(
            [e["call"]["tool"] for e in traced],
            ["list_dir", "read_file", "run_command", "write_file", "run_command"],
        )

    def test_compaction_does_not_lose_the_task(self):
        from kislap.core.compaction import Compactor
        model = ReactingModel()
        compactor = Compactor(os.path.join(self.root, ".state.json"), keep_last=2)
        tools = workspace_tools(self.root, write=True, run=True,
                                verifier=self.verifier)
        session = Session(model, tools=tools, verifier=self.verifier,
                          compactor=compactor,
                          config=SessionConfig(verified=True,
                                               compact_threshold_chars=50))
        history = [{"role": "user", "content": "Goal: fix the failing test. " + "x" * 200},
                   {"role": "assistant", "content": "Decision: read mathutil.py. " + "y" * 200}]
        result = session.run("fix it", history=history)
        self.assertTrue(result.compacted)
        self.assertTrue(result.verified, result.problems())


if __name__ == "__main__":
    unittest.main()
