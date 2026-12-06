"""The recovery task: stale edit → read → retry → verify.

This is the behaviour the blueprint singled out as where 1B–3B models fail,
so it is pinned as a test rather than assumed: the first edit must be refused
as stale, the model must read, and the retry must use the text the file
actually contains. The verifier's passed check is the proof.
"""
import json
import tempfile
import unittest

from kislap.core.verify import Verifier
from kislap.train.sft_examples import validate
from kislap.train.trace_factory import TASKS, run_task, scripted_model


def _call(tool, args, call_id):
    return ("<|tool_call|>\n"
            + json.dumps({"tool": tool, "args": args, "id": call_id})
            + "\n</|tool_call|>")


def _recovery_script():
    """The scripted model that recovers, turn by turn."""
    # A stale search: the model "remembers" a FIXME comment the file does not
    # carry. Absent from the file, so it is a *read* error -- the case the
    # blueprint names as where small models guess harder instead of reading.
    stale = json.dumps([["    return a - b  # FIXME", "    return a + b"]])
    # The same edit with the comment the file actually has.
    real = json.dumps([["    return a - b  # BUG: should add", "    return a + b"]])
    return [
        "<|think|>The bug is the minus sign.</|think|>"
        + _call("apply_patch", {"path": "mathutil.py", "edits": stale}, "e1"),
        "<|think|>Refused -- stale. Read the exact line.</|think|>"
        + _call("read_file", {"path": "mathutil.py", "limit": 5}, "r1"),
        "<|think|>There is a trailing comment. Retry with the real text.</|think|>"
        + _call("apply_patch", {"path": "mathutil.py", "edits": real}, "e2"),
        "<|think|>Prove it.</|think|>"
        + _call("run_command", {"command": "python3 -m unittest test_mathutil"}, "t1"),
        "<|think|>Green after one recovery loop.</|think|>"
        "add() subtracted; the file carried a trailing comment my first search "
        "missed, so I re-read and retried. The suite passes.",
    ]


class TestRecoveryTask(unittest.TestCase):
    def _run(self):
        with tempfile.TemporaryDirectory() as tmp:
            verifier = Verifier()
            trajectory = run_task(
                TASKS["recovery"](tmp), scripted_model(_recovery_script()),
                teacher="google/gemma-3-27b-it", example_id="recovery-0001",
                root=tmp, verifier=verifier)
            return trajectory, verifier

    def test_the_first_edit_is_refused_as_stale(self):
        trajectory, _verifier = self._run()
        results = trajectory["loop"]["tool_results"]
        # The first apply_patch must be the refused one: that is what forces
        # the recovery loop rather than letting the model guess its way.
        first = next(r for r in results if r["tool"] == "apply_patch")
        self.assertFalse(first["ok"])
        self.assertIn("no match", first["error"])
        self.assertIn("read it again", first["error"])

    def test_the_retry_uses_the_real_text_and_succeeds(self):
        trajectory, _verifier = self._run()
        results = [r for r in trajectory["loop"]["tool_results"]
                   if r["tool"] == "apply_patch"]
        self.assertEqual(len(results), 2)
        self.assertFalse(results[0]["ok"])
        self.assertTrue(results[1]["ok"])
        self.assertIn("1 edit", results[1]["content"])

    def test_the_outcome_is_a_real_passed_check(self):
        trajectory, verifier = self._run()
        passed = [c for c in trajectory["checks"] if c["ok"]]
        self.assertTrue(passed, "the recovering run must prove itself")
        self.assertTrue(any(c["name"].startswith("unittest") for c in passed))

    def test_the_recovery_trajectory_is_valid_sft_data(self):
        trajectory, _verifier = self._run()
        self.assertEqual(validate(trajectory), [])

    def test_it_is_an_agentic_task_with_enough_rounds(self):
        trajectory, _verifier = self._run()
        self.assertEqual(trajectory["class"], "agentic_task")
        self.assertGreaterEqual(trajectory["tool_rounds"], 2)


if __name__ == "__main__":
    unittest.main()
