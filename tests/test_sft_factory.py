"""The SFT trajectory factory: the anti-slop quality bar, in tests.

A trajectory enters the SFT set only when the teacher is licensed, the
wire format round-trips through the runtime's own parser, and a real
check passed. These tests pin every refusal the factory must make —
each one is a slop vector that would otherwise reach training data.
"""
import json
import tempfile
import unittest

from kislap.core.verify import Verifier
from kislap.train.sft_examples import (
    render,
    roundtrip_ok,
    validate,
    write_examples,
)
from kislap.train.teachers import TeacherLicenseError, require_teacher


def good_trajectory(**over):
    t = {
        "id": "t-0001", "class": "agentic_task", "mode": "think",
        "task": "read these files, fix the failing test, explain the change",
        "system": "Fix the failing test.\nReasoning modes:\n- think …",
        "teacher": "google/gemma-3-27b-it",
        "loop": {"thinking": "The test subtracts instead of adding.",
                 "malformed_calls": 0, "tool_rounds": 3,
                 "stop_reason": "answer"},
        "turns": [
            {"role": "assistant", "thinking": "The test subtracts.",
             "tool_calls": [{"tool": "read_file",
                             "args": {"path": "mathutil.py"}, "id": "t1"}]},
            {"role": "tool_result",
             "payload": {"id": "t1", "tool": "read_file", "ok": True,
                         "content": "def add(a, b):\n    return a - b"}},
            {"role": "assistant", "thinking": "",
             "tool_calls": [{"tool": "run_command",
                             "args": {"command": "python3 -m unittest test_mathutil"},
                             "id": "t2"}]},
            {"role": "tool_result",
             "payload": {"id": "t2", "tool": "run_command", "ok": True,
                         "content": "Ran 1 tests OK"}},
        ],
        "answer": "add() returned a-b; now returns a+b and the suite passes.",
        "checks": [{"name": "unittest test_mathutil", "ok": True}],
    }
    t.update(over)
    return t


class TestQualityBar(unittest.TestCase):
    def test_good_trajectory_passes(self):
        self.assertEqual(validate(good_trajectory()), [])

    def test_unmeasured_outcome_is_refused(self):
        t = good_trajectory(checks=[])
        self.assertTrue(any("no *passed* check" in i for i in validate(t)))

    def test_failing_check_only_is_refused(self):
        t = good_trajectory(checks=[{"name": "suite", "ok": False}])
        self.assertTrue(validate(t))

    def test_unlicensed_teacher_is_refused(self):
        t = good_trajectory(teacher="meta-llama/Llama-3.1-8B")
        self.assertTrue(any("llama" in i.lower() for i in validate(t)))
        t2 = good_trajectory(teacher="")
        self.assertTrue(validate(t2))
        t3 = good_trajectory(teacher="some/new-model-x")
        self.assertTrue(any("allowlist" in i for i in validate(t3)))

    def test_flash_must_not_think(self):
        t = good_trajectory(mode="flash")
        self.assertTrue(any("flash" in i for i in validate(t)))

    def test_think_must_think(self):
        t = good_trajectory(loop={"thinking": "", "malformed_calls": 0,
                                  "tool_rounds": 3, "stop_reason": "answer"})
        self.assertTrue(any("must think" in i for i in validate(t)))

    def test_unpaired_tool_ids_are_refused(self):
        t = good_trajectory()
        t["turns"][1]["payload"]["id"] = "zzz"
        self.assertTrue(any("do not pair" in i for i in validate(t)))

    def test_malformed_calls_are_capped(self):
        t = good_trajectory(loop={"thinking": "x", "malformed_calls": 3,
                                  "tool_rounds": 3, "stop_reason": "answer"})
        self.assertTrue(any("malformed" in i for i in validate(t)))

    def test_class_needs_its_tool_rounds(self):
        t = good_trajectory()
        t["turns"] = t["turns"][2:]  # one round only
        t["loop"]["tool_rounds"] = 1
        self.assertTrue(any("agentic_task" in i for i in validate(t)))

    def test_empty_answer_is_refused(self):
        t = good_trajectory(answer="   ")
        self.assertTrue(any("empty answer" in i for i in validate(t)))

    def test_unknown_mode_is_refused(self):
        t = good_trajectory(mode="turbo")
        self.assertTrue(any("unknown mode" in i for i in validate(t)))


class TestWireFormat(unittest.TestCase):
    def test_roundtrip_through_the_runtime_parser(self):
        ok, errs = roundtrip_ok(good_trajectory())
        self.assertTrue(ok, errs)

    def test_render_uses_the_runtime_tokens(self):
        text = render(good_trajectory())
        self.assertTrue(text.startswith("<|bos|><|system|>"))
        self.assertIn("<|think|>", text)
        self.assertIn("<|tool_call|>", text)
        self.assertIn('"command": "python3 -m unittest test_mathutil"', text)
        self.assertIn("<|/tool_result|>", text)
        self.assertTrue(text.endswith("<|eos|>"))
        # The flat dialect really is flat: a nested arg would have failed
        # the parser in roundtrip_ok.

    def test_mode_control_block_travels_for_non_default_modes(self):
        text = render(good_trajectory(mode="boost"))
        self.assertIn("<|mode:boost|>", text)
        # think is the default and needs no marker
        self.assertNotIn("<|mode:think|>", render(good_trajectory()))

    def test_the_answer_is_rendered_once(self):
        # The last assistant turn IS the answer. Rendering it twice — once
        # as a thinking-only turn, once as the answer — taught the student
        # to emit two messages where the runtime sends one (audit 14).
        t = good_trajectory()
        t["turns"] = t["turns"] + [
            {"role": "assistant", "thinking": "Suite is green.",
             "tool_calls": []},
        ]
        t["answer"] = "<|think|>Suite is green.</|think|>\nAll fixed."
        text = render(t)
        self.assertEqual(text.count("<|assistant|>"), 3)
        self.assertEqual(text.count("Suite is green."), 1)
        self.assertTrue(text.endswith("All fixed.<|eos|>"))

    def test_the_render_matches_the_runtime_conversation(self):
        # The byte-for-byte reference is the runtime: one message per
        # message, role token + content + <|eos|>.
        t = good_trajectory()
        t["turns"] = t["turns"] + [
            {"role": "assistant", "thinking": "Suite is green.",
             "tool_calls": []},
        ]
        t["answer"] = "<|think|>Suite is green.</|think|>\nAll fixed."
        text = render(t)
        expected = (
            "<|bos|>"
            f"<|system|>{t['system']}<|eos|>"
            f"<|user|>{t['task']}<|eos|>"
            "<|assistant|><|think|>The test subtracts.</|think|>"
            "<|tool_call|>\n"
            '{"tool": "read_file", "args": {"path": "mathutil.py"}, "id": "t1"}\n'
            "<|/tool_call|><|eos|>"
            '<|tool_result|>{"id": "t1", "tool": "read_file", "ok": true, '
            '"content": "def add(a, b):\\n    return a - b"}<|/tool_result|><|eos|>'
            "<|assistant|><|tool_call|>\n"
            '{"tool": "run_command", "args": {"command": '
            '"python3 -m unittest test_mathutil"}, "id": "t2"}\n'
            "<|/tool_call|><|eos|>"
            '<|tool_result|>{"id": "t2", "tool": "run_command", "ok": true, '
            '"content": "Ran 1 tests OK"}<|/tool_result|><|eos|>'
            "<|assistant|><|think|>Suite is green.</|think|>\nAll fixed.<|eos|>"
        )
        self.assertEqual(text, expected)


class TestBatchRefusal(unittest.TestCase):
    def test_one_bad_trajectory_fails_the_batch(self):
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/out.jsonl"
            summary = write_examples(path, [good_trajectory(),
                                            good_trajectory(id="t-2", checks=[])])
            self.assertEqual(summary["written"], 1)
            self.assertEqual(summary["rejected"], 1)
            self.assertIn("error", summary)

    def test_clean_batch_writes_and_counts(self):
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/out.jsonl"
            summary = write_examples(path, [good_trajectory(),
                                            good_trajectory(id="t-2")])
            self.assertEqual(summary["written"], 2)
            self.assertEqual(summary["by_class"], {"agentic_task": 2})
            with open(path, encoding="utf-8") as fh:
                first = json.loads(fh.readline())
            self.assertIn("text", first)
            self.assertIn("teacher", first)


class TestCrashDiagnosis(unittest.TestCase):
    """A crashed teacher must not be reported as a lazy one.

    Audit track 13: a NIM endpoint returning HTTP 404 made the harness
    record ``stop_reason=model_error`` with 0 tool rounds, and the validator
    then rejected the trajectory with "think must think, not answer blind"
    and "class needs ≥2 tool rounds, has 0" — a false diagnosis that points
    an operator at behaviour when the fault is availability.
    """

    def _crashed(self):
        t = good_trajectory()
        t["stop_reason"] = "model_error"
        t["model_error"] = "model call failed: NimError: HTTP 404: Function not found"
        t["loop"] = {"thinking": "", "malformed_calls": 0, "tool_rounds": 0,
                     "stop_reason": "model_error", "answer": ""}
        t["checks"] = []
        return t

    def test_a_crash_is_diagnosed_as_a_crash(self):
        issues = validate(self._crashed())
        self.assertTrue(issues)
        self.assertIn("CRASHED", issues[0])
        self.assertIn("HTTP 404", issues[0])

    def test_a_crash_stops_at_the_first_reason(self):
        # The behavioural complaints are suppressed, not merely reordered:
        # reporting them alongside a crash re-introduces the false diagnosis.
        issues = validate(self._crashed())
        self.assertEqual(len(issues), 1)

    def test_a_lazy_run_is_still_diagnosed_as_lazy(self):
        # The same empty-thinking, zero-round trajectory WITHOUT the crash is
        # still a behaviour refusal — the fix must not swallow real slop.
        t = self._crashed()
        t["stop_reason"] = "answer"
        t["loop"]["stop_reason"] = "answer"
        t["model_error"] = None
        issues = validate(t)
        self.assertTrue(issues)
        self.assertFalse(any("CRASHED" in i for i in issues))
        self.assertTrue(any("answer blind" in i for i in issues))


class TestScriptedOfflineNeverShips(unittest.TestCase):
    """The offline stand-in must not be able to enter the SFT set.

    ``teachers.py`` keeps ``scripted-offline`` on the *license* allowlist so a
    factory run can pass the license check without credentials — its comment
    says "the set builder filters it out". Until track 13 there was no such
    filter: the only thing stopping a scripted trajectory was that its
    tasks happened not to record a passing check. A scripted trajectory
    *with* a real check sailed through. This pins the gate that closes it.
    """

    def test_a_scripted_trajectory_with_a_passing_check_is_refused(self):
        t = good_trajectory()
        t["teacher"] = "scripted-offline"
        # The trajectory is otherwise perfect: real check, real rounds, real
        # thinking — the only thing wrong with it is its provenance.
        issues = validate(t)
        self.assertTrue(issues)
        self.assertIn("scripted-offline", issues[0])
        self.assertIn("must never enter", issues[0])

    def test_the_gate_is_provenance_not_quality(self):
        # A real teacher with the same everything else still passes, so the
        # refusal is about who produced the trajectory and not about its shape.
        t = good_trajectory()
        t["teacher"] = "google/gemma-3-27b-it"
        self.assertEqual(validate(t), [])

    def test_an_unlicensed_teacher_is_still_refused(self):
        t = good_trajectory(teacher="meta-llama/llama-3-8b")
        issues = validate(t)
        self.assertTrue(issues)
        self.assertIn("llama-3-8b", issues[0])


class TestTeacherGate(unittest.TestCase):
    def test_llama_is_refused_by_name(self):
        ok, reason = require_teacher.__globals__["teacher_allowed"](
            "meta-llama/Llama-3.1-8B")
        self.assertFalse(ok)

    def test_allowed_families_pass(self):
        for name in ("google/gemma-3-27b-it", "Qwen/Qwen3-32B",
                     "deepseek-ai/DeepSeek-R1", "aisingapore/SEA-LION-8B"):
            ok, _ = require_teacher.__globals__["teacher_allowed"](name)
            self.assertTrue(ok, name)

    def test_require_teacher_raises_for_refused(self):
        with self.assertRaises(TeacherLicenseError):
            require_teacher("openai/gpt-5-mini")
        with self.assertRaises(TeacherLicenseError):
            require_teacher("")


class TestTraceFactory(unittest.TestCase):
    """The harness → trajectory pipeline, proven offline end-to-end."""

    FIX_SCRIPT = [
        "<|think|>Read the code before touching anything.</|think|>\n"
        "<|tool_call|>\n{\"tool\": \"read_file\", \"args\": {\"path\": "
        "\"mathutil.py\"}, \"id\": \"t1\"}\n<|/tool_call|>",
        "<|tool_call|>\n{\"tool\": \"write_file\", \"args\": {\"path\": "
        "\"mathutil.py\", \"content\": \"def add(a, b):\\n    return a + b\\n\"}, "
        "\"id\": \"t2\"}\n<|/tool_call|>",
        "<|tool_call|>\n{\"tool\": \"run_command\", \"args\": {\"command\": "
        "\"python3 -m unittest test_mathutil\"}, \"id\": \"t3\"}\n<|/tool_call|>",
        "<|think|>The run after the fix is green.</|think|>\nadd() returned "
        "a-b; I fixed the code, not the test, and the suite passes.",
    ]

    def test_fix_test_produces_a_real_verified_trajectory(self):
        from kislap.train.sft_examples import write_examples
        from kislap.train.trace_factory import (
            build_fix_test_workspace,
            run_task,
            scripted_model,
        )

        verifier = Verifier()
        with tempfile.TemporaryDirectory() as tmp:
            t = run_task(build_fix_test_workspace(tmp),
                         scripted_model(self.FIX_SCRIPT),
                         teacher="scripted-offline", example_id="fix-0001",
                         root=tmp, verifier=verifier)
        # The sandbox REALLY ran: the verifier holds the named check.
        self.assertTrue(any(c["name"].startswith("unittest") and c["ok"]
                            for c in t["checks"]), t["checks"])
        # The pipeline is proven end to end — the wire round-trips and the
        # trajectory is well formed — BUT the scripted stand-in may not enter
        # the SFT set, however good it looks (audit track 13: this test used
        # to assert validate(t) == [] and write the record, which was the
        # slop vector). Relabel it as a real teacher to exercise the set
        # path; the gate itself is pinned by TestScriptedOfflineNeverShips.
        shippable = dict(t, teacher="google/gemma-3-27b-it")
        self.assertEqual(validate(shippable), [])
        self.assertTrue(validate(t), "the scripted label must still be refused")
        ok, wire = roundtrip_ok(shippable)
        self.assertTrue(ok, wire)
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/out.jsonl"
            summary = write_examples(path, [shippable])
            self.assertEqual(summary["written"], 1)
            with open(path, encoding="utf-8") as fh:
                record = json.loads(fh.readline())
            self.assertIn("<|tool_call|>", record["text"])
            # The sandbox's command check is in the record. The list is
            # sorted by name, and the read tools now register checks too
            # (audit 14), so the command check is *among* them, not first.
            self.assertTrue(any(c["name"].startswith("unittest")
                                for c in record["checks"]), record["checks"])

    def test_nim_model_refuses_an_unlicensed_teacher_before_any_network(self):
        from kislap.train.trace_factory import nim_model

        class Boom:  # any network use would explode here
            def chat(self, *a, **k):
                raise AssertionError("network touched")

        with self.assertRaises(ValueError):
            nim_model(Boom(), "meta-llama/Llama-3.1-8B")


class TestTeacherEffortAndCompression(unittest.TestCase):
    """ADR 0009's engineering claims must be *wired*, not just written.

    Audit 14 found both claims library-only: ``reasoning_effort`` had no
    caller (``kislap/nim.py`` defined it, nothing passed it), and
    ``compress_trace`` was called only from the tests. A decision nobody
    executes is a wish.
    """

    def test_nim_model_passes_the_effort_through_unchanged(self):
        from kislap.train.trace_factory import nim_model

        seen = {}

        class Client:
            def chat(self, model, messages, **kwargs):
                seen.update({"model": model, **kwargs})
                return "ok"

        chat = nim_model(Client(), "z-ai/glm-5.3-flash",
                         reasoning_effort="high")
        chat([{"role": "user", "content": "hi"}])
        self.assertEqual(seen["reasoning_effort"], "high")
        self.assertEqual(seen["model"], "z-ai/glm-5.3-flash")

    def test_nim_model_does_not_invent_an_effort(self):
        # A teacher that does not accept the field rejects the request
        # outright, so the factory must not default one.
        from kislap.train.trace_factory import nim_model

        seen = {}

        class Client:
            def chat(self, model, messages, **kwargs):
                seen.update(kwargs)
                return "ok"

        chat = nim_model(Client(), "z-ai/glm-5.3-flash")
        chat([{"role": "user", "content": "hi"}])
        self.assertIsNone(seen.get("reasoning_effort"))

    def test_every_task_has_an_effort_and_the_hard_ones_get_more(self):
        from kislap.train.trace_factory import TASKS, TASK_REASONING_EFFORT

        self.assertEqual(set(TASK_REASONING_EFFORT), set(TASKS))
        for name, effort in TASK_REASONING_EFFORT.items():
            self.assertIn(effort, ("low", "high", "max"), name)
        # A grep-and-count is not a multi-file bug.
        self.assertEqual(TASK_REASONING_EFFORT["terminal"], "low")
        self.assertEqual(TASK_REASONING_EFFORT["rag"], "low")
        self.assertIn(TASK_REASONING_EFFORT["recovery"], ("high", "max"))
        self.assertIn(TASK_REASONING_EFFORT["repomap"], ("high", "max"))

    def test_run_task_compresses_the_teachers_reasoning(self):
        from kislap.train.trace_factory import (
            build_fix_test_workspace,
            run_task,
            scripted_model,
        )

        verbose = (
            "My goal here is to make the suite pass. The state right now is "
            "that add() subtracts. My plan is to read the file, patch the "
            "function, and run the tests again. One risk is that the test "
            "file itself is wrong, but the task says not to touch it, so I "
            "will only change the source. " * 6
        )
        script = [
            "<|think|>" + verbose + "</|think|>\n"
            "<|tool_call|>\n{\"tool\": \"read_file\", \"args\": {\"path\": "
            "\"mathutil.py\"}, \"id\": \"t1\"}\n<|/tool_call|>",
            "<|think|>" + verbose + "</|think|>\n"
            "<|tool_call|>\n{\"tool\": \"write_file\", \"args\": {\"path\": "
            "\"mathutil.py\", \"content\": \"def add(a, b):\\n    return a + b\\n\"}, "
            "\"id\": \"t2\"}\n<|/tool_call|>",
            "<|think|>" + verbose + "</|think|>\n"
            "<|tool_call|>\n{\"tool\": \"run_command\", \"args\": {\"command\": "
            "\"python3 -m unittest test_mathutil\"}, \"id\": \"t3\"}\n<|/tool_call|>",
            "<|think|>" + verbose + "</|think|>\nadd() now adds; the suite is "
            "green and I changed the source, not the test.",
        ]
        verifier = Verifier()
        with tempfile.TemporaryDirectory() as tmp:
            compressed = run_task(build_fix_test_workspace(tmp),
                                  scripted_model(script),
                                  teacher="scripted-offline",
                                  example_id="fix-compress-0001", root=tmp,
                                  verifier=verifier, compress=True)
        thoughts = [t["thinking"] for t in compressed["turns"]
                    if t.get("role") == "assistant"]
        self.assertTrue(thoughts)
        for thought in thoughts:
            self.assertLess(len(thought), len(verbose.strip()))
        self.assertTrue(any(t.get("thinking_compressed")
                            for t in compressed["turns"]))

    def test_compression_can_be_switched_off(self):
        from kislap.train.trace_factory import (
            build_fix_test_workspace,
            run_task,
            scripted_model,
        )

        verbose = (
            "My goal here is to make the suite pass. The state right now is "
            "that add() subtracts. My plan is to read the file, patch the "
            "function, and run the tests again. One risk is that the test "
            "file itself is wrong. " * 6
        )
        script = [
            "<|think|>" + verbose + "</|think|>\n"
            "<|tool_call|>\n{\"tool\": \"read_file\", \"args\": {\"path\": "
            "\"mathutil.py\"}, \"id\": \"t1\"}\n<|/tool_call|>",
            "<|think|>" + verbose + "</|think|>\n"
            "<|tool_call|>\n{\"tool\": \"write_file\", \"args\": {\"path\": "
            "\"mathutil.py\", \"content\": \"def add(a, b):\\n    return a + b\\n\"}, "
            "\"id\": \"t2\"}\n<|/tool_call|>",
            "<|think|>" + verbose + "</|think|>\n"
            "<|tool_call|>\n{\"tool\": \"run_command\", \"args\": {\"command\": "
            "\"python3 -m unittest test_mathutil\"}, \"id\": \"t3\"}\n<|/tool_call|>",
            "<|think|>" + verbose + "</|think|>\nadd() now adds; the suite is "
            "green and I changed the source, not the test.",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            raw = run_task(build_fix_test_workspace(tmp),
                           scripted_model(script),
                           teacher="scripted-offline",
                           example_id="fix-raw-0001", root=tmp,
                           verifier=Verifier(), compress=False)
        thoughts = [t["thinking"] for t in raw["turns"]
                    if t.get("role") == "assistant"]
        self.assertTrue(all(len(t) == len(verbose.strip()) for t in thoughts))


if __name__ == "__main__":
    unittest.main()
