"""Contract tests for the agent loop (kislap.core.loop).

The loop is the harness's spine, so these tests focus on the promises a
caller depends on:

* a tool call is dispatched and its result comes back to the model;
* an unknown tool or a malformed call becomes a *result*, never a crash;
* the mode policy is enforced (Flash carries no thinking block);
* the budgets stop a runaway model;
* the trace explains everything that happened, and is JSON-serializable.
"""
import json
import unittest

from kislap.core.loop import AgentLoop, LoopConfig, run_task
from kislap.core.modes import BOOST, FLASH, THINK
from kislap.core.tools import ToolRegistry, ToolSpec

READ_FILE = ToolSpec(
    name="read_file",
    description="Read a UTF-8 text file.",
    args=(("path", "string", True),),
)


def registry_with(handler):
    reg = ToolRegistry()
    reg.register(READ_FILE, handler)
    return reg


class ScriptedModel:
    """A model that returns queued responses and records what it saw."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.seen = []

    def __call__(self, messages):
        self.seen.append([dict(m) for m in messages])
        if not self.responses:
            return "no more responses"
        return self.responses.pop(0)


class TestSingleTurn(unittest.TestCase):
    def test_plain_answer(self):
        model = ScriptedModel(["The answer is 4."])
        result = run_task("What is 2+2?", model)
        self.assertEqual(result.answer, "The answer is 4.")
        self.assertEqual(result.stop_reason, "answer")
        self.assertEqual(result.tool_rounds, 0)
        self.assertEqual(result.model_calls, 1)

    def test_system_prompt_carries_the_tool_list(self):
        model = ScriptedModel(["ok"])
        reg = registry_with(lambda a: "x")
        AgentLoop(reg, model).run("do the thing")
        system = model.seen[0][0]
        self.assertEqual(system["role"], "system")
        self.assertIn("read_file", system["content"])
        self.assertIn("do the thing", system["content"])

    def test_user_message_is_last(self):
        model = ScriptedModel(["ok"])
        run_task("the task", model)
        self.assertEqual(model.seen[0][-1], {"role": "user", "content": "the task"})

    def test_history_is_preserved_before_the_task(self):
        model = ScriptedModel(["ok"])
        run_task("next", model, history=[{"role": "user", "content": "earlier"}])
        roles = [m["role"] for m in model.seen[0]]
        self.assertEqual(roles, ["system", "user", "user"])


class TestToolRound(unittest.TestCase):
    def test_call_is_dispatched_and_result_returns_to_the_model(self):
        seen = {}

        def handler(args):
            seen.update(args)
            return "file body"

        model = ScriptedModel([
            '<|tool_call|>\n{"tool": "read_file", "args": {"path": "a.py"}, "id": "t1"}\n<|/tool_call|>',
            "The file says hi.",
        ])
        reg = registry_with(handler)
        result = AgentLoop(reg, model).run("read a.py")
        self.assertEqual(seen, {"path": "a.py"})
        self.assertEqual(result.answer, "The file says hi.")
        self.assertEqual(result.tool_rounds, 1)
        self.assertEqual(len(result.tool_results), 1)
        self.assertTrue(result.tool_results[0].ok)
        # the second model call saw the tool result
        second = model.seen[1]
        tool_msgs = [m for m in second if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("file body", tool_msgs[0]["content"])
        self.assertIn("t1", tool_msgs[0]["content"])

    def test_unknown_tool_is_reported_and_the_model_continues(self):
        model = ScriptedModel([
            '<|tool_call|>\n{"tool": "nonexistent", "id": "t1"}\n<|/tool_call|>',
            "I could not find that tool.",
        ])
        reg = registry_with(lambda a: "x")
        result = AgentLoop(reg, model).run("go")
        self.assertEqual(result.tool_rounds, 1)
        self.assertFalse(result.tool_results[0].ok)
        self.assertIn("unknown tool", result.tool_results[0].error)
        self.assertEqual(result.answer, "I could not find that tool.")

    def test_handler_crash_does_not_kill_the_loop(self):
        def boom(_args):
            raise RuntimeError("kaboom")

        model = ScriptedModel([
            '<|tool_call|>\n{"tool": "read_file", "args": {"path": "x"}}\n<|/tool_call|>',
            "Recovered.",
        ])
        result = AgentLoop(registry_with(boom), model).run("go")
        self.assertFalse(result.tool_results[0].ok)
        self.assertIn("kaboom", result.tool_results[0].error)
        self.assertEqual(result.answer, "Recovered.")

    def test_parallel_calls_in_one_block(self):
        reg = ToolRegistry()
        reg.register(READ_FILE, lambda a: "body of " + a["path"])
        model = ScriptedModel([
            '<|tool_call|>\n'
            '{"tool": "read_file", "args": {"path": "a"}}\n'
            '{"tool": "read_file", "args": {"path": "b"}}\n'
            '<|/tool_call|>',
            "Both read.",
        ])
        result = AgentLoop(reg, model).run("read both")
        self.assertEqual(result.tool_rounds, 1)
        self.assertEqual(len(result.tool_results), 2)
        self.assertIn("body of a", result.tool_results[0].content)
        self.assertIn("body of b", result.tool_results[1].content)


class TestMalformedCalls(unittest.TestCase):
    def test_malformed_json_becomes_a_result_and_the_model_may_retry(self):
        model = ScriptedModel([
            "<|tool_call|>\n{broken json\n<|/tool_call|>",
            '<|tool_call|>\n{"tool": "read_file", "args": {"path": "a"}}\n<|/tool_call|>',
            "Done.",
        ])
        result = AgentLoop(registry_with(lambda a: "body"), model).run("go")
        self.assertEqual(result.malformed_calls, 1)
        self.assertFalse(result.tool_results[0].ok)
        self.assertIn("invalid JSON", result.tool_results[0].error)
        self.assertEqual(result.answer, "Done.")

    def test_repeated_malformed_calls_stop_the_loop(self):
        model = ScriptedModel(["<|tool_call|>\n{broken\n<|/tool_call|>"] * 5)
        result = AgentLoop(registry_with(lambda a: "x"), model).run("go")
        self.assertEqual(result.stop_reason, "malformed_tool_call")
        self.assertGreater(result.malformed_calls, 1)

    def test_the_parse_error_is_shown_to_the_model(self):
        model = ScriptedModel([
            "<|tool_call|>\n{broken\n<|/tool_call|>",
            "ok",
        ])
        AgentLoop(registry_with(lambda a: "x"), model).run("go")
        second = model.seen[1]
        tool_msgs = [m for m in second if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("invalid JSON", tool_msgs[0]["content"])

    def test_good_calls_in_a_malformed_message_still_run(self):
        # A message can hold good calls *and* a junk line. The good calls
        # parsed, so they run; the junk is reported. Discarding them would
        # waste the model's work and leave the trajectory claiming calls
        # that never happened (audit 14).
        model = ScriptedModel([
            "<|tool_call|>\n"
            '{"tool": "read_file", "args": {"path": "a"}, "id": "t1"}\n'
            "{broken json\n"
            "<|/tool_call|>",
            "Done.",
        ])
        result = AgentLoop(registry_with(lambda a: "body of a"),
                           model).run("go")
        self.assertEqual(result.malformed_calls, 1)
        self.assertEqual(result.tool_rounds, 1)
        # One error result (the junk line) and one real result (the call).
        self.assertEqual(len(result.tool_results), 2)
        self.assertFalse(result.tool_results[0].ok)
        self.assertTrue(result.tool_results[1].ok)
        self.assertEqual(result.tool_results[1].id, "t1")
        self.assertIn("body of a", result.tool_results[1].content)

    def test_the_error_and_the_result_reach_the_model_together(self):
        model = ScriptedModel([
            "<|tool_call|>\n"
            '{"tool": "read_file", "args": {"path": "a"}, "id": "t1"}\n'
            "{broken json\n"
            "<|/tool_call|>",
            "ok",
        ])
        AgentLoop(registry_with(lambda a: "x"), model).run("go")
        tool_msgs = [m for m in model.seen[1] if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("invalid JSON", tool_msgs[0]["content"])
        self.assertIn('"id": "t1"', tool_msgs[0]["content"])


class TestBudgets(unittest.TestCase):
    def test_tool_round_budget_stops_a_tool_loop(self):
        # The model always asks for a tool → it must be cut off.
        model = ScriptedModel([
            '<|tool_call|>\n{"tool": "read_file", "args": {"path": "a"}}\n<|/tool_call|>'
        ] * 20)
        cfg = LoopConfig(mode=THINK, max_tool_rounds=2)
        result = AgentLoop(registry_with(lambda a: "x"), model, cfg).run("go")
        self.assertEqual(result.stop_reason, "tool_round_budget")
        self.assertEqual(result.tool_rounds, 2)

    def test_model_call_budget_stops_a_talking_model(self):
        # The model never stops asking for tools → the model-call budget cuts it off.
        model = ScriptedModel([
            '<|tool_call|>\n{"tool": "read_file", "args": {"path": "a"}}\n<|/tool_call|>'
        ] * 20)
        cfg = LoopConfig(mode=THINK, max_model_calls=3, max_tool_rounds=10)
        result = AgentLoop(registry_with(lambda a: "x"), model, cfg).run("go")
        self.assertEqual(result.stop_reason, "model_call_budget")
        self.assertEqual(result.model_calls, 3)

    def test_mode_caps_the_tool_rounds_by_default(self):
        model = ScriptedModel([
            '<|tool_call|>\n{"tool": "read_file", "args": {"path": "a"}}\n<|/tool_call|>'
        ] * 40)
        cfg = LoopConfig(mode=FLASH)
        result = AgentLoop(registry_with(lambda a: "x"), model, cfg).run("go")
        self.assertEqual(result.tool_rounds, FLASH.max_tool_rounds)
        self.assertEqual(result.stop_reason, "tool_round_budget")


class TestModeEnforcement(unittest.TestCase):
    def test_flash_strips_the_thinking_block(self):
        model = ScriptedModel(["<|think|>hidden chain</|think|>\nFinal answer."])
        cfg = LoopConfig(mode=FLASH)
        result = AgentLoop(ToolRegistry(), model, cfg).run("go")
        self.assertEqual(result.answer, "Final answer.")
        self.assertEqual(result.thinking, "")
        self.assertTrue(result.thinking_truncated)
        self.assertNotIn("hidden chain", result.answer)

    def test_think_keeps_the_thinking_block(self):
        model = ScriptedModel(["<|think|>short reason</|think|>\nFinal answer."])
        cfg = LoopConfig(mode=THINK)
        result = AgentLoop(ToolRegistry(), model, cfg).run("go")
        self.assertIn("short reason", result.answer)
        self.assertEqual(result.thinking, "short reason")

    def test_boost_allows_a_long_thinking_block(self):
        long = "w" * (THINK.thinking_budget * 4 + 100)
        model = ScriptedModel([f"<|think|>{long}</|think|>\nFinal."])
        cfg = LoopConfig(mode=BOOST)
        result = AgentLoop(ToolRegistry(), model, cfg).run("go")
        self.assertFalse(result.thinking_truncated)
        self.assertIn(long, result.answer)


class TestToolFirstPolicy(unittest.TestCase):
    """The "always-on tool calling" requirement, enforced not hoped for.

    A model that answers from its own weights when tools are available is
    nudged, not obeyed. The nudge is bounded, recorded in the trace, and
    delivered as a tool message so the model sees it as the harness's
    instruction rather than the user's.
    """

    def _registry(self):
        registry = ToolRegistry()
        registry.register(ToolSpec("probe", "a test tool",
                                   (("q", "string", True),)),
                          lambda args: f"probed {args['q']}")
        return registry

    def test_a_model_that_ignores_tools_is_nudged_until_it_calls(self):
        model = ScriptedModel([
            "I can answer from memory: 42.",                       # no call
            "Still thinking, no tool needed.",                     # no call
            '<|tool_call|>\n{"tool": "probe", "args": {"q": "x"}, "id": "t1"}\n'
            "<|/tool_call|>",                                     # finally calls
            "The probe returned x.",                              # the answer
        ])
        cfg = LoopConfig(mode=THINK, require_tool_call=True, max_nudges=3)
        result = AgentLoop(self._registry(), model, cfg).run("what is 6*7?")
        self.assertEqual(result.nudges, 2, "two nudges before it called")
        self.assertEqual(result.tool_rounds, 1)
        self.assertEqual(result.stop_reason, "answer")
        # The answer comes after a real tool result: the tool ran, and the
        # answer is the model's response to it — not a memory guess.
        self.assertEqual(result.tool_results[0].content, "probed x")
        self.assertEqual(result.answer, "The probe returned x.")
        nudges = [e for e in result.trace if e.kind == "nudge"]
        self.assertEqual(len(nudges), 2)
        self.assertIn("no tool call", nudges[0].payload["reason"])

    def test_the_nudge_is_bounded(self):
        # A model that refuses is not allowed to pin the loop: it answers
        # after max_nudges, and the fact that it was nudged is in the result.
        model = ScriptedModel(["no tool for me"] * 10)
        cfg = LoopConfig(mode=THINK, require_tool_call=True, max_nudges=2)
        result = AgentLoop(self._registry(), model, cfg).run("go")
        self.assertEqual(result.nudges, 2)
        self.assertEqual(result.stop_reason, "answer")
        self.assertLessEqual(result.model_calls, cfg.max_model_calls)

    def test_the_policy_is_off_by_default(self):
        # Default behaviour is unchanged: a model that answers without tools
        # is obeyed, so nobody's averages move without opting in.
        model = ScriptedModel(["plain answer"])
        cfg = LoopConfig(mode=THINK)
        result = AgentLoop(self._registry(), model, cfg).run("go")
        self.assertEqual(result.nudges, 0)
        self.assertEqual(result.answer, "plain answer")

    def test_no_tools_no_nudge(self):
        # With an empty registry there is nothing to call, so the policy
        # cannot fire — a chat-only call stays chat-only.
        model = ScriptedModel(["plain answer"])
        cfg = LoopConfig(mode=THINK, require_tool_call=True)
        result = AgentLoop(ToolRegistry(), model, cfg).run("go")
        self.assertEqual(result.nudges, 0)
        self.assertEqual(result.answer, "plain answer")

    def test_the_nudge_reaches_the_model_as_a_tool_message(self):
        model = ScriptedModel(["no call", "still no call", "and again"])
        cfg = LoopConfig(mode=THINK, require_tool_call=True, max_nudges=1)
        AgentLoop(self._registry(), model, cfg).run("go")
        # The model must have been shown the nudge, or it cannot act on it.
        second_call = model.seen[1] if len(model.seen) > 1 else []
        self.assertTrue(any(m.get("role") == "tool" for m in second_call))

    def test_the_nudge_names_the_available_tools(self):
        model = ScriptedModel(["no call", "and no call again"])
        cfg = LoopConfig(mode=THINK, require_tool_call=True, max_nudges=1)
        result = AgentLoop(self._registry(), model, cfg).run("go")
        self.assertEqual(result.nudges, 1)
        tool_messages = [m for m in result.messages if m.get("role") == "tool"]
        self.assertTrue(tool_messages, "the nudge is a tool message")
        self.assertIn("probe", tool_messages[0]["content"])

    def test_one_tool_call_is_enough_and_the_answer_is_accepted(self):
        # The policy is "call a tool at least once before answering", not
        # "call a tool on every turn". A model that calls once and then
        # answers is obeyed — the first draft nudged it again after the tool
        # result, which would have made a correct run into a stale loop.
        model = ScriptedModel([
            '<|tool_call|>\n{"tool": "probe", "args": {"q": "x"}, "id": "t1"}\n'
            "<|/tool_call|>",
            "The probe returned x.",
        ])
        cfg = LoopConfig(mode=THINK, require_tool_call=True)
        result = AgentLoop(self._registry(), model, cfg).run("go")
        self.assertEqual(result.nudges, 0)
        self.assertEqual(result.tool_rounds, 1)
        self.assertEqual(result.answer, "The probe returned x.")
        self.assertFalse(any(e.kind == "nudge" for e in result.trace))


class TestModelFailure(unittest.TestCase):
    def test_a_crashing_model_is_a_stop_reason_not_an_exception(self):
        def broken(_messages):
            raise RuntimeError("model exploded")

        result = run_task("go", broken)
        self.assertEqual(result.stop_reason, "model_error")
        self.assertTrue(any(e.kind == "error" for e in result.trace))


class TestTrace(unittest.TestCase):
    def test_trace_records_model_and_tool_steps(self):
        model = ScriptedModel([
            '<|tool_call|>\n{"tool": "read_file", "args": {"path": "a"}}\n<|/tool_call|>',
            "Done.",
        ])
        result = AgentLoop(registry_with(lambda a: "body"), model).run("go")
        kinds = [e.kind for e in result.trace]
        self.assertIn("model", kinds)
        self.assertIn("tool", kinds)
        tool_entry = next(e for e in result.trace if e.kind == "tool")
        self.assertEqual(tool_entry.payload["call"]["tool"], "read_file")
        self.assertTrue(tool_entry.payload["result"]["ok"])

    def test_result_is_json_serializable(self):
        model = ScriptedModel([
            '<|tool_call|>\n{"tool": "read_file", "args": {"path": "a"}}\n<|/tool_call|>',
            "Done.",
        ])
        result = AgentLoop(registry_with(lambda a: "body"), model).run("go")
        blob = json.dumps(result.to_json(), ensure_ascii=False)
        restored = json.loads(blob)
        self.assertEqual(restored["answer"], "Done.")
        self.assertEqual(len(restored["trace"]), len(result.trace))

    def test_messages_are_preserved_in_order(self):
        model = ScriptedModel([
            '<|tool_call|>\n{"tool": "read_file", "args": {"path": "a"}}\n<|/tool_call|>',
            "Done.",
        ])
        result = AgentLoop(registry_with(lambda a: "body"), model).run("go")
        roles = [m["role"] for m in result.messages]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])


if __name__ == "__main__":
    unittest.main()
