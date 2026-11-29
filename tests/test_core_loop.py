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
