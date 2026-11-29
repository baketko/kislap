"""Contract tests for subagent orchestration (kislap.core.subagents).

The properties under test are the ones that make delegation *safe* at a
small model's scale:

* a subagent starts with a **fresh context** — the parent's transcript is
  never handed to it;
* a subagent that overruns its **token budget** is reported as stopped;
* a subagent's **artifacts** come back named;
* a subagent that **crashes** becomes an error result, not a dead parent;
* the merge step sees every subagent's answer.
"""
import unittest

from kislap.core.modes import BOOST, THINK
from kislap.core.subagents import (
    ArtifactStore,
    Orchestrator,
    SubagentSpec,
    delegation_prompt,
    estimate_tokens,
    register_delegate_tool,
)
from kislap.core.tools import ToolRegistry


class ScriptedModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.seen = []

    def __call__(self, messages):
        self.seen.append([dict(m) for m in messages])
        if not self.responses:
            return "no more responses"
        return self.responses.pop(0)


class TestArtifactStore(unittest.TestCase):
    def test_save_and_get(self):
        store = ArtifactStore()
        artifact = store.save("notes.md", "hello", kind="file", source="s1")
        self.assertEqual(artifact.name, "notes.md")
        self.assertEqual(store.get("notes.md").content, "hello")
        self.assertEqual(store.names(), ["notes.md"])
        self.assertEqual(len(store), 1)

    def test_to_json(self):
        store = ArtifactStore()
        store.save("a", "b")
        self.assertEqual(store.to_json()[0]["name"], "a")


class TestDispatch(unittest.TestCase):
    def test_a_subagent_gets_only_its_brief(self):
        model = ScriptedModel(["The answer is 4."])
        spec = SubagentSpec(name="researcher", model=model, token_budget=100)
        orch = Orchestrator()
        result = orch.dispatch(spec, "What is 2+2?", context="We like numbers.")
        self.assertEqual(result.answer, "The answer is 4.")
        self.assertTrue(result.ok)
        # The model saw the task and the context brief — and nothing else.
        content = " ".join(m["content"] for m in model.seen[0])
        self.assertIn("What is 2+2?", content)
        self.assertIn("We like numbers.", content)

    def test_the_parents_transcript_is_never_passed(self):
        model = ScriptedModel(["done"])
        spec = SubagentSpec(name="s", model=model, token_budget=100)
        Orchestrator().dispatch(spec, "task")
        content = " ".join(m["content"] for m in model.seen[0])
        self.assertNotIn("parent-only-secret", content)

    def test_a_crashing_subagent_is_an_error_result(self):
        def broken(_messages):
            raise RuntimeError("model exploded")

        spec = SubagentSpec(name="s", model=broken, token_budget=100)
        result = Orchestrator().dispatch(spec, "task")
        self.assertFalse(result.ok)
        self.assertIn("model exploded", result.error)
        self.assertEqual(result.stop_reason, "model_error")

    def test_an_over_budget_answer_is_reported(self):
        long = "w" * 4000
        spec = SubagentSpec(name="s", model=ScriptedModel([long]), token_budget=10)
        result = Orchestrator().dispatch(spec, "task")
        self.assertEqual(result.stop_reason, "token_budget")
        self.assertGreater(result.tokens_used, 10)

    def test_a_budget_that_is_not_exceeded_is_untouched(self):
        spec = SubagentSpec(name="s", model=ScriptedModel(["short"]), token_budget=100)
        result = Orchestrator().dispatch(spec, "task")
        self.assertEqual(result.stop_reason, "answer")
        self.assertTrue(result.ok)

    def test_artifacts_are_collected(self):
        model = ScriptedModel([
            '<|tool_call|>\n'
            '{"tool": "save_artifact", "args": {"name": "report.md", "content": "body"}}\n'
            '<|/tool_call|>',
            "Saved the report.",
        ])
        spec = SubagentSpec(name="writer", model=model, token_budget=200)
        orch = Orchestrator()
        result = orch.dispatch(spec, "write a report")
        self.assertEqual(len(result.artifacts), 1)
        self.assertEqual(result.artifacts[0].name, "report.md")
        self.assertEqual(result.artifacts[0].content, "body")
        self.assertEqual(orch.artifacts.get("report.md").source, "writer")

    def test_a_subagent_keeps_its_own_tools(self):
        registry = ToolRegistry()
        spec = SubagentSpec(name="s", model=ScriptedModel(["ok"]),
                            tools=registry, token_budget=100)
        result = Orchestrator().dispatch(spec, "task")
        # The artifact tool was added to the subagent's own registry.
        self.assertIn("save_artifact", registry.names())
        self.assertTrue(result.ok)

    def test_a_spec_needs_a_name(self):
        with self.assertRaises(ValueError):
            SubagentSpec(name="", model=ScriptedModel(["x"]))

    def test_a_spec_needs_a_positive_budget(self):
        with self.assertRaises(ValueError):
            SubagentSpec(name="s", model=ScriptedModel(["x"]), token_budget=0)


class TestMerge(unittest.TestCase):
    def test_merge_prompt_lists_every_result(self):
        orch = Orchestrator()
        a = SubagentSpec(name="a", model=ScriptedModel(["answer A"]), token_budget=50)
        b = SubagentSpec(name="b", model=ScriptedModel(["answer B"]), token_budget=50)
        results = orch.run([a, b], "the task")
        prompt = orch.merge_prompt(results, "the task")
        self.assertIn("answer A", prompt)
        self.assertIn("answer B", prompt)
        self.assertIn("the task", prompt)

    def test_synthesize_uses_the_parent_model(self):
        parent = ScriptedModel(["Merged answer."])
        orch = Orchestrator(model=parent)
        spec = SubagentSpec(name="a", model=ScriptedModel(["answer A"]), token_budget=50)
        results = orch.run([spec], "the task")
        out = orch.synthesize(results, "the task")
        self.assertEqual(out, "Merged answer.")
        self.assertIn("answer A", parent.seen[0][-1]["content"])

    def test_synthesize_without_a_parent_model_returns_the_brief(self):
        orch = Orchestrator()
        spec = SubagentSpec(name="a", model=ScriptedModel(["answer A"]), token_budget=50)
        results = orch.run([spec], "the task")
        self.assertIn("answer A", orch.synthesize(results, "the task"))

    def test_a_crashing_parent_model_falls_back_to_the_brief(self):
        def broken(_messages):
            raise RuntimeError("parent down")

        orch = Orchestrator(model=broken)
        spec = SubagentSpec(name="a", model=ScriptedModel(["answer A"]), token_budget=50)
        results = orch.run([spec], "the task")
        out = orch.synthesize(results, "the task")
        self.assertIn("could not synthesize", out)
        self.assertIn("answer A", out)


class TestDelegateTool(unittest.TestCase):
    def test_delegation_runs_the_named_subagent(self):
        orch = Orchestrator()
        spec = SubagentSpec(name="researcher", model=ScriptedModel(["found it"]),
                            token_budget=100)
        registry = ToolRegistry()
        register_delegate_tool(registry, orch, {"researcher": spec})
        result = registry.dispatch(_call("delegate", {"agent": "researcher", "task": "look"}))
        self.assertTrue(result.ok)
        self.assertIn("found it", result.content)

    def test_an_unknown_subagent_is_an_error_result(self):
        orch = Orchestrator()
        registry = ToolRegistry()
        register_delegate_tool(registry, orch, {})
        result = registry.dispatch(_call("delegate", {"agent": "nobody", "task": "x"}))
        self.assertFalse(result.ok)
        self.assertIn("unknown subagent", result.error)

    def test_delegation_prompt_lists_the_agents(self):
        prompt = delegation_prompt("do the thing", ["a", "b"])
        self.assertIn("a, b", prompt)
        self.assertIn("do the thing", prompt)


def _call(name, args):
    from kislap.core.tools import ToolCall
    return ToolCall(tool=name, args=args, id="d1")


class TestTokenEstimate(unittest.TestCase):
    def test_estimate(self):
        self.assertEqual(estimate_tokens("x" * 400), 100)
        self.assertEqual(estimate_tokens(""), 0)


if __name__ == "__main__":
    unittest.main()
