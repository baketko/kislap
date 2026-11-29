"""Contract tests for compaction (kislap.core.compaction).

The spec's requirement is blunt: the agent must **survive context
compaction**. So the tests check three things:

1. the compacted context still carries the working state (goal, decisions,
   open questions, artifacts, next action);
2. the state survives a **process restart** — a fresh object on the same
   path restores it;
3. the write is atomic, so a crash cannot leave a corrupt state file.
"""
import json
import os
import tempfile
import unittest

from kislap.core.compaction import (
    Compactor,
    ConversationState,
    heuristic_state,
    model_state,
    unverified_markers,
)

TRANSCRIPT = [
    {"role": "system", "content": "You are Buntuan Core."},
    {"role": "user", "content": "Fix the failing test in tests/test_core_loop.py"},
    {"role": "assistant", "content": "Decision: keep the flat tool dialect for small models."},
    {"role": "assistant", "content": "Open question: does the server need the Anthropic route?"},
    {"role": "user", "content": "Next: run the gate and commit"},
    {"role": "assistant", "content": "I edited kislap/core/loop.py and docs/MASTER_LOOP.md."},
]


class StateTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "state.json")

    def tearDown(self):
        self.tmp.cleanup()


class TestConversationState(StateTestCase):
    def test_json_round_trip(self):
        state = ConversationState(goal="g", decisions=["d"], open_questions=["q"],
                                   artifacts=["a.py"], next_action="n", notes="notes")
        again = ConversationState.from_json(state.to_json())
        self.assertEqual(again.to_json(), state.to_json())

    def test_bad_fields_are_repaired(self):
        state = ConversationState.from_json({"goal": 5, "decisions": "nope",
                                             "artifacts": [1, 2], "version": "x"})
        self.assertEqual(state.goal, "5")
        self.assertEqual(state.decisions, [])
        self.assertEqual(state.artifacts, ["1", "2"])
        self.assertEqual(state.version, 1)

    def test_merge_accumulates_decisions(self):
        a = ConversationState(goal="g", decisions=["one"])
        b = ConversationState(decisions=["two", "ONE"])
        merged = a.merge(b)
        self.assertEqual(merged.decisions, ["one", "two"])
        self.assertEqual(merged.goal, "g")

    def test_merge_prefers_the_newer_goal(self):
        a = ConversationState(goal="old goal")
        b = ConversationState(goal="new goal")
        self.assertEqual(a.merge(b).goal, "new goal")

    def test_prompt_block_lists_everything(self):
        state = ConversationState(goal="g", decisions=["d"], open_questions=["q"],
                                   artifacts=["a.py"], next_action="n", notes="notes")
        block = state.prompt_block()
        for expected in ("Goal: g", "Decisions:", "one" if False else "d",
                         "Open questions:", "Artifacts:", "a.py",
                         "Next action: n", "Notes: notes"):
            self.assertIn(expected, block)

    def test_empty_state(self):
        self.assertTrue(ConversationState().is_empty())
        self.assertFalse(ConversationState(goal="x").is_empty())


class TestHeuristicState(unittest.TestCase):
    def test_goal_comes_from_the_first_user_message(self):
        state = heuristic_state(TRANSCRIPT)
        self.assertIn("Fix the failing test", state.goal)

    def test_explicit_decisions_are_captured(self):
        state = heuristic_state(TRANSCRIPT)
        self.assertTrue(any("flat tool dialect" in d for d in state.decisions))

    def test_explicit_questions_are_captured(self):
        state = heuristic_state(TRANSCRIPT)
        self.assertTrue(any("Anthropic" in q for q in state.open_questions))

    def test_next_action_is_captured(self):
        state = heuristic_state(TRANSCRIPT)
        self.assertIn("run the gate", state.next_action.lower())

    def test_artifacts_are_listed(self):
        state = heuristic_state(TRANSCRIPT)
        self.assertIn("kislap/core/loop.py", state.artifacts)
        self.assertIn("docs/MASTER_LOOP.md", state.artifacts)

    def test_nothing_is_invented(self):
        state = heuristic_state([{"role": "user", "content": "hello"}])
        self.assertEqual(state.decisions, [])
        self.assertEqual(state.artifacts, [])


class TestModelState(unittest.TestCase):
    def test_a_valid_model_state_is_used(self):
        payload = json.dumps({
            "goal": "ship the harness",
            "decisions": ["use BM25"],
            "open_questions": [],
            "artifacts": ["core/rag.py"],
            "next_action": "write tests",
            "notes": "",
        })

        def model(_messages):
            return payload

        state = model_state(model, TRANSCRIPT)
        self.assertEqual(state.goal, "ship the harness")
        self.assertEqual(state.decisions, ["use BM25"])

    def test_json_inside_prose_is_extracted(self):
        def model(_messages):
            return "Here is the state:\n" + json.dumps({"goal": "g", "decisions": []}) + "\nDone."

        state = model_state(model, TRANSCRIPT)
        self.assertEqual(state.goal, "g")

    def test_unparseable_output_falls_back_to_the_heuristic(self):
        def model(_messages):
            return "I could not do it."

        state = model_state(model, TRANSCRIPT)
        self.assertIn("Fix the failing test", state.goal)
        self.assertTrue(any("flat tool dialect" in d for d in state.decisions))

    def test_a_crashing_model_falls_back(self):
        def model(_messages):
            raise RuntimeError("model down")

        state = model_state(model, TRANSCRIPT)
        self.assertIn("Fix the failing test", state.goal)

    def test_previous_decisions_are_kept(self):
        previous = ConversationState(decisions=["old decision"])
        state = model_state(lambda m: json.dumps({"decisions": ["new"]}), TRANSCRIPT, previous)
        self.assertIn("old decision", state.decisions)
        self.assertIn("new", state.decisions)


class TestCompactor(StateTestCase):
    def test_compact_returns_state_plus_tail(self):
        comp = Compactor(self.path, keep_last=2)
        rebuilt = comp.compact(TRANSCRIPT)
        roles = [m["role"] for m in rebuilt]
        self.assertEqual(roles[0], "system")
        self.assertIn("conversation state", rebuilt[1]["content"])
        self.assertLessEqual(len(rebuilt), 4)

    def test_compact_keeps_the_recent_messages(self):
        comp = Compactor(self.path, keep_last=2)
        rebuilt = comp.compact(TRANSCRIPT)
        self.assertIn("run the gate and commit", rebuilt[-2]["content"])
        self.assertIn("kislap/core/loop.py", rebuilt[-1]["content"])

    def test_state_is_written_to_disk(self):
        comp = Compactor(self.path)
        comp.compact(TRANSCRIPT)
        self.assertTrue(os.path.exists(self.path))
        with open(self.path, encoding="utf-8") as fh:
            saved = json.load(fh)
        self.assertIn("Fix the failing test", saved["goal"])

    def test_state_survives_a_restart(self):
        comp = Compactor(self.path)
        comp.compact(TRANSCRIPT)
        # A brand-new object on the same path — as a new process would do.
        fresh = Compactor(self.path)
        restored = fresh.restore()
        self.assertEqual(len(restored), 1)
        self.assertIn("Fix the failing test", restored[0]["content"])
        self.assertIn("conversation state", restored[0]["content"])

    def test_restore_keeps_a_given_system_message(self):
        comp = Compactor(self.path)
        comp.compact(TRANSCRIPT)
        fresh = Compactor(self.path)
        restored = fresh.restore([{"role": "system", "content": "sys"}])
        self.assertEqual(restored[0]["role"], "system")
        self.assertEqual(restored[0]["content"], "sys")

    def test_restore_without_a_state_file_is_empty(self):
        fresh = Compactor(self.path)
        self.assertEqual(fresh.restore(), [])

    def test_load_returns_none_for_a_corrupt_file(self):
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write("{not json")
        self.assertIsNone(Compactor(self.path).load())

    def test_the_write_is_atomic(self):
        comp = Compactor(self.path)
        comp.compact(TRANSCRIPT)
        # No temp files left behind.
        leftovers = [n for n in os.listdir(os.path.dirname(self.path)) if n.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_consecutive_compactions_accumulate(self):
        comp = Compactor(self.path)
        comp.compact(TRANSCRIPT)
        comp.compact([
            {"role": "user", "content": "Decision: freeze the tokenizer decision."},
            {"role": "user", "content": "Next: publish the ADR"},
        ])
        self.assertTrue(any("flat tool dialect" in d for d in comp.state.decisions))
        self.assertTrue(any("freeze the tokenizer" in d for d in comp.state.decisions))
        self.assertIn("publish the adr", comp.state.next_action.lower())

    def test_needs_compaction(self):
        comp = Compactor(self.path)
        self.assertTrue(comp.needs_compaction(TRANSCRIPT, threshold_chars=10))
        self.assertFalse(comp.needs_compaction(TRANSCRIPT, threshold_chars=100000))
        self.assertFalse(comp.needs_compaction(TRANSCRIPT, threshold_chars=0))

    def test_keep_last_zero_keeps_only_the_state(self):
        comp = Compactor(self.path, keep_last=0)
        rebuilt = comp.compact(TRANSCRIPT)
        self.assertEqual(len(rebuilt), 2)  # system + state

    def test_negative_keep_last_is_refused(self):
        with self.assertRaises(ValueError):
            Compactor(self.path, keep_last=-1)

    def test_a_model_backed_compactor_uses_the_model(self):
        payload = json.dumps({"goal": "model written goal", "decisions": [],
                               "open_questions": [], "artifacts": [],
                               "next_action": "", "notes": ""})
        comp = Compactor(self.path, model=lambda m: payload)
        comp.compact(TRANSCRIPT)
        self.assertEqual(comp.state.goal, "model written goal")


class TestUnverifiedMarkers(unittest.TestCase):
    def test_detects_hedging(self):
        markers = unverified_markers("I think this probably works")
        self.assertIn("i think", markers)
        self.assertIn("probably", markers)

    def test_clean_text_has_no_markers(self):
        self.assertEqual(unverified_markers("The test passed on Tesla T4."), [])


if __name__ == "__main__":
    unittest.main()
