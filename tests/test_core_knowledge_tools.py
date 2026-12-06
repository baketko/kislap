"""Tools for RAG and durable memory: the capability was library-only."""
import os
import tempfile
import unittest

from kislap.core.knowledge_tools import (
    register_memory_tools, register_rag_tools,
)
from kislap.core.memory import MemoryStore
from kislap.core.rag import RagIndex
from kislap.core.tools import ToolCall, ToolRegistry
from kislap.core.verify import Verifier


class TestRagTools(unittest.TestCase):
    def setUp(self):
        self.index = RagIndex()
        self.index.add_document(
            "spec.md", "The vocabulary is 32k byte-level BPE (ADR 0006).")
        self.index.add_document("todo.md", "buy milk")
        self.verifier = Verifier()
        self.registry = ToolRegistry()
        register_rag_tools(self.registry, self.index, self.verifier)

    def test_the_tool_is_registered(self):
        self.assertEqual(self.registry.names(), ["search_docs"])

    def test_a_hit_records_a_real_check(self):
        result = self.registry.dispatch(ToolCall(
            "search_docs", {"query": "vocabulary size"}))
        self.assertTrue(result.ok)
        self.assertIn("32k", result.content)
        checks = self.verifier.checks
        self.assertTrue(checks, "a retrieval is a check that ran")
        self.assertTrue(all(checks.values()))

    def test_every_returned_handle_resolves(self):
        # What makes Verified Mode meaningful: the citation table is filled
        # at the moment of the call, so an answer citing one of these is
        # checkable and an invented one is flagged.
        result = self.registry.dispatch(ToolCall(
            "search_docs", {"query": "vocabulary"}))
        import json
        first = json.loads(result.content.splitlines()[0])
        self.assertIn("citation", first)
        self.assertIn(first["citation"], self.verifier.citations)

    def test_an_empty_search_is_a_recorded_failing_check(self):
        # The search still ran — that is the check — and it found nothing.
        # The honest answer says so; the check records the miss rather than
        # pretending a retrieval happened.
        result = self.registry.dispatch(ToolCall(
            "search_docs", {"query": "zzzznotpresent"}))
        self.assertTrue(result.ok)
        self.assertEqual(result.content, "no documents matched")
        checks = self.verifier.checks
        self.assertTrue(checks, "a retrieval is a check that ran")
        self.assertFalse(all(checks.values()),
                         "an empty retrieval must not look like a hit")


class TestMemoryTools(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(os.path.join(self.tmp.name, "m.jsonl"))
        self.verifier = Verifier()
        self.registry = ToolRegistry()
        register_memory_tools(self.registry, self.store, self.verifier)

    def test_both_tools_are_registered(self):
        self.assertEqual(sorted(self.registry.names()), ["recall", "remember"])

    def test_remember_round_trips_through_disk(self):
        result = self.registry.dispatch(ToolCall("remember", {
            "text": "the pilot trained with batch 8", "type": "fact"}))
        self.assertTrue(result.ok)
        checks = self.verifier.checks
        self.assertTrue(checks)
        self.assertTrue(all(checks.values()))
        # And it really is on disk: a fresh store sees it.
        reloaded = MemoryStore(os.path.join(self.tmp.name, "m.jsonl"))
        self.assertEqual(reloaded.load(), 1)

    def test_recall_finds_what_was_stored(self):
        self.registry.dispatch(ToolCall("remember", {
            "text": "the pilot trained with batch 8", "type": "fact"}))
        result = self.registry.dispatch(ToolCall(
            "recall", {"query": "pilot batch"}))
        self.assertTrue(result.ok)
        self.assertIn("batch 8", result.content)
        self.assertTrue(all(self.verifier.checks.values()))

    def test_an_unknown_type_is_refused(self):
        result = self.registry.dispatch(ToolCall("remember", {
            "text": "x", "type": "wild_guess"}))
        self.assertFalse(result.ok)
        self.assertIn("wild_guess", result.error)

    def test_recall_never_deletes(self):
        # A model that can delete its own memory can hide its own mistakes;
        # deletion is a developer action.
        self.assertNotIn("forget", self.registry.names())
