"""Contract tests for durable memory (kislap.core.memory).

Memory is trusted with the user's own facts, so the tests focus on the
properties that keep it honest: entries are typed, sourced and persisted;
retrieval is deterministic; a corrupt line cannot take the store down; and
recency nudges ranking without dominating it.
"""
import json
import os
import tempfile
import unittest

from kislap.core.memory import MEMORY_TYPES, MemoryEntry, MemoryStore


class MemoryTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "memory.jsonl")

    def tearDown(self):
        self.tmp.cleanup()


class TestMemoryStore(MemoryTestCase):
    def test_add_and_read(self):
        store = MemoryStore(self.path, now=1000.0)
        entry = store.add("The project is called Buntuan", type="fact", source="README")
        self.assertTrue(entry.id.startswith("mem_"))
        self.assertEqual(entry.type, "fact")
        self.assertEqual(entry.source, "README")
        self.assertEqual(len(store), 1)
        self.assertEqual(store.get(entry.id).text, "The project is called Buntuan")

    def test_empty_text_is_refused(self):
        store = MemoryStore(self.path)
        with self.assertRaises(ValueError):
            store.add("   ")

    def test_unknown_type_is_refused(self):
        store = MemoryStore(self.path)
        with self.assertRaises(ValueError):
            store.add("something", type="gossip")
        for t in MEMORY_TYPES:
            store.add(f"entry for {t}", type=t)

    def test_confidence_is_clamped(self):
        store = MemoryStore(self.path)
        self.assertEqual(store.add("x", confidence=5.0).confidence, 1.0)
        self.assertEqual(store.add("y", confidence=-2.0).confidence, 0.0)

    def test_entries_are_filtered_by_type(self):
        store = MemoryStore(self.path)
        store.add("a decision", type="decision")
        store.add("a fact", type="fact")
        self.assertEqual(len(store.entries()), 2)
        self.assertEqual(len(store.entries(type="decision")), 1)

    def test_persists_to_disk(self):
        store = MemoryStore(self.path, now=5.0)
        store.add("durable fact", type="fact", source="test")
        reloaded = MemoryStore(self.path)
        self.assertEqual(len(reloaded), 1)
        self.assertEqual(reloaded.entries()[0].text, "durable fact")
        self.assertEqual(reloaded.entries()[0].source, "test")

    def test_file_is_jsonl(self):
        store = MemoryStore(self.path)
        store.add("one")
        store.add("two")
        with open(self.path, encoding="utf-8") as fh:
            lines = [l for l in fh.read().splitlines() if l.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[0])["text"], "one")

    def test_a_corrupt_line_is_skipped_not_fatal(self):
        store = MemoryStore(self.path)
        store.add("good one")
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write('{"broken": \n')
        reloaded = MemoryStore(self.path)
        self.assertEqual(len(reloaded), 1)

    def test_remove_rewrites_the_file(self):
        store = MemoryStore(self.path)
        entry = store.add("temporary")
        self.assertTrue(store.remove(entry.id))
        self.assertFalse(store.remove(entry.id))
        self.assertEqual(len(MemoryStore(self.path)), 0)

    def test_ids_are_unique(self):
        store = MemoryStore(self.path, now=42.0)
        a = store.add("same text")
        b = store.add("same text")
        self.assertNotEqual(a.id, b.id)


class TestMemoryRetrieval(MemoryTestCase):
    def setUp(self):
        super().setUp()
        self.store = MemoryStore(self.path, now=1000.0)
        self.store.add("The tokenizer bake-off selected bpe64k vocabulary", type="decision")
        self.store.add("The user prefers concise answers without preamble", type="preference")
        self.store.add("The artifact is artifacts/kislap-tokenizer-loss/report.json",
                       type="artifact", source="report")

    def test_search_finds_the_relevant_entry(self):
        hits = self.store.search("which vocabulary did the bake-off choose")
        self.assertTrue(hits)
        best = self.store.get(hits[0].doc_id)
        self.assertIn("bpe64k", best.text)

    def test_search_is_type_filtered(self):
        hits = self.store.search("prefers concise answers", types=["preference"])
        self.assertEqual(len(hits), 1)
        self.assertEqual(self.store.get(hits[0].doc_id).type, "preference")

    def test_unknown_type_filter_returns_nothing(self):
        self.assertEqual(self.store.search("tokenizer", types=["nope"]), [])

    def test_non_matching_query_returns_nothing(self):
        self.assertEqual(self.store.search("photosynthesis in chloroplasts"), [])

    def test_deterministic_order(self):
        a = [h.doc_id for h in self.store.search("the")]
        b = [h.doc_id for h in self.store.search("the")]
        self.assertEqual(a, b)

    def test_recency_breaks_a_tie(self):
        # Two identical entries: the newer one must win, because the recency
        # factor is what breaks a BM25 tie.
        store = MemoryStore(self.path, now=1000.0)
        old = store.add("The tokenizer bake-off selected bpe64k vocabulary", type="decision")
        newer = MemoryStore(self.path, now=1001.0)
        new = newer.add("The tokenizer bake-off selected bpe64k vocabulary", type="decision")
        view = MemoryStore(self.path, now=1001.0)
        hits = view.search("tokenizer bake-off bpe64k vocabulary")
        self.assertEqual(hits[0].doc_id, new.id)
        self.assertNotEqual(hits[0].doc_id, old.id)

    def test_recency_boost_is_bounded(self):
        store = MemoryStore(self.path, now=1000.0)
        store.add("tokenizer bpe64k vocabulary", type="decision")
        fresh = MemoryStore(self.path, now=1000.0).search("tokenizer bpe64k")[0].score
        ancient = MemoryStore(self.path, now=1000.0 + 10 ** 9).search("tokenizer bpe64k")[0].score
        self.assertGreater(fresh, ancient)
        self.assertLessEqual(fresh / ancient, 1.25 + 1e-9)

    def test_prompt_block_lists_entries_with_sources(self):
        block = self.store.prompt_block("artifact")
        self.assertIn("Relevant memory:", block)
        self.assertIn("report.json", block)

    def test_prompt_block_is_empty_without_a_match(self):
        self.assertEqual(self.store.prompt_block("photosynthesis"), "")


class TestMemoryEntry(unittest.TestCase):
    def test_json_round_trip(self):
        entry = MemoryEntry(id="m1", type="fact", text="t", source="s",
                            confidence=0.5, timestamp=1.0, tags=["x"])
        again = MemoryEntry.from_json(entry.to_json())
        self.assertEqual(again.to_json(), entry.to_json())

    def test_bad_fields_are_repaired(self):
        entry = MemoryEntry.from_json({"id": "m1", "text": "t", "confidence": "abc",
                                       "timestamp": None, "tags": "notalist"})
        self.assertEqual(entry.confidence, 1.0)
        self.assertEqual(entry.timestamp, 0.0)
        self.assertEqual(entry.tags, [])

    def test_line_is_valid_json(self):
        entry = MemoryEntry(id="m1", type="fact", text="t")
        self.assertEqual(json.loads(entry.to_line())["id"], "m1")


if __name__ == "__main__":
    unittest.main()
