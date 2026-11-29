"""Contract tests for RAG (kislap.core.rag).

RAG's promise is that a retrieved claim can be *checked*. These tests pin
the three parts that make that true: chunks cover the document, retrieval
finds the relevant chunk, and every retrieved chunk carries a citation
handle that resolves back to a source and a position.
"""
import unittest

from kislap.core.rag import RagIndex, chunk_text, digest_text

DOC_A = (
    "Kislap is a Filipino/English edge language model project. "
    "The corpus mixes English 50%, Filipino 20%, code 25% and math 5%. "
    "The tokenizer was chosen by validation bits per byte, not by compression."
)

DOC_B = (
    "Ang model ay Filipino at English. "
    "Ginamit ang validation bits per byte para pumili ng tokenizer. "
    "Hindi ito isang Llama model."
)


class TestChunking(unittest.TestCase):
    def test_short_document_is_one_chunk(self):
        chunks = chunk_text("one small document", "src")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].source, "src")
        self.assertEqual(chunks[0].position, 0)

    def test_empty_text_gives_no_chunks(self):
        self.assertEqual(chunk_text("   ", "src"), [])

    def test_paragraphs_become_chunks(self):
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        chunks = chunk_text(text, "src")
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c.position for c in chunks], [0, 1, 2])

    def test_long_paragraph_is_split(self):
        text = "word " * 2000
        chunks = chunk_text(text, "src", max_chars=500, overlap=50)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 500)

    def test_overlap_is_kept_between_chunks(self):
        text = "word " * 2000
        chunks = chunk_text(text, "src", max_chars=500, overlap=100)
        # The tail of chunk 0 appears at the head of chunk 1.
        self.assertTrue(chunks[1].text.startswith(chunks[0].text[-100:].strip()[:40]))

    def test_invalid_parameters_are_refused(self):
        with self.assertRaises(ValueError):
            chunk_text("x", "src", max_chars=0)
        with self.assertRaises(ValueError):
            chunk_text("x", "src", max_chars=100, overlap=100)
        with self.assertRaises(ValueError):
            chunk_text("x", "src", overlap=-1)

    def test_chunk_ids_are_stable(self):
        a = chunk_text(DOC_A, "src")
        b = chunk_text(DOC_A, "src")
        self.assertEqual([c.id for c in a], [c.id for c in b])

    def test_digest_changes_with_content(self):
        self.assertNotEqual(digest_text("a"), digest_text("b"))
        self.assertEqual(digest_text("a"), digest_text("a"))


class TestRagIndex(unittest.TestCase):
    def setUp(self):
        self.index = RagIndex()
        self.index.add_document("notes.md", DOC_A)
        self.index.add_document("notes-tagalog.md", DOC_B)

    def test_documents_are_indexed(self):
        self.assertEqual(len(self.index), 2)
        self.assertEqual(self.index.sources(), ["notes-tagalog.md", "notes.md"])
        self.assertGreaterEqual(self.index.chunk_count, 2)

    def test_source_is_required(self):
        with self.assertRaises(ValueError):
            self.index.add_document("", "text")

    def test_retrieval_finds_the_relevant_chunk(self):
        chunks = self.index.search("how was the tokenizer chosen")
        self.assertTrue(chunks)
        self.assertIn("bits per byte", chunks[0].text)

    def test_non_matching_query_returns_nothing(self):
        self.assertEqual(self.index.search("photosynthesis in chloroplasts"), [])

    def test_source_filter(self):
        chunks = self.index.search("Filipino English", sources=["notes-tagalog.md"])
        self.assertTrue(chunks)
        self.assertTrue(all(c.source == "notes-tagalog.md" for c in chunks))

    def test_re_adding_replaces_the_document(self):
        self.index.add_document("notes.md", "A completely different document now.")
        chunks = self.index.search("bits per byte")
        self.assertTrue(all(c.source != "notes.md" or "different" in c.text for c in chunks))
        self.assertEqual(len(self.index), 2)

    def test_remove_document(self):
        self.assertTrue(self.index.remove_document("notes.md"))
        self.assertFalse(self.index.remove_document("notes.md"))
        self.assertEqual(len(self.index), 1)

    def test_citations_resolve(self):
        chunks = self.index.search("tokenizer")
        table = self.index.citations(chunks)
        self.assertTrue(table)
        for citation, meta in table.items():
            self.assertIn("#", citation)
            self.assertIn("source", meta)
            self.assertIn("position", meta)
            self.assertTrue(meta["digest"])

    def test_citation_handle_is_source_and_position(self):
        chunks = self.index.search("tokenizer")
        chunk = chunks[0]
        self.assertEqual(chunk.citation, f"{chunk.source}#{chunk.position}")
        self.assertIn(chunk.citation, self.index.prompt_block(chunks))

    def test_prompt_block_carries_the_handles(self):
        block, chunks = self.index.context_for("tokenizer")
        self.assertIn("Context (cite", block)
        for chunk in chunks:
            self.assertIn(chunk.citation, block)

    def test_prompt_block_is_empty_without_a_match(self):
        self.assertEqual(self.index.prompt_block([]), "")

    def test_search_is_deterministic(self):
        a = [c.id for c in self.index.search("Filipino tokenizer")]
        b = [c.id for c in self.index.search("Filipino tokenizer")]
        self.assertEqual(a, b)

    def test_to_json_lists_documents(self):
        docs = self.index.to_json()
        self.assertEqual(len(docs), 2)
        self.assertIn("digest", docs[0])


if __name__ == "__main__":
    unittest.main()
