"""Contract tests for the BM25 index (kislap.core.textindex).

The index is the retrieval engine under both memory and RAG, so its
properties matter: deterministic ordering, no hits for a non-matching
query, sensible behaviour on an empty corpus, and a ranking that actually
reflects term overlap.
"""
import unittest

from kislap.core.textindex import BM25Index, rank, tokenize


class TestTokenize(unittest.TestCase):
    def test_lowercases_and_splits(self):
        self.assertEqual(tokenize("Magandang Umaga, Ka!"), ["magandang", "umaga", "ka"])

    def test_keeps_filipino_accents(self):
        self.assertEqual(tokenize("ñoño á é í ó ú"), ["ñoño", "á", "é", "í", "ó", "ú"])

    def test_empty(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize(None or ""), [])

    def test_digits_count(self):
        self.assertEqual(tokenize("GPT-4 model"), ["gpt", "4", "model"])


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index()
        self.index.add("a", "the project uses a kaggle pipeline for training")
        self.index.add("b", "the model has swiglu and grouped query attention")
        self.index.add("c", "sulat ng isang liham sa tagalog")

    def test_empty_index_searches_to_nothing(self):
        self.assertEqual(BM25Index().search("anything"), [])

    def test_match_is_found(self):
        hits = self.index.search("kaggle training")
        self.assertTrue(hits)
        self.assertEqual(hits[0].doc_id, "a")

    def test_no_overlap_scores_zero(self):
        self.assertEqual(self.index.search("quantum chromodynamics"), [])

    def test_ranking_is_deterministic(self):
        first = self.index.search("the project model")
        second = self.index.search("the project model")
        self.assertEqual([h.doc_id for h in first], [h.doc_id for h in second])

    def test_ties_break_on_doc_id(self):
        index = BM25Index()
        index.add("z", "same words here")
        index.add("a", "same words here")
        hits = index.search("same words")
        self.assertEqual([h.doc_id for h in hits], ["a", "z"])

    def test_rare_terms_weigh_more(self):
        # "swiglu" is in one doc only; "the" is in two → the rare term wins.
        hits = self.index.search("swiglu the")
        self.assertEqual(hits[0].doc_id, "b")

    def test_doc_id_filter(self):
        hits = self.index.search("the", k=5, allowed={"b"})
        self.assertTrue(hits)
        self.assertTrue(all(h.doc_id == "b" for h in hits))

    def test_empty_filter_returns_nothing(self):
        self.assertEqual(self.index.search("the", allowed=set()), [])

    def test_k_zero_returns_nothing(self):
        self.assertEqual(self.index.search("the", k=0), [])

    def test_remove(self):
        self.assertTrue(self.index.remove("a"))
        self.assertFalse(self.index.remove("a"))
        self.assertEqual(len(self.index), 2)
        self.assertNotIn("a", self.index.doc_ids)

    def test_len_and_avg(self):
        self.assertEqual(len(self.index), 3)
        self.assertGreater(self.index.avg_doc_len, 0)

    def test_idf_never_negative(self):
        for term in ("the", "swiglu", "nothing"):
            self.assertGreaterEqual(self.index.idf(term), 0.0)

    def test_bad_parameters_are_refused(self):
        with self.assertRaises(ValueError):
            BM25Index(k1=-1)
        with self.assertRaises(ValueError):
            BM25Index(b=2.0)

    def test_hit_to_json(self):
        hit = self.index.search("kaggle")[0]
        blob = hit.to_json()
        self.assertEqual(blob["doc_id"], "a")
        self.assertIn("score", blob)


class TestRank(unittest.TestCase):
    def test_ranks_by_position(self):
        texts = ["apples and oranges", "bananas and apples"]
        ranked = rank(texts, "apples")
        self.assertEqual(ranked[0][0], 0)


if __name__ == "__main__":
    unittest.main()
