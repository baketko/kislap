"""Tests for the smoke BPE: lossless roundtrip, compression, determinism."""
import unittest
from pathlib import Path

from kislap.data.bpe import train_bpe

CORPUS_PATH = (
    Path(__file__).resolve().parent.parent
    / "kislap"
    / "data"
    / "samples"
    / "smoke_corpus.txt"
)


class TestBPE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = CORPUS_PATH.read_text(encoding="utf-8")
        cls.model = train_bpe(cls.text, num_merges=300, min_freq=2)

    def test_roundtrip_including_multibyte(self):
        sample = "Kumusta ka, Kislap? Mabuhay! 🌩️\ndef add(a, b):\n    return a + b\n"
        ids = self.model.encode(sample)
        self.assertEqual(self.model.decode(ids), sample)

    def test_vocab_size(self):
        self.assertEqual(len(self.model), 256 + len(self.model.merges))
        self.assertGreater(len(self.model.merges), 10)

    def test_compression(self):
        ids = self.model.encode(self.text)
        self.assertLess(len(ids), len(self.text.encode("utf-8")))

    def test_deterministic(self):
        again = train_bpe(self.text, num_merges=300, min_freq=2)
        self.assertEqual(self.model.merges, again.merges)

    def test_empty_text(self):
        m = train_bpe("", num_merges=10)
        self.assertEqual(len(m), 256)
        self.assertEqual(m.encode(""), [])
        self.assertEqual(m.decode([]), "")


if __name__ == "__main__":
    unittest.main()
