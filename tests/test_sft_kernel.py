"""The SFT kernel's pure parts: corpus loading, dedup, class/teacher mix.

These run on the phone (no torch, no numpy) because the interesting
decisions — what gets deduplicated, what a corpus says about itself — are
data decisions, not training decisions. The shard writer is exercised with a
fake ``numpy`` because the real one is Kaggle-only.
"""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

KERNEL = Path(__file__).resolve().parent.parent / "kislap" / "train" / "kernels" / "sft" / "run.py"


def _load_kernel():
    spec = importlib.util.spec_from_file_location("kislap_sft_kernel", KERNEL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeNumpy:
    """Just enough of numpy for ``tokenize_file`` to run on the phone."""

    uint16 = "uint16"

    class ndarray:
        def __init__(self, ids, dtype=None):
            self._ids = list(ids)

        def tofile(self, path):
            Path(path).write_bytes(bytes(self._ids))

    @staticmethod
    def array(ids, dtype=None):
        return FakeNumpy.ndarray(ids, dtype)


class TestLoadTrajectories(unittest.TestCase):
    def setUp(self):
        self.kernel = _load_kernel()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, name, lines):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as handle:
            for line in lines:
                handle.write(json.dumps(line) + "\n")
        return path

    def test_loads_records_with_rendered_text(self):
        path = self._write("a.jsonl", [{"text": "<|bos|>x", "class": "agentic_task"}])
        self.assertEqual(len(self.kernel.load_trajectories([path])), 1)

    def test_skips_a_record_without_rendered_text(self):
        # A trajectory the SFT set builder refused must never become a
        # training row: the factory writes nothing for it, but a hand-edited
        # file could still carry one.
        path = self._write("a.jsonl", [{"class": "agentic_task"}])
        self.assertEqual(self.kernel.load_trajectories([path]), [])

    def test_skips_invalid_json_without_losing_the_rest(self):
        path = os.path.join(self.tmp.name, "bad.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("{not json\n")
            handle.write(json.dumps({"text": "ok"}) + "\n")
        self.assertEqual(len(self.kernel.load_trajectories([path])), 1)

    def test_order_is_file_order(self):
        first = self._write("a.jsonl", [{"text": "one"}, {"text": "two"}])
        second = self._write("b.jsonl", [{"text": "three"}])
        loaded = self.kernel.load_trajectories([first, second])
        self.assertEqual([r["text"] for r in loaded], ["one", "two", "three"])


class TestWriteTokenFile(unittest.TestCase):
    def setUp(self):
        self.kernel = _load_kernel()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_deduplicates_identical_trajectories(self):
        path = os.path.join(self.tmp.name, "corpus.txt")
        written = self.kernel.write_token_file(
            [{"text": "same"}, {"text": "same"}, {"text": "other"}], path)
        self.assertEqual(written, 2)
        self.assertEqual(Path(path).read_text().count("same"), 1)

    def test_documents_are_separated_by_a_blank_line(self):
        path = os.path.join(self.tmp.name, "corpus.txt")
        self.kernel.write_token_file([{"text": "a"}, {"text": "b"}], path)
        self.assertEqual(Path(path).read_text(), "a\n\nb\n\n")

    def test_no_extra_eos_is_appended(self):
        # render() already ends every trajectory with the template's own
        # <|eos|>; a second one would be a boundary the wire never sends.
        path = os.path.join(self.tmp.name, "corpus.txt")
        self.kernel.write_token_file([{"text": "<|assistant|>hi<|eos|>"}], path)
        text = Path(path).read_text()
        self.assertEqual(text.count("<|eos|>"), 1)


class TestTokenizeFile(unittest.TestCase):
    def setUp(self):
        self.kernel = _load_kernel()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_one_shard_per_document_and_windows_never_straddle(self):
        kernel = self.kernel
        # tokenize_file imports numpy locally; substitute a fake so the test
        # runs where numpy does not exist (the phone, and CI without it).
        real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

        def fake_import(name, *args, **kwargs):
            if name == "numpy":
                return FakeNumpy
            return real_import(name, *args, **kwargs)

        text_path = os.path.join(self.tmp.name, "corpus.txt")
        Path(text_path).write_text("alpha beta\n\ngamma delta\n", encoding="utf-8")
        out_dir = os.path.join(self.tmp.name, "shards")

        class _Tok:
            def encode(self, text, add_special_tokens=False):
                return [ord(c) % 250 for c in text]

        if isinstance(__builtins__, dict):
            __builtins__["__import__"] = fake_import
        else:
            __builtins__.__import__ = fake_import
        try:
            sizes = kernel.tokenize_file(text_path, _Tok(), out_dir)
        finally:
            if isinstance(__builtins__, dict):
                __builtins__["__import__"] = real_import
            else:
                __builtins__.__import__ = real_import

        shards = sorted(os.listdir(out_dir))
        self.assertEqual(len(shards), 2, "one shard per document")
        self.assertEqual(len(sizes), 2)
        # A shard is exactly its document: a training window cannot cross a
        # document boundary, which would teach one conversation's answer
        # from another conversation's question.
        for shard in shards:
            self.assertGreater(os.path.getsize(os.path.join(out_dir, shard)), 0)


if __name__ == "__main__":
    unittest.main()