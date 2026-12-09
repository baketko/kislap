"""Regression tests for the pilot kernel's data-directory resolution.

**The bug this file exists for (audit finding A32).** The first real pilot
run asked for ``KISLAP_DATA_DIR=.../tokens/bpe64k``. That path did not
exist on the Kaggle mount, the kernel *warned* and fell through to a
heuristic, and the heuristic picked ``bpe32k`` — because the 32k corpus has
more bytes for the same text than the 64k one. The run then trained a
**64k-vocabulary model on 32k-tokenizer data** and reported success.

Two rules now prevent it, and these tests pin them:

1. an explicit ``KISLAP_DATA_DIR`` that does not exist is **fatal** — never
   a fallback to a different corpus;
2. when several tokenizers' corpora are attached, the one whose vocabulary
   matches the model is chosen, and if none matches the run fails rather
   than guessing.
"""
import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNEL = ROOT / "kislap" / "train" / "kernels" / "pilot_train" / "train_pilot.py"


def _load_kernel():
    spec = importlib.util.spec_from_file_location("train_pilot", KERNEL)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


kernel = _load_kernel()


class DataDirTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._old_env = dict(os.environ)
        os.environ.pop("KISLAP_DATA_DIR", None)
        os.environ.pop("KISLAP_ALLOW_ANY_DATA_DIR", None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._old_env)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_corpus(self, name, shards=1, val=False, meta_vocab=None):
        """Create a fake tokenized corpus directory."""
        directory = os.path.join(self.tmp, name)
        os.makedirs(directory, exist_ok=True)
        for i in range(shards):
            path = os.path.join(directory, f"train_{i:05d}.bin")
            with open(path, "wb") as fh:
                fh.write(b"\x00" * 1024)
        if val:
            os.makedirs(os.path.join(directory, "val"), exist_ok=True)
            with open(os.path.join(directory, "val", "val_00000.bin"), "wb") as fh:
                fh.write(b"\x00" * 256)
        if meta_vocab is not None:
            with open(os.path.join(directory, "meta.json"), "w", encoding="utf-8") as fh:
                json.dump({"vocab_size": meta_vocab}, fh)
        return directory


class TestExplicitDataDir(DataDirTestCase):
    def test_existing_explicit_dir_wins(self):
        wanted = self.make_corpus("tokens/bpe64k")
        other = self.make_corpus("tokens/bpe32k", shards=4)
        os.environ["KISLAP_DATA_DIR"] = wanted
        data_dir, error = kernel.resolve_data_dir(model_vocab=64000,
                                                 roots=(self.tmp,))
        self.assertEqual(data_dir, wanted)
        self.assertIsNone(error)
        self.assertNotEqual(data_dir, other)

    def test_missing_explicit_dir_is_fatal(self):
        """THE REGRESSION: a missing explicit path must not fall back."""
        self.make_corpus("tokens/bpe32k", shards=4)
        os.environ["KISLAP_DATA_DIR"] = os.path.join(self.tmp, "tokens", "bpe64k")
        data_dir, error = kernel.resolve_data_dir(model_vocab=64000,
                                                 roots=(self.tmp,))
        self.assertIsNone(data_dir)
        self.assertIsNotNone(error)
        self.assertIn("KISLAP_DATA_DIR", error)
        self.assertIn("refusing", error)


class TestDisambiguation(DataDirTestCase):
    def test_single_candidate_is_used(self):
        only = self.make_corpus("tokens/bpe64k")
        data_dir, error = kernel.resolve_data_dir(model_vocab=64000, roots=(self.tmp,))
        self.assertEqual(data_dir, only)
        self.assertIsNone(error)

    def test_vocab_match_wins_among_several(self):
        self.make_corpus("tokens/bpe32k")
        self.make_corpus("tokens/bpe48k")
        wanted = self.make_corpus("tokens/bpe64k")
        data_dir, error = kernel.resolve_data_dir(model_vocab=64000, roots=(self.tmp,))
        self.assertEqual(data_dir, wanted)
        self.assertIsNone(error)

    def test_no_vocab_match_is_an_error_not_a_guess(self):
        self.make_corpus("tokens/bpe32k")
        self.make_corpus("tokens/bpe48k")
        data_dir, error = kernel.resolve_data_dir(model_vocab=64000, roots=(self.tmp,))
        self.assertIsNone(data_dir)
        self.assertIn("ambiguous", error)
        self.assertIn("bpe32k", error)
        self.assertIn("bpe48k", error)

    def test_allow_any_picks_deterministically(self):
        # Neither directory names a tokenizer, so there is no mismatch to
        # catch — allow_any simply refuses to guess.
        self.make_corpus("corpusA")
        self.make_corpus("corpusB")
        os.environ["KISLAP_ALLOW_ANY_DATA_DIR"] = "1"
        first, error = kernel.resolve_data_dir(model_vocab=64000, roots=(self.tmp,))
        second, _ = kernel.resolve_data_dir(model_vocab=64000, roots=(self.tmp,))
        self.assertIsNone(error)
        self.assertEqual(first, second)

    def test_allow_any_does_not_relax_the_mismatch_check(self):
        # The escape hatch is for ambiguity, not for a wrong corpus.
        self.make_corpus("tokens/bpe32k")
        self.make_corpus("tokens/bpe48k")
        os.environ["KISLAP_ALLOW_ANY_DATA_DIR"] = "1"
        data_dir, error = kernel.resolve_data_dir(model_vocab=64000, roots=(self.tmp,))
        self.assertIsNone(data_dir)
        self.assertIn("vocabulary", error)

    def test_no_candidates_is_an_error(self):
        data_dir, error = kernel.resolve_data_dir(model_vocab=64000, roots=(self.tmp,))
        self.assertIsNone(data_dir)
        self.assertIn("no .bin shards", error)

    def test_val_dirs_are_never_candidates(self):
        self.make_corpus("tokens/bpe64k", val=True)
        candidates = kernel.discover_candidate_dirs(roots=(self.tmp,))
        self.assertTrue(candidates)
        for candidate in candidates:
            self.assertNotEqual(os.path.basename(candidate.rstrip("/")), "val")


class TestVocabGuard(DataDirTestCase):
    def test_meta_json_vocab_is_read(self):
        directory = self.make_corpus("corpus", meta_vocab=64000)
        self.assertEqual(kernel._tokenizer_vocab_hint(directory), 64000)
        self.assertIsNotNone(directory)

    def test_directory_name_is_the_fallback_hint(self):
        directory = self.make_corpus("tokens/bpe48k")
        self.assertEqual(kernel._tokenizer_vocab_hint(directory), 48000)

    def test_meta_json_wins_over_the_name(self):
        directory = self.make_corpus("tokens/bpe48k", meta_vocab=64000)
        self.assertEqual(kernel._tokenizer_vocab_hint(directory), 64000)

    def test_mismatched_vocab_is_fatal(self):
        self.make_corpus("corpus", meta_vocab=32000)
        data_dir, error = kernel.resolve_data_dir(model_vocab=64000, roots=(self.tmp,))
        self.assertIsNone(data_dir)
        self.assertIn("vocabulary", error)
        self.assertIn("32000", error)
        self.assertIn("64000", error)

    def test_unknown_vocab_is_allowed(self):
        # "unknown" is not "wrong": a corpus without a hint is not a mismatch.
        directory = self.make_corpus("corpus")
        data_dir, error = kernel.resolve_data_dir(model_vocab=64000, roots=(self.tmp,))
        self.assertEqual(data_dir, directory)
        self.assertIsNone(error)


class TestValDir(DataDirTestCase):
    def test_val_inside_wins(self):
        data_dir = self.make_corpus("tokens/bpe64k", val=True)
        self.assertEqual(kernel.find_val_dir(data_dir),
                         os.path.join(data_dir, "val"))

    def test_val_beside_is_used_when_there_is_no_inner_val(self):
        data_dir = self.make_corpus("tokens/bpe64k")
        os.makedirs(os.path.join(self.tmp, "tokens", "val"), exist_ok=True)
        self.assertEqual(kernel.find_val_dir(data_dir),
                         os.path.join(self.tmp, "tokens", "val"))

    def test_no_val_directory(self):
        data_dir = self.make_corpus("tokens/bpe64k")
        self.assertIsNone(kernel.find_val_dir(data_dir))


class TestModelVocab(unittest.TestCase):
    def test_pilot_preset_vocab(self):
        self.assertEqual(kernel.model_vocab_for("pilot"), 32000)

    def test_config_json_wins(self):
        vocab = kernel.model_vocab_for("pilot", json.dumps({"vocab_size": 32000}))
        self.assertEqual(vocab, 32000)

    def test_broken_config_json_is_none(self):
        self.assertIsNone(kernel.model_vocab_for("pilot", "{not json"))


class TestValSamplePlan(unittest.TestCase):
    """R3: bytes/token must be measured over the whole val mixture.

    A sliced build flattens one val shard per slice into ``val/``. The
    original code decoded ``shards[0]`` only, so the corpus's bytes-per-token
    was one slice's (4.1503) instead of the mixture's (3.9840).
    """

    def test_a_single_shard_is_read_from_its_middle(self):
        plan = kernel.val_sample_plan([1_000_000], 65536)
        self.assertEqual(plan, [(0, (1_000_000 - 65536) // 2, 65536)])

    def test_every_shard_contributes_proportionally(self):
        sizes = [1_000_000] * 7
        plan = kernel.val_sample_plan(sizes, 65536)
        self.assertEqual(sorted(i for i, _, _ in plan), list(range(7)))
        self.assertEqual(sum(c for _, _, c in plan), 65536)
        for _, _, count in plan:
            self.assertLessEqual(abs(count - 65536 // 7), 2)
            self.assertLess(count, 65536)  # the old first-shard-only sample

    def test_a_tiny_shard_contributes_its_proportional_share(self):
        # Reading it whole would over-weight a slice that has nothing to say;
        # the point of the fix is weighting, not coverage for its own sake.
        sizes = [4_000_000] + [1_000] * 6
        plan = kernel.val_sample_plan(sizes, 65536)
        by_index = {i: (o, c) for i, o, c in plan}
        self.assertEqual(by_index[1], (491, 17))
        self.assertEqual(sum(c for _, _, c in plan), 65536)

    def test_a_corpus_smaller_than_the_budget_is_read_whole(self):
        plan = kernel.val_sample_plan([100, 250], 65536)
        self.assertEqual(plan, [(0, 0, 100), (1, 0, 250)])

    def test_no_tokens_means_no_plan(self):
        self.assertEqual(kernel.val_sample_plan([0, 0], 65536), [])

    def test_a_count_never_exceeds_its_shard(self):
        sizes = [10, 100_000, 3, 250_000]
        for index, _, count in kernel.val_sample_plan(sizes, 65536):
            self.assertLessEqual(count, sizes[index])


if __name__ == "__main__":
    unittest.main()
