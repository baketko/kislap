"""Tests for scripts/verify_corpus.py — the pre-run corpus consistency gate.

The build is seven independent jobs. Nothing makes them agree except this
check, so each way they could silently disagree gets a test: a different
tokenizer, a different ``job_count``, a missing or extra slice, and a manifest
whose own arithmetic does not hold.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    path = ROOT / "scripts" / "verify_corpus.py"
    spec = importlib.util.spec_from_file_location("verify_corpus", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["verify_corpus"] = module
    spec.loader.exec_module(module)
    return module


verify = _load()

SHA = "5e8267ac007fd2d4"


def manifest(job, count=3, train=1000, val=10, sha=SHA, vocab=32000):
    files = [{"path": f"train_j{job}_00000.bin", "kind": "train",
              "bytes": train * 2, "tokens": train, "sha256": "00"}]
    if val:
        files.append({"path": f"val/val_j{job}_00000.bin", "kind": "val",
                      "bytes": val * 2, "tokens": val, "sha256": "01"})
    return {"job_index": job, "job_count": count, "tokenizer_sha256": sha,
            "vocab_size": vocab, "train_tokens": train, "val_tokens": val,
            "shards": 1, "files": files}


def corpus(count=3, **kw):
    return {f"j{j}": manifest(j, count=count, **kw) for j in range(count)}


class TestConsistent(unittest.TestCase):
    def test_three_agreeing_slices_pass(self):
        summary, problems = verify.check_manifests(corpus())
        self.assertEqual(problems, [])
        self.assertEqual(summary["slices"], 3)
        self.assertEqual(summary["job_count"], 3)
        self.assertEqual(summary["train_tokens"], 3000)
        self.assertEqual(summary["val_tokens"], 30)
        self.assertEqual([r["slice"] for r in summary["rows"]], ["j0", "j1", "j2"])

    def test_no_slices_is_a_problem_not_a_pass(self):
        summary, problems = verify.check_manifests({})
        self.assertEqual(summary["slices"], 0)
        self.assertTrue(problems)


class TestDisagreement(unittest.TestCase):
    def test_a_different_tokenizer_is_named(self):
        slices = corpus()
        slices["j2"]["tokenizer_sha256"] = "deadbeefdeadbeef"
        _, problems = verify.check_manifests(slices)
        joined = " ".join(problems)
        self.assertIn("different tokenizers", joined)
        self.assertIn("5e8267ac007f", joined)

    def test_a_missing_slice_is_named(self):
        slices = corpus()
        del slices["j1"]
        _, problems = verify.check_manifests(slices)
        self.assertTrue(any("['j1']" in p and "absent" in p for p in problems))

    def test_an_extra_slice_is_named(self):
        slices = corpus()
        slices["j3"] = manifest(3, count=3)
        _, problems = verify.check_manifests(slices)
        self.assertTrue(any("['j3']" in p and "exist" in p for p in problems))

    def test_disagreeing_job_count_is_named(self):
        slices = corpus()
        slices["j2"]["job_count"] = 7
        _, problems = verify.check_manifests(slices)
        self.assertTrue(any("job_count" in p for p in problems))

    def test_a_slice_with_no_tokens_is_a_problem(self):
        slices = corpus()
        slices["j0"].update(train_tokens=0, files=[], val_tokens=10)
        _, problems = verify.check_manifests(slices)
        self.assertTrue(any("j0: no training tokens" in p for p in problems))


class TestArithmetic(unittest.TestCase):
    def test_manifest_that_does_not_add_up_is_a_problem(self):
        slices = corpus()
        slices["j1"]["train_tokens"] = 999        # files still say 1000
        _, problems = verify.check_manifests(slices)
        self.assertTrue(any("j1: files sum to 1000" in p for p in problems))

    def test_a_non_uint16_byte_count_is_a_problem(self):
        slices = corpus()
        slices["j0"]["files"][0]["bytes"] = 1234   # 1234 // 2 != 1000
        _, problems = verify.check_manifests(slices)
        self.assertTrue(any("tokens != bytes/2" in p for p in problems))

    def test_a_short_corpus_is_reported_against_the_target(self):
        _, problems = verify.check_manifests(corpus(), target=3050)
        self.assertEqual(problems, [])
        _, problems = verify.check_manifests(corpus(), target=40000)
        self.assertTrue(any("off the 40,000 target" in p for p in problems))

    def test_the_band_tolerates_quota_rounding(self):
        # 3 slices x 1000 = 3000 against 3060 is 1.96 % — inside the band.
        _, problems = verify.check_manifests(corpus(), target=3060)
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
