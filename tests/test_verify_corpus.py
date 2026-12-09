"""Tests for the cross-slice corpus consistency gate.

The build is seven independent jobs. Nothing makes them agree except this
check, so each way they could silently disagree gets a test: a different
tokenizer, a different ``job_count``, a missing or extra slice, a missing
slice whose upload died, a slice filed under the wrong directory, and a
manifest whose own arithmetic does not hold.

The logic lives in ``kislap/train/corpus_check.py`` so that
``hf_corpus.fetch_corpus`` and ``scripts/verify_corpus.py`` run the same
code; this suite imports the library module directly.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.train.corpus_check import (  # noqa: E402
    check_manifests,
    merge_meta,
    meta_url,
    needs_meta,
)

SHA = "5e8267ac007fd2d4"


def manifest(job, count=3, train=1000, val=10, sha=SHA, vocab=32000,
             **extra):
    files = [{"path": f"train_j{job}_00000.bin", "kind": "train",
              "bytes": train * 2, "tokens": train, "sha256": "00"}]
    if val:
        files.append({"path": f"val/val_j{job}_00000.bin", "kind": "val",
                      "bytes": val * 2, "tokens": val, "sha256": "01"})
    return {"job_index": job, "job_count": count, "tokenizer_sha256": sha,
            "vocab_size": vocab, "train_tokens": train, "val_tokens": val,
            "shards": 1, "files": files, **extra}


def corpus(count=3, **kw):
    return {f"j{j}": manifest(j, count=count, **kw) for j in range(count)}


class TestConsistent(unittest.TestCase):
    def test_three_agreeing_slices_pass(self):
        summary, problems = check_manifests(corpus())
        self.assertEqual(problems, [])
        self.assertEqual(summary["slices"], 3)
        self.assertEqual(summary["job_count"], 3)
        self.assertEqual(summary["train_tokens"], 3000)
        self.assertEqual(summary["val_tokens"], 30)
        self.assertEqual([r["slice"] for r in summary["rows"]], ["j0", "j1", "j2"])

    def test_no_slices_is_a_problem_not_a_pass(self):
        summary, problems = check_manifests({})
        self.assertEqual(summary["slices"], 0)
        self.assertTrue(problems)

    def test_a_subset_is_allowed_when_the_caller_asks_for_one(self):
        slices = corpus()
        del slices["j2"]
        _, problems = check_manifests(slices, require_complete=False)
        self.assertEqual(problems, [])


class TestDisagreement(unittest.TestCase):
    def test_a_different_tokenizer_is_named(self):
        slices = corpus()
        slices["j2"]["tokenizer_sha256"] = "deadbeefdeadbeef"
        _, problems = check_manifests(slices)
        joined = " ".join(problems)
        self.assertIn("different tokenizers", joined)
        self.assertIn("5e8267ac007f", joined)

    def test_a_missing_slice_is_named(self):
        slices = corpus()
        del slices["j1"]
        _, problems = check_manifests(slices)
        self.assertTrue(any("['j1']" in p and "absent" in p for p in problems))

    def test_an_extra_slice_is_named(self):
        slices = corpus()
        slices["j3"] = manifest(3, count=3)
        _, problems = check_manifests(slices)
        self.assertTrue(any("['j3']" in p and "exist" in p for p in problems))

    def test_disagreeing_job_count_is_named(self):
        slices = corpus()
        slices["j2"]["job_count"] = 7
        _, problems = check_manifests(slices)
        self.assertTrue(any("job_count" in p for p in problems))

    def test_no_job_count_is_a_problem(self):
        """Without a count, a slice whose upload died looks like a design."""
        slices = corpus()
        for m in slices.values():
            m.pop("job_count")
        _, problems = check_manifests(slices)
        self.assertTrue(any("no usable job_count" in p for p in problems))

    def test_a_slice_with_no_tokens_is_a_problem(self):
        slices = corpus()
        slices["j0"].update(train_tokens=0, files=[], val_tokens=10)
        _, problems = check_manifests(slices)
        self.assertTrue(any("j0: no training tokens" in p for p in problems))

    def test_a_slice_filed_under_the_wrong_index_is_a_problem(self):
        slices = corpus()
        slices["j1"]["job_index"] = 2
        _, problems = check_manifests(slices)
        self.assertTrue(any("j1: manifest says job_index=2" in p
                            for p in problems))

    def test_a_shard_count_that_disagrees_with_the_file_list_is_a_problem(self):
        slices = corpus()
        slices["j0"]["shards"] = 9
        _, problems = check_manifests(slices)
        self.assertTrue(any("j0: manifest says 9 shards" in p
                            for p in problems))


class TestArithmetic(unittest.TestCase):
    def test_manifest_that_does_not_add_up_is_a_problem(self):
        slices = corpus()
        slices["j1"]["train_tokens"] = 999        # files still say 1000
        _, problems = check_manifests(slices)
        self.assertTrue(any("j1: files sum to 1000" in p for p in problems))

    def test_a_non_uint16_byte_count_is_a_problem(self):
        slices = corpus()
        slices["j0"]["files"][0]["bytes"] = 1234   # 1234 // 2 != 1000
        _, problems = check_manifests(slices)
        self.assertTrue(any("tokens != bytes/2" in p for p in problems))

    def test_a_short_corpus_is_reported_against_the_target(self):
        _, problems = check_manifests(corpus(), target=3001)
        self.assertEqual(problems, [])
        _, problems = check_manifests(corpus(), target=40000)
        self.assertTrue(any("off the 40,000 target" in p for p in problems))

    def test_the_band_is_tighter_than_one_source(self):
        # 3 slices x 1000 = 3000. The old ±2 % band passed 3060 (2.0 % off)
        # — but 2 % of the 4 B corpus is ~80 M tokens, the size of one whole
        # source, so a missing source's worth of tokens passed the gate
        # (audit F2). 0.1 % is 3 tokens here.
        _, problems = check_manifests(corpus(), target=3003)
        self.assertEqual(problems, [])
        _, problems = check_manifests(corpus(), target=3060)
        self.assertTrue(any("off the 3,060 target" in p for p in problems))

    def test_the_target_defaults_to_what_the_manifests_declare(self):
        slices = {n: manifest(int(n[1:]), global_target_tokens=3000)
                  for n in ("j0", "j1", "j2")}
        summary, problems = check_manifests(slices)
        self.assertEqual(problems, [])
        self.assertEqual(summary["target"], 3000)

    def test_a_slice_short_of_its_own_quota_is_named(self):
        # The aggregate can look fine while one slice is short (another ran
        # long): this is the check an aggregate band cannot make.
        slices = corpus()
        slices["j0"].update(train_tokens=1500, files=[
            {"path": "train_j0_00000.bin", "kind": "train", "bytes": 3000,
             "tokens": 1500, "sha256": "00"},
            {"path": "val/val_j0_00000.bin", "kind": "val", "bytes": 20,
             "tokens": 10, "sha256": "01"}])
        slices["j0"]["target_tokens"] = 1000
        _, problems = check_manifests(slices, target=3500)
        self.assertTrue(any("j0: 1,500 train tokens is 50.00% off its 1,000"
                            in p for p in problems))


class TestProvenanceBackfill(unittest.TestCase):
    """R1: the 4 B corpus's manifests carry no build targets — its meta.json does.

    ``build_manifest`` only started copying ``target_tokens`` /
    ``global_target_tokens`` into the manifest after the corpus was published,
    so on the real corpus the per-slice quota check and the total check were
    both skipped while the verifier still printed "OK: every slice agrees".
    The evidence lives in the ``meta.json`` uploaded in the same commit.
    """

    def test_a_manifest_with_no_targets_needs_meta(self):
        self.assertTrue(needs_meta(manifest(0)))
        self.assertFalse(needs_meta(
            manifest(0, target_tokens=1000, global_target_tokens=3000)))

    def test_merge_fills_only_the_absent_fields(self):
        m = manifest(0)
        merge_meta(m, {"target_tokens": 1000, "global_target_tokens": 3000})
        self.assertEqual(m["target_tokens"], 1000)
        self.assertEqual(m["global_target_tokens"], 3000)
        # A stated value is never overwritten: a manifest that disagrees with
        # its meta.json must surface, not be papered over.
        stated = manifest(0, target_tokens=999)
        merge_meta(stated, {"target_tokens": 1000})
        self.assertEqual(stated["target_tokens"], 999)

    def test_merge_ignores_a_non_integer_meta_value(self):
        m = manifest(0)
        merge_meta(m, {"target_tokens": "1000"})
        self.assertIsNone(m.get("target_tokens"))

    def test_an_uncompared_corpus_says_so_instead_of_passing_silently(self):
        summary, problems = check_manifests(corpus())
        self.assertEqual(problems, [])
        self.assertFalse(summary["target_checked"])
        self.assertFalse(summary["quotas_checked"])

    def test_backfilled_targets_are_actually_compared(self):
        slices = corpus()
        for m in slices.values():
            merge_meta(m, {"target_tokens": 1000, "global_target_tokens": 3000})
        summary, problems = check_manifests(slices)
        self.assertEqual(problems, [])
        self.assertTrue(summary["target_checked"])
        self.assertTrue(summary["quotas_checked"])
        self.assertEqual(summary["target"], 3000)

    def test_the_meta_url_is_the_sibling_of_the_manifest(self):
        self.assertEqual(
            meta_url("https://h.example", "o/r", "main", "j3"),
            "https://h.example/datasets/o/r/resolve/main/slices/j3/meta.json")


class TestOneImplementation(unittest.TestCase):
    """The CLI and the downloader must run the *same* check (audit F1).

    A verifier that only exists as a script someone remembers to run is a
    verifier that never runs. Both entry points import the library module;
    nothing is allowed to re-implement the rules.
    """

    def test_both_entry_points_import_the_shared_check(self):
        for rel in ("scripts/verify_corpus.py", "kislap/train/hf_corpus.py"):
            source = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("check_manifests", source, rel)
            self.assertIn("corpus_check", source, rel)

    def test_the_script_does_not_redefine_the_rules(self):
        source = (ROOT / "scripts" / "verify_corpus.py").read_text(
            encoding="utf-8")
        self.assertNotIn("def check_manifests", source)
        self.assertNotIn("tokenizer_sha256) > 1", source)


if __name__ == "__main__":
    unittest.main()

