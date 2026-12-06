"""Tests for scripts/upload_shards.py — the corpus-slice uploader.

No network here: the Hub client is exercised elsewhere (tests/test_hf_hub.py).
What matters locally is the part that can silently corrupt a multi-gigabyte
build: which files are payload, which are holdout, what the manifest claims,
and that an empty directory is an error rather than a green no-op.
"""
import hashlib
import importlib.util
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from kislap.testkit import clean_tmp, make_tmp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    path = os.path.join(ROOT, "scripts", "upload_shards.py")
    spec = importlib.util.spec_from_file_location("upload_shards", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["upload_shards"] = module
    spec.loader.exec_module(module)
    return module


upload_shards = _load()

from kislap.train import hf_slice  # noqa: E402 — needs ROOT on sys.path


def _write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)


class TestManifestInputs(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmp()

    def tearDown(self):
        clean_tmp(self.tmp)

    def test_manifest_records_a_verifiable_digest(self):
        # The digest is the only thing that lets a resumed session tell a
        # truncated shard from a good one, so it must be the real one.
        data = b"kislap" * 1000
        _write(os.path.join(self.tmp, "train_j0_00000.bin"), data)
        manifest = hf_slice.build_manifest(Path(self.tmp))
        entry = manifest["files"][0]
        self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(entry["bytes"], len(data))
        self.assertEqual(entry["tokens"], len(data) // 2)

    def test_collect_separates_the_holdout_from_train(self):
        _write(os.path.join(self.tmp, "train_j0_00000.bin"), b"\x01\x00" * 8)
        _write(os.path.join(self.tmp, "train_j0_00001.bin"), b"\x02\x00" * 4)
        _write(os.path.join(self.tmp, "val", "val_j0_00000.bin"), b"\x03\x00" * 2)
        _write(os.path.join(self.tmp, "meta.json"), b"{}")
        train, val = hf_slice.collect_payloads(Path(self.tmp))
        self.assertEqual([p.name for p in train],
                         ["train_j0_00000.bin", "train_j0_00001.bin"])
        self.assertEqual([p.name for p in val], ["val_j0_00000.bin"])

    def test_dry_run_reports_the_mixture_and_uploads_nothing(self):
        _write(os.path.join(self.tmp, "train_j3_00000.bin"), b"\x00\x00" * 10)
        _write(os.path.join(self.tmp, "val", "val_j3_00000.bin"), b"\x00\x00" * 4)
        _write(os.path.join(self.tmp, "meta.json"), json.dumps(
            {"job_index": 3, "job_count": 7, "tokenizer_sha256": "ab",
             "vocab_size": 32000}).encode())
        out = io.StringIO()
        argv = sys.argv
        sys.argv = ["upload_shards.py", self.tmp, "--repo", "o/n", "--dry-run"]
        try:
            with redirect_stdout(out):
                code = upload_shards.main()
        finally:
            sys.argv = argv
        self.assertEqual(code, 0)
        report = json.loads(out.getvalue().split("dry run")[0])
        self.assertEqual(report["shards"], 1)
        self.assertEqual(report["train_tokens"], 10)
        self.assertEqual(report["val_tokens"], 4)
        self.assertEqual(report["job_index"], 3)
        self.assertEqual(report["job_count"], 7)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "manifest.json")))

    def test_an_empty_directory_is_an_error(self):
        # The "the build silently produced nothing" failure class: it must
        # not return success, because the caller would then believe a slice
        # exists.
        out = io.StringIO()
        argv = sys.argv
        sys.argv = ["upload_shards.py", self.tmp, "--repo", "o/n", "--dry-run"]
        try:
            with redirect_stdout(out):
                code = upload_shards.main()
        finally:
            sys.argv = argv
        self.assertEqual(code, 2)
        self.assertIn("no train *.bin", out.getvalue())

    def test_a_val_only_directory_is_also_empty(self):
        _write(os.path.join(self.tmp, "val", "val_00000.bin"), b"\x00\x00")
        argv = sys.argv
        sys.argv = ["upload_shards.py", self.tmp, "--repo", "o/n", "--dry-run"]
        try:
            with redirect_stdout(io.StringIO()):
                code = upload_shards.main()
        finally:
            sys.argv = argv
        self.assertEqual(code, 2)


class TestUploadBatching(unittest.TestCase):
    """The slice must cost **one** Hub commit, not one per file.

    The Hub counts commit creation (HTTP 429 at 128 per repo per hour), and
    the 4 B corpus build exhausted that with a per-file loop: seven jobs x
    nine files. This pins the fix at the uploader, where the file list is
    known.
    """

    def setUp(self):
        self.tmp = make_tmp()

    def tearDown(self):
        clean_tmp(self.tmp)

    def _run(self):
        calls = {}

        class _FakeHub:
            def __init__(self, token):
                calls["token"] = token

            def create_repo(self, repo, *, repo_type="model", private=True):
                calls["repo"] = (repo, repo_type, private)

            def upload_paths(self, repo, items, **kwargs):
                calls["items"] = list(items)
                calls["kwargs"] = kwargs
                return {"success": True}

        argv, hub = sys.argv, upload_shards.HfHub
        os.environ["HF_TOKEN"] = "hf_test"
        sys.argv = ["upload_shards.py", self.tmp, "--repo", "o/n",
                    "--prefix", "slices/j1"]
        upload_shards.HfHub = _FakeHub
        try:
            with redirect_stdout(io.StringIO()):
                code = upload_shards.main()
        finally:
            upload_shards.HfHub = hub
            sys.argv = argv
            os.environ.pop("HF_TOKEN", None)
        return code, calls

    def test_payload_meta_and_manifest_share_one_commit(self):
        _write(os.path.join(self.tmp, "train_j1_00000.bin"), b"\x01\x00" * 5)
        _write(os.path.join(self.tmp, "val", "val_j1_00000.bin"), b"\x02\x00" * 2)
        _write(os.path.join(self.tmp, "meta.json"), b"{}")
        code, calls = self._run()
        self.assertEqual(code, 0)
        self.assertEqual([p for _, p in calls["items"]],
                         ["slices/j1/train_j1_00000.bin",
                          "slices/j1/val/val_j1_00000.bin",
                          "slices/j1/meta.json",
                          "slices/j1/manifest.json"])
        self.assertEqual(calls["kwargs"]["repo_type"], "dataset")
        self.assertEqual(calls["repo"], ("o/n", "dataset", True))
        # The manifest is written by the uploader, before the commit.
        manifest = json.loads(
            (Path(self.tmp) / "manifest.json").read_text())
        self.assertEqual(manifest["train_tokens"], 5)
        self.assertEqual(manifest["val_tokens"], 2)
        self.assertEqual(manifest["prefix"], "slices/j1")



class TestOneImplementation(unittest.TestCase):
    """The Kaggle kernel publishes with the same code as this CLI.

    The slice rules (one commit per slice, manifest last, val counted apart)
    were learned expensively; a second copy would have to learn them again.
    ``is`` is the cheapest possible pin that there is only one copy.
    """

    def test_the_cli_shares_the_publishers_with_the_kernel(self):
        self.assertIs(upload_shards.upload_manifest, hf_slice.upload_manifest)
        self.assertIs(upload_shards.build_manifest, hf_slice.build_manifest)


if __name__ == "__main__":
    unittest.main()
