"""Tests for Kaggle job tooling: token auth, metadata, CLI driver (stubbed)."""
import json
import os
import stat
import subprocess
import sys
import unittest
from pathlib import Path

from kislap.sandbox.t0 import run
from kislap.train import jobs
from kislap.testkit import clean_tmp, make_tmp

VALID = "KGAT_" + "a1b2c3d4" * 4  # 32 hex chars
ROOT = Path(__file__).resolve().parent.parent


class _Vault(dict):
    def get(self, name, default=None):
        return super().get(name, default)


def _ok(cmd, **kwargs):
    return subprocess.CompletedProcess(cmd, 0, stdout="done", stderr="")


class TestAuth(unittest.TestCase):
    def test_validate_token(self):
        self.assertEqual(jobs.validate_token(VALID), VALID)
        for bad in ("", "KGAT_short", "nvapi-abc", "KGAT_" + "z" * 32):
            with self.assertRaises(jobs.KaggleJobError):
                jobs.validate_token(bad)

    def test_install_access_token(self):
        tmp = make_tmp()
        try:
            path = os.path.join(tmp, ".kaggle", "access_token")
            jobs.install_access_token("  " + VALID + "\n", path=path)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read().strip(), VALID)
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        finally:
            clean_tmp(tmp)

    def test_resolve_owner(self):
        self.assertEqual(
            jobs.resolve_owner(env={"KISLAP_KAGGLE_USER": " kuya "}), "kuya"
        )
        self.assertEqual(
            jobs.resolve_owner(vault=_Vault(kaggle_username="kuya2"), env={}), "kuya2"
        )
        self.assertIsNone(jobs.resolve_owner(vault=_Vault(), env={}))


class TestMetadata(unittest.TestCase):
    def test_build_metadata(self):
        meta = jobs.build_metadata(
            owner="caasi", slug="kislap-smoke", code_file="smoke.py", title="Kislap Smoke"
        )
        self.assertEqual(meta["id"], "caasi/kislap-smoke")
        self.assertEqual(meta["title"], "Kislap Smoke")
        self.assertTrue(meta["enable_internet"])
        self.assertFalse(meta["enable_gpu"])
        self.assertFalse(meta["enable_tpu"])
        self.assertTrue(meta["is_private"])
        self.assertEqual(meta["kernel_type"], "script")

    def test_build_metadata_validation(self):
        with self.assertRaises(jobs.KaggleJobError):
            jobs.build_metadata(owner="", slug="x", code_file="c.py", title="Hello")
        with self.assertRaises(jobs.KaggleJobError):
            jobs.build_metadata(owner="a", slug="x", code_file="", title="Hello")
        with self.assertRaises(jobs.KaggleJobError):
            jobs.build_metadata(owner="a", slug="x", code_file="c.py", title="no")

    def test_accelerator_is_one_switch(self):
        # Kaggle's accelerator is a single radio button. A metadata dict that
        # asks for both is not a valid request; refusing here keeps the
        # backend from silently choosing one.
        meta = jobs.build_metadata(
            owner="caasi", slug="kislap-tpu-probe", code_file="run.py",
            title="Kislap TPU Probe", enable_tpu=True,
        )
        self.assertTrue(meta["enable_tpu"])
        self.assertFalse(meta["enable_gpu"])
        with self.assertRaises(jobs.KaggleJobError):
            jobs.build_metadata(
                owner="caasi", slug="kislap-tpu-probe", code_file="run.py",
                title="Kislap TPU Probe", enable_gpu=True, enable_tpu=True,
            )

    def test_write_job_folder(self):
        tmp = make_tmp()
        try:
            meta = jobs.build_metadata(
                owner="caasi", slug="kislap-smoke", code_file="smoke.py", title="Kislap Smoke"
            )
            jobs.write_job_folder(tmp, "print('hi')\n", meta)
            with open(os.path.join(tmp, "kernel-metadata.json"), encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["id"], "caasi/kislap-smoke")
            with open(os.path.join(tmp, "smoke.py"), encoding="utf-8") as f:
                self.assertEqual(f.read(), "print('hi')\n")
        finally:
            clean_tmp(tmp)


class TestCliDriver(unittest.TestCase):
    def test_run_cli_success_and_argv(self):
        captured = {}

        def runner(cmd, **kwargs):
            captured["cmd"] = list(cmd)
            captured["kwargs"] = kwargs
            return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

        out = jobs.run_cli(["kernels", "status", "a/b"], runner=runner, timeout=5)
        self.assertEqual(out, "ok")
        self.assertEqual(
            captured["cmd"], [sys.executable, "-m", "kaggle", "kernels", "status", "a/b"]
        )

    def test_run_cli_failure(self):
        def runner(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom\n")

        with self.assertRaises(jobs.KaggleJobError) as ctx:
            jobs.run_cli(["kernels", "status", "a/b"], runner=runner, timeout=5)
        self.assertIn("boom", str(ctx.exception))

    def test_run_cli_missing_cli(self):
        def runner(cmd, **kwargs):
            raise FileNotFoundError("no kaggle")

        with self.assertRaises(jobs.KaggleJobError):
            jobs.run_cli(["kernels", "status", "a/b"], runner=runner, timeout=5)

    def test_run_cli_timeout(self):
        def runner(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, 5)

        with self.assertRaises(jobs.KaggleJobError):
            jobs.run_cli(["kernels", "push", "-p", "/x"], runner=runner, timeout=5)

    def test_high_level_wrappers(self):
        calls = []

        def runner(cmd, **kwargs):
            calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        jobs.push_kernel("/job", runner=runner)
        jobs.kernel_status("u/k", runner=runner)
        jobs.kernel_output("u/k", "/out", runner=runner)
        self.assertTrue(any("push" in c for c in calls[0]))
        self.assertTrue(any("status" in c for c in calls[1]))
        self.assertTrue(any("output" in c for c in calls[2]))
        self.assertIn("-p", calls[2])


class TestBundle(unittest.TestCase):
    def test_module_name_from_path(self):
        self.assertEqual(jobs.module_name_from_path("kislap/config.py"), "kislap.config")
        self.assertEqual(
            jobs.module_name_from_path("kislap/train/pretrain.py"), "kislap.train.pretrain"
        )

    def test_bundle_runs_end_to_end(self):
        main_code = (
            "from kislap.train.pretrain import wsd_lr\n"
            "print('BUNDLE_OK', round(wsd_lr(0, 100, 10, 0.2, 0.01), 6))\n"
        )
        bundled = jobs.bundle_sources(
            main_code,
            [
                "kislap/config.py",
                "kislap/train/model_torch.py",
                "kislap/train/pretrain.py",
            ],
            root=str(ROOT),
        )
        tmp = make_tmp()
        try:
            path = os.path.join(tmp, "bundle.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(bundled)
            r = run([sys.executable, path], timeout=90)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("BUNDLE_OK 0.001", r.stdout)
        finally:
            clean_tmp(tmp)


    def test_a_relative_import_between_bundled_modules_works(self):
        # A bundled module must keep its package context: with ``__package__``
        # unset the import system treats the module itself as the package and
        # ``from .b import VALUE`` asks for ``pkg.a.b`` (audit P13). Only
        # ``a.py`` is listed — ``b.py`` must be pulled in from its import, not
        # from a hand-maintained list (audit P14).
        tmp = make_tmp()
        try:
            os.makedirs(os.path.join(tmp, "pkg"))
            with open(os.path.join(tmp, "pkg", "b.py"), "w", encoding="utf-8") as f:
                f.write("VALUE = 42\n")
            with open(os.path.join(tmp, "pkg", "a.py"), "w", encoding="utf-8") as f:
                f.write("from .b import VALUE\n\ndef get():\n    return VALUE\n")
            bundled = jobs.bundle_sources(
                "from pkg.a import get\nprint('REL_OK', get())\n",
                ["pkg/a.py"],
                root=tmp,
            )
            self.assertIn("VALUE = 42", bundled)
            path = os.path.join(tmp, "rel.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(bundled)
            r = run([sys.executable, path], timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("REL_OK 42", r.stdout)
        finally:
            clean_tmp(tmp)

    def test_local_imports_reads_both_spellings(self):
        source = (
            "from .hf_hub import open_stream\n"
            "from kislap.train.corpus_check import check_manifests\n"
            "def f():\n"
            "    from .ckpt_hub import restore\n"
            "    return restore\n"
        )
        self.assertEqual(
            jobs._local_imports(source, "kislap.train.hf_corpus", ROOT),
            ["kislap.train.hf_hub", "kislap.train.corpus_check",
             "kislap.train.ckpt_hub"],
        )

    def test_the_real_corpus_modules_bundle_and_import(self):
        # The pilot died on this exact import: hf_corpus -> corpus_check was
        # in a function body and missing from the Makefile's list (P14).
        bundled = jobs.bundle_sources(
            "import kislap.train.hf_corpus\n"
            "import kislap.train.corpus_check\n"
            "print('CORPUS_OK', kislap.train.corpus_check.BYTES_PER_TOKEN)\n",
            ["kislap/train/hf_corpus.py"],
            root=str(ROOT),
        )
        tmp = make_tmp()
        try:
            path = os.path.join(tmp, "corpus_bundle.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(bundled)
            r = run([sys.executable, path], timeout=90)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("CORPUS_OK 2", r.stdout)
        finally:
            clean_tmp(tmp)


if __name__ == "__main__":
    unittest.main()
