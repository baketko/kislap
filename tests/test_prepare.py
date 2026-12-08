"""The corpus builder's provenance contract, checked without a dataset reader.

``prepare.py`` imports ``datasets``/``numpy``/``tokenizers`` at module scope
and pip-installs them when missing, so the on-device suite must never import
it. Everything here reads the file as *source* instead — which is also how
``.github/workflows/tokenize.yml`` reads ``MIX`` out of it.

Two silent-drift bugs are pinned:

* the workflow's ``shuffle_buffer`` default diverging from the kernel's
  ``KISLAP_SHUFFLE_BUFFER`` default (audit C6: the old 10 000-row default
  OOM-killed five English runners), and
* a slice no longer recording *which* reader and shuffle setting produced
  it (audit C13: ``datasets>=3`` changed buffer behaviour, so a rebuild
  under the same tokenizer SHA can be a different corpus).
"""
import ast
import importlib.metadata
import os
import re
import unittest
from pathlib import Path
from unittest import mock

from kislap.testkit import clean_tmp, make_tmp
from kislap.train import hf_slice

ROOT = Path(__file__).resolve().parents[1]
PREPARE = ROOT / "kislap/train/kernels/pilot_data/prepare.py"
WORKFLOW = ROOT / ".github/workflows/tokenize.yml"

PROVENANCE_KEYS = {"versions", "shuffle_buffer"}


def _source():
    return PREPARE.read_text(encoding="utf-8")


def _assign(tree, name):
    return next(
        n for n in tree.body
        if isinstance(n, ast.Assign)
        and any(getattr(t, "id", "") == name for t in n.targets)
    )


def _library_versions():
    """Exec just the function — it needs only ``importlib.metadata``."""
    source = _source()
    tree = ast.parse(source)
    node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "library_versions"
    )
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(PREPARE), "exec"),
         namespace)
    return namespace["library_versions"]


class TestWorkflowAgreesWithKernel(unittest.TestCase):
    def test_shuffle_default_is_the_same_in_both_places(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        m = re.search(r"shuffle_buffer:.*?default:\s*\"(-?\d+)\"", workflow, re.S)
        self.assertIsNotNone(m, "no shuffle_buffer default in the workflow")
        kernel = re.search(
            r'KISLAP_SHUFFLE_BUFFER",\s*"(-?\d+)"', _source())
        self.assertIsNotNone(kernel, "no KISLAP_SHUFFLE_BUFFER default")
        self.assertEqual(
            m.group(1), kernel.group(1),
            "the workflow and the kernel disagree on the shuffle buffer: the "
            "workflow always passes its value, so the kernel default is dead "
            "code unless they match")
        # 0 is not an arbitrary choice: it is the setting the 4B corpus was
        # built with after the buffer killed five runners (audit C6).
        self.assertEqual(m.group(1), "0")


class TestMetaRecordsProvenance(unittest.TestCase):
    def meta_keys(self):
        tree = ast.parse(_source())
        # `meta = {...}` inside main()
        node = next(
            n for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict)
            and any(getattr(t, "id", "") == "meta" for t in n.targets)
        )
        return {ast.literal_eval(k): v for k, v in zip(node.value.keys,
                                                      node.value.values)}

    def test_meta_carries_versions_and_shuffle_buffer(self):
        keys = self.meta_keys()
        self.assertLessEqual(PROVENANCE_KEYS, set(keys))

    def test_versions_comes_from_library_versions(self):
        keys = self.meta_keys()
        node = keys["versions"]
        self.assertIsInstance(node, ast.Call)
        self.assertEqual(getattr(node.func, "id", ""), "library_versions")

    def test_shuffle_buffer_is_the_setting_actually_used(self):
        node = self.meta_keys()["shuffle_buffer"]
        self.assertIsInstance(node, ast.Name)
        self.assertEqual(node.id, "SHUFFLE_BUFFER")
        # ...and that name is the env-derived setting, not a copy.
        self.assertTrue(any(
            isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", "") == "SHUFFLE_BUFFER"
            for n in ast.parse(_source()).body))


class TestLibraryVersions(unittest.TestCase):
    def test_reports_the_reader_tokenizer_and_writers(self):
        out = _library_versions()()
        self.assertEqual(set(out), {"datasets", "tokenizers", "numpy",
                                    "pyarrow", "huggingface-hub"})
        for name, value in out.items():
            self.assertTrue(value is None or isinstance(value, str), name)

    def test_a_missing_package_is_none_not_an_error(self):
        def fake(name):
            if name == "datasets":
                raise importlib.metadata.PackageNotFoundError(name)
            return "1.2.3"

        with mock.patch.object(importlib.metadata, "version", fake):
            out = _library_versions()()
        self.assertIsNone(out["datasets"])
        self.assertEqual(out["numpy"], "1.2.3")


class TestManifestPassesProvenance(unittest.TestCase):
    def setUp(self):
        self.tmp = make_tmp()

    def tearDown(self):
        clean_tmp(self.tmp)

    def test_versions_and_shuffle_buffer_reach_the_hub_manifest(self):
        os.makedirs(os.path.join(self.tmp, "train"), exist_ok=True)
        with open(os.path.join(self.tmp, "train", "s_00000.bin"), "wb") as fh:
            fh.write(b"\x01\x00" * 50)
        meta = {"job_index": 3, "job_count": 7,
                "versions": {"datasets": "4.2.0", "tokenizers": "0.21.0"},
                "shuffle_buffer": 0}
        manifest = hf_slice.build_manifest(Path(self.tmp), meta=meta)
        self.assertEqual(manifest["versions"], meta["versions"])
        self.assertEqual(manifest["shuffle_buffer"], 0)

    def test_an_old_slice_without_provenance_still_publishes(self):
        # The 4B corpus predates these fields; None means "not recorded".
        os.makedirs(os.path.join(self.tmp, "train"), exist_ok=True)
        with open(os.path.join(self.tmp, "train", "s_00000.bin"), "wb") as fh:
            fh.write(b"\x01\x00" * 50)
        manifest = hf_slice.build_manifest(Path(self.tmp), meta={})
        self.assertIsNone(manifest["versions"])
        self.assertIsNone(manifest["shuffle_buffer"])
        self.assertEqual(manifest["train_tokens"], 50)


if __name__ == "__main__":
    unittest.main()
