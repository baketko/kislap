"""Static checks for Kaggle kernel scripts (compile + layout conventions).

The kernels themselves run on Kaggle (torch/datasets/tokenizers), so the local
guarantee is: they at least compile, and each kernel folder has exactly one
code file that the runner can find.
"""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestLongCtxProbeStatic(unittest.TestCase):
    """The probe must respect the project's provenance + long-context rules."""

    def setUp(self):
        self.src = (ROOT / "kislap" / "train" / "kernels" / "longctx_probe"
                    / "run.py").read_text(encoding="utf-8")

    def test_module_compiles(self):
        compile(self.src, "longctx_probe.py", "exec")

    def test_checkpoint_load_is_weights_only(self):
        self.assertIn("weights_only=True", self.src)

    def test_sha_pin_required(self):
        self.assertIn("KISLAP_CKPT_SHA256", self.src)
        self.assertIn("mismatch", self.src)

    def test_long_lengths_use_the_proven_path(self):
        # The D5 rule: at >=16k the probe must force the chunked backend
        # and disable native GQA — otherwise it measures the OOM, not the
        # model.
        self.assertIn('"chunked" if length >= 16384', self.src)
        self.assertIn("use_gqa_sdpa=False if length >= 16384", self.src)

    def test_filler_is_real_text_not_noise(self):
        # Random-token filler is out-of-distribution; the probe must fill
        # its haystack from the val shards.
        self.assertIn("fromfile", self.src)
        self.assertIn("uint16", self.src)


if __name__ == "__main__":
    unittest.main()
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNELS = ROOT / "kislap" / "train" / "kernels"


class TestKernels(unittest.TestCase):
    def test_kernels_compile(self):
        files = sorted(KERNELS.glob("*/*.py"))
        self.assertTrue(files, "no kernel scripts found")
        for f in files:
            source = f.read_text(encoding="utf-8")
            compile(source, str(f), "exec")  # raises SyntaxError if broken

    def test_single_code_file_per_kernel(self):
        dirs = sorted(p for p in KERNELS.iterdir() if p.is_dir())
        self.assertTrue(dirs, "no kernel folders found")
        for d in dirs:
            py = sorted(d.glob("*.py"))
            self.assertEqual(len(py), 1, f"{d.name} must contain exactly one .py")

    def test_runner_targets_exist(self):
        # imports and pure helpers must be constructible without network
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "kaggle_run", ROOT / "scripts" / "kaggle_run.py"
        )
        module = importlib.util.module_from_spec(spec)
        # Only load the module (imports kislap.*) — do not run main().
        assert spec.loader is not None
        spec.loader.exec_module(module)
        self.assertTrue(hasattr(module, "main"))


if __name__ == "__main__":
    unittest.main()
