"""Tests for the pretraining module's pure parts (LR schedule)."""
import importlib
import unittest

from kislap.train.pretrain import wsd_lr


class TestWsdLr(unittest.TestCase):
    def test_warmup_is_linear(self):
        base = 0.01
        self.assertAlmostEqual(wsd_lr(0, 100, 10, 0.2, base), base / 10)
        self.assertAlmostEqual(wsd_lr(4, 100, 10, 0.2, base), base * 5 / 10)
        self.assertAlmostEqual(wsd_lr(9, 100, 10, 0.2, base), base)

    def test_stable_plateau(self):
        base = 0.01
        self.assertAlmostEqual(wsd_lr(50, 100, 10, 0.2, base), base)
        self.assertAlmostEqual(wsd_lr(79, 100, 10, 0.2, base), base)

    def test_decay_is_linear_to_final_frac(self):
        base = 0.01
        mid = wsd_lr(90, 100, 10, 0.2, base)
        self.assertGreater(mid, base * 0.05)
        self.assertLess(mid, base)
        self.assertAlmostEqual(wsd_lr(100, 100, 10, 0.2, base), base * 0.05, places=10)

    def test_clamped_beyond_total(self):
        base = 0.01
        self.assertAlmostEqual(wsd_lr(500, 100, 10, 0.2, base), base * 0.05, places=10)

    def test_module_imports_without_torch(self):
        module = importlib.import_module("kislap.train.pretrain")
        self.assertTrue(hasattr(module, "ShardLoader"))


if __name__ == "__main__":
    unittest.main()
