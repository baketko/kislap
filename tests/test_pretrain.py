"""Tests for the pretraining module's pure parts (LR schedule)."""
import importlib
import math
import unittest

from kislap.train.pretrain import bits_per_byte, wsd_lr


class TestConfigFromArgs(unittest.TestCase):
    def _args(self, **kw):
        from argparse import Namespace

        base = dict(config_json=None, preset="pilot", vocab_size=0)
        base.update(kw)
        return Namespace(**base)

    def test_vocab_override_matches_tokenizer(self):
        from kislap.train.pretrain import _config_from_args

        cfg = _config_from_args(self._args(vocab_size=32000))
        self.assertEqual(cfg.vocab_size, 32000)

    def test_vocab_default_kept(self):
        from kislap.train.pretrain import _config_from_args

        self.assertEqual(_config_from_args(self._args()).vocab_size, 48000)


class TestBitsPerByte(unittest.TestCase):
    def test_conversion(self):
        # ln(2) nats/token over 1 byte/token == exactly 1.0 bit/byte
        self.assertAlmostEqual(bits_per_byte(math.log(2), 1.0), 1.0)
        self.assertAlmostEqual(bits_per_byte(2 * math.log(2), 4.0), 0.5)

    def test_rejects_bad_bytes_per_token(self):
        with self.assertRaises(ValueError):
            bits_per_byte(1.0, 0.0)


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
