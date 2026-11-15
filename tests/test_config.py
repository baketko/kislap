"""Tests for the architecture blueprint and its derived numbers."""
import math
import unittest

from kislap.config import SPECIAL_TOKENS, KislapConfig


class TestConfig(unittest.TestCase):
    def test_nano_param_count(self):
        cfg = KislapConfig()
        self.assertEqual(cfg.param_count(), 274_640_384)
        self.assertEqual(cfg.non_embedding_param_count, 225_488_384)

    def test_micro_param_count(self):
        cfg = KislapConfig.micro()
        self.assertEqual(cfg.param_count(), 31_424)
        self.assertEqual(cfg.non_embedding_param_count, 31_424 - 256 * 32)

    def test_pilot_param_count(self):
        cfg = KislapConfig.pilot()
        self.assertEqual(cfg.param_count(), 52_768_512)
        self.assertEqual(cfg.non_embedding_param_count, 28_192_512)

    def test_layer_pattern(self):
        cfg = KislapConfig()
        kinds = cfg.layer_types()
        self.assertEqual(len(kinds), 20)
        self.assertEqual(kinds[:4], ["local", "local", "local", "global"])
        self.assertEqual(kinds.count("global"), 5)
        self.assertEqual(kinds.count("local"), 15)

    def test_nope_layers(self):
        cfg = KislapConfig()
        nope = [i for i in range(cfg.n_layers) if cfg.is_nope_layer(i)]
        self.assertEqual(nope, [3, 7, 11, 15, 19])
        self.assertFalse(cfg.is_nope_layer(0))

    def test_validation(self):
        with self.assertRaises(ValueError):
            KislapConfig(dim=100)  # != 16 * 64
        with self.assertRaises(ValueError):
            KislapConfig(n_heads=16, n_kv_heads=5)
        with self.assertRaises(ValueError):
            KislapConfig(n_layers=0)
        with self.assertRaises(ValueError):
            KislapConfig(vocab_size=0)

    def test_special_tokens(self):
        for key in ("think", "/think", "tool_call", "fim_prefix", "fim_middle", "fim_suffix"):
            self.assertIn(key, SPECIAL_TOKENS)
            token = SPECIAL_TOKENS[key]
            self.assertTrue(token.startswith("<|") or token.startswith("</|"))

    def test_upgrade_defaults_are_safe(self):
        cfg = KislapConfig()
        self.assertTrue(cfg.zero_init_residual)
        self.assertTrue(cfg.wd_exclude_embeddings)
        self.assertTrue(cfg.use_gqa_sdpa)
        self.assertEqual(cfg.embed_scale, 0.0)
        self.assertEqual(cfg.logit_softcap, 0.0)

    def test_nano_v2_same_size(self):
        base = KislapConfig()
        v2 = KislapConfig.nano_v2()
        self.assertEqual(v2.param_count(), base.param_count())
        self.assertAlmostEqual(v2.embed_scale, math.sqrt(base.dim))
        self.assertEqual(v2.logit_softcap, 30.0)

    def test_untied_counts_head(self):
        from dataclasses import replace

        base = KislapConfig()
        untied = replace(base, tie_embeddings=False)
        self.assertEqual(
            untied.param_count(), base.param_count() + base.dim * base.vocab_size
        )
        self.assertEqual(untied.non_embedding_param_count, base.non_embedding_param_count)


if __name__ == "__main__":
    unittest.main()
