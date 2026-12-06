"""Tests for the architecture blueprint and its derived numbers."""
import json
import math
import os
import unittest

from kislap.config import (
    DIALECT_MARKERS,
    SPECIAL_TOKENS,
    TOKENIZER_SHA256,
    KislapConfig,
)

_PARITY_FIXTURE = os.path.join(
    os.path.dirname(__file__), "fixtures", "tokenizer_parity.json")


class TestSpecialTokens(unittest.TestCase):
    """The special-token dict must describe the **shipped** vocabulary.

    Audit 14 found the dict and the artifact disagreeing in both
    directions: ``<|memory|>`` was in the artifact but missing from the
    dict, and ``<|plan|>``/``<|patch|>`` were in the dict but missing
    from the artifact. ADR 0010 fixed it by making the dict exactly the
    artifact's 15 tokens and moving the plan/patch markers to a separate
    ``DIALECT_MARKERS`` dict.
    """

    #: The published bpe32k artifact's added tokens, in id order (0-14).
    SHIPPED = [
        "<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>",
        "<|system|>", "<|user|>", "<|assistant|>",
        "<|think|>", "</|think|>",
        "<|tool_call|>", "<|tool_result|>",
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
        "<|memory|>",
    ]

    def test_the_dict_is_exactly_the_shipped_list_in_id_order(self):
        self.assertEqual(list(SPECIAL_TOKENS.values()), self.SHIPPED)

    def test_the_memory_marker_is_in_the_dict(self):
        # It is in the artifact (id 14); it was missing here.
        self.assertEqual(SPECIAL_TOKENS["memory"], "<|memory|>")

    def test_the_dialect_markers_are_not_claimed_as_vocabulary(self):
        # They are harness-level markers until the deliberate vocabulary
        # bump (ADR 0010). Claiming them as tokens would be a lie the
        # tokenizer cannot keep.
        self.assertEqual(sorted(DIALECT_MARKERS),
                         ["/patch", "/plan", "patch", "plan"])
        for key, value in DIALECT_MARKERS.items():
            self.assertNotIn(key, SPECIAL_TOKENS)
            self.assertNotIn(value, SPECIAL_TOKENS.values())

    def test_the_pinned_sha_is_the_one_the_parity_fixture_records(self):
        with open(_PARITY_FIXTURE, "r", encoding="utf-8") as handle:
            fixture = json.load(handle)
        self.assertEqual(fixture["tokenizer_sha256"], TOKENIZER_SHA256)


class TestConfig(unittest.TestCase):
    def test_nano_param_count(self):
        cfg = KislapConfig()
        # 32k vocabulary (ADR 0006), FFN re-solved to hold the ~275M budget.
        self.assertEqual(cfg.param_count(), 273_985_024)
        self.assertEqual(cfg.non_embedding_param_count, 241_217_024)

    def test_the_32k_choice_spends_the_budget_on_compute(self):
        """ADR 0006's whole argument, asserted: same total, more FFN."""
        small = KislapConfig()
        big = KislapConfig.nano_64k()
        self.assertLess(abs(small.param_count() - big.param_count()) / big.param_count(), 0.0015)
        self.assertGreater(small.non_embedding_param_count, big.non_embedding_param_count)
        # 32.8M fewer embedding params, and 15.5% more compute-bearing ones.
        self.assertEqual(big.non_embedding_param_count, 208_776_704)
        self.assertAlmostEqual(
            small.non_embedding_param_count / big.non_embedding_param_count,
            1.1554, places=3,
        )

    def test_the_superseded_64k_shape_is_still_reproducible(self):
        cfg = KislapConfig.nano_64k()
        self.assertEqual(cfg.vocab_size, 64_000)
        self.assertEqual(cfg.param_count(), 274_312_704)
        self.assertEqual(cfg.non_embedding_param_count, 208_776_704)

    def test_nano_deep_64k_variant(self):
        cfg = KislapConfig.nano_deep_64k()
        self.assertEqual(cfg.n_layers, 22)
        self.assertEqual(cfg.vocab_size, 64_000)
        # Same budget as the locked blueprint, spent on depth instead of width.
        self.assertLess(abs(cfg.param_count() - 274_640_384) / 274_640_384, 0.01)

    def test_micro_param_count(self):
        cfg = KislapConfig.micro()
        self.assertEqual(cfg.param_count(), 31_424)
        self.assertEqual(cfg.non_embedding_param_count, 31_424 - 256 * 32)

    def test_pilot_param_count(self):
        cfg = KislapConfig.pilot()
        self.assertEqual(cfg.param_count(), 52_932_352)
        self.assertEqual(cfg.non_embedding_param_count, 36_548_352)

    def test_the_trained_64k_pilot_is_still_reproducible(self):
        cfg = KislapConfig.pilot_64k()
        self.assertEqual(cfg.vocab_size, 64_000)
        self.assertEqual(cfg.param_count(), 52_850_432)
        self.assertEqual(cfg.non_embedding_param_count, 20_082_432)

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
