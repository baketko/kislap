"""Tests for the stdlib reference model: shapes, causality, RoPE, RMSNorm."""
import math
import unittest

from kislap.config import KislapConfig
from kislap.model.reference import (
    ReferenceKislap,
    apply_rope,
    attention_allowed,
    rms_norm,
    rope_tables,
    softmax,
)


class TestReference(unittest.TestCase):
    def setUp(self):
        self.cfg = KislapConfig.micro()
        self.model = ReferenceKislap(self.cfg, seed=0)

    def test_forward_shape(self):
        logits = self.model.forward(
            [[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]]
        )
        self.assertEqual(len(logits), 2)
        self.assertEqual(len(logits[0]), 8)
        self.assertEqual(len(logits[0][0]), self.cfg.vocab_size)

    def test_forward_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            self.model.forward([])
        with self.assertRaises(ValueError):
            self.model.forward([[1, 2], [3]])
        with self.assertRaises(ValueError):
            self.model.forward([[999]])  # token id out of range
        long_row = list(range(self.cfg.max_seq_len + 1))
        with self.assertRaises(ValueError):
            self.model.forward([long_row])

    def test_determinism(self):
        a = self.model.forward([[1, 2, 3, 4]])
        b = self.model.forward([[1, 2, 3, 4]])
        self.assertEqual(a, b)

    def test_causal_masking(self):
        seq1 = [5, 9, 11, 2, 7, 1, 3, 4]
        seq2 = list(seq1)
        seq2[-1] = 200
        a = self.model.forward([seq1])[0]
        b = self.model.forward([seq2])[0]
        for p in range(len(seq1) - 1):
            for v in range(self.cfg.vocab_size):
                self.assertAlmostEqual(a[p][v], b[p][v], places=9)

    def test_rope_position_zero_identity(self):
        cos, sin = rope_tables(4, 8, 1e6)
        v = [0.3, -0.7, 1.2, 0.05, -0.9, 0.44, 0.1, -0.2]
        out = apply_rope(v, cos[0], sin[0])
        for x, y in zip(v, out):
            self.assertAlmostEqual(x, y, places=12)

    def test_rope_rotation_preserves_norm(self):
        cos, sin = rope_tables(16, 8, 1e6)
        v = [0.3, -0.7, 1.2, 0.05, -0.9, 0.44, 0.1, -0.2]
        out = apply_rope(v, cos[7], sin[7])
        n1 = math.sqrt(sum(x * x for x in v))
        n2 = math.sqrt(sum(x * x for x in out))
        self.assertAlmostEqual(n1, n2, places=12)

    def test_rms_norm_scale_invariance(self):
        # With eps=0 RMSNorm is exactly scale-invariant (the eps term is the
        # only thing that breaks it, by design).
        v = [0.5, -1.2, 0.7, 2.0]
        w = [1.0, 2.0, 0.5, 1.5]
        a = rms_norm(v, 0.0, w)
        b = rms_norm([2 * x for x in v], 0.0, w)
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=12)
        # With eps>0 the deviation stays small.
        a_eps = rms_norm(v, 1e-6, w)
        b_eps = rms_norm([2 * x for x in v], 1e-6, w)
        for x, y in zip(a_eps, b_eps):
            self.assertAlmostEqual(x, y, places=5)

    def test_attention_masks(self):
        self.assertTrue(attention_allowed(5, 5, "local", 3))
        self.assertTrue(attention_allowed(5, 3, "local", 3))
        self.assertFalse(attention_allowed(5, 2, "local", 3))
        self.assertTrue(attention_allowed(5, 0, "global", 3))
        self.assertFalse(attention_allowed(3, 4, "global", 3))

    def test_softmax(self):
        p = softmax([0.0, 0.0])
        self.assertAlmostEqual(p[0], 0.5)
        self.assertAlmostEqual(p[1], 0.5)
        p2 = softmax([1000.0, 1000.0])  # no overflow
        self.assertAlmostEqual(p2[0], 0.5)
        self.assertEqual(softmax([]), [])

    def test_outputs_finite(self):
        logits = self.model.forward([[1, 2, 3, 4]])
        vals = [v for row in logits[0] for v in row]
        self.assertTrue(all(math.isfinite(v) for v in vals))

    def test_longer_sequence_ok(self):
        row = list(range(1, 17))
        logits = self.model.forward([row])
        self.assertEqual(len(logits[0]), 16)


class TestReferenceUpgrades(unittest.TestCase):
    def test_softcap_bounds_logits(self):
        from dataclasses import replace

        base = KislapConfig.micro()
        cfg = replace(base, logit_softcap=0.05)
        logits = ReferenceKislap(cfg, seed=1).forward([[1, 2, 3, 4]])
        flat = [v for row in logits[0] for v in row]
        self.assertLessEqual(max(abs(v) for v in flat), 0.05 + 1e-12)

    def test_embed_scale_changes_output(self):
        from dataclasses import replace

        base = KislapConfig.micro()
        a = ReferenceKislap(replace(base, embed_scale=1.0), seed=2).forward([[1, 2, 3, 4]])
        b = ReferenceKislap(
            replace(base, embed_scale=math.sqrt(base.dim)), seed=2
        ).forward([[1, 2, 3, 4]])
        diff = max(
            abs(x - y) for ra, rb in zip(a[0], b[0]) for x, y in zip(ra, rb)
        )
        self.assertGreater(diff, 0.0)


if __name__ == "__main__":
    unittest.main()
