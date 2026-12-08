"""Tests for the pretraining module's pure parts (LR schedule)."""
import importlib
import math
import unittest

from kislap.config import KislapConfig
from kislap.train.pretrain import (
    bits_per_byte,
    nonfinite_action,
    tokens_per_step,
    wsd_lr,
)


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

        # The pilot preset uses the shipping vocabulary (32k, ADR 0006).
        self.assertEqual(_config_from_args(self._args()).vocab_size, 32000)

    def test_nano_v2_preset(self):
        from kislap.train.pretrain import _config_from_args

        cfg = _config_from_args(self._args(preset="nano_v2"))
        self.assertEqual(cfg.logit_softcap, 30.0)
        self.assertGreater(cfg.embed_scale, 0.0)

    def test_attn_backend_override(self):
        from kislap.train.pretrain import _config_from_args

        # The long-context path (chunked) has to be reachable from the
        # training CLI, not only by hand-editing a config JSON.
        cfg = _config_from_args(self._args(attn_backend="chunked"))
        self.assertEqual(cfg.attn_backend, "chunked")

    def test_attn_backend_untouched_by_default(self):
        from kislap.train.pretrain import _config_from_args

        self.assertEqual(_config_from_args(self._args()).attn_backend, "sdpa")

    def test_ablation_flags(self):
        from kislap.train.pretrain import _config_from_args

        args = self._args(
            untie_embeddings=True,
            no_zero_init=True,
            no_wd_exclude_embeddings=True,
            no_gqa_sdpa=True,
            embed_scale=32.0,
            logit_softcap=30.0,
            local_window=512,
        )
        cfg = _config_from_args(args)
        self.assertFalse(cfg.tie_embeddings)
        self.assertFalse(cfg.zero_init_residual)
        self.assertFalse(cfg.wd_exclude_embeddings)
        self.assertFalse(cfg.use_gqa_sdpa)
        self.assertEqual(cfg.embed_scale, 32.0)
        self.assertEqual(cfg.logit_softcap, 30.0)
        self.assertEqual(cfg.local_window, 512)

    def test_json_config_keeps_tuple_layer_pattern(self):
        """A config loaded from JSON must compare equal to the same config.

        JSON has no tuples, so ``layer_pattern`` arrives as a list. The
        resume guard compares configs field by field, so a list-vs-tuple
        mismatch would refuse every legitimate resume of a JSON run.
        """
        import json
        import tempfile
        from dataclasses import asdict
        from pathlib import Path

        from kislap.config import KislapConfig
        from kislap.train.pretrain import _config_from_args, config_mismatches

        cfg = KislapConfig.pilot()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cfg.json"
            path.write_text(json.dumps(asdict(cfg)), encoding="utf-8")
            loaded = _config_from_args(self._args(config_json=str(path)))
        self.assertIsInstance(loaded.layer_pattern, tuple)
        self.assertEqual(config_mismatches(asdict(cfg), asdict(loaded)), [])


class TestConfigMismatches(unittest.TestCase):
    def test_identical_configs_match(self):
        from kislap.train.pretrain import config_mismatches

        cfg = {"dim": 512, "n_layers": 10}
        self.assertEqual(config_mismatches(cfg, dict(cfg)), [])

    def test_differing_field_is_reported(self):
        from kislap.train.pretrain import config_mismatches

        saved = {"dim": 512, "n_layers": 10, "local_window": 2048}
        current = {"dim": 512, "n_layers": 10, "local_window": 512}
        self.assertEqual(config_mismatches(saved, current), ["local_window"])

    def test_missing_field_is_reported(self):
        from kislap.train.pretrain import config_mismatches

        self.assertEqual(config_mismatches({}, {"dim": 512}), ["dim"])
        self.assertEqual(config_mismatches({"dim": 512}, {}), ["dim"])

    def test_empty_config_matches_empty(self):
        from kislap.train.pretrain import config_mismatches

        self.assertEqual(config_mismatches({}, {}), [])

    def test_tuple_vs_list_from_json_roundtrip_matches(self):
        # A config rebuilt from JSON holds lists where Python held tuples
        # (layer_pattern is the live case). _config_from_args coerces the
        # known fields back, but the guard itself must not false-positive on
        # the representation — one new tuple field must not silently break
        # every resume.
        from kislap.train.pretrain import config_mismatches

        saved = {"layer_pattern": ("local", "local", "global")}
        current = {"layer_pattern": ["local", "local", "global"]}
        self.assertEqual(config_mismatches(saved, current), [])

    def test_nested_tuple_list_matches(self):
        from kislap.train.pretrain import config_mismatches

        saved = {"rows": [(1, 2), (3, 4)]}
        current = {"rows": [[1, 2], [3, 4]]}
        self.assertEqual(config_mismatches(saved, current), [])
        # a real difference inside the nesting is still caught
        current2 = {"rows": [[1, 2], [3, 5]]}
        self.assertEqual(config_mismatches(saved, current2), ["rows"])


class TestNonFinitePolicy(unittest.TestCase):
    """N15/K10: a dead forward pass must stop the run, not burn quota."""

    def test_one_bad_step_is_skipped(self):
        self.assertEqual(nonfinite_action(1, 3), "skip")

    def test_a_streak_aborts(self):
        self.assertEqual(nonfinite_action(3, 3), "abort")
        self.assertEqual(nonfinite_action(4, 3), "abort")

    def test_a_limit_of_zero_disables_the_guard(self):
        self.assertEqual(nonfinite_action(999, 0), "skip")
        self.assertEqual(nonfinite_action(999, -1), "skip")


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

    def test_the_last_step_reaches_the_floor_exactly(self):
        # Audit track 12 §2: the schedule used to divide by
        # (total_steps - decay_start), so t < 1 at the last step and the LR
        # floor was never reached — 4.75% high at 1000 steps, 9.5% at 500.
        base = 1e-3
        for total in (200, 500, 1000, 5000, 20000):
            lr = wsd_lr(total - 1, total, 100, 0.3, base)
            self.assertEqual(lr, base * 0.05,
                             f"final LR at {total} steps is not the floor")
            # And the plateau's own last step is still the base rate: the
            # decay must not start one step early.
            decay_start = int(total * 0.7)
            self.assertEqual(wsd_lr(decay_start - 1, total, 100, 0.3, base), base)

    def test_the_decay_is_monotone_and_bounded(self):
        base = 1e-3
        total, warmup = 1000, 100
        lrs = [wsd_lr(s, total, warmup, 0.3, base) for s in range(total)]
        # Warmup legitimately starts below the floor (it ramps from zero);
        # from the plateau on, the schedule must stay inside
        # [final_frac*base, base] and end exactly on the floor.
        self.assertTrue(all(lrs[i] >= lrs[i + 1] - 1e-18
                            for i in range(warmup, total - 1)))
        self.assertEqual(min(lrs[warmup:]), base * 0.05)
        self.assertEqual(max(lrs[warmup:]), base)
        self.assertEqual(lrs[-1], base * 0.05)

    def test_warmup_longer_than_the_plateau_still_decays(self):
        # Audit R5: the old order tested `step < warmup` before computing
        # decay_start, so --steps 100 --warmup 100 --decay-ratio 0.3 returned
        # a warmup value for *every* step: no plateau, no decay, and the run
        # ended at base_lr instead of the floor. Warmup is now clamped to the
        # plateau window, so the shape survives.
        base = 1e-3
        total, warmup = 100, 100
        decay_start = int(total * 0.7)
        self.assertEqual(wsd_lr(decay_start - 1, total, warmup, 0.3, base), base)
        self.assertLess(wsd_lr(decay_start, total, warmup, 0.3, base), base)
        self.assertEqual(wsd_lr(total - 1, total, warmup, 0.3, base),
                         base * 0.05)

    def test_warmup_longer_than_the_run_reaches_base_and_decays(self):
        base = 1e-3
        total, warmup = 100, 500
        lrs = [wsd_lr(s, total, warmup, 0.3, base) for s in range(total)]
        self.assertEqual(max(lrs), base)          # it does reach base_lr
        self.assertEqual(lrs[-1], base * 0.05)    # and it does decay

    def test_module_imports_without_torch(self):
        module = importlib.import_module("kislap.train.pretrain")
        self.assertTrue(hasattr(module, "ShardLoader"))


class TestRunRecord(unittest.TestCase):
    """A ladder row is only comparable if its seed is recorded.

    Audit track 11, YELLOW-1: the published pilot_v2 row has no ``--seed`` in
    its argv, so it is not reproducible. This pins the provenance block that
    now goes into every checkpoint.
    """

    def _args(self, **kw):
        from argparse import Namespace

        base = dict(config_json=None, preset="pilot", seed=1337, steps=1000,
                    seq_len=1024, batch_size=8, grad_accum=8, warmup=20,
                    decay_ratio=0.3, lr_matrix=0.01, lr_other=0.001,
                    val_batches=16, bytes_per_token=3.5833)
        base.update(kw)
        return Namespace(**base)

    def test_the_seed_is_recorded(self):
        from kislap.train.pretrain import _run_record

        record = _run_record(self._args(), KislapConfig.pilot(), 65_536)
        self.assertEqual(record["seed"], 1337)
        self.assertEqual(record["tokens_per_step"], 65_536)
        self.assertEqual(record["seq_len"], 1024)
        self.assertEqual(record["config_name"], "buntuan-pilot-53m")

    def test_a_different_seed_changes_the_record(self):
        from kislap.train.pretrain import _run_record

        a = _run_record(self._args(seed=1337), KislapConfig.pilot(), 65_536)
        b = _run_record(self._args(seed=1338), KislapConfig.pilot(), 65_536)
        self.assertNotEqual(a["seed"], b["seed"])

    def test_a_partial_namespace_still_works(self):
        from kislap.train.pretrain import _run_record

        class _Partial:
            seed = 99
            steps = 10

        record = _run_record(_Partial(), KislapConfig.pilot(), 65_536)
        self.assertEqual(record["seed"], 99)
        self.assertNotIn("lr_matrix", record)

    def test_only_json_safe_scalars_are_recorded(self):
        import json

        from kislap.train.pretrain import _run_record

        record = _run_record(self._args(), KislapConfig.pilot(), 65_536)
        json.dumps(record)  # must not raise — it is torch.save()d

    def test_clipping_and_cadence_are_recorded(self):
        # Audit R7: two rows that differ in grad clipping or eval cadence
        # used to be indistinguishable in `run`, which defeats the block.
        from kislap.train.pretrain import _run_record

        record = _run_record(
            self._args(grad_clip=0.5, bf16=True, val_data_dir="/data/val",
                       max_minutes=20.0, compile=False, log_every=1,
                       save_every=5, eval_every=7, max_nonfinite=0),
            KislapConfig.pilot(), 65_536)
        self.assertEqual(record["grad_clip"], 0.5)
        self.assertTrue(record["bf16"])
        self.assertEqual(record["val_data_dir"], "/data/val")
        self.assertEqual(record["max_minutes"], 20.0)
        self.assertEqual(record["eval_every"], 7)
        self.assertEqual(record["max_nonfinite"], 0)


class TestValDataDirDefault(unittest.TestCase):
    """Audit R3: the holdout is <data-dir>/val, not the training shards.

    ``ShardLoader`` globs one directory non-recursively, and the builder
    writes val shards to ``val/``. The old default fell back to
    ``--data-dir``, so every val_bpb was an in-sample estimate.
    """

    def _dispatch(self, data_dir):
        from unittest import mock

        from kislap.train import pretrain as pt

        seen = {}

        def fake_train(args, rank=0, world_size=1):
            seen.update(vars(args))
            return 0

        with mock.patch.object(pt, "train", side_effect=fake_train):
            rc = pt.main(["--data-dir", data_dir])
        return rc, seen

    def test_a_sibling_val_directory_is_picked_up(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            val = Path(tmp) / "val"
            val.mkdir()
            (val / "val_j0_00000.bin").write_bytes(b"\x00\x00")
            rc, seen = self._dispatch(tmp)
        self.assertEqual(rc, 0)
        self.assertTrue(seen["val_data_dir"].endswith("/val"))

    def test_an_explicit_val_directory_is_not_overridden(self):
        import tempfile
        from unittest import mock

        from kislap.train import pretrain as pt

        captured = {}

        def fake(args, rank=0, world_size=1):
            captured.update(vars(args))
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(pt, "train", side_effect=fake):
                pt.main(["--data-dir", tmp, "--val-data-dir", "/elsewhere"])
        self.assertEqual(captured["val_data_dir"], "/elsewhere")

    def test_no_holdout_is_announced(self):
        import contextlib
        import io
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc, seen = self._dispatch(tmp)
        self.assertEqual(rc, 0)
        self.assertIsNone(seen["val_data_dir"])
        self.assertIn("val_same_as_train", buf.getvalue())


class TestTokensPerStep(unittest.TestCase):
    def test_matches_micro_batches(self):
        # 8 x 1024 x grad_accum 8 = 65,536 tokens per optimizer step.
        self.assertEqual(tokens_per_step(8, 1024, 8), 65_536)

    def test_one_micro_batch(self):
        self.assertEqual(tokens_per_step(4, 2048, 1), 8_192)

    def test_scales_with_accumulation(self):
        self.assertEqual(tokens_per_step(2, 512, 16),
                         16 * tokens_per_step(2, 512, 1))


if __name__ == "__main__":
    unittest.main()
