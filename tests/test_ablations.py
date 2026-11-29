"""Tests for the generated ablation ladder (parameter parity + roundtrip)."""
import importlib.util
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from kislap.config import KislapConfig

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "ablation_configs.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("ablation_configs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestAblationLadder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_script()

    def test_every_variant_is_param_parity(self):
        for family, build in (("nano", self.mod._nano_ladder), ("pilot", self.mod._pilot_ladder)):
            variants = build()
            base = variants[f"{family}_base"].param_count()
            for name, cfg in variants.items():
                if name.endswith("_untied"):
                    continue  # deliberately not parity: it measures the price
                delta = abs(cfg.param_count() - base) / base
                self.assertLess(delta, 0.01, f"{name} is {delta:+.2%} off parity")

    def test_untied_costs_a_second_table(self):
        cfg = self.mod._nano_ladder()["nano_untied"]
        base = KislapConfig()
        self.assertEqual(cfg.param_count(), base.param_count() + base.dim * base.vocab_size)

    def test_solver_lands_near_target(self):
        base = KislapConfig()
        target = base.param_count()
        # The solver must be given the *same* vocabulary the config uses,
        # otherwise the embedding table is mispriced.
        ffn = self.mod.solve_ffn(960, 24, 15, 3, 64, base.vocab_size, target, multiple=64)
        cfg = replace(
            base, dim=960, n_layers=24, n_heads=15, n_kv_heads=3, ffn_hidden=ffn
        )
        self.assertLess(abs(cfg.param_count() - target) / target, 0.01)

    def test_emitted_json_roundtrips(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.mod.main(["--scale", "all", "--out-dir", tmp])
            for name in ("nano_v2", "nano_deep", "pilot_hd128"):
                data = json.loads((Path(tmp) / f"{name}.json").read_text(encoding="utf-8"))
                cfg = KislapConfig(**data)
                self.assertGreater(cfg.param_count(), 0)
            v2 = KislapConfig(
                **json.loads((Path(tmp) / "nano_v2.json").read_text(encoding="utf-8"))
            )
            self.assertEqual(v2.logit_softcap, 30.0)
            self.assertGreater(v2.embed_scale, 0.0)


if __name__ == "__main__":
    unittest.main()
