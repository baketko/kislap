#!/usr/bin/env python3
"""Emit the Kislap ablation ladder as JSON configs.

Two families, because free T4 time is the binding constraint:

* ``nano_*`` — the shipping decision. Single-variable changes from the locked
  275M blueprint, each within 1% of its parameter count so a val_bpb delta is
  attributable to shape rather than capacity. These are expensive; run them
  once the pilot proxy has picked the survivors.
* ``pilot_*`` — cheap proxies at 53M (~1.7 h per 1000 steps on a T4). Used to
  *rank* tokenizer/attention/softcap choices; shape results here are
  directional only, because the depth:width ratio is not the Nano ratio.

Runs on-device (stdlib only).

Usage:
    python3 scripts/ablation_configs.py [--scale nano|pilot|all] [--out-dir ablations]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.config import KislapConfig  # noqa: E402


def solve_ffn(
    dim: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    vocab: int,
    target_params: int,
    use_qk_norm: bool = True,
    multiple: int = 16,
) -> int:
    """FFN width that lands the model on ``target_params`` (rounded)."""
    kv_dim = n_kv_heads * head_dim
    attn = 2 * dim * dim + 2 * dim * kv_dim
    norms = 2 * dim + (2 * head_dim if use_qk_norm else 0)
    fixed = n_layers * (attn + norms) + dim * vocab + dim
    per_ffn_row = 3 * dim * n_layers
    ffn = (target_params - fixed) / per_ffn_row
    if ffn <= 0:
        raise ValueError("target is smaller than the non-FFN parameters")
    return max(multiple, int(round(ffn / multiple)) * multiple)


def _nano_ladder() -> dict:
    base = KislapConfig()
    target = base.param_count()
    return {
        "nano_base": base,
        # SmolLM2-360M proportions: deeper and narrower.
        "nano_deep": replace(
            base,
            name="kislap-nano-deep",
            dim=960,
            n_layers=24,
            n_heads=15,
            n_kv_heads=3,
            ffn_hidden=solve_ffn(960, 24, 15, 3, 64, base.vocab_size, target, multiple=64),
        ),
        # Wider and shallower: tests nanochat's "depth is the dial" claim.
        "nano_wide": replace(
            base,
            name="kislap-nano-wide",
            dim=1152,
            n_layers=16,
            n_heads=18,
            n_kv_heads=3,
            ffn_hidden=solve_ffn(1152, 16, 18, 3, 64, base.vocab_size, target, multiple=64),
        ),
        # 8 query heads x 128 dims instead of 16 x 64. kv_dim is unchanged, so
        # this isolates head granularity at essentially identical capacity.
        "nano_hd128": replace(
            base, name="kislap-nano-hd128", n_heads=8, n_kv_heads=2, head_dim=128
        ),
        "nano_win512": replace(base, name="kislap-nano-win512", local_window=512),
        "nano_all_rope": replace(base, name="kislap-nano-all-rope", nope_every=0),
        # 22 layers instead of 20 at the same ~275M budget: the other way to
        # spend what a 64k vocabulary frees (depth instead of FFN width).
        "nano_deep64k": KislapConfig.nano_deep_64k(),
        "nano_v2": replace(KislapConfig.nano_v2(), name="kislap-nano-v2"),
        # Untied embeddings: +48M params (+17.5%). Not param-parity; kept only
        # to measure whether the modded-nanogpt speedrun result transfers.
        "nano_untied": replace(base, name="kislap-nano-untied", tie_embeddings=False),
    }


def _pilot_ladder() -> dict:
    base = KislapConfig.pilot()
    target = base.param_count()
    deep = replace(
        base,
        name="kislap-pilot-deep",
        n_layers=12,
        ffn_hidden=solve_ffn(512, 12, 8, 2, 64, base.vocab_size, target),
    )
    wide = replace(
        base,
        name="kislap-pilot-wide",
        n_layers=8,
        dim=576,
        n_heads=9,
        n_kv_heads=3,
        ffn_hidden=solve_ffn(576, 8, 9, 3, 64, base.vocab_size, target),
    )
    return {
        "pilot_base": base,
        "pilot_deep": deep,
        "pilot_wide": wide,
        # 4 x 128 instead of 8 x 64: same kv_dim, same parameter count.
        "pilot_hd128": replace(
            base, name="kislap-pilot-hd128", n_heads=4, n_kv_heads=1, head_dim=128
        ),
        # The window ablation at pilot scale: the base pilot already runs
        # window 512, so "win512" would be a no-op re-run of the base. The
        # meaningful single-variable test is the NANO window (2048) — does
        # the shipping window help or hurt at pilot scale?
        "pilot_win2048": replace(base, name="kislap-pilot-win2048",
                                 local_window=2048),
        "pilot_all_rope": replace(base, name="kislap-pilot-all-rope", nope_every=0),
        "pilot_v2": replace(
            base,
            name="kislap-pilot-v2",
            embed_scale=math.sqrt(base.dim),
            logit_softcap=30.0,
        ),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="all", choices=["nano", "pilot", "all"])
    parser.add_argument("--out-dir", default=str(ROOT / "ablations"))
    args = parser.parse_args(argv)

    families = {}
    if args.scale in ("nano", "all"):
        families["nano"] = _nano_ladder()
    if args.scale in ("pilot", "all"):
        families["pilot"] = _pilot_ladder()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for family, variants in families.items():
        base = variants[f"{family}_base"]
        base_params = base.param_count()
        rows = []
        for name, cfg in variants.items():
            params = cfg.param_count()
            delta = (params - base_params) / base_params
            if not name.endswith("_untied"):
                assert abs(delta) < 0.01, f"{name} is {delta:+.2%} off param parity"
            payload = asdict(cfg)
            payload["layer_pattern"] = list(payload["layer_pattern"])
            (out / f"{name}.json").write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
            rows.append((name, params, delta, cfg))
        width = max(len(r[0]) for r in rows)
        print(f"\n{family}: base {base_params:,} params")
        print(f"{'variant'.ljust(width)}  {'params':>12}  {'vs base':>8}  shape / flags")
        for name, params, delta, cfg in rows:
            shape = f"{cfg.n_layers}x{cfg.dim}, hd {cfg.head_dim}, ffn {cfg.ffn_hidden}"
            flags = []
            if cfg.local_window != base.local_window:
                flags.append(f"win {cfg.local_window}")
            if cfg.nope_every != base.nope_every:
                flags.append(f"nope_every {cfg.nope_every}")
            if cfg.embed_scale:
                flags.append(f"embed_scale {cfg.embed_scale:.1f}")
            if cfg.logit_softcap:
                flags.append(f"softcap {cfg.logit_softcap:g}")
            if not cfg.tie_embeddings:
                flags.append("untied")
            if flags:
                shape += " | " + ", ".join(flags)
            print(f"{name.ljust(width)}  {params:>12,}  {delta:>+7.2%}  {shape}")

    print(f"\nwrote configs to {out}")
    print("run one: python3 scripts/kaggle_run.py pilot_train --gpu \\")
    print("             --kernel-source caasiyatnilab/kislap-pilot-data \\")
    print("             --ablation pilot_v2 --env KISLAP_STEPS=1000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
