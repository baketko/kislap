# 0004 — Architecture upgrades: free wins in, distribution changes behind an ablation

Status: accepted · Date: 2026-11

## Context

The M2 blueprint (20×1024, 16/4 heads, head_dim 64, SwiGLU 2816, QK-norm,
RoPE θ=1e6 with NoPE every 4th, 3:1 local:global, tied embeddings, 48k vocab)
was locked before any hardware evidence existed. A survey of current
small-model practice (`nanochat`, `SmolLM2/3`, `Gemma 3`, `modded-nanogpt`,
`Qwen3`) plus the first real T4 runs produced three kinds of finding:

1. **Free wins** — changes with no parameter or compute cost, and a numerical
   invariant we can assert.
2. **Distribution-changing knobs** — plausibly better, but they change what
   the model learns; adopting them without measurement would make every later
   comparison ambiguous.
3. **Trades with a real price** — untied embeddings cost +17.9% parameters at
   275M.

A related audit finding forced the issue: after the optimizer split, weight
decay applied to *nothing*, because Muon owned every 2D non-embedding weight
and embeddings were explicitly excluded. `--weight-decay 0.1` was a no-op.

## Decision

Adopt unconditionally, as config defaults:

- `zero_init_residual=True` — zero-init `wo` and `w2`.
- `wd_exclude_embeddings=True`, and **weight decay is applied by Muon**
  (decoupled) to the block matrices; AdamW runs at `weight_decay=0.0`.
- `use_gqa_sdpa=True` — native `enable_gqa=True`, with a cached fallback to
  `repeat_interleave` on backends that reject it.

Keep at their safe defaults, exposed as ablation switches:

- `embed_scale=0.0` and `logit_softcap=0.0` (candidate: `nano_v2`, √dim + 30).
- `tie_embeddings=True` (candidate: `nano_untied`, +17.9% params).
- `local_window=2048`, `nope_every=4` (candidates: 512, 0).

## Consequences

- Every claim has a selftest: `A3` (identity at init), `A4` (soft-cap and
  embed-scale formulas), `B3` (soft-capped loss), `D3` (GQA equivalence at
  kernel and model level), `F4` (optimizer groups and decay).
- **Weight decay now changes training.** Runs started before this ADR are not
  comparable to runs after it; the pilot numbers in `docs/AUDIT.md` predate it.
- Native GQA is numerically identical, so it cannot change results — only
  memory and speed. If a future backend rejects it, the fallback preserves
  behaviour silently (the selftest reports which path was taken).
- The ablation ladder is generated, not hand-written:
  `scripts/ablation_configs.py` asserts parameter parity within 1%, so a
  val_bpb delta cannot be explained by capacity.
- `nano_v2` is *not* the default. It only becomes the default if it wins the
  pre-registered decision rule (>0.5% val_bpb at equal tokens, <5% throughput
  cost).
