# Kislap pilot-wide — 53M-parameter ladder checkpoint (NOT a usable assistant)

## What this is

A **research checkpoint** from the Kislap ablation ladder: the `pilot_wide`
variant (8 layers × 576 dim, FFN 1984, 9 query / 3 KV heads) trained for
**1000 steps / 65,536,000 tokens** on the 200M-token bpe32k interleaved
corpus, on a free Kaggle T4. It exists to answer one pre-registered question —
*"does width beat the blueprint shape at equal parameters?"* — and the answer
was **no** (+0.87% val loss at −1.2% throughput vs `pilot_base`).

| Field | Value |
|---|---|
| Parameters | 52,947,520 (32k vocab, tied embeddings) |
| Architecture | 8×576, SwiGLU FFN 1984, QK-norm, RoPE θ=1e6, NoPE every 4th, 3:1 local(512):global, zero-init residual |
| Data | 200M tokens: EN 50 / Filipino 20 (4 sources) / code 25 / math 5, 13-gram decontaminated |
| Training | Muon 0.01 + AdamW 0.001, WSD (warmup 20, decay 0.3), fp16 + GradScaler, grad checkpointing, seq 1024 |
| Result | val_loss **3.7490**, val_bpb **1.5094** (bytes/token 3.5833, 16 val batches = 131,072 tokens) |
| Provenance | kernel `caasiyatnilab/kislap-pilot-train` v7 · bundle sha in the checkpoint · seed 1337 |
| License | Apache-2.0 (code and weights) |

## What it is NOT

* **Not a chat model.** 1000 steps on 65M tokens is a loss-curve artifact
  (val 6.0 → 3.75); it has no instruction following, no tool use, and no
  reliable Filipino/English generation quality. Do not deploy it.
* **Not the shipping shape.** The ladder's leader is still `pilot_base`
  (10×512, val 3.7165); Nano (275M) is a different, untrained model.
* **Not decontaminated against everything.** Decontamination covers the
  frozen bench's eval sets (13-gram shingles); new eval sets must re-probe.

## How to reproduce

```bash
python3 scripts/kaggle_run.py pilot_train --gpu \
  --bundle kislap/config.py,kislap/train/model_torch.py,kislap/train/pretrain.py \
  --kernel-source caasiyatnilab/kislap-pilot-data \
  --ablation pilot_wide --env KISLAP_STEPS=1000
```

Method, decision rules and the full ladder: `ablations/results.jsonl` and
`docs/audit/08-project-audit-2026-12-04.md` in
[github.com/baketko/kislap](https://github.com/baketko/kislap).
