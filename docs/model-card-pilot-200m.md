---
license: apache-2.0
library_name: pytorch
tags:
  - kislap
  - research-checkpoint
  - not-for-deployment
---

# Kislap `pilot-base-200m` — 53M-parameter, 200M-token loss-curve artifact (NOT an assistant)

This checkpoint is the **first Kislap artifact trained on the full 200M-token
corpus** (3052 steps × 65,536 tokens = 200,015,872 tokens, seed 1337).

It is a **loss-curve artifact**, not a chat model: it has no instruction
following, no tool use, and no reliable Filipino/English generation quality.
Do not deploy it. Its only claim is the measured validation curve below.

**The training sequence length was 1024.** The `200m` in the folder name is the
token count, not a context length. The config *allows* longer sequences; the
model was never trained past 1024.

## `pilot-base-200m/latest.pt`

| Field | Value |
|---|---|
| sha256 | `194658ef8499b0481e46c243d159a9ff6e19765273ca3789a4e0d1eb3120f691` |
| Size | 489,149,579 bytes |
| Parameters | 52,932,352 (32k vocab, tied embeddings) |
| Architecture | 10×512, SwiGLU FFN 1952, 8 Q / 2 KV heads (GQA), head_dim 64, QK-norm, RoPE θ=1e6, NoPE every 4th layer, 3:1 local(512):global, zero-init residual, `use_cross_layer_kv=false` |
| Training | 3052 steps / **200,015,872 tokens**, **seq 1024**, batch 8 × grad_accum 8, fp16 + GradScaler, grad checkpointing, Muon 0.01 + AdamW 0.001, WSD (warmup 20, decay ratio 0.3) |
| Data | the shipping 200M-token corpus: EN 50 / Filipino 20 (4 sources) / code 25 / math 5, 13-gram decontaminated, interleaved |
| Result | val_loss **3.3561**, val_bpb **1.3512** (bytes/token 3.5833, 16 val batches = 131,072 tokens) |
| Throughput | 8,040 tok/s on one Tesla T4 (sm75) · 24,895 s = **6.92 GPU-h** |
| Provenance | kernel `caasiyatnilab/kislap-pilot-train` · seed **1337** · seq_len 1024 · batch 8 · grad_accum 8 · val_batches 16 · bytes_per_token 3.5833 (all recorded in the checkpoint's own `run` block) |
| License | Apache-2.0 (code and weights) |

### The full validation curve (31 points, every 100 steps)

| tokens | val_bpb | tokens | val_bpb |
|---:|---:|---:|---:|
| 6.6M | 2.4028 | 131.1M | 1.4838 |
| 13.1M | 2.1856 | 144.7M | 1.4771 |
| 19.7M | 2.0387 | 157.3M | 1.4677 |
| 26.2M | 1.8454 | 169.9M | 1.4574 |
| 32.8M | 1.7204 | 182.5M | 1.4424 |
| 39.3M | 1.6644 | 196.6M | 1.4272 |
| 45.9M | 1.6277 | 209.2M | 1.4113 |
| 52.4M | 1.6054 | 221.8M | 1.3978 |
| 59.0M | 1.5809 | 234.4M | 1.3820 |
| 65.5M | 1.5683 | 246.9M | 1.3680 |
| 72.1M | 1.5512 | 259.5M | 1.3563 |
| 78.6M | 1.5442 | **200.0M (final)** | **1.3512** |
| 85.2M | 1.5290 | | |
| 91.8M | 1.5206 | | |
| 98.3M | 1.5126 | | |
| 104.9M | 1.5044 | | |
| 111.4M | 1.5015 | | |
| 118.0M | 1.4952 | | |
| 124.5M | 1.4858 | | |

(The token column is `step × 65,536`; the last row of the first block and the
last row of the second block are the same point.)

### What was predicted, and what happened

The prediction was **pre-registered** before the run
(`docs/audit/13-what-i-did-2026-12-05.md`), from the published pilot's own
local slope (−0.1721 in log-log):

| | tokens | predicted bpb | measured bpb |
|---|---:|---:|---:|
| anchor (`pilot_v2`) | 65.5M | 1.4910 *(actual anchor)* | — |
| **this run** (`pilot_base`) | 200.0M | **~1.23** | **1.3512** |
| 1B run | 1.06B | ~0.92 | — |

Pre-registered decision rule: **above 1.42 → the slope claim is wrong**;
**below 1.20 → a bargain**.

**Measured 1.3512 — in-band. Not a rejection, not a bargain.** The slope claim
survives the rule, but the extrapolation was optimistic by **+9.9 % bpb**.

Two honest caveats:

1. **The pre-registration had a config mismatch.** The prediction was
   extrapolated from `pilot_v2`'s curve (anchor 1.4910 @ 65.5M, with
   `embed_scale` and `logit_softcap`), while the run trained **`pilot_base`**
   (`embed_scale 0.0`, `logit_softcap 0.0`) — which is the ADR 0004 ladder
   leader, so the *config choice* was right, but the *prediction* was anchored
   on a different configuration than the one that ran.
2. **The ladder's `pilot_base` row is not directly comparable.** It was
   measured on 4 val batches; this run used 16. On the same 16-batch protocol,
   *within this run*, 65.5M → 200.0M tokens gives **1.5683 → 1.3512 = −13.8 %
   bpb**, a measured log-log slope of **−0.1256** (shallower than the −0.1721
   the pilot's local slope claimed).

Re-anchoring on the **measured** slope, a 1.06B-token run projects to
**~1.096 bpb**, not 0.92. The 1B run is therefore **not** yet justified by the
pre-registered bargain rule.

### What this artifact is NOT

* **Not a chat model.** No instruction following, no tool use, no reliable
  generation quality. Belebele is at chance.
* **Not a long-context model.** Trained at seq 1024. Long-context claims
  require the extension probe, which has not been run.
* **Not the shipping shape.** This is the 53M ladder shape; Nano (275M) is a
  different, untrained model.
* **Not a tokenizer change.** The vocabulary is the shipping 32k byte-level BPE
  (sha256 `5e8267ac007fd2d42e502a2e719bea2e9c0019d50dbcdfa3b919689e2da7bdf2`).

## How to reproduce

```bash
python3 scripts/kaggle_run.py pilot_train --gpu \
  --bundle kislap/config.py,kislap/train/model_torch.py,kislap/train/pretrain.py \
  --kernel-source caasiyatnilab/kislap-pilot-data \
  --ablation pilot_base \
  --env KISLAP_STEPS=3052 \
  --env KISLAP_SEED=1337
```

Method, decision rules and the full ladder: `ablations/results.jsonl` and
`docs/audit/` in [github.com/baketko/kislap](https://github.com/baketko/kislap).
