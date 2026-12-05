---
license: apache-2.0
library_name: pytorch
tags:
  - kislap
  - research-checkpoint
  - not-for-deployment
---

# Kislap pilot checkpoints — 53M-parameter ladder artifacts (NOT assistants)

Two research checkpoints from the Kislap ablation ladder. Both are **loss-curve
artifacts**, not chat models: they have no instruction following, no tool use,
and no reliable Filipino/English generation quality. Do not deploy them.

**Read the folder names carefully: none of the numbers are context lengths.**
Both checkpoints were trained at **sequence length 1024**. `32k`/`64k` in the
names refer to the tokenizer vocabulary of the shape, and `1000` is the step
count. The configs allow longer sequences; the *training* context was 1024.

## `pilot-wide-32k-1000/latest.pt`

| Field | Value |
|---|---|
| sha256 | `b6e22c74dd91dcb2f34e6ec38378beb9a54470b75b717b787129181244d1b69d` |
| Size | 497,438,347 bytes |
| Parameters | 52,947,520 (32k vocab, tied embeddings) |
| Architecture | 8×576, SwiGLU FFN 1984, 9 Q / 3 KV heads, QK-norm, RoPE θ=1e6, NoPE every 4th, 3:1 local(512):global, zero-init residual |
| Training | 1000 steps / 65,536,000 tokens, **seq 1024**, fp16 + GradScaler, grad checkpointing, Muon 0.01 + AdamW 0.001, WSD |
| Data | 200M tokens: EN 50 / Filipino 20 (4 sources) / code 25 / math 5, 13-gram decontaminated |
| Result | val_loss **3.7490**, val_bpb **1.5094** (bytes/token 3.5833, 16 val batches = 131,072 tokens) |
| Provenance | kernel `caasiyatnilab/kislap-pilot-train` v7 · seed 1337 |
| License | Apache-2.0 (code and weights) |

This row answered one pre-registered question — *"does width beat the
blueprint shape at equal parameters?"* — and the answer was **no**
(+0.87% val loss at −1.2% throughput vs `pilot_base`).

## `pilot-v2-64k/latest.pt` — legacy, unverified

| Field | Value |
|---|---|
| sha256 | `2b981143fa147a57d12c106bcbab55ff09038d3dc3be4cc175dfeb825068632c` |
| Size | 554,029,387 bytes |
| Shape | 64k-vocabulary pilot (the superseded vocabulary); the exact step count and training length are **not recorded in this repo** |
| Status | legacy artifact kept for provenance; do not cite it as a result |

If you need a documented checkpoint, use `pilot-wide-32k-1000`. The ladder's
shape leader remains `pilot_base` (10×512, val 3.7165); Nano (275M) is a
different, untrained model.

## What these are NOT

* **Not chat models.** 1000 steps on 65M tokens is a loss-curve artifact
  (val 6.0 → 3.75); no instruction following, no tool use.
* **Not long-context models.** Training was at seq 1024. Long-context claims
  require the extension probe, which has not been run at the time of writing.
* **Not the shipping shape.** Do not treat `pilot-wide` as the Nano blueprint.

## How to reproduce

```bash
python3 scripts/kaggle_run.py pilot_train --gpu \
  --bundle kislap/config.py,kislap/train/model_torch.py,kislap/train/pretrain.py \
  --kernel-source caasiyatnilab/kislap-pilot-data \
  --ablation pilot_wide --env KISLAP_STEPS=1000
```

Method, decision rules and the full ladder: `ablations/results.jsonl` and
`docs/audit/` in [github.com/baketko/kislap](https://github.com/baketko/kislap).
