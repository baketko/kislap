# 0002 — Kaggle automation & pilot pipeline decisions (M1/M2)

Status: accepted · Date: 2026-11

## Kaggle automation

- The official Kaggle CLI v2 **cannot install on this device** (`rpds-py` needs a
  Rust toolchain). Decision: drive the **legacy REST API directly** from stdlib.
  - Auth: `Authorization: Bearer <KGAT_...>` — enforced (401 otherwise).
  - `POST /api/v1/kernels/push` takes camelCase **JSON** (not multipart).
  - `GET  /api/v1/kernels/status?userName=&kernelSlug=`,
    `GET /api/v1/kernels/output?userName=&kernelSlug=` (files + inline log).
  - Implemented in `kislap/train/kaggle_api.py` with transient-only retries
    (URLError/RemoteDisconnected/SSL EOF/5xx/429; never 4xx).
- Kaggle username + token live in the vault; ported via `scripts/set_credential.py`.
- Kernels that need our package get it via **auto-bundling**
  (`jobs.bundle_sources`, used by `scripts/kaggle_run.py --bundle`): module
  sources are embedded and installed into `sys.modules` before the main code.
  (No registry/GitHub needed; proven by an end-to-end local test.)
- A kernel's output can feed another kernel via `kernel_sources`
  (`kaggle_run.py --kernel-source owner/slug`) — this is how pilot data reaches
  the pilot trainer without phone round-trips.

## Pilot pipeline (M2)

- Pilot model: `KislapConfig.pilot()` — **52,768,512 params** (dim 512, 10
  layers, 8/2 heads, ff 1408, local window 512). Ablation ladder on top of it.
- Tokenizer for the pilot comes from the bake-off winner, published to HF Hub
  (`scripts/hf_publish.py`, stdlib `kislap/train/hf_hub.py`).
- Data mix for the pilot follows intel §5.4, scaled: EN 50% · FIL 20%
  (3 sources) · code 25% · math 5% → uint16 shards (100M tokens ≈ 200MB each).
- Training: `kislap/train/pretrain.py` (fp16 + GradScaler on T4, Muon+AdamW,
  WSD, resumable checkpoints); first GPU run is a short 300-step smoke.

## Teacher license gate (from intel §6)

- Adopted as-is: block class C teachers; Llama outputs would force a "Llama"
  name prefix (rejected); Gemma 4 (Apache-2.0), Qwen3 (Apache-2.0),
  DeepSeek-R1 (MIT), SEA-LION v4.5 MIT variants, NVIDIA Open-Model-License
  models are the preferred teacher pool. Record per-sample teacher +
  license class in dataset manifests.
