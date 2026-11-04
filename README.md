# Kislap 🌩️

A from-scratch **Filipino/English edge LLM family** — small enough to run on a phone,
sharp enough to be useful — plus its own agent harness.

> Working name of record: **Kislap** (Filipino: *spark / gleam*).
> First model: **Kislap 1 Nano** (~275M params, 64k context target).

## What this repo will contain

| Component | Role |
|---|---|
| `kislap/config.py` | Architecture blueprint (single source of truth) |
| `kislap/model/` | Model code — stdlib reference (now), PyTorch trainer (M3+) |
| `kislap/data/` | Tokenizer + data pipeline (smoke BPE now; 48k SuperBPE bake-off in M1) |
| `kislap/train/` | Training loops for Kaggle/Colab T4s (M2+) |
| `kislap/sandbox/` | Tiered execution sandbox (T0 rlimits now; proot/WASM later) |
| `kislap/console/` | Kislap Console — local credential UI + vault |
| `kislap/core/` | Agent harness: tools, memory, RAG, subagents, MCP (M8+) |
| `docs/` | Research intel, decisions |

## Locked decisions

- **Name:** Kislap (`Kislap 1 Nano` first; `Kislap 1 Mini` ~600M later)
- **Architecture:** dim 1024, 20 layers, 16 heads / 4 KV, head_dim 64, SwiGLU, RMSNorm,
  QK-norm, RoPE (theta 1e6) + NoPE every 4th layer, 3 local (w=2048) : 1 global attention,
  tied embeddings, 48k vocab, 64k max context (staged: 4k → 8k → 32k → 64k)
- **Budgets:** ~20B tokens on free T4 tiers (Kaggle + Colab); tokenizer/data recipes tested
  on a 50M pilot first
- **Training philosophy:** ablation ladder on the pilot; winners ship in Nano
- **NIM teachers** (key lives in opencode's credential store) power distillation data
- **Verified Mode:** deliverables are verified or flagged — never silently wrong

## Quickstart (local checks — must stay green)

```bash
bash scripts/check.sh
```

Runs the stdlib-only unit tests + an end-to-end pipeline smoke test
(config → tokenizer → reference forward → sandbox → vault → NIM status).
No third-party packages required on-device; GPU work runs remotely.

## Status

**M0 — foundation.** Repo scaffold, stdlib reference implementation, smoke tokenizer,
T0 sandbox, NIM client, Console vault + server, tests. See `docs/`.
