# Kislap 🌩️

A from-scratch **Filipino/English edge LLM family** — small enough to run on a phone,
sharp enough to be useful — plus its own agent harness.

> Working name of record: **Kislap** (Filipino: *spark / gleam*).
> First model: **Kislap 1 Nano** (~275M params, 64k context target).

> **This repo is the reference implementation.** The successor family is
> **Buntuan** (Filipino: *constellation / cluster of stars*) — see
> [`docs/MASTER_LOOP.md`](docs/MASTER_LOOP.md) §0.1–0.2 for the name's
> uniqueness evidence, the naming convention, and the migration checklist.
> Buntuan inherits the *proven code and the audit trail*, and re-derives its
> own architecture, vocabulary, corpus and measurements.

## What this repo contains

| Component | Role |
|---|---|
| `kislap/config.py` | Architecture blueprint (single source of truth) |
| `kislap/model/reference.py` | Stdlib forward pass — the correctness oracle for parity tests |
| `kislap/data/` | Tokenizer + data pipeline (smoke BPE, corpus audit) |
| `kislap/train/` | PyTorch model + pretraining loop, Kaggle REST client, auto-bundler |
| `kislap/train/kernels/` | The code that actually runs on Kaggle (data, training, selftest, bake-offs) |
| `kislap/sandbox/` | Tiered execution sandbox (T0 rlimits now; proot/WASM later) |
| `kislap/console/` | Kislap Console — local credential UI + vault (hardened against CSRF) |
| `kislap/core/` | Agent harness — **planned (M7)**; contracts in `docs/MASTER_LOOP.md` §5 |
| `docs/` | [Intel](docs/research/), [decisions](docs/decisions/), [audit](docs/AUDIT.md) |

Start with [`docs/README.md`](docs/README.md) — the documentation index.

## Locked decisions

- **Name:** Kislap (`Kislap 1 Nano` first; `Kislap 1 Mini` ~600M later)
- **Architecture:** dim 1024, 20 layers, 16 heads / 4 KV, head_dim 64, SwiGLU, RMSNorm,
  QK-norm, RoPE (theta 1e6) + NoPE every 4th layer, 3 local (w=2048) : 1 global attention,
  tied embeddings, 32k vocab (ADR 0006), 64k max context (staged: 4k → 8k → 32k → 64k)
- **Budgets:** ~20B tokens on free T4 tiers (Kaggle + Colab); tokenizer/data recipes tested
  on a 50M pilot first
- **Training philosophy:** ablation ladder on the pilot; winners ship in Nano
- **NIM teachers** (key lives in opencode's credential store) power distillation data
- **Verified Mode:** deliverables are verified or flagged — never silently wrong

## Quickstart (local checks — must stay green)

```bash
bash scripts/check.sh     # or: make check
```

Runs `compileall` + `pyflakes` + the stdlib-only unit tests + an end-to-end pipeline
smoke test (config → tokenizer → reference forward → sandbox → vault → NIM status).
No third-party packages required on-device; GPU work runs remotely:

```bash
make selftest   # pushes the hardware self-test kernel to Kaggle (GPU)
```

## Status

**M0 — foundation. Done.** Scaffold, reference model, smoke tokenizer, T0 sandbox,
NIM client, Console vault + server, tests.

**M1 — Kaggle loop + data audit. Done.** Push → run → fetch proven end-to-end;
corpus sizes audited; tokenizer bake-off run and published to
`Caasiyatnilab/kislap-tokenizers` (public, 4 candidates).

**M2 — pilot pipeline. Active.** PyTorch model matches the blueprint exactly
(52,768,512 params); the `kaggle-selftest` kernel passes **13/13 on a Tesla T4**
(torch 2.11.0+cu130): RoPE/mask parity with the stdlib oracle (err 0.0), chunked
cross-entropy equal to the naive path, gradient-checkpoint equivalence, fp16 +
GradScaler + Muon all verified. Remaining: tokenizer decision by val bits/byte, 1B-token
shard build, 1k-step pilot run.

See [`ROADMAP.md`](ROADMAP.md) for milestones and [`docs/AUDIT.md`](docs/AUDIT.md)
for the correctness audit and open risks.
