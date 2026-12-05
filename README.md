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
| `kislap/core/` | Agent harness — built and tested (tools, modes, memory, RAG, compaction, MCP, Verified Mode, language policy; subagents composed through `Session`; MCP server launcher still open) |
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

**M2/M3 — pilot pipeline and tokenizer. Done (one open item).** The PyTorch
model matches the blueprint exactly (**52,932,352** params at the shipping 32k
vocabulary); the `kislap-selftest` kernel passes **31/31 on a Tesla T4**
(torch 2.11.0+cu130; 30/30 + 1 CPU-only skip on the free CPU tier) —
RoPE/mask parity with the stdlib oracle (err 0.0),
chunked cross-entropy equal to the naive path, gradient-checkpoint
equivalence, fp16 + GradScaler + Muon verified, **DDP across 2× T4**
(`DDP_SMOKE_OK`), a **32k forward+backward+step with no materialised
mask** (the `chunked` backend), and **J2–J7**: `reconfigure` policy, RoPE
identity, KV `pos_scale` parity, RoPE cache keys, selective `logits_at`,
and the checkpoint→decoder round-trip. The tokenizer is settled on evidence:
**bpe32k** (ADR 0006 parameter-parity + ADR 0007 shuffled re-confirmation).
A 200M-token interleaved, 13-gram-decontaminated corpus is built and
published. Open: the **1B-token** corpus.

**M4 — ablation ladder. Active.** Row 1 of 7: `pilot_base` (53M, 1000 steps,
65.5M tokens) — val loss 6.0184 → **3.7165**, 7,884 tok/s on one T4. The
runner and the decision rule are stated in `docs/audit/08-project-audit-2026-12-04.md`.

**The model itself is not trained yet.** No Nano weights exist; the harness
(`kislap/core/`), the serving layer (`kislap/serve/`) and the bench
(`kislap/train/kernels/bench/`) are built and tested, but a torch inference
path and a bench score are still open. The honest capability ledger is
[`docs/audit/08-project-audit-2026-12-04.md`](docs/audit/08-project-audit-2026-12-04.md) §4.

See [`ROADMAP.md`](ROADMAP.md) for milestones and [`docs/AUDIT.md`](docs/AUDIT.md)
for the correctness audit and open risks.
