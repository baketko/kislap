# Roadmap

Status legend: **done** · **active** · planned

The full phase map (0% → 100%), the operating loop, the capability contracts
and the definition of done live in **[docs/MASTER_LOOP.md](docs/MASTER_LOOP.md)**.
This file is the checklist view of the same plan.

| # | Milestone | Exit criteria | Status |
|---|---|---|---|
| M0 | Foundation | Repo, config blueprint, stdlib reference model, smoke BPE, T0 sandbox, NIM client, Console vault/server, tests | **done** |
| M1 | Kaggle loop + data audit | Push → run → fetch proven; corpus sizes audited; tokenizer bake-off published | **done** |
| M2 | Pilot pipeline | PyTorch model parity, pretrain loop, auto-bundler, pilot data/train kernels, first GPU run | **active** |
| M3 | Tokenizer decision + pilot data | Loss bake-off picks the tokenizer; ~1B-token uint16 shards on Kaggle | active |
| M4 | Pilot ablations | 53M pilot: architecture/mix/LR ablations; winners frozen into Nano | planned |
| M5 | Nano pretrain | 275M model, staged context 4k→8k→32k→64k, ~20B tokens on free T4 tiers | planned |
| M6 | Post-training | SFT on Filipino/English + reasoning traces (distilled from licensed teachers), tool-call format | planned |
| M7 | Kislap Core | Agent harness: tools, MCP, RAG, memory, sandbox tiers, subagents, self-correction | planned |
| M8 | Forge + Bench + Console | Builder workflows, eval suite (incl. Verified Mode), credentials console polish | planned |
| M9 | Kislap Serve | One server, two API surfaces (OpenAI + Anthropic Messages), six-harness compatibility | planned |
| M10 | Multimodal | Frozen vision tower + projector, cached embeddings, captioning/VQA gate | planned |
| M11 | Kislap 1 Mini | ~600M applying everything Nano learned; beats Nano on the frozen bench | planned |

## M2 exit criteria (current focus)

- [x] Torch model matches the blueprint exactly (52,850,432 params at 64k vocab) — verified on T4
- [x] RoPE / mask parity with the stdlib oracle — verified (err 0.0)
- [x] **Full-forward parity** oracle↔torch (all attention kinds, GQA, QK-norm, RoPE/NoPE, both flag sets) — `selftest` C3
- [x] Gradient checkpointing is numerically equivalent — verified (grad diff 0.0)
- [x] fp16 + GradScaler + Muon reduce loss on a T4
- [x] Self-test kernel: 19/19 on Tesla T4; **21 checks** now (C3 parity, C4 softcap) — T4 re-run pending
- [x] Architecture upgrades adopted (ADR 0004) + ablation ladder generator
- [x] Tokenizer loss bake-off run: **bpe64k wins by 2.78%** → ADR 0005 (provisional)
- [🔄] **Parameter-parity confirmation** of the tokenizer (equal budget, stratified val) — Kaggle `kislap-tokenizer-loss` v6
- [x] **First real training run**: `kislap-pilot-train` v1 — 300 steps, 19.66M tokens,
      val_loss 5.78 → 4.78, checkpoints published (report: `artifacts/kislap-pilot-train/`)
- [x] A32 fixed: the pilot kernel can no longer train on a wrong-vocabulary corpus
- [🔄] Pilot train v2 on the **bpe64k** corpus (the run that counts for P3)
- [ ] 1B-token uint16 corpus tokenized with **bpe64k** (pilot_data rerun with the winning tokenizer)
- [ ] Ablation ladder: 7 pilot variants at ≥1 token/param, winners frozen into Nano

## M7 exit criteria (Kislap/Buntuan Core — built ahead of the GPU)

- [x] Flat tool-call dialect + registry + dispatcher (errors are results, never crashes)
- [x] Mode runtime: think (≤512 thinking tokens) / flash (no thinking) / boost (≤2048 + critique)
- [x] Agent loop with a replayable trace, malformed-call recovery and budgets
- [x] Durable typed memory (JSONL) with BM25 + bounded recency retrieval
- [x] RAG with **citations** (source handle per chunk, resolvable by Verified Mode)
- [x] Structured compaction that survives a compaction *and* a process restart
- [x] Stdlib MCP client (streamable HTTP 2026-07-28 + stdio) with flat-dialect mapping
- [ ] Subagent orchestration (own context, token budget, artifact list)
- [ ] Self-correction loop (bounded retry → critique → escalation)
- [ ] Verified Mode as a policy layer (verified / flagged)
- [ ] Sandbox tier model (T0/T1/T2) on top of the existing T0 rlimit sandbox
- [ ] Output policy: Filipino/English output, Taglish input-only, enforced at runtime

## Open decisions blocking the next phase

- **Tokenizer (ADR 0005)**: the bake-off was confounded (+16.4M params at pilot
  scale) and its val slice was English-only. The confirmation run decides; if
  it contradicts, ADR 0006 supersedes — do not edit ADR 0005 in place.
- **Nano shape**: the 64k vocabulary frees budget that can go to depth
  (`KislapConfig.nano_deep_64k`, 22 layers) or to FFN width (default, ffn 2544).
  The pilot ladder decides; until then the default stays one-variable-changed.

## Non-goals (for now)

- Training from scratch on-device.
- Depending on Ollama or any local runtime at inference time (recon only).
- Llama-family teacher outputs (license gate forbids them).
