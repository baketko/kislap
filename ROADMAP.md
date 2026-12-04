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
| M7 | Kislap Core | Agent harness: tools, MCP, RAG, memory, sandbox tiers, subagents, self-correction | in progress (core built; P7 gate green) |
| M8 | Forge + Bench + Console | Builder workflows, eval suite (incl. Verified Mode), credentials console polish | planned |
| M9 | Kislap Serve | One server, two API surfaces (OpenAI + Anthropic Messages), six-harness compatibility | code landed + security-hardened; six-harness compatibility untested |
| M10 | Multimodal | Frozen vision tower + projector, cached embeddings, captioning/VQA gate | planned |
| M11 | Kislap 1 Mini | ~600M applying everything Nano learned; beats Nano on the frozen bench | planned |

## M2 exit criteria (current focus)

- [x] Torch model matches the blueprint exactly (52,850,432 params at 64k vocab) — verified on T4
- [x] RoPE / mask parity with the stdlib oracle — verified (err 0.0)
- [x] **Full-forward parity** oracle↔torch (all attention kinds, GQA, QK-norm, RoPE/NoPE, both flag sets) — `selftest` C3
- [x] Gradient checkpointing is numerically equivalent — verified (grad diff 0.0)
- [x] fp16 + GradScaler + Muon reduce loss on a T4
- [x] Self-test kernel: **22/22 on Tesla T4** (torch 2.11.0+cu130) — includes the
      C3 full-forward parity, C4 softcap and the new I1 checkpoint-roundtrip check;
      H1 now verifies the shipping bpe32k tokenizer
- [x] **Resume smoke**: the published pilot v2 checkpoint (HF
      `Caasiyatnilab/kislap-pilot`, 554 MB, sha-pinned) downloaded inside the
      kernel, rebuilt its config from the artifact, and continued training
      three steps through the real `--resume` path — `resumed_at: 300`,
      finite post-resume losses (24.78 → 24.55 on a random-token toy shard),
      clean finish. The audit's last open training-loop claim is closed.
- [x] Architecture upgrades adopted (ADR 0004) + ablation ladder generator
- [x] Tokenizer loss bake-off run: **bpe64k wins by 2.78%** → ADR 0005 (provisional)
- [x] **Parameter-parity confirmation** of the tokenizer (equal budget, stratified val) —
      Kaggle `kislap-tokenizer-loss` v6: **bpe32k wins** (1.2896 < 1.3001 < 1.3078 bpb)
      → ADR 0006
- [x] **Shuffled re-confirmation** (v7, P12 fix applied) — bpe64k nominally wins by
      **0.27%**, below the pre-registered 0.5% bar → **bpe32k upheld (ADR 0007)**;
      no corpus rebuild needed, the pinned builder stays correct
- [x] **First real training run**: `kislap-pilot-train` v1 — 300 steps, 19.66M tokens,
      val_loss 5.78 → 4.78, checkpoints published (report: `artifacts/kislap-pilot-train/`)
- [x] A32 fixed: the pilot kernel can no longer train on a wrong-vocabulary corpus
- [x] Pilot train v2 on the **bpe64k** corpus — val_loss 6.035 → **4.9581** @ 300 steps,
      6,695 tok/s, 554 MB checkpoint downloaded end-to-end (`artifacts/kislap-pilot-train/output/`)
- [ ] 1B-token uint16 corpus tokenized with **bpe32k** (ADR 0006; `pilot_data` defaults to it)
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

- ~~**Tokenizer (ADR 0006, pending re-confirmation)**~~ — **settled**: the
  shuffled re-run (ADR 0007) upheld bpe32k; the 64k flip attempt came in
  below the 0.5% bar. The optional second-seed tie-breaker is pre-registered
  in ADR 0007 but not scheduled.
- **Nano shape**: the 32k vocabulary frees budget that can go to depth
  (a 22-layer variant re-solved at 32k) or to FFN width (default, ffn 3072).
  The pilot ladder decides; until then the default stays one-variable-changed.

## Non-goals (for now)

- Training from scratch on-device.
- Depending on Ollama or any local runtime at inference time (recon only).
- Llama-family teacher outputs (license gate forbids them).
