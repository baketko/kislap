# Roadmap

Status legend: **done** · **active** · planned

The full phase map (0% → 100%), the operating loop, the capability contracts
and the definition of done live in **[docs/MASTER_LOOP.md](docs/MASTER_LOOP.md)**.
This file is the checklist view of the same plan.

| # | Milestone | Exit criteria | Status |
|---|---|---|---|
| M0 | Foundation | Repo, config blueprint, stdlib reference model, smoke BPE, T0 sandbox, NIM client, Console vault/server, tests | **done** |
| M1 | Kaggle loop + data audit | Push → run → fetch proven; corpus sizes audited; tokenizer bake-off published | **done** |
| M2 | Pilot pipeline | PyTorch model parity, pretrain loop, auto-bundler, pilot data/train kernels, first GPU run | **done** (31/31 selftest on T4, first real run published) |
| M3 | Tokenizer decision + pilot data | Loss bake-off picks the tokenizer; ~1B-token uint16 shards on Kaggle | **active** — tokenizer settled (bpe32k, ADR 0006/0007); a **4B-token** corpus is built and slice-verified on free GitHub runners, but fetching it into a Kaggle kernel is blocked on the Kaggle `HF_TOKEN` secret (AUDIT C9) |
| M4 | Pilot ablations | 53M pilot: architecture/mix/LR ablations; winners frozen into Nano | **active** — 5 rows recorded (`pilot_base` 3.7165 leads; `pilot_v2` 3.7034/1.4910 bpb awaits seed-1338) |
| M5 | Nano pretrain | 275M model, staged context 4k→8k→32k→64k, ~20B tokens on free T4 tiers | planned |
| M6 | Post-training | SFT on Filipino/English + reasoning traces (distilled from licensed teachers), tool-call format | **active** — factory + kernel + teacher all land; the corpus is the only open item (14 → hundreds) |
| M7 | Kislap Core | Agent harness: tools, MCP, RAG, memory, sandbox tiers, subagents, self-correction | **done** except self-correction's critique/escalation helpers (repair rounds run) |
| M8 | Forge + Bench + Console | Builder workflows, eval suite (incl. Verified Mode), credentials console polish | **bench run** (first real score published; Forge + Console v2 still planned) |
| M9 | Kislap Serve | One server, two API surfaces (OpenAI + Anthropic Messages), six-harness compatibility | code landed + security-hardened; torch KV backend proven (J1); **six-harness compatibility untested** |
| M10 | Multimodal | Frozen vision tower + projector, cached embeddings, captioning/VQA gate | planned |
| M11 | Kislap 1 Mini | ~600M applying everything Nano learned; beats Nano on the frozen bench | planned |

## M2 exit criteria (current focus)

- [x] Torch model matches the blueprint exactly (**52,932,352** params at the
      shipping 32k vocabulary) — verified on T4 (`selftest` `A1`)
- [x] RoPE / mask parity with the stdlib oracle — verified (err 0.0)
- [x] **Full-forward parity** oracle↔torch (all attention kinds, GQA, QK-norm, RoPE/NoPE, both flag sets) — `selftest` C3
- [x] Gradient checkpointing is numerically equivalent — verified (grad diff 0.0)
- [x] fp16 + GradScaler + Muon reduce loss on a T4
- [x] Self-test kernel: **31/31 on Tesla T4** (torch 2.11.0+cu130; 24/24 at the first gate) — artifact
      `artifacts/kaggle-kislap-selftest/output/selftest.md`
- [x] **Large-context attention**: `chunked` and `flex` backends agree with
      `sdpa` at **0.0** max-logit error (`D4`), and a 32k fp16
      forward+backward+step runs with an **empty mask cache** (`D5`)
- [x] **DDP across 2× T4** — `DDP_SMOKE_OK` (spawn, NCCL, rank-collective
      non-finite guard, AMP scale sync, resume)
- [x] `--compile` wired; long-context backend reachable from the CLI
      (`--attn-backend chunked`) with an sm75 guard for the known OOM trap
- [x] **Resume smoke**: the published pilot v2 checkpoint (HF
      `Caasiyatnilab/kislap-pilot`, 554 MB, sha-pinned) downloaded inside the
      kernel, rebuilt its config from the artifact, and continued training
      three steps through the real `--resume` path — `resumed_at: 300`,
      finite post-resume losses (24.78 → 24.55 on a random-token toy shard),
      clean finish. The audit's last open training-loop claim is closed.
- [x] Architecture upgrades adopted (ADR 0004) + ablation ladder generator
- [x] Tokenizer decision: **bpe32k** — parameter-parity confirmation
      (1.2896 < 1.3001 < 1.3078 bpb) → ADR 0006, upheld by the shuffled
      re-confirmation (v7, 0.27% < the 0.5% bar) → ADR 0007
- [x] **First real training run**: `kislap-pilot-train` v1 — 300 steps, 19.66M tokens,
      val_loss 5.78 → 4.78, checkpoints published (report: `artifacts/kislap-pilot-train/`)
- [x] A32 fixed: the pilot kernel can no longer train on a wrong-vocabulary corpus
- [x] Pilot train v2 on the **bpe64k** corpus — val_loss 6.035 → **4.9581** @ 300 steps,
      6,695 tok/s, 554 MB checkpoint downloaded end-to-end (`artifacts/kislap-pilot-train/output/`)
- [x] 200M-token uint16 corpus tokenized with **bpe32k**, interleaved across
      sources, 13-gram decontaminated, per-source counts published
      (`artifacts/kaggle-kislap-pilot-data/output/meta.json`)
- [x] **4B-token uint16 corpus** (4,000,028,806 train / 4,989,004 val, 44
      shards, ~8.0 GB; 7/7 slices agree — `scripts/verify_corpus.py`), built
      on seven free GitHub runners (run 47689547696)
- [ ] Ablation ladder: 7 pilot variants at ≥1 token/param, winners frozen into Nano
      (rows done: `pilot_base` 3.7165 leader · `pilot_deep` fails the rule ·
      `pilot_wide` fails the rule · `pilot_hd128` running)
- [x] **First bench published** (2026-12-04, `pilot_wide` @1000 steps):
      own_cloze **1.0042 bpb** / 57.4% next-token acc on 204,600 held-out
      tokens; Belebele tgl 24.0% / ceb 25.8% (≈25% chance — comprehension
      is not learned at this token count; that is what the bigger builds
      must move); decontamination drops = 0 from the eval side. Report:
      `ablations/bench-pilot-wide.{json,md}`

## M7 exit criteria (Kislap/Buntuan Core — built ahead of the GPU)

- [x] Flat tool-call dialect + registry + dispatcher (errors are results, never crashes)
- [x] Mode runtime: think (≤512 thinking tokens) / flash (no thinking) / boost (≤2048 + critique)
- [x] Agent loop with a replayable trace, malformed-call recovery and budgets
- [x] Durable typed memory (JSONL) with BM25 + bounded recency retrieval
- [x] RAG with **citations** (source handle per chunk, resolvable by Verified Mode)
- [x] Structured compaction that survives a compaction *and* a process restart
- [x] Stdlib MCP client (streamable HTTP 2026-07-28 + stdio) with flat-dialect mapping
- [x] Subagent orchestration (own context, token budget, artifact list) — composed into `Session`
- [~] Self-correction loop — bounded repair rounds run; the critique/escalation helpers exist but are not composed into a run
- [x] Verified Mode as a policy layer (verified / flagged)
- [x] Sandbox tier model (T0/T1) on top of the existing T0 rlimit sandbox
- [x] Output policy: Filipino/English output, Taglish input-only, enforced at runtime
- [x] **RAG and memory are callable tools** (`core/knowledge_tools.py`) — they were library-only until track 13, which is why `rag`/`memory` SFT tasks could not exist
- [x] **Tool-first policy** (`LoopConfig.require_tool_call`) — a model that would answer from its own weights when tools are available is nudged, not obeyed

## M6 exit criteria (post-training — the only phase that is genuinely early)

- [x] SFT trajectory factory: real workspaces, real sandbox, real verifier, **five** task classes (fix_test, terminal, rag, memory, math)
- [x] Anti-slop quality bar: no unmeasured outcome, wire round-trip through the runtime's own parser, license gate in code, **and a set gate that refuses the scripted stand-in**
- [x] A working license-gated teacher (NVIDIA Nemotron, ADR 0008) producing valid trajectories with real passed checks
- [x] The SFT kernel (`train/kernels/sft/run.py`): consumes the trajectories, dedups, reports the class/teacher mix, packs the stream into 65536-token shards (audit R18)
- [x] `--init-from` in the pretrain loop: weights-only initialisation with a fresh optimizer, step and token count
- [x] **Reasoning data without a teacher** (`train/cot_seed.py`): arithmetic, rate
      and elimination problems whose answers are *computed*, `teacher="authored"`,
      rendered through the runtime's own template and round-tripped through
      `split_thinking` at build time; a text-disjoint holdout is graded by
      `train/reason_eval.py` into `correct / wrong / no_answer / no_number /
      incomplete`, so a truncated answer is never reported as a wrong answer
- [x] **The first measured reasoning number** — the seed run (`make reason`)
      trains in-kernel from a pinned seed (no dataset, no credential) and writes
      `reason_eval.json`; the accuracy and the status counts on 40 held-out
      problems are that number. **Measured (kernel v6, commit `be050a0`):
      accuracy 0.15 (6/40), answered 40/40, `no_answer`/`no_number`/`incomplete`
      all 0, so every miss is a real wrong answer — arith 0/14, rate 1/13,
      logic 5/13, mean 2.62 reasoning steps.** Evidence: `reason_eval` event and
      `reason_eval.json` in the kernel output (40 problems, `summary.statuses`,
      `per_kind`); the run trained 400 steps / 6,553,600 tokens / 8.889 epochs
      over 750,389 tokens in 12 shards. In-sample caveat: the kernel logs
      `val_same_as_train`, so `val_bpb 0.0467` is a fit number, not
      generalisation; the reasoning number *is* held-out (text-disjoint seed
      holdout, graded by `train/reason_eval.py`)
- [ ] **A few hundred trajectories** — the pool is 14 and growing (best-of-N, API-only, no GPU quota)
- [ ] **The SFT run itself** — gated on the 200M pretraining checkpoint
- [ ] A bench score before/after, so the SFT is judged rather than narrated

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
