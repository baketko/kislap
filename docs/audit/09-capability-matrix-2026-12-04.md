# Track 9 — Capability matrix (the owner's list, capability by capability)

> **Superseded on 2026-12-05 by
> [`10-deep-audit-2026-12-05.md`](10-deep-audit-2026-12-05.md)** where the
> two disagree (requirement counts, selftest counts, probe validity). Kept
> as the capability-by-capability map; §1 of Track 10 is the authoritative
> 13-requirement ledger.

Date: 2026-12-04 · Scope: *"architecture, tokenizer, features and
capabilities, coding, agentic coding and workflows, multimodal
understanding, terminal use, sub agents, memory, RAGs, sandbox and more"*
— each mapped to: **state** (what exists and is proven), **gap** (what is
missing), **next** (the concrete move). Companion to Track 8 (§2 = the 13
locked requirements; §5b = the OWASP pass; §5c = the verification passes).

Legend: ✅ working+proven · 🟡 built, not proven at scale · 🔴 planned.

## 1. Architecture

| Piece | State | Evidence / gap | Next |
|---|---|---|---|
| Blueprint 275M (20×1024, GQA 16/4, SwiGLU 3072, QK-norm, RoPE θ=1e6 + NoPE every 4th, 3:1 local:global, tied, 32k) | ✅ exact + parity-proven | selftest 24/24 (`A1`, `C1–C3`); parity 0.0 | — |
| Long-context backends (flex + chunked, no (T,T) mask) | ✅ proven on T4 | `D4` 0.0 err, `D5` 32k step, empty cache | J1 rerun (quota reset) |
| KV-cache inference decoder (torch) | ✅ code + tests; 🟡 hardware | `J1` written; quota ran out before its run | selftest v11 at reset |
| Inference-time extension (rope_pos_scale / PI) | ✅ code | probe kernel + config knob; caught+fixed the cached-path gap (`d007d3a`) | run the probe on a pilot ckpt |
| Staged θ discipline | ✅ knob (`--rope-theta`) | context-1m.md | use at the 32k/64k stages |
| Global-ratio 1:8 ablation | 🔴 | needed only for >256k ambitions | pilot-scale ablation later |

**Verdict: advanced and honest** — every architecture claim has a named
hardware check; the two open items are runs, not designs.

## 2. Tokenizer

| Piece | State | Evidence / gap |
|---|---|---|
| bpe32k, parameter-parity chosen | ✅ | ADR 0006 + 0007 (two independent protocols) |
| Trained on the real mix (FIL/EN/code) | ✅ | bake-off mix; sha-pinned per corpus |
| Gaps | 🟡 | math absent from the bake-off mix (5% of corpus); digit-aware variant unexecuted; multi-language code fertility unmeasured |

**Next:** add math + JS/TS samples to the next tokenizer retrain; the
decision rule is already pre-registered (0.5% bpb).

## 3. Coding

| Piece | State | Evidence |
|---|---|---|
| Code in pretraining | 🟡 Python-only 25% (codeparrot-clean) | meta.json |
| Code in the harness | ✅ real file tools + real test runs | P7 gate: read → fix → run → verify |
| SFT coding trajectories | ✅ factory v0 offline | `fix_test-0001` carries a real unittest check |
| Bench for code | 🔴 HumanEval/MBPP generation tasks | after the serving path |

**Next (in order):** multi-language code corpus for the 1B build →
code-SFT at scale from the factory → HumanEval-style scoring.

## 4. Agentic coding & workflows

| Piece | State | Evidence |
|---|---|---|
| Flat tool dialect + registry + dispatcher (errors are results) | ✅ | `core/tools.py`, 19 loop tests |
| Replayable trace | ✅ | `LoopResult.trace`; P7 gate asserts replayability |
| Real-workflow SFT (multi-step: run→fix→re-run→explain) | ✅ v0 trajectory | `fix_test-0001` |
| Workflows *at scale* (many task templates) | 🔴 | factory has 2 tasks; needs the task library (30+ templates) |
| Workflow eval | 🔴 | needs an agentic bench (task completion rate) |

## 5. Terminal use

| Piece | State | Evidence |
|---|---|---|
| Sandboxed one-command tool (no shell concat, tier policy) | ✅ | `workspace.command` → T1/T2 tiers; P7 gate runs real unittest |
| Terminal SFT trajectory | ✅ v0 offline | `terminal-0001` (grep check passed) |
| Multi-command sessions, env/state carry-over | 🔴 | v0 is one-shot commands; stateful shell is a T2 feature |

## 6. Sub-agents

| Piece | State | Evidence |
|---|---|---|
| Orchestrator + delegation tool + artifact store | 🟡 library-only | `core/subagents.py`; no production caller (F7) |
| Composition into Session | 🔴 | not wired |
| SFT delegation trajectories | 🔴 | factory has no delegate task yet |

**Next:** compose `Orchestrator` behind `SessionConfig(subagents=True)`
+ one delegate task in the factory. CPU-side, no GPU.

## 7. Memory

| Piece | State | Evidence |
|---|---|---|
| Durable typed JSONL store + BM25 + recency | ✅ | `core/memory.py`; wired in Session recall |
| Memory SFT trajectories | 🔴 | no memory task in the factory yet |

## 8. RAG

| Piece | State | Evidence |
|---|---|---|
| Chunk → BM25 index → retrieve → cite (resolvable handles) | ✅ | `core/rag.py`; citations feed Verified Mode |
| Compaction-survives-restart | ✅ | tested |
| RAG SFT trajectories | 🔴 | no rag task in the factory yet |

## 9. Sandbox

| Piece | State | Evidence |
|---|---|---|
| T0 rlimits + env scrub | ✅ | `sandbox/t0.py`; OWASP pass |
| T1/T2 tier policy (network none/allowlist/full) | ✅ code, 🟡 thinly used | only workspace.command consults tiers today |
| Sandbox SFT (untrusted inspection flows) | 🔴 | — |

## 10. Multimodal understanding

| Piece | State | Evidence |
|---|---|---|
| Vision tower + projector + cached embeddings | 🔴 P9 | honest scope at 275M: captioning/OCR-ish/VQA |
| Interleaved image-text training data | 🔴 | after the text model |

**Verdict:** the only capability on the owner's list with **zero code** —
by design (P9 comes after the text model; pretending otherwise would be
the slop this project forbids).

## 11. Serving / compatibility

| Piece | State | Evidence |
|---|---|---|
| OpenAI + Anthropic wire formats, token auth, trace | ✅ | 26 serve tests; OWASP pass |
| checkpoint → ChatModel loader | ✅ code, 🟡 J1 run pending | `kv_cache.chat_model_from_checkpoint` |
| Six-harness smoke | 🔴 | after J1 |

## 12. Data & evaluation

| Piece | State | Evidence |
|---|---|---|
| 200M-token corpus, decontaminated, per-source counts | ✅ | meta.json; bench drop=0 |
| Bench (loglikelihood) | ✅ **first score published** | `ablations/bench-pilot-wide.json`: 1.0042 bpb / 57.4% NT-acc; Belebele at chance (honest baseline) |
| SFT trajectory factory + license gate | ✅ v0 | `teachers.py`, `sft_examples.py`, `trace_factory.py` |
| Long-context probe | ✅ code | `longctx_probe` — runs when quota resets |
| 1B-token corpus | 🔴 | the token-count lever that moves Belebele |

## 13. The week's hard boundary

**Kaggle weekly GPU quota exhausted (30.00/30.00 h)** — the selftest v11
(J1) push is refused until the reset; `pilot_v2` (started before the
cutoff) still completes and will land its row. Everything else in this
track is CPU-side and continues.

## 14. Priority order (post-reset)

1. selftest v11 → J1 green closes F6 fully (KV decoder hardware-proven)
2. longctx probe on the pilot checkpoint → the first extension numbers
3. ladder rows 5–7 → ADR 0008 (Nano shape)
4. factory task library (delegate/memory/rag/multimodal-ready) → the
   behavior dataset grows without GPU
5. 1B-token corpus build → the token lever
6. Nano pretrain (staged, θ staged, chunked backend) → the model
