# The premium-data plan — every capability, its data, and its status

Date: 2026-12-04 · Owner requirement: *"100% high-quality premium data from
coding, languages, sandbox, sub-agents, multimodal understanding, agentic
coding and workflows, terminal use, RAGs, memory, etc."*

## 0. The one distinction that decides everything

The listed capabilities are of **two kinds**, and they need different data:

1. **Knowledge** (languages, code, math, facts) → learned at **pretraining**
   from large, quality-filtered corpora. The 200M pilot corpus already has
   this shape (EN 50 / FIL 20 / code 25 / math 5).
2. **Behaviors** (tool calls, terminal use, RAG citations, memory writes,
   sub-agent delegation, sandbox discipline, mode discipline) → learned at
   **post-training (SFT)** from *trajectories*, not from web text. No amount
   of fineweb teaches a model to emit `<|tool_call|>` and then wait for
   `<|tool_result|>`.

A model trained on web data alone will *know* Filipino and code but will
**never** act agent-like. The behavior data must be manufactured — and this
repo has an unusual advantage: **the harness itself is the data factory**
(§3).

## 1. Progress right now (the honest dashboard)

| Layer | Status | Evidence |
|---|---|---|
| Pretraining pipeline | ✅ working, proven on T4 | 24/24 selftest; pilot runs |
| Pretraining corpus | ✅ 200M tokens built (pilot-scale) | `artifacts/kaggle-kislap-pilot-data/output/meta.json` |
| Pretrained weights | 🔶 **53M pilot only** — val 3.7165 @1000 steps (≈0.3% of Nano's planned 20B tokens) | `ablations/results.jsonl` |
| Tokenizer | ✅ bpe32k, parity-proven | ADR 0006/0007 |
| Behavior data (SFT) | ❌ **zero** | nothing exists yet (P5 0%) |
| Distillation pipeline + license gate **in code** | ❌ client only; gate is prose (ADR 0002) | `kislap/nim.py` |
| Multimodal | ❌ not started (P9) | ROADMAP |
| Bench scores | ❌ bench code fixed, first run in flight | `kislap-bench` |
| Agent harness (the data factory) | ✅ built + P7 gate green | `tests/test_p7_gate.py` |

## 2. Pretraining data (kind 1) — what to upgrade for the 1B/20B builds

| Capability | Current source | Upgrade for Nano | License status |
|---|---|---|---|
| Filipino | fineweb-2 `fil_Latn`, FineWeb2-HQ-Plus, HLPT2.0, c4-fil (4 sources, 20%) | keep 4 sources; target ≥400M Filipino tokens at the 20B scale so the language is not a rounding error | all open ✅ |
| English | fineweb-edu `sample-100BT` (50%) | keep — it is already education-quality-filtered | open ✅ |
| Code | **codeparrot-clean = Python only** (25%) | **multi-language**: add JS/TS/Java/C++/Go/Rust + real repo files; candidates: The Stack v2 (gated — needs an accept), StarCoder2 data, or per-language open mirrors | ⚠️ verify per-source |
| Math | open-web-math (5%) | keep; consider +proof-style data later | open ✅ |
| Terminal / sandbox / tools | ❌ none in pretraining | **correct by design** — these are behaviors, not text (§3) | — |
| Multimodal | ❌ none | P9: image→text pairs, cached tower embeddings; LLM stays text-first | later |

Rule carried from the audit: every source must **fail loudly** on
underdelivery and publish per-source counts (already implemented).

## 3. Behavior data (kind 2) — "the harness is the data factory"

The SFT trajectories must be in **exactly the wire format the runtime
enforces** (flat `<|tool_call|>` JSON lines, `<|think|>` blocks with mode
budgets, `<|tool_result|>` with matching ids). Any other format is a silent
train/serve mismatch. The pipeline that produces them:

1. **Scripted tasks** — the P7-gate family: "read these files, fix the
   failing test, explain the change", run the terminal tool in the real
   sandbox, real edits on disk, real re-runs. The harness records a
   **replayable trace** — that trace *is* an SFT example.
2. **Teacher reasoning** — the *thinking* and *wording* come from the user's
   NIM teachers (Gemma / Qwen3 / DeepSeek-R1 / SEA-LION class — allowed;
   **Llama-family outputs forbidden**), inserted into the trace's
   `<|think|>` spans. The **license gate must become code**: a teacher
   allowlist + a refusal, not prose (this closes the spec-7 gap).
3. **Mix** (per 10k trajectories, target): agentic coding 30% · terminal
   use 20% · RAG-with-citations 15% · memory ops 10% · sub-agent
   delegation 10% · mode discipline (think/flash/boost same task) 10% ·
   Taglish-in → FI/EN-out 5%.
4. **Verified quality bar** — every trajectory must end in a *real* passing
   check (test run, sandbox exit 0, resolvable citation). Failed attempts
   are kept as **recovery** examples only when they end in the bounded
   self-correction ladder — a model trained only on successes never learns
   to repair.
5. **Multimodal (P9)** — caption/VQA pairs over the same harness trace
   format (image tokens in, text out); comes after the text model exists.

**Storage/shape**: JSONL, one trajectory per line, exactly
`SessionResult.to_json()`-shaped; decontaminated against the bench sets with
the same 13-gram shingle probe.

## 4. Sequencing (what unblocks what)

| Step | Unblocks | Cost |
|---|---|---|
| 1. Ladder finish (7 rows) → ADR 0008 (Nano shape) | the 20B-token build | GPU (running) |
| 2. **SFT trace factory v0** (harness + scripted tasks, no model needed) | behavior data — CPU-side, starts now | phone |
| 3. **License gate in code** + NIM distillation client wiring | teacher reasoning for traces | CPU |
| 4. Nano pretrain (staged ctx, θ staged per the research note) | the model | 12–17 GPU-weeks |
| 5. SFT on trajectories (+ DPO-style preference pass later) | the *assistant* | ~1–2 GPU-weeks |
| 6. Bench + Verified Mode gate (Belebele first, BATAYAN when accessible) | the proof | GPU |

## 5. The 100% bar, stated honestly

"100% premium data" is reached when **every trajectory** in SFT (a) carries a
real check that ran, (b) names its teacher and license, (c) survives
decontamination, and (d) is replayable from its trace — and **every
pretraining source** publishes counts and fails loudly. That bar is
enforceable by the existing Verified-Mode machinery; the plan above is what
feeds it.
