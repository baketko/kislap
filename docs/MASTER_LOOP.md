# BUNTUAN — Master Loop Engineering Prompt

**Build Buntuan — a from-scratch Filipino/English edge LLM family (Buntuan 1
Nano ~275M, 64k context; Buntuan 1 Mini ~600M later) on free Kaggle/Colab T4
GPUs, plus the agent harness that makes it useful.**

This file is the operating system for the project. It is designed to be
**pasted into an agent session** and run repeatedly, or read as the project's
engineering constitution. It contains everything needed to take the project
from 0% to 100% without rediscovering context: the spec, the loop, the gates,
the capability contracts, the failure modes, and the definition of done.

Working tree today: `/storage/emulated/0/OpenCode.android-projects/kislap`
(the proven **Kislap reference implementation** — see §0.2)
State of truth: this file + `docs/AUDIT.md` + `ROADMAP.md` + `CHANGELOG.md` +
`docs/decisions/*.md` + `docs/audit/*.md`.

---

## 0. How to use this document

You are an AI developer continuing this project. Work the **loop** (§3) until
the current phase's gate passes, then move to the next phase. Never skip a
gate; never claim a result you cannot point at an artifact for.

**Every iteration of the loop must end with:** a green local gate, a commit,
and an updated state (docs/ROADMAP/CHANGELOG). If a loop cannot make
progress on its own, it must end with a *written, evidence-backed* blocker
(a failing check, an API limit, a quota), never with a guess.

---

## 0.1 Identity — the name, and why it is free

**Buntuan** (Filipino: *constellation, a cluster of stars*). Each model in the
family is a star; the family is the constellation. The metaphor also states
the thesis: at 275M, one model is not the product — the *constellation* of
models, harness and tools is.

**Uniqueness verification (2026-11-29, before adoption):**

| Registry | Query | Result |
|---|---|---|
| Hugging Face models / datasets / spaces | `buntuan` | **0 hits** (0 / 0 / 0) |
| PyPI | `buntuan` | free (404) |
| npm | `buntuan` | free (404) |
| GitHub | `buntuan` | one unrelated repo (an Australian oyster business) |
| Web | `"Buntuan" AI model LLM` | no results |

Rejected candidates and why: `ulap` (an existing AI-coder project named
ULAP), `sindi` (8 HF models, PyPI taken), `tubo` and `sulat` (PyPI + npm
taken, HF models present), `sinag` (npm taken), `tawag` / `bisang` / `palayok`
/ `tindig` / `kapat` (6+ GitHub repos each — mostly unrelated student
projects, but too crowded for a permanent name).

**Naming convention (fixed):**

| Thing | Name |
|---|---|
| Family | **Buntuan** |
| Models | **Buntuan 1 Nano** (~275M), **Buntuan 1 Mini** (~600M) |
| Serving binary / server | `buntuan-serve` (Buntuan Serve) |
| Agent harness | `buntuan-core` (Buntuan Core) |
| Builder workflow | `buntuan-forge` (Buntuan Forge) |
| Eval suite | `buntuan-bench` (Buntuan Bench) |
| Python package | `buntuan/` (mirrors `kislap/`) |
| HF org / repos | `<org>/buntuan-1-nano`, `<org>/buntuan-tokenizers` |
| Control tokens | `<|mode:flash|>`, `<|think|>`, `</|think|>`, `<|tool_call|>` |

**Rule:** the name is never reused for another project, and any collision
found later is resolved by renaming the *new* thing, not this one.

---

## 0.2 Lineage — what carries over from Kislap

Buntuan is a **new model family**, not a rename of the old one. It starts
from the Kislap codebase because that code is *proven*, not because the name
is convenient.

**Carried over (reuse as-is):** the stdlib correctness oracle and the
full-forward parity gate, the PyTorch model + chunked-CE training loop, the
Kaggle push/poll/download loop and the auto-bundler, the data kernels, the
Bench protocol, the security model (vault + the `--env` credential guard),
and the whole audit trail in `docs/audit/` + `docs/decisions/`.

**Rebuilt from scratch for Buntuan:** the `buntuan/` package, the model
config and the tokenizer (re-chosen with Buntuan's own data mix), the corpus,
the agent harness, the serving layer, the eval suite and every artifact that
carries the old name.

**The migration checklist (P0 of the Buntuan tree):**

1. Copy `kislap/` → `buntuan/`, keeping the module boundaries identical
   (the parity tests and the audit trail only transfer if the code does).
2. Re-point every import; the local gate must stay green with zero behaviour
   change — the diff is a rename, and the rename is proven by the same
   133 tests plus the same T4 selftest.
3. Re-issue the naming tokens: model card, HF repo, server binary, control
   tokens (`<|tool_call|>` etc. stay stable — they are wire format, not
   branding).
4. Start the Buntuan corpus and tokenizer bake-off **from scratch** with the
   improved protocol (parameter parity + stratified validation), so Buntuan's
   tokenizer decision rests on Buntuan's own evidence, not on Kislap's.

**Do not carry over:** Kislap's *conclusions* as if they were Buntuan's
facts. The architecture, the vocabulary and every measured number must be
re-derived under Buntuan's own protocol. The bake-off result that selected
bpe64k for Kislap is a prior, not a result for Buntuan.

---

## 1. Mission and spec (the authoritative requirements)

These are the user's locked requirements. Quote them when judging work; they
are not negotiable without an explicit new instruction from the user.

1. **Family "Kislap"**: Buntuan 1 Nano (~275M params, 64k context), then Mini
   ~600M. **Nano first**, and Nano must include the improvements.
2. **Languages**: must produce **Filipino and English outputs**. Taglish is an
   **input format only** — understand it, never output it.
3. **Modes**: default is **think-by-default but fast**; plus **Flash** (no
   thinking) and **Boost**.
4. **Coding quality**: senior-developer-level workflows for complex,
   open-ended builds.
5. **"100%"** claims only via **Verified Mode** (verified or flagged) — no
   silent BS claims.
6. **Ollama is recon only**; never depend on it.
7. **Distillation** from the user's NVIDIA NIM teachers, license-gated; **no
   Llama-family outputs**.
8. **Native tools**: tool calling, MCP, RAG, memory, sandbox, subagents,
   self-correction.
9. **Compatibility**: OpenCode, Cline, Kilo, Claude Code, DeepSeek Harness,
   Codex — and it must **survive context compaction**.
10. **Compute**: free Kaggle/Colab T4 GPUs. Data from free Kaggle/Colab
    sources.
11. **Pilot mix**: English 50% / Filipino 20% (3 sources) / code 25% / math 5%.
12. **Tokenizer** chosen by **val bits/byte**, not compression alone.
13. **Test everything. Use skills and MCPs.**

### Non-negotiables (the golden rules)

- **On-device code is stdlib-only.** The phone has no numpy/torch. Anything
  importable by local tests must be stdlib-only. Heavy code lives under
  `kislap/train/` and is proven on Kaggle.
- **Tests are part of the definition of done.** New module → new test.
  Anything touching torch/datasets/tokenizers must also pass the
  `make selftest` Kaggle GPU gate.
- **Secrets never enter git or chat.** The vault (`~/.kislap/vault.json`,
  0600) is the only home for keys. **Never** put a credential in a pushed
  kernel: `scripts/kaggle_run.py --env` writes values into the kernel *source*,
  and `kernels_pull` retrieves it. Use Kaggle UI secrets + `os.environ`.
- **Docs live in `docs/`** — research in `docs/research/`, decisions in
  `docs/decisions/`, audits in `docs/audit/`.
- **ADRs**: one decision per ADR; never edit an accepted ADR's *decision*
  (supersede it); every ADR states its **cost**; every number in an ADR points
  at code, a test, or an artifact.
- **Evidence rule**: a capability claim needs (a) a check that proves it and
  (b) a published artifact. "Should work" is not a result.

---

## 2. Current state (2026-11-29) — read this first

### 2.0 Update — 2026-12-04 (the authoritative state)

> **2026-12-05:** [`audit/11-deep-audit-2026-12-05.md`](audit/11-deep-audit-2026-12-05.md)
> is the current requirement ledger and supersedes the counts below where
> they disagree (5 implemented · 8 partial · 0 absent; the long-context
> probe was invalid until Track 10 and the 1M math was corrected; the probe
> still has not produced a number — the GPU queue timed it out).

The table in §2.1 is the **2026-11-29 snapshot** and is kept for history.
This block is the current one; the audit behind it is
[`audit/10-deep-audit-2026-12-05.md`](audit/10-deep-audit-2026-12-05.md),
with [`audit/08-project-audit-2026-12-04.md`](audit/08-project-audit-2026-12-04.md)
as the previous round.

| Area | State on 2026-12-05 |
|---|---|
| Repo | 60+ commits, **998** local stdlib tests green (`bash scripts/check.sh`), Apache-2.0, git remote `baketko/kislap` (private, subtree-synced) |
| Blueprint | Nano `20×1024`, 16/4 heads, hd 64, SwiGLU 3072, **vocab 32k**, `273,985,024` params, 64k ctx. Pilot `10×512`, ffn 1952, `52,932,352` params |
| Tokenizer | **bpe32k** (ADR 0006 parameter-parity + ADR 0007 shuffled re-confirmation) |
| GPU gate | `selftest` **31/31** on Tesla T4 (torch 2.11.0+cu130, 2026-12-05) — artifact `artifacts/kaggle-kislap-selftest/output/selftest.md`; CPU tier 30/30 + 1 skip |
| Phase D | **proven**: D4 chunked/flex/sdpa agree at **0.0** max-logit error; D5 32k step with an empty mask cache; `DDP_SMOKE_OK` on 2× T4; `--compile` wired; `--attn-backend chunked` reachable from the CLI with an sm75 guard |
| Data | **200M tokens** (EN 50 / FIL 20 across 4 sources / code 25 / math 5), interleaved, 13-gram decontaminated, per-source counts published. The 1B-token build is still open |
| Ladder (P3) | **5 rows recorded**: `pilot_base` leads (val **3.7165** @1000 steps, 7,884 tok/s); `pilot_deep`, `pilot_wide`, `pilot_hd128` all fail ADR 0004; `pilot_v2` (3.7034) is at the bar but its seed-1338 confirmation is missing. Tracker: `ablations/results.jsonl` |
| Core (P7) | **built and gated**: tools, modes, memory, RAG, compaction, MCP, Verified Mode, language policy, workspace, sandbox tiers — P7 gate green (a real sandbox run, a real edit, a real re-run). Subagents are composed into `Session` via the `delegate` tool (2026-12-05); the MCP server launcher and `selfcorrect`'s critique/escalation helpers remain library-only |
| Serve (P6) | transport complete + hardened (OpenAI + Anthropic, per-launch token, Host/Origin); **no torch backend** — a checkpoint → `ChatModel` path is still open |
| Bench (P8) | runner written and fixed (deterministic checkpoint pick, correct choice scoring), **never run**; the NLI slot stays `UNAVAILABLE` (no Filipino XNLI exists; BATAYAN `SEA-NLI` is manual-gated) |
| Not started | Forge, multimodal, Nano pretrain, Mini, SFT/distillation, the torch inference path, the 1B corpus |
| Blocked on the owner | the BATAYAN account that accepted the gate is **not** the account in the vault; the family-name decision (Kislap vs Buntuan) |

### 2.1 The 2026-11-29 snapshot (history)

This is the state of the **Kislap reference implementation** — the code and
the evidence Buntuan inherits. Buntuan's own ledger starts empty except for
this table and §0.2's checklist.

| Area | State |
|---|---|
| Repo | 135 commits, **1,100** local stdlib tests green (`bash scripts/check.sh`) |
| Blueprint | Nano `20×1024`, 16/4 heads, hd 64, **SwiGLU 3072**, **vocab 32k**, `273,985,024` params, 64k ctx. Pilot `10×512`, ffn 1952, `52,932,352` params |
| Tokenizer | **bpe32k adopted** (ADR 0006) — parameter-parity bpb 1.2896 vs 48k 1.3001 vs 64k 1.3078 |
| Oracle | stdlib reference model; **full-forward parity** now proven on T4 hardware (`C3`) |
| GPU gate | `selftest` **31/31 passed, 0 skipped** on T4 (torch 2.11.0+cu130), C3 parity and C4 softcap included — artifact `artifacts/kaggle-kislap-selftest/output/selftest.md` |
| In flight | none on GPU. The 200M pilot finished (val_bpb 1.3512, `ablations/results.jsonl`); the 4B corpus is built; the 4B run waits on the Kaggle `HF_TOKEN` secret, the TPU probe on Persona verification |
| Bench | Protocol **frozen** in `docs/audit/06-bench.md`; minimal loglikelihood runner written (`kislap/train/kernels/bench/run.py`), not yet run |
| Audit | `01-security`, `02-numerics`, `03-protocols`, `05-design`, `06-bench`, `07-capability` (done, each with a verification pass) |
| Core | **started**: tool dialect, modes, loop, memory, RAG, compaction, MCP, subagents, verify, selfcorrect, language policy, `Session` composition, workspace tools. P7's end-to-end gate is the next milestone |
| Not started | Forge (builder), Console v2, multimodal path, Nano pretrain, Mini |

**Buntuan's first three moves** (from the Kislap state above):

1. **P0 — the rename-and-prove migration** (§0.2): `kislap/` → `buntuan/`,
   same behaviour, same green gate. Cheap, and it makes every later artifact
   unambiguous.
2. **P1 — Buntuan's own tokenizer + corpus bake-off**, under the improved
   protocol (parameter parity + stratified validation + published parameter
   counts), so Buntuan's vocabulary rests on Buntuan's evidence.
3. **P2 — the agent harness core** (tool dialect → tool loop → memory → RAG →
   compaction → MCP): it needs no trained model, so it compounds while the
   GPU is busy.

**Two facts that change how you read everything else:**

- The tokenizer bake-off was **confounded** (a bigger vocabulary bought a
  bigger embedding table: +16.4M params, +31% of the pilot model) and its
  validation slice was **English-only**. ADR 0005 adopted 64k per the
  pre-registered rule *provisionally*; the parameter-parity run (v5) is the
  check. If it contradicts, write **ADR 0006** — do not edit ADR 0005.
- `pilot_train` had **never** run on real data before 2026-11-29. Every
  training claim in `docs/AUDIT.md` before that date came from the *oracle*
  and the *selftest*, not from a training run. Say so plainly.

---

## 3. THE LOOP (the core protocol)

Run this loop until the current phase gate passes. Each iteration is one
unit of work with a verifiable outcome.

```
┌─ 0. ORIENT ───────────────────────────────────────────────┐
│ read this file + docs/AUDIT.md + ROADMAP.md + last 5 commits │
│ check the vault exists (never print its contents)            │
│ check in-flight Kaggle kernels (status only, no credentials)  │
│ run: bash scripts/check.sh   → must be ALL GREEN              │
└───────────────────────────┬──────────────────────────────────┘
                            ▼
┌─ 1. SELECT ───────────────────────────────────────────────┐
│ pick ONE task from the phase map (§5) or the task ledger    │
│ priority: (a) unblock a running GPU job, (b) fix a finding │
│   with severity high, (c) gate-critical, (d) capability work │
│ state the task in one sentence before starting               │
└───────────────────────────┬──────────────────────────────────┘
                            ▼
┌─ 2. IMPLEMENT ────────────────────────────────────────────┐
│ smallest change that closes the task                         │
│ tests first when behaviour changes (red → green → refactor)  │
│ keep the stdlib boundary: no third-party import reachable    │
│   from a local test                                          │
│ secrets only via the vault; never in source, logs, or chat    │
└───────────────────────────┬──────────────────────────────────┘
                            ▼
┌─ 3. VERIFY ───────────────────────────────────────────────┐
│ local gate:  bash scripts/check.sh                          │
│ GPU gate:    python3 scripts/kaggle_run.py selftest --gpu   │
│   (only when the change touches torch/datasets/tokenizers)   │
│ data gate:   a kernel that proves the data is what you claim │
└───────────────────────────┬──────────────────────────────────┘
                            ▼
┌─ 4. RECORD ───────────────────────────────────────────────┐
│ update docs/AUDIT.md (finding + status)                     │
│ update ROADMAP.md (exit criteria, only with evidence)        │
│ update CHANGELOG.md (what changed for the user)             │
│ write/update an ADR if a decision changed (never edit in place)│
│ publish the artifact (json/md) the claim rests on             │
└───────────────────────────┬──────────────────────────────────┘
                            ▼
┌─ 5. COMMIT ───────────────────────────────────────────────┐
│ one commit per unit of work, message: "kislap: <what> (<why>)"│
│ never commit secrets; never commit artifacts you can't explain │
└───────────────────────────┬──────────────────────────────────┘
                            ▼
┌─ 6. REFLECT ──────────────────────────────────────────────┐
│ what did this loop teach us that changes the plan?           │
│ update the risk register (§8) and the task ledger             │
│ → next iteration, or advance the phase if the gate passed     │
└──────────────────────────────────────────────────────────────┘
```

### Loop rules

- **One task per iteration.** A commit that changes three subsystems is three
  commits.
- **A failed loop is still a loop.** Record the failure as a finding; a
  documented dead end is progress. Never fake a pass.
- **Never spend GPU quota on a question you cannot state.** Write the
  question and the decision rule *before* pushing the kernel.
- **Prefer a small pilot over a big run.** A 1000-step pilot (1.6 GPU-h)
  answers a shape question; a 20B-token Nano run (days) does not.
- **When a subagent is available, use it for a *bounded, file-isolated*
  audit track** (one file, no commits) and keep the implementation for
  yourself. Subagents have died twice on provider errors — never depend on
  one; the plan must work if it returns nothing.

### The task ledger

Keep it in `ROADMAP.md` as checkboxes. The loop always picks the **highest
unchecked item in the current phase**, except when a live GPU job needs
unblocking.

---

## 4. The phase map (0% → 100%)

Status legend: ✅ done · 🔄 active · ⬜ planned. Percentages are *honest
effort/evidence*, not calendar promises.

### P0 — Foundation ✅ (100%)

Repo scaffold, config blueprint, stdlib oracle, smoke BPE, T0 sandbox, NIM
client, Console vault+server, Kaggle API client, auto-bundler, HF publisher,
~133 stdlib tests, `check.sh` gate.

**Gate (met):** `bash scripts/check.sh` green; no third-party import
reachable from local tests.

### P1 — Data + tokenizer 🔄 (90%)

- [x] Corpus mix audited (EN 50 / FIL 20 / code 25 / math 5)
- [x] Tokenizer bake-off harness (val bits/byte, per-vocab models)
- [x] **Decisive 3-way run** → bpe64k wins by 2.78%
- [x] ADR 0005 (adopt 64k, re-solve budget)
- [x] **Parameter-parity confirmation** → bpe32k wins (ADR 0006), upheld by
      the shuffled re-confirmation (ADR 0007)
- [x] **200M-token uint16 corpus** tokenized with bpe32k, interleaved across
      sources, 13-gram decontaminated, per-source counts published
      (`artifacts/kaggle-kislap-pilot-data/output/meta.json`)
- [x] **4B-token uint16 corpus** (4,000,028,806 train / 4,989,004 val, 44
      shards, ~8.0 GB) built by seven free GitHub runners (run 47689547696);
      7/7 slice manifests agree (`scripts/verify_corpus.py`, exit 0)
- [ ] Corpus *inside a Kaggle kernel* — blocked on the Kaggle `HF_TOKEN`
      secret (AUDIT C9); the repo is private and the GitHub token belongs to
      another account

**Gate:** a corpus whose tokenizer is the adopted one, whose mix matches the
spec, whose validation split is held out **per source**, with published token
counts — and a tokenizer decision that survives a parameter-parity check.
*Met at 4B tokens on CPU runners; the Kaggle half is a credential, not code.*

### P2 — Training correctness ✅ (100%)

- [x] Torch model + chunked CE (no T4 OOM), Muon, WSD schedule, resume guard
- [x] **31/31 selftest on T4** (2026-12-05; 24/24 at the 2026-12-04 gate) — artifact published
- [x] **Numerics hardening** (ADR-free, `docs/audit/02-numerics.md`):
      one softcap path, bf16 guard, safe resume, RNG state, `weights_only`,
      parameter-count conventions
- [x] **Full-forward parity** oracle↔torch (`C3`), softcap/logits agreement
      (`C4`)
- [x] **Large-context + DDP** (`D4` 0.0 backend agreement, `D5` 32k step
      with no materialised mask, `DDP_SMOKE_OK` on 2× T4)

**Gate:** met — **31/31** on Tesla T4 (2026-12-05; 24/24 at the original
gate), artifact in `artifacts/`, and every torch claim in the docs traceable
to a named check.

### P3 — Pilot evidence 🔄 (15%)

The ablation ladder at pilot scale (52.8M, 1000 steps ≈ 2.3 GPU-h each):
architecture (`pilot_deep`, `pilot_wide`, `pilot_hd128`), attention
(`pilot_win512`, `pilot_all_rope`), training (`pilot_v2` = embed_scale +
softcap), plus LR/mix sweeps.

**Gate:** every variant within 1% of the base parameter count (enforced by
`scripts/ablation_configs.py` — verified: all seven pilot variants are
within 0.12%), each with a val_bpb and a throughput number, and a
**pre-registered decision rule** (e.g. ">0.5% bpb at <5% throughput
cost") written *before* the runs. Winner(s) frozen into the Nano config by an
ADR.

**Status:** row 1 of 7 done (`pilot_base`: val 3.7165 @ 1000 steps,
7,884 tok/s; tracker `ablations/results.jsonl`). **Two repairs before the
next row**: the runner must emit `val_bpb` (`KISLAP_BYTES_PER_TOKEN`) and the
val estimate must be raised from 4 to ≥16 batches, because a 32k-token
estimate cannot resolve a 0.5% rule (`docs/audit/02-numerics.md` N16).

### P4 — Nano pretrain ⬜ (0%)

275M model, 20 layers, 32k vocab, staged context (4k → 8k → 32k → 64k),
~20B tokens on free T4 tiers.

**Gate:** a val curve that improves monotonically after warmup, a resumable
checkpoint that survives a kernel restart, and a published bpb trajectory.

**Hard rules:** never let one bad run eat the quota — checkpoint every N
steps, download the checkpoint, and be able to resume from the downloaded
file. Publish the token/tok-s/val-bpb table as an artifact.

### P5 — Post-training ⬜ (0%)

SFT on Filipino + English, reasoning traces (think/flash/boost), tool-call
format, license-gated distillation from the user's NVIDIA NIM teachers
(**no Llama-family outputs**), Taglish **input** robustness with Filipino/English
**output** enforcement.

**Gate:** the three modes produce observably different behaviour (flash emits
no thinking block; think emits a bounded one; boost emits a longer one plus
tool use), and a Taglish-input test shows Filipino/English output.

### P6 — Serving: "Buntuan Serve" 🔄 (40%)

One process, two API surfaces: OpenAI-compatible (`/v1/chat/completions`,
`/v1/models`) for OpenCode/Cline/Kilo/Codex/DeepSeek Harness, plus an
**Anthropic Messages** route (`/v1/messages`) for Claude Code, which does
*not* translate. Load safetensors directly (vLLM proves safetensors loads
without GGUF conversion); GGUF/llama.cpp is the edge route, not a dependency.
Ollama: recon only.

**Status (2026-12-04):** the wire formats, the auth model (per-launch token,
Host/Origin checks before auth), the trace log and 26 tests are done, and the
harness backend (`session_backend`) is wired. **The missing half is the
model:** there is no torch KV-cache decoder and no `checkpoint → ChatModel`
factory, so the server can only serve `--demo` or a caller-written backend.

**Gate:** the same model answers through all six harnesses with one prompt and
one tool call; a 64k context survives a compaction round-trip.

### P7 — Buntuan Core (the agent harness) ✅ (85%)

See §6 for the contracts. Build order: tool schema + registry → tool loop →
MCP client → memory → RAG → compaction → subagents → sandbox tiers →
self-correction → Verified Mode.

**Status (2026-12-04):** the whole chain is implemented, stdlib-only and
tested — flat tool dialect with structured errors, mode budgets, the tool
loop with a replayable trace, durable typed memory (BM25 + recency), RAG with
resolvable citations, structured compaction that survives a restart, the MCP
client (streamable HTTP + stdio), workspace file tools with path
containment, sandbox T0/T1/T2, Verified Mode (verified/flagged) and the
Taglish output policy. The **P7 gate is green**: a scripted task reads real
files, runs a real failing test inside the sandbox, fixes it through the
tool, re-runs it, and has the explanation verified against that run.

**Open:** the MCP client still has no launcher that connects a server from a
config file, and `selfcorrect`'s critique/escalation helpers are unused
(`Session`'s repair rounds use only `build_correction_prompt`).
**Resolved 2026-12-05:** subagents are composed — `Session(subagents=[...])`
copies the tool registry, registers the `delegate` tool, and each subagent
runs in a fresh context with its own budget and artifacts.

**Gate:** a scripted task ("read these files, fix the failing test, explain
the change") completes end-to-end through the harness with every step logged
and replayable.

### P8 — Bench + Verified Mode 🔄 (45%)

Protocol frozen (`docs/audit/06-bench.md`): teacher-forced loglikelihood
first (Belebele `tgl_Latn` + `ceb_Latn` negative control, XNLI `fil`,
Global-MMLU Filipino, own holdout cloze), with **13-gram decontamination**
and a published drop count; generation tasks (IFEval, HumanEval, MBPP,
Taglish-output check) after the serving path exists.

**Corrections (2026-12-04):** `facebook/xnli` has **no Filipino config** —
the slot cannot exist as written. The BATAYAN NLI set (`aisingapore/SEA-NLI`)
is **manual-gated**; `aisingapore/NLR-NLI` is summarization data, not NLI.
The runner therefore records the slot as `UNAVAILABLE` and the protocol
document needs the same correction. The runner itself is written and was
fixed in this audit (deterministic checkpoint selection, correct choice
scoring) — but **it has never run**, so no score exists yet.

**Gate:** a score without a decontamination count is not a result; baselines
are scored by the identical code path in the identical kernel; the private
holdout runs at most twice per model version.

### P9 — Multimodal ⬜ (0%)

A vision tower (CLIP/SigLIP) + a 2-layer projector into the LLM embedding
space, keeping the LLM text-first. At 275M the honest scope is captioning,
OCR-ish reading and VQA — not 7B-class "seeing". The projector and the data
pipeline come first; the tower is frozen.

**Gate:** image→caption and image→question-answering work on a held-out set,
with the vision tower's output cached so the LLM can be trained text-only
first.

### P10 — Forge + Console v2 ⬜ (0%)

Forge: the builder workflow — one command that takes a spec, emits a
config/plan, runs the pilot, and freezes a decision with an ADR.
Console v2: credential store with per-key scopes, audit log, and **no secret
values in any response**.

**Gate:** a new model variant can be specified, piloted and frozen by a human
who did not write the pipeline.

### P11 — Buntuan 1 Mini ⬜ (0%)

~600M, applying everything Nano learned. Nano must include the improvements
(spec 1) — Mini is not where the ideas land for the first time.

**Gate:** Mini beats Nano on the frozen bench at equal tokens/param ratio,
and its serving path is the same code with a different checkpoint.

### P12 — Release hardening ⬜ (0%)

Security review (§9), protocol review, reproducible build (pinned deps,
tokenizer hashes, corpus hashes), model card, license audit (data + teachers),
and a one-command local demo.

**Gate:** a stranger can clone, run the check gate, reproduce a published
number, and understand every claim's provenance.

---

## 5. Capability contracts (what "built" means)

These are the definitions the implementation must satisfy. Write the test
first.

### 5.1 Reasoning modes (spec 3)

| Mode | Thinking | Use when | Budget |
|---|---|---|---|
| **Think** (default) | yes, bounded | normal work | ≤ 512 thinking tokens |
| **Flash** | **none** | latency-critical, simple | 0 |
| **Boost** | yes, long + tools + self-critique | hard/open-ended | ≤ 2048 thinking tokens + tool rounds |

The mode is a **control block** in the prompt (`<|mode:flash|>`), enforced by
the runtime: Flash must not emit a thinking block; Think must stop at its
budget; Boost may call tools and must run a critique pass before answering.
"Think-by-default but fast" means the default budget is small, not that
thinking is skipped.

### 5.2 Tool calling (spec 8)

The 275M model cannot reliably emit nested JSON schemas. Use a **flat**,
constrained dialect:

```json
{"tool": "read_file", "args": {"path": "src/app.py"}, "id": "t1"}
```

- Tools are listed in the system prompt as `name — one-line description`.
- The model emits **one JSON object per line** inside a `<|tool_call|>` block.
- Parallel calls = multiple lines in one block.
- The runtime executes them, returns `<|tool_result|>` blocks with the same
  `id`, and the model continues.
- **Unknown tool / malformed JSON** → the runtime returns a structured error
  result (never a crash), and the model may retry once.
- Contract test: a scripted mock model emits a call; the runtime dispatches
  it, formats the result block, and records the round-trip.

### 5.3 MCP (spec 8)

- A **stdlib MCP client** speaking the streamable-HTTP transport, plus a
  **stdio** transport for local servers.
- MCP tools are **mapped into the same flat tool schema** (§5.2) — the model
  never sees MCP's JSON Schema.
- Tool names are namespaced (`mcp__server__tool`) and truncated to a short
  description; the tool list is budgeted against the context.
- Server credentials come from the vault only.

### 5.4 Memory (spec 8)

Two tiers, both real:

- **Session memory**: in-context, compacted (§5.7).
- **Durable memory**: a JSONL store of typed entries — `fact`, `decision`,
  `artifact`, `preference` — each with an id, timestamp, source, and
  confidence. Retrieval = BM25 over the entry text (stdlib, no embeddings
  required) plus recency weighting; an embedding index is optional and must
  degrade gracefully to BM25.

### 5.5 RAG (spec 8)

Chunk → index (BM25 + optional embeddings) → retrieve → **cite**. Every
retrieved chunk carries a source id; Verified Mode requires the citation to
resolve to a stored artifact, or the claim is flagged (§5.8).

### 5.6 Sandbox (spec 8)

Tiered, and the tier is a policy decision, not a flag soup:

| Tier | Filesystem | Network | Use |
|---|---|---|---|
| **T0** | read-only scratch | none | untrusted inspection |
| **T1** | workspace rw | proxied allowlist | coding agents (default) |
| **T2** | workspace rw | full | trusted, user-approved |

`kislap/sandbox/t0.py` exists (rlimit subprocess). Extend it to the tier
model, with per-call timeouts, output caps, and an env scrub — never a shell
string built by concatenation.

### 5.7 Subagents + compaction (spec 9)

- **Subagents**: the model dispatches a subagent with a task description and
  a token budget; the subagent runs in its own context and returns a result
  plus its artifact list. Orchestrator merges. Model choice must avoid
  end-of-life providers (`deepseek-ai/deepseek-v4.1-flash` is EOL as of
  2026-11-16 and killed the last subagent); working choices:
  `nvidia/nemotron-3.5-lightning-30b-a3b`, `nvidia/stepfun-ai/step-5-preview`.
- **Compaction**: when the context crosses the threshold, the transcript is
  replaced by a **structured state** — goal, decisions, open questions,
  artifacts, next action — not a text truncation. The state is written to
  disk, so a compaction survives a process restart (spec 9).

### 5.8 Verified Mode (spec 5)

A claim is either **verified** (a check ran, its artifact is published, its
input hashes are recorded) or **flagged** (it could not be checked — and the
flag says why). The runtime never renders an unverified claim as "100%",
"perfect", or "always". The mode is a **policy layer**, not a prompt phrase:
it gates the final answer, not the model's beliefs.

### 5.9 Self-correction

A failed tool call, a failing test, or a low-confidence answer triggers a
bounded retry with the *error as context*, then a critique pass (Boost), then
an explicit escalation ("could not verify X") rather than a confident guess.

### 5.10 Multimodal (P9)

Vision tower frozen → per-image embeddings cached → a 2-layer projector maps
them into the LLM embedding space as pseudo-tokens. The LLM stays text-first.
Honest scope at 275M: captioning, OCR-ish reading, VQA. **Do not** claim
fine-grained spatial reasoning or counting at this scale without evidence.

---

## 6. Verification matrix — where each claim is proven

| Claim class | Proves it | Artifact |
|---|---|---|
| Config, param counts, schedules, parsers | local stdlib tests | `bash scripts/check.sh` output |
| Model math vs the design | `selftest` **C3** (full-forward parity, oracle↔torch) | `artifacts/…/selftest.json` |
| AMP/optimizer behaviour on hardware | `selftest` A–F | `selftest.json` |
| Data pipeline | the `pilot_data` kernel + `meta.json` | `meta.json` |
| Tokenizer choice | `tokenizer_loss` report (parameter-parity) | `report.json` |
| Shape/ablation claims | `pilot_train` runs at equal params | per-variant `val` events |
| Capability claims | `bench` runner (frozen protocol) | `bench.json` |
| Tool/MCP/RAG/memory behaviour | local stdlib tests + scripted harness runs | test output |
| Harness compatibility | six-harness smoke (P6) | smoke log |
| Security | `docs/audit/01-security.md` + regression tests | audit + tests |

**Never cite a claim from a weaker row than the one it needs.** A "the model
works" claim needs row 6; a "the harness works" claim needs row 7.

---

## 7. The audit protocol (six tracks + spec review)

Re-runnable, each track writes exactly one file under `docs/audit/` and
touches no other file (so tracks can run in parallel):

| Track | File | Focus |
|---|---|---|
| 0 Spec | `00-spec-review.md` | every one of the 13 requirements: IMPLEMENTED / PARTIAL / PLANNED / ABSENT, with file:line; plus an honesty audit of every claim in the docs |
| 1 Security | `01-security.md` | secrets, path traversal, SSRF/TLS, sandbox escape, vault handling, pushed-source leakage |
| 2 Numerics | `02-numerics.md` | model math, loss path, optimizer, AMP, experiment design (is the measurement fair?) |
| 3 Protocols | `03-protocols.md` | HF/Kaggle API semantics, LFS, mount layout, retry/backoff, idempotency |
| 4 Kernel execution | `04-kernel-execution.md` | does the pipeline actually run end-to-end on the hardware, and what does it prove? |
| 5 Design | `05-design.md` | module depth, the stdlib/torch boundary, duplication, dead code, config centrality |
| 6 Bench | `06-bench.md` | the measurement protocol itself (frozen 2026-11-25) |

Rules for an audit track: read the code fully; quote `file:line`; a finding
must be reproducible or provably true; a hypothesis that turns out **wrong**
is reported as disproved (that is a result, not a failure); every real
finding gets a named regression test; **no credential ever appears in the
report**.

---

## 8. Risk register (live)

| # | Risk | Severity | Mitigation | State |
|---|---|---|---|---|
| R1 | Tokenizer decision confounded by capacity | high | parameter-parity run (v5) → ADR 0006 if it contradicts | in flight |
| R2 | Validation slice too small for the 0.5% rule | high | 16 val batches; publish σ from a seed repeat | partially |
| R3 | GPU quota (~30 h/week) is the binding constraint | high | pilot before Nano; one decisive question per run | active |
| R4 | Phone/network outages kill long Kaggle watches | med | watcher tolerates 40 errors with backoff; download artifacts promptly | mitigated |
| R5 | HF cannot publish multi-GB shards/checkpoints (no LFS) | med | publish via Kaggle dataset; keep HF for tokenizers/small files | open |
| R6 | Data source renames silently remove a language | med | kernel now **fails loudly** on a missing/underdelivered source | fixed |
| R7 | Small model cannot emit reliable structured tool calls | med | flat constrained dialect; runtime validation; one retry | open (P7) |
| R8 | 275M may not meet the quality bar | med | honest scope: edge = tokenizer/data/verified-mode/harness; Mini later | accepted |
| R9 | Context compaction loses task state | med | structured state on disk, not text truncation | open (P7) |
| R10 | Teacher license terms (NIM) forbid some outputs | med | license gate before distillation; no Llama-family outputs | enforced |

---

## 9. Failure modes already paid for (do not repeat)

Each of these was a real bug that cost GPU hours or produced wrong numbers.

1. **Unfair tokenizer comparison** — every candidate must build the model for
   *its own* vocabulary, and at equal *parameters* (ADR 0005).
2. **English-only validation** — the held-out slice must mirror the training
   mix (per source), not be a prefix of one group.
3. **Silent data-source failure** — a renamed/gated dataset must fail the
   kernel, not shrink the corpus.
4. **Weight decay that decays nothing** — verify the optimizer groups; a flag
   that is wired to nothing is worse than no flag.
5. **Secrets in pushed source** — `--env` writes into kernel code that
   `kernels_pull` can retrieve. Refuse credentials.
6. **Resume that overwrites** — a config mismatch must stop the run, not
   quietly restart and clobber the other variant's checkpoint.
7. **fp16 vs fp32 split-brain** — one definition for the soft-cap, used by
   both the loss path and the public logits path.
8. **`--bf16` on a T4** — no native bf16; refuse instead of emulating.
9. **JSON list vs Python tuple in config comparison** — the resume guard
   compares configs field by field; normalize before comparing.
10. **A report written only at the end** — write the artifact incrementally so
    a crash costs minutes, not hours.
11. **A 0.5% rule on a 32k-token estimate** — know the noise floor before
    trusting a margin.
12. **A blind "largest directory wins"** — attached outputs can hold several
    corpora of identical size; selection must be explicit and deterministic.

---

## 10. Definition of done (the whole project)

- [ ] Every one of the 13 spec requirements is IMPLEMENTED, with a file:line
      and a check, or explicitly deferred with a reason (not "planned" forever).
- [ ] The Nano model trains to a published val curve on real mixed
      Filipino/English/code/math data, with a reproducible artifact.
- [ ] The tokenizer decision survives a parameter-parity confirmation.
- [ ] The bench protocol is frozen and every published number carries a
      decontamination count, a checkpoint hash, a seed, and a git commit.
- [ ] Buntuan Serve answers through OpenCode, Cline, Kilo, Claude Code, DeepSeek
      Harness and Codex, with one tool call, at 64k context, surviving
      compaction.
- [ ] The agent harness completes a scripted coding task end-to-end (tools,
      MCP, memory, RAG, sandbox, subagent, self-correction) with a replayable
      log.
- [ ] Verified Mode is a policy layer: every claim in every output is
      verified or flagged.
- [ ] No secret has ever entered git, chat, an artifact, or a pushed kernel.
- [ ] `bash scripts/check.sh` and the Kaggle `selftest` are green on the
      current tree.
- [ ] Every audit track has a report; every **high** finding is fixed or
      explicitly accepted with a reason.
- [ ] The model card states what the model is good at, what it is not, and how
      each number was produced.
- [ ] Buntuan 1 Mini (~600M) exists and beats Nano on the frozen bench at equal
      tokens/param.

---

## 11. Ready-to-use prompts

### 11.1 Start-of-session (orient)

> Read `docs/MASTER_LOOP.md`, `docs/AUDIT.md`, `ROADMAP.md`, and the last five
> commits in the kislap repo. Run `bash scripts/check.sh`. Check the status of
> any in-flight Kaggle kernels (status only — never print credentials). Then
> tell me: (1) the current phase and its next unchecked task, (2) any live job
> and what it would prove, (3) the single highest-leverage thing to do next.
> Do not start work until I confirm.

### 11.2 Implement a task

> Take the highest unchecked item in the current phase of `docs/MASTER_LOOP.md`.
> Write the test first, implement the smallest change that passes it, run
> `bash scripts/check.sh`, and if the change touches torch/datasets/tokenizers
> also run the Kaggle `selftest` gate. Update `docs/AUDIT.md`, `ROADMAP.md`
> and `CHANGELOG.md`, write an ADR if a decision changed, and commit with
> `kislap: <what> (<why>)`. Then report: what changed, what now passes that
> didn't before, and what is still unproven.

### 11.3 Run a GPU experiment

> Before spending GPU quota: write the question, the hypothesis, the exact
> decision rule that will be applied to the result, the seeds, and the
> artifacts that will be published. Then make sure the comparison is
> *parameter-parity matched* and the validation split mirrors the training
> mix. Push the kernel, watch it, download the artifacts, publish the result
> table, and write the ADR if the decision changes.

### 11.4 Audit track

> Audit the <area> of the kislap repo against the standards in
> `AGENTS.md` and the spec in `docs/MASTER_LOOP.md` §1. Read the code fully.
> Produce `docs/audit/<NN>-<track>.md` with a findings table (id, severity,
> file:line, evidence, impact, fix), a "verified safe" table, and a named
> regression test per real finding. Do not modify any other file. Report
> hypotheses that were disproved as results.

### 11.5 Capability build (P7 agent harness)

> Implement §5.2 (tool calling) of `docs/MASTER_LOOP.md` end to end: the flat
> tool-call dialect, the registry, the dispatcher, the `<|tool_result|>` round
> trip, malformed-call handling, and the structured-error path. Stdlib only,
> local tests, no network calls in tests. Then implement §5.3 (MCP client) on
> top of the same schema, and §5.7 (compaction + subagents). Each capability
> ships with its contract test from §5 and an entry in `docs/AUDIT.md`.

---

## 12. Closing rule

The project's value is not the parameter count — it is that **every claim is
falsifiable and the agent can actually use the model**. A smaller model with a
verified harness beats a bigger model with unverifiable claims. Keep building
toward that, and keep the evidence honest.

