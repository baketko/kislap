# Track 8 — Full-project audit, 2026-12-04

Scope: **every module, kernel, script, test and document in this repo**, read
against the locked spec (`docs/MASTER_LOOP.md` §1), the phase map (§4), the
capability contracts (§5), and the repo standards (`AGENTS.md`).

This track is the *state* document: it says what is true on 2026-12-04, what
was fixed during the audit, and what is still missing. It does not replace
the earlier tracks (`00`–`07`), which stay as dated history.

## Method

| Tool | What it did here |
|---|---|
| `bash scripts/check.sh` | local gate: compileall + pyflakes + **769 stdlib tests** + end-to-end smoke → **ALL GREEN** |
| Kaggle artifacts (re-read) | `selftest` **24/24** on a Tesla T4 (torch 2.11.0+cu130), `DDP_SMOKE_OK`, `pilot_base` ladder row |
| 4 parallel audit tracks | (a) capability layer `core/ infer/ serve/ sandbox/`, (b) training + data + model math, (c) docs-vs-code drift, (d) external validation of the technical choices |
| MCP — huggingface | Hub API: gate state, published repos, dataset list, config lists (`belebele` has `tgl_Latn`/`ceb_Latn`; `aisingapore/*` gate modes) |
| MCP — deepwiki | `pytorch/pytorch`: FlexAttention/sm75 + `enable_gqa` + bool-mask semantics (no sm75 guarantee found → the project's own hardware gate stays the authority) |
| Web research | 6 questions (Muon, FlexAttention on T4, architecture, tokenizer size, token budget, 64k staging) — sources in §5 |
| Line-by-line reading | `pretrain.py`, `model_torch.py`, `bench/run.py`, `pilot_train`, `pilot_data`, `corpus.py`, `core/*`, `serve/*`, `scripts/*` |

Five real defects were found and fixed during this audit (F1–F5 below). The
rest are documented gaps with the fix named.

---

## 1. Findings

### F1 — HIGH — token accounting was broken for every run since the DDP refactor

`kislap/train/pretrain.py` counted tokens per step with a variable that the
DDP commit (`d24db14`, 2026-12-02) **shadowed with the micro-batch index**:

```python
micro = args.batch_size * args.seq_len      # 65536 tokens
for micro in range(args.grad_accum):         # <- shadowed: micro is now 0..7
    ...
tokens_seen += micro * args.grad_accum       # -> 56, not 65,536
```

Effect: every `train` event since 2026-12-02 reported **56 tokens/step**,
`tok_per_s` was wrong by ~1000×, and every checkpoint written after that
date stores a wrong `tokens` field. The **training math was unaffected**
(gradients, schedule and weights are correct) — this is a measurement and
provenance bug, which is worse in a project whose rule is "never claim a
number you cannot point at an artifact for".

*Fix*: `tokens_per_step(batch_size, seq_len, grad_accum)` is now a pure
helper, the loop variable is `micro_idx`, and the step total is computed
once (`step_tokens`). 3 regression tests (`tests/test_pretrain.py`).
Checkpoints written by older runs keep their wrong `tokens` value; the
ladder tracker computes tokens from steps × batch × seq instead.

### F2 — HIGH — the long-context backend had no route from the training CLI

Phase D proved the `chunked` backend (no `(T,T)` mask, 32k step, empty mask
cache — selftest `D4`/`D5`), and the sm75 finding says large-T stages need
`use_gqa_sdpa=False` + `chunked`. But:

* `pretrain.py` had **no `--attn-backend` flag** — the only way to select the
  proven backend was to hand-edit a config JSON;
* nothing **refused** the known-bad combination (native GQA + causal mask at
  ≥16k on sm_75 → naive kernel → ~32 GiB OOM), so the failure was waiting to
  happen on the first long run and would burn paid quota;
* the ladder runner could not emit the metric the decision rule is written in
  (`val_bpb`, ADR 0004) because `--bytes-per-token` was never passed.

*Fix*: `--attn-backend {sdpa,flex,chunked}` on `pretrain.py`; runner env
`KISLAP_ATTN_BACKEND`, `KISLAP_NO_GQA_SDPA`, `KISLAP_BYTES_PER_TOKEN`; a
hard error on `sm<80` when `seq_len ≥ 16384` with `sdpa` + native GQA, with
the remedy in the message. 2 regression tests.

### F3 — HIGH — the bench runner scored prompts as answers and picked checkpoints at random

`kislap/train/kernels/bench/run.py` had three defects, none of them caught
because **the bench has never run**:

1. `choice_logprobs` truncated `prompt + choice` to `max_seq_len` but kept
   the *original* continuation length, so an over-long prompt made the
   scorer sum log-probabilities of **prompt tokens** as if they were the
   answer;
2. the scoring loop indexed `logprobs[i, pos - 1, …]` with `pos = 0` when a
   choice had no room for a prompt — that scored the **last** position;
3. `find_checkpoint()` returned whatever `glob` produced first, which is the
   "blind largest-directory-wins" failure mode the project already lists as
   failure mode #12.

*Fix*: the choice is never cut (the prompt is truncated from the left
instead, and a choice longer than the context is cut with the scored length
reduced); position 0 is never scored; checkpoint selection is deterministic
(`latest.pt`, else newest mtime, path as tie-break).

### F4 — MED — a failed kernel exited 0

`scripts/kaggle_run.py` returned success after a kernel ended in
`error`/`cancel`/`fail`. Any chained watcher (the pattern used for
`selftest → ddp_smoke → pilot`) would continue and report a green pipeline
over a kernel that produced nothing.

*Fix*: the terminal status is checked and the runner exits **8** after the
log is fetched.

### F5 — MED — the ladder never produced the metric its decision rule uses

ADR 0004 pre-registers "adopt a change if it improves **val_bpb** by >0.5%
at equal tokens and <5% throughput cost". The ladder runner never passed
`--bytes-per-token`, so `ablations/results.jsonl` stores `val_loss` only.
(Ranking is unaffected — one tokenizer, so bpb is a constant multiple of
loss — but the *published* artifact does not carry the rule's metric.)

Worse, the measurement itself is under-powered: the runner uses
`--val-batches 4` → 4 × 8 × 1024 = **32,768 tokens** per estimate, while
`docs/audit/02-numerics.md` N16 already states that the absolute uncertainty
of a 32k-token estimate is ~0.02 bits — several times the ~0.008-bit effect
a 0.5% rule tests. The tokenizer confirmation run fixed this with 16
batches; the ladder did not.

*Fix (partial)*: the plumbing (`KISLAP_BYTES_PER_TOKEN`) is in.
**Open**: the ladder rule needs a noise-floor plan (≥16 val batches and a
2-seed confirmation of the winner) before a sub-1% delta is called a win.

### F6 — MED — there is no inference path for the trained weights

* `kislap/infer/cache.py` is a **stdlib** KV-cache over the *reference*
  model — correct and tested, but a 275M model in pure Python is unusable.
* `kislap/train/model_torch.py` has **no KV cache and no sampler**.
* `kislap/serve/` can serve `--demo` (echo) or a `module:attribute` backend
  the caller writes; there is no `checkpoint → ChatModel` factory anywhere
  in the repo (`grep load_state_dict kislap/infer kislap/serve` → nothing).

So the honest answer to "what can the Kislap model do?" is: **the training
and evaluation pipeline is real; generation from the trained weights is not
implemented yet.** M9's "code landed" is transport-level, and the P6 gate
("the same model answers through six harnesses") cannot be attempted until a
torch decoder exists.

### F7 — MED — subagents and self-correction are implemented but not composed

> **Resolved in part 2026-12-05.** `Session` now accepts `subagents=` and
> registers the `delegate` tool on a *copy* of the tool registry; a
> delegation runs in a fresh context with its own budget and artifacts
> (tests: `tests/test_core_session.py::TestSubagents`). Still open: the MCP
> config launcher and `selfcorrect`'s critique/escalation helpers.

`kislap/core/subagents.py` (orchestrator, delegation tool, artifact store)
and most of `kislap/core/selfcorrect.py` (critique, escalation, bounded
retry) have **zero production callers** — only `build_correction_prompt` is
used, by `Session`. `ROADMAP.md` M7 marks both items unchecked, so the
roadmap is honest; the risk is a reader who sees 14 harness modules and
assumes a wired product. The MCP client is likewise a library adapter with
no launcher that connects a server from a config file.

### F8 — MED — the published checkpoint has no model card

`Caasiyatnilab/kislap-pilot` is public and contains `pilot-v2-64k/latest.pt`
with **no README, no card, no license metadata**. The file is a 64k-vocab,
300-step pilot (the superseded shape); the shipping shape is 32k. P12 wants
a model card that states what the model is good at and how each number was
produced; right now the Hub repo would mislead anyone who finds it.

**Resolved 2026-12-05:** the card now has `license: apache-2.0`, both LFS
sha256 values, the true training context (seq 1024), and labels
`pilot-v2-64k` as a legacy/unverified artifact. The source copy is
`docs/model-card-pilot-wide.md`.

### F9 — MED — the frozen bench protocol references a dataset that does not exist

`docs/audit/06-bench.md` freezes "XNLI `fil`" as a scored task.
`facebook/xnli` has **no Filipino config** (verified against the Hub
dataset list and `datasets-server`), and `aisingapore/NLR-NLI` — the dataset
first assumed to be the NLI slot — is *abstractive summarization* data
(`id/ta/th/vi`), not NLI. The runner correctly records the slot as
`UNAVAILABLE`, but the protocol document still promises a task that cannot
be run. BATAYAN's real NLI set (`aisingapore/SEA-NLI`) is **manual-gated**;
`NLR-NLI`, `NLU-Question-Answering`, `NLU-Sentiment-Analysis`,
`Safety-Toxicity-Detection` and `NLU-Belebele-MCQA` are `gated: auto`.

### F10 — LOW — documentation drift (14 stale claims)

| # | Where | Stale | Actual |
|---|---|---|---|
| 1 | `README.md:68` | 52,768,512 params | **52,932,352** (32k) |
| 2 | `README.md:68` | selftest **13/13** | **24/24** (T4, torch 2.11.0+cu130) |
| 3 | `README.md:72` | remaining: tokenizer decision, 1B corpus, 1k-step pilot | decision **done** (ADR 0007), 1k-step pilot **done**; only the 1B corpus is open |
| 4 | `README.md:27` | `kislap/core/` "planned (M7)" | built; P7 gate green (subagents/self-correct not composed) |
| 5 | `ROADMAP.md:26` | 52,850,432 params at 64k vocab | that is the **superseded** shape; shipping pilot is 52,932,352 |
| 6 | `ROADMAP.md:31` | 22/22 | **24/24** |
| 7 | `ROADMAP.md:41` | "bpe64k wins by 2.78% → ADR 0005 (provisional)" | superseded by ADR 0006 + 0007 → **bpe32k** |
| 8 | `ROADMAP.md:15` | M4 "planned" | M4 is **active** (ladder running) |
| 9 | `MASTER_LOOP.md:171` | 644 tests / 27 commits | **769** tests / 60+ commits |
| 10 | `MASTER_LOOP.md:175` | selftest 19/19, 21 checks pending | **24/24**, artifact published |
| 11 | `MASTER_LOOP.md:316` | P2 "19/19 selftest" | 24/24, P2 gate met |
| 12 | `MASTER_LOOP.md:385` | P8 40% | bench **code** complete but never run; protocol needs F9 |
| 13 | `docs/AUDIT.md:53,138,172` | 52,768,512 params / 19/19 / 356 tests | 52,932,352 / 24/24 / 769 tests |
| 14 | `docs/audit/00-spec-review.md:41–48` | "no output policy, no mode runtime, no Verified Mode, `kislap/core/` does not exist, no server" | all five now exist in code — the track is a 2026-11-29 snapshot and must not be read as current |

### F11 — LOW — the committed ablation configs predate `attn_backend`

Regenerating with `scripts/ablation_configs.py` differs from every committed
`ablations/*.json` in exactly one field: the new `attn_backend` key. The
committed files therefore fall back to `sdpa` implicitly. Harmless today,
but the F2 long-context path must be set explicitly in the config a run
uses. `ablations/results/` is also an empty leftover directory.

### F12 — LOW — the tokenizer never saw math

The bake-off mix is Filipino / English / code (`bakeoff.py:57-60`); the
corpus is 5% math (`open-web-math`). Digits and operators are exactly the
tokens a math corpus stresses, and the digit-aware variant is still
"unexecuted" (AUDIT risk #8). Low impact at 5%, but it is a known gap in
the tokenizer's training distribution.

### F13 — LOW — the code corpus is Python-only

25% of the mix is `codeparrot/codeparrot-clean` (Python). The bench's
generation tasks (HumanEval, MBPP) are Python too, so the pilot is
consistent — but "senior-developer-level workflows" (spec 4) will need
broader languages at Nano scale.

### F14 — INFO — the family name is two names

The package and repo are **Kislap**; the model configs, the serving
entry points and `docs/MASTER_LOOP.md` say **Buntuan**; `MASTER_LOOP.md` §1
still reads *"Family 'Kislap': Buntuan 1 Nano"*. The README explains the
intent (Kislap = proven reference implementation, Buntuan = successor
family), but the owner has not re-issued the name formally. **Decision
needed** — it changes the Hub repo names, the model card and the server
binary.

---

## 2. Plan vs. reality — the 13 locked requirements

| # | Requirement | Status on 2026-12-04 | Evidence |
|---|---|---|---|
| 1 | Kislap family; Nano ~275M / 64k ctx first; Mini later; Nano carries the improvements | **PARTIAL** | blueprint exact (273,985,024 params, `tests/test_config.py:12`); Nano **not trained**; Mini absent |
| 2 | Filipino + English **output**; Taglish input-only | **PARTIAL (policy done, model unproven)** | `core/langpolicy.py` + `Session` enforcement + tests; no trained model to show the behaviour |
| 3 | think-by-default-but-fast + Flash + Boost | **IMPLEMENTED (runtime)** | `core/modes.py` (0/512/2048 budgets, tool rounds), enforced by `AgentLoop`; model-level behaviour untested |
| 4 | Senior-dev workflows | **PARTIAL** | harness + loop protocol + ADRs; no model that can drive it |
| 5 | "100%" only via Verified Mode | **IMPLEMENTED (policy)** | `core/verify.py` (claim splitting, citations, flagged/verified), wired in `Session`, P7 gate proves a real check; `verified` is opt-in per session |
| 6 | Ollama recon only | **IMPLEMENTED** | zero Ollama references in `kislap/`, `scripts/` |
| 7 | NIM distillation, license-gated; no Llama outputs | **PARTIAL** | `kislap/nim.py` client exists; **no distillation pipeline and no license gate in code** — the gate is prose (ADR 0001/0002) |
| 8 | Native tools, MCP, RAG, memory, sandbox, subagents, self-correction | **PARTIAL** | tools/loop/memory/RAG/compaction/MCP/verify/self-correct implemented **and tested**; subagents + self-correct **not composed** into the session (F7); sandbox has T0/T1/T2 tiers |
| 9 | OpenCode/Cline/Kilo/Claude Code/DeepSeek/Codex; survives compaction | **PARTIAL** | `serve/server.py` implements both wire formats (OpenAI + Anthropic) with token auth; **no torch backend** (F6); six-harness compatibility untested; compaction survives restart (tested) |
| 10 | Free Kaggle/Colab T4; free data | **IMPLEMENTED** | every run in this audit was on a T4; all data from free HF datasets |
| 11 | Mix EN 50 / FIL 20 (3 sources) / code 25 / math 5 | **IMPLEMENTED** | realised shares in `artifacts/kaggle-kislap-pilot-data/output/meta.json`: 50.0 / 20.0 (4 sources) / 25.0 / 5.0, 200,053,369 tokens, 3 documents decontaminated |
| 12 | Tokenizer by val bits/byte | **IMPLEMENTED** | ADR 0006 (parameter parity: 32k 1.2896 < 48k 1.3001 < 64k 1.3078) + ADR 0007 (shuffled re-run, 0.27% < 0.5% bar → **bpe32k upheld**) |
| 13 | Test everything; use skills and MCPs | **IMPLEMENTED** | 769 local tests + 24 hardware checks + 8 audit tracks + Context7/DeepWiki/HuggingFace-MCP/web research cited throughout |

**Counts:** 7 implemented · 5 partial · 1 planned (7) · 0 absent.

## 3. Plan vs. reality — phases and milestones

| Phase | Plan | Reality | Verdict |
|---|---|---|---|
| P0 Foundation | 100% | done | **met** |
| P1 Data + tokenizer | 85% | decision settled (ADR 0006/0007); 200M-token corpus built with published per-source counts; the **1B-token corpus is not built** | **mostly met** |
| P2 Training correctness | 95% | **24/24 on a T4** (parity 0.0, softcap, GQA, DDP, 32k chunked) | **met** |
| P3 Pilot evidence (ladder) | 0% | 1 of 7 rows (pilot_base, val 3.7165 @1000 steps, 7,884 tok/s); pilot_deep running | **started, gate not met** (needs the F5 metric + noise floor) |
| P4 Nano pretrain | 0% | nothing | **not started** |
| P5 Post-training | 0% | nothing | **not started** |
| P6 Serving | 0% | transport complete + hardened; no torch backend (F6) | **code only** |
| P7 Core | 0% | harness built, P7 gate green (real sandbox run, real edit, real re-run) | **met except** subagents/self-correct composition (F7) |
| P8 Bench + Verified | 40% | protocol frozen but references a non-existent dataset (F9); runner fixed (F3) but **never run** | **half met** |
| P9 Multimodal | 0% | nothing | not started |
| P10 Forge + Console v2 | 0% | Console v1 hardened (token auth, CSP, CSRF) | not started |
| P11 Mini | 0% | nothing | not started |
| P12 Release hardening | 0% | Apache-2.0, git remote, reproducible bundle hashes; **no model card** (F8) | barely started |

Milestones: M0 ✓ · M1 ✓ · M2 active (first real run done; ladder running) ·
M3 active (decision done, 1B corpus open) · M4 active · M5–M6, M8, M10–M11
planned · M7 in progress (core built) · M9 code landed (transport only).

## 4. What the Kislap model is, and what it can do

**What it is (designed, proven, not yet trained):**

* **Architecture** — 20 layers × 1024 dim, 16 Q / 4 KV heads (GQA), head_dim
  64, SwiGLU 3072, RMSNorm, QK-norm, RoPE θ=1e6 with NoPE every 4th layer,
  3 local (window 2048) : 1 global attention, tied embeddings, 32k vocab,
  64k context target — **273,985,024 params** (241.2M non-embedding).
* **Training** — Muon (0.01) + AdamW (0.001) with decoupled decay on the
  matrices only, WSD schedule, fp16 + GradScaler, activation checkpointing,
  chunked cross-entropy (no `(B·T, vocab)` materialisation), resumable
  checkpoints with RNG state and bundle hashes, DDP across 2× T4,
  `torch.compile`, and a chunked/flex attention backend that trains at 32k
  without ever building a 32k×32k mask.
* **Data** — 200M tokens (EN 50 / FIL 20 across 4 sources / code 25 / math
  5), interleaved, 13-gram decontaminated against the eval sets, sha-pinned
  tokenizer.
* **Harness** — flat tool-call dialect with structured errors, think/flash/
  boost budgets, durable typed memory (BM25 + recency), RAG with resolvable
  citations, structured compaction that survives a restart, MCP client
  (streamable HTTP + stdio), workspace file tools with path containment,
  T0/T1/T2 sandbox tiers, Verified Mode (verified/flagged), Taglish output
  policy.
* **Serving** — one process, two wire formats (OpenAI + Anthropic Messages),
  per-launch token, Host/Origin checks before auth, trace log.

**What it cannot do yet (and this is the honest list):**

1. **It cannot answer.** No Nano weights exist; the only trained artifacts
   are loss-curve pilots (a 53M pilot at 1000 steps, val 3.7165, and a 64k
   300-step pilot).
2. **It cannot be served from its own weights.** No torch decoder / KV cache
   (F6); `kislap-serve --demo` is a wiring test.
3. **It has no post-training.** No SFT, no distillation, no tool-use data, so
   modes, tools and language policy exist as *runtime enforcement*, not as
   trained behaviour.
4. **It has no bench score.** The bench runner has never executed (F3 fixed
   it; F9 leaves the NLI slot empty).
5. **Its ladder is 1/7 rows** and the metric/decision rule needs the F5
   repair before a winner can be declared.
6. **It has no model card** (F8) and **no public Nano release**.

**What it *is* today:** a rigorously instrumented training-and-evaluation
pipeline with a proven-correct model implementation, a working agent harness,
and an honest ledger — with the model itself still ahead of the pipeline.

## 5. External validation (web research, primary sources)

| Question | Verdict | Source |
|---|---|---|
| Muon for small-LM pretraining | **supported**; canonical LR 0.02, 0.01 is a safe conservative choice. Caveats for T4: fp16 Newton–Schulz needs Frobenius pre-normalisation (fp16 ceiling 65504); fp32 master weights; per-matrix NS GEMMs are launch-bound on a T4; the standard recipe wants a *higher* LR on the input embedding than on the unembedding, which tied embeddings cannot express | kellerjordan.github.io/posts/muon · arxiv.org/abs/2502.16982 |
| FlexAttention / `enable_gqa` on sm75 | **questionable** — FlexAttention runs on sm75 via Triton but without tensor cores (Triton ≥3.3 rejects MMA below cc 8.0), measured 7–15× slower than a tensor-core path on T4 prefill; GQA + any `attn_mask` is known to force the math backend in some versions, which is exactly the "materialise the matrix" failure. → *the project's own `D4`/`D5` hardware gate is the right authority*, and the sm75 guard (F2) is the right response | github.com/vllm-project/vllm/issues/60821 · github.com/pytorch/pytorch/issues/159469 |
| 3:1 local:global + NoPE every 4th + QK-norm + θ=1e6 + tied | **plausible**, nearly Cohere Command A's design; no known incompatibility. Two cautions: NoPE on 1-in-4 layers is validated at 7B+, not 275M; **θ=1e6 is mismatched to a 4k pretraining phase** — the RoPE-base literature ties θ to training length, so θ should rise with the context stages rather than start at 1e6 | cohere.com/research/papers/command-a-technical-report.pdf · arxiv.org/abs/2405.14591 |
| 32k vs 64k vocabulary at 275M | **32k is the better bet** — optimal vocabulary grows slower than parameters (N_v ∝ N_nv^0.83 → ~35–43k at 3B compute-optimal); 64k produces clustered, undertrained embeddings at small scale. Filipino fertility (1.6–1.9× on GPT-2-class tokenizers) is the counterweight, which is why the project's *parameter-parity* measurement was the right call | arxiv.org/abs/2407.13623 |
| 275M on ~20B tokens (73 tok/param) | **plausible but tight**: ≈350–500 T4 GPU-hours at 25–35% MFU → **12–17 weeks at 30 h/week**, not two months, and with no headroom for the 64k stage. 73 tok/param is ~3.6× Chinchilla-optimal and safely inside the improving-loss regime | arxiv.org/abs/2401.00448 |
| Staged 4k→8k→32k→64k on a T4 | **questionable**: staging is the right recipe, but at 64k the attention cost is ~3.4× the per-token cost of 4k, so a 64k stage over 2B tokens alone is ~150 GPU-hours. Keep the 64k stage to a few hundred million tokens, ensure genuinely long documents, and re-tune batch/LR (batch 1–2 is a different noise regime) | arxiv.org/abs/2407.21783 |

**Actionable from the research:** (a) add a `rope_theta` ablation
(1e4 → 1e6) instead of starting every stage at 1e6; (b) budget the 64k
stage explicitly — it is a month of quota, not a stage; (c) keep 32k
(already upheld by the project's own parity measurement).

## 5b. Security pass — OWASP Top 10 over the trust-boundary files

Scope: `serve/server.py`, `console/server.py`, `console/vault.py`,
`sandbox/t0.py`, `sandbox/tiers.py`, `core/workspace.py`, `core/mcp.py`,
`core/tools.py`, `train/secrets.py`, `train/kaggle_api.py`, `train/hf_hub.py`,
`scripts/*.py`. Method: every category A01–A10 checked line-by-line against
the skill's checklist; findings with file:line.

| Category | Verdict | Notes |
|---|---|---|
| A01 Broken access control | **PASS** | both servers authenticate every route (`serve/server.py:307-330` auth after Host/Origin; console `X-Kislap-Token` with `hmac.compare_digest`); no IDOR surface (single-user, local daemons); GET routes are read-only |
| A02 Cryptographic failures | **PASS (documented gap)** | tokens are `secrets.token_urlsafe(32)`; vault is plaintext-at-rest at 0600/0700 with a loud warning when chmod fails (FUSE) — the module docstring declares this the M0 guarantee and names encryption as the later upgrade; no hardcoded secrets anywhere (verified by pattern grep + `git grep`) |
| A03 Injection | **PASS** | no `shell=True`, no `os.system`, no SQL; T0 refuses shell-string `cmd` by type (`t0.py:106`); workspace refuses shell metacharacters in tool args; the bundler's `exec` (`jobs.py:193`) runs the repo's own modules inside the kernel — the same trust act as pushing the kernel, and the payload is sha-pinned (`KISLAP_BUNDLE_SHA`) |
| A04 Insecure design | **PASS** | state-changing console POSTs need the token + same-origin + JSON content-type; the runner refuses credential-shaped `--env` values outright; no batch endpoints without limits (body cap 8 MiB, output caps everywhere) |
| A05 Misconfiguration | **PASS** | generic 500s (exception detail to stderr, never the client — `serve/server.py:295-300`); `Cache-Control: no-store` + `nosniff` + CSP on the console; no debug flags; server version string is the only banner (`BuntuanServe/0.1`, harmless) |
| A06 Vulnerable components | **PASS (n/a)** | on-device code is stdlib-only by policy; the GPU extras (`torch/numpy/datasets/tokenizers`) are unpinned in `pyproject.toml` — pinned versions belong to P12, noted below |
| A07 Auth failures | **PASS** | per-launch random tokens (no default credentials); `main()` refuses to serve tokenless; constant-time compares; no session state to hijack. **One real defect found here and fixed**: the `--env` allow-list did not contain the new Phase D runner keys, and `KISLAP_BYTES_PER_TOKEN` ends in `TOKEN`, so the guard would have **refused the ladder's own metric knob** (`train/secrets.py:46`) — fixed in commit `54f5091`, and the test iterates the list so future keys stay covered |
| A08 Integrity failures | **PASS** | no `pickle.loads` on untrusted data — checkpoints load with `weights_only=True` (`bench/run.py:114`), and `pretrain` resumes through a safe-unpickler allow-list; pushed kernels carry a sha256 manifest the trainer writes into the checkpoint |
| A09 Logging/monitoring | **PASS** | secrets never printed (vault `status()` is lengths only; `--env` prints keys only; `set_credential.py` uses `getpass`); auth failures are not logged on the serve daemon (`log_message` quiet) — acceptable for a loopback daemon, worth an access log when it ever binds beyond loopback |
| A10 SSRF | **PASS (by construction)** | no endpoint fetches a client-supplied URL. MCP server URLs are operator config (vault), never model-provided — that invariant is now stated as the control. The Kaggle/HF URLs the clients fetch come from those APIs' own responses |

**New finding fixed in this pass:** F15 (MED, A07) — the secrets allow-list
gap above. **Net:** no RED findings; the two YELLOW-grade notes (vault
plaintext-at-rest, unpinned GPU deps) are already tracked as P12 work.

## 5c. Independent verification passes (subagents, 2026-12-04 round 2)

Two tightly-scoped read-only agents re-audited the areas the first round
covered; their findings, folded in:

**Training/math spot-check — 6/6 invariants hold** (file:line evidence):
WSD boundaries are continuous (no off-by-one at warmup or decay start);
Muon owns every 2D non-embedding matrix with decoupled wd while
embeddings+norms sit at AdamW `wd=0`; chunked CE is a true
sum-then-divide with `ignore_index` and softcap chunk-invariant (fp32
accumulation, only summation order differs); ShardLoader cannot read
past a shard end and the val loader re-seeds before every eval;
decontamination builds the eval shingle set **before** any train write
with val exempt for a stated reason; `tokens_per_step` is the single
source of every token count (no other shadowed counter).

**Capability table — confirms F6/F7 and adds one precision**: every
`core/` module is working code, but the *only* production composition
point is `Session` (itself reachable only via `serve --backend`
user-glue today); subagents/MCP/workspace tools have no production
caller. **One hypothesis disproved** (a result, not a failure): the
suggested "vacuous success" of `Verifier.check_answer("")` does **not**
exist — `VerifiedReport.all_verified` is `bool(claims) and …`, so an
empty answer is already `all_verified=False`
(`kislap/core/verify.py:104`; verified by execution, not by reading).

**Status deltas this round:**
- **F6 CLOSED (code)**: `kislap/train/kv_cache.py` — a torch KV decoder
  with the same contract as the stdlib cache, plus
  `chat_model_from_checkpoint()` (`weights_only=True`, vocab-mismatch
  fatal). Proof: selftest `J1_torch_kv_parity` (25th check) + 9 static
  tests; the check must still pass on a T4 run to close F6 in full.
- **F7 unchanged** (composition still open), now with an exact map of
  what is composed (`Session`) and what is inert (`Orchestrator`,
  `McpClient` construction, `workspace.register`).

## 6. Open risks

| # | Risk | Severity | Mitigation |
|---|---|---|---|
| R-a | ~~No torch inference path (F6)~~ **closed in code (round 2)** — `kislap/train/kv_cache.py` + `chat_model_from_checkpoint()`, selftest `J1` written; **pending its T4 run** | was high | run the selftest when a GPU slot frees; then wire `kislap-serve --backend` docs |
| R-b | Ladder decisions below the noise floor (F5) | high | ≥16 val batches; 2-seed confirmation of the winner; publish σ |
| R-c | 64k stage cost (research §5) | high | cap the 64k stage at a few hundred M tokens; stage θ with the context |
| R-d | BATAYAN gate: the Hub account with access (`Thegreatunknown77`) is **not** the account in the vault (`Caasiyatnilab`, 403 on gated files) | med | put a token for the account that accepted the gate into the vault, or keep Belebele + own-cloze as the primary bench |
| R-e | No model card for a public checkpoint (F8) | med | write the card, or make the repo private until the 32k pilot is published |
| R-f | Bench never run (F3/F9) | med | run it on the pilot_base checkpoint as soon as it is downloaded; publish `bench.json` |
| R-g | Subagents/self-correct not composed (F7) | med | compose them into `Session` or mark them as library-only in the docs |
| R-h | Docs drift (F10) | med | this track + refreshed README/ROADMAP/MASTER_LOOP/AUDIT; add a doc-freshness check to the gate |
| R-i | Family name undecided (F14) | low | one decision from the owner; then rename consistently (Hub repos, entry points, model card) |

## 7. What to do next (highest leverage first)

1. **Download the pilot_base checkpoint and run the bench** — it converts the
   first ladder row from "a loss curve" into "a measured capability", and it
   exercises the fixed runner (F3).
2. **Repair the ladder's measurement** (F5) before spending 7 more GPU-hours
   on variants: 16 val batches, `val_bpb` in the artifact, and a pre-written
   2-seed confirmation plan for the winner.
3. **Build the torch inference path** (F6): KV cache for `model_torch`,
   `ChatModel.from_checkpoint`, then the six-harness smoke (P6 gate).
4. **Compose the harness** (F7): subagents + MCP config loading + the
   self-correction loop into `Session`, each with a contract test.
5. **Publish the 32k pilot + model card** (F8) and decide the family name
   (F14).
