# Track 0 — Spec and standards review

> **Snapshot (2026-11-29, commit `99c9e0e`..`7fb68d9`).** The requirement
> statuses below were true at that commit and are **superseded** for several
> rows: the output-language policy, the mode runtime, Verified Mode, the
> whole `kislap/core/` layer and the serve transport now exist in code with
> tests (rows 2, 3, 5, 8, 9). The current statuses live in
> [`08-project-audit-2026-12-04.md`](08-project-audit-2026-12-04.md) §2.
> The honesty-audit method of this track is unchanged and still applies.

Scope: the 13 locked requirements from the project spec, checked against the
code, plus the repository's own documented standards, plus an honesty audit of
every claim in the docs.

Method: every row below cites `file:line` or an artifact. A requirement is
only **IMPLEMENTED** if the behaviour exists in code *and* something can fail
if it regresses. A requirement satisfied in prose but not in code is
**PARTIAL** at best — and the prose is called out as an overclaim in §3.

Fixed point for the standards axis: commit `99c9e0e` (M0 foundation) through
`7fb68d9`.

---

## Axis 1 — Standards

| Standard (from `AGENTS.md` / ADRs / ROADMAP) | Verdict | Evidence |
|---|---|---|
| On-device code is stdlib-only | **holds** | every third-party import in `kislap/` sits behind a `try/except ImportError` (`kislap/train/model_torch.py:15`, `kislap/train/pretrain.py:24`) or lives in a kernel-only file; `tests/` import only stdlib + `kislap/` |
| Tests are part of the definition of done | **holds** | 133 stdlib tests (`bash scripts/check.sh`); every torch/datasets/tokenizers claim has a named `selftest` check (`kislap/train/kernels/selftest/run.py:551`) |
| Torch claims are proven on real hardware | **holds, with one gap** | `selftest` 19/19 on Tesla T4; the suite is now **21** checks and the T4 re-run is pending (`docs/AUDIT.md` "Verification runs") |
| Secrets never enter git/chat; the vault is the only home | **holds after A22** | `kislap/train/secrets.py` refuses credential-shaped `--env` values; `SECURITY.md` documents the Kaggle-UI path; no credential appears in any commit (grep for `KGAT_`/`hf_`/`nvapi-` in `git log -p` returns placeholders only) |
| Docs live in `docs/` (research / decisions / audit) | **holds** | `docs/research/`, `docs/decisions/0001..0005`, `docs/audit/`, `docs/MASTER_LOOP.md` |
| One decision per ADR; never edit an accepted ADR's decision; state the cost; numbers point at code/tests | **holds** | ADR 0001–0005 each state a cost and cite code/tests/artifacts; ADR 0005 explicitly says a contradicting run produces **ADR 0006**, not an edit |
| Milestone exit criteria must actually be met | **holds** | `ROADMAP.md` M2 list marks only met boxes; the two unmet boxes are the two unfinished experiments |
| A failure must not be silent | **holds after A31** | data kernels now fail on a missing/underdelivered source; the bake-off writes its report after every candidate |

**Standards violations found: 0 open.** Two were fixed during this audit
(A22 secrets in pushed source; A31 silent data-source loss) and one gap
remains open (the 21-check selftest has not yet been re-run on T4).

---

## Axis 2 — Spec

| # | Requirement | Status | Evidence / gap |
|---|---|---|---|
| 1 | Family "Kislap"; Nano ~275M / 64k ctx first, Mini ~600M later; Nano must include the improvements | **PARTIAL** | Nano blueprint exists and is exact (`kislap/config.py:36` → 274,312,704 params at 64k vocab, `tests/test_config.py:9`); the four architecture upgrades are in (`ADR 0004`); **Mini does not exist** and is scheduled (P11). The *family* also has a naming collision now: the successor is **Buntuan** (`docs/MASTER_LOOP.md` §0.1) — the spec's family name is effectively superseded and should be re-issued by the user |
| 2 | Filipino + English **outputs**; Taglish is input-only and must never be output | **PARTIAL** | The data side is right: the mix is 20% Filipino across 3 sources (`kislap/train/kernels/pilot_data/prepare.py:33`), and a Taglish probe exists for tokenizer measurement (`tokenizer_bakeoff/bakeoff.py:96`). The **output side does not exist**: there is no output policy, no tagger, no guard, and no test that a Taglish-flavoured output is rejected. This is the single biggest spec gap |
| 3 | Default think-by-default-but-fast, plus Flash (no thinking) and Boost | **PARTIAL** | The control tokens exist (`kislap/config.py:13`: `think`, `/think`, `tool_call`), and the NIM client exists for "Boosted mode" (`kislap/nim.py:1`). There is **no runtime** that enforces the three modes, no budget, and no test. Contract written: `docs/MASTER_LOOP.md` §5.1 |
| 4 | Senior-developer-level workflows for complex open-ended builds | **IMPLEMENTED** (as a practice) | 6-track audit, 5 ADRs, pre-registered decision rules, a written loop protocol (`docs/MASTER_LOOP.md` §3), 133 tests, artifacts for every claim |
| 5 | "100%" only via Verified Mode (verified or flagged) | **PLANNED** | The concept and the contract exist (`docs/MASTER_LOOP.md` §5.8); the bench protocol requires a decontamination count with every score (`docs/audit/06-bench.md`). **No implementation**: there is no verified/flagged policy layer, no claim extractor, no flag channel. Scheduled P8 |
| 6 | Ollama is recon only; never depend on it | **IMPLEMENTED** | Zero Ollama references in `kislap/` and `scripts/`; the only mentions are prose in `docs/decisions/0001-locked-decisions.md:40`, `docs/audit/06-bench.md:168` and `ROADMAP.md:51` (recon citations). No import, no subprocess, no API call |
| 7 | Distillation from the user's NIM teachers, license-gated; no Llama-family outputs | **PARTIAL** | The teacher client exists (`kislap/nim.py`), and the license gate is a written rule (ADR 0001, ROADMAP non-goals). **No distillation pipeline, no teacher-output dataset, no license check implementation.** Also: `grep -rin llama kislap/ scripts/` returns **nothing** — no Llama-family code or data path exists, so the prohibition is currently satisfied by construction |
| 8 | Native tools: tool calling, MCP, RAG, memory, sandbox, subagents, self-correction | **PARTIAL** | Only the **sandbox** exists (`kislap/sandbox/t0.py` — rlimit subprocess sandbox) and the console. Tool calling, MCP, RAG, memory, subagents and self-correction have **no implementation** (the README's `kislap/core/` row is aspirational — the directory does not exist). Contracts written: `docs/MASTER_LOOP.md` §5.2–5.9. Scheduled P7 |
| 9 | Runs inside OpenCode, Cline, Kilo, Claude Code, DeepSeek Harness, Codex; survives context compaction | **PLANNED** | Researched and specified (`docs/audit/06-bench.md` §4): OpenAI-compatible for five harnesses, an **Anthropic Messages** route for Claude Code (it does not translate), and the compression requirement. No server exists. Scheduled P6 |
| 10 | Free Kaggle/Colab T4 GPUs; free data sources | **IMPLEMENTED** | The whole pipeline runs on Kaggle: `kislap/train/kaggle_api.py` (push/status/output), `scripts/kaggle_run.py` (push→poll→download), 6 kernels, artifacts from real runs (`artifacts/kislap-tokenizer-loss/report.json`), all data from free HF datasets |
| 11 | Mix: English 50% / Filipino 20% (3 sources) / code 25% / math 5% | **IMPLEMENTED** | `MIX` in `pilot_data/prepare.py:33` and `tokenizer_loss/run.py:36`; the executed run published the realised counts (`artifacts/kislap-pilot-data/meta.json`: English 10.4M, Filipino 3.3M+1.6M+1.7M = 20%, code 5.6M, math 2.1M tokens — the shares match the spec within rounding) |
| 12 | Tokenizer chosen by val bits/byte, not compression | **IMPLEMENTED, provisional** | Bake-off on val_bpb (`artifacts/kislap-tokenizer-loss/report.json`: 32k 1.3000 / 48k 1.2706 / 64k 1.2639); ADR 0005 adopts bpe64k per the pre-registered rule. **Provisional** because the run was not parameter-parity matched and its val slice was English-only (`docs/audit/02-numerics.md` N8/N9); the confirmation run is in flight |
| 13 | Test everything; use skills and MCPs | **IMPLEMENTED** | 133 stdlib tests + 21 hardware checks; six audit tracks; Context7 (`/pytorch/pytorch`, `/huggingface/huggingface_hub`, `/huggingface/datasets`, `/huggingface/tokenizers`) and DeepWiki (`Kaggle/kaggle-api`, `vllm-project/vllm`) cited in `docs/AUDIT.md` |

### Status counts

| IMPLEMENTED | PARTIAL | PLANNED | ABSENT |
|---:|---:|---:|---:|
| 6 | 5 | 2 | 0 |

No requirement is **ABSENT** — every one is either implemented, half-built,
or scheduled with a phase and a contract. That is the honest shape of the
project: the *measurements and the pipeline* are real; the *agent product* is
specified but not built.

---

## Honesty audit — claims stronger than their evidence

| # | Claim | Verdict | Why |
|---|---|---|---|
| H1 | "Self-test kernel: 19/19 on Tesla T4" (`ROADMAP.md`) | **accurate but stale** | The suite now has 21 checks; the T4 has not re-run. The wording should say "19/19 at the time of the run; 21 checks pending a re-run" |
| H2 | "Torch model matches the blueprint exactly (52,768,512 params)" | **now false** | The pilot is 52,850,432 params at the 64k vocabulary (ADR 0005). The roadmap row was updated, but the same number still appears in `docs/AUDIT.md` "Verification runs" (`A1 params 52,768,512`) as a historical line — acceptable there, but it must not be read as current |
| H3 | "Distillation from NIM teachers" (spec 7, README) | **overclaim in the README's tone** | There is a teacher *client*, not a distillation pipeline. The spec statement is a requirement, but no artifact supports "distillation" yet |
| H4 | "`kislap/core/` — Agent harness: tools, memory, RAG, subagents, MCP (M7)" (`README.md`) | **overclaim** | The directory does not exist. The row describes a planned module as if it were present. Fix: mark it "planned (M7)" |
| H5 | "kaggle-selftest kernel: 19 hardware checks (parity with the stdlib oracle…)" (`CHANGELOG.md`) | **stale, not false** | 21 checks now. Historical entry — but the new entry above it must not repeat the number without the update |
| H6 | "Verified Mode" as a product feature (spec 5, bench doc) | **overclaim if read as shipped** | It is a contract and a protocol requirement; there is no implementation. Every doc that mentions it must say "specified, not implemented" until the policy layer lands |
| H7 | "beats same-level models" (research doc framing) | **not yet claimable** | No model has been evaluated. The bench protocol exists to make it falsifiable later; the research doc phrases it as a target, which is acceptable — but no README or model card may state it as a result |
| H8 | "Native tools" (spec 8) | **aspirational in code** | Only the sandbox exists. The capability contracts are now written, which upgrades this from "vague" to "specified" — but not to "built" |

**Overclaims that must not ship in a model card or a README before the
artifact exists:** H3, H4, H6, H7, H8.

---

## Milestone verdict

| Milestone | Status in `ROADMAP.md` | Accurate? |
|---|---|---|
| M0 Foundation | done | **yes** — the gate is green and the modules exist |
| M1 Kaggle loop + data audit | done | **yes** — push→run→fetch is proven by real artifacts; the corpus audit is published |
| M2 Pilot pipeline | active | **yes** — the parity work is done; the *first real training run* only started on 2026-11-29 (300-step run in flight) |
| M3 Tokenizer decision + pilot data | active | **yes** — the decision is provisional pending the parity run, and the 1B-token corpus still has to be rebuilt with bpe64k |
| M4–M12 | planned | **yes** — nothing is marked done that is not |

---

## The ten spec gaps that matter most for the 275M Nano pretrain and the
## post-training phase

| # | Gap | Belongs to | Why it matters |
|---|---|---|---|
| 1 | **No output policy for requirement 2** (Filipino/English output, Taglish input-only) | P5 | A model that answers in Taglish breaks the product's core promise, and nothing currently prevents it. Needs an output guard + a test, in SFT data format *and* at runtime |
| 2 | **No mode runtime** (think / flash / boost) | P5–P7 | The three modes are a headline feature; without budgets and enforcement they are three prompt strings |
| 3 | **No tool-calling runtime** (flat dialect, registry, dispatcher, error path) | P7 | Everything agentic depends on it; it needs no trained model, so it can be built while the GPU is busy |
| 4 | **No inference server** (OpenAI + Anthropic routes) | P6 | Six-harness compatibility and any real use depend on it; it also gates every generation-based eval |
| 5 | **No compaction that survives a restart** | P7 | Spec 9 explicitly requires it; a truncated transcript loses task state on long horizons |
| 6 | **No Verified Mode implementation** | P8 | Spec 5 is the project's honesty guarantee, and the bench protocol depends on it |
| 7 | **Distillation has no pipeline and no license gate in code** | P5 | The reasoning traces (think/boost) depend on teacher outputs; the license gate must be code, not prose |
| 8 | **Memory / RAG / MCP have contracts but no implementation** | P7 | These are the "capability" half of the product |
| 9 | **The 1B-token corpus is not built with the winning tokenizer** | P1/P3 | The existing shards are bpe48k; training the 64k model on them is impossible |
| 10 | **The tokenizer decision is still provisional** | P1 | If the parity run contradicts ADR 0005, the vocabulary, the shape and the corpus all change — better to know before the Nano pretrain |

**Ordering advice:** gaps 1–3 and 8 are CPU-only work that can proceed in
parallel with GPU runs and do not depend on any measurement. Gaps 4, 6 and 9
gate the rest. Gap 10 gates 9.
