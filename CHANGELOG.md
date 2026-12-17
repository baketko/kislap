# Changelog

All notable changes to Kislap. Format: [Keep a Changelog](https://keepachangelog.com/),
versioning: [SemVer](https://semver.org/). Dates are ISO-8601.

## [Unreleased]
### Fixed
- **The corpus met its first reader.** The 4 B tokens existed but the code that
  consumes them had nine defects: the consistency gate was CLI-only (a Kaggle
  run trained on whatever slices were present), the total band was ±2 % (one
  source's share), `ShardLoader` gave a 2,499-token residue shard the same
  weight as a 100 M-token one, a missing `<|eos|>` / zero shard size / odd-byte
  shard were published or spun forever, and a slice filed under the wrong
  `job_index` passed. The rules now live in one module
  (`kislap/train/corpus_check.py`) that `fetch_corpus` runs **before** it
  downloads anything, quotas are checked to 0.1 %, and shard choice is weighted
  by token count (equal-size corpora keep the old RNG stream).
- **Eleven numerics defects in the trainer and its selftest.** The tolerated
  non-finite path called `GradScaler.update()` without `unscale_()` (an
  `AssertionError` since torch 2.4, in the fp16 path it exists for); the SDPA
  `enable_gqa` fallback could not be reached on torch 2.4 (`TypeError` was not
  caught) and `pyproject` claimed 2.4; `--val-data-dir` defaulted to the train
  shards (in-sample `val_bpb`); DDP under-reported tokens by `world_size`; WSD
  warmup could swallow the whole schedule; RNG was not saved on `cuda:N`. Three
  selftests were also comparing implementations to themselves (Muon NS5, the
  banded mask cache, and 3 of 256 KV-parity columns).
- **Sandbox and serve claims now match the code.** T0 denied network binaries
  but not write binaries; `check_path` used `abspath` prefixes, so a symlink out
  of the workspace passed; the T1 "proxied allowlist" was a doc claim, not an
  enforcement (it guards `check_url`, not a child process). MCP errors redacted
  operator URLs, a malformed `tools` array now answers 400 instead of a reset,
  and the tokenize workflow no longer interpolates a dispatch input into a
  shell script.
- **The 4 B corpus could not be built, and the reason was invisible.** Five
  consecutive `tokenize` jobs died with `The runner has received a shutdown
  signal` and no out-of-memory line. Instrumentation (`prepare.py::resources()`
  — RSS, free disk and Arrow pool on every progress event) showed the cause in
  85 s: `datasets`' streaming shuffle holds whole decoded parquet files, and
  `fineweb-edu`'s are 2 GB compressed (~8 GB decoded), so a 10 000-row buffer
  reached 15 GB RSS on a 16 GB runner. `KISLAP_SHUFFLE_BUFFER=0` (workflow
  input `shuffle_buffer`) skips it for such sources: the same slice ran at a
  flat 4.4 GB and built 2 B tokens in 24 minutes. A second, previously hidden
  failure followed: the kernel printed `done`, then `datasets`/pyarrow aborted
  its own teardown (exit 134) 42 s later and the upload never ran, so the step
  now treats the kernel's `done` event as the success contract. The corpus is
  complete — 4,000,028,806 train / 4,989,004 val tokens, seven slices, one
  tokenizer — and `scripts/verify_corpus.py` cross-checks the manifests
  (job coverage, tokenizer, vocab, per-file arithmetic, total vs target)
  before a GPU session spends quota on a mixture nobody chose. The slice
  publisher is now `kislap/train/hf_slice.py`, shared by
  `scripts/upload_shards.py` and the Kaggle kernel, so the one-commit-per-slice
  rule has one implementation.
- **Track 11: the serve layer could not serve weights or speak a client's
  tools.** (1) There was no way to load a checkpoint from the CLI —
  `--checkpoint`/`--tokenizer`/`--device` now do it directly through
  `chat_model_from_checkpoint` (`kislap/serve/server.py:603-640`). (2) The
  model's native `<|tool_call|>` dialect was invisible to clients: it is now
  translated into an OpenAI `tool_calls` array and Anthropic `tool_use`
  blocks, and a malformed block is passed through as text instead of being
  dropped (`serve/server.py:130-176`, `412-520`). (3) Anthropic streaming
  now emits the documented event sequence (`message_start` →
  `content_block_*` → `message_delta` → `message_stop`, no `[DONE]`).
  (4) Claude Code's `x-api-key` header is accepted next to
  `Authorization: Bearer` (`serve/server.py:297-320`).
- **Track 11: requirement 8 had no MCP *launcher*.** `kislap/core/mcp_config.py`
  reads a config, starts stdio/HTTP servers, and registers their tools into a
  registry — with a scrubbed child environment, strict-mode rollback and a
  real subprocess in the tests (`tests/test_core_mcp_config.py`).
- **Track 10: four long-context correctness bugs and a 500× math error.**
  (1) The probe replaced `model.cfg` but `Attention` had frozen
  `attn_backend`/`use_gqa`/`window` at construction, so ≥16k local layers
  ran full non-causal attention; `KislapTorch.reconfigure()` is now the one
  policy seam and the probe asserts it landed. (2) Retrieval distractors
  were scored under the true target prefix and the target sat inside the
  scored window; `retrieval_case()` plants the key and appends its first
  half as the query, with per-candidate prefixes. (3) The probe labelled
  `cfg.max_seq_len` as the training length — the pilots trained at seq
  **1024**; checkpoints now save `train_seq_len`. (4) RoPE caches keyed
  only on length/device reused stale θ/pos_scale tables in both the model
  and the KV decoder. `docs/research/context-1m.md` was also rewritten:
  1M attention is `2.05e16` FLOPs (~22 min prefill at 25% MFU), not
  `1.0e19` (~7 days).
- **Selftest skipped checks counted as passed.** The CPU report now
  separates executed/skipped/failed instead of reading "30/30" when D5
  never ran.
- **Token accounting (every run since 2026-12-02).** The DDP refactor
  shadowed the per-micro token count with the micro-batch *index*, so
  `train` events reported 56 tokens/step instead of 65,536 and `tok_per_s`
  was wrong by ~1000×; checkpoints written in that window store a wrong
  `tokens` value. Training math was unaffected. Now a pure
  `tokens_per_step()` helper with regression tests.
- **The long-context backend had no route from the CLI.** `pretrain.py`
  gains `--attn-backend {sdpa,flex,chunked}` (plus runner env
  `KISLAP_ATTN_BACKEND` / `KISLAP_NO_GQA_SDPA`), refuses the known sm75
  trap (native GQA + causal mask at ≥16k → naive kernel → ~32 GiB OOM) with
  the remedy in the message, and the ladder runner can emit `val_bpb`
  (`KISLAP_BYTES_PER_TOKEN`) — the metric ADR 0004's decision rule is
  written in.
- **Bench runner scoring bugs** (found before its first run): a truncated
  prompt+choice scored prompt tokens as the answer; position 0 indexed the
  last position's logits; `find_checkpoint()` picked whatever glob returned
  first. Choices are now never cut, position 0 is never scored, and the
  checkpoint pick is deterministic.
- **`scripts/kaggle_run.py` exited 0 after a failed kernel** — a chained
  watcher reported green over a dead run. Terminal `error`/`cancel`/`fail`
  now exits 8 after the log is fetched.

### Added
- **The first measured reasoning number** (Kaggle T4, kernel
  `caasiyatnilab/kislap-sft` v6, commit `be050a0`): 400 steps over 4000 authored
  CoT trajectories (750,389 tokens packed into 12 shards of 65536) reach
  **accuracy 0.15 (6/40)** on 40 held-out problems — arith 0/14, rate 1/13,
  logic 5/13, mean 2.62 reasoning steps. All 40 answers were parseable
  (`no_answer`, `no_number`, `incomplete` are 0), so the 34 misses are wrong
  answers and not truncation. Evidence: the `reason_eval` event plus
  `reason_eval.json` (`summary.statuses`, `per_kind`) in the kernel output. The
  run also logs `val_same_as_train`, so its `val_bpb 0.0467` is a fit number,
  not generalisation; only the seed holdout is held out.
- **Track 11 — deep audit** (`docs/audit/11-deep-audit-2026-12-05.md`):
  an independently re-derived 13-requirement ledger (5 implemented ·
  8 partial · 0 absent), a full OWASP Top 10 sweep, an honest capability
  statement for the model itself (§8), the external-verification log
  (DeepWiki + PyTorch 2.15 AMP docs + Anthropic streaming docs; Context7
  was unreachable), the six-harness compatibility matrix, and the
  "hyper-advanced" cost-ranked roadmap. It also records what the project
  still cannot do: **no assistant, no multimodal path at all.**
- **First long-context probe artifact** (Kaggle T4, 42 cells, 339 s):
  `artifacts/kaggle-kislap-longctx-probe/output/longctx-probe.log`.
  Retrieval is at chance at every length 1k–16k (1/42, chance 1/16), held-out
  perplexity stays 9.5–14.7 (no collapse), and position interpolation
  *degrades* perplexity. The first honest answer to "does it work past 1024":
  perplexity yes, retrieval no, zero-shot PI hurts.
- **Track 12 — model deep dive**
  (`docs/audit/12-model-deep-dive-2026-12-05.md`): the architecture, the
  numerics and the weights audited by **executed probes** rather than by
  reading. Confirms the oracle's exactness (RoPE is a rotation to 2.2e-16;
  relative-position invariance to 1.1e-16; full forward deterministic), shows
  the real receptive field is `n_local × window` (15 × 2048 = 30,720 for Nano,
  not 2,048 — `context-1m.md` understates it), and measures the two honest
  costs: the tokenizer charges Filipino **26% more tokens** than English
  (29 of 35 core Filipino function words are single tokens) and the published
  pilot is **6.2% of its Chinchilla-optimal token budget** (65.5M of 1.06B —
  16.2× under-trained, and the val curve is still falling at slope −0.194).
  The WSD schedule's unreachable floor was found here and fixed.
- **Track 11 — external SOTA comparison**
  (`docs/research/sota-comparison-2026-12-05.md`): bpe32k placed against the
  vocabulary-scaling literature (it is a *small-model* choice, and the BPB
  metric is a weak downstream predictor — the decision rests on the
  pre-registered bar, not on the measurement); the probe's retrieval
  failure and PI degradation cross-checked against 2026 NIAH/RULER and
  YaRN guidance; the multimodal cost row (vision encoder + projector,
  frozen-encoder training) added to the ranked roadmap.
### Fixed
- **The WSD learning-rate schedule never reached its floor.** The decay phase
  divided by `total_steps - decay_start`, so the final step had `t < 1` and
  the LR sat above `final_frac × base_lr` — 4.75% high at 1000 steps, 9.5% at
  500. Fixed to evaluate the inclusive span; regression-tested at 200/500/
  1000/5000/20000 steps, plus monotonicity and the plateau-boundary steps
  (`kislap/train/pretrain.py:wsd_lr`, `tests/test_pretrain.py`).
- **A04 (insecure design): neither HTTP server had a rate limit.** Both now
  carry a per-client token bucket (`kislap/serve/server.py:RateLimiter`,
  `kislap/console/server.py:_RateLimiter`), applied *after* authentication so
  an unauthenticated flood costs 401s and never a model slot.
- **A10 (SSRF): an MCP HTTP config URL could point at the host's own
  network.** `kislap/core/mcp_config.py:_is_private_host` now refuses any
  config URL resolving to a private, loopback, link-local or reserved
  address (the `169.254.169.254` metadata pivot included), failing closed on
  an unresolvable host; an explicit `"allow_private": true` is the opt-in.
- **The six harnesses' tool schemas were ignored.** A client's
  JSON-Schema `tools` array is now mapped into the harness's flat dialect and
  added to the prompt, and the client's tool results are rewritten into
  native `<|tool_result|>` blocks (`kislap/serve/client_tools.py`,
  `serve/server.py:_with_client_tools`). A tool whose schema needs a required
  *nested* property is skipped and logged rather than offered uncallable.
- **Track 10 — deep audit** (`docs/audit/10-deep-audit-2026-12-05.md`):
  independent standards + spec reviews, the honest 13-requirement ledger
  (5 implemented · 8 partial · 0 absent), and the open blockers (no
  training beyond seq 1024, no CPU selftest artifact, HF card gaps).
- **Selftest J2–J7**: `reconfigure` equivalence, RoPE identity, KV
  `pos_scale` parity, RoPE cache keys, selective `logits_at`, and the
  checkpoint→decoder factory round-trip. CPU: 30/30 executed + 1 skipped
  (D5); T4: 31/31 executed.
- **Long-context probe**: contiguous val text, planted-key retrieval with
  an appended query, own-prefix scoring + self-check, 1024 baseline, true
  train length, held-out perplexity, and a memory gate that skips
  known-OOM cells instead of burning GPU quota.
- **HF model card** (`Caasiyatnilab/kislap-pilot`): YAML
  `license: apache-2.0`, both LFS sha256 values, the real seq-1024 training
  context, and `pilot-v2-64k` labelled legacy/unverified. Source copy:
  `docs/model-card-pilot-wide.md`.
- **Subagents composed into `Session`**: `Session(subagents=[...])` clones
  the tool registry (the caller's registry is untouched), registers the
  `delegate` tool, and runs each subagent in a fresh context with its own
  mode, tools, token budget and artifacts. Covered by
  `tests/test_core_session.py::TestSubagents`.
- **Track 8 — full-project audit** (`docs/audit/08-project-audit-2026-12-04.md`):
  plan-vs-reality for the 13 locked requirements and every phase (7
  implemented · 5 partial · 1 planned, 0 absent), the honest capability
  ledger (no Nano weights, no torch inference path, no bench score yet),
  external validation of the six core technical choices with sources, and
  14 documented stale-claim corrections across README/ROADMAP/MASTER_LOOP.

### Changed
- **License adopted: Apache-2.0** (was `TBD`). The ML-industry standard —
  an explicit patent grant matters for published model weights, and it is
  compatible with the Apache-2.0/MIT-class teacher pool the license gate
  already restricts to (Gemma, Qwen3, DeepSeek-R1, SEA-LION). The LICENSE
  file ships the canonical text.
- **Tokenizer: 32k, on parity evidence (ADR 0006).** The parameter-parity
  confirmation run that ADR 0005 deferred completed: at an equal ~52.9M
  parameter budget, bpe32k scores **1.2896** val bpb, bpe48k 1.3001 and
  bpe64k 1.3078 — the reverse of the compression ranking. 32k frees 32.8M
  embedding parameters, which the shipping shape spends on a wider FFN:
  Nano is now `vocab 32,000` / `ffn 3072` → **273,985,024 params**, of which
  **241.2M are non-embedding** (vs 208.8M at 64k, +15.5%). The pilot is
  `32k / ffn 1952` → **52,932,352 params**, exactly the winning bake-off
  shape. `KislapConfig.nano_64k()` / `pilot_64k()` keep the superseded
  shapes so the trained 64k checkpoint stays loadable; `pilot_data` now
  defaults to `bpe32k.json`.


- **Tokenizer: bpe64k adopted** (ADR 0005) — the 1000-step bake-off gave
  1.2639 vs 48k 1.2706 vs 32k 1.3000 val_bpb; 64k wins by 2.78% over 32k,
  clearing the pre-registered 0.5% bar. The decision is **provisional**: the
  same audit found the run was not parameter-parity matched (+31% params for
  64k at pilot scale) and its validation slice was English-only, so a
  parameter-parity confirmation run is in flight.

- **Blueprint re-solved for the 64k vocabulary** (one variable changed from the
  locked shape): Nano `20×1024`, SwiGLU 2544, **274,312,704 params**; pilot
  `10×512`, SwiGLU 880, **52,850,432 params**. `KislapConfig.nano_deep_64k()`
  adds the depth-spending alternative as an ablation candidate.

- Data kernels now **fail loudly** when a source cannot be streamed or
  underdelivers its quota, and the bake-off writes its report after every
  candidate with the step behind each bpb. The bake-off's validation split is
  now **stratified** to mirror the training mix.

- `scripts/kaggle_run.py --env` refuses credential-shaped names/values and
  prints only variable names (a pushed kernel's source is retrievable via
  `kernels_pull`).

- The successor family is named **Buntuan** (Filipino: *constellation*);
  uniqueness was verified against Hugging Face, PyPI, npm, GitHub and the web
  before adoption. The working tree stays the proven reference implementation.

### Added
- **Buntuan Serve lands (P7/M9 code).** `kislap/serve/`: one process, two
  wire formats — `/v1/chat/completions` (OpenAI, streaming as one delta) and
  `/v1/messages` (Anthropic) — over a thin transport that takes any
  `chat(messages) -> str` (a `ChatModel`, a `Session`, or a fake). Backend
  resolution via `module:attribute`; `--demo` echoes for wiring clients
  before weights exist. Security-hardened in the same landing: the CLI mints
  a per-launch token (`secrets.token_urlsafe(32)`, printed once — never
  tokenless), Host allowlist blocks DNS rebinding and an Origin check refuses
  cross-site POSTs (both enforced before auth, mirrored from the console),
  model-crash 500 bodies are generic with detail on stderr, `--trace` is
  capped at 16 MB. Core gains `LoopResult.last_error`,
  `verify.find_artifacts` and workspace tool expansion; `pyproject` ships
  `buntuan-serve` / `kislap-serve` entry points. 26 serve tests + the P7
  gate test; 767 total green.
- **`resume_smoke` kernel + published pilot checkpoint.** The audit's
  "resume from a downloaded checkpoint" claim gets its end-to-end proof:
  the 554 MB pilot v2 artifact is published to
  `Caasiyatnilab/kislap-pilot` (HF LFS, sha-pinned
  `2b981143…`), and the kernel downloads it, rebuilds the config from the
  artifact itself, and continues training three steps past the saved step
  through pretrain.py's real `--resume` path — asserting the `resumed`
  event, finite post-resume loss and a clean finish. **Ran green on T4:
  `RESUME_SMOKE_OK` — resumed_at 300, ran_to 303, losses finite
  (24.78 → 24.55 on a random-token shard), optimizer and RNG state
  restored.**
- **Spec-review round (2026-12-02):** CHANGELOG de-duplicated (the
  Session/console-auth blocks existed ×3 — every stale entry kept exactly
  once, verified against the pre-edit file), `docs/AUDIT.md` risk list
  renumbered (0–11, closures struck through, the shard-order risk closed by
  the interleaved corpus builder), `.gitignore` now covers
  `artifacts/kaggle-*/` per CONTRIBUTING, and the CI workflow gained an
  advisory ruff step (CI-only — ruff is a Rust binary with no
  Termux/Android wheel, so the on-device gate stays pyflakes).
- **`kislap.core.session.Session`** — the composition the design audit found
  missing. One call wires memory + RAG recall into the system prompt, compacts
  an over-budget history with durable state, runs the tool loop in the selected
  mode, checks claims (Verified Mode) and language (Tagalog/English policy),
  runs one bounded repair round with the exact complaints, and stores the
  exchange as memory. `SessionResult` carries the loop trace, the claim
  verdicts, the language verdict and every repair; `ok` is false when anything
  checked failed, and a failed answer is never relabelled as verified.
- **`kislap.core.workspace`** — the file tools an agent needs:
  `list_dir`, `read_file`, `search_files`, and opt-in `write_file`. Every path
  is resolved with `realpath` and checked with `commonpath`, so absolute paths,
  `..` and symlinks out of the root are refused; reads/writes/listings/searches
  are capped; writes are atomic; binary and non-UTF-8 files are errors. 26 tests.
- **`kislap.infer`** — the inference package (cache, sampling, generation, chat)
  with 37 tests, including bit-level parity between the cached decoder and the
  full-forward oracle.

- **Stdlib `tokenizer.json` loader** (`kislap/data/tokenizer.py`). The phone
  cannot import the Rust `tokenizers`, but on-device paths must emit the exact
  ids the corpus was tokenized with. The loader reproduces the bake-off
  pipeline — GPT-2 byte alphabet, the GPT-2 split regex (a scanner, because
  `re` has no `\p{L}`/`\p{N}`), rank-ordered merges, atomic special tokens and
  the ByteLevel decoder — and **refuses** a normalizer, a post-processor, a
  non-ByteLevel pipeline or a vocabulary that is not byte-complete instead of
  guessing. Parity is proven against the reference library on Kaggle:
  `kislap/train/kernels/tokenizer_parity` encodes 25 probe strings with the
  real `tokenizers` and the frozen result is
  `tests/fixtures/tokenizer_parity.json` — the local loader matches id-for-id,
  including Tagalog, emoji, CJK, code, NBSP and the special tokens. The losing
  `bpe48k_nopretok.json` candidate is rejected at load.
- **Buntuan Core** (`kislap/core/`) — the agent harness, stdlib-only so it runs on
  the phone and inside the local test gate:
  - `tools.py` — the **flat tool-call dialect** (`{"tool", "args", "id"}`, one JSON
    object per line inside `<|tool_call|>`), a registry, a dispatcher that never
    raises (a crash becomes an error *result*), and code-fence-tolerant parsing.
  - `modes.py` — think / flash / boost as a **budgeted runtime policy**: Flash
    cannot emit a thinking block, Think is capped at 512 tokens, Boost at 2048
    plus a critique; the mode travels as `<|mode:…|>`.
  - `loop.py` — the model ⇄ tool loop with a **replayable trace**, malformed-call
    recovery, and model/tool-call budgets.
  - `memory.py` — durable typed memory (`fact` / `decision` / `artifact` /
    `preference`) in JSONL, retrieved with BM25 + a bounded recency boost.
  - `rag.py` — chunk → index → retrieve → **cite**: every retrieved chunk carries a
    source handle that Verified Mode can check an answer against.
  - `textindex.py` — a stdlib BM25 index (deterministic, no embeddings needed).
  - `compaction.py` — **structured** compaction: goal, decisions, open questions,
    artifacts, next action — written atomically to disk, so the working state
    survives both the compaction and a process restart.
  - `mcp.py` — a stdlib MCP client for the current spec (2026-07-28): Streamable
    HTTP (POST-only endpoint, `MCP-Protocol-Version` / `Mcp-Method` / `Mcp-Name`
    headers, JSON *and* SSE replies, legacy `initialize` fallback) and stdio;
    MCP tools are flattened into the same flat dialect the model uses.
- **The first real training run** (`kislap-pilot-train` v1, Tesla T4): 300 steps,
  19.66M tokens, 52,850,432 params, validation loss **5.7823 → 5.1136 → 4.7822**,
  ~6.5k tok/s, checkpoints published. Report: `artifacts/kislap-pilot-train/`.
- **`docs/MASTER_LOOP.md`** — the project's operating system: the authoritative
  spec, the work loop (orient → select → implement → verify → record → commit
  → reflect), the 0% → 100% phase map (P0–P12), the capability contracts
  (reasoning modes, tool calling, MCP, memory, RAG, sandbox tiers, subagents,
  compaction, Verified Mode, multimodal), the verification matrix, the audit
  protocol, the risk register, the failure modes already paid for, and the
  definition of done. Also copied to the phone's Download folder as
  `BUNTUAN_MASTER_LOOP.md`.
- `kislap/train/kernels/bench/run.py` — the minimal Bench runner: teacher-forced
  loglikelihood scoring (Belebele `tgl_Latn` + `ceb_Latn` negative control,
  XNLI `fil`, own holdout cloze) with 13-gram decontamination against the
  training shards and a published drop count.
- `kislap/train/secrets.py` — credential guard: refuses to push a kernel whose
  source would contain a secret, and never prints values (only names).
- `docs/audit/` — the six-track deep audit: `00-spec-review` (every one of the 13
  requirements, with what is real vs. aspirational), `02-numerics`, `04-kernel-
  execution`, `06-bench` (the frozen measurement protocol), plus security,
  protocols and design reports.
- `kaggle-selftest` grew to **21 checks**: `C3` proves the **full forward pass**
  of the torch model equals the stdlib oracle (both flag sets, argmax
  agreement), `C4` proves the logits a caller sees are the logits the loss saw.

- `kaggle-selftest` kernel: 19 hardware checks (parity with the stdlib oracle,
  chunked loss equivalence incl. soft-cap, checkpoint equivalence,
  fp16/GradScaler/Muon, optimizer groups, native-GQA equivalence, shards,
  tokenizer roundtrip). Result on T4 / torch 2.11.0+cu130: **19/19**.
- Architecture upgrades (ADR 0004): zero-init residual projections, weight decay
  applied by Muon with embeddings excluded, native SDPA GQA with fallback;
  `embed_scale`, `logit_softcap`, untied embeddings and window size exposed as
  ablation switches. `nano_v2` preset.
- `scripts/ablation_configs.py` — generates the param-parity ablation ladder
  (Nano and 53M pilot) and refuses configs >1% off parity.
- `kaggle_run --ablation NAME` injects `ablations/<NAME>.json` into a kernel;
  `pilot_train` honours `KISLAP_CONFIG_JSON` / `KISLAP_PRESET` / `KISLAP_SEQ_LEN`.
- `tokenizer_loss` knobs: `KISLAP_TOKENIZERS`, `KISLAP_CORPUS_MB`,
  `KISLAP_TRAIN_TOKENS`, `KISLAP_VAL_TOKENS`, `KISLAP_STEPS`.
- `docs/research/architecture-upgrade-2026-11.md` — ranked recommendations with
  evidence, expected effect, cost and an ablation plan with a pre-registered
  decision rule.
- `docs/AUDIT.md` — full audit record with evidence and open risks.
- ADR 0003 (loss/attention/security) and ADR 0004 (architecture upgrades).
- `ROADMAP.md`, `docs/README.md`, `CHANGELOG.md`, `pyproject.toml`, `Makefile`,
  `.editorconfig`, `CONTRIBUTING.md`, `SECURITY.md`, CI workflow.
- `scripts/check.sh` now runs `compileall` + `pyflakes` before tests.

### Fixed
- **Tokenizer bake-off val split is seeded-shuffled (P12 gap).** The deciding
  ADR 0006 experiment (`kernels/tokenizer_loss`) took validation from the head
  of each source stream — the exact order-bias the audit fixed in
  `pilot_data` and `tokenizer_bakeoff` had survived in the one kernel whose
  verdict everything downstream depends on. Groups are now shuffled per group
  with `random.Random(1337)` before the val/train split.
  **Re-confirmation ran (v7, 10.2 GPU-h): bpe64k nominally wins by 0.27% —
  below the pre-registered 0.5% bar → bpe32k upheld (ADR 0007).** The corpus
  builder's pinned bpe32k stands; no rebuild. The v6→v7 direction flip is
  recorded in the ADR as the finding: the tokenizer margin is small and
  protocol-sensitive at this budget.
- **Parity evidence moved to the shipping bpe32k tokenizer.** The parity
  kernel and `tests/fixtures/tokenizer_parity.json` pinned the superseded
  bpe48k file, leaving the loader the corpus will actually use unproven. The
  kernel now pins `bpe32k.json` (sha256 `5e8267ac…`), and the fixture test
  flags a stale fixture instead of comparing unknowns. New CJK-numeral probes
  (第五章 / 〇 / 壹…) pin the `isnumeric`-vs-`\p{N}` class: Python accepts
  Numeric_Type=Numeric hanzi Rust does not, and the splitter's letter-first
  class order is now proven, not assumed; the wrong "isnumeric is precisely
  Nd/Nl/No" docstring claim is corrected. *Re-run live: v2 of the parity
  kernel passed 27/27 probes on Kaggle and the regenerated fixture is
  installed — the on-device loader now has parity evidence for the exact
  tokenizer the corpus will use.*
- **Range-resume can no longer splice two different files (found live).** The
  output downloader resumed from a local file's size assuming it was a prefix
  of the same remote file; a same-named but older output (the v1 bpe48k
  parity fixture) made the v2 download append the new file's tail onto the
  old file's body — silent corruption. A 64 KiB head comparison now guards
  every resume; any mismatch or probe failure falls back to a fresh download.
  Genuine partials still resume (tests pin both behaviors).
- **`torch.load` hardened to `weights_only=True`** at both checkpoint loads
  (pretrain resume + bench). The checkpoint format holds tensors and
  primitives only (the numpy PCG64 state is plain ints), so the safe
  unpickler covers everything and a hostile `.pt` under `/kaggle/input` can
  no longer execute code.
- **bench tokenizer inference is fatal for unknown vocabularies** (was: a
  silent fallback to bpe48k — the A32 failure class pilot_train refuses).
- **bench `sha256_file` dead `limit` branch removed** (`h.hexdigest()` was
  always truthy; no caller passed a limit).
- **`mask_key` no longer leaks key material**: it showed the first 9
  characters, i.e. 3 secret characters past the constant `nvapi-` prefix;
  now it shows the prefix plus the last 4 only.
- **Skipped non-finite steps no longer advance the step counter** — a dead
  batch used to burn the step budget and shift the WSD schedule while doing
  no learning; the step is now retried.
- **RoPE caches are bounded** (torch: 16 entries; reference: 8) — varied
  sequence lengths no longer grow them without limit.
- **chmod failures now warn loudly** in the vault and the Kaggle token
  install (0600/0700 are best-effort on FUSE filesystems; "no silent
  success").
- Dead code removed (`config.LayerKind` alias, unused Makefile `KERNELS`
  variable), `.gitignore` added, README/ROADMAP synced with ADR 0006 and
  pilot v2, config docstring unified on the Buntuan naming convention.
- **Selftest: new `I1_checkpoint_roundtrip` check + H1 moved to bpe32k.** The
  hardware gate now pins the save/resume format under the safe unpickler
  (tensors + plain-int RNG states, restored into a live numpy Generator) —
  the exact path the `weights_only` change touches — and verifies the
  shipping 32k tokenizer instead of the superseded 64k file.
  **22/22 on Tesla T4** (first C3/C4 hardware run: C4 itself was broken — it
  called `model(x, y)` expecting logits, but that contract returns
  `(None, loss)` unless `return_logits=True`; fixed and re-run green).
- **Downloader: HTTP 416 on resume now falls back to a fresh download**
  instead of giving up (an errored kernel run produces less output than the
  previous version, so the stale local file is larger than the remote —
  found live when the selftest log refused to download).
- **Two eval-set claims were wrong, found by actually running the code.**
  (1) The bench's `build_belebele` read a `prompt`/`choices`/`answer` schema
  that does not exist — the real columns are `flores_passage`, `question`,
  `mc_answer1..4` and the 1-indexed string `correct_answer_num`; fixed
  (decontamination text is the passage only). (2) The frozen protocol's
  "XNLI-fil" references a dataset that does not exist (facebook/xnli has no
  Filipino config), and NewsPH-NLI is a loading-script dataset that
  datasets>=3 refuses to load. The bench now records the NLI slot as
  `UNAVAILABLE` with the reason (Batayan NLI integration fills it next), and
  the corpus builder decontaminates against the Belebele passages (tgl+ceb,
  verified schema) while NLI-side contamination stays covered by the bench's
  own decontamination pass over the finished shards. Protocol correction
  belongs in docs/audit/06-bench.md — flagged, not silently edited.
- **Console authentication (security audit S1/A34).** The local API had no
  authentication; any app on the phone could overwrite or delete credentials.
  Every `/api/*` call now requires a per-launch token (`X-Kislap-Token`,
  constant-time compare), delivered to the page in the URL fragment.
- **Console markup injection (S2/A35).** `innerHTML` rendered a `detail` string
  that can echo a remote error body; the page now builds DOM nodes with
  `textContent` and is served with a `default-src 'none'` CSP.
- **Vault robustness (S6).** A hand-edited non-string value is no longer
  returned as a credential or counted by `status()`.
- **`ChatModel` repair (A38).** It passed `tokenizer=` to `generate()`, whose
  parameter is `decode=`; the first real reply would have raised `TypeError`.
- **Capability-layer audit (F3, F4, F10).** Three findings survived re-checking
  and are fixed, each with a regression test
  (`tests/test_core_audit_regressions.py`):
  **F3** the *last* malformed tool call never reached `result.tool_results`, so a
  replay showed an error the result list did not — the error results are now
  recorded before the malformed-call budget stops the loop; **F4** a failing
  temp-file `unlink` could replace the original persistence error in
  `Compactor.save` — the cleanup is now guarded; **F10** an extra MCP header
  named `content-type` survived as a *second* key next to `Content-Type`, and
  `http.client` sends both — case-insensitive collisions are now dropped while
  an exact-name header may still override. F5/F7 in the report were false
  positives; F6 had already been fixed.
- **P1 — large uploads (release blocker).** `hf_hub.upload_file` refused anything
  over 24 MiB and base64-inlined everything else, so a 546 MB checkpoint or a
  200 MB shard could not be published at all. `upload_path()` now streams from
  disk and the server picks the storage mode via `preupload`: an `lfs` answer
  hashes the file, offers it to the git-lfs batch endpoint, streams the bytes to
  the returned URL, and commits an `lfsFile` operation. One 1 MiB chunk is
  resident at a time. The pre-signed storage headers are forwarded and the Hub
  `Bearer` token is deliberately **not** sent to the storage host.
  Verified live: a 30 MiB probe on `caasiyatnilab/kislap-lfs-probe`, Hub sha256
  equal to the local one. `scripts/hf_publish.py` streams too (no `read_bytes`).
- **P2 — commits were parentless.** The NDJSON header now carries
  `parentCommit`, read from `GET /api/{plural}/{repo}/revision/{rev}`, so a
  retried commit lands on the same parent instead of silently racing another
  writer. An empty repo still commits without one.
- **P9 — the kernel push was retried like a read.** A push creates a version, so
  a retry after an ambiguous failure schedules the job twice. `_request` now
  classifies every failure as `unreachable-unsent` (nothing was written: safe to
  retry) or `unreachable-sent` (the server may have acted: raised), and
  `push_kernel` is `idempotent=False`. Reads keep the old retry behaviour.
- **P11 — no provenance.** `bundle_sources` now prepends a manifest with the
  sha256 of the bundled payload, the bundler version and the module count, and
  exports `KISLAP_BUNDLE_SHA` / `KISLAP_BUNDLE_VERSION` to the kernel.
  `pretrain.py` logs them at start and stores them in every checkpoint, so a
  published weight file names the source that produced it. `verify_bundle()`
  recomputes the digest and detects a tampered module or main body.
- **P12 — the bake-off holdout was order-biased.** It took the tail 5% of each
  group, so every candidate was scored on a contiguous block of whichever
  language arrived last. The split now shuffles with a fixed seed first, the
  same fix the pilot pipeline got for P5.
- **N15 / K10 — a dead run kept burning GPU quota.** A non-finite *loss* (as
  opposed to the GradScaler's normal infinite-gradients-with-finite-loss case)
  is now detected, the poisoned gradients are discarded, and a streak of
  `--max-nonfinite` (default 3) aborts with exit code 4 before a NaN checkpoint
  is written. A non-finite validation loss aborts immediately. `0` disables the
  guard, for reproducing an old run only.
- **N17 — the GQA fallback was silent.** A backend that rejects
  `enable_gqa=True` flips a process-global switch that changes memory behaviour;
  it now prints one diagnostic instead of leaving "GQA is on" as a false reading.

- **A32** — the pilot kernel silently trained a **64k-vocabulary model on
  32k-tokenizer data**: an explicit `KISLAP_DATA_DIR` that did not exist was
  only a warning, and the fallback ("most bytes") picked the 32k corpus
  because it has more bytes for the same text. An explicit path that is
  missing is now **fatal**, the corpus whose vocabulary matches the model is
  chosen, and a mismatch is fatal. 20 regression tests.
- **A33** — the 546 MB pilot checkpoint could not be downloaded (the phone's
  connection dropped after 7.7 MB and the whole artifact was lost). Output
  files are now streamed and **resumed** with an HTTP `Range` request, and
  the announced length is checked, because a truncated body looks like a
  clean EOF. 4 regression tests.
- The training loop refuses `--bf16` on GPUs without native bf16 (T4), refuses
  to resume across a config mismatch (it used to overwrite the other
  variant's checkpoint), saves/restores RNG state so a resumed run does not
  replay the same data windows, and logs per-run throughput.

- **Weight decay was a silent no-op** after the optimizer split: every 2D
  non-embedding weight goes to Muon and embeddings/norms were excluded, so
  `--weight-decay 0.1` reached nothing. Decay now rides on Muon (decoupled);
  selftest `F4` pins it.
- `param_count()` under-counted an untied LM head, making the untied ablation
  look parameter-free.
- **T4 OOM**: chunked, checkpointed cross-entropy instead of materialising
  `(B·T, vocab)` fp32 logits; logits are not built when targets are given.
- RoPE no longer promotes attention to fp32 under autocast (dtype-cast cos/sin).
- Explicit `torch.utils.checkpoint` import (avoids `AttributeError`).
- Console: reject foreign `Host`, cross-site `Origin`, non-JSON POSTs
  (CSRF / DNS rebinding); 3 regression tests.
- Train loss is no longer divided by gradient accumulation; validation windows are
  deterministic so runs are comparable.
- Kaggle download retries `IncompleteRead`; the log is written before output files.
- Pilot kernel uses 8×8 + gradient checkpointing (was 16×4, OOM).
- uint16 guard in the tokenizer-loss kernel.
- `bakeoff.py` guarded-import `NameError`; dead imports removed.
- NIM client retries connection resets; T0 scrubs `*_KEY`/`*_PASSWORD` env vars.
- Muon now matches the reference implementation: EMA momentum, Nesterov, fp32
  Newton–Schulz, optional decoupled weight decay (was raw-sum momentum, no Nesterov).

## [0.0.1] — 2026-11-11

### Added
- M0 foundation: architecture blueprint, stdlib reference model, smoke BPE, T0
  sandbox, NIM client, Console vault + server, 84 tests.
- M1: stdlib Kaggle REST client, auto-bundler, kernel runner; smoke kernel ran on
  Kaggle; data audit; intel report.
- Tokenizer bake-off (32k/48k/64k/no-pretokenizer) with results published to
  `Caasiyatnilab/kislap-tokenizers` (public).
- M2: PyTorch model (GQA, QK-norm, NoPE, local/global, Muon), pretrain loop
  (WSD, fp16 + GradScaler, resume), pilot data/train kernels.
