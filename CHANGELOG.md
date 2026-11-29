# Changelog

All notable changes to Kislap. Format: [Keep a Changelog](https://keepachangelog.com/),
versioning: [SemVer](https://semver.org/). Dates are ISO-8601.

## [Unreleased]

### Added
- **`docs/MASTER_LOOP.md`** — the project's operating system: the authoritative
  spec, the work loop (orient → select → implement → verify → record → commit
  → reflect), the 0% → 100% phase map (P0–P12), the capability contracts
  (reasoning modes, tool calling, MCP, memory, RAG, sandbox tiers, subagents,
  compaction, Verified Mode, multimodal), the verification matrix, the audit
  protocol, the risk register, the failure modes already paid for, and the
  definition of done. Also copied to the phone's Download folder as
  `KISLAP_MASTER_LOOP.md`.
- `kislap/train/kernels/bench/run.py` — the minimal Bench runner: teacher-forced
  loglikelihood scoring (Belebele `tgl_Latn` + `ceb_Latn` negative control,
  XNLI `fil`, own holdout cloze) with 13-gram decontamination against the
  training shards and a published drop count.
- `kislap/train/secrets.py` — credential guard: refuses to push a kernel whose
  source would contain a secret, and never prints values (only names).
- `docs/audit/` — the six-track deep audit: `02-numerics` (fix list + the
  experiment-design warnings), `06-bench` (the frozen measurement protocol),
  plus security, protocols, design and spec-review reports.
- `kaggle-selftest` grew to **21 checks**: `C3` proves the **full forward pass**
  of the torch model equals the stdlib oracle (both flag sets, argmax
  agreement), `C4` proves the logits a caller sees are the logits the loss saw.

### Changed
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
- The training loop refuses `--bf16` on GPUs without native bf16 (T4), refuses
  to resume across a config mismatch (it used to overwrite the other
  variant's checkpoint), saves/restores RNG state so a resumed run does not
  replay the same data windows, and logs per-run throughput.

### Added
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
