# Changelog

All notable changes to Kislap. Format: [Keep a Changelog](https://keepachangelog.com/),
versioning: [SemVer](https://semver.org/). Dates are ISO-8601.

## [Unreleased]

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
