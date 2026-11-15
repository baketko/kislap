# Changelog

All notable changes to Kislap. Format: [Keep a Changelog](https://keepachangelog.com/),
versioning: [SemVer](https://semver.org/). Dates are ISO-8601.

## [Unreleased]

### Added
- `kaggle-selftest` kernel: 13 hardware checks (parity with the stdlib oracle,
  chunked loss equivalence, checkpoint equivalence, fp16/GradScaler/Muon, shards,
  tokenizer roundtrip). Result on T4 / torch 2.11.0+cu130: **13/13**.
- `docs/AUDIT.md` — full audit record with evidence and open risks.
- ADR 0003 — loss/attention/security hardening decisions.
- `ROADMAP.md`, `docs/README.md`, `CHANGELOG.md`, `pyproject.toml`, `Makefile`,
  `.editorconfig`, `CONTRIBUTING.md`.
- `scripts/check.sh` now runs `compileall` + `pyflakes` before tests.

### Fixed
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
