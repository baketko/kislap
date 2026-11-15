# Contributing to Kislap

Read [`AGENTS.md`](AGENTS.md) first — it is the operating contract for humans and
agents working in this repo. The short version:

## The gate

```bash
bash scripts/check.sh      # must be green before you claim "done"
```

It runs `compileall`, `pyflakes` (when installed), the unit tests and the end-to-end
smoke test. Every new module needs a test in `tests/`.

## Hard rules

1. **On-device code is stdlib-only.** The phone has no numpy/torch; anything that
   needs them lives under `kislap/train/` and runs on Kaggle.
2. **Secrets never enter git, chat, logs or test fixtures.** The vault
   (`~/.kislap/vault.json`, 0600) and opencode's credential store are the only homes.
3. **Remote code is verified on remote hardware.** Phone-side tests cannot prove
   PyTorch behaviour — add a check to `kislap/train/kernels/selftest/run.py`
   (`make selftest`) and run it.
4. **Numbers come from code.** Architecture/parameter claims are asserted in
   `tests/test_config.py`, not just written in prose.
5. **No silent success.** If a claim is unverified, say so — that is the whole point
   of Verified Mode.

## Kernel work

- Kernels live in `kislap/train/kernels/<name>/` with exactly one `.py` entry point.
- Run them with `python3 scripts/kaggle_run.py <name> [--gpu] --bundle ...`.
- Outputs land in `artifacts/kaggle-<slug>/output/` (git-ignored) — publish durable
  artifacts to Hugging Face instead of committing them.

## Docs

- Research → `docs/research/`, decisions → `docs/decisions/` (numbered ADRs),
  audit findings → `docs/AUDIT.md`, changelog → `CHANGELOG.md`.
