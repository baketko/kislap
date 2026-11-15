# Documentation index

| Doc | What it answers |
|---|---|
| [`../README.md`](../README.md) | What Kislap is, locked decisions, quickstart |
| [`../ROADMAP.md`](../ROADMAP.md) | Milestones M0–M8 and what "done" means for each |
| [`../CHANGELOG.md`](../CHANGELOG.md) | What changed, per version |
| [`AUDIT.md`](AUDIT.md) | Deep audit: what was verified, what was broken, what is still risky |
| [`decisions/`](decisions/) | ADRs — every irreversible choice with its rationale |
| [`research/`](research/) | Intel reports (architecture, tokenizer, licenses, data) |
| [`research/architecture-upgrade-2026-11.md`](research/architecture-upgrade-2026-11.md) | What actually moves a 275M model, ranked, with the ablation plan |

## Reading order for a new contributor

1. `README.md` — the one-paragraph pitch.
2. `docs/decisions/0001-locked-decisions.md` — what is already settled.
3. `AGENTS.md` — the working rules (stdlib-only on device, tests are part of done).
4. `docs/AUDIT.md` — the current state of correctness and the open risks.

## Where the truth lives

- **Architecture numbers**: `kislap/config.py` (and its tests). Prose elsewhere is a
  summary; the code wins.
- **Credential formats**: `kislap/console/vault.py`, `kislap/train/kaggle_api.py`,
  `kislap/train/hf_hub.py`.
- **Remote behaviour**: `kislap/train/kernels/*/` is what actually runs on Kaggle.
