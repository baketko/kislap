# Architecture decision records

| ADR | Title | Status |
|---|---|---|
| [0001](0001-locked-decisions.md) | Locked decisions (name, architecture, budgets) | accepted |
| [0002](0002-kaggle-and-pilot-decisions.md) | Kaggle automation & pilot pipeline | accepted |
| [0003](0003-deep-audit-fixes.md) | Deep audit fixes: loss, attention, security | accepted |
| [0004](0004-architecture-upgrades.md) | Architecture upgrades: free wins in, distribution changes behind an ablation | accepted |
| [0005](0005-tokenizer-and-nano-budget.md) | Tokenizer: bpe64k wins the first bake-off (provisional) | superseded by 0006 |
| [0006](0006-tokenizer-parity-32k.md) | Tokenizer: the parameter-parity run flips the choice to bpe32k | accepted |

## Format

```
# NNNN — Title
Status: proposed | accepted | superseded by NNNN · Date: YYYY-MM
## Context
## Decision
## Consequences
```

Rules:

- One decision per ADR; never edit an accepted ADR's decision — supersede it.
- Every ADR must state what it costs (memory, speed, complexity, lock-in).
- Numbers in an ADR must point at code or a test that asserts them.
