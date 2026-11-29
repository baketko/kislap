# 0005 — Tokenizer: bpe64k wins the bake-off; the Nano budget is re-solved

Status: accepted (provisional, pending a parameter-parity confirmation) · Date: 2026-11-29

## Context

The vocabulary had to be chosen by **validation bits/byte**, not by
compression, and the rule was pre-registered before the decisive run
(`docs/research/architecture-upgrade-2026-11.md`):

> adopt 48k unless 32k wins by >0.5%; when the 3-way run (32k / 48k / 64k,
> 1000 steps) lands, freeze on it — **default 32k unless 64k wins by >0.5%**.

The decisive run (`kislap-tokenizer-loss` v4, 1000 steps × 65.5M tokens per
candidate, 700 MB corpus, identical seed 1337) completed on 2026-11-26.
Artifact: `artifacts/kislap-tokenizer-loss/report.json`.

| tokenizer | val_bpb | bytes/token | vocab | vs bpe32k |
|---|---:|---:|---:|---:|
| bpe32k | 1.3000 | 4.342 | 32,000 | — |
| bpe48k | 1.2706 | 4.524 | 48,000 | 2.26% better |
| **bpe64k** | **1.2639** | 4.633 | 64,000 | **2.78% better** |

bpe64k beats bpe32k by **2.78%**, which clears the pre-registered 0.5% bar by
5.5×.

The same audit that read this result also found two confounds in the run
(`docs/audit/02-numerics.md`, findings N8/N9/N16), discovered *before* the
result was read:

- **N8 — capacity was not equalised.** The bake-off fixed the architecture and
  varied only the vocabulary, so at pilot scale bpe64k carried
  `64k × 512 = 32.8M` embedding parameters against bpe32k's `16.4M` — **+16.4M
  parameters, +31% of the whole 52.8M model**. Part of the 2.78% is capacity,
  not tokenization.
- **N9 — the validation text was English-only.** The corpus was collected in
  mix order (English first) and the validation slice was its first 4M tokens,
  which falls entirely inside the English group.
- **N16 — the effect was near the noise floor.** The validation estimate
  covered 32,768 tokens; the rule's margin is ~0.008 bits.

## Decision

1. **Adopt bpe64k** as the project vocabulary, per the pre-registered rule.
   The rule is honoured rather than re-argued: rewriting a decision rule
   after seeing the data is exactly what pre-registration exists to prevent.
2. **Re-solve the parameter budget** so the shipping model stays at ~275M:
   - Nano: `vocab 64,000`, `ffn_hidden 2816 → 2544`, **274,312,704 params**
     (−0.12% vs the locked 274,640,384). One variable changed from the locked
     blueprint — the vocabulary — so the tokenizer's effect is attributable.
   - Pilot: `vocab 64,000`, `ffn_hidden 1408 → 880`, **52,850,432 params**
     (+0.16%). The pilot keeps the shipping tokenizer *and* a constant
     budget, so a pilot bpb delta is never a size change.
   - `KislapConfig.nano_deep_64k()` adds the other way to spend the freed
     budget (22 layers, ffn 2240, 274,644,736 params) as an **ablation
     candidate**, not as the default.
3. **Do not freeze permanently yet.** A parameter-parity confirmation run
   (`kislap-tokenizer-loss` v5, launched 2026-11-29) trains all three
   vocabularies on the **same 52,850,432-parameter budget** — FFN width
   solved per vocabulary — with a **stratified** validation split (the same
   English/Filipino/code/math mix as training), 16 validation batches instead
   of 4, and the parameter count published next to every bpb number. If it
   contradicts this ADR, **ADR 0006 supersedes it**; this decision is not
   edited in place.

## Consequences

- `KislapConfig()` (Nano) and `KislapConfig.pilot()` now carry a 64k
  vocabulary; `tests/test_config.py` pins the exact counts.
- The ablation ladder is regenerated for the new budget by
  `scripts/ablation_configs.py`; every variant stays within 1% of the base
  (`nano_deep64k` is +0.12%, `pilot_*` within ±0.21%).
- `pilot_data` and the `selftest` tokenizer check now fetch `bpe64k.json`.
- The shipped corpus must be re-tokenized: the existing 24.9M-token smoke
  corpus was tokenized with bpe48k and cannot be used with a 64k head.
- **Cost of this decision:** a bigger embedding table means 65.5M of the
  274.3M parameters (23.9%) sit in the token table instead of 49.2M (17.9%),
  and the FFN is 9.7% narrower. That is the price of the 6.7% fewer tokens
  per byte; whether it is worth it is exactly what the confirmation run
  measures.
- Numbers cited here: `artifacts/kislap-tokenizer-loss/report.json` (result),
  `kislap/config.py` + `tests/test_config.py` (counts),
  `kislap/train/kernels/tokenizer_loss/run.py::pilot_config_for_vocab`
  (the parity solver used by the confirmation run).
