# 0007 — Tokenizer re-confirmation: bpe32k upheld (the 64k flip attempt clears nothing)

Status: accepted · Date: 2026-12-02 · Upholds [0006](0006-tokenizer-parity-32k.md)

## Context

ADR 0006 adopted **bpe32k** on the parameter-parity run (v6). The Phase A
audit then found the deciding kernel's validation slice was **order-biased**
(audit P12): `kernels/tokenizer_loss` took validation from the *head* of each
source stream — the exact bug fixed in `pilot_data` and `tokenizer_bakeoff`
had survived in the one kernel whose verdict everything downstream depends
on. The seeded per-group shuffle was applied (commit `ca9aa6f`), and this
re-confirmation run (`kislap-tokenizer-loss` **v7**, seed 1337, 1000 steps,
700 MB corpus, 16 val batches, parameter parity with FFN solved per
vocabulary) re-decided the question under the fixed protocol.

## Evidence

| tokenizer | val_bpb v7 (shuffled) | val_bpb v6 (order-biased) | params | bytes/token |
|---|---:|---:|---:|---:|
| bpe32k *(incumbent)* | 1.2774 | 1.2896 | 52,932,352 | ~4.01 |
| bpe48k | 1.2908 | 1.3001 | 53,014,272 | ~4.17 |
| bpe64k | **1.2739** | 1.3078 | 52,850,432 | ~4.24 |
| bpe48k_nopretok | 1.3310 | — | 53,014,272 | ~4.80 |

The ranking at the top **flipped**: under the shuffled protocol bpe64k is
nominally best (1.2739 vs 1.2774). But the margin is **0.27%** — below the
pre-registered adoption bar (">0.5% bpb at <5% throughput cost", the same
bar ADR 0005 cleared with 2.78% before it was superseded). A single-run
margin under the bar is exactly what the bar exists to filter.

The two protocols also disagree on direction (v6: 32k ahead by 1.4%;
v7: 64k ahead by 0.27%), which is itself the finding: at this training
budget the tokenizer margin is protocol-sensitive and small either way.

## Decision

**bpe32k remains the shipping tokenizer.** The incumbent is not displaced
by a sub-bar margin. Concretely:

- The corpus builder's pinned tokenizer (sha256 `5e8267ac…`) is unchanged —
  **no corpus rebuild**, and the 200M ablation corpus proceeds on bpe32k.
- Nano stays `vocab 32,000 / ffn 3072` = 273,985,024 params; the pilot stays
  `32k / ffn 1952` = 52,932,352.
- The ladder's Muon-LR and shape decisions are unaffected — they move
  0.5-2% bpb; a 0.27% tokenizer margin cannot outrank them.

## Optional pre-registered tie-breaker

If the project ever wants certainty beyond the bar: one more run at a
second seed (e.g. `KISLAP_SEED=7331`, ~10 GPU-h for three candidates).
Until then the bar decides, and it says: no change.

## Consequences

- Costs: none new. The rejected alternative (bpe64k) would have bought
  0.27% bpb with a 32.8M-parameter larger embedding table and a narrower
  FFN — the same capacity argument ADR 0006 made, now measured under a
  clean protocol.
- The P12 lesson is recorded where it hurts: the deciding kernel was the
  last one to carry an order-biased split. The shuffle now lives in
  `collect_corpus` next to the quota logic, and any future kernel that
  takes a split from a stream must cite P12 in its own comment.
