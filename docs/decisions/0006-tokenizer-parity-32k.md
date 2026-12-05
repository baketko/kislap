# 0006 — Tokenizer: the parameter-parity run flips the choice to bpe32k

Status: accepted · Date: 2026-12-01 · Supersedes [0005](0005-tokenizer-and-nano-budget.md)

> **Evidence note (audit track 11, RED-3, 2026-12-05).** The v6 numbers in
> the table below have **no artifact in this repository**. The v6 kernel's
> output was not retained; the three copies of `kislap-tokenizer-loss` in
> `artifacts/` all contain the **v7** re-run
> (`artifacts/kaggle-kislap-tokenizer-loss/output/report.md`, bpe32k 1.2774 /
> bpe48k 1.2908 / bpe64k **1.2739** / nopretok 1.3310). The *decision* in this
> ADR stands — it is also the decision ADR 0007 re-reached on the corrected
> protocol — but the v6 column is quoted here for the record only and is not
> reproducible from anything in the repo. **Cite v7, not v6.**

## Context

ADR 0005 adopted **bpe64k** on the strength of the first bake-off (v4), but
recorded itself as *provisional* and launched the confirmation run that
ADR 0005 §3 specified: **all three vocabularies at the same parameter
budget**, FFN width solved per vocabulary, on a **stratified** validation
split. That run (`kislap-tokenizer-loss` v6) completed on 2026-12-01.

Why the first run could not settle it: it compared tokenizers at a *fixed
architecture*, so bpe64k carried **+16.4M parameters (+31% of the pilot
model)** over bpe32k. A bits/byte win bought with capacity is not a
tokenizer win. The first run's validation split was also English-heavy,
which flatters the vocabulary with the most English merges.

The parity run holds total parameters at ~52.9M and solves FFN width for
each vocabulary — bpe32k gets ffn **1952**, bpe48k **1408**, bpe64k **880**.
Depth, width, heads, RoPE, norms and attention flags are identical across
the three. Only the vocabulary (and the FFN width that pays for it) differs.

## Decision

**Adopt bpe32k.** The pre-registered rule in ADR 0005 was *"default 32k
unless 64k wins by >0.5%"*; at equal parameters, 64k does not win at all.

`kislap-tokenizer-loss` v6, 1000 steps, 700 MB corpus, seed 1337, 16
validation batches, stratified by source:

| tokenizer | val_bpb | bytes/token | params | vs bpe32k |
|---|---:|---:|---:|---:|
| **bpe32k** | **1.2896** | 4.011 | 52,932,352 | — |
| bpe48k | 1.3001 | 4.170 | 52,768,512 | +0.81% |
| bpe64k | 1.3078 | 4.266 | 52,850,432 | **+1.41%** |

The direction is the interesting part: **the ranking is the reverse of the
compression ranking.** bpe64k compresses best (4.27 bytes/token vs 4.01) and
still loses on bits/byte, because the extra merges do not shorten sequences
enough to pay for the weaker body that the bigger embedding table forces.
Per parameter, a 32k vocabulary is the better buy.

The mechanism is visible in the solved shapes: at 512-dim, bpe32k's
embedding table is 16.4M params and its FFN is 1952 wide; bpe64k's is 32.8M
and its FFN is 880 — **55% narrower**. The embedding table is capacity that
only the tokens it contains can use; the FFN is capacity every token uses.

### The shipping shape (re-solved, same total budget)

| | 32k (new) | 64k (superseded) |
|---|---:|---:|
| vocab | 32,000 | 64,000 |
| ffn_hidden | **3072** | 2544 |
| total params | **273,985,024** | 274,312,704 |
| non-embedding params | **241,217,024** | 208,776,704 |

Same ~275M total (−0.12%), **+15.5% compute-bearing parameters**. The pilot
becomes 32k/1952 → **52,932,352 params**, exactly the shape the winning
bake-off candidate trained, so the next pilot run is directly comparable to
the numbers above.

`KislapConfig.nano_64k()` and `KislapConfig.pilot_64k()` keep the superseded
shapes, because the checkpoint at `artifacts/kislap-pilot-train` was trained
with the 64k vocabulary and the data resolver refuses a vocabulary mismatch.

## Consequences

**Wins**

- +15.5% non-embedding parameters at the same total: more FFN per parameter.
- Smaller embedding table → smaller checkpoint (the tied embedding is
  ~65.5 MB smaller in fp32), faster `lm_head` at long context, cheaper
  fine-tuning of the output distribution.
- Filipino is *not* penalised: the stratified split weighted Filipino
  sources, and 32k still wins.

**Costs**

- The tokenizer artifacts and tokenized shards used by the 64k pilot are not
  reusable for the shipping model; `pilot_data` now defaults to `bpe32k.json`
  and the next data-prep run must be re-tokenized.
- 4.01 bytes/token means ~2.5% longer sequences than 64k for the same text;
  at 64k context that is a real (if small) KV-cache and prefill cost.
- The 32k vocabulary has less headroom for code identifiers and rare
  Filipino morphology; the pilot's per-group bpb (report.json) is the place
  to watch for a Filipino regression, and it did not show one.

**Reversal cost:** one constant (`vocab_size`) plus a re-solved
`ffn_hidden`; the tokenizer file is a build artifact, not a code dependency.

## Evidence

- `artifacts/kislap-tokenizer-loss/output/report.json` — per-candidate bpb,
  params, per-group val tokens.
- `artifacts/kislap-tokenizer-loss/output/cfg_bpe{32,48,64}k.json` — the
  solved shapes (proves only vocab/FFN differ).
- `tests/test_config.py::test_the_32k_choice_spends_the_budget_on_compute` —
  asserts the total is within 0.15% and non-embedding params are higher.
- `tests/test_config.py::test_the_superseded_64k_shape_is_still_reproducible`.
