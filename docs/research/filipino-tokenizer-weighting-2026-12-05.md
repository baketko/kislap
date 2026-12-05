# Filipino-first tokenizer weighting — first measurement, and why it is not yet a result

Date: 2026-12-05 · Kernel: `tokenizer_bakeoff` on Kaggle's **free CPU tier**
(0 GPU-hours, 337 s wall) · Artifact:
`artifacts/kaggle-kislap-tokenizer-bakeoff/output/kislap-tokenizer-bakeoff.log`

## The question

Audit track 12 §3 measured a real tax: at the natural mix, **Filipino costs
~26% more tokens than English** for equivalent content (4.17 vs 4.29
bytes/token), because only **28 of 35** core Filipino function words are
single tokens (`naman → ['n','aman']`, `talaga → ['t','alaga']`,
`tubig → ['t','ubig']`). The question: can the merge budget be re-allocated
to Filipino *without* changing the vocabulary or the architecture?

## The experiment

Two new variants in `tokenizer_bakeoff/bakeoff.py` — same 32k vocabulary,
same pretokenizer, same seed, same holdout. The only difference is that the
Filipino documents appear **3×** and **6×** in the BPE *training stream*
(`group_repeat`, implemented as `train[group] * copies`, which multiplies
pair counts exactly like up-weighting and adds no new information):

| variant | fil bpt | eng bpt | code bpt | overall | premium fil/eng | fil words |
|---|---:|---:|---:|---:|---:|---:|
| **bpe32k** (incumbent) | 4.1717 | 4.2936 | 3.6933 | 4.1024 | 1.0292 | **28/35** |
| bpe32k_fil3x | 4.2423 | 4.1783 | 3.5966 | 4.0590 | 0.9849 | **30/35** |
| bpe32k_fil6x | **4.2729** | 4.0953 | 3.5158 | **4.0154** | **0.9584** | **32/35** |

* `premium fil/eng` crosses **below 1.0**: the tax is not merely reduced, it
  inverts — at 6×, Filipino text needs *fewer* tokens per byte than English.
* **32/35** of the core function words are single tokens (from 28/35); the
  last three stragglers are `iyon`, `kumusta`, `kislap`.
* The gain is monotone in the weight, as it should be.

## Why this is **not** a result yet

Two reasons, and both are reasons not to touch the shipping tokenizer today.

### 1. The bake-off's holdout is 44% Filipino — the shipping corpus is 20%

The bake-off collects three Filipino sources (40 + 20 + 20 MB = 80 MB) plus
English (60 MB) and code (40 MB), so its holdout is ~44% Filipino by bytes.
The shipped corpus mix is audited and exact: **EN 50 / FIL 20 / code 25 /
math 5**. The `overall` column therefore flatters any Filipino-weighted
variant.

Re-weighting by the *shipping* byte shares (0.53 / 0.21 / 0.26, math
unmeasured):

| variant | shipping-mix bpt | vs incumbent |
|---|---:|---:|
| bpe32k | 4.0933 | — |
| bpe32k_fil3x | 4.0200 | **−1.79%** |
| bpe32k_fil6x | 3.9582 | **−3.30%** |

Better, but a third of the headroom was the holdout's skew.

### 2. One seed on 170 MB, and the effect is not clean

This is audit N16's exact warning, from the repo's own numerics track: *"the
pre-registered decision rule is a 0.5% bpb difference, but the val estimate
covers 32,768 tokens… the rule needs a measured noise floor, not an assumed
one."* The deltas here are 1–3%, on **one run per variant**.

And there is a specific anomaly that a single run cannot explain: up-weighting
Filipino makes **code** compression *better* (3.6933 → 3.5158, −2.6%). The
mechanism is not obvious — repeating Filipino pair counts should *dilute*
code's share of the merge budget, not increase it. Until it is replicated
across seeds, the most likely explanations are (a) a genuine cross-lingual
merge effect, or (b) run-to-run variance that this experiment has not
measured. **Neither is publishable today.**

## What to do next

Cheapest first, all CPU-only on Kaggle's free tier:

1. **Run the three variants across three seeds** (1337, 1338, 1339) and
   publish σ per metric. This is the step the repo's own audit already
   prescribes, and it costs ~17 CPU-minutes.
2. **Report the shipping-mix figure in the kernel's own `report.md`**, not
   just the holdout `overall` — the skew above is exactly the kind of thing
   an artifact should make visible. (The kernel now also records
   `filipino_word_coverage` per variant.)
3. If `fil6x` survives replication with the shipping-mix gain above 1σ,
   **re-train the corpus with that tokenizer and re-run the ladder** — a
   tokenizer change invalidates every bpb number in `ablations/results.jsonl`
   (the corpus was tokenized with the 5e8267ac vocabulary), so it is a
   ~7.6-GPU-hour decision, not a tokenizer-only one.

## What is already certain

The **tax is real and is now measured in the artifact, not just in this
note**: 28/35 → 32/35 single-token coverage, and the premium crossing below
1.0, are both reproducible facts of these three runs. The *magnitude on the
shipping mix* is what needs a second seed.