# 0010 — `<plan>` / `<patch>` stay out of the shipped vocabulary

Status: accepted · Date: 2026-12-06 · Extends [0006](0006-tokenizer-parity-32k.md), [0007](0007-tokenizer-reconfirmation-bpe32k-upheld.md)

## Context

Audit 14 found a **desync**: `kislap/config.py` declared four special
tokens that the shipped tokenizer does not have.

| where | what it says |
|---|---|
| `kislap/config.py` | `SPECIAL_TOKENS` had 19 entries — the 15 baked ones plus `<|plan|>`, `</|plan|>`, `<|patch|>`, `</|patch|>` |
| the shipped artifact | `bpe32k.json`, sha256 `5e8267ac…`, carries **15** added tokens (ids 0–14), ending at `<|memory|>` |
| `kislap/train/kernels/tokenizer_bakeoff/bakeoff.py` | carried its **own** copy of the list — 15 entries — so re-baking produced a *different* artifact than the config claimed |

Two separate defects were hiding in one place:

1. **`<|memory|>` was missing from the config** even though it *is* in the
   published tokenizer — so the code and the artifact disagreed about the
   vocabulary that every checkpoint was trained against.
2. **The four plan/patch markers were in the config but not in the
   vocabulary** — so a reader could believe they were tokens the model can
   emit in one piece, when in fact they are ordinary text to the tokenizer.

Either way the dict was not the source of truth for anything.

The two defects need opposite fixes, and that is the whole point of this
ADR:

* the memory marker must go **into** the config, because the artifact is
  right and the code was missing it;
* the plan/patch markers must come **out** of the config's vocabulary
  dict, because the artifact is right and the code was claiming more than
  it had.

## The decision

1. `kislap/config.py` gets `SPECIAL_TOKENS` = **exactly the 15 tokens of
   the shipped artifact**, in id order. The tokenizer bake-off kernel
   imports that dict instead of keeping a second copy, so re-baking
   reproduces the published artifact instead of drifting from it.
2. `kislap/config.py` gets a separate `DIALECT_MARKERS` dict for the four
   plan/patch markers. They are **harness-level markers, not vocabulary
   ids**: the harness parses them, the tokenizer treats them as text.
3. `kislap/config.py` gets `TOKENIZER_SHA256`, and the pilot-data kernel
   imports it instead of repeating the literal, so the pin lives in one
   place next to the token list it describes.
4. **The vocabulary is not bumped now.** Four more ids change the
   embedding table (`vocab_size` 32 000 → 32 004), which invalidates
   *every* checkpoint trained against the current vocabulary — including
   the 200M-token pilot that is the baseline every later measurement is
   compared to — and would require re-baking the tokenizer, re-running the
   HF parity check, and re-publishing the artifact to the Hub.

## Why "just add them" is wrong right now

A vocabulary bump is not a four-line change; it is a **new baseline**:

* `pilot_base`, `pilot_v2`, `pilot-wide-32k-1000` and the in-flight
  200M run all carry a 32 000-row embedding matrix. A checkpoint trained
  against a 32 004-row vocabulary cannot be loaded by a 32 000-row model —
  and the failure mode is a *silent* truncation or a shape error at load
  time, not a graceful fallback.
* The 200M run is the pre-registered baseline for the scaling prediction
  (bpb ≈ 1.23). Re-running it because the tokenizer changed would cost
  GPU hours for a bookkeeping reason.
* The data kernel pins the artifact sha256 (`5e8267ac…`) and fails on a
  mismatch, precisely so a vocabulary change cannot pass unnoticed.

So the bump is deferred, not rejected. It becomes its own ADR when it is
worth the re-baseline — and the trigger is explicit: **after** the 200M
baseline is recorded, bake the four markers in, re-run the parity kernel,
publish a new sha, and retrain. Until then `<plan>`/`<patch>` are text.

## What this ADR does **not** do

* It does not remove the plan/patch *idea*. The markers stay pinned in
  code (`DIALECT_MARKERS`) so the intent is visible and reviewable.
* It does not claim the model can emit `<|plan|>` as one token. It cannot,
  and the code now says so where a reader would look.
* It does not touch ADR 0006/0007: **bpe32k with 15 added tokens remains
  the shipped vocabulary.**

## Verification performed

* `tests/test_config.py` pins the 15-token list, its order, the presence
  of `<|memory|>`, the disjointness of `DIALECT_MARKERS`, and the
  equality of `config.TOKENIZER_SHA256` with the parity fixture's sha256.
* `tests/test_tokenizer.py`'s HF-parity class (skipped on the phone —
  the artifact is not in the repo) compares the local loader against the
  same sha, so a future vocabulary change shows up as a *stale fixture*
  skip, loudly, instead of a silent mismatch.
* The bake-off kernel's fallback list equals `SPECIAL_TOKENS`, so a
  standalone kernel run and a bundled one bake the same thing.
