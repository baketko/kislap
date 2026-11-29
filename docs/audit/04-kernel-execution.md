# Track 4 — Kernel execution audit

Scope: the six Kaggle kernels, the push/poll/download loop, and — the point
of this track — **what the pipeline actually proves when it runs**, versus
what the project has been claiming it proves.

Method: every kernel was read in full; every kernel that was pushed was
watched to a terminal state and its artifacts downloaded; the mount layout
was verified against what the runner actually resolves. Findings that a
kernel run *cannot* see are stated as limitations, not as passes.

---

## 1. What has actually executed on real hardware

| Kernel | Version | Status | Proved | Did **not** prove |
|---|---|---|---|---|
| `smoke` | several | complete | the push→poll→fetch loop works end to end | anything about the model |
| `selftest` | 19 checks | complete | 19 model/optimizer/AMP invariants on Tesla T4 (torch 2.11.0+cu130) | that the training *loop* runs — the selftest never calls `pretrain.train()` |
| `tokenizer_bakeoff` | complete | complete | tokenizer variants can be trained and compared | anything with a training set (it is a compression benchmark) |
| `tokenizer_loss` | v4 | complete | **the first real training evidence**: 3 candidates × 1000 steps, val_bpb produced, checkpoints written | the Nano path, the data mix, and the fairness of the comparison (see N8/N9 in `02-numerics.md`) |
| `tokenizer_loss` | v6 | running | parameter-parity comparison at equal budget, stratified validation | — |
| `pilot_data` | v2 | **cancelAcknowledged** | the data pipeline works: 24.9M uint16 tokens, a 4M-token held-out val split, per-source counts published | a 1B-token corpus; and the run was **cancelled before it could finish** — the shards it did write survived |
| `pilot_train` | v1 | running | the first end-to-end training on real data | — |
| `bench` | never run | — | — | every capability claim (the protocol is frozen; the runner is written) |

**The headline gap this track found:** until 2026-11-29, **no kernel had ever
executed `pretrain.train()` on real data**. Every "the training works" claim
in the project rested on (a) the stdlib oracle, (b) the `selftest` kernel,
which exercises the model and the optimizers but *not* the loop, and (c) the
tokenizer bake-off, which is a different training path. A training loop can
be broken in ways none of those catch — a resume that overwrites another
variant's checkpoint, a val loader pointed at the wrong directory, a
`bytes_per_token` constant that silently makes bpb meaningless.

---

## 2. Findings

| ID | Severity | Area | Finding | Status |
|---|---|---|---|---|
| K1 | **high** | data pipeline | A dataset that failed to stream was logged and **skipped**; the corpus silently lost a language and the kernel still reported success. For a Filipino-first model, "the Filipino source quietly vanished" is the worst possible failure mode | **FIXED** — a source that cannot be loaded, or that underdelivers its quota, now fails the kernel |
| K2 | **high** | experiment | The bake-off compared vocabularies at a **fixed architecture**, so bpe64k carried +16.4M parameters (+31%) over bpe32k at pilot scale — capacity, not tokenization | **FIXED (confirmation in flight)** — `pilot_config_for_vocab()` solves the FFN per vocabulary onto one budget; the v6 run is parameter-parity |
| K3 | **high** | experiment | The bake-off's validation slice was the **first 4M tokens of a corpus whose first group is English** — the tokenizer was measured on the easiest language only | **FIXED** — the split is now stratified per group, mirroring the training mix |
| K4 | med | robustness | The bake-off wrote `report.json` only after the **last** candidate and had no per-candidate `try/except`: one crash destroyed every candidate's result | **FIXED** — the report is written after each candidate; a failing candidate is recorded and the run continues |
| K5 | med | bookkeeping | The bake-off kept only the last `val_bpb`, without the step it came from — a run that died at step 750 would have published a 750-step number as final | **FIXED** — `val_step` is recorded with every bpb |
| K6 | med | data | The bake-off's token stream had **no EOS**: documents were concatenated seamlessly, which is a corpus the shipping pipeline never produces | **FIXED** — EOS is appended per document, matching `pilot_data` |
| K7 | med | harness | `pilot_train.find_shards()` picked "the directory with the most bytes", which is **ambiguous** when an attached output contains several same-sized tokenized corpora (one per tokenizer) — the choice fell to dict ordering | **FIXED** — `KISLAP_DATA_DIR` overrides; selection is deterministic (prefers a dir with a `val/` sibling, never a `val` dir itself, ties broken by name) |
| K8 | med | harness | The validation directory was resolved as `dirname(data_dir)/val` first, then `data_dir/val` — but `pilot_data` writes it **inside** the data dir and `tokenizer_loss` writes it **inside** the per-tokenizer dir. The order was backwards for one of the two | **FIXED** — inside-first, sibling-second, with the layout documented |
| K9 | low | harness | `pilot_train` hard-coded `--val-batches 4`, so every run's validation estimate had the same small resolution regardless of the decision being made | **FIXED (bake-off)** — `KISLAP_VAL_BATCHES`, default 16 in the bake-off |
| K10 | low | numerics | A non-finite loss was logged and the run continued; the GradScaler would skip the step, but hours of quota could be spent producing NaNs | **OPEN** — abort on a non-finite loss |
| K11 | low | observability | `tok_per_s` was computed from lifetime tokens, so throughput after a resume was wrong | **FIXED** — per-run baseline |
| K12 | low | cost | The chunked loss sizes chunks by bytes of fp32 logits (32 MB) → **174 tokens per chunk** at a 48k vocab: 376 tiny matmuls per 65k-token sequence. The loss path is launch-bound | **FIXED (lever)** — `--logit-budget`; the default stays conservative, the confirmed runs use a larger one |

---

## 3. What a kernel run does *not* prove (the blind spots)

This is the part that matters for how the project talks about itself.

1. **A kernel passing is not a claim about quality.** The selftest proves the
   model computes a specific function. It says nothing about whether the
   model is good.
2. **The selftest does not run the training loop.** It builds the model,
   runs forward/backward, and steps the optimizers by hand. A loop bug
   (wrong val dir, wrong `bytes_per_token`, a resume that clobbers a
   checkpoint) is invisible to it. The 300-step `pilot_train` run exists to
   close that gap.
3. **The bench protocol is frozen but never executed.** No capability number
   exists yet, and the runner has never seen a real checkpoint.
4. **A 1000-step pilot cannot resolve a 0.5% bpb margin by itself.** The
   comparison is paired on text (same windows, re-seeded), which cancels the
   sampling variance — but the run-to-run variance (init, data order) is
   unmeasured. A σ estimate is still owed.
5. **One T4 is one T4.** All timings (11.3k tok/s at the pilot scale) are
   T4-specific and must not be quoted as general throughput.
6. **The `cancelAcknowledged` state is not a failure state.** Kaggle cancelled
   the pilot-data run at the end; the output it had already written survived
   and was usable. "Cancelled" must be checked against the file listing
   before concluding that a run produced nothing — and before concluding that
   it produced everything.

---

## 4. The kernel contract (what every kernel must satisfy)

| Requirement | Where it is enforced |
|---|---|
| Exactly one `.py` per kernel directory | `scripts/kaggle_run.py:72` |
| Stdlib-only outside `kislap/train/` | `AGENTS.md` golden rule + `scripts/check.sh` |
| No third-party import reachable from a local test | guarded imports in `kislap/train/*.py` |
| No secret in the pushed source | `kislap/train/secrets.py` (A22) |
| A failing source fails the kernel | K1 |
| The artifact is written incrementally | K4 |
| The artifact states what it proves | `report.md` / `selftest.md` / `bench.md` |
| Every claim has a step/seed/hash in the artifact | K5, bench schema |

---

## 5. Recommendations

1. **Make `pilot_train` the M2 gate**, not the selftest: M2 is not done until
   a 1k-step run has produced a val curve and a resumable checkpoint.
2. **Publish a per-kernel `report.md`** (the bake-off and the bench do; the
   selftest does) — one artifact per run, stating inputs, seeds, and the
   decision it supports.
3. **Add a `--dry-run` mode** to the runner that resolves the mount layout and
   prints the resolved data/val directories *without* spending GPU time. Most
   harness bugs (K7, K8) are mount-layout bugs, and they are all detectable
   for free.
4. **Measure σ once** (same candidate, two seeds) and publish it next to
   every future bpb delta. It is ~1.6 GPU-h and it converts "0.5% better"
   from an assertion into a measurement.
5. **Abort on a non-finite loss** (K10) before the Nano pretrain.
