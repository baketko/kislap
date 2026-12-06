# Free-tier compute: what is actually free in December 2026, and what it buys

**Status:** research note, 2026-12-06. Every number below is either quoted
from the provider's own page or measured in this repo; nothing here is an
estimate of what a tier "probably" gives.

**The constraint this note answers:** zero budget. Not "cheap GPU", not "a few
dollars an hour" — nothing. So the only compute that counts is compute someone
else gives away, and the plan has to be built out of that or not built.

---

## 1. The measured anchor

Everything below is compared against the one throughput number this repo has
actually measured on free hardware:

| Property | Value | Where |
|---|---|---|
| Model | pilot, 52,932,352 params | `kislap/config.py::pilot` |
| Hardware | 1× Tesla T4 (Kaggle) | `artifacts/kaggle-pilot-train` |
| Throughput | **8,040 tok/s** (≈2.56 TFLOPS) | measured, 3,052 steps |
| Artifact | 200,015,872 tokens, seq 1024, val_bpb 1.3512 | `docs/model-card-pilot-200m.md` |

Because a transformer step costs ≈6·N·T FLOPs, tok/s scales as 1/N on the
same hardware. That gives the whole planning table without renting anything:

| Model | tok/s on 1×T4 | tok/s on 2×T4 (DDP ≈1.7×) |
|---|---:|---:|
| 53M | 8,040 | ~13,700 |
| 275M | 1,553 | ~2,640 |
| 459M | 928 | ~1,580 |
| 596M | 714 | ~1,215 |

## 2. The quota correction that changes the plan

Kaggle staff, on the product-feedback board: *"1 hour of runtime in the 2xT4
setup only consumes 1 hour of your GPU quota, even though you had access to
two GPUs."* So the weekly allowance is **30 wall-hours with two T4s**, not 15.
Assuming 85% duty cycle:

| Run | Tokens | Wall-weeks at 30 h/week |
|---|---:|---:|
| 53M | 1.0 B | **0.7** |
| 53M | 4.0 B | **2.7** |
| 275M | 5.5 B | **19** |
| 459M | 9.2 B | **54** |

This is the decisive table. At the free tier the 53M model is **7× more
token-efficient per week** than the 275M one, and the pilot is at 0.19×
Chinchilla (3.8 tokens/param, not 20), so the cheapest available improvement
is *more tokens on the model that already exists*, not a bigger model. 275M
and above are parked: they are gated on budget, not on ideas.

## 3. What is free, and what it is actually for

| # | Offer | Free allowance | Real use here |
|---|---|---|---|
| 1 | **Kaggle GPU** (T4×2 since 2026-09-15) | ~30 h/week, 12 h/run | the training pool; the anchor above |
| 2 | **Kaggle TPU v5e-8** | ~20 h/week, 9 h/run — **separate pool** | untested; `make tpu-probe` decides |
| 3 | **Kaggle CPU** | 12 h/session, no quota | corpus build (`make tokenize`) |
| 4 | **GitHub Actions** (public repo) | unlimited minutes, 4 vCPU/16 GB, 20 concurrent | parallel corpus build (`.github/workflows/tokenize.yml`) |
| 5 | **Modal Starter** | $30/month, recurring | not adopted: needs a card, and the corpus build fits in 1–4 |
| 6 | **Lightning AI** | 5 credits without a card (≈9 T4-h); 30 with one | not adopted for the same reason |
| 7 | **Z.AI** free models | GLM-4.7-Flash / GLM-4.5-Flash, free in and out | teacher for SFT traces (same family as ADR 0009) |
| 8 | **Gemini API** free tier | rate-limited | second teacher; **prompts are used to improve Google products** |
| 9 | **GroqCloud** free plan | 30 RPM, 1,000 RPD, ~200k tok/day | evals, not bulk generation |
| 10 | **NVIDIA NIM** (Developer Program) | free for members, prototyping | unblocks the NIM account issue; not a production path |

**Dead, do not plan around:** SageMaker Studio Lab (closed to new users
2026-07-30), GitHub Models (retired), Mistral free API (retired 2026-12-04),
Cerebras free tier (card required).

**Two facts that are easy to get wrong:**

* A T4 is **sm_75 — no native bf16**. `pretrain.py --bf16` already refuses
  that GPU and falls back to fp16 AMP + GradScaler. A TPU is bf16-native, so
  the TPU path would also be *numerically* closer to the intended run.
* Kaggle's TPU pool needs **identity verification (Persona)**, not only a
  phone number. If that fails, the TPU option is closed regardless of quota.

## 4. The two gates

### Gate M1 — is XLA worth a port? (`make tpu-probe`)

Runs the real `KislapTorch` + Muon + AdamW at the pilot shape on TPU v5e-8
and prints single-chip tokens/second. The threshold was written into the
kernel **before** the number was known:

| single-chip tok/s | projected 8-chip (×8×0.85) | Verdict |
|---|---:|---|
| ≥ 40k | ≥ 270k | port; 275M @ 5.5B is under a week |
| 15k–40k | 100k–270k | only if 275M is the real target |
| < 15k | < 100k | drop it; stay on GPU |

Three honest risks: `torch_xla` is maintained (torch 2.8 stable) but an RFC
points at "native PyTorch on TPU"; Muon is many small batched matmuls, which
is exactly the shape XLA handles worst; and FlexAttention does not exist on
XLA, so only `sdpa` and `chunked` are measured.

### Gate M2 — the corpus build is sliced by source, not by byte range

`KISLAP_JOB_INDEX` / `KISLAP_JOB_COUNT` (implemented in
`kislap/data/corpus.py::slice_mix`) split the build round-robin over `MIX`:
job `j` of `n` owns `MIX[j::n]`.

Why not byte ranges — the obvious alternative — is a download question, not a
taste question: a sequential stream must be downloaded to be skipped, so `n`
byte-range jobs over-read the corpus `(n-1)/2` times. At `n=20` that is 9.5×
the bytes for the same tokens. Source slicing over-reads **zero** times and is
exactly disjoint, so no document is tokenized twice or silently dropped.

The cost of source slicing is that each slice's shards hold one source. That
is safe here because `ShardLoader._one()` draws a **uniformly random shard**
per training window: a batch sees the shard-count mix, which is the token mix.
The audit's "shard order" risk is about a *sequential* reader, which this
loader never is.

**Verified 2026-12-06.** Smoke run
[47654673103](https://github.com/baketko/kislap/actions/runs/47654673103)
built 2,012,655 train tokens and 4,985,020 val tokens across all seven
slices and uploaded every slice with a manifest: the seven
`slices/j*/manifest.json` files agree on `tokenizer_sha256` (`5e8267ac007f…`)
and sum to the global target. The dispatch, not the unit tests, found the
three defects that mattered: the runner's `out/` directory did not exist;
the LFS batch addressed `/<repo>.git`, so a dataset the token owned answered
404 "Repository not found"; and seven jobs committing into one repo collide
on 409 ("another commit in progress") and 412 ("branch was updated"), which
is only survivable by retrying with jitter and re-reading the parent instead
of replaying the body. Each is now pinned by a test.

Throughput measured in that run is **~240k tokens/s per job** (4 vCPU), so
the 2B-token English slice — the largest of the seven — needs about 2.3 h,
well inside the 350-minute job cap. The 4B build was then dispatched as
[47654957270](https://github.com/baketko/kislap/actions/runs/47654957270).

**The 4B run failed on a quota nobody had counted: commits.** All seven
slices were built; every one died in `upload slice` with HTTP 429, "You have
exceeded the rate limit for repository commit creation (128 per hour)". The
uploader committed each file separately — seven train shards, the val shards,
`meta.json` and `manifest.json` — so one slice cost ~9 commits and the run
~63, on top of what the smoke runs had already spent that hour. The limit is
on *commit creation*, not bytes or files, so the fix is not a smaller corpus:
`HfHub.upload_paths` now preuploads the whole slice, streams the LFS objects,
and sends **one** NDJSON commit for all of them. That is seven commits per
run, and it makes the slice atomic — the manifest is the commit's last
operation, so it exists exactly when its payload does. `scripts/upload_shards.py`
uses it; a test pins that a slice is one commit.

The trainer side is also no longer a manual step. `kislap/train/hf_corpus.py`
discovers the slices from the Hub tree API, downloads each file, re-hashes it
against the slice manifest and refuses a mismatch, then flattens
`slices/jN/train*` into `dest/` and `slices/jN/val*` into `dest/val/` so
`ShardLoader` — which draws from one directory — sees the whole corpus. It is
wired into `pilot_train` behind `KISLAP_CORPUS_REPO` and skips files that are
already present and verified, so a restarted Kaggle session does not re-fetch
8 GB. Verified against the real private dataset on 2026-12-06: `list_slices`
returned the seven directories and `fetch_slice("j0")` downloaded and verified
7 files (1,000,191 train / 2,495,220 val tokens, `tokenizer_sha256`
`5e8267ac007f…`) — the path a Kaggle trainer will take.

#### Aftermath: five runner deaths on one slice, and what they were

The English slice (`fineweb-edu`/`sample-100BT`, 2 B tokens) died five times in
a row with `##[error]The runner has received a shutdown signal` and no line
about memory. The run conclusion was `failure`, not `cancelled`, so it was not
a cancellation; slice 3 runs the same workflow code and finished in 92 s, so it
was not the workflow. The pattern was a constant: **~85 s after the job
started, every time.**

Guessing was the expensive part. `prepare.py::resources()` now records
`rss_mb`, `disk_free_mb` and `arrow_mb` (`pyarrow.total_allocated_bytes()`) on
every progress event, and one 85-second run
([47685328168](https://github.com/baketko/kislap/actions/runs/47685328168))
answered it:

| after | train tokens | RSS | Arrow pool |
|---|---|---|---|
| 0 batches | 0 | 4.4 GB | 1.8 GB |
| 1 | 1.17 M | 9.8 GB | 3.9 GB |
| 2 | 3.01 M | 14.1 GB | 6.1 GB |
| 5 | 8.53 M | 14.7 GB | 6.7 GB |

The hosted runner has 16 GB. Nothing in the kernel allocates that: `buf` is
`array("H")` and caps at 200 MB per shard. **The streaming shuffle is a file
cache in disguise.** To yield one row it pulls `buffer_size` rows ahead through
the parquet reader, and one `fineweb-edu` parquet file is 2 GB compressed /
~8 GB decoded — so `ds.shuffle(buffer_size=10000)` holds several whole decoded
files resident with `datasets>=3`. Slice 3 never hit it because its shards
finish before the buffer fills.

The fix is a workflow input: `shuffle_buffer: 0` (`KISLAP_SHUFFLE_BUFFER`)
skips the buffer shuffle for sources with 2 GB parquet files and logs
`shuffle_disabled`. The same slice then held a flat **4.4 GB RSS** and built
2 B tokens in **24 minutes** — 1.39 M tokens/s, not the 240 k/s the smoke run
suggested (that number was per-job startup on a 2 M-token build). The trainer's
window shuffle still mixes the slice.

Then a second failure, visible only because the first was fixed: the kernel
printed `{"event": "done", …}` at 18:50:47 and the step exited **134**
(SIGABRT) 42 s later, inside `datasets`/pyarrow teardown. The slice was
complete and the upload step never ran. The step now treats the kernel's own
`done` event as the success contract — `python … | tee out/prepare.log`, then
`grep -q '"event": "done"'` — and a run that does not reach `done` fails with
its real status. A library's finaliser cannot discard a 24-minute build.

**The 4 B corpus is complete** ([47689547696](https://github.com/baketko/kislap/actions/runs/47689547696),
19:08→19:45 UTC): seven slices, **4,000,028,806 train** and **4,989,004 val**
tokens (44 shards, ~8.0 GB of uint16), every manifest carrying the same
`tokenizer_sha256` `5e8267ac007f…`, `job_count=7`, and quotas summed to the
dispatch's `total_tokens=4000000000`. `scripts/verify_corpus.py` is the gate:
it cross-checks the manifests (job coverage, tokenizer, vocab, per-file
arithmetic, total against target) in seconds, before a session spends GPU on a
mixture nobody chose.

Measured tokenize throughput at 4 B scale, per slice job (4 vCPU): English
**1.39 M** tok/s, code **1.35 M** tok/s, Filipino **865 k** tok/s. The whole
corpus is ~1 h of runner wall-clock — cheap enough that the lesson to keep is
the *instrumentation*, not the retry.



## 5. Sessions are 12 hours; the run is not

Every number above assumes a GPU that stays up. Kaggle's does not: a session
is a hard 12-hour box, and the 4 B-token pilot is ~69 GPU-hours on 2×T4
(§1), so it is **necessarily** six or seven sessions. Until 2026-12-06 the
pipeline had no answer to that: `pretrain.py` resumes from
`/kaggle/working/run/latest.pt`, and `/kaggle/working` dies with the session.
Every session would have started at step 0 and the run could never finish.

`kislap/train/ckpt_hub.py` closes it, and it is deliberately the smallest
thing that can:

* **restore before training** — download `latest.pt` and its sidecar
  `latest.json` into the run directory. The trainer already resumes when that
  file exists, so nothing inside `pretrain.py` had to learn about the Hub.
* **publish after training** — one commit with the checkpoint and then the
  sidecar. The sidecar carries the step, the token count and the sha256; the
  download refuses a file that does not match it.
* **stop early on purpose** — `pretrain.py --max-minutes N` stops after the
  wall-clock budget, saves, and exits 0, so the kernel uploads the
  checkpoint *before* the platform kills it. `KISLAP_MAX_MINUTES=660` (11 h)
  leaves an hour of headroom. The step budget (`--steps`) stays the total, so
  the WSD schedule is identical across sessions and the plan finishes.
* **fail loudly** — "no checkpoint" is a first session, not an error; a
  download that breaks, a sidecar without a digest, or a digest mismatch is
  fatal. Quietly starting from scratch after a failed restore would spend the
  GPU budget twice, which is the one mistake a free tier cannot afford.

The arithmetic: 8 × 8 × 1024 = 65,536 tokens/step, so 4 B tokens is 61,035
steps; at the measured 16k tok/s (two T4s) a step is ~4 s, and 61,035 steps
is ~69 h — the §1 estimate, now reachable in seven 11-hour sessions.

Storage is the one cost this adds. The checkpoint is the 52.9M-parameter
model (212 MB in fp32) plus optimizer state, so a version is a few hundred
megabytes; one per session is single-digit gigabytes after two weeks, which a
free private repo holds. It grows linearly with sessions, so it is a budget
to watch, not a solved problem.

## 6. What this does not solve

* **The teacher is the real bottleneck for SFT, not the GPU.** A 53M model
  absorbs 2–5M tokens of SFT data; more is wasted capacity. Free Z.AI + Gemini
  + Groq can produce that in one to two weeks, and the cheapest teacher is the
  repo's own verifier (`trace_factory.py` + sandbox): generate, execute, throw
  away what fails, repair. That is RLVR-shaped data at zero marginal cost.
* **A free tier cannot make a 600M model.** At 77M tokens/week (596M @ 2×T4)
  a 12B-token run is 2.4 years. The 600M target is a *budget* target, and
  nothing in this note changes that.
