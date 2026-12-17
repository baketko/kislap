# Deep audit — 2026-11-15, extended 2026-11-29 and 2026-12-01, extended 2026-12-01

Scope: **every module, kernel, script and test in this repo**, cross-checked against
primary documentation (PyTorch / tokenizers / datasets via Context7, Kaggle SDK and
Hugging Face client via DeepWiki) and executed on real hardware (Kaggle T4).

This file records what was verified, what was broken, and what remains open. It is
the evidence behind "all green" — not a claim of perfection.

## ⚠️ Two bits/byte scales are in circulation — never compare them

Every `bpb` in this repo is `loss / ln(2) / bytes_per_token`. **The divisor is
per-run, so two bpb numbers are only comparable inside one protocol**
(audit track 11, YELLOW-2):

| where | corpus | bytes/token | example bpb |
|---|---|---:|---:|
| ablation ladder (`ablations/results.jsonl`, pilot runs) | the 200M-token shipping corpus | **3.5833** | 1.4910 (`pilot_v2` @ 1000 steps) |
| tokenizer bake-off (`artifacts/*/tokenizer-loss/output/report.md`) | its own 700 MB corpus | **3.9798** | 1.2774 (bpe32k) |

Both are internally consistent — `loss/ln2/bytes_per_token` checks out to 4
decimals in each — and both are honest *within* their protocol. **The 1.49
and the 1.28 are not the same measurement and must never appear in one
table.** When quoting a bpb, name the corpus with it.

> **2026-12-05 update (current).** The authoritative round is
> **[`audit/11-deep-audit-2026-12-05.md`](audit/11-deep-audit-2026-12-05.md)**:
> it supersedes `10`, `09` and `08` where they disagree, re-derives the
> requirement ledger independently (**5 implemented · 8 partial · 0 absent**),
> adds a full OWASP Top 10 sweep, an honest capability statement for the
> model itself, and the external-verification log. The model itself is then
> audited at the bottom in
> **[`audit/12-model-deep-dive-2026-12-05.md`](audit/12-model-deep-dive-2026-12-05.md)**
> (executed probes, not reading: the architecture is correct to 2e-16, the
> receptive field is `n_local × window` and not `window`, the tokenizer
> charges Filipino speakers **26% more tokens** than English, and the WSD
> schedule's endpoint was never reached — fixed, with a regression test).
> Gate on this tree: **998 stdlib tests green**, CPU selftest **30/30 executed
> + 1 skipped (D5, no CUDA)**, T4 selftest **31/31 executed** including D5 at
> 32k and J2–J7, and a long-context probe artifact of 42 cells.
>
> **2026-12-05 (earlier round).**
> [`audit/10-deep-audit-2026-12-05.md`](audit/10-deep-audit-2026-12-05.md):
> it supersedes `08` and `09` where they disagree, corrects the long-context
> probe (its retrieval metric was measuring a teacher-forced leak) and the 1M
> attention math (a 500–1000× error), and carries the requirement ledger:
> **5 implemented · 8 partial · 0 absent**.
>
> **2026-12-04.** [`audit/08-project-audit-2026-12-04.md`](audit/08-project-audit-2026-12-04.md):
> 14 findings, 5 fixed in the same round — a token-accounting bug, a missing
> route to the long-context backend, two bench scoring bugs,
> non-deterministic checkpoint selection, and a runner that exited 0 after a
> failed kernel. Its 24/24 hardware gate was the state before J2–J7 existed.

> **2026-11-29 update.** A second, deeper audit ran in six tracks (spec, security,
> numerics, protocols, kernel execution, design, bench). The per-track reports are
> in **[`docs/audit/`](audit/)** — start at
> [`audit/02-numerics.md`](audit/02-numerics.md) and
> [`audit/06-bench.md`](audit/06-bench.md). Findings A22–A31 below are from that
> round; the fix list, the parameter-parity rule and the experiment-design warnings
> live there. The tokenizer decision changed as a result (ADR 0005), and the
> blueprint is now 64k vocab / 274,312,704 params. The full operating loop and the
> 0% → 100% phase map live in [`docs/MASTER_LOOP.md`](MASTER_LOOP.md).

## Method

1. **Static**: `python3 -m compileall` + `pyflakes` over `kislap/ tests/ scripts/`
   (now part of `scripts/check.sh`).
2. **Unit**: 133 stdlib tests (`tests/`), no network, no torch.
3. **Documentation cross-check** (MCP):
   - Context7 `/pytorch/pytorch` — SDPA mask semantics, `is_causal`, `GradScaler`
     multi-optimizer flow, `checkpoint(use_reentrant=False)`.
   - Context7 `/huggingface/tokenizers` — added-token / `get_vocab_size` sizing.
   - Context7 `/huggingface/datasets` — streaming `take`/`skip` semantics.
   - Context7 `/huggingface/huggingface_hub` — `/commit` NDJSON payload, `lfsFile`.
   - DeepWiki `Kaggle/kaggle-api` — `kernels_push` endpoint + output response.
   - DeepWiki `pytorch/pytorch` — same SDPA/checkpoint questions, independently.
4. **Runtime**: `kaggle-selftest` kernel on **Tesla T4, torch 2.11.0+cu130** —
   19/19 checks (see `artifacts/kaggle-kislap-selftest/output/selftest.md`); the
   suite is now **21 checks** (added: full-forward oracle↔torch parity `C3`,
   softcap/logits agreement `C4`) and needs a T4 re-run.
5. **Live API**: HF tokenizer repo verified by tree listing + download; Kaggle
   kernel push/status/output exercised end-to-end.
6. **Experiments**: the tokenizer bake-off (1000 steps × 3 candidates) and the
   parameter-parity confirmation run — the first *training* evidence in the
   project's history.

## Verified correct (no change needed)

| Claim | Evidence |
|---|---|
| SDPA boolean `attn_mask`: `True` = participates (inverse of `key_padding_mask`) | PyTorch 2.14 docs (Context7, re-checked 2026-12-07); selftest `D2` (all-True mask == unmasked, exact 0.0) |
| `is_causal=True` needs `attn_mask=None`, square L=S → lower-triangular | PyTorch 2.14 docs: the reference impl is `if is_causal: assert attn_mask is None` (Context7, re-checked 2026-12-07); every call site passes exactly one (`model_torch.py:352`); selftest `D1` max err 2.2e-16 |
| `GradScaler.unscale_` per optimizer, then `step`/`update` | Official multi-optimizer recipe (Context7); selftest `F1` |
| `checkpoint(..., use_reentrant=False)` accepts non-tensor args (mask/cos/sin) | Context7; selftest `E1` loss identical, **max grad diff 0.0** |
| RoPE (interleaved pairs, θ=1e6) matches the stdlib oracle | selftest `C1` max abs err **0.0** |
| Local/global mask matches `reference.attention_allowed` | selftest `C2` over all 64×64 positions |
| Torch model is the blueprint (**52,932,352** params at vocab 32k; 273,985,024 for Nano) | selftest `A1` `{'params': 52932352}`; `config.param_count` |
| `BpeTrainer(vocab_size=N)` counts specials inside N | selftest `H1`: vocab == 32000 exactly; artifact has 32,000 contiguous ids and 15 specials |
| Kaggle push is `POST /api/v1/kernels/push` | DeepWiki `Kaggle/kaggle-api` + live push |
| HF `/upload/` is gone; `/commit/` takes NDJSON | huggingface_hub source (Context7) + live uploads |
| Muon step = EMA momentum → Nesterov → NS5 → `sqrt(rows/cols)` scaling | modded-nanogpt reference (DeepWiki); selftest `F3` matches a hand-computed step to < 1e-5 |

## Findings and fixes

| ID | Sev | Where | Problem | Fix |
|---|---|---|---|---|
| A1 | **critical** | `model_torch.py` | Cross-entropy materialised `(B·T, vocab)` fp32 logits (~1.5 GB at 8×1024×48k) on top of a full fp16 logits tensor — the real cause of the T4 OOM | `chunked_lm_loss`: token chunks sized by a byte budget, each recomputed in backward via checkpointing; logits are no longer built when targets are supplied |
| A2 | high | `model_torch.py` | `apply_rope` multiplied fp16 activations by fp32 cos/sin → whole attention path silently promoted to fp32 (2× memory, no tensor cores) | cast cos/sin to `x.dtype` |
| A3 | high | `model_torch.py` | `torch.utils.checkpoint` was never imported; `torch.utils.checkpoint.checkpoint` can raise `AttributeError` depending on import order | explicit `from torch.utils.checkpoint import checkpoint` |
| A4 | high | `console/server.py` | State-changing POSTs accepted any `Content-Type` and any `Origin`/`Host` → CSRF and DNS-rebinding could overwrite stored credentials | reject non-loopback `Host`, cross-site `Origin`, and non-`application/json` bodies (403/415) + 3 tests |
| A5 | med | `pretrain.py` | Logged loss was divided by `grad_accum`, so train loss was ~8× smaller than val loss | log the un-divided loss |
| A6 | med | `pretrain.py` | Validation windows were re-randomised every eval → model and tokenizer comparisons were noise | re-seed the val loader before each eval |
| A7 | med | `pilot_train` kernel | Still 16×4 without checkpointing → same OOM as A1 | 8×8 + `--grad-checkpointing` |
| A8 | med | `kaggle_api.py` | `IncompleteRead` (proxy truncation) was not retried; a failed 160 MB download also lost the log | treat `http.client.HTTPException` as transient; write the log **before** output files |
| A9 | med | `tokenizer_loss` kernel | No uint16 guard when writing shards | skip tokenizers with vocab > 65535 |
| A10 | med | `bakeoff.py` | Guarded-import rewrite left `datasets` undefined at use site (would `NameError` on Kaggle) | `_ensure_deps()` + explicit imports; pyflakes now runs in `check.sh` |
| A11 | low | `model_torch.py` | Global layers used a boolean mask, which forces SDPA off the flash backend | `is_causal=True` fast path for `kind == "global"` |
| A12 | low | `nim.py` | Connection resets (`OSError`/`HTTPException`) escaped the retry loop | widened the transient set |
| A13 | low | `sandbox/t0.py` | Secrets named `*_API_KEY` / `*_PASSWORD` survived the env scrub | suffix deny-list + test |
| A14 | low | `hf_hub.py` | Docstring still documented the dead `/upload/` route | corrected to `/commit/` NDJSON |
| A15 | low | repo-wide | 6 dead imports, no lint gate | removed; `pyflakes` + `compileall` added to `check.sh` |
| A16 | med | `model_torch.py` | Muon diverged from the reference: raw-sum momentum instead of EMA, no Nesterov, Newton–Schulz run in fp16 (overflow risk), no weight-decay hook | EMA + Nesterov + fp32 NS + optional decoupled wd, per `KellerJordan/modded-nanogpt` (DeepWiki); selftest `F3` pins the exact step |
| A17 | med | `tokenizer_loss` kernel | Every candidate was trained with a 48k vocabulary, so the 32k tokenizer was scored against 16k unused embedding rows (unfair comparison) | `pretrain --vocab-size` override; the kernel now builds each model for its tokenizer's exact vocab |
| A18 | med | `pilot_data` kernel | No validation split (the pilot would validate on training text) and no EOS between documents | per-source held-out val mix (`val/val_00000.bin`, same 50/20/25/5 ratios) + `<|eos|>` after each document |
| A19 | **high** | `model_torch.py` | After the optimizer split, `--weight-decay 0.1` reached **nothing**: every 2D non-embedding weight goes to Muon, and embeddings/norms were put in a zero-decay AdamW group. The flag was a silent no-op | decoupled weight decay now rides on Muon; embeddings and norms stay at 0. Selftest `F4` asserts `muon.weight_decay == 0.1` and that no AdamW group decays |
| A20 | med | `config.py` | `param_count()` counted a tied embedding once even with `tie_embeddings=False`, so the untied ablation looked parameter-free | head is counted when untied; `non_embedding_param_count` subtracts both tables. Test pins `+dim*vocab` |
| A21 | low | `selftest` | My own first invariant for zero-init was wrong ("loss == ln(vocab)"); a zero-init block is an **identity**, not a zero map, so the output is the 0-layer model | `A3` now asserts the stack equals `final_norm(embed(x)) @ embed.T` to < 1e-6 and reports the delta from the uniform prior |
| A22 | **high** | `scripts/kaggle_run.py` | `--env KEY=VALUE` embedded the value **verbatim into the source code of the pushed kernel**, and also printed it to the terminal. Kaggle's `kernels_push` has no secret field and no API attaches a secret to a kernel version, while `kernels_pull` retrieves `blob.source` — so a credential passed this way is a credential published | `kislap/train/secrets.py` refuses credential-shaped names/values and refuses to push; values are never printed (keys only). Supported path: Kaggle UI secrets + `os.environ` in the kernel. 9 regression tests |
| A23 | **high** | `model_torch.py` | The logit soft-cap was computed in **two different precisions**: fp32 in the loss path, fp16 in the public logits path. `tanh` saturates at ±1, so the logits a caller saw were not the logits the loss was computed on — a silent train/eval mismatch that also corrupted the bench runner's `log_softmax` | one `softcap_logits()` helper, always fp32, used by both paths. New selftest `C4` proves CE(returned logits) == the model's own loss (fp32 rel < 1e-5) and that the fp16 path returns fp32 logits |
| A24 | **high** | `pretrain.py` | `--bf16` was accepted on any GPU. T4 (sm_75) has **no native bf16** — PyTorch emulates it or fails | hard error unless `torch.cuda.is_bf16_supported()`, with the GPU name in the message |
| A25 | **high** | `pretrain.py` | A checkpoint with a mismatched config was *skipped*, not refused: the loop continued from step 0 and then **overwrote the other variant's `latest.pt`** at the first save | `resume_refused` event + exit code 2; `--force-restart` required to overwrite deliberately |
| A26 | med | `pretrain.py` | Checkpoints stored no RNG state, so a resumed run replayed the exact data windows it had already trained on | numpy/torch/CUDA RNG state saved in the checkpoint and restored |
| A27 | med | `bench/run.py` | `torch.load(..., weights_only=False)` on a checkpoint read from `/kaggle/input` (an attached dataset = untrusted input) is a pickle-execution path | `weights_only=True`; our own checkpoints contain only tensors and primitives |
| A28 | med | `config.py` / `model_torch.py` | `num_params(non_embedding=True)` subtracted only the input table, so an untied output head counted as transformer-side — inconsistent with `KislapConfig.non_embedding_param_count` | both conventions agree; test pins it |
| A29 | low | `pretrain.py` | `tok_per_s` divided total tokens (including pre-resume tokens) by this run's elapsed time | per-run baseline |
| A30 | **high** | *experiment design* | The decisive tokenizer bake-off was **not parameter-parity matched**: at pilot scale bpe64k carried +16.4M parameters (+31% of the model) over bpe32k, so part of its win was capacity. Its validation slice was also **English-only** (a prefix of the first mix group), and the estimate covered only 32,768 tokens against a 0.5% decision margin | ADR 0005 adopts bpe64k per the pre-registered rule but marks it **provisional**; a parameter-parity confirmation run (equal budget, stratified validation, 16 val batches, published parameter counts) is in flight. `pilot_config_for_vocab()` is the parity solver |
| A31 | **high** | `pilot_data/prepare.py`, `tokenizer_loss/run.py` | A dataset that failed to stream was logged and **skipped**: the corpus silently lost a language and the run still reported success. The bake-off also wrote its report only at the very end, so one crash lost every candidate's result | sources now fail the kernel (missing **or** underdelivering); the bake-off writes `report.json` after every candidate and records the step behind each bpb; the validation split is **stratified** to mirror the training mix |
| A32 | **high** | `pilot_train/train_pilot.py` | The first real pilot run asked for `KISLAP_DATA_DIR=.../tokens/bpe64k`; that path did not exist on the Kaggle mount, so the kernel **warned and fell through** to a "most bytes" heuristic — and the 32k corpus has *more* bytes than the 64k one for the same text. A **64k-vocabulary model was trained on 32k-tokenizer data** and the run reported success | an explicit `KISLAP_DATA_DIR` that does not exist is now **fatal**; with several tokenizers attached, the corpus whose vocabulary matches the model is chosen; a corpus/model vocabulary mismatch is fatal. 20 regression tests (`tests/test_pilot_train_data.py`). Re-run v2 launched |
| A33 | **high** | `kaggle_api.py` | The published pilot checkpoint is 546 MB. The downloader read it into memory with no resume, and the phone's connection dropped after 7.7 MB (`IncompleteRead`) — the whole artifact was lost, and the log was saved separately only by luck | output files are streamed to disk and **resumed** with an HTTP `Range` request; the announced `Content-Length` is checked, because a truncated body is indistinguishable from a clean EOF to a plain read; a server that ignores the range causes a rewrite, not a corrupt file. 4 regression tests (`tests/test_kaggle_download.py`) |

## 2026-12-06 round — the free-tier corpus factory

The 4 B-token build runs on GitHub Actions (`.github/workflows/tokenize.yml`),
seven source-sliced jobs uploading into one Hub dataset. The first full build
found four defects, none of which any unit test could have produced, because
they only exist between three real services.

| ID | Sev | Problem | Fix |
|---|---|---|---|
| C1 | **high** | The uploader committed **one file per commit**. The Hub limits commit creation (HTTP 429, 128 per repo per hour), so one slice cost ~9 commits and the 63-commit 4 B run exhausted the hour's budget with all seven slices already built — every job died in `upload slice`, losing the work | `HfHub.upload_paths` preuploads the slice, streams the LFS objects, and sends one NDJSON commit for all of them. A slice is now atomic (manifest last, so it exists exactly when its payload does) and costs one commit. `scripts/upload_shards.py` uses it; the "one commit per slice" is pinned by a test |
| C2 | **high** (design) | The corpus lived in the Hub and nothing could read it back: 8 GB cannot be re-uploaded as a Kaggle dataset from a phone, so the trainer had no path to the tokens it had just paid to produce | `kislap/train/hf_corpus.py`: discover `slices/jN` from the tree API, download, re-hash against each slice manifest, refuse a mismatch, flatten train/val into one directory, skip already-verified files. Wired into `pilot_train` behind `KISLAP_CORPUS_REPO` |
| C3 | med | The git-lfs batch was addressed as `/<repo>.git`. A **dataset** the token owned therefore answered 404 "Repository not found", *after* the slice had been built | `lfs_batch` uses `/datasets/<repo>.git` for `repo_type="dataset"` |
| C4 | med | Seven jobs committing into one repo serialise: 409 "another commit operation is in progress" and 412 "the branch was updated since you opened this page". Replaying the same NDJSON body can never fix a 412 | 409/429/5xx retry with jitter; 412 re-reads the parent and rebuilds the header, then retries |
| C5 | low | CI watched `main`/`master` only. `free-tier` is the default branch and where every commit lands, so the workflow validated a branch nobody pushed to | `free-tier` added to the push branches |
| C6 | **high** | The English slice (2 B tokens, `fineweb-edu`/`sample-100BT`) died **five times** with `The runner has received a shutdown signal` and no out-of-memory line, ~85 s in, every time. Nothing in the kernel allocates gigabytes; the *streaming shuffle* does. `datasets>=3` pulls `buffer_size` rows ahead through the parquet reader, and one FineWeb parquet file is 2 GB compressed / ~8 GB decoded, so a 10 000-row buffer held several whole files: RSS 15.2 GB on a 16 GB runner, and the runner agent is killed without a message | `prepare.py::resources()` records RSS / free disk / Arrow pool on every progress event (one 85 s run was the whole diagnosis), and `KISLAP_SHUFFLE_BUFFER=0` (workflow input `shuffle_buffer`) skips the buffer shuffle for such sources. Same slice: flat 4.4 GB, 2 B tokens in 24 min |
| C7 | **high** | Once C6 was fixed: the kernel printed `{"event": "done"}` and the step exited **134** (SIGABRT) 42 s later inside `datasets`/pyarrow teardown, so a finished 24-minute slice failed and `upload slice` never ran | the step's success contract is the kernel's `done` event (`python … \| tee out/prepare.log`, then `grep -q '"event": "done"'`); a run that does not reach `done` fails with its real status |
| C8 | med | Nothing checked that the seven slices were the *same* corpus. A slice built against another tokenizer, or with a quota from a different `job_count`, still trains — on a mixture nobody chose, invisible in the loss curve | `scripts/verify_corpus.py`: cross-checks job coverage, `tokenizer_sha256`, `vocab_size`, per-file `tokens == bytes/2`, per-slice sums, and the total against the dispatch target; seconds, no downloads |
| C9 | **high** (ops) | The 4 B corpus is private to one account and the Kaggle trainer cannot see it: `kaggle_run.py` refuses to push credentials (A22) and Kaggle's API cannot attach a secret to a kernel version. That is why `fetch_corpus` has never run on Kaggle | a one-time UI action (`HF_TOKEN` in Kaggle → Add-ons → Secrets); the Makefile target and the 401/403/404 message name it, and `fetch_corpus` now fails in seconds. **Still open** until a human adds it — this entry is the open dependency the ROADMAP points at |
| C10 | **high** | A Kaggle session is ≤12 h and the 4 B run needs ~69 GPU-h (~7 sessions, capped at 30 GPU-h/week), but every new session started at step 0 and re-hashed the corpus: the run could never finish | `--ckpt-repo` uploads `latest.pt` every `--save-every`; a new session resumes step/optimizer/RNG/data position, and files whose hash already matches are skipped rather than re-downloaded. `--force-restart` is still required to overwrite deliberately (A25) |
| C11 | med | One transient 5xx during upload threw away a finished 24-minute slice: the runner's workspace dies with it, and a re-run re-streams a 2 GB parquet | 3 attempts with backoff around `upload_shards.py` (the commit is atomic and idempotent) plus a `shards-jN` artifact when the upload itself failed |
| C12 | med | `fetch_corpus` began an 8 GB download with no idea whether the volume had room; a full disk then surfaces as "sha256 mismatch" on a truncated file, which names the wrong cause | every manifest (kilobytes) is fetched first and `statvfs` compares the missing bytes ×1.02 against free space before the first shard |
| C13 | med | A rebuild could not be compared to the build it was meant to reproduce: `datasets>=3` changed streaming-buffer behaviour (that is C6), and neither `meta.json` nor the slice manifest recorded the reader version or the shuffle setting | `prepare.py` records `library_versions()` and `shuffle_buffer`; `hf_slice` passes both into the manifest; the workflow logs the resolved versions and bounds the install (`datasets>=3,<5`) |

The end-to-end proof is run
[47654673103](https://github.com/baketko/kislap/actions/runs/47654673103)
(2,012,655 train / 4,985,020 val tokens, seven manifests agreeing on
`tokenizer_sha256`), plus a real fetch of slice `j0` from the private dataset
that verified 7 files against its manifest and reported the same tokenizer
hash. The **full build** is run
[47689547696](https://github.com/baketko/kislap/actions/runs/47689547696):
4,000,028,806 train / 4,989,004 val tokens, 44 shards (~8.0 GB uint16), seven
manifests, one `tokenizer_sha256`, `scripts/verify_corpus.py` OK. Numbers and
the throughput measurement live in
`docs/research/free-tier-compute-2026-12.md` §4.

## 2026-12-07/08 round — the corpus meets its first reader

The 4 B-token corpus exists and is verified, so this round audited the code
that will *consume* it: the data pipeline (`prepare.py`, `hf_slice.py`,
`hf_corpus.py`, `verify_corpus.py`), the trainer's numerics
(`pretrain.py`, `model_torch.py`, `kv_cache.py`) and the selftest that is
supposed to pin all of it. Two subagents read the tree independently; every
finding below was re-read in the source or the artifact before it was
recorded. Fixes are committed and the full gate is green.

### Data pipeline

| ID | Sev | Problem | Fix |
|---|---|---|---|
| F1 | **high** | `fetch_corpus` downloaded and trained on whatever slices were there; the consistency gate existed only as a CLI (`scripts/verify_corpus.py`), so a Kaggle run never ran it. A slice built against another tokenizer still trains — on a mixture nobody chose | the rules moved to `kislap/train/corpus_check.py`; `fetch_corpus` runs them on the manifests it already fetched and **refuses to download** an inconsistent corpus. The CLI imports the same function (a one-implementation test pins both call sites) |
| F2 | **high** | The verifier's total band was ±2 % — exactly one source's share of 4 B — so a whole missing Filipino source passed; and `--target` defaulted to `None`, so in normal use the total was never checked at all | per-slice `target_tokens` is checked to 0.1 % (the quota is checked before a document is appended, so the real overshoot is one document); the total comes from the manifests' `global_target_tokens` when `--target` is omitted; 0.1 % of 4 B is 4 M tokens, the per-slice error class, not a missing source |
| F3 | med | The build was described as "4.00 B exactly" and a `prepare.py` comment claimed validation was carved out of the train budget. Val quotas are **additive**, so the corpus is 4,005,017,810 tokens and the train count overshoots the 4,000,000,000 quotas by ~28.8 k (one document per source) | audit and research docs state train / val / total separately; the comment now says additive and explains the overshoot; each manifest's `files` are summed and compared to its declared train count |
| F4 | **high** | `ShardLoader` chose a shard **uniformly** over shards of unequal size. Three quotas divide `SHARD_TOKENS` exactly and each gained a ≤1-document residue shard, so 44 shards exist instead of 41; a 2,499-token residue then got the same sampling weight as a 100 M-token shard and the same tokens were replayed, shifting the mixture | shard choice is weighted by token count (`sizes / total`), with the old `integers()` path kept when every shard is the same size (so existing RNG streams are unchanged); selftest G1 pins a 10× size ratio to 10× weight |
| F5 | med | `eos_id = token_to_id("<\|eos\|>")` could be `None` and the builder appended it anyway: every document ran into the next with no boundary, quietly | fatal before the first document; the pinned tokenizer has `<\|eos\|>` = 2, so a missing one means the wrong file |
| F6 | med | `KISLAP_SHARD_TOKENS=0` made `buf[:0]` empty and `flush_shard()` a no-op, so the shard loop spun until the 350-minute job timeout with no log line | validated at start: `SHARD_TOKENS > 0`, `TARGET_TOKENS > 0`, `VAL_TOKENS >= 0` |
| F7 | med | An odd-byte shard was published, and the verifier repeated the same `bytes // 2` floor — the check blessed the defect it was meant to catch | the publisher refuses a file that is not a whole uint16 array; the verifier flags it too |
| F8 | low | A private dataset answers 404 exactly like a missing one, so "check the repo name" is the wrong advice for the common case (no token) | the 401/403/404 message names the private-repo possibility |
| F9 | med | A slice filed under `slices/jN/` with `job_index` or `shards` disagreeing with its directory/file list passed every check | `job_index == int(name[1:])` and `shards == len(train files)` are checked per slice |

### Training numerics and the selftest

| ID | Sev | Problem | Fix |
|---|---|---|---|
| R1 | **critical** | The tolerated-non-finite path called `scaler.update()` although no `unscale_()`/`step()` had run. Since torch 2.4 `update()` asserts "No inf checks were recorded prior to update", so the first bad batch raised `AssertionError` — in fp16, which is exactly the T4 path the branch exists for | `scaler.update()` removed there (nothing stepped, so the scale needs no update) |
| R2 | **high** | `F.scaled_dot_product_attention(..., enable_gqa=True)` needs torch ≥ 2.5, but `pyproject.toml` declared `torch>=2.4`; on 2.4 the unknown kwarg is a `TypeError` and the guard caught only `RuntimeError`/`NotImplementedError`, so the documented fallback was unreachable and the first forward crashed | floor raised to `torch>=2.5` **and** `TypeError` added to the fallback (both directions: honest metadata and an honest runtime) |
| R3 | med | `--val-data-dir` defaulted to `--data-dir`, and `ShardLoader` does not recurse, so the default validated on the training shards and every `val_bpb` was in-sample | the default is `<data-dir>/val` when it holds `*.bin`; without a holdout the run prints `val_same_as_train` instead of pretending |
| R4 | med | `tokens_seen += step_tokens`, but `step_tokens` is per rank — under DDP the checkpoint and every `tokens`/`tok_per_s` event under-reported by `world_size` | multiplied by `world_size` |
| R5 | med | `wsd_lr` tested warmup before computing `decay_start`; with `warmup >= decay_start` every step was warmup — no plateau, no decay, and the run ended above the floor | warmup is clamped to the plateau window; tests cover `warmup == total` and `warmup > total` |
| R6 | low | CUDA RNG was saved only when `device == "cuda"`, never on the DDP path (`cuda:0`) | `device.startswith("cuda")` |
| R7 | low | The checkpoint's `run` block omitted `grad_clip`, `bf16`, `val_data_dir`, `max_minutes`, `compile` and the cadences, so two rows with different clipping looked identical | fields added; a test pins them |
| R8 | low | `load_checkpoint` rebuilt the model with the default logit budget, ignoring the one the run trained at — same loss mean, avoidable memory spike on the same GPU | reuses `run.logit_budget` when present |
| R9 | low | The Muon selftest compared `zeropower_via_newtonschulz5` against itself and used `8×12`, where `max(1, r/c)**0.5 == 1.0`: neither the scale rule nor the coefficients were actually tested | independent NS5 with the published `(3.4445, -4.7750, 2.0315)` coefficients; `12×8` exercises both the >1 scale and the transpose branch |
| R10 | low | D5 asserted only `not model._mask_cache`; the banded chunk masks could regress to `(T, T)` unseen, and a no-op forward would pass | asserts every banded entry is `(q_len, kv_len)` with `kv_len <= 2w-1`, the path ran, and gradients are non-zero |
| R11 | low | J1 asserted only that local layers trimmed; a global layer that wrongly trimmed passed, and only 3 of 256 logit columns were compared | global layers must hold `prompt_len + steps`; the full row is compared (micro vocab is 256); micro is built with `("global", "local")` so both branches exist |

### Security, the sandbox and honest claims

The same sweep read the serving path, the sandbox tiers and the tokenize
workflow. Two of these were claims in the docs that the code did not keep.

| ID | Sev | Problem | Fix |
|---|---|---|---|
| S1 | med | A client's malformed `tools` array raised `ValueError` out of the request handler; `socketserver` printed a traceback and closed the socket, so the client saw a connection reset instead of an HTTP error | `ServeError(..., 400, "invalid_request_error")` around `parse_openai_tools` |
| S2 | **high** | The T0 tier refused network binaries but not write binaries: `tee`, `dd`, `mv`, `rm`, `ln` ran inside the tier whose table said "read-only scratch". The child is the same UID, so this was a real write path | `deny_write_binaries=True` at T0. The docstring is explicit that only `argv[0]` is inspected: it stops the accident, not the determined (`sh script.sh` is unclassified) |
| S3 | **high** | `with_workspace` and `check_path` compared `abspath` prefixes, and `abspath` never resolves a symlink — `ws/link -> /etc` passed every containment check | `realpath` on the candidate **and** on every root; a path whose parents do not exist yet still resolves through them |
| S4 | **high** (docs) | The T1 table claimed a "proxied allowlist" around shell commands. Nothing enforces it: `apply_network_policy` only touches the environment at `network == "none"`, and `check_url` only guards the harness's own fetch | the table and docstring now say the allowlist is a policy for `check_url` and the prompt, not a wall around a child; T0/T1 are "a blast-radius limiter, not a jail" |
| S5 | med | MCP transport errors printed the server URL verbatim. An operator-supplied URL can carry a credential (`https://user:tok@host/mcp`, `?key=…`) and those strings reached stderr | `redact_url()` strips userinfo and query in every failure path; the port survives so the message stays useful |
| S6 | **high** | `${{ inputs.repo }}` was inlined into a shell script in the tokenize workflow, so a dispatch input containing `$(…)` or backticks executed on the runner | passed through the `INPUT_REPO` environment variable, validated non-empty — the same discipline as `KISLAP_ONLY`; the raw value is never interpolated into a shell |
| S7 | low | `check_url` accepted any scheme for an allowlisted host, so `ftp://allowed.host/...` passed the URL policy | only `http`/`https` pass |
| S8 | low | Clients send `temperature`, `top_p`, `max_tokens`, `stop` and penalties; the server accepted and silently dropped them, so a caller could believe a 32-token budget was honoured while the backend ran its own | every dropped field is compared against its neutral default and the first non-neutral occurrence is logged once (same rule as the GQA fallback, N17); the module docstring says the contract is `messages -> text` |
| S9 | **high** | `split_messages` took the last user turn as the task and kept everything after it as history. A client replaying a tool loop sent the call and its result; both were dropped, the session re-answered the stale task, and the client saw a plausible answer to the wrong question | any non-system message after the task is refused with a `BackendError` that names the roles; trailing `system` is still accepted; `chat_model_backend` (which keeps every message) is the stated alternative |
| S10 | **high** | `McpClient.register_into` closed over the loop variable, so every registered handler called the **last** tool registered — a registry of three MCP tools silently aliased all three to one | `make_handler(tool.name)` binds each handler to its own tool; the test dispatches the first, middle and last of a three-tool server and asserts each result |

Library facts used above were read from source, not memory: the
`scaled_dot_product_attention` signature per torch tag (2.4 vs 2.5), the
`GradScaler.update()` assertion in `torch/amp/grad_scaler.py`, the
`datasets` streaming `shuffle(buffer_size, max_buffer_input_shards=10)` path
(which is the C6 mechanism), and the `preupload_lfs_files` →
`create_commit` mutation contract on the Hub.



Seven findings from the protocol and numerics tracks were closed together.
Each is listed with the evidence that closes it; the authoritative status
table is [`audit/03-protocols.md`](audit/03-protocols.md).

| ID | Sev | Problem | Fix |
|---|---|---|---|
| P1 | **high** | `upload_file` refused anything over 24 MiB and base64-inlined the rest, so a checkpoint or a shard could not be published at all — the release blocker | `upload_path()` streams from disk, `preupload` selects the mode, and an `lfs` answer runs preupload → git-lfs batch → streamed PUT → `lfsFile` commit. The Hub token is never sent to the storage host. **Verified live**: a 30 MiB probe on `caasiyatnilab/kislap-lfs-probe`, stored sha256 equal to the local one |
| P2 | med | The NDJSON header had no `parentCommit`, so a retried commit could race another writer | `parent_commit()` reads the branch head and `commit()` sends it; an empty repo (404) commits without one |
| P9 | med | The kernel push was retried like a read. A push creates a version, so a retry after an ambiguous failure schedules the job twice | `_request` splits failures into `unreachable-unsent` (safe to retry) and `unreachable-sent` (may have been applied → raised); `push_kernel` is `idempotent=False` |
| P11 | med | A checkpoint could not be traced to the source that produced it | `bundle_sources` prepends a manifest (payload sha256, bundler version, module count), exports `KISLAP_BUNDLE_SHA`, and `pretrain.py` writes it into the checkpoint. `verify_bundle()` detects tampering |
| P12 | low | The bake-off holdout was the tail 5% of each group — a contiguous, order-biased block | seeded shuffle before the split (`SEED = 1337`), the P5 fix applied to the bake-off |
| P13 | **high** | Bundled kernels installed each module with `__path__` but no `__package__`, so the import system treated `kislap.train.hf_corpus` as a package and `from .hf_hub import …` asked for `kislap.train.hf_corpus.hf_hub`. **The first real pilot run died 9 s in**: `ModuleNotFoundError`, no training step | the installer sets `__package__` (the dotted parent, or the module itself when it really has submodules) and `__file__`; evidence is the `kislap-pilot-train` log, and a synthetic-package regression test runs the bundle in a subprocess |
| P14 | **high** | The bundler trusted a hand-maintained file list. `hf_corpus.fetch_corpus` imports `corpus_check` **inside a function**, the Makefile list did not name it, and the next pilot session fetched its token (relay, source printed) and died: `No module named 'kislap.train.corpus_check'` | `bundle_sources` parses every module's imports — relative, absolute, and inside function bodies — and adds each repository dependency in dependency-first order; the header also binds each child on its parent so `import kislap.train.hf_corpus` leaves `kislap.train.x` reachable. Tests: the real `hf_corpus` bundle runs in a subprocess, and a synthetic `pkg/a.py` pulls in `pkg/b.py` from its import alone |
| N15 / K10 | med | A non-finite loss was logged and the run continued, burning quota until it wrote a NaN checkpoint | a streak of `--max-nonfinite` (default 3) aborts with exit code 4; a non-finite validation loss aborts immediately |
| N17 | low | The GQA fallback is process-global and silent, so "GQA on" was a false reading | it prints one diagnostic the first time a backend rejects `enable_gqa=True` |

The uncommitted `sandbox/tiers.py` change from the same round is also closed:
`RLIMIT_AS` below 4 GiB makes the interpreter *hang* on this device rather than
run, so the tiers now use 4 GiB as the smallest useful cap and keep the real
blast-radius limits on CPU time, wall clock, file size and the environment
scrub. A test pins the floor.

## 2026-12-09 round — the run that could not publish, and the gate that checked nothing

Two failures from the first end-to-end attempts are recorded here, plus the
three defects the new reasoning corpus exposed. Every number below points at a
file or a log line; the working labels used while the round ran were "R1" and
"R3", which are **R12** and **R13** here because R1–R11 already name the
training-numerics findings above.

One process note, paid for twice: a Kaggle kernel has **one** live version.
Pushing a new version while an older one is running cancels it, and the
cancelled run's log is replaced — the second attempt was healthy (4000
documents written, 1578 shards, the pinned `init.pt` already on disk) and was
killed by a diagnostic `--no-download` re-push that then failed on its own
missing `--bundle`. Diagnose from the artifact directory, not by pushing.

The fourth version then produced the artifact that named the real fault in one
line: `{"event": "argv", ...}` (R17). Because the kernel logs its command line
before handing it to the trainer, the failure needed no re-run and no
guesswork — the run had already built a verified corpus (4000 records,
`overlap: 0`, all 4000 checks passed, sha256 `45fef1b2…`), verified the pinned
init checkpoint (489,149,579 bytes, `194658ef…`), and tokenized 750,389
tokens; it lost all of that to a flag with no value.

| ID | Sev | Problem | Fix |
|---|---|---|---|
| R12 | **critical** | The corpus verifier's target and per-slice quota checks were inert on the published corpus. `slices/j0/manifest.json` (created `2026-12-06T19:44:27Z`) has `target_tokens: null` and `global_target_tokens: null` although the sibling `meta.json` in the same commit carries `2000000000` / `4000000000`: the manifest predates the code that copies those fields. Every consumer read the manifest, so "the corpus sums to 4 B" was never established by the check that exists to establish it | `corpus_check` gains `PROVENANCE_KEYS` / `needs_meta()` / `merge_meta()` / `meta_url()`; `hf_corpus.fetch_corpus` and `scripts/verify_corpus.py` backfill from `meta.json` (loud warning when it is missing), and the summary exposes `target_checked` / `quotas_checked` so "nothing was compared" can never print as "OK". Verified on the real corpus: `verify_corpus.py Caasiyatnilab/kislap-corpus` now reports `"target": 4000000000, "target_checked": true, "quotas_checked": true` across slices j0–j6 |
| R13 | med | The validation bytes/token estimate read **one** shard (the first 65,536 tokens of it) and used that ratio as the denominator of every `val_bpb`. The 44 shards have unequal sizes and different mixtures, and the log shows the size of the error: `bytes/token (val sample, 65536 tokens): 4.1503` against the weighted `3.9840` — 4 % on a metric that is published to four decimals | `val_sample_plan()` spreads the budget over **every** val shard proportional to its size (largest remainder), each read from its midpoint, and `bytes_per_token_from_val` sums bytes and tokens over the plan. The log line now names the shard count and the weighted ratio. Six tests in `tests/test_pilot_train_data.py::TestValSamplePlan` |
| R14 | med | Two silent clamps in the SFT kernel. (a) Steps were capped at **one epoch** of the corpus, so a request for 400 steps on a small corpus became 3 — the "tokens/step cannot describe a corpus that is not there" rule cut both ways and made every short run a no-op. (b) `KISLAP_STEPS=` (a Makefile variable that expanded to nothing) reached `int("")` and killed the kernel *after* the corpus download | the cap is `KISLAP_EPOCHS` (default 1 for teacher corpora, 12 for the authored seed) and the epochs actually run are logged next to `steps`; numeric env reads go through `_int_env`, which treats an empty value as unset. Tests pin both |
| R15 | **high** | The authored seed's elimination puzzles were drawn from a space of exactly **36** distinct texts (6 assignments × 3 name choices × 2 second-name choices). `build_examples(n)` dedupes by task text, so any request above ~36 logic puzzles spun forever inside a GPU kernel — a hang, not an error. Found by the generator's own tests, not by a run | three clause forms (`does not have` / `has` / `exactly one of A and B has the`) with shuffled order, and a bounded draw count that raises a named `RuntimeError` ("the logic generator cannot produce N distinct examples") instead of spinning. The tests re-derive each puzzle's uniqueness by brute force over all six assignments and re-evaluate every arithmetic step from its rendered text |
| P15 | **high** | The checkpoint repo was created by nobody: `ckpt_hub.restore` maps 404 to "first session" and `upload` used the repo for the first time on publish. The first real session therefore fetched the corpus, trained 6 steps (`done steps 6 tokens 393216`) and died with `checkpoint upload error: HTTP 404 {"error":"Repository not found"}` — a two-line fix paid for with GPU time | `ensure_repo()` creates the repo (409 = already there) **before** the first optimizer step in `train_pilot`, so a bad token or a renamed repo fails in minutes; `upload` also creates on a 404 and retries the same single commit once. Tests: the retry keeps one commit, and a 401 does **not** create a repo |
| P16 | med | The starting weights for SFT were downloaded with `urllib.request.urlretrieve` and checked only for "≥ 1 MB". The artifact from the second attempt (`artifacts/kaggle-kislap-sft/output/init.pt`) is **531,840,488 bytes** and no entry in it can be read (`BadZipFile` on every member), while the Hub publishes **489,149,579 bytes, sha256 `194658ef…`**. A verified-bytes check existed nowhere: the first thing that would notice is `torch.load` inside `pretrain.py`, which names the trainer rather than the download | the digest the Hub publishes (`lfs.oid`) is pinned in `PINNED_INIT`; `download_init` now checks the archive is readable (`check_checkpoint`, stdlib `zipfile`) **and** compares size + sha256 against the pin, logging `verified: true/false`. The url is resolved **before** tokenization, so a bad download fails in minute one instead of after a 20-minute tokenize pass. Tests: a corrupt 2 MB archive is refused, a readable one passes, and the Makefile's default URL must equal the pinned one (or the pin is inert) |
| R16 | med | The SFT kernel published the **planned** step count to the Hub: `upload(..., step=steps, tokens=steps*batch*seq*accum)`, where `steps` is the value computed before training. A session cut short by `--max-minutes` (or by a resume that had already advanced) therefore published a `latest.json` describing weights with a step number they do not have; nothing on disk could contradict it, because `latest.pt` needs torch to read | `pretrain.save()` writes `progress.json` (`step`, `tokens`, `saved_at`) next to the checkpoint on every save, after `os.replace(tmp, ckpt_path)` so it can never describe older weights; the SFT kernel reads it (`progress_of`) and publishes those numbers, logging `ckpt_progress_missing` when it has to fall back to the plan. Tests pin the write order and the kernel's use of the sidecar |
| R17 | **high** | The SFT kernel built the trainer's argv as a flat list and then filtered it with `[a for a in argv if a]`. `KISLAP_CONFIG_JSON` is unset by default, so the empty value was dropped while its **flag** stayed: the artifact of version 4 records `["--config-json", "--seq-len", "1024", ...]` and stderr `argument --config-json: expected one argument`. `pretrain.main` never ran, so nothing trained, no `run/`, no `reason_eval.json`. This is also the shape of version 2's death (its log was destroyed by a re-push, so it is consistent with, not proven by, this row) | every option is now a flag/value pair built through `_flag()`, which omits the pair together; `train_argv()` is a module-level function so the pairing is testable, and four tests assert the real empty-env argv has even length, every odd element is a non-flag, an empty `--init-from` adds no flag at all, and a non-empty `KISLAP_CONFIG_JSON` is passed through |
| R18 | **high** | `tokenize_file` wrote **one shard per trajectory**, while `ShardLoader` keeps only shards with `size > seq_len + 1`. Every authored trace is ~190 tokens and `seq_len` is 1024, so every one of the 4000 shards was discarded and the loader raised `ValueError: all shards too small` — version 5's death, one line after `pretrain.main` finally ran. The comment claimed one-shard-per-document stopped a window from spanning two documents, which is impossible for a corpus whose documents are shorter than the window: the rule made the data untrainable, it did not protect it | documents are concatenated in order into shards of `SHARD_TOKENS` (65536) tokens, so every shard holds many full windows; the token stream is unchanged (shards joined back are the documents in order, `tests/test_kernels.py::test_packing_keeps_the_token_stream_in_order`); the kernel checks `windows_fit()` before building the model and logs `shards_too_small` with the longest shard and `seq_len` instead of letting the trainer die |
| R19 | med | The authored seed run publishes a **`val_bpb` that is not a generalisation number**. `make reason` writes the 4000 seeds into one shard directory and no `val/`, so `--val-data-dir` falls back to `--data-dir`: the kernel logs `val_same_as_train` and `0.0467` is the model's fit on the exact shards it trained on. Left unremarked, the first thing a reader would compare against the 3.5–4.0 bytes/token ladder is an in-sample number, and the model would look far better than it is | the event now names the alias at run time, and the record states it explicitly: `ROADMAP.md` M6 and `CHANGELOG.md` cite `reason_eval.json` (40 held-out problems, disjoint from the 4000 seeds) as *the* capability number and mark `val_bpb 0.0467` as a fit number. The held-out metric separates `no_answer`/`no_number`/`incomplete` from `wrong`, so "6/40 with 0 unparsed" cannot be confused with truncation (`train/reason_eval.py`) |

## 2026-12-01 round — security, composition and inference

The tokenizer decision this round is **ADR 0006**: the parameter-parity run
completed and flipped the call to **bpe32k** (1.2896 vs 1.3001 vs 1.3078 at an
equal ~52.9M budget), so the shipping shape is now 32k/ffn 3072
(273,985,024 params, +15.5% non-embedding). That is a decision, not a defect;
the findings below are the code changes.

| ID | Sev | Problem | Fix |
|---|---|---|---|
| A34 | **high** | The console API had **no authentication**: binding 127.0.0.1 is not an authorization boundary on a phone, so any local app could overwrite or delete every credential | per-launch `secrets.token_urlsafe(32)`; every `/api/*` call needs `X-Kislap-Token`, compared with `hmac.compare_digest`; the page gets it in the URL fragment (never sent to a server) and keeps it in `sessionStorage`; `401` before the body is parsed. 8 tests |
| A35 | med | `show()` wrote server-provided `detail` with `innerHTML`, and `detail` can echo a remote error body → markup injection in the origin that holds the vault UI. No CSP either | `textContent` + DOM construction; `default-src 'none'; connect-src 'self'` CSP; `nosniff`; `no-store`. 4 static tests |
| A36 | **high** (design) | Seven of twelve `kislap/core` modules had **zero production callers** (`compaction`, `verify`, `selfcorrect`, `langpolicy`, `mcp`, `memory`, `rag`): the contracts were true of the parts and unreachable as a product, so the P7 gate could not exist | `kislap/core/session.py` composes recall → compact → act → check → repair → remember and returns every intermediate object; a still-failing answer comes back **flagged**, never upgraded. 19 tests |
| A37 | **high** | There were no file tools at all — the tool dialect could only call test fixtures, so "read files → fix a test" was impossible | `kislap/core/workspace.py`: `list_dir` / `read_file` / `search_files`, plus opt-in `write_file`. Containment by `realpath` + `commonpath` (absolute paths, `..` and symlinks out of the root are refused), byte/entry caps, atomic writes, binary/UTF-8 refusal. 26 tests |
| A38 | med | `kislap/infer/engine.py` was a second, divergent decoder next to the wired-in `cache.py`, with a truncated list comprehension (`undefined name 'v'`) — dead code that looked live | removed; `cache.py` is the only cached path, gained `ContextLengthError` and an optional `max_seq_len`; `ChatModel` passed `tokenizer=` to `generate(decode=…)` and would have raised `TypeError` on the first real call — fixed. 37 inference tests (cache/oracle parity included) |

## Verification runs

```
selftest (T4, torch 2.11.0+cu130) — last GPU run, before the 12-07/08
selftest additions (F3 shapes, G1 weights, J1 global cache, D5 banded masks):
  31/31 executed passed, 0 skipped
  artifact: artifacts/kaggle-kislap-selftest/output/selftest.md
  A1 params 52,932,352            A2 fwd/bwd all grads after 1 step
  A3 zero-init identity err 0.0   A4 softcap/embed-scale err 0.0
  B1 chunked vs naive rel 6.1e-8  B2 ignore_index exact
  B3 softcap loss rel 0.0         C1 rope err 0.0
  C2 mask parity, local+global    C3 full-forward parity oracle<->torch
                                    3.2e-7 / 4.8e-7, argmax 32/32
  C4 CE(returned logits)==loss    fp32 0.0, fp16 0.0
  D1 is_causal err 2.2e-16        D2 bool-mask exact
  D3 GQA kernel+model err 0.0     D4 chunked/flex/single-head agree 0.0
  D5 32,768-token forward, 0 mask-cache entries
  E1 ckpt grad diff 0.0           F1 fp16 loss 5.5471 -> 5.3209
  F2 muon 0.9124 -> 0.7460        F3 muon vs reference 1.2e-7
  F4 muon wd 0.1, adamw wd 0.0    G1 shard loader shift OK
  H1 tokenizer vocab 32,000, 3.81 chars/token, roundtrip exact
  I1 ckpt roundtrip 31,424 params J1 torch KV parity 0.0 / 1.5e-8
  J2 reconfigure refuses shape    J3 rope identity exact
  J4 kv pos scale 0.0             J5 rope cache key rebuilds
  J6 logits_at 0.0                J7 factory roundtrip
  (the older "19/19" and "21 checks pending" lines were stale: this run
   contains C3 and C4 and every check the 19/19 list named)

selftest-cpu (Kaggle CPU, torch 2.11.0+cpu, after the F/R fixes) —
  the free half of the gate, run before any GPU launch:
  30/30 executed passed, 1 skipped (D5 needs CUDA)
  artifact: artifacts/kaggle-kislap-selftest/output/selftest.json
  G1 shard weights 0.9091 / 0.0909 for a 10:1 size ratio (audit F4)
  F3 muon against the independent NS5: 12x8 and 8x12 both 1.2e-7 (R9)
  J1 KV parity: full 256-token row, prefill 0.0 / step 1.8e-7; cache
     entries [30, 8] = the global layer kept every token, the local one
     trimmed to the 8-token window (R11)
  caveat: D5's new banded-mask assertions are CUDA-only and therefore
     still code-only evidence; the next GPU selftest run confirms them

tokenizer bake-off (Kaggle GPU, 1000 steps/candidate, seed 1337):
  bpe32k val_bpb 1.3000   bytes/token 4.342   32,000 vocab
  bpe48k val_bpb 1.2706   bytes/token 4.524   48,000 vocab
  bpe64k val_bpb 1.2639   bytes/token 4.633   64,000 vocab  -> adopted (ADR 0005)
  caveat: fixed architecture (not param-parity) + English-only val slice
  -> parameter-parity run (v6) completed 2026-12-01 and FLIPPED the call:
     bpe32k 1.2896 < bpe48k 1.3001 < bpe64k 1.3078 at ~52.9M params each
     -> bpe32k adopted (ADR 0006); 0005 superseded

pilot training v1 (Kaggle T4, kislap-pilot-train) — first real training run:
  52,850,432 params, vocab 64k, 300 steps, 19,660,800 tokens, 3,002 s
  val_loss  5.7823 (step 100) -> 5.1136 (200) -> 4.7822 (300)   monotone
  throughput 6,548 tok/s final on one T4; checkpoints at 100/200/300
  published run/latest.pt (546 MB)
  caveat: the corpus was bpe32k, not bpe64k (A32) -> the run proves the LOOP,
  not the shipping-tokenizer data path.
  artifact: artifacts/kislap-pilot-train/report.md   (v1 only: its latest.pt
  in the artifact dir is 0 bytes — do not cite it as weights)

pilot 200M-token run (Kaggle T4, pilot-base-200m) — the shipping-tokenizer run:
  52,932,352 params, vocab 32k, 3,052 steps, 200,015,872 tokens, 6.92 GPU-h
  val_bpb 1.3512 (curve 2.4028 -> 1.3512, monotone); 8,040 tok/s
  pre-registered verdict IN-BAND (no rejection, no bargain); measured slope
  -0.1256, shallower than the -0.1721 the 1B projection used
  checkpoint 489,149,579 B on HF Caasiyatnilab/kislap-pilot:pilot-base-200m/
  latest.pt, sha256 194658ef8499b0481e46c243d159a9ff6e19765273ca3789a4e0d1eb3120f691
  artifact: ablations/results.jsonl row "pilot_base_200m"

corpus build (7 GitHub runners, run 47689547696) — the 4 B-token corpus:
  4,000,028,806 train / 4,989,004 val tokens = 4,005,017,810 total,
  44 shards, ~8.0 GB uint16
  7/7 slices agree on job_count and tokenizer_sha256 5e8267ac007fd2…;
  the *train* quotas sum to total_tokens=4,000,000,000 and val is additive
  on top (the val quotas are not carved out of the train budget), which is
  why the train count overshoots by one document per source (~28,806) and
  the grand total is 4.005 B, not 4.000 B
  gate: scripts/verify_corpus.py <repo> -> "OK: every slice agrees", exit 0;
  hf_corpus.fetch_corpus runs the same check before downloading (audit F1)
  caveats: a streaming shuffle buffer was what killed five English runners
  (audit C6); a pyarrow teardown SIGABRT after the slice was written is why
  success is the {"event": "done"} line, not the process exit code (C7)

local gate: 1,100 stdlib tests (~115 s), compileall, pyflakes, end-to-end
  smoke — bash scripts/check.sh -> exit 0, "ALL GREEN ✅"
```

## Open risks (tracked, not hidden)

> **Status 2026-12-02:** the list below is renumbered (the edits had left two
> items numbered 2 and 3). Closed risks are kept, struck through, for the
> decision trail. New closures: the streaming-shard-order risk is closed by the
> interleaved corpus builder (commit `eba955c`); the tokenizer choice is closed
> by ADR 0006 with a shuffled-protocol re-confirmation in flight.

0. ~~**Tokenizer decision is provisional**~~ — **closed (ADR 0006, bpe32k;
   re-confirmed by ADR 0007)**: the shuffled v7 re-run had bpe64k nominally
   ahead by 0.27% — below the pre-registered 0.5% bar, so the incumbent
   stands. Optional second-seed tie-breaker is pre-registered, not scheduled.
1. ~~**LFS uploads**~~ — **closed**: the preupload→batch→streamed-PUT flow was
   verified live with a 30 MB probe.
2. ~~**Pilot corpus must match the model's vocabulary**~~ — **closed (A32)**:
   the pilot kernel's resolver is fatal on mismatch.
3. ~~**546 MB checkpoint not on the phone**~~ — **closed**: the resumable
   downloader delivered the 554 MB v2 checkpoint end-to-end.
4. **HF commit retries** — the commit POST is still retried on a transient error.
   `parentCommit` is now sent (P2), so a duplicate attempt lands on the same
   parent with identical content: a redundant history entry, not a lost write.
   A stale-parent conflict is not yet reconciled against the remote tree.
5. **T0 output bound** — stdout/stderr are buffered by `subprocess.run` and truncated
   afterwards; `max_output` limits what is returned, not peak memory.
6. **`preexec_fn`** — unsafe with threads (CPython caveat). The console server is
   threaded but never calls the sandbox; keep it that way.
7. ~~**Streaming shard order**~~ — **closed (2026-12-02)**: the corpus builder now
   interleaves sources through a weighted scheduler, so every written shard
   carries the mixture instead of per-source blocks.
8. **Digit-aware pretokenizer is unexecuted** — `bpe48k_digits` uses
   `Split(pattern=DIGITS_RE, behavior="isolated")` + `ByteLevel(use_regex=False)`.
   `tokenizers` is unavailable on the phone, so the first Kaggle run of that
   variant is also its construction test. See
   `docs/research/architecture-upgrade-2026-11.md` §2.
9. **Pilot scale vs Nano scale** — shape ablations (`deep`/`wide`/`hd128`) run at
   53M for budget reasons; the depth:width ratio at pilot scale is not the Nano
   ratio, so those results are directional only and a survivor needs a Nano
   confirmation run.
10. ~~**No CI**~~ — **closed (2026-12-06)**: the repo is public at
    `baketko/kislap`, `ci.yml` runs lint + the full suite + smoke on push to
    `free-tier` (the default branch) and on every PR. `.github/workflows/tokenize.yml`
    is the CPU-only corpus factory and runs there for free.
11. **Eval-set claims were unverified until 2026-12-02** — the bench had never
    run, and its Belebele reader targeted a schema that does not exist while
    the protocol's "XNLI-fil" dataset has no Filipino config. Fixed in code
    (`build_belebele` real schema; NLI slot recorded UNAVAILABLE pending the
    Batayan integration); the frozen protocol doc needs the same correction.
12. **A 404 cannot distinguish "no token" from "no repo"** — a private dataset
    answers 404 exactly like a missing one, and the corpus is not public. The
    error message now names both causes (audit F8), but the *diagnosis* still
    needs a human; `KISLAP_HF_TOKEN` being set is the only signal we can add.
13. **`bypass_sandbox` provenance in the T1 tier is advisory, not enforced** —
    the filesystem/network wording now says "blast-radius limiter, not a jail"
    (audit S4), but nothing records whether a run actually used T1. It is a
    documented limitation, not a claim of isolation.
14. **The 4 B training path has never run on Kaggle** — `fetch_corpus` +
    `corpus_check` are proven by tests and by the CPU selftest, but no kernel
    has yet fetched the real corpus from the Hub: the Kaggle `HF_TOKEN` secret
    is absent (`hf_token: absent`). Until a 2-step `make pilot` run succeeds,
    that path is code-only evidence.
