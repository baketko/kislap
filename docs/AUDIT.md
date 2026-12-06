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
| SDPA boolean `attn_mask`: `True` = participates | PyTorch docstring + C++ impl (Context7, DeepWiki); selftest `D2` (all-True mask == unmasked, exact 0.0) |
| `is_causal=True` needs `attn_mask=None`, square L=S → lower-triangular | PyTorch docstring (Context7); selftest `D1` max err 2.2e-16 |
| `GradScaler.unscale_` per optimizer, then `step`/`update` | Official multi-optimizer recipe (Context7); selftest `F1` |
| `checkpoint(..., use_reentrant=False)` accepts non-tensor args (mask/cos/sin) | Context7; selftest `E1` loss identical, **max grad diff 0.0** |
| RoPE (interleaved pairs, θ=1e6) matches the stdlib oracle | selftest `C1` max abs err **0.0** |
| Local/global mask matches `reference.attention_allowed` | selftest `C2` over all 64×64 positions |
| Torch model is the blueprint (52,768,512 params) | selftest `A1` |
| `BpeTrainer(vocab_size=N)` counts specials inside N | selftest `H1`: vocab == 48000 exactly |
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

## 2026-12-01 round — upload, provenance and the dead-run guard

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
| N15 / K10 | med | A non-finite loss was logged and the run continued, burning quota until it wrote a NaN checkpoint | a streak of `--max-nonfinite` (default 3) aborts with exit code 4; a non-finite validation loss aborts immediately |
| N17 | low | The GQA fallback is process-global and silent, so "GQA on" was a false reading | it prints one diagnostic the first time a backend rejects `enable_gqa=True` |

The uncommitted `sandbox/tiers.py` change from the same round is also closed:
`RLIMIT_AS` below 4 GiB makes the interpreter *hang* on this device rather than
run, so the tiers now use 4 GiB as the smallest useful cap and keep the real
blast-radius limits on CPU time, wall clock, file size and the environment
scrub. A test pins the floor.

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
selftest (T4, torch 2.11.0+cu130): 19/19 passed
  A1 params 52,768,512           A2 fwd/bwd all grads after 1 step
  A3 zero-init identity err 0.0  A4 softcap formula 0.0, embed scale effective
  B1 chunked vs naive rel 6e-8   B2 ignore_index exact
  B3 softcap loss rel 0.0        C1 rope err 0.0
  C2 mask parity all positions   D1 is_causal err 2.2e-16
  D2 bool-mask exact             D3 GQA kernel+model err 0.0 (native backend)
  E1 ckpt grad diff 0.0          F1 fp16 loss 5.5471 -> 5.3209
  F2 muon 0.9124 -> 0.7461       F3 muon matches reference step 1.2e-7
  F4 muon wd 0.1, adamw wd 0.0   G1 shards shift OK
  H1 tokenizer vocab 48000, 3.81 chars/token, roundtrip exact

selftest v2 (pending T4 run): 21 checks
  C3 full-forward parity oracle<->torch (2 flag sets, argmax agreement)
  C4 softcap: CE(returned logits) == model loss (fp32 rel < 1e-5)

tokenizer bake-off (Kaggle GPU, 1000 steps/candidate, seed 1337):
  bpe32k val_bpb 1.3000   bytes/token 4.342   32,000 vocab
  bpe48k val_bpb 1.2706   bytes/token 4.524   48,000 vocab
  bpe64k val_bpb 1.2639   bytes/token 4.633   64,000 vocab  -> adopted (ADR 0005)
  caveat: fixed architecture (not param-parity) + English-only val slice
  -> parameter-parity run (v6) completed 2026-12-01 and FLIPPED the call:
     bpe32k 1.2896 < bpe48k 1.3001 < bpe64k 1.3078 at ~52.9M params each
     -> bpe32k adopted (ADR 0006); 0005 superseded

pilot training (Kaggle T4, kislap-pilot-train v1) — FIRST real training run:
  52,850,432 params, vocab 64k, 300 steps, 19,660,800 tokens, 3,002 s
  val_loss  5.7823 (step 100) -> 5.1136 (200) -> 4.7822 (300)   monotone
  throughput 6,548 tok/s final on one T4; checkpoints at 100/200/300
  published run/latest.pt (546 MB)
  caveat: the corpus was bpe32k, not bpe64k (A32) -> the run proves the LOOP,
  not the shipping-tokenizer data path. Re-run v2 in flight.
  artifact: artifacts/kislap-pilot-train/report.md

local gate: 356 stdlib tests, compileall, pyflakes, end-to-end smoke - ALL GREEN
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
