# Protocol correctness audit — Hugging Face, Kaggle, and data handoff

**Date:** 2026-11-29  
**Scope:** the external-API clients and scripts listed in the audit brief, plus the
pilot data/train and tokenizer kernels. No live kernel was pushed and no
credential was read, printed, or recorded.

## Executive summary

- **13 findings:** 7 high, 4 medium, 2 low; no critical finding.
- The largest release blocker is that the current HF client cannot publish a
  200 MB shard or a ~1.1 GB checkpoint. The missing protocol is implementable
  with the standard library, but it is not implemented.
- Kaggle's attached-notebook mount is **`/kaggle/input/notebooks/<owner>/<slug>/...`**,
  not `/kaggle/input/<slug>`. The live trainer log in this repository confirms
  that layout. The current pilot trainer reaches the right validation directory
  only through its second fallback.
- The pilot validation splits are not publication-quality: `pilot_data` can
  split one document across train and validation, and `tokenizer_loss` creates
  an English-only validation set by taking the first 4M tokens from a
  source-concatenated corpus.
- **Publishing recommendation: implement Hugging Face LFS.** Use one LFS client
  for both model repositories (tokenizers/checkpoints) and dataset repositories
  (training shards). Do not add a Kaggle-dataset publishing route yet.

## Audit basis

### Standards axis

The repository contract is `AGENTS.md:11-22` and `CONTRIBUTING.md:15-27`:
on-device clients are stdlib-only, remote behaviour requires tests, and secrets
must never enter pushed source. All proposed fixes below remain stdlib-only and
name a regression test. The audit did not infer protocol correctness from the
mocked tests alone; it checked the current upstream client models and source.

### Spec axis

The relevant accepted decisions are:

- `docs/decisions/0002-kaggle-and-pilot-decisions.md:8-22`: direct Kaggle REST,
  camelCase push, transient-only retries, auto-bundling, and an attached
  producer kernel feeding the trainer through `kernel_sources`.
- `docs/decisions/0002-kaggle-and-pilot-decisions.md:28-33`: publish the chosen
  tokenizer, produce uint16 shards, and train on Kaggle.
- `docs/decisions/0003-deep-audit-fixes.md:47-52`: the checkpoint/dataset LFS
  preupload flow is explicitly still open.

## Findings

| ID | Severity | File:line | Evidence | Impact | Fix |
|---|---|---|---|---|---|
| **P1** | **high** | `kislap/train/hf_hub.py:60,167-171`; `scripts/hf_publish.py:40-47`; `docs/decisions/0003-deep-audit-fixes.md:52` | The client rejects files over its 24 MiB inline cap and the script loads the complete file with `read_bytes()`. Current upstream `huggingface_hub` uses preupload + Git LFS/Xet, not a large inline blob. | A 200 MB uint16 shard, the five-shard/2 GB 1B-token corpus, and a ~1.1 GB checkpoint cannot be published at all. The inline path also makes a phone-memory spike before rejecting the file. | Add a path-based `upload_file` that performs preupload, hashes and streams the object, uploads LFS bytes, then commits an `lfsFile` operation. Keep base64 only for server-selected `regular` mode. |
| **P2** | medium | `kislap/train/hf_hub.py:102-114,180-188,201-205` | The NDJSON header has no `parentCommit`, while `_request` retries every 5xx/429 response, including the commit POST. Current upstream `_commit_api.py::_send_commit` explicitly warns that retrying a successful-but-lost commit response creates a duplicate commit. | A transient response can create a second commit. Identical immutable content leaves the same tree but adds history noise; if the source changes between attempts, the later commit diverges from the first. | Read the branch SHA, include `parentCommit` in the NDJSON header, and on a stale-parent conflict inspect the remote file OID/tree before deciding whether the intended commit already succeeded. Do not refresh the parent and blindly recommit. |
| **P3** | **high** | `kislap/train/kaggle_api.py:175-180,195-207` | `kernel_output` sends only `userName` and `kernelSlug`, consumes one `files` array, and ignores `nextPageToken`. The current Kaggle SDK model for `/api/v1/kernels/output` supports `pageSize`, `pageToken`, and `nextPageToken`. | A multi-file kernel can silently lose every file after the first API page. The caller receives no indication that the artifact set is incomplete. | Implement page iteration: request a page, download/record its files, pass its `nextPageToken` to the next request, and stop only when the token is absent. Validate the response shape rather than treating optional fields as interchangeable. |
| **P4** | **high** | `kislap/train/kaggle_api.py:121-128,204-206`; `scripts/kaggle_run.py:38-40` | `_fetch_bytes` calls `resp.read()` without a size bound, then `download_output` writes the resulting complete byte string. The runner explicitly acknowledges multi-GB shards but only avoids them behind `--no-download`. | Downloading one 200 MB–2 GB shard can exhaust phone memory. A retry also re-downloads the whole object from byte zero. | Stream response chunks directly to a temporary file, use a bounded chunk size, atomically rename on completion, and remove the partial file on failure. Add resumable `Range` support if the signed URL permits it. |
| **P5** | **high** | `kislap/train/kernels/pilot_data/prepare.py:104-127` | Each source is streamed in source/shard order. The first `val_quota` **tokens** are put in validation and the remaining suffix of the same encoded document is put in training. There is no `shuffle`, and the split can cut a document in half. | There is no exact token duplication, but there can be document-level leakage: validation contains the prefix of a document whose continuation is in training. The first-document slice is also order-biased and is not guaranteed representative of the source. | Shuffle each source with a stable seed before applying the byte/token budget; assign complete documents to validation and training; preserve an EOS after each document; retain the per-source quotas. |
| **P6** | **high** | `kislap/train/kernels/tokenizer_loss/run.py:36-43,90-103,117-132` | `collect_corpus` concatenates sources in `MIX` order, with English first. `tokenize_candidate` takes the first 4M tokens as validation and only then starts training. At the default 700 MB corpus, English alone contributes 350 MB, so 4M byte-level tokens cannot reach the next source. The split can also cut a document and no EOS is inserted. | The tokenizer bake-off's validation set is effectively **English-only**, not a held-out mix. It cannot support the claimed Filipino/English comparison, and the boundary document leaks across train/validation. | Build per-source document lists or per-source iterators; split whole documents per source before concatenation; add EOS; assert that every source contributes validation tokens and that document IDs are disjoint. |
| **P7** | **high** | `kislap/train/kernels/pilot_train/train_pilot.py:12-22,38-43`; `artifacts/kaggle-kislap-pilot-train/output/kislap-pilot-train.log:2-3` | The live log shows the actual mount `/kaggle/input/notebooks/<owner>/<kernel-slug>/...`. `find_shards` considers every `.bin` directory and selects the one with the most bytes. Its first validation candidate is `dirname(data_dir)/val`, which is one level above the attached output; only `data_dir/val` matches the observed mount. | Under the expected successful 1B-token layout, the root has about 1 GB and `val/` about 8 MB, so the current size heuristic happens to choose the root. That is not an invariant: with a val-only/partial producer or multiple attachments it can train on validation or on the wrong producer. The first path candidate is wrong. | Prefer the exact `kislap-pilot-data` mount, recognize only `train_*.bin`, exclude `val/`, and resolve validation only as a child of the selected data root. The paste-ready replacement is below. |
| **P8** | **high** | `kislap/train/jobs.py:195-208`; `scripts/kaggle_run.py:47-52,116-136` | `bundle_sources` accepts any path, reads it, and embeds its source verbatim with `repr`. There is no containment check against the repo root and no secret scan of bundled or main source. The existing guard at `scripts/kaggle_run.py:116-126` scans only `--env` values. | `--bundle /absolute/path/file.py` can publish an arbitrary local file's contents. A credential or absolute local path present in a bundled source is copied into retrievable Kaggle source. No automatic path insertion occurs in the bundler itself; the leak is the unfiltered source text. | Require repo-relative paths that resolve beneath the repository root, reject `..`/absolute paths, and scan main plus bundled source with the existing credential patterns. Also reject recognizable absolute workspace paths or replace them with repo-relative aliases. |
| **P9** | medium | `kislap/train/kaggle_api.py:62-80,147-166`; `scripts/kaggle_run.py:138-143` | The generic retry loop retries `HTTP 5xx` for every HTTP method, including the non-idempotent `POST /api/v1/kernels/push`. The push payload has no idempotency key. | If Kaggle creates a version but the response is a 5xx or is lost, the automatic retry can create another kernel version. It is usually harmless content-wise but breaks version accounting and can race a newer source. | Do not blindly retry a push POST. After an ambiguous failure, query the kernel status/version metadata and reconcile before retrying, or require an explicit operator retry. |
| **P10** | medium | `kislap/train/kaggle_api.py:103-119`; `tests/test_kaggle_api.py:253-269`; `docs/AUDIT.md:55` | `_request_once` catches `URLError`, timeouts, `ConnectionError`, and `OSError`, but not `http.client.HTTPException`. `http.client.IncompleteRead` inherits `HTTPException`, not `OSError`, so it escapes `_request`; the existing incomplete-read test exercises only `_fetch_bytes`. | Status/output API responses truncated by the proxy fail immediately instead of using the documented transient retry path. This contradicts audit item A8 and is especially likely on the phone proxy. | Catch `http.client.HTTPException` in `_request_once` and translate it to the same transient `KaggleApiError`; add a regression test for an API response (not only a blob response) with a short `Content-Length`. |
| **P11** | medium | `kislap/train/jobs.py:87-90,106-107`; `kislap/train/kaggle_api.py:162`; `scripts/kaggle_run.py:96-105` | `kernel_sources` contains only `owner/slug`. The current status/output models also accept only owner and slug (plus output pagination); version numbers are reported by push/download models but are not accepted by the attached-source or status/output requests. | Re-running the data producer changes what `owner/slug` supplies to the trainer. The current pipeline cannot prove which producer version produced the trained checkpoint. | Use a version-specific producer slug (for example `kislap-pilot-data-v1`) or publish a manifest containing the producer version and shard hashes, then make the trainer verify the expected manifest/hash before training. |
| **P12** | low | `kislap/train/kernels/tokenizer_bakeoff/bakeoff.py:108-130,149-153` | Documents are collected in stream order and the final 5% of each source becomes holdout. The document sets are disjoint, but the tail is not a representative sample unless the upstream corpus order is already random. | Compression and token-premium estimates can be biased by source ordering, especially for a small bake-off corpus. | Deterministically sample holdout documents across each source's stream (seeded shuffle or evenly spaced/hash-selected documents) and record the sampling method in the report. |
| **P13** | low | `kislap/train/hf_hub.py:57,91-115`; `kislap/train/kaggle_api.py:39,62-80,104` | The configured `urlopen` timeout is a socket-operation timeout, not an end-to-end request deadline. Attempts and sleep delays are bounded, but a peer that continuously trickles bytes can keep a request alive far beyond the configured value. | A watcher or large transfer can hang much longer than the nominal 60/120 seconds. This becomes more important for multi-GB LFS uploads. | Add a monotonic end-to-end deadline and per-chunk progress checks; make the upload deadline configurable and size-aware. |

## Verified safe

| Area | File:line | Evidence / qualification |
|---|---|---|
| HF regular-file commit framing | `kislap/train/hf_hub.py:177-205` | The request is `application/x-ndjson`, with a `header` line followed by a `file` line containing base64 `content`, `path`, and `encoding: "base64"`. This matches current upstream NDJSON commit framing. |
| HF non-retryable 4xx handling | `kislap/train/hf_hub.py:102-109` | 401/403/404 and other unlisted 4xx responses are raised immediately. Only 429 and selected 5xx responses are retried. |
| Kaggle authentication and push framing | `kislap/train/kaggle_api.py:97-100,147-166` | The client sends `Authorization: Bearer ...` and camelCase JSON with `slug`, `newTitle`, `text`, `kernelType`, data-source arrays, and GPU/internet flags. This matches the current Kaggle kernel push model. |
| Kaggle attached-source syntax | `kislap/train/jobs.py:87-90,106-107`; `kislap/train/kaggle_api.py:162` | The accepted attachment reference is `owner/slug`, propagated as `kernelDataSources`; it is not a local path. |
| Kaggle output entry parsing | `kislap/train/kaggle_api.py:195-198` | For `/api/v1/kernels/output`, the documented entries are dictionaries with `fileName` and `url`; this code reads those exact keys. See the separate diagnosis below for why another parser can produce `None`. |
| Output path traversal defence | `kislap/train/kaggle_api.py:200-203` | `os.path.basename` removes directory components before writing, so `../evil.txt` cannot escape the destination directory. |
| Expected mount selection, successful case | `kislap/train/kernels/pilot_train/train_pilot.py:12-22`; `artifacts/kislap-pilot-data/meta.json:4-9` | In the recorded 20M-token pilot run, the train shard is about 49.8 MB and validation is 8 MB, so the byte heuristic selected the train directory. This is conditional evidence, not the invariant required by P7. |
| Pilot token-level disjointness | `kislap/train/kernels/pilot_data/prepare.py:123-128` | The validation prefix is removed before the suffix is appended to training, so the same token is not intentionally copied into both buffers. P5 concerns document-level leakage and representativeness. |
| Bake-off document disjointness | `kislap/train/kernels/tokenizer_bakeoff/bakeoff.py:149-153` | `texts[:-cut]` and `texts[-cut:]` do not overlap. P12 concerns which end of the stream is sampled. |
| Kaggle 4xx retry policy | `kislap/train/kaggle_api.py:68-76`; `tests/test_kaggle_api.py:191-202` | A 401 is attempted once, not retried. Transient connection failures, 429, and 5xx are retried. P10 and P9 concern missing transient exceptions and unsafe POST retry. |
| Env-secret guard | `scripts/kaggle_run.py:116-131`; `kislap/train/secrets.py:29-61,64-92` | Credential-shaped `--env` names/values are refused and only key names are printed. This guard does not cover bundled source (P8). |
| Dataset streaming API facts | Context7 `/huggingface/datasets` | `IterableDataset.shuffle(seed, buffer_size)` exists, defaults to a 1,000-example buffer, and can shuffle shard order. `take` and `skip` lock shard order and therefore must follow, not precede, shuffle. `with_format` changes row/feature representation, not sample order. |
| HF NDJSON and LFS protocol | Context7 `/huggingface/huggingface_hub`, current `_commit_api.py` and `lfs.py` | The `header`/`file`/`lfsFile` NDJSON shapes, preupload endpoint, LFS batch endpoint, basic/multipart transfer, and `parentCommit` header field are current. Detailed payloads are below. |

## LFS / publishing decision

### Can a stdlib client publish the artifacts?

**Yes.** The current upstream client has a legacy Git-LFS path that is
independent of `requests`, `httpx`, and `hf_xet`. A stdlib implementation can
use `urllib.request`/`http.client`, `hashlib`, and file objects. Xet is an
optional current optimization, not a requirement of the LFS protocol.

The size facts make the decision unavoidable:

| Artifact | Exact/estimated bytes | Relative to Kislap's 24 MiB inline cap | Base64 size if inlined |
|---|---:|---:|---:|
| 100M-token uint16 shard | 200,000,000 bytes (190.7 MiB) | 7.95x | ~266.7 MB |
| 1B-token corpus (5 shards) | 2,000,000,000 bytes (1.86 GiB) | 79.5x | ~2.67 GB |
| Nano checkpoint | ~1,100,000,000 bytes (~1.02 GiB) | 43.7x | ~1.47 GB |

Kislap's established inline limit is about 24 MiB. Current upstream source also
states that a server-selected `regular` file is guaranteed to be at most 5 MB.
Those are different guards: the 24 MiB value is the existing Kislap safety
limit, while 5 MB is the current upstream regular-blob guarantee. The correct
client does not guess a replacement threshold; it asks preupload which mode the
server selected.

### Exact endpoint sequence and payloads

Use `repo_type="model"` for tokenizers/checkpoints and
`repo_type="dataset"` for token shards. The plural API prefix is `models` or
`datasets`; the Git-LFS repository prefix is empty for models and `datasets/`
for datasets.

#### 1. Preupload: ask the Hub which storage mode to use

```http
POST /api/models/<owner>/<repo>/preupload/main
POST /api/datasets/<owner>/<repo>/preupload/main
Authorization: Bearer <token>
Content-Type: application/json
```

```json
{
  "files": [
    {
      "path": "train_00000.bin",
      "sample": "<base64 of the first 512 bytes>",
      "size": 200000000
    }
  ]
}
```

Expected response shape:

```json
{
  "files": [
    {
      "path": "train_00000.bin",
      "uploadMode": "lfs",
      "shouldIgnore": false
    }
  ]
}
```

`uploadMode` is currently `regular` or `lfs`. For `regular`, keep the existing
base64 `file` NDJSON operation. For `lfs`, continue below. Compute SHA-256 in
streaming chunks while retaining the file offset; do not call `read_bytes()`.

#### 2. Git-LFS batch: obtain server-directed upload instructions

For a model repo:

```http
POST /<owner>/<repo>.git/info/lfs/objects/batch
```

For a dataset repo:

```http
POST /datasets/<owner>/<repo>.git/info/lfs/objects/batch
```

Headers:

```http
Authorization: Bearer <token>
Accept: application/vnd.git-lfs+json
Content-Type: application/vnd.git-lfs+json
```

Payload:

```json
{
  "operation": "upload",
  "transfers": ["basic", "multipart"],
  "objects": [
    {
      "oid": "<64 lowercase hex SHA-256>",
      "size": 200000000
    }
  ],
  "hash_algo": "sha256",
  "ref": {"name": "main"}
}
```

Expected response (abbreviated):

```json
{
  "transfer": "basic",
  "objects": [
    {
      "oid": "<64 lowercase hex SHA-256>",
      "size": 200000000,
      "actions": {
        "upload": {
          "href": "<server-provided upload URL>",
          "header": {}
        }
      }
    }
  ]
}
```

If `actions` is absent, the object already exists upstream and the byte upload
can be skipped. The client must follow the returned `href`; it must not invent
an S3 endpoint.

- **Basic transfer:** one `PUT` of the complete file object to
  `actions.upload.href`. Stream the file and send an accurate `Content-Length`.
- **Multipart transfer:** when `actions.upload.header.chunk_size` is present,
  PUT each numeric part URL in numeric order. Each part response must yield an
  `etag`. Then POST the completion URL (`actions.upload.href`) with:

```json
{
  "oid": "<64 lowercase hex SHA-256>",
  "parts": [
    {"partNumber": 1, "etag": "<etag from part 1>"},
    {"partNumber": 2, "etag": "<etag from part 2>"}
  ]
}
```

If the batch response contains a `verify` action, POST
`{"oid": "<sha256>", "size": <bytes>}` to its returned `href` after upload.

#### 3. Commit: reference the uploaded LFS object, not its bytes

```http
POST /api/models/<owner>/<repo>/commit/main
POST /api/datasets/<owner>/<repo>/commit/main
Authorization: Bearer <token>
Content-Type: application/x-ndjson
```

NDJSON body:

```json
{"key":"header","value":{"summary":"kislap: add train_00000.bin","description":"","parentCommit":"<current branch SHA>"}}
{"key":"lfsFile","value":{"path":"train_00000.bin","algo":"sha256","oid":"<64 lowercase hex SHA-256>","size":200000000}}
```

The branch SHA can be read from
`GET /api/models/<owner>/<repo>/revision/main` (or the dataset equivalent);
the response's `sha` is the `parentCommit`. A successful commit response
contains `commitOid` and `commitUrl`.

### Idempotent commit behaviour

`parentCommit` is optimistic concurrency control, not a true idempotency key.
It guarantees that the revision still points at the expected parent. If a
commit succeeds but its response is lost, retrying the **same** commit with the
**same** parent fails as stale rather than creating another commit. The client
must then read the branch and remote file OID and treat the operation as
successful if the intended content is already present. Refreshing `parentCommit`
and committing again would intentionally create a second, usually identical,
commit.

### Recommendation

**Implement Hugging Face LFS only.** Use `repo_type="model"` for tokenizer and
checkpoint repositories and `repo_type="dataset"` for the uint16 shard
repository. This is one protocol and one stdlib client, it is required for the
Nano checkpoint regardless of where shards live, and it preserves the ADR's
intent that Kaggle/Colab pull durable artifacts from HF. A Kaggle-dataset
publisher would add a second upload/authentication protocol without solving
checkpoint distribution. Do not publish either route until P1/P2/P4 are fixed
and their regression tests pass.

## Kaggle output response: the `None` diagnosis and correct parsing

Kaggle has two different kernel-file contracts. They must not be parsed as
interchangeable shapes:

| Endpoint | File-list shape | Download URL available? |
|---|---|---|
| `GET /api/v1/kernels/output` | `files: [{"fileName": "train_00000.bin", "url": "https://..."}]` | Yes |
| `GET /api/v1/kernels/files` | `files: [{"name": "train_00000.bin", "size": 200000000, "creationDate": "..."}]` | No |

The repository uses `/api/v1/kernels/output` and reads `fileName` and `url`, so
**the current `kaggle_api.py:195-198` parser is correct for a valid response
from that endpoint.** A list of `None` is the signature of a contract mismatch:

- reading `item.get("name")` against `/kernels/output`, or
- reading `item.get("fileName")` against `/kernels/files`,

or of a malformed/null entry. It is not the documented shape of the endpoint
used here. The fix is to validate the contract rather than accept either key
set silently.

Correct parsing for the endpoint in this client, including pagination, is:

```python
def iter_kernel_output_pages(self, owner, slug):
    page_token = None
    while True:
        params = {"userName": owner, "kernelSlug": slug}
        if page_token:
            params["pageSize"] = 200
            params["pageToken"] = page_token
        response = self._request(
            "GET", "/api/v1/kernels/output", params=params
        )
        files = response.get("files") or []
        if not isinstance(files, list):
            raise KaggleApiError("invalid Kaggle output response: files is not a list")
        for item in files:
            if not isinstance(item, dict):
                raise KaggleApiError("invalid Kaggle output response: file is not an object")
            name = item.get("fileName")
            url = item.get("url")
            if not isinstance(name, str) or not name or not isinstance(url, str) or not url:
                raise KaggleApiError(
                    "invalid Kaggle output file entry: expected fileName and url"
                )
            yield name, url
        page_token = response.get("nextPageToken") or None
        if not page_token:
            break
```

The exact page-size maximum is an API policy that can change; 200 is the
current CLI's documented maximum, but correctness requires following the
returned token rather than assuming a page size.

## Exact expected Kaggle mount layout and corrected `pilot_train` lookup

The live run recorded at
`artifacts/kaggle-kislap-pilot-train/output/kislap-pilot-train.log:2-3` found:

```text
/kaggle/input/notebooks/caasiyatnilab/kislap-tokenizer-loss/tokens/bpe32k
/kaggle/input/notebooks/caasiyatnilab/kislap-tokenizer-loss/tokens/bpe32k/val
```

Therefore an attached `kislap-pilot-data` output is expected at:

```text
/kaggle/input/notebooks/<owner>/kislap-pilot-data/train_00000.bin
/kaggle/input/notebooks/<owner>/kislap-pilot-data/train_00001.bin
...
/kaggle/input/notebooks/<owner>/kislap-pilot-data/val/val_00000.bin
```

The current first candidate, `dirname(data_dir)/val`, resolves to
`/kaggle/input/notebooks/<owner>/val` and does **not** match. The current
second candidate, `data_dir/val`, does match. Replace both the discovery
heuristic and the parent fallback with:

```python
import glob
import os


def find_shards():
    """Find train shards under an attached Kaggle notebook output.

    An attached notebook is mounted at
    /kaggle/input/notebooks/<owner>/<kernel-slug>/...
    """
    sizes = {}
    for pattern in (
        "/kaggle/input/notebooks/*/*/**/*.bin",
    ):
        for path in glob.glob(pattern, recursive=True):
            name = os.path.basename(path)
            if not (name.startswith("train_") and name.endswith(".bin")):
                continue
            data_dir = os.path.dirname(path)
            sizes[data_dir] = sizes.get(data_dir, 0) + os.path.getsize(path)
    if not sizes:
        return None

    # Prefer the pilot-data producer when several kernels are attached.
    preferred = [
        data_dir
        for data_dir in sizes
        if os.path.basename(data_dir) == "kislap-pilot-data"
    ]
    candidates = preferred or list(sizes)
    return max(candidates, key=lambda data_dir: sizes[data_dir])


def find_val_dir(data_dir):
    """Validation is a child of the selected producer's output root."""
    if not data_dir:
        return None
    val_dir = os.path.join(data_dir, "val")
    if glob.glob(os.path.join(val_dir, "val_*.bin")):
        return val_dir
    return None
```

Use it as:

```python
data_dir = find_shards()
if not data_dir:
    print("no train_*.bin shards found under attached Kaggle outputs")
    return 3
val_dir = find_val_dir(data_dir)
```

This code deliberately does not use `/kaggle/working` as an input source and
cannot select a `val/` directory as training data.

## Streaming semantics and shard-order bias

The current `datasets` documentation establishes these semantics:

- `take(n)` returns the first `n` examples and locks shard order.
- `skip(n)` omits the first `n` examples and also locks shard order.
- Both should be called **after** `shuffle`; a later shuffle is prevented.
- `shuffle(seed, buffer_size)` samples from a buffer (default 1,000 examples),
  fills the buffer from up to 10 input shards at a time, and shuffles shard
  order when the source has multiple shards. Its memory cost is approximately
  the selected buffer size plus the source's normal streaming buffers.
- `with_format(...)` changes row/feature representation on the fly; it does not
  randomize, skip, or take examples.

For a fixed token or byte budget, unshuffled iteration deterministically favours
the beginning of each source and shard. `pilot_data.prepare.iter_texts`
currently uses none of `shuffle`, `take`, or `skip`; it simply iterates until a
quota. The stable-seed shuffle should therefore occur inside each source before
the budget is applied. A document-level split is still required because example
shuffling does not repair a split that cuts one encoded document.

## Retry, backoff, and timeout summary

| Client/path | Retried | Not retried | Side effect / bound |
|---|---|---|---|
| HF `_request` | Connection errors, timeouts, 429, 500/502/503/504 | Other 4xx; unlisted 5xx | Commit POST is retried today; this can duplicate a commit (P2). |
| Kaggle `_request` | Connection errors, 429, all 5xx | Other 4xx | Push POST is retried today; this can create another version (P9). `IncompleteRead` escapes (P10). |
| Kaggle `_fetch_bytes` | Connection errors and `HTTPException`; 5xx | 4xx | Whole object is buffered and retried from byte zero (P4). |

Configured socket timeouts are 120 seconds for HF and 60 seconds for Kaggle,
with at most three attempts by default. Backoff sleeps are bounded, but these
are per-socket-operation, not total-request, deadlines (P13).

## Verification pass (engineer, 2026-12-01)

Every finding above was re-checked against the **current tree** before being
accepted into the project record. The report was written against a snapshot
that predates several later fixes (A32, A33, the P3/P5/P8 round, and the
2026-12-01 upload round), so most of its findings were already stale when it
landed. This table is the authoritative status.

| ID | Severity | Status now | Evidence for the status |
|---|---|---|---|
| **P1** | high | **FIXED** | `hf_hub.upload_path()` streams from disk; `preupload` picks the mode; an `lfs` answer goes through the git-lfs batch endpoint, a streamed PUT, and an `lfsFile` commit. `scripts/hf_publish.py` no longer calls `read_bytes()`. Proven live: a 30 MiB probe stored on `caasiyatnilab/kislap-lfs-probe` with a Hub sha256 equal to the local one. Tests: `tests/test_hf_hub.py` (18). |
| **P2** | medium | **FIXED** | `HfHub.parent_commit()` reads the head sha and `commit()` puts it in the NDJSON header. An empty repo (404) commits without a parent. Tests: `test_commit_names_its_parent`, `test_empty_repo_commits_without_a_parent`. |
| **P3** | high | **FIXED** | `kernel_output` follows `nextPageToken` to the end and concatenates the pages; a file entry without a `url` is an error. Tests: `tests/test_protocol_fixes.py` (P3 class, 4 tests). |
| **P4** | high | **FIXED** (A33) | `_download_file`: chunked writes, an HTTP `Range` resume, and an explicit `Content-Length` check. Tests: `tests/test_kaggle_download.py` (4). |
| **P5** | high | **FIXED** | `pilot_data/prepare.py` shuffles each source with a fixed seed and assigns **whole documents** to validation; a document that does not fit the remaining quota goes wholly to training. Per-source quotas and the EOS separator are retained. |
| **P6** | high | **FIXED** | `tokenizer_loss/run.py` builds a **stratified** validation split with an EOS separator. |
| **P7** | high | **FIXED** (A32) | `pilot_train/train_pilot.py` resolves the data directory by **vocabulary match**, refuses an explicit missing path, and finds validation only as a child of the selected root. Tests: `tests/test_pilot_train_data.py` (20). |
| **P8** | high | **FIXED** | `bundle_sources` refuses an absolute path or a `../` escape, and scans both the modules and the main code for credentials without printing the value. Tests: P8 class, 6 tests. |
| **P9** | medium | **FIXED** | `_request` classifies a failure as `unreachable-unsent` (nothing written: safe to retry) or `unreachable-sent` (may have been applied: raised). `push_kernel` passes `idempotent=False`. Reads keep the old behaviour. Tests: P9 class, 3 tests. |
| **P10** | medium | **FIXED** | `_request_once` catches `http.client.HTTPException`, so a truncated API response uses the transient path. Tests: P10 class, 2 tests. |
| **P11** | medium | **FIXED** | `bundle_sources` prepends a manifest (sha256 of the payload, bundler version, module count) and exports `KISLAP_BUNDLE_SHA`/`KISLAP_BUNDLE_VERSION`. `pretrain.py` logs them at start and writes them into `latest.pt`. `verify_bundle()` detects a tampered body. Tests: P11 class, 7 tests. |
| **P12** | low | **FIXED** | `bakeoff.py` shuffles each group with `SEED = 1337` before taking the 5% holdout, so the slice is not a contiguous tail block. |
| **P13** | low | **OPEN** | `urlopen(..., timeout=...)` remains a per-socket timeout; there is still no monotonic end-to-end deadline. The LFS PUT has its own `transfer_timeout` (600 s) but that is a bound, not a deadline. |


**One extra observation, not in the original report:** `bakeoff.py:27` uses
`os.system` with a string built by joining package names. The names come
from a fixed in-repo list, so it is not exploitable today, but it is a
shell-string build in a repo whose own rule is "never a shell string built
by concatenation" — it is carried into the security track as a finding.

**Net:** 10 of 13 findings are open (4 high), 3 are closed by fixes that
landed after the report was written. The report's reasoning and evidence
were checked and hold up; its status column needed this pass.

---

## Proposed regression tests

The names and assertions below follow the style of `tests/test_hf_hub.py` and
`tests/test_kaggle_api.py`. Kernel helpers that need `datasets`/`torch` should
also be exercised in the remote selftest, as required by
`AGENTS.md:16-18`.

| Finding | Proposed test | Required assertion |
|---|---|---|
| P1 | `test_upload_large_file_uses_preupload_lfs_and_lfs_file_commit` | With a stub Hub, assert the exact preupload request, LFS batch OID/size, one streamed PUT to the returned href, and a final NDJSON `lfsFile` line with no base64 content. |
| P1 | `test_upload_large_file_does_not_call_read_bytes` | Patch `Path.read_bytes` to fail; a path-based upload of a file above the inline cap still succeeds. |
| P2 | `test_commit_ndjson_includes_parent_commit` | The first NDJSON line's header value contains the SHA returned by the revision endpoint. |
| P2 | `test_lost_commit_response_reconciles_instead_of_committing_twice` | A timeout after a server-side success followed by a stale-parent response results in one commit POST and a successful reconciled result. |
| P3 | `test_kernel_output_follows_next_page_token` | Two stub pages produce two requests; the second contains the first response's `nextPageToken`, and both files are downloaded. |
| P3 | `test_kernel_output_rejects_wrong_file_shape` | A `/kernels/files`-style entry (`name`, no `url`) raises `KaggleApiError`, rather than yielding `None` or being silently skipped. |
| P4 | `test_download_output_streams_blob_in_bounded_chunks` | A fake multi-chunk response is written to disk without `resp.read()` being called without a bound. |
| P4 | `test_failed_stream_removes_partial_output` | An exception in the middle of a download leaves no final destination file. |
| P5 | `test_pilot_val_and_train_documents_are_disjoint` | A document crossing the old token boundary appears in only one split. |
| P5 | `test_pilot_val_contains_every_source_quota` | With two stub sources, each has non-zero validation tokens and the configured share is respected. |
| P5 | `test_pilot_shuffles_before_applying_budget` | The mocked streaming dataset records `shuffle(seed=...)` before iteration/take; the seed is stable across runs. |
| P6 | `test_tokenizer_loss_val_contains_english_filipino_code_and_math` | With a small corpus, all four groups contribute validation tokens. |
| P6 | `test_tokenizer_loss_split_is_document_disjoint_and_has_eos` | The boundary document occurs in only one split and every document ends with the tokenizer's EOS ID. |
| P7 | `test_find_shards_prefers_kislap_pilot_data_mount` | With both pilot-data and a larger unrelated attachment, the pilot-data root is selected. |
| P7 | `test_find_shards_never_selects_val_directory` | A tree containing only `val/val_00000.bin` returns no train directory. |
| P7 | `test_find_val_dir_is_child_of_selected_data_root` | For `/kaggle/input/notebooks/o/kislap-pilot-data`, the result is `.../kislap-pilot-data/val`, never `/kaggle/input/notebooks/o/val`. |
| P8 | `test_bundle_rejects_path_outside_repository` | An absolute path and a `../` path both raise before any source is embedded. |
| P8 | `test_bundle_rejects_credential_shaped_source` | A temporary module containing a credential-pattern value is rejected and the credential text is absent from the error/output. |
| P9 | `test_push_kernel_is_not_blindly_retried_after_5xx` | One ambiguous 5xx causes one push POST unless an explicit reconciliation path succeeds. |
| P10 | `test_incomplete_read_on_api_request_is_retried` | A status endpoint that sends a short `Content-Length` once is retried and then returns JSON successfully. |
| P11 | `test_trainer_rejects_unexpected_data_manifest_hash` | A manifest with a different shard hash aborts before model construction. |
| P12 | `test_bakeoff_holdout_is_sampled_across_source` | The holdout contains documents from the beginning and end of a stub source and excludes every training document. |
| P13 | `test_request_deadline_stops_slow_reader` | A mocked clock past the end-to-end deadline raises before the read completes. |

## Primary evidence used

- Context7 `/huggingface/huggingface_hub`, current Python source:
  `_commit_api.py` (`_fetch_upload_modes`, `_prepare_commit_payload`,
  `_send_commit`), `lfs.py` (`post_lfs_batch_info`, `lfs_upload`), and
  `constants.py` (`REPO_TYPES_URL_PREFIXES`).
- Context7 `/huggingface/datasets`, current streaming documentation and API
  semantics for `shuffle`, `take`, `skip`, and `with_format`.
- DeepWiki `Kaggle/kaggle-api`, current kernel SDK models and implementations
  for `kernels_push`, `kernels_status`, `kernels_output`, output pagination,
  and the distinction between session output and saved-file listing.
- Repository live-run evidence:
  `artifacts/kaggle-kislap-pilot-train/output/kislap-pilot-train.log:2-3` for
  the notebook mount layout and `artifacts/kislap-pilot-data/meta.json:4-9` for
  the recorded train/validation sizes.
- Repository standards/spec: `AGENTS.md`, `CONTRIBUTING.md`, and ADRs 0002 and
  0003.
