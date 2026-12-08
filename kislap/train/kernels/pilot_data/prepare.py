# Kislap data prep (Kaggle CPU kernel, internet on).
#
# Streams a mixed corpus (English / Filipino / code / math), tokenizes with the
# pinned shipping tokenizer, and writes uint16 .bin shards + meta.json for
# pretrain.py. This is both the pilot builder and the 1B-token corpus builder
# for the real run: set KISLAP_TARGET_TOKENS (default 1e9).
#
# Upgrades over the pilot version (Phase B, 2026-12-02):
# - **Interleaved sources**: a weighted scheduler draws batches across all
#   sources, so every written shard carries the corpus mixture instead of a
#   block of one source (the shard-order risk the audit flagged for the real
#   run). Streams themselves stay buffer-shuffled (audit P5).
# - **Decontamination**: any *training* document sharing a 13-token shingle
#   with the eval passages (Belebele tgl/ceb test — the verified-schema eval
#   sets) is dropped, with the counts recorded in meta.json — the same
#   polynomial hash and n the bench kernel uses, so the bench's later pass
#   should find ~zero. The numpy↔stdlib hash equivalence is proven at
#   start-up on this machine.
# - **Tokenizer SHA pinning** (like the parity kernel): a silently updated
#   Hub file must not poison a multi-hour corpus build.
# - **FineWeb2-HQ-Plus** (top-10% quality per language via an XLM-R
#   classifier) joins the Filipino side as the quality tier.
# - **Horizontal slicing** (2026-12-06): KISLAP_JOB_INDEX/KISLAP_JOB_COUNT
#   split the build by *source* round-robin — disjoint, same mixture, no
#   over-read. See the comment above JOB_INDEX for why not byte ranges.
#
# Requires the kislap.data.corpus bundle:
#   python3 scripts/kaggle_run.py pilot_data --bundle kislap/data/corpus.py
import hashlib
import json
import os
import sys
import time
import urllib.request
from array import array

try:
    import datasets  # noqa: F401
    import numpy as np
    from tokenizers import Tokenizer
except ImportError:
    os.system(sys.executable + " -m pip install --quiet datasets numpy tokenizers")
    import datasets  # noqa: F401
    import numpy as np
    from tokenizers import Tokenizer

from kislap.data.corpus import (
    NGRAM,
    ShingleSet,
    WeightedInterleaver,
    resolve_quotas,
    slice_mix,
)

try:
    # One source of truth for the pinned artifact (audit 14, "Tokenizer
    # desync"): the same sha the tokenizer-parity kernel checks and the
    # same one the local parity fixture records.
    from kislap.config import TOKENIZER_SHA256 as _CONFIG_TOKENIZER_SHA
except ImportError:  # pragma: no cover — standalone kernel run
    _CONFIG_TOKENIZER_SHA = (
        "5e8267ac007fd2d42e502a2e719bea2e9c0019d50dbcdfa3b919689e2da7bdf2")

TOKENIZER_URL = os.environ.get(
    "KISLAP_TOKENIZER_URL",
    "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe32k.json",
)
# Pinned (ADR 0006 winner). A mismatch fails the kernel: rebuilding 1B tokens
# against a different vocabulary than every downstream gate expects is the
# A32 failure class at maximum cost.
TOKENIZER_SHA256 = os.environ.get("KISLAP_TOKENIZER_SHA", _CONFIG_TOKENIZER_SHA)
WORKDIR = os.environ.get("KISLAP_WORKDIR", "/kaggle/working")
SHARD_TOKENS = int(os.environ.get("KISLAP_SHARD_TOKENS", "100000000"))  # ~200 MB
TARGET_TOKENS = int(os.environ.get("KISLAP_TARGET_TOKENS", "1000000000"))
VAL_TOKENS = int(os.environ.get("KISLAP_VAL_TOKENS", "5000000"))
# ---- horizontal slicing ---------------------------------------------------
#
# One runner cannot use a whole GPU box's worth of bandwidth, and a 4B-token
# build is a multi-hour download. So the build is split across runners by
# **source**, round-robin: job ``j`` of ``n`` handles ``MIX[j::n]``. Two
# properties follow from that, and both are the point:
#
#   * **no overlap.** Every source belongs to exactly one job, so no document
#     is tokenized twice and no document is skipped. (Byte-range slicing of a
#     sequential stream cannot do this: job j has to download everything
#     before its start offset, so n jobs over-read the corpus (n-1)/2 times.)
#   * **same mixture.** A job's quota is its sources' share of the global
#     target, so the union of all jobs reproduces MIX exactly.
#
# Per-source shards are safe for training because ``ShardLoader`` draws a
# random shard per window **weighted by that shard's token count** (audit F4):
# the mixture a batch sees is the token mix even when the last shard of a
# slice is a short residue. (The audit's "shard order" risk is about a
# sequential reader, which this loader never is.)
JOB_INDEX = int(os.environ.get("KISLAP_JOB_INDEX", "0"))
JOB_COUNT = int(os.environ.get("KISLAP_JOB_COUNT", "1"))
#: Shard filename prefix. One job keeps the historical names; a sliced build
#: tags every file with its job so a merged upload directory cannot collide.
SHARD_PREFIX = "" if JOB_COUNT == 1 else f"j{JOB_INDEX}_"
# A source that delivers less than this fraction of its quota is treated as
# broken (renamed, gated, truncated) and fails the kernel.
MIN_SOURCE_RATIO = float(os.environ.get("KISLAP_MIN_SOURCE_RATIO", "0.5"))
# How many rows the per-stream shuffle buffers (audit P5).
#
# Default **0** (off): the buffer is a file cache in disguise — it pulls
# `buffer_size` rows ahead through the parquet reader and an 8 GB decoded
# file stays resident, which is what killed five English runners (audit C6).
# A source whose files are known to be small can opt back in with
# KISLAP_SHUFFLE_BUFFER=10000; the trainer's window shuffle still mixes a
# slice built with the buffer off.
SHUFFLE_BUFFER = int(os.environ.get("KISLAP_SHUFFLE_BUFFER", "0"))
SEED = int(os.environ.get("KISLAP_SEED", "1337"))

# (group, dataset, config, share). Filipino totals 20% across four sources —
# crawl diversity (fineweb-2, HLPT, c4) plus the FineWeb2-HQ-Plus quality
# tier (top-10% of fineweb-2 fil by an XLM-R quality classifier).
MIX = [
    ("english", "HuggingFaceFW/fineweb-edu", "sample-100BT", 0.50),
    ("filipino", "HuggingFaceFW/fineweb-2", "fil_Latn", 0.12),
    ("filipino", "epfml/FineWeb2-HQ-Plus", "fil_Latn", 0.04),
    ("filipino", "MaAIos/HLPT2.0-filipino-subset", None, 0.02),
    ("filipino", "MaAIos/c4-filipino-subset", None, 0.02),
    ("code", "codeparrot/codeparrot-clean", None, 0.25),
    ("math", "open-web-math/open-web-math", None, 0.05),
]

# Eval sets the training documents must be decontaminated against.
#
# Belebele passages (tgl + ceb) are the primary probe: real FLORES-derived
# Filipino/Cebuano text with a stable parquet schema. The bench protocol's
# "XNLI-fil" slot turned out to reference a dataset that does not exist
# (facebook/xnli has no Filipino config), and NewsPH-NLI is a loading-script
# dataset that datasets>=3 refuses to load — so the NLI eval text is
# decontaminated at *bench* time instead, where the bench probes the finished
# train shards itself and reports n_dropped_decontam (its own protocol rule).
# Every entry is (name, dataset, config, text_field) — a single plain column.
EVAL_SOURCES = [
    ("belebele_tgl", "facebook/belebele", "tgl_Latn", "flores_passage"),
    ("belebele_ceb", "facebook/belebele", "ceb_Latn", "flores_passage"),
]


def log(**kw):
    print(json.dumps(kw), flush=True)


def library_versions() -> dict:
    """The reader/tokenizer versions that produced this slice.

    ``meta.json`` is the corpus's provenance, and until now it did not say
    *which* ``datasets`` built the shards. That matters: the one change that
    killed five runners (audit C6) was a streaming-buffer behaviour change
    between ``datasets`` versions, and the workflow installs the reader
    unpinned. Recording it makes a rebuild comparable instead of hopeful.
    """
    from importlib import metadata
    out = {}
    for name in ("datasets", "tokenizers", "numpy", "pyarrow", "huggingface-hub"):
        try:
            out[name] = metadata.version(name)
        except Exception:  # noqa: BLE001 — a missing package is not an error
            out[name] = None
    return out


def resources() -> dict:
    """RSS and free disk in MB — the two ways a runner dies without saying so.

    A hosted runner does not log "out of memory": the agent is killed and the
    step ends at ``The runner has received a shutdown signal``. Recording the
    numbers on every progress line turns that silence into a curve, which is
    the difference between a diagnosis and a guess. Never raises.
    """
    out = {}
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    out["rss_mb"] = int(line.split()[1]) // 1024
                    break
    except (OSError, IndexError, ValueError):
        pass
    try:
        st = os.statvfs(WORKDIR)
        out["disk_free_mb"] = st.f_bavail * st.f_frsize // (1024 * 1024)
    except OSError:
        pass
    # Arrow's pool is the difference between "the parquet reader is holding
    # 15 GB" and "Python objects are holding 15 GB"; the fix is opposite.
    try:
        import pyarrow as pa

        out["arrow_mb"] = pa.total_allocated_bytes() // (1024 * 1024)
    except Exception:  # noqa: BLE001 — instrumentation must never fail
        pass
    return out


def _np_shingle_hashes(ids, n=NGRAM):
    """Vectorised polynomial hash — the bench kernel's implementation."""
    a = np.asarray(ids, dtype=np.uint64)
    length = len(a) - n + 1
    if length <= 0:
        return np.empty(0, dtype=np.uint64)
    base = np.uint64(1_000_003)
    out = np.zeros(length, dtype=np.uint64)
    for j in range(n):
        out = out * base + a[j : j + length]
    return out


def check_hash_equivalence(rng) -> None:
    """The numpy hash must equal the stdlib reference on this machine.

    The decontamination probe (numpy, hot path) and the bench's shingles are
    the same definition; if the two implementations ever diverge, the corpus
    would be built against the wrong hash. Fail the kernel loudly.
    """
    from kislap.data.corpus import shingle_hashes

    for trial in range(8):
        length = int(rng.integers(0, 600))
        ids = [int(x) for x in rng.integers(0, 1 << 16, size=length)]
        want = shingle_hashes(ids)
        got = _np_shingle_hashes(ids).tolist()
        assert got == want, (
            f"shingle hash divergence (numpy vs stdlib) on trial {trial}: "
            f"{len(got)} vs {len(want)} hashes"
        )


def iter_texts(dataset, config, text_keys=("text", "content", "code")):
    """Yield raw text from a streaming dataset (buffer-shuffled, audit P5).

    Failure is fatal: a source that cannot be loaded would silently remove a
    language from the corpus and the run would still report a number.
    """
    try:
        ds = datasets.load_dataset(dataset, config, split="train", streaming=True)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"cannot stream {dataset} (config={config!r}): {type(e).__name__}: {e}"
        ) from e
    if SHUFFLE_BUFFER <= 0:
        # The buffer shuffle is a *file* cache in disguise: to yield one row
        # it pulls `buffer_size` rows ahead through the parquet reader, and an
        # 8 GB decoded file stays resident. On a 16 GB runner that ends as
        # "the runner has received a shutdown signal" with no OOM line, which
        # cost five attempts to diagnose. Sources whose parquet files are
        # ~2 GB run with KISLAP_SHUFFLE_BUFFER=0; the trainer's window
        # shuffle still mixes the slice.
        log(event="shuffle_disabled", dataset=dataset,
            reason="KISLAP_SHUFFLE_BUFFER<=0")
    else:
        try:
            ds = ds.shuffle(seed=SEED, buffer_size=SHUFFLE_BUFFER)
        except Exception as e:  # noqa: BLE001
            log(event="shuffle_unavailable", dataset=dataset,
                reason=f"{type(e).__name__}: {e}")
    for row in ds:
        for k in text_keys:
            v = row.get(k)
            if isinstance(v, str) and v:
                yield v
                break


def build_eval_shingles(tok) -> ShingleSet:
    """Tokenize the eval sets into a shingle set (the decontamination probe).

    Non-streaming on purpose: the eval sets are tiny (a few thousand docs)
    and must be complete before the first training document is written.
    """
    index = ShingleSet(n=NGRAM)
    for name, dataset, config, field in EVAL_SOURCES:
        try:
            ds = datasets.load_dataset(dataset, config, split="test")
        except Exception as e:  # noqa: BLE001
            log(event="fatal", reason="eval_source_failed", dataset=dataset,
                config=config, error=f"{type(e).__name__}: {e}")
            raise SystemExit(2)
        n_docs = 0
        texts = []
        for row in ds:
            texts.append(row[field])
        for chunk_start in range(0, len(texts), 256):
            for enc in tok.encode_batch(
                texts[chunk_start : chunk_start + 256]
            ):
                index.add_ids(enc.ids)
        n_docs = len(texts)
        log(event="eval_indexed", source=name, docs=n_docs)
    log(event="eval_shingles", count=len(index))
    return index


def main() -> int:
    import random

    t0 = time.monotonic()
    # An unvalidated env int is a config error that presents as a hang:
    # SHARD_TOKENS=0 makes `buf[:0]` empty and `flush_shard()` return
    # immediately, so the shard loop spins until the 350-minute job timeout
    # with no log line (audit F6).
    if SHARD_TOKENS <= 0:
        log(event="fatal", error=f"KISLAP_SHARD_TOKENS={SHARD_TOKENS} must be > 0")
        return 2
    if TARGET_TOKENS <= 0 or VAL_TOKENS < 0:
        log(event="fatal", error="KISLAP_TARGET_TOKENS must be > 0 and "
                                 "KISLAP_VAL_TOKENS >= 0")
        return 2
    # A fresh GitHub runner has no /kaggle/working, and urlretrieve does not
    # create its destination. Kaggle always has the directory; the workflow
    # passes KISLAP_WORKDIR into a checkout that does not.
    os.makedirs(WORKDIR, exist_ok=True)
    mix, target_tokens, val_tokens = slice_mix(
        MIX, JOB_INDEX, JOB_COUNT, TARGET_TOKENS, VAL_TOKENS
    )
    log(event="start", target_tokens=target_tokens, val_tokens=val_tokens,
        job_index=JOB_INDEX, job_count=JOB_COUNT,
        sources=[m[1] for m in mix],
        tokenizer_url=TOKENIZER_URL, seed=SEED,
        shuffle_buffer=SHUFFLE_BUFFER, versions=library_versions())

    tok_path = os.path.join(WORKDIR, "tokenizer.json")
    urllib.request.urlretrieve(TOKENIZER_URL, tok_path)
    with open(tok_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if sha != TOKENIZER_SHA256:
        log(event="fatal", error="tokenizer sha mismatch",
            expected=TOKENIZER_SHA256, got=sha)
        return 2
    tok = Tokenizer.from_file(tok_path)
    vocab = tok.get_vocab_size()
    log(event="tokenizer", vocab=vocab, sha256=sha[:16])
    if vocab > 65535:
        log(event="fatal", error=f"vocab {vocab} does not fit uint16")
        return 2

    rng = random.Random(SEED)
    check_hash_equivalence(np.random.default_rng(SEED))
    log(event="hash_equivalence_ok", ngram=NGRAM)
    eval_index = build_eval_shingles(tok)
    if len(eval_index) == 0:
        log(event="fatal", error="eval shingle index is empty — "
                                 "refusing to build an uncontaminated corpus blind")
        return 2
    # Hot path: per-document probing with the vectorised hash (the stdlib
    # reference proved equal just above). Pure-Python shingling of every
    # training document would cost hours at 1B tokens; numpy costs minutes.
    eval_hash_set = set(eval_index.hashes)

    def doc_contaminated(ids) -> bool:
        return any(int(h) in eval_hash_set
                   for h in _np_shingle_hashes(ids).tolist())

    quotas = resolve_quotas(mix, target_tokens, val_tokens)
    eos_id = tok.token_to_id("<|eos|>")
    if eos_id is None:
        # Without EOS, every document runs into the next one with no
        # boundary and the corpus is quietly worse; the pinned tokenizer has
        # `<|eos|>` = 2, so a missing one means the wrong file was built
        # against (audit F5).
        log(event="fatal", error="tokenizer has no <|eos|> token")
        return 2

    sources = []
    for q in quotas:
        sources.append({
            **q,
            "stream": None,  # opened lazily, so a bad source name fails fast
            "opened": False,
            "done": False,
            "got": 0,
            "val_got": 0,
            "val_open": True,  # validation takes whole documents only
            "docs": 0,
            "contaminated": 0,
            "batch_texts": [],
            "batch_bytes": 0,
        })

    shard_idx = 0
    buf = array("H")
    val_buf = array("H")
    shard_counts = []
    written_tokens = 0

    def flush_shard():
        nonlocal shard_idx, buf, written_tokens
        if not buf:
            return
        path = os.path.join(WORKDIR, f"train_{SHARD_PREFIX}{shard_idx:05d}.bin")
        with open(path, "wb") as f:
            buf.tofile(f)
        shard_counts.append(len(buf))
        log(event="shard", path=os.path.basename(path), tokens=len(buf))
        shard_idx += 1
        written_tokens += len(buf)
        buf = array("H")

    def add_ids(ids):
        nonlocal buf
        buf.extend(ids)
        while len(buf) >= SHARD_TOKENS:
            head, rest = buf[:SHARD_TOKENS], buf[SHARD_TOKENS:]
            buf = head
            flush_shard()
            buf = rest

    def draw_batch(src) -> None:
        """Pull ~8 MB of text from one source and process it."""
        if src["stream"] is None:
            src["stream"] = iter_texts(src["dataset"], src["config"])
            src["opened"] = True
        batch, bbytes = src["batch_texts"], src["batch_bytes"]
        for text in src["stream"]:
            batch.append(text)
            bbytes += len(text.encode("utf-8"))
            if bbytes >= 8_000_000:
                break
        else:
            src["done"] = True  # stream exhausted
        if not batch:
            return
        encs = tok.encode_batch(batch)
        src["batch_texts"], src["batch_bytes"] = [], 0
        for text, enc in zip(batch, encs):
            ids = enc.ids
            if eos_id is not None:
                ids = ids + [eos_id]  # documents must not run together
            if not ids:
                continue
            # Hold out whole documents into the per-source validation quota
            # (audit P5). Validation is exempt from decontamination: it is a
            # perplexity holdout, not a benchmark.
            if src["val_open"] and src["val_got"] < src["val_quota"]:
                if len(ids) <= src["val_quota"] - src["val_got"]:
                    val_buf.extend(ids)
                    src["val_got"] += len(ids)
                    continue
                src["val_open"] = False
            if src["got"] >= src["quota"]:
                break
            if len(ids) >= NGRAM and doc_contaminated(ids):
                src["contaminated"] += 1
                continue
            add_ids(ids)
            src["got"] += len(ids)
            src["docs"] += 1
        # Quota satisfied — take the source out of the schedule without
        # reading the rest of its stream (an interleaved corpus does not
        # need the tail, and fineweb-edu's is enormous).
        if src["got"] >= src["quota"]:
            src["done"] = True

    interleaver = WeightedInterleaver(
        [int(q["quota"]) for q in quotas], rng
    )
    while True:
        i = interleaver.next_index()
        if i == -1:
            break
        src = sources[i]
        if src["done"]:
            interleaver.retire(i)
            continue
        before = src["got"]
        try:
            draw_batch(src)
        except Exception as e:  # noqa: BLE001
            # A stream that dies mid-read is the old fail-loud rule: the
            # corpus would silently lose a language, so the kernel fails —
            # but with the structured fatal event, not a bare traceback.
            log(event="fatal", reason="source_failed", dataset=src["dataset"],
                config=src["config"], error=f"{type(e).__name__}: {e}")
            return 2
        # credit the *delta*: the scheduler weighs remaining quota, and
        # crediting the cumulative total would zero a source after one batch.
        interleaver.credit(i, src["got"] - before)
        if src["done"]:
            # stream exhausted early (retire; the under-delivery check
            # reports the shortfall) or quota exactly met — either way this
            # source must leave the schedule.
            interleaver.retire(i)
        log(event="progress", dataset=src["dataset"], tokens=src["got"],
            quota=src["quota"], val=src["val_got"], contaminated=src["contaminated"],
            **resources())

    flush_shard()
    val_dir = os.path.join(WORKDIR, "val")
    os.makedirs(val_dir, exist_ok=True)
    val_path = os.path.join(val_dir, f"val_{SHARD_PREFIX}00000.bin")
    with open(val_path, "wb") as f:
        val_buf.tofile(f)
    log(event="val_shard", path=f"val/val_{SHARD_PREFIX}00000.bin",
        tokens=len(val_buf))

    total_contaminated = 0
    for src in sources:
        quota = src["quota"]
        # A source that delivered far less than its quota is broken (renamed,
        # gated, truncated). Fail loudly instead of training on a wrong mix.
        if quota > 0 and src["got"] < quota * MIN_SOURCE_RATIO:
            log(event="fatal", reason="source_underdelivered",
                dataset=src["dataset"], tokens=src["got"], quota=quota,
                ratio=round(src["got"] / max(1, quota), 3))
            return 2
        total_contaminated += src["contaminated"]

    meta = {
        "tokenizer_url": TOKENIZER_URL,
        "tokenizer_sha256": sha,
        "vocab_size": vocab,
        # Which library build produced these tokens. The streaming reader is
        # the thing that decides how a shard is assembled, and its behaviour
        # has changed across major versions (audit C6 was a buffer-size change
        # in `datasets>=3`); without this line a rebuild cannot be compared to
        # the build it is meant to reproduce (audit C13).
        "versions": library_versions(),
        # The other half of C13: which shuffle setting built these shards.
        # The 4B corpus was built with 0 (off) because the buffer is what
        # killed five English runners; a rebuild at the old default would
        # produce a different document order under the same tokenizer SHA.
        "shuffle_buffer": SHUFFLE_BUFFER,
        "target_tokens": target_tokens,
        "global_target_tokens": TARGET_TOKENS,
        "job_index": JOB_INDEX,
        "job_count": JOB_COUNT,
        "written_tokens": written_tokens,
        "val_tokens": len(val_buf),
        "shards": shard_counts,
        "seed": SEED,
        "ngram": NGRAM,
        "decontaminated_docs": total_contaminated,
        "sources": [
            {k: v for k, v in src.items()
             if k in ("group", "dataset", "config", "share", "quota",
                      "val_quota", "got", "val_got", "docs", "contaminated")}
            for src in sources
        ],
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    # ``meta.json`` is the contract every downstream tool reads (the pilot
    # trainer's vocab hint, the bench), so it is always written. A sliced
    # build also writes an unambiguous per-job file, so that merging the
    # slices into one directory does not let one job's meta stand in for all.
    with open(os.path.join(WORKDIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    if JOB_COUNT > 1:
        with open(os.path.join(WORKDIR, f"meta_j{JOB_INDEX}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    log(event="done", written_tokens=written_tokens, shards=len(shard_counts),
        val_tokens=len(val_buf), decontaminated_docs=total_contaminated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
