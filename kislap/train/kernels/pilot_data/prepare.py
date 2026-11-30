# Kislap pilot data prep (Kaggle CPU kernel, internet on).
#
# Streams a mixed corpus (English / Filipino / code / math), tokenizes with the
# baked-off tokenizer, and writes uint16 .bin shards + meta.json for pretrain.py.
#
# The tokenizer is downloaded from HF Hub (public repo) — set TOKENIZER_URL
# after the tokenizer bake-off picks a winner and scripts/hf_publish.py uploads it.
import json
import os
import sys
import time
import urllib.request
from array import array

try:
    import datasets  # noqa: F401
    from tokenizers import Tokenizer
except ImportError:
    os.system(sys.executable + " -m pip install --quiet datasets tokenizers")
    import datasets  # noqa: F401
    from tokenizers import Tokenizer

TOKENIZER_URL = os.environ.get(
    "KISLAP_TOKENIZER_URL",
    "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe64k.json",
)
WORKDIR = "/kaggle/working"
SHARD_TOKENS = 100_000_000  # ~200 MB per shard (uint16)
TARGET_TOKENS = int(os.environ.get("KISLAP_TARGET_TOKENS", "1000000000"))
VAL_TOKENS = 4_000_000
# A source that delivers less than this fraction of its quota is treated as
# broken (renamed, gated, truncated) and fails the kernel.
MIN_SOURCE_RATIO = float(os.environ.get("KISLAP_MIN_SOURCE_RATIO", "0.5"))

# (group, dataset, config, token share) — intel §5.4 mix, pilot scale.
MIX = [
    ("english", "HuggingFaceFW/fineweb-edu", "sample-100BT", 0.50),
    ("filipino", "HuggingFaceFW/fineweb-2", "fil_Latn", 0.10),
    ("filipino", "MaAIos/HLPT2.0-filipino-subset", None, 0.05),
    ("filipino", "MaAIos/c4-filipino-subset", None, 0.05),
    ("code", "codeparrot/codeparrot-clean", None, 0.25),
    ("math", "open-web-math/open-web-math", None, 0.05),
]


def log(**kw):
    print(json.dumps(kw), flush=True)


# How many rows the streaming shuffle buffers. Big enough to break the
# source's original ordering, small enough for a free Kaggle T4.
SHUFFLE_BUFFER = int(os.environ.get("KISLAP_SHUFFLE_BUFFER", "10000"))


def iter_texts(dataset, config, text_keys=("text", "content", "code"), seed=1337):
    """Yield raw text from a streaming dataset.

    A source that cannot be loaded is a **fatal** condition, not a warning:
    a silently missing dataset removes a language from the corpus and the
    run still reports success. The caller turns this into a failed kernel.

    The rows are **shuffled** with a fixed seed before the split is taken,
    so the validation set is not simply "the first documents of the
    stream" (audit finding P5: the split was order-biased).
    """
    try:
        ds = datasets.load_dataset(dataset, config, split="train", streaming=True)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"cannot stream {dataset} (config={config!r}): {type(e).__name__}: {e}"
        ) from e
    try:
        ds = ds.shuffle(seed=seed, buffer_size=SHUFFLE_BUFFER)
    except Exception as e:  # noqa: BLE001
        # A dataset that cannot shuffle is not a reason to fail the run,
        # but it must be visible: the split is then order-biased.
        log(event="shuffle_unavailable", dataset=dataset,
            reason=f"{type(e).__name__}: {e}")
    for row in ds:
        for k in text_keys:
            v = row.get(k)
            if isinstance(v, str) and v:
                yield v
                break


def main() -> int:
    t0 = time.monotonic()
    log(event="start", target_tokens=TARGET_TOKENS, tokenizer_url=TOKENIZER_URL)

    tok_path = os.path.join(WORKDIR, "tokenizer.json")
    urllib.request.urlretrieve(TOKENIZER_URL, tok_path)
    tok = Tokenizer.from_file(tok_path)
    vocab = tok.get_vocab_size()
    log(event="tokenizer", vocab=vocab, path=tok_path)
    if vocab > 65535:
        log(event="fatal", error=f"vocab {vocab} does not fit uint16")
        return 2

    shard_idx = 0
    buf = array("H")
    val_buf = array("H")
    counts = {}
    shard_counts = []
    written_tokens = 0
    eos_id = tok.token_to_id("<|eos|>")

    def flush_shard():
        nonlocal shard_idx, buf, written_tokens
        if not buf:
            return
        path = os.path.join(WORKDIR, f"train_{shard_idx:05d}.bin")
        with open(path, "wb") as f:
            buf.tofile(f)
        shard_counts.append(len(buf))
        log(event="shard", path=path, tokens=len(buf))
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

    for group, dataset, config, share in MIX:
        quota = int(TARGET_TOKENS * share)
        val_quota = int(VAL_TOKENS * share)
        got = 0
        val_got = 0
        val_open = True  # validation takes whole documents only
        batch_texts = []
        batch_bytes = 0
        try:
            stream = iter_texts(dataset, config)
            for text in stream:
                batch_texts.append(text)
                batch_bytes += len(text.encode("utf-8"))
                if batch_bytes < 8_000_000:
                    continue
                enc = tok.encode_batch(batch_texts)
                for e in enc:
                    ids = e.ids
                    if eos_id is not None:
                        ids = ids + [eos_id]  # documents must not run together
                    # Hold out the *same mix* for validation, per source —
                    # but **whole documents only**. Splitting a document
                    # put its prefix in validation and its suffix in
                    # training, which leaks the document across the split
                    # (audit finding P5). A document that does not fit in
                    # the remaining validation quota goes wholly to
                    # training, and validation is closed for this source.
                    if val_open and val_got < val_quota:
                        if len(ids) <= val_quota - val_got:
                            val_buf.extend(ids)
                            val_got += len(ids)
                            continue
                        val_open = False
                    if ids:
                        add_ids(ids)
                        got += len(ids)
                batch_texts, batch_bytes = [], 0
                if got >= quota:
                    break
        except Exception as e:  # noqa: BLE001
            log(event="fatal", reason="source_failed", dataset=dataset,
                config=config, error=f"{type(e).__name__}: {e}")
            return 2
        counts[group + ":" + dataset] = got
        # A source that delivered far less than its quota is broken (renamed,
        # gated, truncated). Fail loudly instead of training on a wrong mix.
        if quota > 0 and got < quota * MIN_SOURCE_RATIO:
            log(event="fatal", reason="source_underdelivered", dataset=dataset,
                tokens=got, quota=quota, ratio=round(got / max(1, quota), 3))
            return 2
        log(event="source_done", dataset=dataset, tokens=got, val_tokens=val_got, quota=quota)

    flush_shard()
    val_dir = os.path.join(WORKDIR, "val")
    os.makedirs(val_dir, exist_ok=True)
    val_path = os.path.join(val_dir, "val_00000.bin")
    with open(val_path, "wb") as f:
        val_buf.tofile(f)
    log(event="val_shard", path=val_path, tokens=len(val_buf))
    meta = {
        "tokenizer_url": TOKENIZER_URL,
        "vocab_size": vocab,
        "target_tokens": TARGET_TOKENS,
        "written_tokens": written_tokens,
        "val_tokens": len(val_buf),
        "shards": shard_counts,
        "source_tokens": counts,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    with open(os.path.join(WORKDIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log(event="done", written_tokens=written_tokens, shards=len(shard_counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
