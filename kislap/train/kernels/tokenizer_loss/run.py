# Kislap tokenizer loss bake-off (Kaggle GPU kernel, internet on).
#
# Trains the 53M pilot briefly under each candidate tokenizer on the SAME text
# and compares vocabulary-invariant bits/byte on a held-out slice.
# Uses the bundled kislap modules (kaggle_run.py --bundle ...).
import contextlib
import importlib.util
import io
import json
import os
import sys
import time
import urllib.request
from array import array


def _ensure_deps() -> None:
    """Install only missing deps, then import (Kaggle ships datasets/torch)."""
    missing = [m for m in ("datasets", "tokenizers") if importlib.util.find_spec(m) is None]
    if missing:
        os.system(f"{sys.executable} -m pip install --quiet " + " ".join(missing))


_ensure_deps()

import datasets  # noqa: E402
import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

CANDIDATES = [
    ("bpe32k", "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe32k.json"),
    ("bpe48k", "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe48k.json"),
    ("bpe64k", "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe64k.json"),
    ("bpe48k_nopretok", "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe48k_nopretok.json"),
]
MIX = [
    ("english", "HuggingFaceFW/fineweb-edu", "sample-100BT", 0.50),
    ("filipino", "HuggingFaceFW/fineweb-2", "fil_Latn", 0.10),
    ("filipino", "MaAIos/HLPT2.0-filipino-subset", None, 0.05),
    ("filipino", "MaAIos/c4-filipino-subset", None, 0.05),
    ("code", "codeparrot/codeparrot-clean", None, 0.25),
    ("math", "open-web-math/open-web-math", None, 0.05),
]
CORPUS_MB = int(os.environ.get("KISLAP_CORPUS_MB", "700"))
VAL_TOKENS = int(os.environ.get("KISLAP_VAL_TOKENS", "4000000"))
TRAIN_TOKENS = int(os.environ.get("KISLAP_TRAIN_TOKENS", "80000000"))
STEPS = int(os.environ.get("KISLAP_STEPS", "1000"))
_only = os.environ.get("KISLAP_TOKENIZERS", "")
if _only:
    # Cheap decisive re-runs: e.g. KISLAP_TOKENIZERS=bpe32k,bpe48k
    _wanted = {n.strip() for n in _only.split(",") if n.strip()}
    CANDIDATES = [c for c in CANDIDATES if c[0] in _wanted]
    if not CANDIDATES:
        raise SystemExit(f"no known tokenizer in {_only!r}")
WORK = "/kaggle/working"


def log(**kw):
    print(json.dumps(kw), flush=True)


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self._streams = streams

    def write(self, s):
        for st in self._streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self._streams:
            st.flush()


def iter_texts(dataset, config, text_keys=("text", "content", "code")):
    try:
        ds = datasets.load_dataset(dataset, config, split="train", streaming=True)
    except Exception as e:  # noqa: BLE001
        log(event="skip_source", dataset=dataset, error=f"{type(e).__name__}: {e}")
        return
    for row in ds:
        for k in text_keys:
            v = row.get(k)
            if isinstance(v, str) and v:
                yield v
                break


def collect_corpus():
    texts = []
    for group, dataset, config, share in MIX:
        mb = CORPUS_MB * share
        got = 0.0
        for t in iter_texts(dataset, config):
            texts.append(t)
            got += len(t.encode("utf-8")) / 1e6
            if got >= mb:
                break
        log(event="collected", group=group, dataset=dataset, mb=round(got, 1))
    total = sum(len(t.encode("utf-8")) for t in texts) / 1e6
    log(event="corpus", docs=len(texts), mb=round(total, 1))
    return texts


def tokenize_candidate(tok, texts, out_dir):
    os.makedirs(os.path.join(out_dir, "val"), exist_ok=True)
    val_ids, train_ids = array("H"), array("H")
    val_bytes = 0
    mode = "val"
    batch, bbytes = [], 0
    for t in texts:
        batch.append(t)
        bbytes += len(t.encode("utf-8"))
        if bbytes < 8_000_000:
            continue
        for doc, enc in zip(batch, tok.encode_batch(batch)):
            ids = enc.ids
            if mode == "val":
                val_ids.extend(ids)
                val_bytes += len(doc.encode("utf-8"))
                if len(val_ids) >= VAL_TOKENS:
                    mode = "train"
            elif len(train_ids) < TRAIN_TOKENS:
                train_ids.extend(ids)
        batch, bbytes = [], 0
        if mode == "train" and len(train_ids) >= TRAIN_TOKENS:
            break
    with open(os.path.join(out_dir, "val", "val_00000.bin"), "wb") as f:
        val_ids.tofile(f)
    with open(os.path.join(out_dir, "train_00000.bin"), "wb") as f:
        train_ids.tofile(f)
    bpt = val_bytes / max(1, len(val_ids))
    return {
        "val_tokens": len(val_ids),
        "train_tokens": len(train_ids),
        "bytes_per_token": round(bpt, 6),
        "vocab": tok.get_vocab_size(),
    }


def train_candidate(name, data_dir, bpt, vocab):
    from kislap.train import pretrain

    argv = [
        "--data-dir", data_dir,
        "--val-data-dir", os.path.join(data_dir, "val"),
        "--out-dir", os.path.join(WORK, "run_" + name),
        "--preset", "pilot",
        "--vocab-size", str(vocab),
        "--seq-len", "1024",
        "--batch-size", "8",
        "--grad-accum", "8",
        "--grad-checkpointing",
        "--steps", str(STEPS),
        "--warmup", "20",
        "--decay-ratio", "0.3",
        "--lr-matrix", "0.01",
        "--lr-other", "0.001",
        "--log-every", "50",
        "--save-every", "250",
        "--eval-every", "250",
        "--val-batches", "4",
        "--bytes-per-token", f"{bpt:.6f}",
        "--seed", "1337",
    ]
    buf = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, buf)):
        rc = pretrain.main(argv)
    val_bpb = None
    for line in buf.getvalue().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("event") == "val" and "val_bpb" in obj:
            val_bpb = obj["val_bpb"]
    return {"rc": rc, "val_bpb": val_bpb}


def main() -> int:
    t0 = time.monotonic()
    log(event="start", gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    texts = collect_corpus()

    results = {}
    for name, url in CANDIDATES:
        tok_path = os.path.join(WORK, f"{name}.json")
        try:
            urllib.request.urlretrieve(url, tok_path)
            tok = Tokenizer.from_file(tok_path)
        except Exception as e:  # noqa: BLE001
            log(event="tokenizer_failed", name=name, error=f"{type(e).__name__}: {e}")
            continue
        data_dir = os.path.join(WORK, "tokens", name)
        os.makedirs(data_dir, exist_ok=True)
        t1 = time.monotonic()
        vocab = tok.get_vocab_size()
        if vocab > 65535:
            log(event="tokenizer_skipped", name=name, error=f"vocab {vocab} does not fit uint16")
            continue
        stats = tokenize_candidate(tok, texts, data_dir)
        stats["tokenize_s"] = round(time.monotonic() - t1, 1)
        log(event="tokenized", name=name, **stats)
        trained = train_candidate(name, data_dir, stats["bytes_per_token"], stats["vocab"])
        torch.cuda.empty_cache()
        stats.update(trained)
        stats["total_s"] = round(time.monotonic() - t1, 1)
        results[name] = stats
        log(event="candidate_done", name=name, **stats)

    report = {"steps": STEPS, "corpus_mb": CORPUS_MB, "results": results}
    with open(os.path.join(WORK, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    lines = ["# Kislap tokenizer loss bake-off", "", f"steps={STEPS} corpus={CORPUS_MB}MB", "",
             "| tokenizer | val_bpb | bytes/token | vocab | val tokens | train tokens |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r.get('val_bpb')} | {r.get('bytes_per_token')} | {r.get('vocab')} | "
            f"{r.get('val_tokens')} | {r.get('train_tokens')} |"
        )
    with open(os.path.join(WORK, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    log(event="done", elapsed_s=round(time.monotonic() - t0, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
