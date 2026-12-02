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
import random
import sys
import time
import urllib.request
from array import array
from dataclasses import asdict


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
# Validation windows per eval. The decision rule is a 0.5% bpb margin, so the
# estimate must be wide enough to resolve it (see docs/audit/02-numerics.md).
VAL_BATCHES = int(os.environ.get("KISLAP_VAL_BATCHES", "16"))
SEED = int(os.environ.get("KISLAP_SEED", "1337"))
# Every candidate is solved onto this parameter budget (parameter parity).
TARGET_PARAMS = int(os.environ.get("KISLAP_TARGET_PARAMS", "52932352"))
# A source that delivers less than this fraction of its quota is broken.
MIN_SOURCE_RATIO = float(os.environ.get("KISLAP_MIN_SOURCE_RATIO", "0.5"))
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
    """Yield raw text from a streaming dataset.

    Failure is fatal: a source that cannot be loaded would silently remove a
    language from the corpus and the bake-off would still report a number.
    """
    try:
        ds = datasets.load_dataset(dataset, config, split="train", streaming=True)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"cannot stream {dataset} (config={config!r}): {type(e).__name__}: {e}"
        ) from e
    for row in ds:
        for k in text_keys:
            v = row.get(k)
            if isinstance(v, str) and v:
                yield v
                break


def collect_corpus():
    """Collect the corpus **per group** so the validation split can mirror it.

    Keeping the groups separate is what makes a fair held-out set possible:
    a single prefix would be pure English (the first group in the mix), which
    measures tokenization on the easiest language only.
    """
    groups = []
    for group, dataset, config, share in MIX:
        mb = CORPUS_MB * share
        got = 0.0
        texts = []
        try:
            for t in iter_texts(dataset, config):
                texts.append(t)
                got += len(t.encode("utf-8")) / 1e6
                if got >= mb:
                    break
        except Exception as e:  # noqa: BLE001
            log(event="fatal", reason="source_failed", dataset=dataset,
                error=f"{type(e).__name__}: {e}")
            raise SystemExit(2)
        if got < mb * MIN_SOURCE_RATIO:
            log(event="fatal", reason="source_underdelivered", dataset=dataset,
                mb=round(got, 1), quota_mb=round(mb, 1))
            raise SystemExit(2)
        # Seeded document shuffle (audit P12). Streaming order is arbitrary —
        # often crawl-snapshot or length order — so taking validation from the
        # head of the stream (the pre-fix behavior) made the deciding
        # experiment's val slice a biased sample. Shuffling per group with a
        # fixed seed makes the split unbiased and reproducible, and identical
        # for every candidate: the groups are collected once, up front.
        random.Random(SEED).shuffle(texts)
        log(event="collected", group=group, dataset=dataset, mb=round(got, 1))
        groups.append({"group": group, "dataset": dataset, "share": share, "texts": texts})
    total = sum(len(t.encode("utf-8")) for g in groups for t in g["texts"]) / 1e6
    log(event="corpus", docs=sum(len(g["texts"]) for g in groups), mb=round(total, 1))
    return groups


def tokenize_candidate(tok, groups, out_dir):
    """Tokenize, with a **stratified** held-out split (same mix as training).

    Per group: documents arrive pre-shuffled (seeded, audit P12 — see
    ``collect_corpus``), the first ``VAL_TOKENS*share`` tokens become
    validation and the next ``TRAIN_TOKENS*share`` become training, so the
    val slice is a random sample of the group rather than a prefix of the
    stream. Documents are separated by EOS, so the token stream is the same
    shape the shipping pipeline produces.
    """
    os.makedirs(os.path.join(out_dir, "val"), exist_ok=True)
    val_ids, train_ids = array("H"), array("H")
    val_bytes = 0
    eos_id = tok.token_to_id("<|eos|>")
    per_group = []
    for g in groups:
        share = g["share"]
        val_quota = max(1, int(VAL_TOKENS * share))
        train_quota = max(1, int(TRAIN_TOKENS * share))
        g_val = 0
        g_train = 0
        mode = "val"
        batch, bbytes = [], 0
        for t in g["texts"]:
            batch.append(t)
            bbytes += len(t.encode("utf-8"))
            if bbytes < 8_000_000:
                continue
            for doc, enc in zip(batch, tok.encode_batch(batch)):
                ids = enc.ids
                if eos_id is not None:
                    ids = ids + [eos_id]  # documents must not run together
                if mode == "val":
                    val_ids.extend(ids)
                    val_bytes += len(doc.encode("utf-8"))
                    g_val += len(ids)
                    if g_val >= val_quota:
                        mode = "train"
                elif g_train < train_quota:
                    train_ids.extend(ids)
                    g_train += len(ids)
            batch, bbytes = [], 0
            if mode == "train" and g_train >= train_quota:
                break
        per_group.append({"group": g["group"], "dataset": g["dataset"],
                          "val_tokens": g_val, "train_tokens": g_train})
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
        "per_group": per_group,
    }


def pilot_config_for_vocab(vocab: int, target_params: int):
    """Pilot shape at this vocabulary, with the FFN solved to the same budget.

    The first bake-off compared tokenizers at a *fixed architecture*, which
    gave bpe64k +16.4M parameters (+31% of the pilot model) over bpe32k. A
    bpb win bought partly with capacity is not a tokenizer win. This builds
    every candidate on the same parameter budget, so the comparison is
    "what does this vocabulary buy per parameter" — the question the Nano
    decision actually asks.
    """
    from dataclasses import replace

    from kislap.config import KislapConfig

    base = KislapConfig.pilot()
    d, L, hd = base.dim, base.n_layers, base.head_dim
    kv_dim = base.n_kv_heads * hd
    attn = 2 * d * d + 2 * d * kv_dim
    norms = 2 * d + (2 * hd if base.use_qk_norm else 0)
    fixed = L * (attn + norms) + d * vocab + d
    per_row = 3 * d * L
    ffn = max(16, int(round(((target_params - fixed) / per_row) / 16.0)) * 16)
    return replace(base, vocab_size=vocab, ffn_hidden=ffn)


def train_candidate(name, data_dir, bpt, vocab, config_path=None):
    from kislap.train import pretrain

    argv = [
        "--data-dir", data_dir,
        "--val-data-dir", os.path.join(data_dir, "val"),
        "--out-dir", os.path.join(WORK, "run_" + name),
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
        "--val-batches", str(VAL_BATCHES),
        "--bytes-per-token", f"{bpt:.6f}",
        "--seed", str(SEED),
    ]
    if config_path:
        # Parameter-parity mode: the FFN width is solved per vocabulary so
        # every candidate sits on the same parameter budget. The config file
        # already carries the vocabulary — do not also pass --vocab-size.
        argv += ["--config-json", config_path]
    else:
        argv += ["--preset", "pilot", "--vocab-size", str(vocab)]
    buf = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, buf)):
        rc = pretrain.main(argv)
    val_bpb = None
    val_step = None
    val_loss = None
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
            val_step = obj.get("step")
            val_loss = obj.get("val_loss")
    return {"rc": rc, "val_bpb": val_bpb, "val_step": val_step, "val_loss": val_loss}


def write_report(results, status="running"):
    """Write the report **after every candidate**.

    A crash in the last candidate must not cost the whole experiment: the
    artifact on disk is the experiment's real product.
    """
    report = {
        "steps": STEPS,
        "corpus_mb": CORPUS_MB,
        "val_tokens": VAL_TOKENS,
        "train_tokens": TRAIN_TOKENS,
        "val_batches": VAL_BATCHES,
        "seed": SEED,
        "status": status,
        "results": results,
    }
    with open(os.path.join(WORK, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    lines = ["# Kislap tokenizer loss bake-off", "",
             f"steps={STEPS} corpus={CORPUS_MB}MB seed={SEED} status={status}", "",
             "| tokenizer | val_bpb | val step | bytes/token | vocab | params | val tokens | train tokens |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        lines.append(
            f"| {name} | {r.get('val_bpb')} | {r.get('val_step')} | {r.get('bytes_per_token')} | "
            f"{r.get('vocab')} | {r.get('params', '?'):,} | {r.get('val_tokens')} | {r.get('train_tokens')} |"
            if isinstance(r.get("params"), int)
            else f"| {name} | {r.get('val_bpb')} | {r.get('val_step')} | {r.get('bytes_per_token')} | "
                 f"{r.get('vocab')} | {r.get('params', '?')} | {r.get('val_tokens')} | {r.get('train_tokens')} |"
        )
    with open(os.path.join(WORK, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def main() -> int:
    t0 = time.monotonic()
    log(event="start", gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    groups = collect_corpus()

    results = {}
    write_report(results, status="running")
    for name, url in CANDIDATES:
        tok_path = os.path.join(WORK, f"{name}.json")
        try:
            urllib.request.urlretrieve(url, tok_path)
            tok = Tokenizer.from_file(tok_path)
        except Exception as e:  # noqa: BLE001
            log(event="tokenizer_failed", name=name, error=f"{type(e).__name__}: {e}")
            results[name] = {"error": f"tokenizer: {type(e).__name__}: {e}"}
            write_report(results, status="running")
            continue
        data_dir = os.path.join(WORK, "tokens", name)
        os.makedirs(data_dir, exist_ok=True)
        t1 = time.monotonic()
        vocab = tok.get_vocab_size()
        if vocab > 65535:
            log(event="tokenizer_skipped", name=name, error=f"vocab {vocab} does not fit uint16")
            results[name] = {"error": "vocab does not fit uint16"}
            write_report(results, status="running")
            continue
        try:
            stats = tokenize_candidate(tok, groups, data_dir)
            stats["tokenize_s"] = round(time.monotonic() - t1, 1)
            log(event="tokenized", name=name, **stats)
            # Parameter parity: every candidate gets the same budget, with the
            # FFN width solved per vocabulary.
            cfg = pilot_config_for_vocab(vocab, TARGET_PARAMS)
            cfg_path = os.path.join(WORK, f"cfg_{name}.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(asdict(cfg), f, indent=2)
            stats["params"] = cfg.param_count()
            stats["ffn_hidden"] = cfg.ffn_hidden
            log(event="config", name=name, params=stats["params"], ffn=cfg.ffn_hidden)
            trained = train_candidate(name, data_dir, stats["bytes_per_token"], stats["vocab"],
                                      config_path=cfg_path)
            stats.update(trained)
        except Exception as e:  # noqa: BLE001
            # One candidate failing must not take the others down with it.
            log(event="candidate_failed", name=name, error=f"{type(e).__name__}: {e}")
            stats.setdefault("vocab", vocab)
            stats["error"] = f"{type(e).__name__}: {e}"
        stats["total_s"] = round(time.monotonic() - t1, 1)
        results[name] = stats
        log(event="candidate_done", name=name, **stats)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        write_report(results, status="running")

    lines = write_report(results, status="done")
    print("\n".join(lines))
    log(event="done", elapsed_s=round(time.monotonic() - t0, 1))
    failed = [n for n, r in results.items() if not r.get("val_bpb")]
    if failed:
        log(event="incomplete", candidates=failed)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
