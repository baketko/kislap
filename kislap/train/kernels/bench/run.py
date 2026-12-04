# Kislap bench runner (Kaggle GPU kernel, internet on).
#
# Scores a Kislap checkpoint on teacher-forced tasks and writes bench.json +
# bench.md. NO generation: every score is an argmax over candidate
# continuations under one forward pass, so this needs no inference server and
# no stop conditions.
#
# Protocol + anti-gaming rules: docs/audit/06-bench.md (frozen 2026-11-25).
# Every score published without a decontamination count is not a result.
#
# Requires the kislap.data.corpus bundle (the stdlib shingle-hash reference
# the equivalence assert pins to):
#   python3 scripts/kaggle_run.py bench --gpu \
#     --bundle kislap/config.py,kislap/data/corpus.py,kislap/train/model_torch.py
#
# Inputs (Kaggle datasets attached via --kernel-source):
#   /kaggle/input/<...>/latest.pt     the checkpoint (pretrain.py's format:
#                                     {"model", "muon", "adamw", "scaler",
#                                      "step", "tokens", "config"})
#   /kaggle/input/<...>/*.bin         uint16 token shards (train + val/)
# The tokenizer is fetched from the HF Hub by name.
import glob
import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
import torch

from kislap.config import KislapConfig
from kislap.train.model_torch import KislapTorch

WORK = "/kaggle/working"
TOKENIZER_BASE = "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main"
SEED = 1337
NGRAM = 13
# Number of windows sampled from our own held-out val shard for cloze scoring.
CLOZE_WINDOWS = 200
CLOZE_WINDOW = 1024


def log(**kw):
    print(json.dumps(kw), flush=True)


def _ensure_deps():
    import importlib.util

    missing = [m for m in ("datasets", "tokenizers") if importlib.util.find_spec(m) is None]
    if missing:
        os.system(f"{sys.executable} -m pip install --quiet " + " ".join(missing))


_ensure_deps()
from datasets import load_dataset  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------


def find_checkpoint():
    """Pick the checkpoint to score — deterministically, and visibly.

    Failure mode 12 of the project: "a blind 'largest directory wins' —
    selection must be explicit and deterministic". The old version took
    whatever glob returned first, so attaching two runs silently scored a
    random one. The rule is now: ``latest.pt`` wins; otherwise the most
    recently modified checkpoint; ties broken by path so the order never
    depends on the filesystem.
    """
    candidates = []
    for pattern in ("/kaggle/input/**/*.pt", "/kaggle/working/**/*.pt"):
        for path in glob.glob(pattern, recursive=True):
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = 0.0
            candidates.append((path, mtime))
    if not candidates:
        return None
    latest = [c for c in candidates if os.path.basename(c[0]) == "latest.pt"]
    pool = latest or candidates
    pool.sort(key=lambda c: (-c[1], c[0]))
    return pool[0][0]


def download_checkpoint(dest_dir):
    """Fetch the checkpoint named by the environment, with a sha256 pin.

    A ladder row's checkpoint lives in that run's kernel output, which the
    next push overwrites — the bench cannot rely on an attached copy. The
    honest route is the same one the resume smoke proved: stream from the
    published HF file, verify the pinned sha256, refuse anything else.
    Both variables are required: a URL without a digest would score
    whatever the network returned, which is exactly the "selection must be
    explicit and deterministic" rule.
    """
    import hashlib

    url = os.environ.get("KISLAP_CKPT_URL", "")
    want = os.environ.get("KISLAP_CKPT_SHA256", "")
    if not url or not want:
        return None
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, "latest.pt")
    log(event="checkpoint_download", url=url.split("?")[0])
    tmp = path + ".tmp"
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            fh.write(chunk)
    got = h.hexdigest()
    if got != want:
        os.unlink(tmp)
        raise SystemExit(
            f"checkpoint sha256 mismatch: want {want}, got {got} — refusing "
            "to score an artifact whose provenance does not match")
    os.replace(tmp, path)
    log(event="checkpoint_download_ok", sha256=got, bytes=os.path.getsize(path))
    return path


def find_val_shards():
    """uint16 shards that look like a held-out val split."""
    hits = []
    for path in glob.glob("/kaggle/input/**/*.bin", recursive=True):
        if "val" in path.lower():
            hits.append(path)
    return sorted(hits)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tokenizer(name):
    path = os.path.join(WORK, f"{name}.json")
    if not os.path.exists(path):
        urllib.request.urlretrieve(f"{TOKENIZER_BASE}/{name}.json", path)
    return Tokenizer.from_file(path)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


def load_model(ckpt_path, device):
    # weights_only=True: the checkpoint holds tensors and primitives only
    # (see pretrain.py) — a hostile .pt must not be able to execute code.
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg_dict = state.get("config")
    if not cfg_dict:
        raise SystemExit("checkpoint has no saved config — cannot rebuild the model")
    cfg = KislapConfig(**cfg_dict)
    model = KislapTorch(cfg)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, cfg, state


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------


def choice_logprobs(model, tok, prompt, choices, device, batch_size=8):
    """Summed and byte-normalised logprob of each choice given the prompt.

    Sequences that do not fit the model's context are handled explicitly:
    the *choice* is never cut (a truncated choice would be scored on text
    the model never saw), the prompt is truncated from the left instead, and
    a choice longer than the whole context is cut on the right with the
    scored length reduced to what actually fits. The old code truncated the
    concatenation and kept the original continuation length, which scored
    prompt tokens as if they were the answer.
    """
    prompt_ids = tok.encode(prompt).ids
    max_len = int(model.cfg.max_seq_len)
    seqs, conts = [], []
    for choice in choices:
        choice_ids = tok.encode(choice).ids
        if not choice_ids:
            choice_ids = tok.encode(" ").ids
        if len(choice_ids) >= max_len:
            choice_ids = choice_ids[: max_len - 1]
        room = max_len - len(choice_ids)
        head = prompt_ids[-room:] if room > 0 else []
        seqs.append(head + choice_ids)
        conts.append(len(choice_ids))
    out = []
    for start in range(0, len(seqs), batch_size):
        batch = seqs[start : start + batch_size]
        width = max(len(s) for s in batch)
        if width < 2:
            continue
        inp = torch.zeros((len(batch), width), dtype=torch.long)
        for i, s in enumerate(batch):
            inp[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        inp = inp.to(device)
        with torch.no_grad():
            logits, _ = model(inp)
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        for i, s in enumerate(batch):
            n_cont = conts[start + i]
            if n_cont <= 0 or len(s) < 2:
                out.append((-1e9, -1e9))
                continue
            # Position 0 has nothing to condition on, so a continuation that
            # starts there cannot be scored from its first token.
            first = max(1, len(s) - n_cont)
            if first >= len(s):
                out.append((-1e9, -1e9))
                continue
            total = 0.0
            for pos in range(first, len(s)):
                total += float(logprobs[i, pos - 1, s[pos]])
            out.append((total, total / max(1, len(s) - first)))
    return out


def score_mc(model, tok, items, device, template, task_name):
    """items: list of dicts with 'prompt', 'choices', 'answer' (index)."""
    raw_correct = 0
    norm_correct = 0
    scored = 0
    for it in items:
        choices = it["choices"]
        if len(choices) < 2:
            continue
        prompt = template.format(prompt=it["prompt"], choices="\n".join(choices))
        scored += 1
        scores = choice_logprobs(model, tok, prompt, choices, device)
        raw_idx = max(range(len(scores)), key=lambda i: scores[i][0])
        norm_idx = max(range(len(scores)), key=lambda i: scores[i][1])
        raw_correct += int(raw_idx == it["answer"])
        norm_correct += int(norm_idx == it["answer"])
    if not scored:
        return {"task": task_name, "n_items": 0, "accuracy": None, "accuracy_norm": None}
    return {
        "task": task_name,
        "n_items": scored,
        "accuracy": round(raw_correct / scored, 4),
        "accuracy_norm": round(norm_correct / scored, 4),
    }


def score_cloze(model, tok, shard_paths, device):
    """bits/byte and next-token accuracy on our own held-out val shard."""
    ids = []
    for path in shard_paths:
        raw = np.fromfile(path, dtype=np.uint16)
        ids.append(raw)
        if sum(len(a) for a in ids) >= CLOZE_WINDOWS * CLOZE_WINDOW:
            break
    if not ids:
        return {"task": "own_cloze", "n_items": 0, "bits_per_byte": None}
    flat = np.concatenate(ids)[: CLOZE_WINDOWS * CLOZE_WINDOW]
    windows = flat.reshape(-1, CLOZE_WINDOW)
    total_nll = 0.0
    total_tokens = 0
    correct = 0
    for row in windows:
        inp = torch.tensor(row[:-1].astype(np.int64), dtype=torch.long).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _ = model(inp)
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        target = torch.tensor(row[1:].astype(np.int64), device=device)
        picked = logprobs.argmax(dim=-1)
        correct += int((picked == target).sum())
        total_nll += float(-logprobs[0, torch.arange(len(target), device=device), target].sum())
        total_tokens += len(target)
    # bytes: decode the same windows and measure UTF-8 length
    sample = windows[: min(20, len(windows))]
    text = tok.decode([int(t) for t in sample.reshape(-1).tolist()])
    n_bytes = len(text.encode("utf-8"))
    n_tok = int(sum(len(w) for w in sample))
    bpb = None
    if n_bytes > 0 and total_tokens > 0:
        bpb = round((total_nll / total_tokens) / np.log(2) / (n_bytes / n_tok), 4)
    return {
        "task": "own_cloze",
        "n_items": int(len(windows)),
        "tokens": total_tokens,
        "bytes_per_token": round(n_bytes / max(1, n_tok), 4),
        "bits_per_byte": bpb,
        "next_token_accuracy": round(correct / max(1, total_tokens), 4),
    }


# ---------------------------------------------------------------------------
# decontamination
# ---------------------------------------------------------------------------


def _shingle_hashes(ids, n=NGRAM):
    """Rolling hashes of every n-gram of a uint16 id array (vectorised).

    Polynomial hash h[i] = sum_j a[i+j] * base**(n-1-j) mod 2**64. Computed
    with n vectorised multiply-adds, not a Python loop: the training corpus is
    ~1e9 tokens and a Python loop over that would take hours.

    This is one of TWO numpy copies of the same definition (the corpus
    builder's decontamination probe is the other), both pinned to the stdlib
    reference in kislap/data/corpus.shingle_hashes: main() asserts the
    equivalence on this machine at start-up, so a drift in either copy fails
    the run instead of silently scoring against a different corpus hash.
    """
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
    """This kernel's numpy hash must equal the stdlib reference.

    The bench decontaminates its eval items against the training shards with
    THIS hash; the corpus builder decontaminated the corpus with its own
    numpy copy, pinned to the stdlib reference. If the two numpy copies ever
    drift, the bench would probe with a different hash than the corpus was
    cleaned with — the decontamination counts would be silently meaningless.
    """
    from kislap.data.corpus import shingle_hashes

    for trial in range(8):
        length = int(rng.integers(0, 600))
        ids = [int(x) for x in rng.integers(0, 1 << 16, size=length)]
        want = shingle_hashes(ids)
        got = _shingle_hashes(ids).tolist()
        assert got == want, (
            f"shingle hash divergence (bench numpy vs stdlib) on trial {trial}: "
            f"{len(got)} vs {len(want)} hashes"
        )


def decontaminate(texts, train_shards, tok, n=NGRAM, chunk=1_000_000):
    """Drop eval texts whose n-gram shingles appear in the training shards.

    One vectorised pass over the training data: the eval side is small, so it
    is held in memory as a hash set, and the training side is streamed in
    chunks and probed against it.
    """
    if not train_shards or not texts:
        return list(texts), 0

    per_text = []
    hash_to_texts = {}
    for i, text in enumerate(texts):
        ids = np.array(tok.encode(text).ids, dtype=np.uint16)
        hashes = _shingle_hashes(ids, n)
        per_text.append(hashes)
        for h in hashes.tolist():
            hash_to_texts.setdefault(h, []).append(i)
    if not hash_to_texts:
        return list(texts), 0
    eval_hashes = np.fromiter(hash_to_texts.keys(), dtype=np.uint64, count=len(hash_to_texts))

    contaminated = [False] * len(texts)
    for path in train_shards:
        raw = np.fromfile(path, dtype=np.uint16)
        for start in range(0, len(raw), chunk):
            block = raw[start : start + chunk + n - 1]
            hashes = _shingle_hashes(block, n)
            if len(hashes) == 0:
                continue
            hit = np.isin(hashes, eval_hashes)
            if hit.any():
                for h in hashes[hit].tolist():
                    for i in hash_to_texts.get(h, ()):
                        contaminated[i] = True
        if all(contaminated):
            break
    keep = [text for text, bad in zip(texts, contaminated) if not bad]
    return keep, len(texts) - len(keep)


# ---------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------

MC_TEMPLATE = "{prompt}\n{choices}\nAnswer:"


def build_belebele(tok, config, limit=None):
    """Belebele MCQ from the dataset's real schema.

    Columns are ``flores_passage``, ``question``, ``mc_answer1..4`` and the
    1-indexed string ``correct_answer_num``. The original version read a
    ``prompt``/``choices``/``answer`` schema that does not exist — the bench
    had never been run until 2026-12-02, which is how that survived. The
    decontamination text is the passage only: it is the FLORES-derived prose
    that could appear in a crawl; the questions are Belebele-authored.
    """
    ds = load_dataset("facebook/belebele", config)["test"]
    items = []
    texts = []
    for row in ds:
        choices = [row[f"mc_answer{i}"] for i in range(1, 5)]
        prompt = row["flores_passage"] + "\n" + row["question"]
        items.append({
            "prompt": prompt,
            "choices": choices,
            "answer": int(row["correct_answer_num"]) - 1,
        })
        texts.append(row["flores_passage"])
    return items, texts


def main() -> int:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(event="start", torch=torch.__version__, device=device)

    # Pin the decontamination hash to the stdlib reference before scoring
    # anything (see check_hash_equivalence — the corpus builder runs the same
    # assert, so both sides of the "bench should find ~zero" guarantee are
    # machine-checked on the machine that runs them).
    check_hash_equivalence(np.random.default_rng(SEED))
    log(event="hash_equivalence_ok", ngram=NGRAM)

    ckpt = find_checkpoint()
    if not ckpt:
        ckpt = download_checkpoint("/kaggle/working/ckpt")
    if not ckpt:
        log(event="error", message="no checkpoint found and no KISLAP_CKPT_URL set")
        return 3
    log(event="checkpoint", path=ckpt, sha256=sha256_file(ckpt))

    model, cfg, state = load_model(ckpt, device)
    tok_name = os.environ.get("KISLAP_TOKENIZER", "")
    if not tok_name:
        # Infer from the model vocabulary — but only when we actually know it.
        # The old silent fallback (unknown vocab → bpe48k) would score a
        # checkpoint against a mismatched vocabulary: exactly the A32 failure
        # class pilot_train's resolver refuses. Fail loudly instead.
        tok_name = {32000: "bpe32k", 48000: "bpe48k", 64000: "bpe64k"}.get(cfg.vocab_size)
        if not tok_name:
            raise SystemExit(
                f"cannot infer a tokenizer for vocab {cfg.vocab_size}: "
                "set KISLAP_TOKENIZER=<name> explicitly"
            )
    tok = load_tokenizer(tok_name)
    tok.save(os.path.join(WORK, "bench_tok.json"))
    log(event="model", params=model.num_params(), vocab=cfg.vocab_size, tokenizer=tok_name)

    val_shards = find_val_shards()
    train_shards = [
        p
        for p in sorted(glob.glob("/kaggle/input/**/*.bin", recursive=True))
        if p not in val_shards
    ]
    results = []

    # 1. our own held-out cloze (no decontamination needed: it IS our holdout)
    if val_shards:
        results.append(score_cloze(model, tok, val_shards, device))
    else:
        log(event="warn", message="no val shards found — skipping cloze")

    # 2. Belebele: Filipino (tgl_Latn) + Cebuano (ceb_Latn) as negative control
    for cfg_name, task in (("tgl_Latn", "belebele_tgl"), ("ceb_Latn", "belebele_ceb")):
        try:
            items, texts = build_belebele(tok, cfg_name)
            keep, dropped = decontaminate(texts, train_shards, tok)
            kept = set(keep)
            items = [it for it, tx in zip(items, texts) if tx in kept]
            row = score_mc(model, tok, items, device, MC_TEMPLATE, task)
            row["n_dropped_decontam"] = dropped
            row["dataset"] = "facebook/belebele"
            row["config"] = cfg_name
            results.append(row)
        except Exception as e:  # noqa: BLE001
            log(event="task_failed", task=task, error=f"{type(e).__name__}: {e}")

    # 3. Filipino NLI — recorded as unavailable, loudly.
    # The frozen protocol's "XNLI-fil" references a dataset that does not
    # exist (facebook/xnli has no Filipino config), and NewsPH-NLI is a
    # loading-script dataset that datasets>=3 refuses to load. The slot is
    # filled by the Batayan NLI integration (Phase C).
    results.append({
        "task": "nli_fil",
        "status": "unavailable",
        "dataset": "-",
        "reason": "facebook/xnli has no 'fil' config; NewsPH-NLI is "
                  "loading-script-based (datasets>=3 incompatible); "
                  "Batayan NLI integration pending",
    })

    artifact = {
        "model": {
            "checkpoint_sha256": sha256_file(ckpt),
            "checkpoint_path": ckpt,
            "step": int(state.get("step", 0)),
            "tokens": int(state.get("tokens", 0)),
            "config": cfg.__dict__ if hasattr(cfg, "__dict__") else {},
            "tokenizer_id": tok_name,
            "vocab_size": cfg.vocab_size,
            "params": model.num_params(),
        },
        "seed": SEED,
        "ngram": NGRAM,
        "tasks": results,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(WORK, "bench.json"), "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2, ensure_ascii=False)

    lines = [
        "# Kislap bench",
        "",
        f"checkpoint `{os.path.basename(ckpt)}` | tokenizer `{tok_name}` | seed {SEED}",
        "",
        "| task | dataset | items | decontam dropped | metric | value |",
        "|---|---|---:|---:|---|---:|",
    ]
    for row in results:
        if row.get("status") == "unavailable":
            lines.append(
                f"| {row.get('task')} | {row.get('dataset', '-')} | - | - | "
                f"UNAVAILABLE | {row.get('reason', '')} |"
            )
            continue
        value = row.get("accuracy")
        if value is None:
            value = row.get("bits_per_byte")
            metric = "bits/byte"
        else:
            metric = "acc"
            if row.get("accuracy_norm") is not None:
                value = f"{value} (norm {row['accuracy_norm']})"
        lines.append(
            f"| {row.get('task')} | {row.get('dataset', 'own')} | {row.get('n_items', 0)} | "
            f"{row.get('n_dropped_decontam', 0)} | {metric} | {value} |"
        )
    with open(os.path.join(WORK, "bench.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log(event="done", elapsed_s=artifact["elapsed_s"])
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
