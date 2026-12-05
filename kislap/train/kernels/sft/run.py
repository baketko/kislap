# Kislap supervised fine-tuning (Kaggle GPU kernel).
#
# Consumes the JSONL that generate_sft_traces.py writes — every line a
# trajectory dict produced by kislap.train.trace_factory and accepted by
# kislap.train.sft_examples — and fine-tunes on it with the SAME loop, the
# SAME schedule and the SAME resumable checkpoint format as pretraining.
# There is no second trainer to keep in sync: SFT is pretraining with a
# different data source and a much lower learning rate.
#
# Why the trajectories are rendered to text and not fed as tensors
# ----------------------------------------------------------------
# ``sft_examples.render`` writes the *exact* chat template the runtime
# speaks — the same role tokens, the same <|tool_call|> dialect, the same
# mode control block, produced by re-parsing with the runtime's own parser.
# That module exists to make a train/serve format drift impossible, so the
# kernel's job is to tokenize that text and nothing more. A kernel that
# built its own tensors from the trajectory dicts would be a second opinion
# on the wire format, which is exactly what the anti-slop bar forbids.
#
# Honest limits of a small corpus
# -------------------------------
# A few hundred trajectories will not make a 53M model an assistant. What
# SFT *can* do here is teach the *format* — that answers come after
# <|assistant|>, that tool calls are flat JSON inside the fence, that a
# turn ends at <|eos|>. Behaviour has to come from the pretrained weights
# (the 200M run) and the task mix, not from a handful of traces. The
# artifact records the corpus size next to every metric so nobody mistakes
# a format-fit for a capability.
import glob
import json
import os
import sys

sys.path.insert(0, "/kaggle/working")

WORK = "/kaggle/working"
# The tokenizer the corpus was built with (audit P11: nothing ties a
# checkpoint to its vocabulary unless the kernel says so).
TOKENIZER_URL = os.environ.get(
    "KISLAP_TOKENIZER_URL",
    "https://huggingface.co/Caasiyatnilab/kislap-tokenizers/resolve/main/bpe32k.json",
)
TOKENIZER_SHA256 = os.environ.get("KISLAP_TOKENIZER_SHA256", "")

# Defaults for a *format* fit on a small corpus: short, warm, and cheap
# enough to re-run after every corpus change. Override via the environment.
DEFAULT_STEPS = 400
DEFAULT_LR = 2e-5          # ~1/500 of the pretraining LR: SFT, not re-training
DEFAULT_SEQ_LEN = 1024     # the pilot's training length — do not exceed it
DEFAULT_BATCH = 4
DEFAULT_GRAD_ACCUM = 4


def log(**kw):
    print(json.dumps(kw), flush=True)


def _download_tokenizer(dest: str) -> str:
    import hashlib
    import urllib.request

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if not os.path.exists(dest):
        log(event="tokenizer_download", url=TOKENIZER_URL)
        urllib.request.urlretrieve(TOKENIZER_URL, dest)
    digest = hashlib.sha256(open(dest, "rb").read()).hexdigest()
    if TOKENIZER_SHA256 and digest != TOKENIZER_SHA256:
        raise SystemExit(f"tokenizer sha256 {digest} != pinned {TOKENIZER_SHA256}")
    log(event="tokenizer", path=dest, sha256=digest)
    return dest


def load_trajectories(paths):
    """Every trajectory dict from the JSONL files. Order is file order, so a
    run is reproducible from the file list alone."""
    out = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    log(event="skip_line", path=path, reason="invalid json")
                    continue
                if isinstance(record, dict) and record.get("text"):
                    out.append(record)
                else:
                    log(event="skip_line", path=path, reason="no rendered text")
    return out


def write_token_file(trajectories, path: str) -> int:
    """One UTF-8 text per trajectory, separated by a blank line.

    No EOS is appended here: ``render`` already ends every trajectory with
    the template's own ``<|eos|>``, and the tokenizer maps that special
    token to its id. A second EOS would be a document boundary the wire
    never sends.
    """
    seen = set()
    written = 0
    with open(path, "w", encoding="utf-8") as handle:
        for record in trajectories:
            text = record["text"]
            if text in seen:
                continue  # a repeated trajectory teaches the same tokens twice
            seen.add(text)
            handle.write(text + "\n\n")
            written += 1
    return written


def tokenize_file(text_path: str, tok, out_dir: str) -> list:
    """Tokenize each trajectory and write uint16 shards.

    One shard per trajectory keeps a window from spanning two documents: the
    training loop draws random windows, and a window that straddles a
    boundary would teach the model to predict one conversation's answer
    from another's question.
    """
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)
    documents = [d for d in open(text_path, encoding="utf-8").read().split("\n\n") if d.strip()]
    sizes = []
    for index, document in enumerate(documents):
        ids = tok.encode(document, add_special_tokens=False)
        if len(ids) < 8:
            log(event="skip_short", index=index, tokens=len(ids))
            continue
        array = np.array(ids, dtype=np.uint16)
        shard = os.path.join(out_dir, f"sft_{index:05d}.bin")
        array.tofile(shard)
        sizes.append(len(ids))
    log(event="shards_written", count=len(sizes), tokens=int(sum(sizes)))
    return sizes


def main() -> int:
    from kislap.train import pretrain

    data_dir = os.environ.get("KISLAP_SFT_DATA", "/kaggle/input/kislap-sft")
    if not os.path.isdir(data_dir):
        log(event="no_data", path=data_dir)
        return 2
    sources = sorted(glob.glob(os.path.join(data_dir, "**", "*.jsonl"), recursive=True))
    if not sources:
        log(event="no_jsonl", path=data_dir)
        return 2

    trajectories = load_trajectories(sources)
    log(event="trajectories", total=len(trajectories))
    if not trajectories:
        return 2

    # The classes that are supposed to be in the corpus, so an artifact can
    # say "this corpus is 100% terminal traces" instead of leaving it to be
    # inferred (audit P12: a silent mix is a mix nobody verified).
    classes = {}
    teachers = {}
    for record in trajectories:
        key = str(record.get("class", "unknown"))
        classes[key] = classes.get(key, 0) + 1
        teacher = str(record.get("teacher", "unknown"))
        teachers[teacher] = teachers.get(teacher, 0) + 1
    log(event="class_mix", mix=classes)
    log(event="teacher_mix", mix=teachers)

    text_path = os.path.join(WORK, "sft_corpus.txt")
    unique = write_token_file(trajectories, text_path)
    log(event="corpus_text", unique_documents=unique, duplicates_skipped=len(trajectories) - unique)

    tokenizer = _download_tokenizer(os.path.join(WORK, "tokenizer.json"))
    from kislap.data.tokenizer import Tokenizer

    tok = Tokenizer.from_file(tokenizer)
    shard_dir = os.path.join(WORK, "shards")
    sizes = tokenize_file(text_path, tok, shard_dir)
    if not sizes:
        log(event="no_shards")
        return 3

    total_tokens = int(sum(sizes))
    steps = int(os.environ.get("KISLAP_STEPS", DEFAULT_STEPS))
    # Never claim more epochs than the corpus can supply: steps are capped at
    # one epoch of the token budget so the artifact's tokens/step arithmetic
    # cannot silently describe a corpus that is not there.
    budget = total_tokens // (DEFAULT_BATCH * DEFAULT_SEQ_LEN * DEFAULT_GRAD_ACCUM)
    if budget > 0:
        steps = min(steps, budget)
    log(event="steps", steps=steps, corpus_tokens=total_tokens,
        min_epochs=round(steps * DEFAULT_BATCH * DEFAULT_SEQ_LEN * DEFAULT_GRAD_ACCUM
                         / max(1, total_tokens), 3))

    ckpt = os.environ.get("KISLAP_INIT_CKPT", "")
    argv = [
        "--data-dir", shard_dir,
        "--out-dir", os.path.join(WORK, "run"),
        "--preset", os.environ.get("KISLAP_PRESET", "pilot"),
        "--config-json", os.environ.get("KISLAP_CONFIG_JSON") or "",
        "--seq-len", str(int(os.environ.get("KISLAP_SEQ_LEN", DEFAULT_SEQ_LEN))),
        "--batch-size", os.environ.get("KISLAP_BATCH", str(DEFAULT_BATCH)),
        "--grad-accum", os.environ.get("KISLAP_GRAD_ACCUM", str(DEFAULT_GRAD_ACCUM)),
        "--steps", str(steps),
        "--warmup", os.environ.get("KISLAP_WARMUP", "20"),
        "--decay-ratio", os.environ.get("KISLAP_DECAY_RATIO", "0.3"),
        "--lr-matrix", os.environ.get("KISLAP_LR_MATRIX", str(DEFAULT_LR)),
        "--lr-other", os.environ.get("KISLAP_LR_OTHER", str(DEFAULT_LR)),
        "--seed", os.environ.get("KISLAP_SEED", "1337"),
        "--val-batches", os.environ.get("KISLAP_VAL_BATCHES", "8"),
        "--log-every", os.environ.get("KISLAP_LOG_EVERY", "10"),
        "--save-every", os.environ.get("KISLAP_SAVE_EVERY", "100"),
        "--eval-every", os.environ.get("KISLAP_EVAL_EVERY", "50"),
        "--bytes-per-token", os.environ.get("KISLAP_BYTES_PER_TOKEN", "3.5833"),
    ]
    if ckpt:
        argv += ["--init-from", ckpt]
    argv = [a for a in argv if a]
    log(event="argv", argv=argv)
    return pretrain.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())