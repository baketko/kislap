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
# A second data source: the authored reasoning seed
# -------------------------------------------------
# The teacher route (NIM -> generate_sft_traces.py) needs a working chat
# deployment, and when it is down the reasoning path has *no* measured data.
# So this kernel can also build its corpus from ``kislap.train.cot_seed``:
# procedurally generated arithmetic/rate/elimination problems whose answers
# are computed by the solver that writes the trace, rendered by the runtime's
# own template. No dataset upload, no credentials: same seed, same corpus,
# and the JSONL is written to the output so the artifact can be re-hashed.
#
# When that path runs, the kernel also *measures* the result on a disjoint
# holdout and writes ``reason_eval.json`` (kislap.train.reason_eval), so the
# claim "it can do a few reasoning steps" is a number with a denominator
# instead of a vibe. The grader separates a wrong answer from a truncated
# one; see that module.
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

# The authored seed defaults. Count is sized so one epoch is a few thousand
# documents (the generator's space is far larger); epochs is the only honest
# way to ask a small corpus for more optimizer steps, and it is logged.
#: Starting weights, pinned by the digest the Hub publishes (lfs.oid is the
#: sha256). A download that serves an HTML error page or a truncated file is
#: otherwise only discovered inside ``torch.load``, minutes into the run, with
#: an error that names the wrong thing. ``KISLAP_INIT_URL`` may point anywhere,
#: but only a pinned URL is *verified*; an unpinned one is logged with its
#: digest and reported as unverified.
PINNED_INIT = {
    "https://huggingface.co/Caasiyatnilab/kislap-pilot/resolve/main/"
    "pilot-base-200m/latest.pt": (
        489149579,
        "194658ef8499b0481e46c243d159a9ff6e19765273ca3789a4e0d1eb3120f691",
    ),
}

DEFAULT_COT_COUNT = 4000
DEFAULT_COT_SEED = 20261209
DEFAULT_COT_EPOCHS = 12
DEFAULT_EVAL_COUNT = 40


def log(**kw):
    print(json.dumps(kw), flush=True)


def _int_env(name: str, default) -> int:
    """An int from the environment, where an empty value means "unset".

    ``KISLAP_STEPS=`` (a Makefile variable that expanded to nothing) used to
    die in ``int("")`` inside a kernel that had already downloaded the corpus;
    the kernel treats "" as absent so a template with an unfilled slot runs
    with the default instead of failing at the wrong moment.
    """
    raw = os.environ.get(name, "")
    return int(raw) if str(raw).strip() else int(default)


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


# Tokens per written shard (R18). The loader drops every shard that cannot
# hold one full window (``arr.size > seq_len + 1``), so a corpus written one
# document per shard is untrainable whenever the documents are shorter than
# the context: every authored trace here is ~190 tokens and seq_len is 1024,
# and the first run that got past the argv bug died in the loader with
# "all shards too small". Packing keeps document order and the template's own
# <|eos|> between documents; a window may then straddle two boundaries, which
# is the standard trade for a corpus whose documents are shorter than the
# window. The alternative — one shard per document — cannot be trained at all.
SHARD_TOKENS = 65536


def tokenize_file(text_path: str, tok, out_dir: str,
                  shard_tokens: int = SHARD_TOKENS) -> list:
    """Tokenize the corpus and write packed uint16 shards.

    Documents are concatenated in order until a shard reaches ``shard_tokens``
    (or the corpus ends), so every shard is large enough for the loader to
    open a window on it. The token stream is unchanged by packing: the shards
    concatenated back together are exactly the documents in order.
    """
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)
    if shard_tokens < 2:
        raise ValueError("shard_tokens must be at least 2")
    documents = [d for d in open(text_path, encoding="utf-8").read().split("\n\n") if d.strip()]
    sizes = []
    buffer: list = []
    kept = 0

    def flush(tokens, index):
        array = np.array(tokens, dtype=np.uint16)
        shard = os.path.join(out_dir, f"sft_{index:05d}.bin")
        array.tofile(shard)
        sizes.append(int(array.size))

    for index, document in enumerate(documents):
        ids = tok.encode(document, add_special_tokens=False)
        if len(ids) < 8:
            log(event="skip_short", index=index, tokens=len(ids))
            continue
        kept += 1
        buffer.extend(ids)
        while len(buffer) >= shard_tokens:
            flush(buffer[:shard_tokens], len(sizes))
            del buffer[:shard_tokens]
    if buffer:
        flush(buffer, len(sizes))
    log(event="shards_written", count=len(sizes), tokens=int(sum(sizes)),
        documents=kept, shard_tokens=shard_tokens)
    return sizes


def windows_fit(sizes, seq_len) -> bool:
    """Would the trainer keep at least one shard?

    ``ShardLoader`` discards any shard with ``size <= seq_len + 1``, so a
    corpus can hold plenty of tokens and still be untrainable. Checking here
    turns that into a named event instead of a ValueError thirty seconds into
    a GPU session.
    """
    return any(int(s) > int(seq_len) + 1 for s in sizes)


def _count(values) -> dict:
    out = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return out


def _sha256(path: str) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_cot_corpus(count: int, seed: int, holdout_count: int):
    """Write the authored seed corpus and its disjoint holdout, and return them.

    The corpus is *generated from a seed*, not uploaded: the same seed must
    give the same bytes, so the JSONL's sha256 is a real provenance record
    and can be re-derived by anyone reading the log.
    """
    from kislap.train import cot_seed

    records = cot_seed.build_examples(count, seed=seed)
    held = cot_seed.holdout(holdout_count, exclude=records) if holdout_count else []
    path = os.path.join(WORK, "cot_seed.jsonl")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(cot_seed.as_jsonl(records))
    log(event="cot_corpus", path=path, sha256=_sha256(path),
        overlap=cot_seed.overlap(records, held), **cot_seed.summary(records))
    log(event="cot_holdout", count=len(held),
        kinds=_count(record["kind"] for record in held))
    return records, held


def check_checkpoint(path: str) -> None:
    """Refuse a file that is not a readable PyTorch zip, before torch sees it.

    ``torch.load`` on a corrupt or partially written checkpoint raises from
    inside the zip reader, and the traceback points at the trainer rather than
    at the download that produced the file.
    """
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if not names:
                raise SystemExit(f"checkpoint {path} is an empty archive")
            # The pickle is the part torch.load actually needs first.
            archive.read(names[0])
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 — any zip failure is the same answer
        raise SystemExit(f"checkpoint {path} is not a readable torch file "
                         f"({type(e).__name__}: {e}); the download was "
                         f"truncated or served the wrong bytes") from e


def progress_of(out_dir: str):
    """The step the trainer actually reached, from its own sidecar.

    The kernel calls ``pretrain.main`` in-process, so it cannot read the
    return value of a run that stopped early; ``progress.json`` is written by
    the trainer on every save and is the only honest source for the numbers
    the Hub sidecar will publish.
    """
    path = os.path.join(out_dir, "progress.json")
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return int(data["step"]), int(data["tokens"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _flag(flag: str, value) -> list:
    """A flag with its value, or neither of them.

    Dropping empty *values* from a finished list leaves the flag before them
    pointing at the next flag: the fourth attempt reached argparse with
    ``--config-json --seq-len 1024`` and died on "expected one argument"
    before training a single step. An omitted option and an empty one are
    different things to a parser, so they have to be decided here.
    """
    if value is None or str(value) == "":
        return []
    return [flag, str(value)]


def train_argv(shard_dir: str, out_dir: str, steps: int, ckpt: str = "") -> list:
    """The command line handed to ``pretrain.main``.

    Every option is a flag/value pair, built through :func:`_flag`, so no
    empty environment value can silently consume the next flag.
    """
    argv: list = []
    pairs = [
        ("--data-dir", shard_dir),
        ("--out-dir", out_dir),
        ("--preset", os.environ.get("KISLAP_PRESET", "pilot")),
        ("--config-json", os.environ.get("KISLAP_CONFIG_JSON") or ""),
        ("--seq-len", _int_env("KISLAP_SEQ_LEN", DEFAULT_SEQ_LEN)),
        ("--batch-size", _int_env("KISLAP_BATCH", DEFAULT_BATCH)),
        ("--grad-accum", _int_env("KISLAP_GRAD_ACCUM", DEFAULT_GRAD_ACCUM)),
        ("--steps", steps),
        ("--warmup", os.environ.get("KISLAP_WARMUP", "20")),
        ("--decay-ratio", os.environ.get("KISLAP_DECAY_RATIO", "0.3")),
        ("--lr-matrix", os.environ.get("KISLAP_LR_MATRIX", str(DEFAULT_LR))),
        ("--lr-other", os.environ.get("KISLAP_LR_OTHER", str(DEFAULT_LR))),
        ("--seed", os.environ.get("KISLAP_SEED", "1337")),
        ("--val-batches", os.environ.get("KISLAP_VAL_BATCHES", "8")),
        ("--log-every", os.environ.get("KISLAP_LOG_EVERY", "10")),
        ("--save-every", os.environ.get("KISLAP_SAVE_EVERY", "100")),
        ("--eval-every", os.environ.get("KISLAP_EVAL_EVERY", "50")),
        ("--bytes-per-token", os.environ.get("KISLAP_BYTES_PER_TOKEN", "3.5833")),
        ("--init-from", ckpt),
    ]
    for flag, value in pairs:
        argv += _flag(flag, value)
    return argv


def download_init(url: str, dest: str) -> str:
    """Fetch starting weights (a public Hub file) into ``dest``.

    SFT has to start from the pretrained weights: the 200M-token pilot is a
    language model with this vocabulary, and a random-init 53M model would be
    learning the alphabet and the chat template at the same time, which is a
    different (and much worse) experiment.

    The size floor is not decoration: a Hub URL that 404s or redirects to an
    HTML error page downloads *something*, and training from a 2 KB "file"
    with ``torch.load`` fails minutes later with a load error that names the
    wrong thing.
    """
    import urllib.request

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    log(event="init_download", url=url, dest=dest)
    urllib.request.urlretrieve(url, dest)
    size = os.path.getsize(dest)
    if size < 1_000_000:
        raise SystemExit(f"init checkpoint is only {size} bytes — the URL "
                         f"did not serve a checkpoint: {url}")
    check_checkpoint(dest)
    digest = _sha256(dest)
    pinned = PINNED_INIT.get(url)
    if pinned:
        want_bytes, want_digest = pinned
        if size != want_bytes or digest != want_digest:
            raise SystemExit(
                f"init checkpoint does not match its pin: got {size} bytes "
                f"sha256 {digest}, expected {want_bytes} bytes sha256 "
                f"{want_digest} (url {url})")
        log(event="init_checkpoint", path=dest, bytes=size, sha256=digest,
            verified=True)
    else:
        # Not a pin, so not a claim: the digest is logged so a reader can
        # check it against whatever they expected, and the event says so.
        log(event="init_checkpoint", path=dest, bytes=size, sha256=digest,
            verified=False)
    return dest


def eval_reason(held, ckpt: str, tokenizer_path: str, seq_len: int):
    """Score the trained checkpoint on the holdout, and write the JSON artifact.

    Greedy decoding (the sampler default) so the number is reproducible: a
    sampled eval would move between runs for reasons that are not the model.
    """
    if not os.path.exists(ckpt):
        # Checked before importing torch: a session with no checkpoint has
        # nothing to measure, and the skip must not look like a torch problem.
        log(event="eval_skip", reason="no checkpoint at that path", path=ckpt)
        return None

    import hashlib

    import torch

    from kislap.train import cot_seed, reason_eval
    from kislap.train.kv_cache import chat_model_from_checkpoint

    device = "cuda" if torch.cuda.is_available() else "cpu"
    chat = chat_model_from_checkpoint(
        ckpt, tokenizer_path, device,
        max_seq_len=seq_len,
        max_new_tokens=_int_env("KISLAP_EVAL_NEW_TOKENS", 320),
    )
    system = cot_seed.SYSTEM

    def generate(case):
        return chat([{"role": "system", "content": system},
                     {"role": "user", "content": case["task"]}])

    rows = reason_eval.run(held, generate)
    summary = reason_eval.summarize(rows)
    path = os.path.join(WORK, "reason_eval.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"checkpoint": ckpt,
                   "checkpoint_bytes": os.path.getsize(ckpt),
                   "system_sha256": hashlib.sha256(
                       system.encode("utf-8")).hexdigest(),
                   "summary": summary, "rows": rows}, handle, indent=1)
    log(event="reason_eval", path=path, **summary)
    # A few transcripts in the log, because "accuracy 0.32" with no example
    # of what the model actually said is not something a reader can sanity
    # check.
    for row in rows[:3]:
        log(event="eval_sample", kind=row.get("kind"),
            expected=row.get("expected"), answer=str(row.get("answer"))[:160],
            status=row.get("status"))
    return summary


def main() -> int:
    from kislap.train import pretrain

    data_dir = os.environ.get("KISLAP_SFT_DATA", "/kaggle/input/kislap-sft")
    sources = []
    if os.path.isdir(data_dir):
        sources = sorted(glob.glob(os.path.join(data_dir, "**", "*.jsonl"),
                                    recursive=True))

    held = []
    trajectories = []
    if sources:
        trajectories = load_trajectories(sources)
    else:
        count = _int_env("KISLAP_COT", DEFAULT_COT_COUNT)
        if count <= 0:
            log(event="no_data", path=data_dir,
                hint="set KISLAP_COT to build the authored seed corpus")
            return 2
        trajectories, held = build_cot_corpus(
            count,
            _int_env("KISLAP_COT_SEED", DEFAULT_COT_SEED),
            _int_env("KISLAP_EVAL_COUNT", DEFAULT_EVAL_COUNT),
        )
    if not sources and not trajectories:
        log(event="no_jsonl", path=data_dir)
        return 2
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

    # The starting weights are resolved *before* tokenization: a pinned URL
    # that 404s, or a download that does not match its digest, must fail in
    # minute one instead of after a twenty-minute tokenize pass that the
    # session cannot reuse.
    ckpt = os.environ.get("KISLAP_INIT_CKPT", "")
    init_url = os.environ.get("KISLAP_INIT_URL", "")
    if init_url and not ckpt:
        ckpt = download_init(init_url, os.path.join(WORK, "init.pt"))
    log(event="init", source="hf_url" if init_url else
        ("file" if ckpt else "scratch"), path=ckpt)

    text_path = os.path.join(WORK, "sft_corpus.txt")
    unique = write_token_file(trajectories, text_path)
    log(event="corpus_text", unique_documents=unique, duplicates_skipped=len(trajectories) - unique)

    tokenizer = _download_tokenizer(os.path.join(WORK, "tokenizer.json"))
    from kislap.data.tokenizer import Tokenizer

    tok = Tokenizer.from_file(tokenizer)
    shard_dir = os.path.join(WORK, "shards")
    seq_len = _int_env("KISLAP_SEQ_LEN", DEFAULT_SEQ_LEN)
    sizes = tokenize_file(text_path, tok, shard_dir)
    if not sizes:
        log(event="no_shards")
        return 3
    if not windows_fit(sizes, seq_len):
        # Named, actionable failure: the loader would discard every shard and
        # raise "all shards too small" after the model was already built.
        log(event="shards_too_small", shards=len(sizes), tokens=int(sum(sizes)),
            longest=int(max(sizes)), seq_len=seq_len,
            note="no shard can hold one window; lower KISLAP_SEQ_LEN or add corpus")
        return 3

    total_tokens = int(sum(sizes))
    steps = _int_env("KISLAP_STEPS", DEFAULT_STEPS)
    # The cap is now epochs, not one pass: a *format* corpus of a few hundred
    # documents is only learnable by repeating it, and the old one-epoch cap
    # silently turned a 400-step request into 3 steps (tokens/step arithmetic
    # that "cannot describe a corpus that is not there" cut both ways). The
    # epochs actually run are logged, so the artifact still cannot claim more
    # than the data supplied.
    per_epoch = total_tokens // (DEFAULT_BATCH * DEFAULT_SEQ_LEN * DEFAULT_GRAD_ACCUM)
    epochs = float(os.environ.get("KISLAP_EPOCHS", "") or
                   (DEFAULT_COT_EPOCHS if held else 1))
    max_steps = int(per_epoch * epochs)
    if max_steps > 0:
        steps = min(steps, max_steps)
    log(event="steps", steps=steps, corpus_tokens=total_tokens,
        epochs=round(steps / per_epoch, 3) if per_epoch > 0 else 0.0,
        epochs_cap=epochs)

    argv = train_argv(shard_dir, os.path.join(WORK, "run"), steps, ckpt)
    log(event="argv", argv=argv)
    code = pretrain.main(argv)
    latest = os.path.join(WORK, "run", "latest.pt")
    if code == 0 and held:
        try:
            eval_reason(held, latest, tokenizer,
                        int(os.environ.get("KISLAP_SEQ_LEN", DEFAULT_SEQ_LEN)))
        except Exception as e:  # noqa: BLE001 — a failed *measurement* must not
            # also destroy the checkpoint the session spent GPU time on.
            log(event="reason_eval_failed", error=f"{type(e).__name__}: {e}"[:300])
    ckpt_repo = os.environ.get("KISLAP_CKPT_REPO", "")
    if code == 0 and ckpt_repo:
        # The reasoning checkpoint is only useful if it survives the session:
        # /kaggle/working is deleted when the kernel ends.
        from kislap.train.ckpt_hub import upload
        from kislap.train.hf_hub import HfHub

        token = os.environ.get("HF_TOKEN", "")
        if not token:
            log(event="ckpt_push_skipped", reason="no HF_TOKEN")
        else:
            try:
                # The trainer's own sidecar, not the plan: a session stopped
                # by --max-minutes trained fewer steps than it asked for, and
                # the published sidecar must describe the weights it names.
                real = progress_of(os.path.join(WORK, "run"))
                if real is None:
                    log(event="ckpt_progress_missing",
                        fallback_steps=steps,
                        hint="no progress.json next to latest.pt")
                    seen = (steps
                            * _int_env("KISLAP_BATCH", DEFAULT_BATCH)
                            * _int_env("KISLAP_SEQ_LEN", DEFAULT_SEQ_LEN)
                            * _int_env("KISLAP_GRAD_ACCUM", DEFAULT_GRAD_ACCUM))
                    real = (steps, seen)
                upload(HfHub(token=token), ckpt_repo, os.path.join(WORK, "run"),
                       step=real[0], tokens=real[1])
            except Exception as e:  # noqa: BLE001 — keep the eval artifact
                log(event="ckpt_push_failed", error=str(e)[:300])
    return code


if __name__ == "__main__":
    raise SystemExit(main())