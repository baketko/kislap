# Kislap pilot training (Kaggle GPU kernel, internet on).
#
# Reads token shards produced by the kislap-pilot-data kernel (attached via
# kernel_sources) and trains the 53M pilot model with the bundled kislap
# modules (kaggle_run.py --bundle ...).
#
# When nothing is attached, KISLAP_CORPUS_REPO names a Hub dataset whose
# slices are fetched, verified against their manifests, and flattened into
# one directory (kislap/train/hf_corpus.py) — that is the path for the 4B
# corpus, which is too large to re-upload as a Kaggle dataset from a phone.
#
# Phase 1 (this version): short smoke run to validate the full loop on GPU.
import glob
import json
import os
import re

# A directory named like "tokens/bpe64k" was tokenized with a 64k vocabulary.
TOKENIZER_NAME_RE = re.compile(r"bpe(\d+)k", re.IGNORECASE)


def _tokenizer_vocab_hint(path):
    """The vocabulary size a data directory was tokenized with.

    Two sources, in order of authority: a ``meta.json`` next to the shards
    (written by pilot_data), then the directory name (``tokens/bpe64k``).
    ``None`` means "unknown" — and unknown is not the same as "wrong", so
    the caller decides what to do with it.
    """
    for candidate in (os.path.join(path, "meta.json"),
                      os.path.join(os.path.dirname(path.rstrip("/")), "meta.json")):
        try:
            with open(candidate, encoding="utf-8") as fh:
                meta = json.load(fh)
            if isinstance(meta, dict):
                vocab = meta.get("vocab_size")
                if isinstance(vocab, int):
                    return vocab
        except (OSError, json.JSONDecodeError):
            continue
    match = TOKENIZER_NAME_RE.search(path)
    if match:
        return int(match.group(1)) * 1000
    return None


def discover_candidate_dirs(roots=("/kaggle/input", "/kaggle/working")):
    """Every directory that holds training shards (never a ``val`` dir)."""
    sizes = {}
    for root in roots:
        for p in glob.glob(root + "/**/*.bin", recursive=True):
            directory = os.path.dirname(p)
            sizes[directory] = sizes.get(directory, 0) + os.path.getsize(p)
    return sorted(d for d in sizes
                  if os.path.basename(d.rstrip("/")).lower() != "val")


def resolve_data_dir(model_vocab=None,
                     roots=("/kaggle/input", "/kaggle/working"),
                     allow_any=None):
    """Resolve the training shard directory. Returns ``(path, error)``.

    The rule is *explicit beats clever, and never guess*:

    * ``KISLAP_DATA_DIR`` wins if it exists — and if it does **not** exist,
      the run fails. Silently training on a different corpus than the one
      that was asked for is how the first pilot run ended up training a
      64k-vocabulary model on 32k-tokenizer data.
    * with several tokenizers attached, exactly one whose vocabulary
      matches the model is chosen; otherwise the run fails and says which
      directories it found.
    * a vocabulary mismatch between the data and the model is fatal.

    ``allow_any`` (or ``KISLAP_ALLOW_ANY_DATA_DIR=1``) relaxes the
    ambiguity check — but it never relaxes the *mismatch* check.
    """
    if allow_any is None:
        allow_any = os.environ.get("KISLAP_ALLOW_ANY_DATA_DIR") == "1"
    explicit = os.environ.get("KISLAP_DATA_DIR")
    if explicit:
        if os.path.isdir(explicit):
            return explicit, None
        return None, (
            "KISLAP_DATA_DIR=%s does not exist — refusing to train on a "
            "different corpus than the one that was asked for" % explicit
        )

    candidates = discover_candidate_dirs(roots)
    if not candidates:
        return None, ("no .bin shards found under /kaggle/input — attach the "
                      "data kernel")
    if len(candidates) == 1:
        data_dir = candidates[0]
    elif model_vocab:
        matching = [d for d in candidates
                    if _tokenizer_vocab_hint(d) == model_vocab]
        if len(matching) == 1:
            data_dir = matching[0]
        elif allow_any:
            data_dir = sorted(candidates)[0]
        else:
            return None, (
                "ambiguous data directories (several tokenizers attached): "
                + "; ".join(candidates)
                + " — set KISLAP_DATA_DIR explicitly"
            )
    elif allow_any:
        data_dir = sorted(candidates)[0]
    else:
        return None, (
            "ambiguous data directories: " + "; ".join(candidates)
            + " — set KISLAP_DATA_DIR explicitly"
        )

    hint = _tokenizer_vocab_hint(data_dir)
    if model_vocab and hint and hint != model_vocab:
        return None, (
            "data at %s was tokenized with a %d-token vocabulary, but the "
            "model has %d — the corpus and the model must match"
            % (data_dir, hint, model_vocab)
        )
    return data_dir, None


def model_vocab_for(preset, config_json=None):
    """The vocabulary size of the model this kernel is about to train."""
    if config_json:
        try:
            parsed = json.loads(config_json)
            if isinstance(parsed, dict) and isinstance(parsed.get("vocab_size"), int):
                return int(parsed["vocab_size"])
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
    try:
        from kislap.config import KislapConfig

        if preset == "pilot":
            return KislapConfig.pilot().vocab_size
        return KislapConfig().vocab_size
    except Exception:
        return None


def find_val_dir(data_dir):
    """The validation shards for a data directory.

    Two layouts exist in the wild: the val dir *inside* the data dir
    (pilot_data, and tokenizer_loss writes ``<data>/<tokenizer>/val``), or
    beside it. Inside wins — it is the one that belongs to this corpus.
    """
    inside = os.path.join(data_dir, "val")
    if os.path.isdir(inside):
        return inside
    beside = os.path.join(os.path.dirname(data_dir.rstrip("/")), "val")
    if os.path.isdir(beside):
        return beside
    return None


def val_sample_plan(sizes, max_tokens=65536):
    """``[(shard_index, offset, count)]`` for a representative val sample.

    A sliced build publishes **one** ``val_*.bin`` per slice, flattened into
    ``val/`` (see ``hf_corpus``), so the held-out set is a mixture of
    sources. Reading only the first shard measures one slice's bytes/token
    and reports it as the corpus's — measured 4.1503 from one shard against
    3.9840 weighted over the seven of the 4B build (audit R3), a 4 % error in
    the unit every bpb number is divided by.

    The budget is therefore spread over every shard in proportion to its
    size (largest-remainder rounding, leftover redistributed to shards with
    headroom), and each read starts at the shard's midpoint: a slice's head
    is where a header or a debug-heavy source would sit, and a contiguous
    run is what keeps the byte count honest (concatenating far-apart ids
    would split multi-byte characters).
    """
    sizes = [max(0, int(n)) for n in sizes]
    total = sum(sizes)
    if total == 0:
        return []
    budget = min(max_tokens, total)
    quotas = [0] * len(sizes)
    if budget == total:
        quotas = list(sizes)
    else:
        exact = [budget * n / total for n in sizes]
        quotas = [min(n, int(e)) for e, n in zip(exact, sizes)]
        # Largest remainder: the shortfall from truncation is always smaller
        # than the shard count, so one extra token each always closes it, and
        # a quota can never exceed its shard (budget <= total).
        order = sorted(range(len(sizes)), key=lambda i: -(exact[i] - int(exact[i])))
        for i in order:
            if sum(quotas) >= budget:
                break
            if quotas[i] < sizes[i]:
                quotas[i] += 1
    plan = []
    for i, (n, share) in enumerate(zip(sizes, quotas)):
        if share <= 0:
            continue
        plan.append((i, max(0, (n - share) // 2), share))
    return plan


def bytes_per_token_from_val(val_dir, max_tokens=65536):
    """Decode a sample of the held-out tokens to measure bytes/token.

    The ladder's decision rule is written in val_bpb (ADR 0004), and bpb
    needs the corpus's bytes-per-token. The honest source is the corpus
    itself: the pinned tokenizer from ``meta.json``, decoded over a slice of
    **every** val shard (``val_sample_plan``) — the val set of a sliced build
    is a mixture, and one shard is not the mixture (audit R3). Returns
    ``None`` (and the run continues without bpb) when anything is missing —
    a missing metric must not fail a training run, but a *guessed* constant
    must never be used either.
    """
    import hashlib
    import urllib.request

    for meta_path in (os.path.join(val_dir, "meta.json"),
                      os.path.join(os.path.dirname(val_dir.rstrip("/")), "meta.json"),
                      os.path.join(os.path.dirname(os.path.dirname(val_dir.rstrip("/"))),
                                   "meta.json")):
        try:
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            url, sha = meta.get("tokenizer_url"), meta.get("tokenizer_sha256")
            if url and sha:
                break
        except (OSError, json.JSONDecodeError, TypeError):
            continue
    else:
        return None

    tok_path = "/tmp/kislap_val_tokenizer.json"
    try:
        urllib.request.urlretrieve(url, tok_path)
        h = hashlib.sha256()
        with open(tok_path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != sha:
            print("bytes/token: pinned tokenizer sha mismatch — skipping bpb",
                  flush=True)
            return None
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(tok_path)
        shards = sorted(
            p for p in glob.glob(os.path.join(val_dir, "*.bin"))
            if os.path.getsize(p) >= 2 * 2
        )
        if not shards:
            return None
        import numpy as np

        plan = val_sample_plan([os.path.getsize(p) // 2 for p in shards], max_tokens)
        if not plan:
            return None
        n_bytes = n_tokens = 0
        for index, offset, count in plan:
            ids = np.fromfile(shards[index], dtype=np.uint16,
                              count=count, offset=offset * 2).astype(int)
            if len(ids) == 0:
                continue
            text = tok.decode(ids.tolist())
            n_bytes += len(text.encode("utf-8"))
            n_tokens += len(ids)
        if n_bytes <= 0 or n_tokens == 0:
            return None
        bpt = n_bytes / n_tokens
        print(f"bytes/token (val sample, {n_tokens} tokens over "
              f"{len(plan)} shard(s)): {bpt:.4f}", flush=True)
        return round(bpt, 4)
    except Exception as e:  # noqa: BLE001 — a metric must never fail the run
        print("bytes/token measurement failed:", type(e).__name__, str(e)[:120],
              flush=True)
        return None


def _token_from_relay(roots=("/kaggle/input",)):
    """The Hub token published by the ``kislap-secret-relay`` kernel.

    Kaggle has no API for kernel secrets, so the one automated route is a
    *private* kernel whose only output is ``hf_token.txt``, attached here as
    a ``kernel_source``. Its source is retrievable by the owning account
    only, which is what keeps the value out of this public repo. Returns
    ``None`` when the relay is not attached — a public corpus needs no
    token at all.
    """
    explicit = os.environ.get("KISLAP_HF_TOKEN_FILE")
    paths = [explicit] if explicit else []
    for root in roots:
        paths.extend(sorted(glob.glob(os.path.join(root, "*", "hf_token.txt"))))
    for path in paths:
        if not path:
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                value = fh.read().strip()
        except OSError:
            continue
        if value:
            return value
    return None


def _hf_token_with_source():
    """``(token, source)`` — env, then a Kaggle secret, then the relay mount.

    Kaggle's *secrets* are not environment variables — they are reachable only
    through ``UserSecretsClient``, and only if the notebook was granted access
    to them. The relay is the fallback for an account that cannot attach a
    secret (Kaggle exposes no API for that). Never print the value, only the
    source, so a log line can say *why* the fetch is about to work or fail.
    """
    token = os.environ.get("HF_TOKEN")
    if token:
        return token, "env"
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:  # noqa: BLE001 — not on Kaggle, or the secret is not attached
        token = None
    if token:
        return token, "secret"
    token = _token_from_relay()
    if token:
        return token, "relay"
    return None, "none"


def _checkpoint_progress(path: str):
    """``(step, tokens)`` from the checkpoint ``pretrain`` just wrote."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    return int(state.get("step", 0)), int(state.get("tokens", 0))


def main() -> int:
    try:
        from kislap.train import pretrain
    except ImportError as e:
        print("kislap modules not bundled into this kernel:", e)
        return 2

    steps = int(os.environ.get("KISLAP_STEPS", "300"))
    preset = os.environ.get("KISLAP_PRESET", "pilot")
    seq_len = os.environ.get("KISLAP_SEQ_LEN", "1024")
    # Muon LR sweep knob (ablation ladder): the config JSON carries the
    # architecture; the optimizer LR is a training hyperparameter.
    lr_matrix = os.environ.get("KISLAP_LR_MATRIX", "0.01")
    config_json = os.environ.get("KISLAP_CONFIG_JSON")
    model_vocab = model_vocab_for(preset, config_json)
    print("model vocab:", model_vocab, flush=True)

    # Resolved once, so the log says *where* the Hub token came from and a
    # session that cannot reach the private corpus fails with that reason on
    # one line instead of a traceback from inside the download.
    hf_token, hf_token_source = _hf_token_with_source()
    print("hub token:", hf_token_source, flush=True)

    if os.environ.get("KISLAP_CORPUS_REPO") and not discover_candidate_dirs(("/kaggle/input",)):
        # The 4B-token corpus is 8 GB on the Hub. Fetch it only when no
        # dataset is attached, so the attached-dataset path stays the fast
        # one and a resumed session keeps the files it already verified.
        try:
            from kislap.train.hf_corpus import fetch_corpus
            corpus_dir = os.environ.get("KISLAP_CORPUS_DIR",
                                        "/kaggle/working/corpus")
            fetch_corpus(os.environ["KISLAP_CORPUS_REPO"], corpus_dir,
                         token=hf_token)
            os.environ["KISLAP_DATA_DIR"] = corpus_dir
        except Exception as e:  # noqa: BLE001 — a bad corpus must stop the run
            print("corpus fetch error:", e, flush=True)
            return 5

    data_dir, error = resolve_data_dir(model_vocab=model_vocab)
    if error or not data_dir:
        print("data dir error:", error, flush=True)
        return 3
    print("data dir:", data_dir, flush=True)

    val_dir = find_val_dir(data_dir)
    print("val dir:", val_dir)

    try:
        import torch

        print("torch", torch.__version__, "cuda:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("gpu:", torch.cuda.get_device_name(0))
    except ImportError:
        print("torch missing")
        return 4

    # steps/preset/seq_len already parsed above — the second parse here used
    # to shadow them silently if the two drifted; now they are single-sourced.
    out_dir = os.environ.get("KISLAP_OUT_DIR", "/kaggle/working/run")
    ckpt_repo = os.environ.get("KISLAP_CKPT_REPO")
    hub = None
    if ckpt_repo:
        # A 4B-token run is ~6 Kaggle sessions, so the checkpoint has to
        # outlive the session that wrote it. restore() puts latest.pt where
        # pretrain's own resume reads it; upload() below publishes the file
        # this session produced.
        from kislap.train.ckpt_hub import NoCheckpoint, ensure_repo, restore
        from kislap.train.hf_hub import HfHub
        if not hf_token:
            print("KISLAP_CKPT_REPO needs a Hub token: set the HF_TOKEN "
                  "secret, or attach the relay kernel (make secret-check)",
                  flush=True)
            return 6
        hub = HfHub(token=hf_token)
        # Create the repo BEFORE the first optimizer step. The publish step
        # used to be the first thing that touched it, so a missing repo (the
        # first real session) failed only after the corpus was fetched and
        # training had started: "checkpoint upload error: HTTP 404
        # {\"error\":\"Repository not found\"}". This turns a bad token or a
        # typo into a failure at minute two instead of hour two.
        try:
            ensure_repo(hub, ckpt_repo, log=lambda m: print(m, flush=True))
        except Exception as e:  # noqa: BLE001 — no repo, no resumable run
            print("checkpoint repo error:", e, flush=True)
            return 6
        try:
            state = restore(hub, ckpt_repo, out_dir)
            print("checkpoint:", "resumed at step", state["step"],
                  "(local copy verified)" if state["skipped"] else "(downloaded)",
                  flush=True)
        except NoCheckpoint:
            print("checkpoint: none yet — fresh start", flush=True)
        except Exception as e:  # noqa: BLE001 — never train over a broken resume
            print("checkpoint restore error:", e, flush=True)
            return 6

    argv = [
        "--data-dir", data_dir,
        "--out-dir", out_dir,
        "--preset", preset,
        "--seq-len", seq_len,
        "--batch-size", "8",
        "--grad-accum", "8",
        "--grad-checkpointing",
        "--steps", str(steps),
        "--warmup", "20",
        "--decay-ratio", "0.3",
        "--lr-matrix", lr_matrix,
        "--lr-other", "0.001",
        "--log-every", "10",
        "--save-every", "100",
        "--eval-every", "100",
        # 16 batches = 131,072 val tokens per estimate: the numerics audit
        # (02-numerics N16) showed a 4-batch (32k-token) estimate cannot
        # resolve the pre-registered 0.5% rule.
        "--val-batches", "16",
    ]
    # Ablation configs travel as JSON in an env var (kaggle_run --ablation).
    cfg_json = os.environ.get("KISLAP_CONFIG_JSON")
    if cfg_json:
        path = "/kaggle/working/ablation.json"
        with open(path, "w", encoding="utf-8") as f:
            f.write(cfg_json)
        argv += ["--config-json", path]
        print("ablation config:", cfg_json.replace("\n", " ")[:240], flush=True)
    if val_dir:
        argv += ["--val-data-dir", val_dir]
    # Long-context switches (Phase D). The sm75 finding — native GQA + a
    # causal mask at >=16k dispatches a non-fused kernel and OOMs — is only
    # avoidable from the runner, so the knobs travel as env vars.
    backend = os.environ.get("KISLAP_ATTN_BACKEND")
    if backend:
        argv += ["--attn-backend", backend]
    if os.environ.get("KISLAP_NO_GQA_SDPA") == "1":
        argv += ["--no-gqa-sdpa"]
    theta = os.environ.get("KISLAP_ROPE_THETA")
    if theta:
        argv += ["--rope-theta", theta]
    # Always pass the seed, matching pretrain's own default. Reading it from
    # the environment *and leaving it off the argv* meant a run that did not
    # set KISLAP_SEED recorded no seed at all and silently used 1337 — which
    # is why the published pilot_v2 row is unreproducible (audit track 11,
    # YELLOW-1). An explicit argv makes the run's identity visible in the
    # kernel log, and KISLAP_SEED still selects the second confirmation seed
    # (the Track 8 F5 plan).
    argv += ["--seed", os.environ.get("KISLAP_SEED", "1337")]
    # Vocabulary-invariant quality metric: the ladder's decision rule is
    # stated in val_bpb (ADR 0004), so the runner must emit it when the
    # corpus can say how many bytes a token covers. An explicit env value
    # wins; otherwise it is measured from the val shards with the corpus's
    # own pinned tokenizer.
    bpt = os.environ.get("KISLAP_BYTES_PER_TOKEN")
    if bpt:
        argv += ["--bytes-per-token", bpt]
    elif val_dir:
        measured = bytes_per_token_from_val(val_dir)
        if measured:
            argv += ["--bytes-per-token", str(measured)]
    # Session budget: Kaggle kills a 12 h session without notice. Stopping at
    # 11 h (pretrain saves, then exits 0) is the difference between uploading
    # a checkpoint and losing the session's work.
    max_minutes = os.environ.get("KISLAP_MAX_MINUTES")
    if max_minutes:
        argv += ["--max-minutes", max_minutes]
    print("pretrain argv:", argv, flush=True)
    code = pretrain.main(argv)
    if code == 0 and ckpt_repo and hub is not None:
        try:
            from kislap.train.ckpt_hub import upload
            step, tokens = _checkpoint_progress(os.path.join(out_dir, "latest.pt"))
            upload(hub, ckpt_repo, out_dir, step=step, tokens=tokens)
        except Exception as e:  # noqa: BLE001 — a lost checkpoint is a lost run
            print("checkpoint upload error:", e, flush=True)
            return 7
    return code


if __name__ == "__main__":
    raise SystemExit(main())
