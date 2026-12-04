# The long-context probe: how far does a trained checkpoint stretch?
#
# The zero-training experiment from docs/research/context-1m.md §4: load a
# checkpoint, then measure copy-recognition at lengths BEYOND its training
# context, with and without position interpolation (rope_pos_scale). No
# weights change — this answers "does the model generalize past its trained
# length, and does PI buy the next stretch?" in minutes on one T4.
#
# Probe design (teacher-forced, no generation):
#   * the haystack is REAL text — tokens sampled from the attached val
#     shards, not random noise (random filler is out-of-distribution and
#     would measure the filler, not the model);
#   * a random 6-token "key" is planted at depth d in the haystack; the
#     probe scores the log-likelihood of the key's TRUE continuation given
#     (haystack + first half of the key) against 15 distractor
#     continuations sampled from the same shard;
#   * retrieval accuracy = how often the true continuation outranks every
#     distractor. Chance is 1/16.
#
# Grid: lengths x pos_scales x depths, one forward per cell.
import glob
import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone

sys.path.insert(0, "/kaggle/working")

WORK = "/kaggle/working"
SEED = 1337
NGRAM = 13  # unused here; the bench owns decontamination — this probe
# never scores against eval sets, only against our own val shards.

KEY_LEN = 6          # the planted key: 6 tokens, scored after 3
N_DISTRACTORS = 15   # chance = 1/16
DEPTHS = (0.25, 0.5, 0.75)
LENGTHS = (2048, 4096, 8192, 16384, 32768)
SCALES = (1.0, 0.5, 0.25)  # 1.0 = trained positions; 0.5 = 2x; 0.25 = 4x


def log(**kw):
    print(json.dumps(kw), flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_checkpoint(dest_dir):
    url = os.environ.get("KISLAP_CKPT_URL", "")
    want = os.environ.get("KISLAP_CKPT_SHA256", "")
    if not url or not want:
        return None
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, "latest.pt")
    log(event="checkpoint_download", url=url.split("?")[0])
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as resp, open(path + ".tmp", "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            fh.write(chunk)
    got = h.hexdigest()
    if got != want:
        os.unlink(path + ".tmp")
        raise SystemExit(f"checkpoint sha256 mismatch: {got} != {want}")
    os.replace(path + ".tmp", path)
    log(event="checkpoint_download_ok", sha256=got)
    return path


def load_model(ckpt_path, device):
    import torch

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg_dict = dict(state["config"])
    from kislap.config import KislapConfig

    cfg = KislapConfig(**cfg_dict)
    from kislap.train.model_torch import KislapTorch

    model = KislapTorch(cfg)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), cfg


def load_filler(val_dirs, need, rng):
    """Real-text filler tokens from the val shards (uint16)."""
    import numpy as np

    shards = sorted(glob.glob("/kaggle/input/**/*.bin", recursive=True))
    if not shards:
        raise SystemExit("no val shards attached — attach the data kernel")
    pools = []
    for p in shards:
        raw = np.fromfile(p, dtype=np.uint16)
        if raw.size > 4096:
            pools.append(raw)
    if not pools:
        raise SystemExit("no usable val shard for filler")
    rng.shuffle(pools)
    out = []
    total = 0
    while total < need:
        for pool in pools:
            take = min(len(pool), need - total)
            out.append(pool[:take])
            total += take
            if total >= need:
                break
    import numpy as np

    return np.concatenate(out)[:need]


def probe_cell(model, cfg, filler, length, pos_scale, depth, rng, device):
    """One (length, scale, depth) cell. Returns (rank_of_true, margin)."""
    import torch
    from dataclasses import replace

    from kislap.train.model_torch import softcap_logits

    # the probe re-derives the config: same weights, longer window, scaled
    # positions, and the Phase D long-context path when length demands it
    probe_cfg = replace(
        cfg, max_seq_len=max(length + 8, cfg.max_seq_len),
        rope_pos_scale=pos_scale,
        attn_backend="chunked" if length >= 16384 else cfg.attn_backend,
        use_gqa_sdpa=False if length >= 16384 else cfg.use_gqa_sdpa,
    )
    model.cfg = probe_cfg
    model._rope_cache.clear()
    model._mask_cache.clear()

    n_filler = length - KEY_LEN
    hay = filler[:n_filler].astype(int).tolist()
    vocab = cfg.vocab_size
    key = [int(v) for v in rng.integers(4, vocab, size=KEY_LEN)]
    # keep the key inside the real token range (specials live at the bottom)
    insert_at = int(n_filler * depth)
    seq = hay[:insert_at] + key + hay[insert_at:]
    ctx = seq[: n_filler + KEY_LEN // 2]          # haystack + first half
    target_ids = key[KEY_LEN // 2:]               # the half to recognize

    # distractors: other spans from the same shard (same distribution)
    distractors = []
    while len(distractors) < N_DISTRACTORS:
        start = int(rng.integers(0, len(filler) - len(target_ids)))
        cand = filler[start:start + len(target_ids)].astype(int).tolist()
        if cand != target_ids:
            distractors.append(cand)

    ids = torch.tensor([ctx + target_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _ = model(ids)
    logits = logits.float()
    if cfg.logit_softcap:
        logits = softcap_logits(logits, cfg.logit_softcap)
    logprobs = torch.log_softmax(logits, dim=-1)
    positions = range(len(ctx), len(ctx) + len(target_ids))

    def score(cont):
        s = 0.0
        for pos, tok in zip(positions, cont):
            s += float(logprobs[0, pos - 1, tok])
        return s

    true_score = score(target_ids)
    margins_true_best = -1e9
    rank = 1
    for d in distractors:
        s = score(d)
        if s > true_score:
            rank += 1
        margins_true_best = max(margins_true_best, true_score - s)
    return rank, margins_true_best


def main() -> int:
    import numpy as np
    import torch

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(event="start", torch=torch.__version__, device=device,
        lengths=LENGTHS, scales=SCALES)

    ckpt = None
    for pattern in ("/kaggle/input/**/*.pt", "/kaggle/working/**/*.pt"):
        ckpt = ckpt or next(iter(sorted(glob.glob(pattern, recursive=True))), None)
    if not ckpt:
        ckpt = download_checkpoint("/kaggle/working/ckpt")
    if not ckpt:
        log(event="error", message="no checkpoint (attach one or set KISLAP_CKPT_URL)")
        return 3
    log(event="checkpoint", sha256=sha256_file(ckpt))

    model, cfg = load_model(ckpt, device)
    log(event="model", params=model.num_params(), vocab=cfg.vocab_size,
        trained_max_seq_len=cfg.max_seq_len, rope_theta=cfg.rope_theta)

    rng = np.random.default_rng(SEED)
    need = max(LENGTHS) * 2
    filler = load_filler(None, need, rng)
    log(event="filler", tokens=int(len(filler)))

    rows = []
    for length in LENGTHS:
        if length > 2 * cfg.max_seq_len and length * SCALES[-1] > length:
            pass  # keep the grid; PI is exactly what we are testing
        for scale in SCALES:
            if scale != 1.0 and length // (1 / scale) > 4 * cfg.max_seq_len:
                continue  # do not probe beyond 4x the trained length
            for depth in DEPTHS:
                rank, margin = probe_cell(model, cfg, rng.permutation(filler),
                                          length, scale, depth, rng, device)
                rows.append({
                    "length": length, "pos_scale": scale, "depth": depth,
                    "rank": rank, "retrieved": rank == 1,
                    "margin": round(margin, 4),
                })
                log(event="cell", **rows[-1])

    retrieved = sum(r["retrieved"] for r in rows)
    artifact = {
        "probe": "longctx_copy_recognition", "seed": SEED,
        "key_len": KEY_LEN, "n_distractors": N_DISTRACTORS,
        "trained_max_seq_len": cfg.max_seq_len,
        "rope_theta": cfg.rope_theta,
        "cells": rows,
        "summary": {
            "cells": len(rows),
            "retrieved": retrieved,
            "by_length": {
                str(l): f"{sum(r['retrieved'] for r in rows if r['length'] == l)}"
                        f"/{sum(1 for r in rows if r['length'] == l)}"
                for l in LENGTHS
            },
            "by_scale": {
                str(s): f"{sum(r['retrieved'] for r in rows if r['pos_scale'] == s)}"
                        f"/{sum(1 for r in rows if r['pos_scale'] == s)}"
                for s in SCALES
            },
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(WORK, "longctx_probe.json"), "w") as f:
        json.dump(artifact, f, indent=2)
    lines = ["# Long-context probe — copy recognition", "",
             f"trained max_seq_len **{cfg.max_seq_len}** | θ={cfg.rope_theta:g} "
             f"| chance = 1/{N_DISTRACTORS + 1}", "",
             "| length | pos_scale | depth | rank | retrieved | margin |",
             "|---|---|---|---:|---|---:|"]
    for r in rows:
        lines.append(f"| {r['length']} | {r['pos_scale']:g} | {r['depth']:g} "
                     f"| {r['rank']} | {'yes' if r['retrieved'] else 'no'} "
                     f"| {r['margin']} |")
    lines += ["", "## by length", ""]
    for k, v in artifact["summary"]["by_length"].items():
        lines.append(f"- length {k}: {v}")
    lines += ["", "## by pos_scale", ""]
    for k, v in artifact["summary"]["by_scale"].items():
        lines.append(f"- scale {k}: {v}")
    with open(os.path.join(WORK, "longctx_probe.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    log(event="done", retrieved=retrieved, cells=len(rows),
        elapsed_s=artifact["elapsed_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
