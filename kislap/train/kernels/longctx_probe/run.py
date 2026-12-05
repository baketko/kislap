# The long-context probe: how far does a trained checkpoint stretch?
#
# The zero-training experiment from docs/research/context-1m.md §4: load a
# checkpoint, then measure copy-recognition and held-out perplexity at lengths
# BEYOND its *training* context, with and without position interpolation
# (rope_pos_scale). No weights change — this answers "does the model generalize
# past its trained length, and does PI buy the next stretch?" in minutes on one
# T4.
#
# Probe design (teacher-forced, no generation):
#   * the haystack is REAL contiguous text — a window from the val shards, not
#     random noise and not a shuffled bag of tokens (both are out-of-distribution
#     and would measure the filler, not the model);
#   * a random 6-token "key" is planted at depth d; the probe scores the key's
#     TRUE continuation given (haystack + first half of the key) against 15
#     distractor continuations sampled from the same window. Each candidate is
#     scored under ITS OWN prefix (a causal model conditioned on the true prefix
#     is a different likelihood; that bug made the first version invalid);
#   * retrieval accuracy = how often the true continuation outranks every
#     distractor. Chance is 1/16;
#   * held-out perplexity on a separate contiguous window quantifies the
#     "without perplexity collapse" half of the pre-registered rule;
#   * at >=16k the probe asserts that every layer really switched to the
#     chunked backend with native GQA off. Swapping model.cfg alone does NOT
#     reconfigure constructed Attention modules — the first version silently
#     ran the old SDPA path with attn_mask=None (non-causal local layers).
#
# Scoring cost: 3-token per-candidate scoring at <=32k (16 forwards/cell);
# first-token scoring above 32k (one forward for all candidates). The artifact
# records which mode each cell used.
#
# Grid: lengths x pos_scales x depths. Lengths and scales are overridable via
# KISLAP_PROBE_LENGTHS (comma-separated) for a cheap smoke run.
import glob
import hashlib
import json
import os
import sys
import time
import urllib.request
from dataclasses import replace
from datetime import datetime, timezone

sys.path.insert(0, "/kaggle/working")

WORK = "/kaggle/working"
SEED = 1337
KEY_LEN = 6          # the planted key: 6 tokens, scored after 3
N_DISTRACTORS = 15   # chance = 1/16
DEPTHS = (0.25, 0.5, 0.75)
DEFAULT_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768,
                   65536, 131072, 262144, 524288, 1000000)
SCALES = (1.0, 0.5, 0.25)  # 1.0 = trained positions; 0.5 = 2x; 0.25 = 4x
LONG_LENGTH = 32768  # above this, use first-token scoring (one forward)


def log(**kw):
    print(json.dumps(kw), flush=True)


def env_lengths():
    raw = os.environ.get("KISLAP_PROBE_LENGTHS", "").strip()
    if not raw:
        return DEFAULT_LENGTHS
    return tuple(sorted({int(x) for x in raw.split(",") if x.strip()}))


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
    train_seq_len = state.get("train_seq_len")
    assumed = False
    if train_seq_len is None:
        env = os.environ.get("KISLAP_TRAIN_SEQ_LEN", "").strip()
        if env:
            train_seq_len = int(env)
        else:
            train_seq_len = cfg.max_seq_len
            assumed = True
    return model.to(device).eval(), cfg, int(train_seq_len), assumed


def load_filler(need, rng):
    """A contiguous stream of real tokens, preferring the val shards.

    The previous version permuted the whole stream; that is a bag of tokens,
    not text. Shard order is shuffled, but tokens inside a shard stay in the
    order the corpus produced.
    """
    import numpy as np

    shards = sorted(glob.glob("/kaggle/input/**/*.bin", recursive=True))
    if not shards:
        raise SystemExit("no val shards attached — attach the data kernel")
    val = [p for p in shards if "val" in os.path.basename(p).lower()]
    use = val or shards
    log(event="filler_source", val_shards=len(val), total_shards=len(shards))
    order = [use[i] for i in rng.permutation(len(use))]
    parts = []
    total = 0
    for p in order:
        raw = np.fromfile(p, dtype=np.uint16)
        if raw.size < 4096:
            continue
        parts.append(raw)
        total += raw.size
        if total >= need:
            break
    if total < need:
        log(event="filler_short", available=total, requested=need,
            note="lengths will be capped to available//2")
    return np.concatenate(parts)[:need]


def estimate_activation_bytes(cfg, length: int) -> int:
    """Conservative fp16 peak for one block at ``length`` tokens.

    Live per-token values in a block: residual/q/attn/wo (4*dim), k/v for
    the KV heads, and the SwiGLU intermediate (2*ffn + product + out =
    4*ffn). This is the number that says whether a 1M cell can run on a T4
    at all; it is deliberately an over-estimate.
    """
    floats = (4 * cfg.dim + 2 * cfg.n_kv_heads * cfg.head_dim
              + 4 * cfg.ffn_hidden)
    return int(floats * 2 * length)  # fp16 bytes


def device_budget(device: str) -> int:
    """Bytes this process may reasonably use for activations."""
    if device == "cuda":
        import torch

        free, _total = torch.cuda.mem_get_info()
        return int(free * 0.85)
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 * 8 // 10
    except OSError:
        pass
    return 8 << 30


def policy(cfg, length, scale):
    long = length >= 16384
    return replace(
        cfg,
        max_seq_len=max(length + 8, cfg.max_seq_len),
        rope_pos_scale=scale,
        attn_backend="chunked" if long else cfg.attn_backend,
        use_gqa_sdpa=False if long else cfg.use_gqa_sdpa,
    )


def apply_policy(model, probe_cfg, length):
    """Push runtime policy into every layer, then prove it landed."""
    model.reconfigure(probe_cfg)
    backends = sorted({b.attn.attn_backend for b in model.blocks})
    gqa = any(b.attn.use_gqa for b in model.blocks)
    if length >= 16384:
        assert backends == ["chunked"], f"backend policy not applied: {backends}"
        assert not gqa, "native GQA still enabled at >=16k (D5 rule)"
    return backends, gqa


def _logprobs_at(model, ids, positions, device):
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        if device == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                logits, _ = model(ids, return_logits=True, logits_at=positions)
        else:
            logits, _ = model(ids, return_logits=True, logits_at=positions)
    return F.log_softmax(logits.float(), dim=-1)


def rank_of_true(true_score, distractor_scores):
    """1 + the number of distractors STRICTLY better than the truth.

    Ties are not wins: a model that cannot separate the true continuation
    from an equally likely distractor has not retrieved it.
    """
    return 1 + sum(1 for s in distractor_scores if s > true_score)


def score_first_token(model, ctx, candidates, device):
    """One forward; all candidates share the context, so this is unbiased."""
    import torch

    ids = torch.tensor([ctx], dtype=torch.long, device=device)
    lp = _logprobs_at(model, ids, [len(ctx) - 1], device)
    return [float(lp[0, 0, c[0]]) for c in candidates]


def score_continuation(model, ctx, cand, device):
    """Score a candidate under its OWN prefix (causal, no teacher leak)."""
    import torch

    ids = torch.tensor([ctx + list(cand)], dtype=torch.long, device=device)
    positions = [len(ctx) - 1 + i for i in range(len(cand))]
    lp = _logprobs_at(model, ids, positions, device)
    return sum(float(lp[0, i, tok]) for i, tok in enumerate(cand))


def measure_ppl(model, stream, length, device):
    """Mean next-token loss on a contiguous held-out window -> perplexity."""
    import math
    import torch

    window = [int(v) for v in stream[:length]]
    ids = torch.tensor([window], dtype=torch.long, device=device)
    with torch.no_grad():
        if device == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss = model(ids[:, :-1], ids[:, 1:])
        else:
            _, loss = model(ids[:, :-1], ids[:, 1:])
    return math.exp(float(loss)), float(loss)


def retrieval_case(hay, key, depth):
    """Plant ``key`` at ``depth``, then append its first half as the query.

    The returned context ends with the query, so the model must attend back
    to the planted key to continue it. The target does appear once in the
    context — inside the planted key — and that is the task (copy/induction),
    not a leak. The first version appended the target half to the scored
    window and then scored every candidate under the true prefix, which
    measured teacher forcing instead of retrieval.
    """
    insert_at = min(int(len(hay) * depth), len(hay))
    planted = hay[:insert_at] + list(key) + hay[insert_at:]
    half = len(key) // 2
    return planted + list(key[:half]), list(key[half:])


def probe_cell(model, vocab, hay_pool, length, depth, mode, rng, device):
    n_hay = length - KEY_LEN
    start = int(rng.integers(0, len(hay_pool) - n_hay + 1))
    hay = [int(v) for v in hay_pool[start:start + n_hay]]
    key = [int(v) for v in rng.integers(4, vocab, size=KEY_LEN)]
    ctx, target = retrieval_case(hay, key, depth)

    distractors = []
    while len(distractors) < N_DISTRACTORS:
        s = int(rng.integers(0, len(hay) - len(target)))
        cand = hay[s:s + len(target)]
        if cand != target:
            distractors.append(cand)

    candidates = [target] + distractors
    if mode == 1:
        scores = score_first_token(model, ctx, candidates, device)
    else:
        scores = [score_continuation(model, ctx, c, device) for c in candidates]
    true_score = scores[0]
    ds = scores[1:]
    rank = rank_of_true(true_score, ds)
    return {
        "rank": rank,
        "retrieved": rank == 1,
        "margin": round(true_score - max(ds), 4),
        "score_tokens": mode,
        "ctx_len": len(ctx),
    }


def main() -> int:
    import numpy as np
    import torch

    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lengths = env_lengths()
    log(event="start", torch=torch.__version__, device=device,
        lengths=lengths, scales=SCALES)

    ckpt = None
    for pattern in ("/kaggle/input/**/*.pt", "/kaggle/working/**/*.pt"):
        ckpt = ckpt or next(iter(sorted(glob.glob(pattern, recursive=True))), None)
    if not ckpt:
        ckpt = download_checkpoint("/kaggle/working/ckpt")
    if not ckpt:
        log(event="error", message="no checkpoint (attach one or set KISLAP_CKPT_URL)")
        return 3
    log(event="checkpoint", sha256=sha256_file(ckpt))

    model, cfg, train_seq_len, assumed = load_model(ckpt, device)
    log(event="model", params=model.num_params(), vocab=cfg.vocab_size,
        arch_max_seq_len=cfg.max_seq_len, train_seq_len=train_seq_len,
        train_seq_len_assumed=assumed, rope_theta=cfg.rope_theta)

    need = max(lengths) * 2
    stream = load_filler(need, np.random.default_rng(SEED))
    # Keep both pools non-empty even when the attached val shards are smaller
    # than the requested grid (e.g. a 1M cell needs 2M filler tokens).
    max_length = min(max(lengths), len(stream) // 2)
    lengths = tuple(l for l in lengths if l <= max_length)
    if not lengths:
        log(event="error", message="filler too small for any requested length")
        return 4
    hay_pool = stream[:max_length]
    ppl_pool = stream[max_length:max_length * 2]
    log(event="filler", tokens=int(len(stream)), hay_pool=int(len(hay_pool)),
        ppl_pool=int(len(ppl_pool)), lengths=list(lengths))

    # Scorer self-check: score_continuation must equal the full-forward
    # logprob, and both must condition on the candidate's own prefix. This
    # is the behavioural guard against the teacher-forcing leak the first
    # version had (all candidates scored under the true prefix).
    check_ctx = [int(v) for v in hay_pool[:1000]]
    check_cand = [int(v) for v in hay_pool[1000:1003]]
    got = score_continuation(model, check_ctx, check_cand, device)
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        ref_ids = torch.tensor([check_ctx + check_cand], dtype=torch.long,
                               device=device)
        if device == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                ref_logits, _ = model(ref_ids, return_logits=True)
        else:
            ref_logits, _ = model(ref_ids, return_logits=True)
    ref_lp = F.log_softmax(ref_logits.float(), dim=-1)
    want = sum(float(ref_lp[0, len(check_ctx) - 1 + i, tok])
               for i, tok in enumerate(check_cand))
    if abs(got - want) > 5e-3:
        log(event="error", message="scorer self-check failed",
            got=got, want=want)
        return 5
    log(event="scorer_self_check", got=got, want=want,
        abs_err=abs(got - want))

    rng = np.random.default_rng(SEED)
    rows = []
    skipped = []
    budget = device_budget(device)
    log(event="memory_budget", device=device, budget_bytes=budget)
    for length in lengths:
        for scale in SCALES:
            effective = length * scale
            if scale != 1.0 and effective > 4 * train_seq_len:
                skipped.append({"length": length, "pos_scale": scale,
                                "reason": "4x train_seq_len"})
                log(event="skip", length=length, scale=scale,
                    effective=effective, rule="4x train_seq_len")
                continue
            need = estimate_activation_bytes(cfg, length + 8)
            if (need > budget
                    and os.environ.get("KISLAP_PROBE_FORCE_MEMORY", "") != "1"):
                skipped.append({"length": length, "pos_scale": scale,
                                "reason": "activation_memory",
                                "need_bytes": need})
                log(event="skipped_memory", length=length, scale=scale,
                    need_bytes=need, budget_bytes=budget,
                    note="override with KISLAP_PROBE_FORCE_MEMORY=1")
                continue
            probe_cfg = policy(cfg, length, scale)
            backends, gqa = apply_policy(model, probe_cfg, length)
            mode = 3 if length <= LONG_LENGTH else 1
            ppl = ppl_nll = None
            try:
                ppl, ppl_nll = measure_ppl(model, ppl_pool, length, device)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                log(event="ppl_oom", length=length, scale=scale)
            log(event="policy", length=length, scale=scale,
                backends=backends, gqa=gqa, ppl=ppl, score_tokens=mode)
            for depth in DEPTHS:
                try:
                    row = probe_cell(model, cfg.vocab_size, hay_pool, length,
                                     depth, mode, rng, device)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    row = {"rank": None, "retrieved": False, "margin": None,
                           "score_tokens": mode, "oom": True}
                    log(event="cell_oom", length=length, scale=scale, depth=depth)
                row.update({"length": length, "pos_scale": scale,
                            "depth": depth, "ppl": ppl, "ppl_nll": ppl_nll})
                rows.append(row)
                log(event="cell", **row)

    retrieved = sum(1 for r in rows if r["retrieved"])
    usable = [r for r in rows if r["rank"] is not None]
    artifact = {
        "probe": "longctx_copy_recognition+ppl", "seed": SEED,
        "key_len": KEY_LEN, "n_distractors": N_DISTRACTORS,
        "train_seq_len": train_seq_len,
        "train_seq_len_assumed": assumed,
        "arch_max_seq_len": cfg.max_seq_len,
        "rope_theta": cfg.rope_theta,
        "lengths": list(lengths), "scales": list(SCALES),
        "cells": rows,
        "skipped": skipped,
        "summary": {
            "cells": len(rows),
            "skipped_cells": len(skipped),
            "usable_cells": len(usable),
            "retrieved": retrieved,
            "by_length": {
                str(l): f"{sum(1 for r in rows if r['length'] == l and r['retrieved'])}"
                        f"/{sum(1 for r in rows if r['length'] == l)}"
                for l in lengths
            },
            "by_scale": {
                str(s): f"{sum(1 for r in rows if r['pos_scale'] == s and r['retrieved'])}"
                        f"/{sum(1 for r in rows if r['pos_scale'] == s)}"
                for s in SCALES
            },
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(WORK, "longctx_probe.json"), "w") as f:
        json.dump(artifact, f, indent=2)
    lines = ["# Long-context probe — copy recognition + held-out perplexity", "",
             f"train seq **{train_seq_len}** (assumed={assumed}) | arch max "
             f"**{cfg.max_seq_len}** | θ={cfg.rope_theta:g} "
             f"| chance = 1/{N_DISTRACTORS + 1}", "",
             "| length | pos_scale | depth | rank | retrieved | margin | ppl |",
             "|---|---|---|---:|---|---:|---:|"]
    for r in rows:
        ppl = "OOM" if r["ppl"] is None else f"{r['ppl']:.2f}"
        rank = "-" if r["rank"] is None else str(r["rank"])
        lines.append(f"| {r['length']} | {r['pos_scale']:g} | {r['depth']:g} "
                     f"| {rank} | {'yes' if r['retrieved'] else 'no'} "
                     f"| {r['margin']} | {ppl} |")
    lines += ["", "## by length", ""]
    for k, v in artifact["summary"]["by_length"].items():
        lines.append(f"- length {k}: {v}")
    lines += ["", "## by pos_scale", ""]
    for k, v in artifact["summary"]["by_scale"].items():
        lines.append(f"- scale {k}: {v}")
    with open(os.path.join(WORK, "longctx_probe.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    log(event="done", retrieved=retrieved, usable=len(usable),
        cells=len(rows), elapsed_s=artifact["elapsed_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
