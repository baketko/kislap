"""Kislap pretraining loop — runs on Kaggle/Colab GPUs (fp16 on T4).

Features:
- WSD learning-rate schedule (pure function, tested on-device)
- memmapped uint16 token shards (numpy.memmap)
- Muon + AdamW optimizers (see model_torch.configure_optimizers)
- fp16 autocast + GradScaler (T4) or bf16 (newer GPUs)
- gradient accumulation, grad clipping, resumable checkpoints
- JSONL logging to stdout

Run (on Kaggle):  python pretrain.py --data-dir /kaggle/input/... --out-dir /kaggle/working/run
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    import numpy as np
    import torch
    import torch.distributed as dist
except ImportError:  # on-device: no torch/numpy. Module still imports.
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]

from kislap.config import KislapConfig  # noqa: E402

# ---------------------------------------------------------------------------
# Pure helpers (locally testable, no torch needed)
# ---------------------------------------------------------------------------


def wsd_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_ratio: float,
    base_lr: float,
    final_frac: float = 0.05,
) -> float:
    """Warmup–Stable–Decay schedule (linear warmup, linear decay).

    The decay is evaluated over ``[decay_start, total_steps]`` **inclusive**,
    so the last step (``total_steps - 1``) reaches exactly
    ``final_frac × base_lr``. The previous form divided by
    ``total_steps - decay_start``, which left the final step at ``t < 1`` and
    the endpoint unreachable: at 1000 steps the floor was 4.75% high, at 500
    steps 9.5% (audit track 12, §2).

    Warmup is clamped to ``decay_start`` (audit R5): with
    ``warmup_steps >= decay_start`` the old order returned a warmup value for
    every step, so a short run never reached ``base_lr``'s plateau and never
    decayed — a silently different schedule, not an error. The clamp keeps
    one meaningful shape: rise to ``base_lr`` by the end of the plateau
    window, then decay.
    """
    decay_start = int(total_steps * (1.0 - decay_ratio))
    warmup_steps = min(warmup_steps, decay_start)
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    if step < decay_start:
        return base_lr
    t = (step + 1 - decay_start) / max(1, total_steps - decay_start)
    t = min(1.0, max(0.0, t))
    return base_lr * (1.0 - t) + base_lr * final_frac * t


def _normalize(value):
    """JSON round-trips turn tuples into lists — a config rebuilt from
    ``--config-json`` must compare equal to the same config as saved in a
    checkpoint (``layer_pattern`` is a tuple in memory, a list on disk).
    """
    if isinstance(value, (list, tuple)):
        return [_normalize(v) for v in value]
    return value


def config_mismatches(saved: dict, current: dict) -> list:
    """Config fields that differ between a checkpoint and the current run.

    Resuming an ablation from another variant's weights is a silent way to
    waste GPU hours and to publish a meaningless comparison, so the loop
    refuses to resume unless the configs match exactly. Comparison is
    tuple/list-normalized: a preset-built config (tuples) and the same
    config from JSON (lists) are the same config, not a resume refusal.
    """
    keys = set(saved) | set(current)
    return sorted(k for k in keys
                  if _normalize(saved.get(k)) != _normalize(current.get(k)))


def nonfinite_action(streak: int, limit: int) -> str:
    """What to do after ``streak`` consecutive non-finite losses.

    Returns ``"abort"`` or ``"skip"``. The GradScaler's normal overflow case
    is *finite* loss with infinite grads, and the skipped step is the fix;
    a non-finite **loss** means the forward pass itself is dead. One such
    step is tolerated so a single bad batch cannot kill a healthy run, but a
    streak is fatal: continuing burns GPU quota and then stores a NaN
    checkpoint (audit N15 / K10).

    ``limit <= 0`` disables the guard. That exists only so an old run can be
    reproduced; nothing new should use it.
    """
    if limit <= 0:
        return "skip"
    return "abort" if streak >= limit else "skip"


def tokens_per_step(batch_size: int, seq_len: int, grad_accum: int) -> int:
    """Tokens consumed by one optimizer step on one rank.

    Kept as a pure helper because this number is written to checkpoints and
    to every ``train`` event: the DDP refactor once shadowed the per-micro
    token count with the micro-batch *index*, so reports claimed 56 tokens
    per step instead of 65,536.
    """
    return batch_size * seq_len * grad_accum


#: Fields of the CLI namespace that decide what a checkpoint *is*. A ladder
#: row is a comparison of runs; a run is not comparable without these.
#: (audit track 11, YELLOW-1: the pilot_v2 row is unreproducible today
#: because none of them were recorded.)
_RUN_FIELDS = (
    "seed", "preset", "config_json", "steps", "seq_len", "batch_size",
    "grad_accum", "warmup", "decay_ratio", "lr_matrix", "lr_other",
    "weight_decay", "val_batches", "bytes_per_token", "logit_budget",
    "grad_checkpointing", "vocab_size", "logit_softcap", "embed_scale",
    "untie_embeddings", "attn_backend", "no_gqa_sdpa", "no_zero_init",
    "no_wd_exclude_embeddings", "local_window",
    # Added by audit R7: without these, two rows that differ in clipping or
    # eval cadence look identical in `run`, which is the whole point of the
    # block. `rope_theta` is recoverable from the saved config; these are not.
    "grad_clip", "bf16", "val_data_dir", "max_minutes", "compile",
    "log_every", "save_every", "eval_every", "max_nonfinite",
)


def _run_record(args, cfg: KislapConfig, step_tokens: int) -> dict:
    """The provenance block written into every checkpoint.

    Only the fields that are actually present on the namespace are recorded
    (the CLI is the only caller today), so a caller with a partial namespace
    still produces a usable record instead of an AttributeError.
    """
    record: Dict[str, Any] = {"config_name": cfg.name, "tokens_per_step": step_tokens}
    for name in _RUN_FIELDS:
        if hasattr(args, name):
            value = getattr(args, name)
            if isinstance(value, (str, int, float, bool)) or value is None:
                record[name] = value
    return record


def bits_per_byte(loss_nats: float, bytes_per_token: float) -> float:
    """Vocabulary-invariant quality metric (nanochat-style val_bpb)."""
    if bytes_per_token <= 0:
        raise ValueError("bytes_per_token must be positive")
    return loss_nats / math.log(2) / bytes_per_token


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class ShardLoader:
    """Random windows from memmapped uint16 ``*.bin`` token shards."""

    def __init__(self, data_dir: str, seq_len: int, seed: int = 0):
        if np is None:
            raise RuntimeError("numpy is required for ShardLoader")
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self.shards = []
        paths = sorted(Path(data_dir).glob("*.bin"))
        if not paths:
            raise FileNotFoundError(f"no *.bin shards in {data_dir}")
        for p in paths:
            arr = np.memmap(p, dtype=np.uint16, mode="r")
            if arr.size > seq_len + 1:
                self.shards.append(arr)
        if not self.shards:
            raise ValueError("all shards too small")
        self.sizes = np.array([s.size for s in self.shards], dtype=np.int64)
        self.total = int(self.sizes.sum())
        # Draw a shard **in proportion to its tokens**, not uniformly (audit
        # F4). A build whose quota is an exact multiple of SHARD_TOKENS ends
        # with a residue shard of a few hundred tokens; uniform choice gives
        # that residue the same weight as a full 100 M-token shard, so the
        # same few thousand tokens are trained on over and over and the
        # source's real share of the mixture shifts. Weighting by size makes
        # every token equally likely and leaves equal-sized corpora (the
        # common case) on the cheaper uniform path.
        if len(np.unique(self.sizes)) == 1:
            self.weights = None
        else:
            self.weights = self.sizes / float(self.total)

    def _one(self) -> "np.ndarray":
        if self.weights is None:
            idx = int(self.rng.integers(0, len(self.shards)))
        else:
            idx = int(self.rng.choice(len(self.shards), p=self.weights))
        shard = self.shards[idx]
        start = int(self.rng.integers(0, shard.size - self.seq_len - 1))
        return np.asarray(shard[start : start + self.seq_len + 1], dtype=np.int64)

    def batch(self, batch_size: int, device) -> Tuple["torch.Tensor", "torch.Tensor"]:
        rows = np.stack([self._one() for _ in range(batch_size)])
        t = torch.from_numpy(rows).to(device)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _config_from_args(args) -> KislapConfig:
    if args.config_json:
        raw = Path(args.config_json).read_text(encoding="utf-8")
        data = json.loads(raw)
        # JSON has no tuples: keep layer_pattern a tuple so a config loaded
        # from JSON compares equal to the same config built in Python
        # (the resume guard compares them field by field).
        if isinstance(data.get("layer_pattern"), list):
            data["layer_pattern"] = tuple(data["layer_pattern"])
        cfg = KislapConfig(**data)
    elif args.preset == "pilot":
        cfg = KislapConfig.pilot()
    elif args.preset == "nano":
        cfg = KislapConfig()
    elif args.preset == "nano_v2":
        cfg = KislapConfig.nano_v2()
    elif args.preset == "micro":
        cfg = KislapConfig.micro()
    else:
        raise ValueError(f"unknown preset: {args.preset}")
    # Ablation overrides. Tokenizer comparisons must build the model for
    # *that* vocabulary; a 48k head scoring a 32k tokenizer is not fair.
    overrides = {}
    if getattr(args, "vocab_size", 0):
        overrides["vocab_size"] = int(args.vocab_size)
    for flag in ("embed_scale", "logit_softcap", "local_window", "attn_backend",
                 "rope_theta"):
        value = getattr(args, flag, None)
        if value is not None:
            overrides[flag] = value
    if getattr(args, "untie_embeddings", False):
        overrides["tie_embeddings"] = False
    if getattr(args, "no_zero_init", False):
        overrides["zero_init_residual"] = False
    if getattr(args, "no_wd_exclude_embeddings", False):
        overrides["wd_exclude_embeddings"] = False
    if getattr(args, "no_gqa_sdpa", False):
        overrides["use_gqa_sdpa"] = False
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


def _ddp_worker(rank: int, world_size: int, args) -> int:
    """mp.spawn adapter: spawn calls fn(rank, *args) — keep the public
    ``train(args, ...)`` signature untouched for the single-GPU path. This
    MUST be module-level: spawn pickles the callable by reference, and a
    nested function cannot be pickled."""
    return train(args, rank=rank, world_size=world_size)


def train(args, rank: int = 0, world_size: int = 1) -> int:
    """One training run. Single-GPU by default; with world_size > 1 this is
    one DDP worker (called via torch.multiprocessing.spawn from main()).

    DDP contract (docs-verified):
    - the FORWARD and BACKWARD of every micro-step except the last of an
      accumulation group run inside ``ddp.no_sync()`` — gradients accumulate
      locally and the all-reduce happens on the group's final backward;
    - GradScaler: one ``unscale_`` → clip → ``step`` → ``update`` per
      effective batch, scale constant while accumulating (amp_examples);
    - the non-finite-loss guard is all-reduced (MAX) so all ranks skip or
      abort together — per-rank batches differ, so a local-only skip would
      silently fork the optimizer states;
    - rank 0 owns checkpoints, eval and logging; DDP broadcasts rank-0
      weights at construction, so a resumed rank-0 checkpoint reaches every
      rank; per-rank loader streams use ``seed + rank`` (independent random
      windows; the loader-RNG restore is a single-stream concept and is
      skipped when world_size > 1).
    """
    if torch is None:
        raise RuntimeError("torch is required to train")
    from kislap.train.model_torch import KislapTorch

    ddp_on = world_size > 1
    if ddp_on:
        # dist comes from module scope: a bare `import torch.distributed`
        # inside this function would bind `torch` as a LOCAL name and break
        # every earlier torch reference (the DDP smoke caught this on T4).
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29517")
        dist.init_process_group(
            "nccl", rank=rank, world_size=world_size, init_method="env://"
        )
    torch.manual_seed(args.seed)
    device = f"cuda:{rank}" if ddp_on else (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    cfg = _config_from_args(args)
    # -- long-context guard (the sm75 D5 finding) -------------------------
    # On sm_75 (T4) `enable_gqa=True` with a causal mask at >=16k dispatches
    # a non-fused kernel that materialises the full attention matrix (~32 GiB
    # at 32k): the run dies with an OOM after minutes of paid quota. The
    # chunked backend was proven to take a 32k step on the same GPU
    # (selftest D4/D5, 24/24 on a T4), so refuse the known-bad combination
    # instead of discovering it again on a long run.
    if (device.startswith("cuda") and getattr(args, "seq_len", 0) >= 16384
            and cfg.attn_backend == "sdpa" and cfg.use_gqa_sdpa
            and torch.cuda.get_device_capability() < (8, 0)):
        major, minor = torch.cuda.get_device_capability()
        raise RuntimeError(
            "refusing to train at seq_len=%d with native SDPA GQA on sm_%d%d: "
            "that combination dispatches a non-fused kernel and materialises "
            "the full attention matrix. Use --attn-backend chunked (proven at "
            "32k by selftest D4/D5) and/or --no-gqa-sdpa."
            % (args.seq_len, major, minor)
        )
    out_dir = Path(args.out_dir)
    # EVERY rank creates/ sees out_dir: the resume path checks
    # ckpt_path.exists() per rank, and a rank-1 check racing a rank-0 mkdir
    # would make rank 1 train from scratch while rank 0 resumed — permanent
    # weight divergence under DDP.
    out_dir.mkdir(parents=True, exist_ok=True)

    bare = KislapTorch(cfg, grad_checkpointing=args.grad_checkpointing).to(device)
    if getattr(args, "logit_budget", 0):
        bare.logit_budget = int(args.logit_budget)
    if getattr(args, "compile", False):
        # Compile BEFORE the DDP wrap (documented PyTorch order). The compiled
        # wrapper is used only for forward calls; state_dict/num_params come
        # from `bare` (an OptimizedModule prefixes its keys with _orig_mod).
        # The chunked loss's variable tail chunk recompiles per shape: raise
        # the cache limit so a long run does not hit the default ceiling.
        # `from torch import _dynamo` — a bare `import torch._dynamo` would
        # bind `torch` locally and break the function (DDP smoke, T4).
        from torch import _dynamo

        _dynamo.config.cache_size_limit = 16
        bare = torch.compile(bare)
    model = bare
    if ddp_on:
        model = torch.nn.parallel.DistributedDataParallel(
            bare, device_ids=[rank]
        )
    # bare may now be an OptimizedModule wrapper: keep an uncompiled handle
    # for state_dict()/num_params() so checkpoints stay key-stable.
    params_host = getattr(bare, "_orig_mod", bare)
    n_params = params_host.num_params()
    if rank == 0:
        print(json.dumps({"event": "model", "params": n_params, "device": device,
                          "config": asdict(cfg)}), flush=True)

    muon, adamw = params_host.configure_optimizers(
        lr_matrix=args.lr_matrix, lr_other=args.lr_other, weight_decay=args.weight_decay
    )
    use_fp16 = device.startswith("cuda") and not args.bf16
    if args.bf16 and device.startswith("cuda") and not torch.cuda.is_bf16_supported():
        # T4 (sm_75) has no native bf16: PyTorch would silently emulate it
        # (or fail) and the run would be slow at best, wrong at worst.
        raise RuntimeError(
            "--bf16 requested but this GPU has no native bf16 support "
            f"({torch.cuda.get_device_name(0)}). Drop --bf16 for fp16 AMP."
        )
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16
    scaler = torch.amp.GradScaler(device.split(":")[0], enabled=use_fp16)

    # Per-rank data streams: with world_size > 1 each rank samples its own
    # random windows (seed + rank); the streams are independent, and the DDP
    # all-reduce averages their gradients exactly like a bigger batch.
    loader = ShardLoader(args.data_dir, args.seq_len, seed=args.seed + rank)
    if args.val_batches:
        val_loader = ShardLoader(
            args.val_data_dir or args.data_dir, args.seq_len, seed=args.seed + 991
        )
    else:
        val_loader = None

    start_step = 0
    tokens_seen = 0
    ckpt_path = out_dir / "latest.pt"
    init_from = getattr(args, "init_from", "") or ""
    if init_from:
        # SFT (and any staged run) starts from pretrained WEIGHTS with a
        # FRESH optimizer, a zero step counter and a zero token count.
        # Resume is a different operation: it restores the optimizer, the
        # scaler and the step, so a resumed SFT would continue the
        # pretraining step count and burn the schedule against a step
        # budget that was never meant for it. The config is compared, not
        # trusted: a checkpoint from a different architecture is a silent
        # way to fine-tune the wrong model.
        state = torch.load(init_from, map_location=device, weights_only=True)
        diff = config_mismatches(state.get("config") or {}, asdict(cfg))
        if diff:
            print(json.dumps({"event": "init_refused", "path": init_from,
                              "fields": diff}), flush=True)
            print(f"refusing to initialize from {init_from}: the architecture "
                  "differs (" + ", ".join(diff) + ")", flush=True)
            return 2
        params_host.load_state_dict(state["model"])
        if rank == 0:
            print(json.dumps({"event": "initialized_from", "path": init_from,
                              "from_step": int(state.get("step", 0)),
                              "from_tokens": int(state.get("tokens", 0))}),
                  flush=True)
    elif args.resume and ckpt_path.exists():
        # weights_only=True: the checkpoint holds tensors, primitives and
        # plain-int RNG state (the numpy PCG64 bit-generator state is ints,
        # not arrays), so the safe unpickler covers everything and a hostile
        # .pt under /kaggle/input can no longer execute arbitrary code.
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        diff = config_mismatches(state.get("config") or {}, asdict(cfg))
        if diff:
            # Refuse rather than silently train from scratch: the next save
            # would overwrite the other variant's checkpoint, and the log
            # would still look like a successful run.
            if rank == 0:
                print(json.dumps({"event": "resume_refused", "reason": "config mismatch",
                                  "fields": diff}), flush=True)
            if not getattr(args, "force_restart", False):
                print(
                    "refusing to train: a mismatched checkpoint would be overwritten.\n"
                    "Use --force-restart to start over deliberately, or a different --out-dir.",
                    flush=True,
                )
                return 2
            if rank == 0:
                print(json.dumps({"event": "restart_forced", "fields": diff}), flush=True)
        else:
            params_host.load_state_dict(state["model"])
            muon.load_state_dict(state["muon"])
            adamw.load_state_dict(state["adamw"])
            scaler.load_state_dict(state["scaler"])
            start_step = int(state["step"])
            tokens_seen = int(state.get("tokens", 0))
            # Restore the data stream too: without the RNG state a resumed run
            # replays the exact windows the first run saw. DDP workers keep
            # their own per-rank streams (seed + rank) — restoring rank 0's
            # stream to every rank would make them all read the same windows.
            rng_state = state.get("rng") or {}
            try:
                if rng_state.get("numpy") and world_size == 1:
                    loader.rng.bit_generator.state = rng_state["numpy"]
                if rng_state.get("torch") is not None:
                    torch.set_rng_state(rng_state["torch"].cpu())
                if device.startswith("cuda") and rng_state.get("cuda"):
                    torch.cuda.set_rng_state_all([s.cpu() for s in rng_state["cuda"]])
            except Exception as e:  # noqa: BLE001
                print(json.dumps({"event": "rng_restore_failed", "error": str(e)}), flush=True)
            if rank == 0:
                print(json.dumps({"event": "resumed", "step": start_step}), flush=True)

    tokens_at_start = tokens_seen
    if rank == 0:
        print(
            json.dumps(
                {
                    "event": "start",
                    "preset": cfg.name,
                    "params": cfg.param_count(),
                    "device": device,
                    "amp": "fp16" if use_fp16 else ("bf16" if args.bf16 else "fp32"),
                    "world_size": world_size,
                    "seed": args.seed,
                    "seq_len": args.seq_len,
                    "batch_size": args.batch_size,
                    "grad_accum": args.grad_accum,
                    "tokens_per_step": tokens_per_step(args.batch_size,
                                                       args.seq_len,
                                                       args.grad_accum),
                    "bundle_sha": os.environ.get("KISLAP_BUNDLE_SHA", ""),
                    "bundle_version": os.environ.get("KISLAP_BUNDLE_VERSION", ""),
                }
            ),
            flush=True,
        )

    def save(step: int) -> None:
        state = {
            "model": params_host.state_dict(),
            "muon": muon.state_dict(),
            "adamw": adamw.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "tokens": tokens_seen,
            "config": asdict(cfg),
            # The architecture's max_seq_len is NOT the context the model
            # was trained on. The probe needs the latter to label its
            # baseline honestly (the 53M pilots trained at seq 1024 while
            # their config allows 8192/32768).
            "train_seq_len": args.seq_len,
            # Which source produced these weights (audit P11). Empty when the
            # script was run directly rather than as a bundle.
            "bundle_sha": os.environ.get("KISLAP_BUNDLE_SHA", ""),
            "bundle_version": os.environ.get("KISLAP_BUNDLE_VERSION", ""),
            # Everything needed to reproduce this run. A ladder row without
            # its seed is not a measurement (audit track 11, YELLOW-1: the
            # published pilot_v2 row has no recorded seed at all).
            "run": _run_record(args, cfg, step_tokens),
            "rng": {
                "numpy": loader.rng.bit_generator.state,
                "torch": torch.get_rng_state(),
                "cuda": (torch.cuda.get_rng_state_all()
                         if device.startswith("cuda") else None),
            },
        }
        tmp = out_dir / "latest.pt.tmp"
        torch.save(state, tmp)
        os.replace(tmp, ckpt_path)
        # The step the checkpoint *actually* holds, next to it. ``latest.pt``
        # cannot be read without torch, so a publish step that resumes, or a
        # session stopped by --max-minutes, has no way to learn the real step
        # except by guessing the plan. That guess is what the Hub sidecar
        # would then claim.
        progress = {"step": step, "tokens": tokens_seen,
                    "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                              time.gmtime())}
        tmp_json = out_dir / "progress.json.tmp"
        tmp_json.write_text(json.dumps(progress))
        os.replace(tmp_json, out_dir / "progress.json")

    model.train()
    t0 = time.monotonic()
    step = start_step
    step_tokens = tokens_per_step(args.batch_size, args.seq_len, args.grad_accum)
    nonfinite = 0
    while step < args.steps:
        # -- learning rate
        lr_mult = wsd_lr(step, args.steps, args.warmup, args.decay_ratio, 1.0)
        for g in muon.param_groups:
            g["lr"] = args.lr_matrix * lr_mult
        for g in adamw.param_groups:
            g["lr"] = args.lr_other * lr_mult

        # -- forward/backward with accumulation
        muon.zero_grad(set_to_none=True)
        adamw.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro_idx in range(args.grad_accum):
            x, y = loader.batch(args.batch_size, device)
            # no_sync() covers the forward AND the backward (docs): gradients
            # accumulate locally; the group's last micro-step syncs.
            last_micro = micro_idx == args.grad_accum - 1
            ctx = (model.no_sync()
                   if (ddp_on and not last_micro) else contextlib.nullcontext())
            with ctx:
                with torch.autocast(device_type=device, dtype=amp_dtype,
                                    enabled=use_fp16 or args.bf16):
                    _, raw_loss = model(x, y)
                loss = raw_loss / args.grad_accum
                scaler.scale(loss).backward()
            # log the un-scaled-by-accumulation loss so train/val are comparable
            loss_sum += float(raw_loss.detach())
        if ddp_on:
            # Per-rank batches differ: one rank's non-finite loss must stop
            # EVERY rank, or the optimizer states silently fork.
            flag = torch.tensor(
                0.0 if math.isfinite(loss_sum) else 1.0, device=device
            )
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            loss_bad = flag.item() > 0
        else:
            loss_bad = not math.isfinite(loss_sum)
        if loss_bad:
            # A non-finite *loss* is not the GradScaler's normal overflow case
            # (that is inf grads with a finite loss, and the skipped step is
            # the fix). This means the forward pass itself blew up, so the run
            # is dead: abort instead of burning quota and storing a NaN
            # checkpoint (audit N15 / K10). One bad step is tolerated so a
            # single anomalous batch cannot kill a healthy run.
            nonfinite += 1
            if rank == 0:
                print(json.dumps({"event": "nonfinite", "step": step + 1,
                                  "streak": nonfinite}), flush=True)
            muon.zero_grad(set_to_none=True)
            adamw.zero_grad(set_to_none=True)
            # No scaler.update() here: nothing was unscaled or stepped, and
            # since torch 2.4 `update()` asserts that an inf-check was
            # recorded ("No inf checks were recorded prior to update"), so
            # calling it turned the tolerated-batch path into an
            # AssertionError — in fp16, which is exactly the T4 path (audit
            # R1). The scale is unchanged because no step happened.
            if nonfinite_action(nonfinite, args.max_nonfinite) == "abort":
                if rank == 0:
                    print(json.dumps({"event": "abort", "reason": "non-finite loss",
                                      "step": step + 1, "streak": nonfinite}), flush=True)
                return 4
            # Retry the step: no update happened, so neither the step counter
            # nor tokens_seen may advance — the dead batch used to burn the
            # step budget and shift the WSD schedule while doing no learning.
            continue
        nonfinite = 0
        scaler.unscale_(muon)
        scaler.unscale_(adamw)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(muon)
        scaler.step(adamw)
        scaler.update()
        if ddp_on:
            # Keep the AMP scale identical on every rank: per-rank overflow
            # histories (different batches) would otherwise fork the scale,
            # and DDP all-reduces SCALED gradients — mixed scales silently
            # corrupt the average. MIN adopts the most conservative scale.
            scale_t = torch.tensor([scaler.get_scale()], device=device,
                                   dtype=torch.float64)
            dist.all_reduce(scale_t, op=dist.ReduceOp.MIN)
            if float(scale_t.item()) != scaler.get_scale():
                scaler.update(float(scale_t.item()))

        step += 1
        # `step_tokens` is per rank (batch × seq × accum); under DDP one
        # optimizer step consumes world_size × that. Checkpoints and the
        # tokens/tok_per_s events are the run's provenance, so they must
        # count global tokens (audit R4).
        tokens_seen += step_tokens * world_size
        if rank == 0 and (step % args.log_every == 0 or step == start_step + 1):
            elapsed = time.monotonic() - t0
            print(
                json.dumps(
                    {
                        "event": "train",
                        "step": step,
                        "loss": round(loss_sum, 4),
                        "lr_m": round(muon.param_groups[0]["lr"], 6),
                        "lr_w": round(adamw.param_groups[0]["lr"], 6),
                        "tokens": tokens_seen,
                        "tok_per_s": int((tokens_seen - tokens_at_start) / max(1e-9, elapsed)),
                        "elapsed_s": round(elapsed, 1),
                    }
                ),
                flush=True,
            )
        if (val_loader is not None and rank == 0
                and (step % args.eval_every == 0 or step == args.steps)):
            bare.eval()
            # Same val windows at every eval: without this, model-vs-model and
            # tokenizer-vs-tokenizer comparisons are pure noise.
            val_loader.rng = np.random.default_rng(args.seed + 991)
            losses = []
            with torch.no_grad():
                for _ in range(args.val_batches):
                    x, y = val_loader.batch(args.batch_size, device)
                    with torch.autocast(device_type=device, dtype=amp_dtype, enabled=use_fp16 or args.bf16):
                        _, vl = model(x, y)
                    losses.append(float(vl))
            bare.train()
            val_loss = sum(losses) / len(losses)
            if not math.isfinite(val_loss):
                # Same rule as the training loss: a non-finite validation loss
                # means the weights are already poisoned. Do not save them.
                print(json.dumps({"event": "abort", "reason": "non-finite val loss",
                                  "step": step}), flush=True)
                return 4
            payload = {"event": "val", "step": step, "val_loss": round(val_loss, 4)}
            if args.bytes_per_token:
                payload["val_bpb"] = round(
                    bits_per_byte(val_loss, args.bytes_per_token), 4
                )
            print(json.dumps(payload), flush=True)
        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            save(step)
            print(json.dumps({"event": "ckpt", "step": step}), flush=True)
        if args.max_minutes:
            # A session budget, not a step budget. Rank 0 decides and every
            # rank must agree: one rank breaking early would leave the others
            # in a collective that never completes.
            over = torch.tensor(
                1.0 if (time.monotonic() - t0) >= args.max_minutes * 60.0 else 0.0,
                device=device)
            if ddp_on:
                dist.all_reduce(over, op=dist.ReduceOp.MAX)
            if over.item():
                if rank == 0:
                    print(json.dumps({
                        "event": "budget_reached",
                        "step": step,
                        "elapsed_min": round((time.monotonic() - t0) / 60.0, 1),
                        "steps_total": args.steps,
                    }), flush=True)
                    save(step)
                break

    if rank == 0:
        print(json.dumps({"event": "done", "steps": step, "tokens": tokens_seen}),
              flush=True)
    if ddp_on:
        dist.destroy_process_group()
    return 0


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Kislap pretraining")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--val-data-dir", default=None,
                        help="holdout shards; defaults to <data-dir>/val when "
                             "that directory holds *.bin, else --data-dir")
    parser.add_argument("--bytes-per-token", type=float, default=0.0,
                        help="when set, val events include vocab-invariant val_bpb")
    parser.add_argument("--out-dir", default="/kaggle/working/run")
    parser.add_argument("--preset", default="pilot", choices=["pilot", "nano", "nano_v2", "micro"])
    parser.add_argument("--config-json", default=None, help="path to JSON config (overrides preset)")
    parser.add_argument("--vocab-size", type=int, default=0,
                        help="override the preset vocabulary (must match the tokenizer)")
    parser.add_argument("--embed-scale", type=float, default=None,
                        help="scale embeddings after lookup (0 disables; sqrt(dim) is Gemma)")
    parser.add_argument("--logit-softcap", type=float, default=None,
                        help="soft-cap logits (0 disables; 30.0 is the modded-nanogpt setting)")
    parser.add_argument("--local-window", type=int, default=None,
                        help="override the sliding-window size")
    parser.add_argument("--untie-embeddings", action="store_true")
    parser.add_argument("--no-zero-init", action="store_true",
                        help="disable zero-init of wo/w2 (ablation)")
    parser.add_argument("--no-wd-exclude-embeddings", action="store_true",
                        help="apply weight decay to embeddings (ablation)")
    parser.add_argument("--no-gqa-sdpa", action="store_true",
                        help="materialise K/V repeats instead of native SDPA GQA")
    parser.add_argument("--attn-backend", default=None,
                        choices=["sdpa", "flex", "chunked"],
                        help="attention backend (default: the config's own). "
                             "'chunked' is the long-context path proven on sm75 "
                             "by selftest D4/D5 (no (T,T) mask is materialised)")
    parser.add_argument("--rope-theta", type=float, default=None,
                        help="override rope_theta — the staged-context discipline: "
                             "theta tracks the training length (docs/research/"
                             "context-1m.md), so later stages raise it")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8, help="per-device micro batch")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--ddp", action="store_true",
                        help="train across every visible CUDA GPU "
                             "(torch.multiprocessing.spawn; needs NCCL)")
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the model (T4-verified in the "
                             "selftest before the big run; optimizers stay eager)")
    parser.add_argument("--logit-budget", type=int, default=0,
                        help="bytes of fp32 logits per loss chunk (0 = 32 MB default); "
                             "bigger = fewer matmuls, more peak memory")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--max-minutes", type=float, default=0.0,
                        help="stop cleanly (saving) after this much wall-clock "
                             "time; a per-session budget, not a step budget, so "
                             "resuming with the same --steps finishes the plan")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--decay-ratio", type=float, default=0.3)
    parser.add_argument("--lr-matrix", type=float, default=0.01)
    parser.add_argument("--lr-other", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-nonfinite", type=int, default=3,
                        help="abort after this many consecutive non-finite losses "
                             "(0 disables the guard, which is for reproducing old runs)")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--val-batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--init-from", default="",
                        help="start from this checkpoint's WEIGHTS only (fresh "
                             "optimizer, step and token count) — the SFT entry "
                             "point; the architecture is compared, not trusted")
    parser.add_argument("--force-restart", action="store_true",
                        help="train from scratch even if an existing checkpoint has a "
                             "different config (it will be overwritten)")
    args = parser.parse_args(argv)
    # --val-data-dir defaults to the sibling `val/` directory the corpus
    # builder writes, NOT to --data-dir (audit R3): `ShardLoader` does not
    # recurse, so the old default silently validated on the training shards
    # and every val_bpb was in-sample. Say so when no holdout exists.
    if args.val_batches and not args.val_data_dir:
        candidate = os.path.join(args.data_dir, "val")
        if glob.glob(os.path.join(candidate, "*.bin")):
            args.val_data_dir = candidate
        else:
            print(json.dumps({"event": "val_same_as_train",
                              "val_data_dir": args.data_dir,
                              "note": "no val/*.bin next to --data-dir: "
                                      "validation reads the training shards"}),
                  flush=True)
    if args.ddp:
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            print(json.dumps({"event": "ddp_unavailable",
                              "gpus": torch.cuda.device_count()
                              if torch.cuda.is_available() else 0,
                              "action": "single-GPU fallback"}), flush=True)
            return train(args)
        world_size = torch.cuda.device_count()
        # torch.multiprocessing.spawn: notebook/kernel-safe (no torchrun
        # launcher needed). args is an argparse.Namespace — picklable.
        torch.multiprocessing.spawn(_ddp_worker, args=(world_size, args),
                                    nprocs=world_size, join=True)
        return 0
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
