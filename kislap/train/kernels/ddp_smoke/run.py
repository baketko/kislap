# Kislap DDP smoke (Kaggle GPU kernel, T4 x2, internet on).
#
# Proves the Phase D2 contract on the hardware that will run the Nano:
# pretrain.py --ddp spawns one worker per visible GPU (torch.multiprocessing
# spawn, NCCL), each rank samples its own shard stream, gradients all-reduce
# per step, the non-finite guard is rank-collective, and rank 0 owns the
# checkpoint. 8 steps on a toy shard; every rank's loss must be finite and
# the run must finish clean on both ranks.
#
# Run: python3 scripts/kaggle_run.py ddp_smoke --gpu \
#        --bundle kislap/config.py,kislap/train/pretrain.py,kislap/train/model_torch.py
import json
import os
import random
from array import array

import torch

WORK = "/kaggle/working"


def log(**kw):
    print(json.dumps(kw), flush=True)


def main() -> int:
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    log(event="start", gpus=n_gpus,
        names=[torch.cuda.get_device_name(i) for i in range(n_gpus)])
    if n_gpus < 2:
        log(event="fatal", error=f"this proof needs 2 GPUs, found {n_gpus}")
        return 2

    # toy shard: 1M random tokens INSIDE the pilot vocabulary (32000) —
    # ids past the vocab are embedding index out-of-bounds: a CUDA
    # device-side assert that kills both DDP ranks (found the hard way).
    data_dir = os.path.join(WORK, "toy")
    os.makedirs(data_dir, exist_ok=True)
    rng = random.Random(1337)
    toks = array("H", (rng.randrange(32000) for _ in range(1_000_000)))
    with open(os.path.join(data_dir, "train_00000.bin"), "wb") as f:
        toks.tofile(f)

    from kislap.train import pretrain

    argv = [
        "--data-dir", data_dir,
        "--out-dir", os.path.join(WORK, "run"),
        "--preset", "pilot",
        "--ddp",
        "--seq-len", "512",
        "--batch-size", "4",
        "--grad-accum", "2",
        "--grad-checkpointing",
        "--steps", "8",
        "--warmup", "2",
        "--decay-ratio", "0.3",
        "--lr-matrix", "0.01",
        "--lr-other", "0.001",
        "--log-every", "1",
        "--save-every", "4",
        "--eval-every", "100000",
        "--val-batches", "0",
        "--seed", "1337",
    ]
    rc = pretrain.main(argv)

    # the run's own JSONL events are the evidence: every train loss finite,
    # the final step reached, and a checkpoint saved by rank 0.
    ckpt = os.path.join(WORK, "run", "latest.pt")
    assert rc == 0, f"pretrain.main --ddp returned {rc}"
    assert os.path.exists(ckpt), "rank 0 did not save a checkpoint"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert int(state["step"]) == 8, f"checkpoint at step {state['step']}, want 8"
    log(event="ddp_ok", step=int(state["step"]),
        tokens=int(state.get("tokens", 0)),
        ckpt_mb=round(os.path.getsize(ckpt) / 1e6, 1))
    print("DDP_SMOKE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
