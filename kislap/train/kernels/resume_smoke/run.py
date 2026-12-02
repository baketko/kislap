# Kislap resume smoke (Kaggle GPU kernel, internet on).
#
# Proves the end-to-end resume claim the audit kept open: a checkpoint that
# was trained on Kaggle, downloaded to the phone (554 MB, audit A33's failed
# case), and re-uploaded to the Hub resumes into a live training run through
# pretrain.py's actual --resume path — not the micro round-trip the selftest's
# I1 check covers.
#
#   1. download the published checkpoint (full artifact, sha-pinned)
#   2. run pretrain.main(--resume) for three steps past the saved step on a
#      toy shard
#   3. assert the "resumed" event fired at the saved step, the first post-
#      resume loss is finite, and the run finishes clean
#
# The checkpoint is the pilot v2 run (52,850,432 params, bpe64k corpus,
# val_loss 4.9581 @ step 300) — see artifacts/kislap-pilot-train/.
import hashlib
import json
import math
import os
import random
import sys
import urllib.request
from array import array

import torch

WORK = "/kaggle/working"
CKPT_URL = (
    "https://huggingface.co/Caasiyatnilab/kislap-pilot/resolve/main/pilot-v2-64k/latest.pt"
)
# Pinned: the bytes the phone uploaded. A silently replaced checkpoint would
# turn this from a resume proof into a test of unknown provenance.
EXPECTED_SHA256 = "2b981143fa147a57d12c106bcbab55ff09038d3dc3be4cc175dfeb825068632c"


def log(**kw):
    print(json.dumps(kw), flush=True)


class _Tee:
    def __init__(self, *streams):
        self._streams = streams

    def write(self, s):
        for st in self._streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self._streams:
            st.flush()


def main() -> int:
    log(event="start", gpu=torch.cuda.get_device_name(0)
        if torch.cuda.is_available() else None)

    # -- 1. download the real checkpoint and verify its bytes
    ckpt_path = os.path.join(WORK, "run", "latest.pt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    log(event="downloading", url=CKPT_URL)
    urllib.request.urlretrieve(CKPT_URL, ckpt_path)
    with open(ckpt_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    if sha != EXPECTED_SHA256:
        log(event="fatal", error="checkpoint sha mismatch",
            expected=EXPECTED_SHA256, got=sha)
        return 2
    log(event="downloaded", sha256=sha[:16], bytes=os.path.getsize(ckpt_path))

    # -- 2. recover the run config + step from the artifact itself
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg_dict = state.get("config")
    if not cfg_dict:
        log(event="fatal", error="checkpoint has no config")
        return 2
    start_step = int(state["step"])
    cfg_path = os.path.join(WORK, "ckpt_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f)
    log(event="checkpoint", step=start_step, tokens=int(state.get("tokens", 0)),
        vocab=cfg_dict.get("vocab_size"))

    # -- 3. toy shard: random uint16 ids inside the checkpoint's vocabulary
    vocab = int(cfg_dict["vocab_size"])
    data_dir = os.path.join(WORK, "toy")
    os.makedirs(data_dir, exist_ok=True)
    rng = random.Random(1337)
    toks = array("H", (rng.randrange(vocab) for _ in range(2_000_000)))
    with open(os.path.join(data_dir, "train_00000.bin"), "wb") as f:
        toks.tofile(f)

    # -- 4. resume for three steps past the saved step
    import contextlib
    import io

    from kislap.train import pretrain

    steps = start_step + 3
    argv = [
        "--data-dir", data_dir,
        "--out-dir", os.path.join(WORK, "run"),
        "--config-json", cfg_path,
        "--seq-len", "512",
        "--batch-size", "4",
        "--grad-accum", "2",
        "--grad-checkpointing",
        "--steps", str(steps),
        "--warmup", "5",
        "--decay-ratio", "0.3",
        "--lr-matrix", "0.01",
        "--lr-other", "0.001",
        "--log-every", "1",
        "--save-every", "100000",
        "--eval-every", "100000",
        "--val-batches", "0",
        "--seed", "1337",
    ]
    sink = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, sink)):
        rc = pretrain.main(argv)

    events = []
    for line in sink.getvalue().splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    resumed = [e for e in events if e.get("event") == "resumed"]
    trains = [e for e in events if e.get("event") == "train"]
    dones = [e for e in events if e.get("event") == "done"]

    assert rc == 0, f"pretrain.main returned {rc}"
    assert resumed and resumed[0].get("step") == start_step, \
        f"no resumed event at step {start_step}: {resumed}"
    post = [t for t in trains if t.get("step", 0) > start_step]
    assert post, "no training events after the resume point"
    assert all(math.isfinite(t.get("loss", float("nan"))) for t in post), \
        f"non-finite loss after resume: {post}"
    assert dones and dones[0].get("steps") == steps, f"unexpected done: {dones}"

    log(event="resume_ok", resumed_at=start_step, ran_to=steps,
        first_loss=post[0].get("loss"), final_loss=post[-1].get("loss"))
    print("RESUME_SMOKE_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
