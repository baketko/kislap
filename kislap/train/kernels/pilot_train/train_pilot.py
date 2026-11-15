# Kislap pilot training (Kaggle GPU kernel, internet on).
#
# Reads token shards produced by the kislap-pilot-data kernel (attached via
# kernel_sources) and trains the 53M pilot model with the bundled kislap
# modules (kaggle_run.py --bundle ...).
#
# Phase 1 (this version): short smoke run to validate the full loop on GPU.
import glob
import os


def find_shards():
    """Locate the shard directory with the most data (robust to mount paths)."""
    sizes = {}
    for root in ("/kaggle/input", "/kaggle/working"):
        for pattern in (root + "/**/*.bin",):
            for p in glob.glob(pattern, recursive=True):
                d = os.path.dirname(p)
                sizes[d] = sizes.get(d, 0) + os.path.getsize(p)
    if not sizes:
        return None
    return max(sizes, key=sizes.get)


def main() -> int:
    try:
        from kislap.train import pretrain
    except ImportError as e:
        print("kislap modules not bundled into this kernel:", e)
        return 2

    data_dir = find_shards()
    if not data_dir:
        print("no .bin shards found under /kaggle/input — attach kislap-pilot-data")
        return 3
    print("data dir:", data_dir)

    # The data kernel writes a held-out mix to <data_dir>/val.
    val_dir = os.path.join(os.path.dirname(data_dir.rstrip("/")), "val")
    if not os.path.isdir(val_dir):
        val_dir = os.path.join(data_dir, "val")
    if not os.path.isdir(val_dir):
        val_dir = None
    print("val dir:", val_dir)

    try:
        import torch

        print("torch", torch.__version__, "cuda:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("gpu:", torch.cuda.get_device_name(0))
    except ImportError:
        print("torch missing")
        return 4

    steps = int(os.environ.get("KISLAP_STEPS", "300"))
    preset = os.environ.get("KISLAP_PRESET", "pilot")
    seq_len = os.environ.get("KISLAP_SEQ_LEN", "1024")
    argv = [
        "--data-dir", data_dir,
        "--out-dir", "/kaggle/working/run",
        "--preset", preset,
        "--seq-len", seq_len,
        "--batch-size", "8",
        "--grad-accum", "8",
        "--grad-checkpointing",
        "--steps", str(steps),
        "--warmup", "20",
        "--decay-ratio", "0.3",
        "--lr-matrix", "0.01",
        "--lr-other", "0.001",
        "--log-every", "10",
        "--save-every", "100",
        "--eval-every", "100",
        "--val-batches", "4",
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
    print("pretrain argv:", argv, flush=True)
    return pretrain.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
