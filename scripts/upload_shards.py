#!/usr/bin/env python3
"""Upload token shards to an HF **dataset** repo, with a manifest.

The corpus build is sliced across runners (``KISLAP_JOB_INDEX`` /
``KISLAP_JOB_COUNT`` in ``pilot_data/prepare.py``), so the upload has to be
slice-aware: each job writes its own ``train_j3_00000.bin`` and pushes it
under ``slices/j3/``, and the manifest records which slices exist so a
half-finished build is never mistaken for a complete one.

Why a manifest at all: a 200 MB uint16 shard is opaque. Without a recorded
sha256 there is no way to tell a truncated download from a good one, and the
training run would discover it as a silently short shard. The manifest is
small, so it is the **last entry of the single commit**: the hub applies the
operations in order, so the manifest is present only if its payload is. One
commit per slice also matters because the Hub rate-limits commit creation
(HTTP 429, 128 per repo per hour); a per-file loop spent nine commits per job
and the seven-job 4 B build exhausted that budget mid-matrix.

Usage:
  python3 scripts/upload_shards.py <dir> --repo <owner/name> [--prefix slices/j0]
                                  [--repo-type dataset] [--public] [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.console.vault import Vault  # noqa: E402
from kislap.train.hf_hub import HfHub  # noqa: E402

#: Token shards are uint16, so bytes/2 is the token count exactly.
BYTES_PER_TOKEN = 2


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def collect(root: Path):
    """Every payload file under ``root``, plus the shard accounting.

    ``val/`` is part of the payload (the pilot trainer reads ``val/*.bin``),
    so it is included and recorded separately: mixing a holdout into the
    train-token total would overstate the corpus by the val size.
    """
    train, val = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix == ".bin":
            (val if path.parent.name == "val" else train).append(path)
        elif path.name.startswith("meta") and path.suffix == ".json":
            continue          # the manifest supersedes it; it still uploads
        else:
            continue
    return train, val


def main() -> int:
    ap = argparse.ArgumentParser(description="upload token shards + manifest")
    ap.add_argument("directory")
    ap.add_argument("--repo", required=True, help="owner/name of the dataset repo")
    ap.add_argument("--prefix", default="", help="destination directory in the repo")
    ap.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--token-env", default="HF_TOKEN",
                    help="read the token from this env var before the vault")
    args = ap.parse_args()

    root = Path(args.directory)
    if not root.is_dir():
        print(f"error: not a directory: {root}")
        return 2

    train, val = collect(root)
    if not train:
        # An empty push is the "the build silently produced nothing" failure
        # class; it must be an error, not a green no-op.
        print(f"error: no train *.bin under {root}")
        return 2

    entries, total_train, total_val = [], 0, 0
    for kind, files in (("train", train), ("val", val)):
        for path in files:
            size = path.stat().st_size
            tokens = size // BYTES_PER_TOKEN
            entries.append({
                "path": str(path.relative_to(root)).replace(os.sep, "/"),
                "kind": kind,
                "bytes": size,
                "tokens": tokens,
                "sha256": sha256_file(path),
            })
            if kind == "train":
                total_train += tokens
            else:
                total_val += tokens

    meta = {}
    for candidate in (root / "meta.json",):
        if candidate.is_file():
            try:
                meta = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "directory": str(root),
        "prefix": args.prefix,
        "job_index": meta.get("job_index"),
        "job_count": meta.get("job_count"),
        "tokenizer_sha256": meta.get("tokenizer_sha256"),
        "vocab_size": meta.get("vocab_size"),
        "train_tokens": total_train,
        "val_tokens": total_val,
        "shards": len(train),
        "files": entries,
    }
    print(json.dumps({k: manifest[k] for k in
                      ("shards", "train_tokens", "val_tokens", "job_index",
                       "job_count")}, indent=2))

    if args.dry_run:
        print("dry run: nothing uploaded")
        return 0

    token = os.environ.get(args.token_env) or Vault().get("huggingface")
    if not token:
        print(f"error: no token in {args.token_env} or the vault "
              "(scripts/set_credential.py huggingface)")
        return 2
    hub = HfHub(token=token)
    hub.create_repo(args.repo, repo_type=args.repo_type, private=not args.public)

    def dest(rel: str) -> str:
        return f"{args.prefix.strip('/')}/{rel}".lstrip("/")

    # The manifest is built before the upload (it describes the payload), but
    # it is listed *last* so a reader that inspects the commit sees the slice
    # completed only after its shards.
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    items = []
    for entry in entries:
        local = root / entry["path"]
        print(f"upload {entry['path']} ({entry['bytes'] / 1e6:.0f} MB)")
        items.append((str(local), dest(entry["path"])))
    for name in sorted(p.name for p in root.glob("meta*.json")):
        items.append((str(root / name), dest(name)))
    items.append((str(manifest_path), dest("manifest.json")))

    # One commit per slice. The Hub rate-limits commit *creation* (HTTP 429,
    # 128 per repo per hour), and a per-file loop spent nine commits per job —
    # enough to exhaust the budget of a seven-job run.
    hub.upload_paths(args.repo, items, repo_type=args.repo_type,
                     commit_summary=f"slice {args.prefix or '.'} "
                                     f"({len(entries)} shard(s))")
    print(f"uploaded {len(entries)} shard(s) to {args.repo}/{dest('')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
