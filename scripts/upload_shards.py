#!/usr/bin/env python3
"""Upload token shards to an HF **dataset** repo, with a manifest.

The corpus build is sliced across runners (``KISLAP_JOB_INDEX`` /
``KISLAP_JOB_COUNT`` in ``pilot_data/prepare.py``), so the upload has to be
slice-aware: each job writes its own ``train_j3_00000.bin`` and pushes it
under ``slices/j3/``, and the manifest records which slices exist so a
half-finished build is never mistaken for a complete one.

This file is only the CLI: it resolves the token (env, then the phone's
vault) and creates the repo. Everything about *what* a slice is, and the
single-commit rule that keeps the Hub's 128-commits-per-hour limit from
killing a seven-job run, lives in ``kislap/train/hf_slice.py`` so the Kaggle
kernel can publish with the same code instead of a copy.

Usage:
  python3 scripts/upload_shards.py <dir> --repo <owner/name> [--prefix slices/j0]
                                  [--repo-type dataset] [--public] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.console.vault import Vault  # noqa: E402
from kislap.train.hf_hub import HfHub, HfHubError  # noqa: E402
from kislap.train.hf_slice import build_manifest, upload_manifest  # noqa: E402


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

    try:
        manifest = build_manifest(root, prefix=args.prefix)
    except HfHubError as e:
        print(f"error: {e}")
        return 2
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
    # Same manifest that the dry run printed: hashing 2 GB twice would cost
    # more than the upload itself.
    upload_manifest(hub, root, args.repo, manifest, repo_type=args.repo_type)
    return 0


if __name__ == "__main__":
    sys.exit(main())
