#!/usr/bin/env python3
"""Publish files to an HF repo (creates it if needed; private by default).

Files are streamed from disk: a 1.1 GB checkpoint costs one 1 MiB chunk of
memory, not 1.1 GB (audit P1). Small files still take the inline path, which
the Hub decides via ``preupload``.

Usage:
  python3 scripts/hf_publish.py <repo_id> <local_file> [<local_file> ...] \
      [--repo-type model|dataset] [--path-in-repo P] [--public]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.console.vault import Vault  # noqa: E402
from kislap.train.hf_hub import HfHub, HfHubError  # noqa: E402


def human(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n} B"


def main() -> int:
    ap = argparse.ArgumentParser(description="HF Hub publisher")
    ap.add_argument("repo_id")
    ap.add_argument("local_files", nargs="+")
    ap.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    ap.add_argument("--path-in-repo", default=None,
                    help="destination path (only with a single file)")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--summary", default=None)
    args = ap.parse_args()

    if args.path_in_repo and len(args.local_files) > 1:
        ap.error("--path-in-repo only makes sense with one file")

    token = Vault().get("huggingface")
    if not token:
        print("no huggingface token in vault — scripts/set_credential.py huggingface")
        return 2
    hub = HfHub(token=token)
    try:
        me = hub.whoami()
        print("signed in as", me.get("name"))
        hub.create_repo(args.repo_id, repo_type=args.repo_type, private=not args.public)
        for local in args.local_files:
            if not os.path.isfile(local):
                print(f"error: no such file: {local}")
                return 1
            size = os.path.getsize(local)
            print(f"uploading {local} ({human(size)}) ...", flush=True)
            out = hub.upload_path(
                args.repo_id,
                local,
                repo_type=args.repo_type,
                path_in_repo=args.path_in_repo,
                commit_summary=args.summary,
            )
            ok = out.get("success") or out.get("commitId") or out.get("commitOid")
            print("  ->", "ok" if ok else str(out)[:200])
        return 0
    except HfHubError as e:
        print("error:", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
