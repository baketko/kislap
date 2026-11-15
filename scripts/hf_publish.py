#!/usr/bin/env python3
"""Publish a file to an HF repo (creates it if needed; private by default).

Usage:
  python3 scripts/hf_publish.py <repo_id> <local_file> \
      [--repo-type model|dataset] [--path-in-repo P] [--public]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.console.vault import Vault  # noqa: E402
from kislap.train.hf_hub import HfHub, HfHubError  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="HF Hub publisher")
    ap.add_argument("repo_id")
    ap.add_argument("local_file")
    ap.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    ap.add_argument("--path-in-repo", default=None)
    ap.add_argument("--public", action="store_true")
    args = ap.parse_args()

    token = Vault().get("huggingface")
    if not token:
        print("no huggingface token in vault — scripts/set_credential.py huggingface")
        return 2
    hub = HfHub(token=token)
    try:
        me = hub.whoami()
        print("signed in as", me.get("name"))
        hub.create_repo(args.repo_id, repo_type=args.repo_type, private=not args.public)
        data = Path(args.local_file).read_bytes()
        out = hub.upload_file(
            args.repo_id,
            Path(args.local_file).name,
            data,
            repo_type=args.repo_type,
            path_in_repo=args.path_in_repo,
        )
        print("uploaded:", str(out)[:200])
        return 0
    except HfHubError as e:
        print("error:", e)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
