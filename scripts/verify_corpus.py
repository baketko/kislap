#!/usr/bin/env python3
"""Verify a sliced corpus on the Hub **before** a training run spends GPU on it.

Seven jobs built seven slices; nothing about that process guarantees they
agree. The failure this catches is the expensive, quiet one: a slice built
against a different tokenizer, or missing because its upload died, still
trains — it just trains on a mixture nobody chose, and the loss curve cannot
tell you.

The logic lives in :mod:`kislap.train.corpus_check`, because
``hf_corpus.fetch_corpus`` runs the same check before it downloads a byte: a
verification that only exists as a CLI is a verification that never runs.

Usage:
  python3 scripts/verify_corpus.py Caasiyatnilab/kislap-corpus
  python3 scripts/verify_corpus.py <repo> --target 4000000000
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

from kislap.train.corpus_check import (  # noqa: E402
    check_manifests,
    fetch_manifest,
    manifest_url,
)
from kislap.train.hf_corpus import list_slices  # noqa: E402
from kislap.train.hf_hub import DEFAULT_ENDPOINT  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="verify a sliced corpus on the Hub")
    ap.add_argument("repo", help="owner/name of the corpus dataset")
    ap.add_argument("--target", type=int, default=None,
                    help="expected total train tokens (default: the manifests' "
                         "global_target_tokens)")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--token-env", default="HF_TOKEN")
    args = ap.parse_args()

    token = os.environ.get(args.token_env)
    if not token:
        from kislap.console.vault import Vault

        token = Vault().get("huggingface")
    if not token:
        print(f"error: no token in {args.token_env} or the vault")
        return 2

    try:
        names = list_slices(args.repo, token=token, revision=args.revision,
                            endpoint=args.endpoint)
    except Exception as e:  # noqa: BLE001 — a CLI reports, it does not raise
        print(f"error: cannot list slices: {type(e).__name__}: {e}")
        return 2

    manifests = {}
    for name in names:
        url = manifest_url(args.endpoint, args.repo, args.revision, name)
        try:
            manifests[name] = fetch_manifest(url, token)
        except Exception as e:  # noqa: BLE001
            print(f"error: {name}: cannot read manifest: {type(e).__name__}: {e}")
            return 2

    summary, problems = check_manifests(manifests, target=args.target)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    for row in summary["rows"]:
        print(f"  {row['slice']}  train {row['train_tokens']:>12,}  "
              f"val {row['val_tokens']:>10,}  shards {row['shards']}")
    if problems:
        for line in problems:
            print(f"INCONSISTENT: {line}")
        return 1
    print("OK: every slice agrees")
    return 0


if __name__ == "__main__":
    sys.exit(main())
