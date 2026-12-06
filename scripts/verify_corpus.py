#!/usr/bin/env python3
"""Verify a sliced corpus on the Hub **before** a training run spends GPU on it.

Seven jobs built seven slices; nothing about that process guarantees they
agree. The failure this catches is the expensive, quiet one: a slice built
against a different tokenizer, or with a quota computed from a different
``job_count``, still trains — it just trains on a mixture nobody chose, and the
loss curve cannot tell you.

So the check is on the *manifests*, not the bytes: it costs a few kilobytes and
runs in seconds. ``kislap/train/hf_corpus.py`` re-hashes the payload at download
time, which is where a corrupt shard is caught; here the question is whether
the seven slices are the same corpus.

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
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.train.hf_corpus import list_slices  # noqa: E402
from kislap.train.hf_hub import DEFAULT_ENDPOINT, open_stream  # noqa: E402

BYTES_PER_TOKEN = 2


def check_manifests(manifests: Dict[str, Dict[str, Any]],
                    target: Optional[int] = None) -> Tuple[Dict[str, Any], List[str]]:
    """Cross-check ``{slice_name: manifest}``; returns ``(summary, problems)``.

    Pure: the caller fetches, this decides. Every problem string names the
    slice it came from, because "the corpus is inconsistent" is not actionable.
    """
    problems: List[str] = []
    names = sorted(manifests, key=lambda n: int(n.lstrip("j")))
    if not names:
        return {"slices": 0}, ["no slices: nothing to verify"]

    declared_counts = {m.get("job_count") for m in manifests.values()}
    counts = {c for c in declared_counts if isinstance(c, int)}
    if len(counts) > 1:
        problems.append(f"slices disagree on job_count: {sorted(counts)}")
    count = counts.pop() if len(counts) == 1 else None
    if count is not None:
        expect = {f"j{i}" for i in range(count)}
        missing = sorted(expect - set(names), key=lambda n: int(n.lstrip("j")))
        extra = sorted(set(names) - expect, key=lambda n: int(n.lstrip("j")))
        if missing:
            problems.append(f"job_count={count} but slices {missing} are absent")
        if extra:
            problems.append(f"job_count={count} but slices {extra} exist")

    shas = {n: m.get("tokenizer_sha256") for n, m in manifests.items()}
    if any(v is None for v in shas.values()):
        problems.append("some slice manifests carry no tokenizer_sha256")
    elif len(set(shas.values())) > 1:
        groups = {}
        for name, digest in shas.items():
            groups.setdefault(str(digest), []).append(name)
        problems.append("slices were built with different tokenizers: "
                        + ", ".join(f"{d[:12]}…={v}" for d, v in groups.items()))

    vocab = {m.get("vocab_size") for m in manifests.values()}
    if len(vocab - {None}) > 1:
        problems.append(f"slices disagree on vocab_size: {sorted(vocab, key=str)}")

    total_train = total_val = 0
    rows = []
    for name in names:
        m = manifests[name]
        train = int(m.get("train_tokens") or 0)
        val = int(m.get("val_tokens") or 0)
        total_train += train
        total_val += val
        if train <= 0:
            problems.append(f"{name}: no training tokens")
        if val <= 0:
            problems.append(f"{name}: no validation tokens")
        # The manifest's own arithmetic: per-file claims must add up, and
        # uint16 makes tokens exactly bytes/2. A drift here means the manifest
        # was hand-edited or built by a different BYTES_PER_TOKEN.
        for entry in m.get("files", []):
            if int(entry.get("tokens", -1)) != int(entry.get("bytes", 0)) // BYTES_PER_TOKEN:
                problems.append(f"{name}: {entry.get('path')} tokens != bytes/2")
        claimed = sum(int(e.get("tokens", 0)) for e in m.get("files", [])
                      if e.get("kind") == "train")
        if claimed != train:
            problems.append(f"{name}: files sum to {claimed} train tokens, "
                            f"manifest says {train}")
        rows.append({"slice": name, "train_tokens": train, "val_tokens": val,
                     "shards": m.get("shards")})

    if target and total_train:
        # A 2 % band: quotas are per-slice integers and val is carved out of
        # the same budget, so the sum is never exactly the round number.
        drift = abs(total_train - target) / target
        if drift > 0.02:
            problems.append(f"total train tokens {total_train:,} is "
                            f"{drift:.1%} off the {target:,} target")

    summary = {
        "slices": len(names),
        "job_count": count,
        "tokenizer_sha256": next((v for v in shas.values() if v), None),
        "train_tokens": total_train,
        "val_tokens": total_val,
        "rows": rows,
    }
    return summary, problems


def _manifest_url(endpoint: str, repo: str, revision: str, name: str) -> str:
    return (f"{endpoint.rstrip('/')}/datasets/{repo}/resolve/{revision}"
            f"/slices/{name}/manifest.json")


def fetch_manifest(url: str, token: Optional[str], timeout: float = 60.0) -> Dict[str, Any]:
    headers = {"User-Agent": "kislap/0.0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with open_stream(url, headers, timeout=timeout) as resp:
        return json.loads(resp.read())


def main() -> int:
    ap = argparse.ArgumentParser(description="verify a sliced corpus on the Hub")
    ap.add_argument("repo", help="owner/name of the corpus dataset")
    ap.add_argument("--target", type=int, default=None,
                    help="expected total train tokens (the dispatch's total_tokens)")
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
        url = _manifest_url(args.endpoint, args.repo, args.revision, name)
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
