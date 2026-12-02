"""Download selected Kaggle kernel outputs (stdlib, resumable).

Usage:
    python3 scripts/fetch_outputs.py <slug> [--only name1,name2] [--dir DIR]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kislap.console.vault import Vault  # noqa: E402
from kislap.train.kaggle_api import KaggleApi  # noqa: E402

OWNER = "caasiyatnilab"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--only", default="", help="comma-separated file names to keep")
    ap.add_argument("--dir", default="")
    ap.add_argument("--skip-larger-than", type=int, default=0,
                    help="skip files above this many bytes (0 = no limit)")
    args = ap.parse_args()

    api = KaggleApi(token=Vault().get("kaggle"))
    out = api.kernel_output(OWNER, args.slug)
    dest = args.dir or os.path.join("artifacts", args.slug, "output")
    os.makedirs(dest, exist_ok=True)

    keep = {n.strip() for n in args.only.split(",") if n.strip()}
    log = out.get("log") or ""
    if log:
        path = os.path.join(dest, f"{args.slug}.log")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(log)
        print(f"log -> {path} ({len(log)} chars)")

    for item in out.get("files") or []:
        name = item.get("fileName") or ""
        url = item.get("url")
        if not name or not url:
            continue
        if keep and name not in keep and os.path.basename(name) not in keep:
            # Kaggle lists subdirectory outputs as "subdir/file.bin" — match
            # the --only names against the basename too
            print(f"skip {name}")
            continue
        safe = os.path.basename(name)
        path = os.path.join(dest, safe)
        print(f"download {safe} ...", flush=True)
        api._download_file(url, path)
        print(f"  -> {safe} ({os.path.getsize(path)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
