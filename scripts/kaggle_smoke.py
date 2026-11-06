#!/usr/bin/env python3
"""Push the smoke kernel to Kaggle, wait for it, download output + log.

Uses our stdlib Kaggle REST client (the official CLI cannot install on this
device — its dependency ``rpds-py`` needs a Rust toolchain).

Requires the Kaggle username:
  - env ``KISLAP_KAGGLE_USER=<username>``, or
  - vault entry ``kaggle_username`` (``scripts/set_credential.py kaggle_username``)

Options:
  --no-push   skip the push and only poll + download the latest version
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.console.vault import Vault  # noqa: E402
from kislap.train import jobs  # noqa: E402
from kislap.train.kaggle_api import KaggleApi, KaggleApiError  # noqa: E402

ARTIFACTS = ROOT / "artifacts" / "kaggle-smoke"
KERNEL_SRC = ROOT / "kislap" / "train" / "kernels" / "smoke" / "smoke.py"
TERMINAL = ("complete", "error", "cancel", "fail")


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle smoke run")
    parser.add_argument("--no-push", action="store_true", help="skip the push step")
    args = parser.parse_args()

    vault = Vault()
    token = vault.get("kaggle")
    if not token:
        print("no kaggle token in vault — run scripts/set_credential.py kaggle")
        return 2

    owner = jobs.resolve_owner(vault=vault)
    if not owner:
        print(
            "no kaggle username found. Set it once:\n"
            "  python3 scripts/set_credential.py kaggle_username\n"
            "(paste your Kaggle username on stdin), or export "
            "KISLAP_KAGGLE_USER=<username>"
        )
        return 3

    api = KaggleApi(token=token)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    if not args.no_push:
        code = KERNEL_SRC.read_text(encoding="utf-8")
        meta = jobs.build_metadata(
            owner=owner,
            slug="kislap-smoke",
            code_file="smoke.py",
            title="Kislap Smoke",
            is_private=True,
            enable_gpu=False,
            enable_internet=True,
        )
        print(f"pushing {meta['id']} ...")
        try:
            response = api.push_kernel(meta, code)
        except KaggleApiError as e:
            print("push failed:", e)
            return 4
        print("push response:", response)
    else:
        print("skipping push (--no-push)")

    deadline = time.monotonic() + 20 * 60
    delay = 10.0
    consecutive_errors = 0
    while True:
        try:
            data = api.kernel_status(owner, "kislap-smoke")
            consecutive_errors = 0
        except KaggleApiError as e:
            consecutive_errors += 1
            print(f"status error ({consecutive_errors}/5):", str(e)[:140], flush=True)
            if consecutive_errors >= 5:
                return 5
            time.sleep(delay)
            continue
        status = str(data.get("status", ""))
        failure = data.get("failureMessage")
        print("status:", status, ("| failure: " + str(failure)) if failure else "", flush=True)
        if any(t in status.lower() for t in TERMINAL):
            break
        if time.monotonic() > deadline:
            print("timed out waiting for kernel")
            return 6
        time.sleep(delay)
        delay = min(delay * 1.5, 60.0)

    print("downloading output ...")
    try:
        files = api.download_output(owner, "kislap-smoke", str(ARTIFACTS / "output"))
    except KaggleApiError as e:
        print("output download failed:", e)
        return 7
    for f in files:
        print("  wrote", f)

    result = ARTIFACTS / "output" / "kislap_smoke_result.txt"
    log = ARTIFACTS / "output" / "kislap-smoke.log"
    if result.exists():
        print("result:", result.read_text(encoding="utf-8").strip())
    if log.exists():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        print("log tail:")
        for line in lines[-15:]:
            print("  ", line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
