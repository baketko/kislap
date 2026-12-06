#!/usr/bin/env python3
"""Generic Kaggle runner: push/poll/download a kernel from kislap/train/kernels.

Usage:
    python3 scripts/kaggle_run.py <kernel_name> [--no-push] [--gpu] [--timeout-min 90]

The kernel folder must contain exactly one .py file (the code) and lives at
``kislap/train/kernels/<kernel_name>/``. Outputs land in
``artifacts/kaggle-<slug>/output/``.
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
from kislap.train import jobs, secrets  # noqa: E402
from kislap.train.kaggle_api import KaggleApi, KaggleApiError  # noqa: E402

KERNELS_DIR = ROOT / "kislap" / "train" / "kernels"
TERMINAL = ("complete", "error", "cancel", "fail")


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle kernel runner")
    parser.add_argument("kernel", help="kernel folder name under kislap/train/kernels/")
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--gpu", action="store_true", help="enable GPU on the kernel")
    parser.add_argument(
        "--tpu",
        action="store_true",
        help="enable TPU v5e-8 on the kernel (mutually exclusive with --gpu)",
    )
    parser.add_argument("--timeout-min", type=int, default=90)
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="do not download output files (multi-GB shards); fetch the log only",
    )
    parser.add_argument(
        "--ablation",
        default=None,
        metavar="NAME_OR_PATH",
        help="inject ablations/<NAME>.json as KISLAP_CONFIG_JSON",
    )
    parser.add_argument(
        "--bundle",
        default="",
        help="comma-separated repo-relative module paths to embed into the kernel "
        "(e.g. kislap/config.py,kislap/train/model_torch.py,kislap/train/pretrain.py)",
    )
    parser.add_argument(
        "--kernel-source",
        action="append",
        default=[],
        help="attach another kernel's output as input (owner/slug); repeatable",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="set an environment variable inside the kernel; repeatable",
    )
    args = parser.parse_args()

    if args.gpu and args.tpu:
        print("--gpu and --tpu are mutually exclusive: Kaggle's accelerator is one switch")
        return 2

    folder = KERNELS_DIR / args.kernel
    if not folder.is_dir():
        print(f"no such kernel folder: {folder}")
        return 2
    py_files = sorted(folder.glob("*.py"))
    if len(py_files) != 1:
        print(f"expected exactly one .py in {folder}, found {len(py_files)}")
        return 2
    code_file = py_files[0].name

    slug = "kislap-" + args.kernel.replace("_", "-")
    title = slug.replace("-", " ").title()

    vault = Vault()
    token = vault.get("kaggle")
    if not token:
        print("no kaggle token in vault — run scripts/set_credential.py kaggle")
        return 3
    owner = jobs.resolve_owner(vault=vault)
    if not owner:
        print("no kaggle username — scripts/set_credential.py kaggle_username")
        return 3

    api = KaggleApi(token=token)
    art = ROOT / "artifacts" / f"kaggle-{slug}"
    art.mkdir(parents=True, exist_ok=True)

    if not args.no_push:
        meta = jobs.build_metadata(
            owner=owner,
            slug=slug,
            code_file=code_file,
            title=title,
            is_private=True,
            enable_gpu=args.gpu,
            enable_tpu=args.tpu,
            enable_internet=True,
            kernel_sources=args.kernel_source,
        )
        code = py_files[0].read_text(encoding="utf-8")
        if args.ablation:
            abl_path = Path(args.ablation)
            if not abl_path.exists():
                abl_path = ROOT / "ablations" / f"{args.ablation}.json"
            if not abl_path.exists():
                print(f"ablation config not found: {args.ablation}")
                return 2
            args.env.append("KISLAP_CONFIG_JSON=" + abl_path.read_text(encoding="utf-8"))
            print("ablation:", abl_path)
        if args.env:
            # A value here is embedded in the *source* of a pushed kernel, and
            # pushed source is retrievable via kernels_pull. Refuse credentials.
            leaked = secrets.find_secret_env(args.env)
            if leaked:
                for key, reason in leaked:
                    print(f"refusing to push: env {key} looks like a secret ({reason})")
                print("Kaggle has no API for kernel secrets, and pushed source is")
                print("retrievable. Attach the secret in the Kaggle UI (Settings >")
                print("Secrets) and read it with os.environ inside the kernel.")
                return 2
            prefix = ["import os as _kislap_os"]
            for item in args.env:
                key, _, value = item.partition("=")
                prefix.append(f"_kislap_os.environ[{key!r}] = {value!r}")
            code = "\n".join(prefix) + "\n" + code
            print("env keys:", secrets.env_keys(args.env))
        bundle_paths = [p.strip() for p in args.bundle.split(",") if p.strip()]
        if bundle_paths:
            code = jobs.bundle_sources(code, bundle_paths, root=str(ROOT))
            print(f"bundled {len(bundle_paths)} module(s): {bundle_paths}")
        print(f"pushing {meta['id']} (code: {code_file}) ...")
        try:
            response = api.push_kernel(meta, code)
            if response.get("hasError") or response.get("error"):
                # Kaggle rejected the push (GPU session cap reached, invalid
                # source, quota). Polling a kernel that was never scheduled
                # just burns 40 strikes on a 404 — fail fast with the reason.
                print("push FAILED:", response.get("error"), flush=True)
                return 2
        except KaggleApiError as e:
            print("push failed:", e)
            return 4
        print("push response:", response)
    else:
        print("skipping push (--no-push)")

    deadline = time.monotonic() + args.timeout_min * 60
    delay = 10.0
    consecutive_errors = 0
    # The kernel keeps running on Kaggle whether or not this watcher can reach
    # the network, so a mobile-network outage must not abort the watch: retry
    # with backoff, and only give up after sustained failure past the deadline.
    max_errors = 40
    while True:
        try:
            data = api.kernel_status(owner, slug)
            if consecutive_errors:
                print(f"status recovered after {consecutive_errors} error(s)", flush=True)
            consecutive_errors = 0
        except KaggleApiError as e:
            consecutive_errors += 1
            print(f"status error ({consecutive_errors}/{max_errors}):", str(e)[:140], flush=True)
            if consecutive_errors >= max_errors:
                print("giving up: network unreachable for too long "
                      "(the kernel may still be running on Kaggle)", flush=True)
                return 5
            if time.monotonic() > deadline:
                print("timed out waiting for kernel (network errors)")
                return 6
            time.sleep(min(delay, 30.0))
            delay = min(delay * 1.5, 60.0)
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

    # A kernel that ended in error/cancel/fail is a FAILED run: the exit code
    # must say so, or a chained watcher keeps going and reports a green
    # pipeline over a kernel that never produced a result.
    failed = any(t in status.lower() for t in ("error", "cancel", "fail"))

    if args.no_download:
        print("fetching log only (--no-download) ...")
        try:
            resp = api.kernel_output(owner, slug)
            log_path = art / "output" / f"{slug}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(resp.get("log") or "", encoding="utf-8")
            print("  wrote", log_path)
            lines = (resp.get("log") or "").splitlines()
            print("log tail:")
            for line in lines[-10:]:
                print("  ", line)
        except KaggleApiError as e:
            print("log fetch failed:", str(e)[:140])
            return 7
        return 8 if failed else 0

    print("downloading output ...")
    files = None
    last_err = None
    for attempt in range(5):
        try:
            files = api.download_output(owner, slug, str(art / "output"))
            break
        except KaggleApiError as e:
            last_err = e
            print(f"output download failed ({attempt + 1}/5):", str(e)[:140], flush=True)
            time.sleep(30)
    if files is None:
        print("giving up on download:", last_err)
        return 7
    for f in files:
        print("  wrote", f)

    log = art / "output" / f"{slug}.log"
    if log.exists():
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        print("log tail:")
        for line in lines[-10:]:
            print("  ", line)
    if failed:
        print("KERNEL FAILED (status:", status, ") — see the log above", flush=True)
        return 8
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
