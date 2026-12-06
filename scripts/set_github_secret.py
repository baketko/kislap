#!/usr/bin/env python3
"""Set a GitHub Actions secret from this machine, sealed with libsodium.

A workflow that uploads a multi-gigabyte corpus needs a token, and GitHub will
only accept one as a sealed box. The usual answer is PyNaCl; this machine has
no wheel for it, so the box is sealed through libsodium directly
(``kislap/train/gh_secret.py``).

The value is read from an environment variable or the local vault and is never
printed: the output is the secret *name* and the HTTP status, which is all a
caller needs to know it landed.

Usage:
  python3 scripts/set_github_secret.py HF_TOKEN --from-vault huggingface
  python3 scripts/set_github_secret.py HF_TOKEN --from-env HF_TOKEN
  python3 scripts/set_github_secret.py --list
  python3 scripts/set_github_secret.py HF_TOKEN --repo owner/name [--from-vault huggingface]

The GitHub token comes from ``GITHUB_TOKEN`` or the vault key ``github``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.console.vault import Vault  # noqa: E402
from kislap.train.gh_secret import SealError, seal  # noqa: E402

API = "https://api.github.com"


def _token() -> str:
    token = os.environ.get("GITHUB_TOKEN") or Vault().get("github")
    if not token:
        raise SystemExit(
            "error: no GitHub token in GITHUB_TOKEN or the vault (key: github)"
        )
    return token


def _repo_from_git() -> str:
    try:
        url = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"error: no --repo and no origin remote: {exc}")
    # https://github.com/owner/name(.git)  |  git@github.com:owner/name(.git)
    rest = url.split("github.com", 1)[-1].lstrip(":/")
    if rest.endswith(".git"):
        rest = rest[:-4]
    if rest.count("/") != 1:
        raise SystemExit(f"error: cannot read owner/name from {url}")
    return rest


def _request(method: str, url: str, token: str, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"token {token}")
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("User-Agent", "kislap")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=30) as response:
        raw = response.read()
        return response.status, (json.loads(raw) if raw else {})


def main() -> int:
    ap = argparse.ArgumentParser(description="set a GitHub Actions secret")
    ap.add_argument("name", nargs="?", help="secret name, e.g. HF_TOKEN")
    ap.add_argument("--repo", help="owner/name (default: origin remote)")
    ap.add_argument("--from-vault", metavar="KEY",
                    help="read the value from the vault under this key")
    ap.add_argument("--from-env", metavar="VAR",
                    help="read the value from this environment variable")
    ap.add_argument("--list", action="store_true", help="list secret names only")
    args = ap.parse_args()

    token = _token()
    repo = args.repo or _repo_from_git()

    if args.list:
        if not args.name:
            url = f"{API}/repos/{repo}/actions/secrets"
        else:
            url = f"{API}/repos/{repo}/actions/secrets/{args.name}"
        status, data = _request("GET", url, token)
        print(json.dumps({"status": status, "repo": repo, **data}, indent=2))
        return 0

    if not args.name:
        raise SystemExit("error: NAME is required (or pass --list)")
    if not args.from_vault and not args.from_env:
        raise SystemExit("error: pass --from-vault KEY or --from-env VAR")
    if args.from_vault and args.from_env:
        raise SystemExit("error: pick one source, not both")

    if args.from_env:
        value = os.environ.get(args.from_env)
        if not value:
            raise SystemExit(f"error: {args.from_env} is empty or unset")
        source = f"env:{args.from_env}"
    else:
        value = Vault().get(args.from_vault)
        if not value:
            raise SystemExit(f"error: no vault entry {args.from_vault!r}")
        source = f"vault:{args.from_vault}"

    status, key = _request(
        "GET", f"{API}/repos/{repo}/actions/secrets/public-key", token
    )
    try:
        encrypted = seal(key["key"], value)
    except SealError as exc:
        raise SystemExit(f"error: cannot seal the value: {exc}")

    status, _ = _request(
        "PUT",
        f"{API}/repos/{repo}/actions/secrets/{args.name}",
        token,
        {"encrypted_value": encrypted, "key_id": key["key_id"]},
    )
    # Printed deliberately: the name, where the value came from, and the
    # status — never the value itself.
    print(json.dumps({"repo": repo, "secret": args.name, "source": source,
                      "status": status}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
