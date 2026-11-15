#!/usr/bin/env python3
"""Set a credential in the Kislap vault without it appearing in shell history.

Usage:
    python3 scripts/set_credential.py <name>
    (then paste the value and press Ctrl-D)
"""
from __future__ import annotations

import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kislap.console.vault import Vault  # noqa: E402


def main(argv) -> int:
    if len(argv) != 1:
        print("usage: python3 scripts/set_credential.py <name>  # value on stdin")
        return 2
    name = argv[0]
    # Never echo a secret: getpass on a TTY, plain read when piped.
    if sys.stdin.isatty():
        try:
            value = getpass.getpass(f"value for '{name}' (hidden): ")
        except (EOFError, KeyboardInterrupt):
            print("\naborted")
            return 2
    else:
        value = sys.stdin.read().strip()
    if not value:
        print("error: empty value")
        return 2
    Vault().set(name, value)
    print(f"saved '{name}' (length {len(value)}) to ~/.kislap/vault.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
