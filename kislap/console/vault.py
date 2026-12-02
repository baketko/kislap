"""Credential vault: local, private storage for API keys.

Design:
- one JSON file at ``~/.kislap/vault.json`` (override with ``KISLAP_VAULT``;
  ``KISLAP_HOME`` moves the whole directory)
- directory 0700, file 0600, atomic writes (tempfile + os.replace)
- values are never logged, never printed by ``status()`` (lengths only)
- encryption-at-rest is a later upgrade; permissions are the M0 guarantee
"""
from __future__ import annotations

import json
import os
import tempfile
import warnings
from typing import Dict, List, Optional

VAULT_DIR = os.environ.get("KISLAP_HOME") or os.path.join(os.path.expanduser("~"), ".kislap")
VAULT_FILE = os.environ.get("KISLAP_VAULT") or os.path.join(VAULT_DIR, "vault.json")


class Vault:
    def __init__(self, path: str = VAULT_FILE):
        self.path = path
        self._ensure_dir()

    # ---- internals -------------------------------------------------------

    def _ensure_dir(self) -> None:
        d = os.path.dirname(self.path) or "."
        os.makedirs(d, exist_ok=True)
        try:
            os.chmod(d, 0o700)
        except OSError as e:
            # Some filesystems (FUSE) refuse chmod; permissions are
            # best-effort there. Say so — a silently-open vault is worse.
            warnings.warn(
                f"vault directory {d!r}: chmod 0700 failed ({e}); "
                "credentials may be readable by other apps on this filesystem",
                stacklevel=3,
            )

    def _load(self) -> dict:
        if not os.path.exists(self.path):
            return {}
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, data: dict) -> None:
        d = os.path.dirname(self.path) or "."
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".vault-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, sort_keys=True)
            try:
                os.chmod(tmp, 0o600)
            except OSError as e:
                warnings.warn(
                    f"vault file {self.path!r}: chmod 0600 failed ({e}); "
                    "credentials may be readable by other apps on this filesystem",
                    stacklevel=3,
                )
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    # ---- public API ------------------------------------------------------

    def set(self, name: str, value: str) -> None:
        data = self._load()
        data[name] = value
        self._save(data)

    def get(self, name: str) -> Optional[str]:
        # A hand-edited file can hold a non-string under a credential name.
        # Returning it would hand a dict/list to an HTTP header builder, so a
        # non-string reads as "not set".
        value = self._load().get(name)
        return value if isinstance(value, str) else None

    def delete(self, name: str) -> None:
        data = self._load()
        data.pop(name, None)
        self._save(data)

    def names(self) -> List[str]:
        return sorted(self._load().keys())

    def status(self) -> Dict[str, dict]:
        """Names + value lengths only — never the values themselves."""
        out: Dict[str, dict] = {}
        for name, value in sorted(self._load().items()):
            if not isinstance(name, str):
                continue
            out[name] = {"present": True,
                         "length": len(value) if isinstance(value, str) else 0}
        return out
