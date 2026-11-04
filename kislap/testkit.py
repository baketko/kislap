"""Small helpers shared by tests and scripts.

Temp files go under ``$TMPDIR`` or ``~/.cache/kislap-tmp`` (ext4 on Android,
where chmod works — /tmp may not exist and FUSE refuses chmod).
"""
from __future__ import annotations

import os
import shutil
import tempfile


def make_tmp(prefix: str = "kislap-test-") -> str:
    base = os.environ.get("TMPDIR") or os.path.join(
        os.path.expanduser("~"), ".cache", "kislap-tmp"
    )
    os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def clean_tmp(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)
