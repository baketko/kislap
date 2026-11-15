"""Tier-0 sandbox: resource-limited subprocess execution.

No containers needed: rlimits + timeout + environment scrub. Tier 1 (proot
jail) and Tier 2 (WASM) build on this same interface. The rules:

- ``cmd`` is always a sequence (never a shell string).
- Child gets a scrubbed env: anything that looks like a secret is dropped.
- CPU time, file size, optional address-space and wall-clock are capped.
- Output is bounded and flagged when truncated.
"""
from __future__ import annotations

import os
import resource
import subprocess
import time
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

DENY_ENV_PREFIXES = (
    "AWS_", "OPENAI", "ANTHROPIC", "NVIDIA", "NIM_", "KAGGLE", "HF_", "HUGGING",
    "GITHUB", "GH_", "OPENCODE", "GOOGLE", "COLAB", "AZURE", "GCP_", "OPENROUTER",
    "DEEPSEEK", "MOONSHOT", "MISTRAL", "TOGETHER", "FIREWORKS", "SECRET", "TOKEN_",
)
DENY_ENV_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_PASSWD", "_CREDENTIALS")

DEFAULT_PATH = "/data/data/com.termux/files/usr/bin:/usr/local/bin:/usr/bin:/bin"


class SandboxError(Exception):
    pass


@dataclass
class ExecResult:
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False
    truncated: bool = False


def _as_text(data) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", "replace")
    return data


def _bounded(text: str, limit: int) -> Tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit] + f"\n…[truncated {len(text) - limit} chars]", True


def _preexec(
    cpu_seconds: Optional[float],
    mem_bytes: Optional[int],
    fsize_bytes: Optional[int],
):
    def _apply() -> None:
        if cpu_seconds is not None:
            sec = max(1, int(cpu_seconds))
            resource.setrlimit(resource.RLIMIT_CPU, (sec, sec + 1))
        if fsize_bytes is not None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (int(fsize_bytes), int(fsize_bytes)))
        if mem_bytes is not None:
            resource.setrlimit(resource.RLIMIT_AS, (int(mem_bytes), int(mem_bytes)))

    return _apply


def scrub_env(env: Optional[Mapping[str, str]] = None) -> dict:
    """Return a copy of ``env`` with anything that looks like a secret removed."""
    source = os.environ if env is None else env
    out: dict = {}
    for k, v in source.items():
        ku = k.upper()
        if any(ku.startswith(p) for p in DENY_ENV_PREFIXES):
            continue
        # ...and anything that *looks* like a secret by name (FOO_API_KEY, etc.)
        if any(ku.endswith(s) for s in DENY_ENV_SUFFIXES):
            continue
        out[k] = v
    if "PATH" not in out:
        out["PATH"] = DEFAULT_PATH
    return out


def run(
    cmd: Sequence[str],
    *,
    cwd: Optional[str] = None,
    timeout: float = 10.0,
    cpu_seconds: Optional[float] = 5.0,
    mem_bytes: Optional[int] = None,
    fsize_bytes: Optional[int] = None,
    max_output: int = 64_000,
    env: Optional[Mapping[str, str]] = None,
    stdin_text: Optional[str] = None,
) -> ExecResult:
    """Run ``cmd`` sandboxed. Returns an :class:`ExecResult`; never raises for
    child failure (only for programmer error like a shell-string cmd)."""
    if isinstance(cmd, (str, bytes)):
        raise TypeError("cmd must be a sequence of args (no shell strings in T0)")
    cmd = list(cmd)
    if not cmd:
        raise SandboxError("empty command")
    child_env = scrub_env(env)
    start = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=child_env,
            input=stdin_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout,
            preexec_fn=_preexec(cpu_seconds, mem_bytes, fsize_bytes),
        )
    except subprocess.TimeoutExpired as e:
        duration = time.monotonic() - start
        out, t1 = _bounded(_as_text(e.stdout), max_output)
        err, t2 = _bounded(_as_text(e.stderr), max_output)
        return ExecResult(-9, out, err, duration, timed_out=True, truncated=t1 or t2)
    duration = time.monotonic() - start
    out, t1 = _bounded(_as_text(proc.stdout), max_output)
    err, t2 = _bounded(_as_text(proc.stderr), max_output)
    return ExecResult(proc.returncode, out, err, duration, truncated=t1 or t2)
