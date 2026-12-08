"""Sandbox tiers: T0 (untrusted), T1 (coding agent), T2 (trusted).

The tier is a **policy decision**, not a flag soup. Three tiers, one
interface, and the difference between them is written down:

| Tier | Filesystem | Network | Use |
|---|---|---|---|
| **T0** | scratch; write coreutils denied | network binaries denied, proxies pinned | untrusted inspection |
| **T1** | workspace rw | unreserved; the allowlist is checked by the harness, not enforced on a child | coding agents (default) |
| **T2** | workspace rw | full | trusted, user-approved |

This module turns that table into something enforceable:

* **limits** — timeout, CPU time, memory, file size and output cap come
  from the tier, not from each call site;
* **environment** — the secret scrub is applied at every tier, and the
  network policy pins the proxy variables so a proxy-honouring T0 child
  cannot reach the network even though it inherits the environment (a raw
  socket, or an interpreter running code that opens one, is *not* covered);
* **denials** — a command that obviously needs the network or obviously
  writes is refused at T0 *before* it runs, with a readable reason. Only
  ``argv[0]`` is inspected, so ``sh script.sh`` is not classified: the
  denylist stops the accident, not the determined (see "Honest scope").
* **path and URL checks** — the harness's own file and HTTP tools ask the
  policy before touching anything. ``TierPolicy.filesystem`` is
  **descriptive**: nothing in this module enforces it, and
  :func:`run_in_tier` never calls :func:`check_path`. Filesystem containment
  for the agent's file tools is ``kislap/core/workspace.py``.
* **the T1 allowlist is not sandbox-enforced.** :func:`apply_network_policy`
  only touches the environment when ``network == "none"``: at T1 the child
  inherits the host's proxy and can reach any host, so ``allowed_hosts`` is
  a policy for :func:`check_url` (the harness's own fetch) and for the
  prompt, not a wall around a shell command. Enforcing it on a child needs
  an egress point this module does not have.

**Honest scope.** T0 and T1 are *not* a security boundary against a
same-UID process: the child runs as the same user and can chmod its own
scratch directory. They are a **blast-radius limiter** — resource caps,
credential scrubbing, network pinning, and a path policy that the
harness honours. A true boundary needs a separate UID, a container, or
WASM; that is T2's job when the host offers it.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

from .t0 import ExecResult, scrub_env, run as _t0_run

T0 = "t0"
T1 = "t1"
T2 = "t2"
TIERS = (T0, T1, T2)

# The port to point the proxy at when the network must not work. Port 9
# (discard) is not listening on any sane host, so a connection fails fast
# instead of hanging.
DEAD_PROXY = "http://127.0.0.1:9"

# Commands that exist to talk to the network. At T0 they are refused
# outright rather than run and failed.
NETWORK_BINARIES = frozenset({
    "curl", "wget", "nc", "ncat", "netcat", "ssh", "scp", "sftp", "telnet",
    "ftp", "tftp", "aria2c", "httpie", "xh", "wput",
})

# Commands that obviously write to the filesystem.
WRITE_BINARIES = frozenset({
    "rm", "mv", "cp", "dd", "truncate", "chmod", "chown", "ln", "mkdir",
    "rmdir", "touch", "tee", "install", "patch",
})


@dataclass(frozen=True)
class TierPolicy:
    """The policy for one tier."""

    name: str
    filesystem: str            # "read_only" | "workspace_rw"
    network: str               # "none" | "allowlist" | "full"
    timeout_s: float
    cpu_seconds: float
    max_output: int
    mem_bytes: Optional[int] = None
    fsize_bytes: Optional[int] = None
    allowed_hosts: Tuple[str, ...] = ()
    write_roots: Tuple[str, ...] = ()
    deny_network_binaries: bool = False
    deny_write_binaries: bool = False

    @property
    def writable(self) -> bool:
        return self.filesystem == "workspace_rw"

    @property
    def network_enabled(self) -> bool:
        return self.network != "none"

    def describe(self) -> Dict[str, object]:
        """A machine-readable description (for the UI, the prompt, the API)."""
        return {
            "tier": self.name,
            "filesystem": self.filesystem,
            "network": self.network,
            "timeout_s": self.timeout_s,
            "cpu_seconds": self.cpu_seconds,
            "max_output": self.max_output,
            "allowed_hosts": list(self.allowed_hosts),
            "write_roots": list(self.write_roots),
            "writable": self.writable,
        }


# The address-space floor, measured on this device (2026-11-29):
#
#   RLIMIT_AS   256 MiB / 512 MiB / 1 GiB / 2 GiB  -> the Python
#                                                   interpreter HANGS
#                                                   (30 s timeout, no output)
#   RLIMIT_AS   4 GiB / 8 GiB                      -> runs normally (rc 0)
#
# So a cap below 4 GiB does not bound a child, it bricks it. The tiers
# therefore use 4 GiB as the *smallest* useful address-space cap, and the
# real blast-radius limits stay where they work on Android: CPU time,
# wall clock, file size, output size, and the environment scrub.
MIN_ADDRESS_SPACE = 4 * 1024 * 1024 * 1024

# The default policies. A T1 workspace root is filled in by the caller
# (``with_workspace``) — the defaults keep it empty, which means "no
# writes outside the current directory".
DEFAULT_POLICIES: Dict[str, TierPolicy] = {
    T0: TierPolicy(
        name=T0,
        filesystem="read_only",
        network="none",
        timeout_s=10.0,
        cpu_seconds=5.0,
        max_output=32_000,
        mem_bytes=MIN_ADDRESS_SPACE,
        fsize_bytes=16 * 1024 * 1024,
        deny_network_binaries=True,
        deny_write_binaries=True,
    ),
    T1: TierPolicy(
        name=T1,
        filesystem="workspace_rw",
        network="allowlist",
        timeout_s=60.0,
        cpu_seconds=30.0,
        max_output=128_000,
        mem_bytes=8 * 1024 * 1024 * 1024,
        fsize_bytes=64 * 1024 * 1024,
        allowed_hosts=(),
        write_roots=(),
        deny_network_binaries=False,
        deny_write_binaries=False,
    ),
    T2: TierPolicy(
        name=T2,
        filesystem="workspace_rw",
        network="full",
        timeout_s=300.0,
        cpu_seconds=180.0,
        max_output=512_000,
        mem_bytes=16 * 1024 * 1024 * 1024,
        fsize_bytes=512 * 1024 * 1024,
        allowed_hosts=(),
        write_roots=(),
        deny_network_binaries=False,
        deny_write_binaries=False,
    ),
}


class PolicyError(Exception):
    """Raised for an unknown tier or an impossible policy request."""


def resolve_tier(name: str) -> TierPolicy:
    """The policy for a tier name."""
    key = (name or "").strip().lower()
    if key not in DEFAULT_POLICIES:
        raise PolicyError(f"unknown sandbox tier {name!r}; expected one of "
                          f"{', '.join(TIERS)}")
    return DEFAULT_POLICIES[key]


def with_workspace(policy: TierPolicy, root: str,
                   hosts: Sequence[str] = ()) -> TierPolicy:
    """A copy of the policy with a writable root and a host allowlist."""
    return TierPolicy(
        name=policy.name,
        filesystem=policy.filesystem,
        network=policy.network,
        timeout_s=policy.timeout_s,
        cpu_seconds=policy.cpu_seconds,
        max_output=policy.max_output,
        mem_bytes=policy.mem_bytes,
        fsize_bytes=policy.fsize_bytes,
        allowed_hosts=tuple(hosts) or policy.allowed_hosts,
        write_roots=(os.path.realpath(root),) + tuple(policy.write_roots),
        deny_network_binaries=policy.deny_network_binaries,
        deny_write_binaries=policy.deny_write_binaries,
    )


def with_limits(policy: TierPolicy, **overrides) -> TierPolicy:
    """A copy of the policy with some limits changed (per call)."""
    data = policy.describe()
    data.pop("tier", None)
    data.pop("writable", None)
    fields = {
        "name": policy.name,
        "filesystem": policy.filesystem,
        "network": policy.network,
        "timeout_s": policy.timeout_s,
        "cpu_seconds": policy.cpu_seconds,
        "max_output": policy.max_output,
        "mem_bytes": policy.mem_bytes,
        "fsize_bytes": policy.fsize_bytes,
        "allowed_hosts": policy.allowed_hosts,
        "write_roots": policy.write_roots,
        "deny_network_binaries": policy.deny_network_binaries,
        "deny_write_binaries": policy.deny_write_binaries,
    }
    fields.update(overrides)
    return TierPolicy(**fields)


# -- path checks --------------------------------------------------------


def _absolute(path: str, base: Optional[str] = None) -> str:
    """The path a write would actually touch.

    ``realpath``, not ``abspath``: ``abspath`` only normalises ``..`` and
    never resolves a symlink, so ``ws/link -> /etc`` passed every
    ``write_roots`` prefix check (audit S3). A path that does not exist yet
    still resolves through its existing parents, which is the part that can
    be a symlink.
    """
    return os.path.realpath(os.path.join(base or os.getcwd(), path))


def check_path(path: str, policy: TierPolicy,
               base: Optional[str] = None) -> Tuple[bool, str]:
    """May this path be touched under this policy?

    A read is allowed anywhere the process can read. A **write** is only
    allowed inside a write root, and never at T0.
    """
    resolved = _absolute(path, base)
    if not policy.writable:
        return False, (f"tier {policy.name} is read-only: {resolved} cannot "
                       f"be written")
    if not policy.write_roots:
        # No declared root: only the working directory may be written.
        cwd = os.path.realpath(base or os.getcwd())
        if resolved == cwd or resolved.startswith(cwd + os.sep):
            return True, ""
        return False, (f"{resolved} is outside the workspace {cwd}; "
                       f"tier {policy.name} does not allow writing there")
    for root in policy.write_roots:
        root = os.path.realpath(root)
        if resolved == root or resolved.startswith(root + os.sep):
            return True, ""
    roots = ", ".join(policy.write_roots)
    return False, f"{resolved} is outside the allowed write roots ({roots})"


# -- url checks ---------------------------------------------------------


def check_url(url: str, policy: TierPolicy) -> Tuple[bool, str]:
    """May this URL be fetched under this policy?"""
    if policy.network == "none":
        return False, f"tier {policy.name} has no network access"
    if policy.network == "full":
        return True, ""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host:
        return False, "the URL has no host"
    if parsed.scheme not in ("http", "https"):
        return False, (f"tier {policy.name} only fetches http(s) URLs, not "
                       f"{parsed.scheme or '(no scheme)'}")
    for allowed in policy.allowed_hosts:
        allowed = allowed.lower()
        if host == allowed or host.endswith("." + allowed):
            return True, ""
    allowed = ", ".join(policy.allowed_hosts) or "(none)"
    return False, f"{host} is not in the network allowlist ({allowed})"


# -- environment --------------------------------------------------------


def apply_network_policy(env: Optional[Mapping[str, str]],
                         policy: TierPolicy) -> Dict[str, str]:
    """The environment a child gets, with the tier's network policy applied.

    At T0 the proxy variables point at a dead port, so a child that
    inherits them cannot reach the network even if it tries. ``no_proxy``
    is cleared for the same reason — an inherited ``no_proxy`` would
    bypass the dead proxy for some hosts.
    """
    child = scrub_env(env)
    if policy.network == "none":
        for key in ("http_proxy", "https_proxy", "ftp_proxy", "all_proxy",
                    "HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY"):
            child.pop(key, None)
        for key in ("http_proxy", "https_proxy", "ftp_proxy", "all_proxy",
                    "HTTP_PROXY", "HTTPS_PROXY", "FTP_PROXY", "ALL_PROXY"):
            child[key] = DEAD_PROXY
        child["no_proxy"] = ""
        child["NO_PROXY"] = ""
    return child


# -- command checks -----------------------------------------------------


def binary_name(cmd: Sequence[str]) -> str:
    """The base name of the command being run."""
    if not cmd:
        return ""
    return os.path.basename(str(cmd[0]))


def check_command(cmd: Sequence[str], policy: TierPolicy) -> Tuple[bool, str]:
    """May this command run under this policy?"""
    if isinstance(cmd, (str, bytes)):
        raise TypeError("cmd must be a sequence of args (no shell strings)")
    if not cmd:
        return False, "empty command"
    name = binary_name(cmd)
    if policy.deny_network_binaries and name in NETWORK_BINARIES:
        return False, (f"tier {policy.name} has no network access, so "
                       f"{name!r} is not allowed")
    if policy.deny_write_binaries and name in WRITE_BINARIES:
        return False, f"tier {policy.name} does not allow writes ({name!r})"
    return True, ""


# -- running ------------------------------------------------------------


@dataclass
class SandboxRun:
    """The result of a tiered run, with the policy attached."""

    result: ExecResult
    policy: TierPolicy
    denied: bool = False
    reason: str = ""

    @property
    def returncode(self) -> int:
        return self.result.returncode

    @property
    def stdout(self) -> str:
        return self.result.stdout

    @property
    def stderr(self) -> str:
        return self.result.stderr

    def to_json(self) -> Dict[str, object]:
        return {
            "tier": self.policy.name,
            "returncode": self.result.returncode,
            "stdout": self.result.stdout,
            "stderr": self.result.stderr,
            "duration_s": self.result.duration_s,
            "timed_out": self.result.timed_out,
            "truncated": self.result.truncated,
            "denied": self.denied,
            "reason": self.reason,
        }


def run_in_tier(cmd: Sequence[str], policy: TierPolicy, *,
                cwd: Optional[str] = None,
                timeout: Optional[float] = None,
                env: Optional[Mapping[str, str]] = None,
                stdin_text: Optional[str] = None) -> SandboxRun:
    """Run a command under a tier policy. Never raises for a child failure."""
    allowed, reason = check_command(cmd, policy)
    if not allowed:
        return SandboxRun(
            result=ExecResult(-1, "", reason, 0.0),
            policy=policy,
            denied=True,
            reason=reason,
        )
    child_env = apply_network_policy(env, policy)
    result = _t0_run(
        cmd,
        cwd=cwd,
        timeout=policy.timeout_s if timeout is None else timeout,
        cpu_seconds=policy.cpu_seconds,
        mem_bytes=policy.mem_bytes,
        fsize_bytes=policy.fsize_bytes,
        max_output=policy.max_output,
        env=child_env,
        stdin_text=stdin_text,
    )
    return SandboxRun(result=result, policy=policy)


def run_with_tier(cmd: Sequence[str], tier: str = T1, **kwargs) -> SandboxRun:
    """Run a command under a named tier."""
    return run_in_tier(cmd, resolve_tier(tier), **kwargs)


def make_scratch_dir(prefix: str = "kislap-t0-") -> str:
    """A scratch directory for a T0 run."""
    import tempfile
    return tempfile.mkdtemp(prefix=prefix)


def remove_scratch_dir(path: str) -> None:
    """Remove a scratch directory, ignoring what is already gone."""
    shutil.rmtree(path, ignore_errors=True)


def tier_prompt(policy: TierPolicy) -> str:
    """The one-line description of the sandbox the model is told about."""
    network = {
        "none": "no network access",
        # Honest: the allowlist is checked by the harness before *its* HTTP
        # call; a command the model runs is not contained by it (audit S4).
        "allowlist": (f"network through the harness only, limited to "
                      f"{', '.join(policy.allowed_hosts)}"
                      if policy.allowed_hosts
                      else "network through the harness only"),
        "full": "full network access",
    }[policy.network]
    filesystem = ("read-only files" if not policy.writable
                  else f"writable files under {', '.join(policy.write_roots) or 'the workspace'}")
    return (f"You are running in sandbox tier {policy.name}: {filesystem}, "
            f"{network}, a {policy.timeout_s:g}s timeout.")


def describe_all() -> List[Dict[str, object]]:
    """Every tier's policy — for the API and the docs."""
    return [resolve_tier(name).describe() for name in TIERS]


__all__ = [
    "T0", "T1", "T2", "TIERS",
    "TierPolicy", "PolicyError", "SandboxRun",
    "DEFAULT_POLICIES", "NETWORK_BINARIES", "WRITE_BINARIES", "DEAD_PROXY",
    "resolve_tier", "with_workspace", "with_limits",
    "check_path", "check_url", "apply_network_policy",
    "check_command", "binary_name",
    "run_in_tier", "run_with_tier",
    "make_scratch_dir", "remove_scratch_dir",
    "tier_prompt", "describe_all",
]
