"""Launch MCP servers from a config file and register their tools.

The MCP client (:mod:`kislap.core.mcp`) knows how to talk to *one* server.
This module is the missing launcher: it reads a config, builds one client per
enabled server, and registers every tool into a :class:`ToolRegistry`, so a
harness starts with its MCP tools already present.

The accepted config is a deliberately small, portable subset:

.. code-block:: json

    {
      "mcpServers": {
        "local": {
          "command": ["python3", "server.py"],
          "env": {"LOG_LEVEL": "warn"},
          "cwd": "/path/to/server"
        },
        "remote": {
          "url": "https://example.com/mcp",
          "headers": {"Authorization": "Bearer ..."},
          "enabled": true
        }
      }
    }

* ``command`` may be a list (argv) **or** a string plus ``args`` (the Claude
  Desktop shape); exactly one of ``command`` and ``url`` is required.
* ``env`` is an *allow-list*: a stdio server sees a scrubbed base environment
  plus these keys, never the whole parent environment (the vault, tokens and
  shell history are not inherited).
* ``enabled: false`` keeps a server in the file without starting it.
* Unknown keys are ignored, so a file written for another client still loads.
  A malformed transport field is an error, not a silent skip.

Failure policy: by default one broken server does not take the harness down;
its error is recorded in :attr:`McpSession.failures` while the other servers'
tools register. ``strict=True`` rolls back every tool this launch registered
and raises :class:`McpLaunchError`.
"""
from __future__ import annotations

import ipaddress
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from .mcp import (
    McpClient,
    default_env,
    http_client,
    sanitize_name,
    stdio_client,
)
from .tools import ToolRegistry

CONFIG_KEY = "mcpServers"

#: Hostnames that are always loopback, whatever the resolver says.
_LOOPBACK_NAMES = {"localhost", "ip6-localhost", "ip6-loopback"}


def _private_host_reason(host: str) -> str:
    """Why a URL whose host is ``host`` is refused, or ``""`` when it is fine.

    OWASP A10 (SSRF): an HTTP MCP server is a URL the *config file* names, and
    the config is attacker-controlled if a model or a downloaded file can
    write it. A URL pointing at ``127.0.0.1``, ``169.254.169.254`` (the cloud
    metadata endpoint) or an RFC1918 range turns the harness into a proxy into
    the host's own network.

    **This check is deliberately offline.** It only inspects the *literal*
    host in the URL — no DNS lookup happens here. Two reasons:

    1. *Determinism.* Parsing a config file must not depend on the network.
       A resolver outage (or a phone whose DNS is unreachable) would refuse
       every perfectly good remote server, and the refusal would be about the
       network rather than about the URL.
    2. *TOCTOU.* A name that resolves to a public address now can resolve to
       ``169.254.169.254`` a second later. Any DNS answer obtained at parse
       time is stale by the time the socket is opened, so a parse-time check
       can be defeated by rebinding even when it passes.

    The authoritative check therefore lives at the **socket**: the transport
    inspects the peer address of the connection it actually opened
    (:func:`kislap.core.mcp.assert_public_peer`) and refuses to send a
    request to a private one. The literal check here is the cheap, early,
    offline half that catches the obvious case before anything is opened.

    The returned string is the operator-facing reason. It names the address,
    never a credential.

    A literal loopback URL is refused by default; ``"allow_private": true``
    is the explicit opt-in, and it is off by default for config files.
    """
    name = (host or "").strip().strip("[]").lower()
    if not name:
        return "the URL has no host"
    if name in _LOOPBACK_NAMES:
        return f"{name!r} is a loopback name"
    try:
        ip = ipaddress.ip_address(name)
    except ValueError:
        # A DNS name: the socket check decides, not this one.
        return ""
    if (ip.is_private or ip.is_loopback or ip.is_link_local
            or ip.is_reserved or ip.is_unspecified):
        return f"{name!r} is a private/reserved address"
    return ""


def _is_private_host(host: str) -> bool:
    """True when ``host`` must not be connected to. See
    :func:`_private_host_reason` for the policy."""
    return bool(_private_host_reason(host))


class McpConfigError(ValueError):
    """The config is not a valid MCP server map."""


class McpLaunchError(RuntimeError):
    """A server failed to start or register (``strict=True``)."""

    def __init__(self, failures: Mapping[str, str]) -> None:
        self.failures = dict(failures)
        detail = "; ".join(f"{name}: {reason}"
                           for name, reason in sorted(self.failures.items()))
        super().__init__(f"could not launch MCP server(s): {detail}")


@dataclass(frozen=True)
class ServerSpec:
    """One validated server entry."""

    name: str
    command: Tuple[str, ...] = ()
    url: str = ""
    env: Dict[str, str] = field(default_factory=dict)
    headers: Dict[str, str] = field(default_factory=dict)
    cwd: Optional[str] = None
    enabled: bool = True
    #: The operator's explicit opt-in for a server on this machine's own
    #: network. It gates both halves of the SSRF guard: the literal check
    #: here, and the connect-time peer check in the transport.
    allow_private: bool = False

    @property
    def transport(self) -> str:
        return "stdio" if self.command else "http"


def _string_map(value: Any, where: str) -> Dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise McpConfigError(f"{where} must be an object of strings")
    out: Dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str):
            raise McpConfigError(f"{where} must map strings to strings")
        out[key] = item
    return out


def _parse_server(name: str, raw: Any) -> ServerSpec:
    if not name.strip():
        raise McpConfigError("MCP server names must be non-empty")
    if not isinstance(raw, Mapping):
        raise McpConfigError(f"server {name!r}: expected an object")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise McpConfigError(f"server {name!r}: enabled must be true or false")
    command, url = raw.get("command"), raw.get("url")
    args = raw.get("args", [])
    cwd = raw.get("cwd")
    if cwd is not None and not isinstance(cwd, str):
        raise McpConfigError(f"server {name!r}: cwd must be a string")

    allow_private = raw.get("allow_private", False)
    if not isinstance(allow_private, bool):
        raise McpConfigError(
            f"server {name!r}: allow_private must be true or false")

    if command is not None and url is not None:
        raise McpConfigError(
            f"server {name!r}: use either command or url, not both")
    if command is None and url is None:
        raise McpConfigError(
            f"server {name!r}: needs a command (stdio) or a url (HTTP)")

    argv: Tuple[str, ...] = ()
    if command is not None:
        if not isinstance(args, (list, tuple)) or not all(
                isinstance(item, str) for item in args):
            raise McpConfigError(f"server {name!r}: args must be a list of strings")
        if isinstance(command, str):
            if not command.strip():
                raise McpConfigError(f"server {name!r}: command is empty")
            argv = (command, *args)
        elif isinstance(command, (list, tuple)):
            if args:
                raise McpConfigError(
                    f"server {name!r}: put the arguments in the command list "
                    "or in args, not both")
            if not command or not all(isinstance(item, str) for item in command):
                raise McpConfigError(
                    f"server {name!r}: command must be a non-empty list of strings")
            argv = tuple(command)
        else:
            raise McpConfigError(
                f"server {name!r}: command must be a string or a list of strings")
    else:
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise McpConfigError(
                f"server {name!r}: url must be an http:// or https:// URL")
        # A loopback URL is allowed only when the config opts in (local MCP
        # servers); anything private/reserved is refused by default.
        parts = urlsplit(url)
        reason = _private_host_reason(parts.hostname or "")
        if reason and not raw.get("allow_private", False):
            raise McpConfigError(
                f"server {name!r}: url {url!r} is refused — {reason}. Set "
                "\"allow_private\": true to allow it (only for a server you "
                "trust on this host)")

    return ServerSpec(
        name=name,
        command=argv,
        url="" if command is not None else url,
        env=_string_map(raw.get("env"), f"server {name!r}: env"),
        headers=_string_map(raw.get("headers"), f"server {name!r}: headers"),
        cwd=cwd,
        enabled=enabled,
        allow_private=allow_private,
    )


def parse_config(data: Any) -> List[ServerSpec]:
    """Validate a config mapping and return its servers, in file order."""
    if not isinstance(data, Mapping):
        raise McpConfigError("MCP config must be an object")
    raw_servers = data.get(CONFIG_KEY)
    if raw_servers is None:
        raise McpConfigError(f"MCP config has no {CONFIG_KEY!r} object")
    if not isinstance(raw_servers, Mapping):
        raise McpConfigError(f"{CONFIG_KEY!r} must be an object of server entries")
    specs: List[ServerSpec] = []
    seen: Dict[str, str] = {}
    for name, raw in raw_servers.items():
        spec = _parse_server(name, raw)
        safe = sanitize_name(name)
        if not safe:
            raise McpConfigError(f"server {name!r} has no usable tool-name prefix")
        if safe in seen:
            raise McpConfigError(
                f"servers {seen[safe]!r} and {name!r} both sanitise to {safe!r}; "
                "their tool names would collide")
        seen[safe] = name
        specs.append(spec)
    return specs


def load_config(path: str) -> List[ServerSpec]:
    """Read and validate a JSON config file."""
    with open(path, "r", encoding="utf-8") as handle:
        return parse_config(json.load(handle))


def build_client(spec: ServerSpec) -> McpClient:
    """Build (but do not start talking to) one server's client."""
    if spec.command:
        return stdio_client(
            spec.name, spec.command,
            env=default_env(spec.env), cwd=spec.cwd,
        )
    return http_client(spec.name, spec.url,
                       headers=spec.headers or None,
                       allow_private=spec.allow_private)


@dataclass
class McpSession:
    """The clients and tools one launch produced."""

    registry: ToolRegistry = field(default_factory=ToolRegistry)
    clients: List[McpClient] = field(default_factory=list)
    tools: Dict[str, List[str]] = field(default_factory=dict)
    failures: Dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures

    def close(self) -> None:
        for client in self.clients:
            client.close()
        self.clients.clear()

    def __enter__(self) -> "McpSession":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def launch(servers: Sequence[ServerSpec],
           registry: Optional[ToolRegistry] = None,
           *, strict: bool = False) -> McpSession:
    """Start every enabled server and register its tools.

    ``strict=False`` is the harness policy: one unavailable server records a
    failure and the rest still work. ``strict=True`` unregisters everything
    this call added and raises :class:`McpLaunchError`.
    """
    session = McpSession(registry=registry if registry is not None else ToolRegistry())
    added: List[str] = []
    for spec in servers:
        if not spec.enabled:
            continue
        before = set(session.registry.names())
        client: Optional[McpClient] = None
        try:
            client = build_client(spec)
            client.register_into(session.registry)
            registered = sorted(set(session.registry.names()) - before)
            session.tools[spec.name] = registered
            added.extend(registered)
            session.clients.append(client)
        except Exception as exc:  # noqa: BLE001 — one server must not kill the rest
            if client is not None:
                client.close()
            # Do not leave a half-registered server's tools behind.
            for name in set(session.registry.names()) - before:
                session.registry.unregister(name)
            session.failures[spec.name] = f"{type(exc).__name__}: {exc}"
            if strict:
                for name in added:
                    session.registry.unregister(name)
                session.close()
                raise McpLaunchError(session.failures) from exc
    return session


def load_and_launch(path: str, registry: Optional[ToolRegistry] = None,
                    *, strict: bool = False) -> McpSession:
    """``load_config`` + ``launch`` in one step."""
    return launch(load_config(path), registry=registry, strict=strict)
