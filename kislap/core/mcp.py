"""A stdlib-only MCP client (Model Context Protocol, spec 2026-07-28).

Why hand-roll it: the harness must run on the phone and inside the local
test gate with **no third-party dependency**, and the phone has no pip. The
protocol is JSON-RPC 2.0 over two transports, and both are implementable
with the standard library.

What this client implements, against the current specification:

**Streamable HTTP** (one endpoint, POST only)
    * every JSON-RPC message is its own POST;
    * ``Accept: application/json, text/event-stream`` — the server may
      answer with a single JSON object *or* an SSE stream, and the client
      must support both;
    * ``MCP-Protocol-Version: 2026-07-28`` on every POST, matching
      ``_meta.io.modelcontextprotocol/protocolVersion`` in the body;
    * ``Mcp-Method`` and ``Mcp-Name`` headers are required for compliance;
    * protocol-level sessions are gone in this revision — no
      ``Mcp-Session-Id`` is minted (one is still *accepted* from a legacy
      server);
    * backwards compatibility: a ``400`` whose body is not a recognized
      modern error means the server is legacy, and the client falls back to
      the ``initialize`` handshake.

**stdio** (a subprocess)
    * newline-delimited JSON-RPC, no embedded newlines;
    * ``stderr`` is for logs, not protocol;
    * shutdown by closing the child's stdin.

**Tools → the flat dialect** (§5.2)
    MCP tools carry JSON Schema. A 275M model cannot emit nested schemas,
    so the client's job is to *flatten* them: ``mcp__server__tool`` with
    primitive arguments only, and a one-line description. The model never
    sees a JSON Schema.
"""
from __future__ import annotations

import http.client
import ipaddress
import json
import os
import queue
import socket
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlsplit

from .tools import ToolSpec

PROTOCOL_VERSION = "2026-07-28"
LEGACY_PROTOCOL_VERSION = "2025-06-18"
CLIENT_NAME = "buntuan-core"
CLIENT_VERSION = "0.1.0"

# JSON-RPC error codes.
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INVALID_REQUEST = -32600

# The tool-list prefix that keeps MCP tools from colliding with local ones.
TOOL_PREFIX = "mcp__"

# How long a tool description may be before it is truncated. The tool list
# is part of the prompt, and the prompt is context budget.
MAX_DESCRIPTION_CHARS = 200


# ---------------------------------------------------------------------------
# SSRF guard (OWASP A10) — the authoritative half
# ---------------------------------------------------------------------------
#
# The *literal* half of the guard lives in ``mcp_config``: a URL that names
# a private address outright is refused when the config is parsed, before
# anything is opened. This half is the one that matters against a hostile
# *name*: it runs at connect time, against the address the socket actually
# reached, so DNS rebinding (a public name that answers 169.254.169.254 a
# second later) is caught.
#
# Two checks, both at the socket:
#
#   1. before connecting — resolve the name ourselves and refuse if *any*
#      answer is private, so a hostile server is never contacted at all;
#   2. after connecting — read the peer address off the live socket and
#      refuse if it is private, which closes the rebinding window between
#      our own lookup and the connect.
#
# The request bytes are only written after check 2 passes.


def is_private_address(address: str) -> bool:
    """True when ``address`` is not a routable public address.

    Loopback, RFC1918, link-local (the cloud metadata endpoint lives at
    ``169.254.169.254``), carrier-grade NAT, reserved and unspecified
    addresses are all refused.
    """
    try:
        ip = ipaddress.ip_address((address or "").strip().strip("[]"))
    except ValueError:
        # An address this guard cannot parse is not one it can clear.
        return True
    return bool(ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_unspecified
                or getattr(ip, "is_multicast", False))


def assert_public_host(host: str) -> None:
    """Refuse ``host`` when it resolves to a private address.

    Fails **closed**: a name that does not resolve is refused too, because
    "we could not prove it is public" is not "it is public", and a name that
    does not resolve now can resolve to the metadata endpoint later.
    """
    name = (host or "").strip().strip("[]")
    if not name:
        raise McpError("refusing to connect to an MCP server with no host")
    try:
        infos = socket.getaddrinfo(name, None, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, OSError) as exc:
        raise McpError(
            f"refusing to connect to MCP host {name!r}: it could not be "
            f"resolved ({type(exc).__name__}), so it cannot be shown to be a "
            "public address"
        ) from exc
    addresses = sorted({str(info[4][0]) for info in infos})
    if not addresses:
        raise McpError(
            f"refusing to connect to MCP host {name!r}: it resolved to no "
            "address")
    for address in addresses:
        if is_private_address(address):
            raise McpError(
                f"refusing to connect to MCP host {name!r}: it resolves to "
                f"{address}, a private or reserved address (SSRF guard; use "
                "\"allow_private\": true for a server you trust on this host)"
            )


def assert_public_peer(address: str) -> None:
    """Refuse a *connected* peer whose address is private."""
    if is_private_address(address):
        raise McpError(
            f"refusing to send a request to the MCP peer {address}: it is a "
            "private or reserved address (SSRF guard)"
        )



class McpError(RuntimeError):
    """An MCP transport or protocol failure."""


def redact_url(url: str) -> str:
    """``url`` with userinfo and query removed — safe to log.

    An MCP server URL is operator-supplied and can carry a credential
    (``https://user:tok@host/mcp``, ``?key=…``). Those strings reach stderr
    through the failure paths, so the transport never quotes the raw URL.
    """
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
    except ValueError:
        return "<unparsable url>"
    return f"{parts.scheme}://{host}{parts.path}" if parts.scheme else host


class McpRpcError(McpError):
    """A JSON-RPC error returned by the server."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"MCP error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


@dataclass
class McpTool:
    """A tool as the server describes it."""

    name: str
    description: str = ""
    input_schema: Dict[str, Any] = field(default_factory=dict)
    title: str = ""
    annotations: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, obj: Dict[str, Any]) -> "McpTool":
        schema = obj.get("inputSchema") or obj.get("input_schema") or {}
        if not isinstance(schema, dict):
            schema = {}
        annotations = obj.get("annotations") or {}
        if not isinstance(annotations, dict):
            annotations = {}
        return cls(
            name=str(obj.get("name", "")),
            description=str(obj.get("description") or ""),
            input_schema=schema,
            title=str(obj.get("title") or ""),
            annotations=annotations,
        )


# ---------------------------------------------------------------------------
# Schema → flat dialect
# ---------------------------------------------------------------------------

_JSON_TO_FLAT = {
    "string": "string",
    "integer": "integer",
    "number": "number",
    "boolean": "boolean",
}


def sanitize_name(name: str) -> str:
    """Make a name safe for the flat dialect (letters, digits, ``_``, ``-``)."""
    out = []
    for ch in name or "":
        if ch.isalnum() or ch in "_-":
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)


def flatten_schema(schema: Dict[str, Any]) -> List[tuple]:
    """Flatten a JSON Schema into the flat ``(name, type, required)`` tuples.

    Only primitive properties survive. A nested object or an array is
    *dropped*, because the flat dialect rejects nested arguments — a
    silently-accepted nested value would produce a tool the model cannot
    call correctly.
    """
    properties = schema.get("properties") or {}
    if not isinstance(properties, dict):
        return []
    required = set(schema.get("required") or [])
    args: List[tuple] = []
    for name, spec in properties.items():
        if not isinstance(spec, dict):
            continue
        json_type = spec.get("type")
        flat_type = _JSON_TO_FLAT.get(json_type)
        if flat_type is None:
            continue  # nested object / array / unsupported — not callable
        args.append((str(name), flat_type, str(name) in required))
    return args


def mcp_tool_to_spec(server_name: str, tool: McpTool) -> ToolSpec:
    """Map an MCP tool into the flat tool dialect."""
    name = f"{TOOL_PREFIX}{sanitize_name(server_name)}__{sanitize_name(tool.name)}"
    description = (tool.description or tool.title or tool.name).strip()
    if len(description) > MAX_DESCRIPTION_CHARS:
        description = description[:MAX_DESCRIPTION_CHARS - 1].rstrip() + "…"
    dangerous = bool(tool.annotations.get("destructiveHint"))
    return ToolSpec(
        name=name,
        description=description,
        args=tuple(flatten_schema(tool.input_schema)),
        dangerous=dangerous,
    )


# ---------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------


class Transport:
    """The transport interface: send a request, get a result back."""

    def request(self, method: str, params: Optional[Dict[str, Any]] = None,
                timeout: Optional[float] = None) -> Any:
        raise NotImplementedError

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class StdioTransport(Transport):
    """Newline-delimited JSON-RPC over a subprocess's stdin/stdout.

    A reader thread drains stdout into a queue, so a request can time out
    instead of blocking forever on a wedged server.
    """

    def __init__(self, command: Sequence[str], env: Optional[Dict[str, str]] = None,
                 cwd: Optional[str] = None) -> None:
        if not command:
            raise ValueError("a stdio MCP server needs a command")
        self.command = list(command)
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=cwd,
            text=True,
            bufsize=1,
        )
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        self._stderr_reader = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_reader.start()
        self._next_id = 0

    def _pump(self) -> None:
        assert self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                self._lines.put(line)
        except Exception:
            pass
        self._lines.put(None)

    def _drain_stderr(self) -> None:
        # stderr is for logs; the client ignores it (but must not fill the
        # pipe and block the server).
        assert self._proc.stderr is not None
        try:
            for _line in self._proc.stderr:
                pass
        except Exception:
            pass

    def _send(self, message: Dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        payload = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        if "\n" in payload:  # cannot happen for JSON, but be explicit
            raise McpError("JSON-RPC message must not contain newlines")
        try:
            self._proc.stdin.write(payload + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise McpError(f"stdio server is not running: {e}") from e

    def request(self, method: str, params: Optional[Dict[str, Any]] = None,
                timeout: Optional[float] = None) -> Any:
        self._next_id += 1
        request_id = self._next_id
        message: Dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)
        deadline = timeout if timeout is not None else 30.0
        while True:
            try:
                line = self._lines.get(timeout=deadline)
            except queue.Empty:
                raise McpError(f"timed out waiting for {method!r} on the stdio server")
            if line is None:
                raise McpError("the stdio server closed its stdout")
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue  # not a protocol message — ignore it
            if not isinstance(obj, dict):
                continue
            if obj.get("id") != request_id:
                continue  # a notification or another request's response
            return _unwrap(obj)

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        message: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)

    def close(self) -> None:
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        for stream in (self._proc.stdout, self._proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass


class StreamableHttpTransport(Transport):
    """The Streamable HTTP transport (spec 2026-07-28).

    One endpoint, POST only. The server may answer with a JSON object or
    with an SSE stream; both are handled here. The legacy fallback (a
    server that only speaks the ``initialize`` era) is triggered by a
    ``400`` whose body is not a recognized modern error.
    """

    def __init__(self, url: str, headers: Optional[Dict[str, str]] = None,
                 timeout: float = 30.0, legacy: bool = False,
                 client_name: str = CLIENT_NAME, client_version: str = CLIENT_VERSION,
                 allow_private: bool = False) -> None:
        if not url:
            raise ValueError("an HTTP MCP server needs a url")
        self.url = url
        self.extra_headers = dict(headers or {})
        self.timeout = timeout
        self.legacy = legacy
        self.client_name = client_name
        self.client_version = client_version
        # The SSRF guard is on by default. A local MCP server needs the
        # explicit opt-in, because "the URL is on this machine" is exactly
        # the case an attacker picks.
        self.allow_private = bool(allow_private)
        self.session_id: Optional[str] = None
        self._next_id = 0

    # -- message construction -------------------------------------------

    def _meta(self) -> Dict[str, Any]:
        return {
            "io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION,
            "io.modelcontextprotocol/clientInfo": {
                "name": self.client_name,
                "version": self.client_version,
            },
            "io.modelcontextprotocol/clientCapabilities": {},
        }

    def _headers(self, method: str, params: Optional[Dict[str, Any]]) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if not self.legacy:
            headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
            headers["Mcp-Method"] = method
            name = ""
            if isinstance(params, dict):
                name = str(params.get("name") or params.get("uri") or "")
            if name:
                headers["Mcp-Name"] = name
        # An extra header whose name differs only in case would survive as a
        # *second* key ("Content-Type" and "content-type"), and http.client
        # sends both — a duplicate Content-Type, which the spec forbids.
        # Case-insensitive collisions are dropped; an exact-name match may
        # override the default (the caller knows better).
        existing = {k.lower() for k in headers}
        for key, value in (self.extra_headers or {}).items():
            if key in headers:
                headers[key] = value  # exact-name override: the caller knows better
            elif key.lower() in existing:
                continue  # case-variant duplicate: http.client would send both
            else:
                headers[key] = value
                existing.add(key.lower())
        return headers

    # -- transport ------------------------------------------------------

    def _post(self, message: Dict[str, Any], method: str,
              params: Optional[Dict[str, Any]], timeout: Optional[float]):
        """POST one JSON-RPC message and return (status, headers, body).

        ``http.client`` is used rather than ``urllib.request`` for two
        reasons: it preserves the **exact header case** the spec names
        (``MCP-Protocol-Version``, ``Mcp-Method`` — ``urllib`` would
        rewrite them to ``Mcp-protocol-version``), and it does not inject a
        second, contradictory ``Content-type`` header.
        """
        body = json.dumps(message, ensure_ascii=False).encode("utf-8")
        headers = self._headers(method, params)
        headers["Content-Length"] = str(len(body))

        parts = urlsplit(self.url)
        host = parts.hostname or "127.0.0.1"
        port = parts.port
        path = parts.path or "/"
        if parts.query:
            path = f"{path}?{parts.query}"
        # The SSRF guard, before anything is opened: a name that resolves to
        # a private address is refused without a connection being made.
        if not self.allow_private:
            assert_public_host(host)
        if parts.scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=timeout or self.timeout)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout or self.timeout)
        try:
            # Connect first, then read the peer address off the live socket.
            # The request bytes go out only after the peer has been cleared,
            # so a rebound name cannot receive a request.
            conn.connect()
            if not self.allow_private:
                sock = getattr(conn, "sock", None)
                peer = sock.getpeername() if sock is not None else ("", 0)
                assert_public_peer(str(peer[0]))
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, resp.headers, raw
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def request(self, method: str, params: Optional[Dict[str, Any]] = None,
                timeout: Optional[float] = None) -> Any:
        self._next_id += 1
        request_id = self._next_id
        message: Dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        payload_params: Dict[str, Any] = dict(params or {})
        if not self.legacy:
            payload_params["_meta"] = self._meta()
        if payload_params:
            message["params"] = payload_params

        status, headers, raw = self._post(message, method, params, timeout)

        if status == 400 and not self.legacy and not _is_modern_error(raw):
            # The server speaks the legacy era: retry with the initialize
            # handshake. The caller decides whether to keep going; the
            # transport just records the mode.
            self.legacy = True
            raise McpError(
                "server rejected the modern request; falling back to the "
                "legacy initialize handshake"
            )
        if status >= 400:
            raise McpError(f"HTTP {status} from {redact_url(self.url)}: {raw[:300]}")
        if status == 202 and not raw.strip():
            return {}

        sid = headers.get("Mcp-Session-Id")
        if sid:
            self.session_id = sid
        content_type = (headers.get("Content-Type") or "").lower()

        if "text/event-stream" in content_type:
            obj = _parse_sse(raw, request_id)
        else:
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as e:
                raise McpError(f"invalid JSON from {redact_url(self.url)}: {e.msg}") from e
        if not isinstance(obj, dict):
            raise McpError(f"unexpected response from {redact_url(self.url)}")
        return _unwrap(obj)

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        message: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        payload_params = dict(params or {})
        if not self.legacy:
            payload_params["_meta"] = self._meta()
        if payload_params:
            message["params"] = payload_params
        status, _headers, raw = self._post(message, method, params, None)
        if status >= 400:
            raise McpError(f"HTTP {status} notifying {method!r}: {raw[:200]}")


def _is_modern_error(body: str) -> bool:
    """Whether a 400 body names a recognized *modern* MCP error.

    Such a body means the server speaks the modern protocol and the
    request was wrong — falling back to ``initialize`` would be wrong.
    """
    if not body:
        return False
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return False
    error = obj.get("error") if isinstance(obj, dict) else None
    if not isinstance(error, dict):
        return False
    name = str(error.get("name") or "")
    if name in ("UnsupportedProtocolVersionError", "MissingRequiredClientCapabilityError",
                "HeaderMismatch"):
        return True
    data = error.get("data")
    if isinstance(data, dict):
        data_name = str(data.get("name") or "")
        if data_name in ("UnsupportedProtocolVersionError",
                         "MissingRequiredClientCapabilityError", "HeaderMismatch"):
            return True
    return False


def _parse_sse(raw: str, request_id: int) -> Dict[str, Any]:
    """Pull the JSON-RPC response with ``request_id`` out of an SSE stream."""
    last: Optional[Dict[str, Any]] = None
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue  # comments, other SSE fields — ignore
        chunk = line[5:].strip()
        if not chunk:
            continue
        try:
            obj = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        last = obj
        if obj.get("id") == request_id:
            return obj
    if last is None:
        raise McpError("the SSE stream carried no JSON-RPC message")
    return last


def _unwrap(obj: Dict[str, Any]) -> Any:
    """Return the ``result`` of a JSON-RPC response, or raise."""
    if "error" in obj and obj["error"] is not None:
        error = obj["error"]
        if isinstance(error, dict):
            raise McpRpcError(int(error.get("code", 0)),
                              str(error.get("message", "unknown error")),
                              error.get("data"))
        raise McpError(str(error))
    if "result" in obj:
        return obj["result"]
    return {}


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------


class McpClient:
    """An MCP client that speaks the flat tool dialect.

    The client is a *deep* module for the harness: it takes a server
    address, and gives back tools that can be registered in a
    :class:`~kislap.core.tools.ToolRegistry` and called by a small model.
    """

    def __init__(self, server_name: str, transport: Transport,
                 client_name: str = CLIENT_NAME, client_version: str = CLIENT_VERSION) -> None:
        self.server_name = server_name
        self.transport = transport
        self.client_name = client_name
        self.client_version = client_version
        self.server_info: Dict[str, Any] = {}
        self.capabilities: Dict[str, Any] = {}
        self.initialized = False
        self._tools: List[McpTool] = []

    # -- lifecycle ------------------------------------------------------

    def initialize(self) -> Dict[str, Any]:
        """Run the ``initialize`` handshake (legacy servers only).

        Servers speaking the current protocol have no initialize step —
        the version is carried per request. For a legacy server the
        handshake is mandatory before anything else.
        """
        params = {
            "protocolVersion": LEGACY_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": self.client_name, "version": self.client_version},
        }
        result = self.transport.request("initialize", params)
        if isinstance(result, dict):
            self.server_info = result.get("serverInfo") or {}
            self.capabilities = result.get("capabilities") or {}
        try:
            self.transport.notify("notifications/initialized")
        except McpError:
            pass  # a legacy server may not want it; not fatal
        self.initialized = True
        return result

    def list_tools(self) -> List[McpTool]:
        """List the server's tools (paginated, as the spec requires)."""
        tools: List[McpTool] = []
        cursor: Optional[str] = None
        for _page in range(20):  # a page cap, so a broken cursor cannot loop forever
            params: Dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            result = self.transport.request("tools/list", params)
            if not isinstance(result, dict):
                break
            for item in result.get("tools") or []:
                if isinstance(item, dict):
                    tools.append(McpTool.from_json(item))
            cursor = result.get("nextCursor") or None
            if not cursor:
                break
        self._tools = tools
        return tools

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> str:
        """Call a tool and return its text output.

        The MCP result carries a list of content blocks; the text blocks
        are joined. A result flagged ``isError`` becomes an exception, so
        the caller treats it as a failed call rather than as an answer.
        """
        params = {"name": name, "arguments": dict(arguments or {})}
        result = self.transport.request("tools/call", params)
        if not isinstance(result, dict):
            return ""
        if result.get("isError"):
            text = flatten_content(result.get("content"))
            raise McpError(f"tool {name!r} failed: {text[:300] or 'unknown error'}")
        if result.get("resultType") == "input_required":
            raise McpError(
                f"tool {name!r} requires additional input, which the flat "
                "dialect cannot express"
            )
        return flatten_content(result.get("content"))

    # -- the flat dialect -----------------------------------------------

    def tool_specs(self) -> List[ToolSpec]:
        """The server's tools, flattened for a small model."""
        if not self._tools:
            self.list_tools()
        return [mcp_tool_to_spec(self.server_name, tool) for tool in self._tools]

    def register_into(self, registry) -> None:
        """Register the server's tools into a tool registry.

        The handler is a closure that calls the server and returns the
        text — so the model sees exactly the same dialect whether the tool
        is local or remote.
        """
        specs = {spec.name: spec for spec in self.tool_specs()}
        raw = {tool.name: tool for tool in self._tools}
        for spec in specs.values():
            mcp_name = spec.name.split("__", 2)[-1] if spec.name.startswith(TOOL_PREFIX) else spec.name
            tool = raw.get(mcp_name)
            if tool is None:
                # The sanitized name may differ from the original.
                for candidate in raw.values():
                    if sanitize_name(candidate.name) == mcp_name:
                        tool = candidate
                        break
            if tool is None:
                continue

            # The handler must capture *this* tool, not the loop variable:
            # a closure over ``tool`` would make every registered tool call
            # the last one that happened to be registered (audit S4).
            def make_handler(tool_name: str):
                def handler(args: Dict[str, Any]) -> str:
                    try:
                        return self.call_tool(tool_name, args)
                    except McpError as e:
                        raise RuntimeError(str(e)) from e
                return handler

            registry.register(spec, make_handler(tool.name))

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> "McpClient":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def flatten_content(content: Any) -> str:
    """Join an MCP ``content`` list into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return str(content)
    parts: List[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block.get("text"), str):
                parts.append(block["text"])
            else:
                parts.append(json.dumps(block, ensure_ascii=False, sort_keys=True))
    return "\n".join(p for p in parts if p)


def stdio_client(server_name: str, command: Sequence[str],
                 env: Optional[Dict[str, str]] = None,
                 cwd: Optional[str] = None) -> McpClient:
    """Build a client for a local MCP server (stdio transport)."""
    return McpClient(server_name, StdioTransport(command, env=env, cwd=cwd))


def http_client(server_name: str, url: str,
                headers: Optional[Dict[str, str]] = None,
                timeout: float = 30.0,
                allow_private: bool = False) -> McpClient:
    """Build a client for a remote MCP server (Streamable HTTP).

    ``allow_private`` is the explicit opt-in for a server on this machine's
    own network. It is off by default: the SSRF guard refuses a peer whose
    address is private, and a loopback MCP server is exactly the case an
    attacker would aim at.
    """
    return McpClient(server_name, StreamableHttpTransport(
        url, headers=headers, timeout=timeout, allow_private=allow_private))


def default_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """A scrubbed environment for a stdio MCP server.

    The child inherits a *minimal* environment, not the whole one: a
    server should not see the vault, the shell history or every token in
    the environment. Extra variables are added explicitly by the caller.
    """
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
    }
    if extra:
        env.update({k: str(v) for k, v in extra.items()})
    return env
