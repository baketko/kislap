"""Buntuan Serve: one process, two API surfaces.

The harnesses this project must survive in do not agree on a wire format.
OpenCode, Cline, Kilo, Codex and the DeepSeek harness speak the OpenAI chat
completions shape; Claude Code speaks the Anthropic Messages shape and does
not translate. A local model is therefore only usable if it speaks both.

This module is deliberately thin. It owns **translation and transport**, not
model policy: the caller passes a ``chat(messages) -> str`` callable (a
:class:`~kislap.infer.chat.ChatModel`, a
:class:`~kislap.core.session.Session`, or a test fake), and this server maps
each wire format onto it.

What it does not pretend
------------------------
* Streaming is accepted (clients request it), but the model call is not
  incremental yet: the response is sent as **one** delta followed by the
  terminator. The shape is correct, the latency win is not claimed.
* **Sampling controls are ignored.** ``temperature``, ``top_p``, ``top_k``,
  ``max_tokens``, ``stop``/``stop_sequences``, ``n`` and the penalty fields are
  accepted (every client sends some of them) and then dropped: the callable
  this server wraps is ``messages -> text``, and the generation config belongs
  to the backend (``ChatModel.max_new_tokens`` / ``stop_strings`` /
  ``Sampler``). The first request that asks for something other than the
  backend's own setting logs the ignored field on stderr, because silently
  honouring a *different* budget is worse than saying so. A client that needs
  a per-request budget must construct the backend with it.
* A client's **tool definitions** are still ignored — the harness has its own
  tool registry. What *is* translated is the model's own tool-call dialect
  (``<|tool_call|>``) into the wire shapes: an OpenAI ``tool_calls`` array or
  Anthropic ``tool_use`` content blocks. So a client that drives its own tool
  loop (Cline, OpenCode, Kilo, Codex) gets calls it can execute, and a
  malformed block is passed through as text instead of being silently
  dropped. What the *weights* can produce is a separate question: the pilot
  is not trained to emit calls yet.

Both surfaces return the same ``chat`` output, so a model that works in one
client works in all of them.
"""
from __future__ import annotations

import hmac
import json
import secrets
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from kislap.core.modes import CHARS_PER_TOKEN
from kislap.core.tools import ToolCall, extract_tool_blocks, parse_calls
from kislap.serve.backend import BackendError
from kislap.serve.client_tools import (
    parse_anthropic_tools,
    parse_openai_tools,
    render_prompt,
    rewrite_tool_results,
    skipped_tools,
    tool_names,
)

MAX_BODY = 8 * 1024 * 1024
DEFAULT_MODEL = "buntuan-1-nano"

#: Per-client rate limit (OWASP A04). A local model is a shared, finite
#: resource: any app on the phone can reach 127.0.0.1, so one runaway client
#: must not be able to starve the others or pin the CPU. The limit is a token
#: bucket per client address, refilled continuously; it is deliberately
#: generous (a harness bursts a few requests, then idles while the model
#: thinks) and only trips on a genuine flood.
RATE_LIMIT = 120            # requests
RATE_WINDOW = 60.0          # seconds
RATE_BURST = 30             # head-start before the first request

Message = Dict[str, Any]
ChatFn = Callable[[List[Message]], str]


class ServeError(Exception):
    """A request the server refuses, with the status to answer with."""

    def __init__(self, message: str, status: int = 400, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status = status
        self.kind = kind


class RateLimiter:
    """A token bucket per client, so one flood cannot starve the model.

    ``RATE_LIMIT`` requests per ``RATE_WINDOW`` seconds, with a burst
    allowance. Refill is lazy (computed on each request), so there is no
    timer thread and no drift. It is a cost/DoS guard, not an auth boundary:
    the token still decides who may call at all.
    """

    def __init__(self, limit: int = RATE_LIMIT, window: float = RATE_WINDOW,
                 burst: int = RATE_BURST) -> None:
        self.limit = float(limit)
        self.window = float(window)
        self.burst = float(burst)
        self._buckets: Dict[str, Tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.burst, now))
            # Refill continuously, capped at the burst ceiling.
            tokens = min(self.burst, tokens + (now - last) * (self.limit / self.window))
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - 1.0, now)
            return True


# ---------------------------------------------------------------------------
# translation
# ---------------------------------------------------------------------------


def _text_of(content: Any) -> str:
    """Flatten a message content field (string or Anthropic block list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    if content is None:
        return ""
    raise ServeError("message content must be a string or a list of text blocks")


def openai_messages(body: Dict[str, Any]) -> List[Message]:
    """Validate an OpenAI ``messages`` array and normalise it.

    ``tool`` messages keep their ``tool_call_id`` so a client's tool results
    can be labelled with the tool they belong to.
    """
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ServeError("messages must be a non-empty array")
    out: List[Message] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ServeError("each message must be an object")
        role = item.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise ServeError(f"unknown role {role!r}")
        message: Message = {"role": role, "content": _text_of(item.get("content"))}
        if role == "tool" and isinstance(item.get("tool_call_id"), str):
            message["tool_call_id"] = item["tool_call_id"]
        out.append(message)
    if not any(m["role"] == "user" for m in out):
        raise ServeError("at least one user message is required")
    return out


def anthropic_messages(body: Dict[str, Any]) -> List[Message]:
    """Convert the Anthropic shape (system field + block content) to messages."""
    raw = body.get("messages")
    if not isinstance(raw, list) or not raw:
        raise ServeError("messages must be a non-empty array")
    out: List[Message] = []
    system = body.get("system")
    if system:
        out.append({"role": "system", "content": _text_of(system)})
    for item in raw:
        if not isinstance(item, dict):
            raise ServeError("each message must be an object")
        role = item.get("role")
        if role not in ("user", "assistant"):
            raise ServeError(f"unknown role {role!r}")
        out.append({"role": role, "content": _text_of(item.get("content"))})
    return out


def estimate_tokens(text: str) -> int:
    """The same chars/token estimate the harness uses, so numbers agree."""
    return max(0, len(text or "")) // CHARS_PER_TOKEN


def _with_client_tools(messages: List[Message],
                       client_tools: Sequence[Any],
                       names: Optional[Dict[str, str]] = None) -> List[Message]:
    """Add the client's tools to the prompt and native blocks for results.

    The tool list is appended to the system message (the harness's own tool
    list, when it has one, is already there); when the client sent no system
    message, one is created for it. Tool results the client sent back are
    rewritten into the native ``<|tool_result|>`` block. Both are no-ops when
    the client declared no tools, so a plain chat request is byte-for-byte
    what it was before.
    """
    if not client_tools:
        return messages
    block = render_prompt(client_tools)
    out: List[Message] = []
    for index, message in enumerate(messages):
        if message.get("role") == "system" and index == 0 and block:
            out.append({"role": "system",
                        "content": message["content"] + "\n\n" + block})
        else:
            out.append(dict(message))
    if block and not (out and out[0].get("role") == "system"):
        # No system message to extend: the tool list needs one of its own.
        out.insert(0, {"role": "system", "content": block})
    return rewrite_tool_results(out, names or {})


def _completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


#: Sampling fields this server accepts but cannot honour (see the module
#: docstring): ``messages -> text`` carries no generation config. The value is
#: the neutral default, so a client that sends it is asking for nothing.
_IGNORED_SAMPLING: Dict[str, Any] = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "max_tokens": None,
    "max_completion_tokens": None,
    "stop": None,
    "stop_sequences": None,
    "n": 1,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
    "seed": None,
}

_WARNED_SAMPLING: set = set()


def ignored_sampling(body: Dict[str, Any]) -> List[str]:
    """The sampling fields in ``body`` that ask for something we would drop."""
    out = []
    for name, neutral in _IGNORED_SAMPLING.items():
        if name not in body:
            continue
        value = body[name]
        if value == neutral or value is None:
            continue
        out.append(name)
    return out


def note_ignored_sampling(body: Dict[str, Any]) -> List[str]:
    """Warn once per ignored field; return what was ignored.

    Same rule as the GQA fallback (audit N17): a silent drop reads as "the
    budget was honoured" when it was not, so the first occurrence is visible
    and the noise stays bounded.
    """
    ignored = ignored_sampling(body)
    for name in ignored:
        if name in _WARNED_SAMPLING:
            continue
        _WARNED_SAMPLING.add(name)
        print(f"sampling field {name!r} ignored: this server takes the "
              f"backend's own generation config", flush=True)
    return ignored


def split_tool_calls(text: str) -> Tuple[str, List[ToolCall], List[str]]:
    """Split a model answer into (visible text, tool calls, parse errors).

    The model's native dialect is ``<|tool_call|>{"tool": …}<|/tool_call|>``.
    A block that does not parse is **not** dropped: the whole answer is
    returned as visible text and the errors are reported, because a silent
    drop would look to the client like the model chose not to call anything.
    """
    raw = text or ""
    _lines, rest = extract_tool_blocks(raw)
    visible = "\n".join(chunk.strip() for chunk in rest).strip()
    calls, errors = parse_calls(raw)
    if errors:
        return raw.strip(), [], errors
    return visible, calls, errors


def _openai_tool_calls(calls: Sequence[ToolCall]) -> List[Dict[str, Any]]:
    """The OpenAI ``tool_calls`` array for parsed calls."""
    return [
        {
            "id": "call_" + uuid.uuid4().hex[:24],
            "type": "function",
            "function": {
                "name": call.tool,
                "arguments": json.dumps(call.args, ensure_ascii=False),
            },
        }
        for call in calls
    ]


def _anthropic_tool_uses(calls: Sequence[ToolCall]) -> List[Dict[str, Any]]:
    """The Anthropic ``tool_use`` content blocks for parsed calls."""
    return [
        {
            "type": "tool_use",
            "id": "toolu_" + uuid.uuid4().hex[:24],
            "name": call.tool,
            "input": dict(call.args),
        }
        for call in calls
    ]


def openai_response(text: str, model: str, prompt_tokens: int,
                    finish_reason: str = "stop",
                    tool_calls: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    completion = estimate_tokens(text)
    message: Dict[str, Any] = {"role": "assistant", "content": text or None}
    if tool_calls:
        message["tool_calls"] = list(tool_calls)
        finish_reason = "tool_calls"
    return {
        "id": _completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "total_tokens": prompt_tokens + completion,
        },
    }


def anthropic_response(text: str, model: str, prompt_tokens: int,
                       stop_reason: str = "end_turn",
                       tool_uses: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    if tool_uses:
        content.extend(tool_uses)
        stop_reason = "tool_use"
    return {
        "id": "msg_" + uuid.uuid4().hex[:24],
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": estimate_tokens(text),
        },
    }


def openai_error(message: str, kind: str = "invalid_request_error") -> Dict[str, Any]:
    return {"error": {"message": message, "type": kind, "param": None, "code": None}}


def anthropic_error(message: str, kind: str = "invalid_request_error") -> Dict[str, Any]:
    return {"type": "error", "error": {"type": kind, "message": message}}


# ---------------------------------------------------------------------------
# server
# ---------------------------------------------------------------------------


def create_server(
    chat: ChatFn,
    host: str = "127.0.0.1",
    port: int = 8080,
    *,
    token: Optional[str] = None,
    model_name: str = DEFAULT_MODEL,
) -> Tuple[ThreadingHTTPServer, Dict[str, Any]]:
    """Build the server. ``chat`` is messages-in, text-out."""
    if not callable(chat):
        raise TypeError("chat must be callable")
    state: Dict[str, Any] = {
        "chat": chat,
        "token": token,
        "model": model_name,
        "requests": 0,
        "limiter": RateLimiter(),
    }

    class Handler(BaseHTTPRequestHandler):
        server_version = "BuntuanServe/0.1"

        def log_message(self, fmt, *args):  # quiet: this is a local daemon
            return

        # -- plumbing --
        def _host_ok(self) -> bool:
            """Reject requests whose Host is not this loopback server.

            Blocks DNS-rebinding (the console carries the same check): a page
            on evil.com re-resolving to 127.0.0.1 would otherwise be treated
            as same-origin by the browser. API harnesses always target
            127.0.0.1/localhost directly, so this never bothers them.
            """
            port = self.server.server_port
            allowed = {
                f"127.0.0.1:{port}",
                f"localhost:{port}",
                f"[::1]:{port}",
            }
            return (self.headers.get("Host") or "").strip().lower() in allowed

        def _origin_ok(self) -> bool:
            """Reject cross-site browser POSTs (CSRF).

            API harnesses send no Origin header at all — only browsers do,
            and only for cross-site calls, which is exactly what must not
            reach the model. Same-origin navigations omit it.
            """
            origin = self.headers.get("Origin")
            if origin is None:
                return True
            port = self.server.server_port
            allowed = {
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
                f"http://[::1]:{port}",
            }
            return origin.strip().lower() in allowed

        def _authorized(self) -> bool:
            if not state["token"]:
                # Library/test servers may be built tokenless — they bind
                # loopback and are exercised by harnesses that construct them
                # in-process. main() NEVER builds one: it generates a
                # per-launch token, so the CLI surface is always
                # authenticated. The Host/Origin checks above still apply to
                # a tokenless library server.
                return True
            # Two header shapes, because two client families exist: the
            # OpenAI-compatible clients send ``Authorization: Bearer …`` and
            # the Anthropic SDK (Claude Code) sends ``x-api-key: …``.
            header = self.headers.get("Authorization") or ""
            if header.startswith("Bearer "):
                provided = header[len("Bearer "):]
            else:
                provided = self.headers.get("x-api-key") or ""
            if not provided:
                return False
            return hmac.compare_digest(provided.encode("utf-8"),
                                       state["token"].encode("utf-8"))

        def _send(self, obj: Any, status: int = 200,
                  content_type: str = "application/json") -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _sse(self, chunks: Sequence[str]) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(chunk.encode("utf-8"))
                self.wfile.flush()

        def _read_json(self) -> Dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise ServeError("invalid Content-Length") from None
            if length <= 0:
                raise ServeError("an empty body is not a request")
            if length > MAX_BODY:
                raise ServeError("request body too large", 413)
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise ServeError("invalid JSON body") from None
            if not isinstance(body, dict):
                raise ServeError("the body must be a JSON object")
            return body

        def _chat(self, messages: List[Message]) -> str:
            try:
                text = state["chat"](messages)
            except ServeError:
                raise
            except BackendError as e:
                # The request was well-formed; the backend could not answer it.
                raise ServeError(str(e), 502, "server_error") from None
            except Exception as e:  # noqa: BLE001 — a model crash is a 500, not a hang
                # The detail goes to the operator's stderr, not the client:
                # exception text can carry filesystem paths and internal state.
                print(f"model error: {type(e).__name__}: {e}",
                      file=sys.stderr, flush=True)
                raise ServeError("the model failed", 500, "server_error") from None
            if not isinstance(text, str):
                raise ServeError("the model returned a non-string", 500, "server_error")
            state["requests"] += 1
            return text

        # -- routes --
        def do_GET(self):
            if not self._host_ok():
                return self._send(openai_error("forbidden host", "permission_error"), 403)
            if not self._authorized():
                return self._send(openai_error("unauthorized", "authentication_error"), 401)
            if self.path in ("/health", "/healthz"):
                return self._send({"ok": True, "model": state["model"],
                                   "requests": state["requests"]})
            if self.path == "/v1/models":
                return self._send({
                    "object": "list",
                    "data": [{"id": state["model"], "object": "model",
                              "created": int(time.time()), "owned_by": "buntuan"}],
                })
            return self._send(openai_error("not found", "not_found_error"), 404)

        def do_POST(self):
            if not self._host_ok():
                return self._send(openai_error("forbidden host", "permission_error"), 403)
            if not self._origin_ok():
                return self._send(openai_error("cross-origin request refused",
                                               "permission_error"), 403)
            if not self._authorized():
                return self._send(openai_error("unauthorized", "authentication_error"), 401)
            # Rate limit AFTER auth, so an unauthenticated flood costs 401s
            # and never consumes a model slot.
            if not state["limiter"].allow(self.client_address[0]):
                return self._send(openai_error("rate limit exceeded", "rate_limit_error"), 429)
            if self.path not in ("/v1/chat/completions", "/v1/messages"):
                return self._send(openai_error("not found", "not_found_error"), 404)
            try:
                body = self._read_json()
                if self.path == "/v1/chat/completions":
                    return self._openai(body)
                return self._anthropic(body)
            except ServeError as e:
                shape = anthropic_error if self.path == "/v1/messages" else openai_error
                return self._send(shape(str(e), e.kind), e.status)

        def _openai(self, body: Dict[str, Any]) -> None:
            model = str(body.get("model") or state["model"])
            note_ignored_sampling(body)
            try:
                client_tools = parse_openai_tools(body)
            except ValueError as e:
                # A malformed `tools` array is the client's error, not a
                # server crash: an escaping ValueError closes the connection
                # with no HTTP response at all (audit S1).
                raise ServeError(str(e), 400, "invalid_request_error") from None
            for tool in skipped_tools(client_tools):
                # A required nested/object property the flat dialect cannot
                # carry. Log it: silently offering a tool the model cannot
                # call correctly is worse than not offering it.
                print(f"client tool {tool.name!r} skipped: required "
                      f"{', '.join(tool.unsupported)} cannot be expressed",
                      flush=True)
            messages = openai_messages(body)
            messages = _with_client_tools(messages, client_tools,
                                          tool_names(body))
            text = self._chat(messages)
            prompt_tokens = sum(estimate_tokens(m["content"]) for m in messages)
            visible, calls, errors = split_tool_calls(text)
            if errors:
                print(f"tool-call parse error: {errors[0][:160]}", flush=True)
            tool_calls = _openai_tool_calls(calls)
            if body.get("stream"):
                completion = _completion_id()
                created = int(time.time())
                first = {
                    "id": completion, "object": "chat.completion.chunk",
                    "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant",
                                                      "content": visible},
                                 "finish_reason": None}],
                }
                last_delta: Dict[str, Any] = {}
                if tool_calls:
                    last_delta["tool_calls"] = tool_calls
                last = {
                    "id": completion, "object": "chat.completion.chunk",
                    "created": created, "model": model,
                    "choices": [{"index": 0, "delta": last_delta,
                                 "finish_reason": "tool_calls" if tool_calls else "stop"}],
                }
                self._sse([f"data: {json.dumps(first)}\n\n",
                           f"data: {json.dumps(last)}\n\n",
                           "data: [DONE]\n\n"])
                return
            self._send(openai_response(visible, model, prompt_tokens,
                                       tool_calls=tool_calls))

        def _anthropic(self, body: Dict[str, Any]) -> None:
            messages = anthropic_messages(body)
            model = str(body.get("model") or state["model"])
            note_ignored_sampling(body)
            try:
                client_tools = parse_anthropic_tools(body)
            except ValueError as e:
                raise ServeError(str(e), 400, "invalid_request_error") from None
            for tool in skipped_tools(client_tools):
                print(f"client tool {tool.name!r} skipped: required "
                      f"{', '.join(tool.unsupported)} cannot be expressed",
                      flush=True)
            messages = _with_client_tools(messages, client_tools,
                                          tool_names(body))
            text = self._chat(messages)
            prompt_tokens = sum(estimate_tokens(m["content"]) for m in messages)
            visible, calls, errors = split_tool_calls(text)
            if errors:
                print(f"tool-call parse error: {errors[0][:160]}", flush=True)
            tool_uses = _anthropic_tool_uses(calls)
            if body.get("stream"):
                self._anthropic_stream(model, visible, tool_uses, prompt_tokens)
                return
            self._send(anthropic_response(visible, model, prompt_tokens,
                                          tool_uses=tool_uses))

        def _anthropic_stream(self, model: str, text: str,
                              tool_uses: Sequence[Dict[str, Any]],
                              prompt_tokens: int) -> None:
            """The Anthropic streaming event sequence.

            ``message_start`` → (``content_block_start`` → ``content_block_delta``
            → ``content_block_stop``) per block → ``message_delta`` →
            ``message_stop``. There is **no** ``[DONE]`` sentinel on this
            surface: the stream ends at ``message_stop``.
            """
            message_id = "msg_" + uuid.uuid4().hex[:24]
            events: List[str] = []
            events.append(("message_start", {
                "type": "message_start",
                "message": {
                    "id": message_id, "type": "message", "role": "assistant",
                    "model": model, "content": [], "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": prompt_tokens, "output_tokens": 0},
                },
            }))
            index = 0
            if text:
                events.append(("content_block_start", {
                    "type": "content_block_start", "index": index,
                    "content_block": {"type": "text", "text": ""},
                }))
                events.append(("content_block_delta", {
                    "type": "content_block_delta", "index": index,
                    "delta": {"type": "text_delta", "text": text},
                }))
                events.append(("content_block_stop", {
                    "type": "content_block_stop", "index": index,
                }))
                index += 1
            for use in tool_uses:
                events.append(("content_block_start", {
                    "type": "content_block_start", "index": index,
                    "content_block": {"type": "tool_use", "id": use["id"],
                                      "name": use["name"], "input": {}},
                }))
                events.append(("content_block_delta", {
                    "type": "content_block_delta", "index": index,
                    "delta": {"type": "input_json_delta",
                              "partial_json": json.dumps(use["input"],
                                                         ensure_ascii=False)},
                }))
                events.append(("content_block_stop", {
                    "type": "content_block_stop", "index": index,
                }))
                index += 1
            events.append(("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use" if tool_uses else "end_turn",
                          "stop_sequence": None},
                "usage": {"output_tokens": estimate_tokens(text)},
            }))
            events.append(("message_stop", {"type": "message_stop"}))
            chunks = [f"event: {name}\ndata: {json.dumps(payload)}\n\n"
                      for name, payload in events]
            self._sse(chunks)

    server = ThreadingHTTPServer((host, port), Handler)
    return server, state


def echo_chat(messages: List[Message]) -> str:
    """A deterministic stand-in, for wiring clients before a model exists."""
    last = next((m for m in reversed(messages) if m["role"] == "user"), None)
    return f"[demo] {last['content'] if last else ''}"


def _takes_no_args(fn: Any) -> bool:
    """True when ``fn`` can be called with no arguments (a factory)."""
    import inspect

    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for parameter in signature.parameters.values():
        if parameter.kind is parameter.VAR_POSITIONAL:
            return False
        if (parameter.kind in (parameter.POSITIONAL_ONLY,
                               parameter.POSITIONAL_OR_KEYWORD,
                               parameter.KEYWORD_ONLY)
                and parameter.default is parameter.empty):
            return False
    return True


def load_backend(spec: str) -> Callable[[List[Message]], str]:
    """Resolve ``module:attribute`` into a chat callable.

    The attribute may be a ``Session`` (detected by ``.run``), a factory that
    takes no arguments and returns one of those, or a ready chat callable.
    """
    import importlib

    module_name, _, attr_name = spec.partition(":")
    if not module_name or not attr_name:
        raise ServeError("--backend must look like 'module:attribute'", 400)
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise ServeError(f"cannot import {module_name}: {e}", 400) from None
    target: Any = module
    for part in attr_name.split("."):
        try:
            target = getattr(target, part)
        except AttributeError:
            raise ServeError(f"{module_name} has no attribute {attr_name}", 400) from None

    if callable(target) and not hasattr(target, "run") and _takes_no_args(target):
        try:
            target = target()
        except Exception as e:  # noqa: BLE001 — a factory crash is a config error
            raise ServeError(f"{spec}() failed: {type(e).__name__}: {e}", 400) from None

    if hasattr(target, "run"):
        from .backend import session_backend
        return session_backend(target)
    if callable(target):
        return target
    raise ServeError(f"{spec} is not a chat callable or a Session", 400)


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Buntuan Serve (OpenAI + Anthropic)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--token", default=os.environ.get("BUNTUAN_SERVE_TOKEN", ""))
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="the model id clients must ask for")
    parser.add_argument("--demo", action="store_true",
                        help="serve the echo model (no weights; wiring test only)")
    parser.add_argument("--backend", default="",
                        help="'module:attribute' returning a chat callable or a Session")
    parser.add_argument("--checkpoint", default="",
                        help="serve a trained checkpoint (.pt) directly")
    parser.add_argument("--tokenizer", default="",
                        help="tokenizer.json matching the checkpoint's vocabulary")
    parser.add_argument("--device", default="cpu",
                        help="torch device for the checkpoint (cpu, cuda, …)")
    parser.add_argument("--max-new-tokens", type=int, default=0,
                        help="per-turn generation budget (0 = the model default)")
    parser.add_argument("--tools", default="",
                        help="give the model tools: 'workspace:<dir>'")
    parser.add_argument("--mcp-config", default="",
                        help="MCP config file: the servers' tools are registered")
    parser.add_argument("--memory", default="",
                        help="durable memory file for the session")
    parser.add_argument("--rag", default="",
                        help="directory of documents to index for retrieval")
    parser.add_argument("--mode", default="think",
                        choices=("flash", "think", "boost"),
                        help="reasoning mode for the session")
    parser.add_argument("--require-tool-call", action="store_true",
                        help="tool-first policy: the model must call a tool "
                             "before it may answer (bounded nudges)")
    parser.add_argument("--max-tool-rounds", type=int, default=0,
                        help="tool rounds per turn (0 = the mode's budget)")
    parser.add_argument("--trace", default="",
                        help="append one JSON line per Session run to this file")
    args = parser.parse_args(argv)

    if args.demo and (args.backend or args.checkpoint):
        print("--demo and --backend/--checkpoint are alternatives; pick one.")
        return 2
    if not args.demo and not args.backend and not args.checkpoint:
        print("No model backend is loaded. Pass --demo to exercise the API shape,")
        print("--checkpoint to serve trained weights, or --backend module:attribute.")
        return 2
    if args.checkpoint and not args.tokenizer:
        print("--checkpoint needs --tokenizer: the vocabulary must match the weights.")
        return 2

    if args.demo:
        chat = echo_chat
    elif args.checkpoint:
        try:
            from kislap.train.kv_cache import chat_model_from_checkpoint
        except ImportError as e:
            print(f"cannot load the checkpoint backend: {e}")
            return 2
        kwargs: Dict[str, Any] = {}
        if args.max_new_tokens:
            kwargs["max_new_tokens"] = args.max_new_tokens
        try:
            chat = chat_model_from_checkpoint(
                args.checkpoint, args.tokenizer, args.device, **kwargs)
        except Exception as e:  # noqa: BLE001 — a bad checkpoint is a config error
            print(f"cannot load the checkpoint: {type(e).__name__}: {e}")
            return 2
    else:
        try:
            chat = load_backend(args.backend)
        except ServeError as e:
            print(f"cannot load the backend: {e}")
            return 2

    agent = None
    if args.tools or args.mcp_config or args.memory or args.rag:
        # The harness runs *server-side*: the model gets the tools, the
        # memory, the index and the MCP servers, and the client sees the
        # final answer.
        try:
            from kislap.serve.agent import AgentConfigError, build_agent
            agent = build_agent(
                chat,
                tools_spec=args.tools,
                mcp_config=args.mcp_config,
                memory_path=args.memory,
                rag_dir=args.rag,
                mode=args.mode,
                max_tool_rounds=args.max_tool_rounds or None,
                require_tool_call=args.require_tool_call,
            )
        except (AgentConfigError, ValueError) as e:
            print(f"cannot wire the agent: {e}")
            return 2
        for warning in agent.warnings:
            print(f"  warning: {warning}")
        print(f"  tools: {', '.join(agent.tool_names) or '(none)'}")
        from kislap.serve.backend import session_backend
        chat = session_backend(agent.session)

    if args.trace:
        import json

        trace_file = args.trace
        # A conversation trace is sensitive (full prompts + answers) and the
        # file grows per request: cap it so a forgotten --trace cannot grow
        # without bound. Existing content counts toward the cap.
        TRACE_CAP = 16 * 1024 * 1024
        try:
            trace_bytes = os.path.getsize(trace_file)
        except OSError:
            trace_bytes = 0
        trace_disabled = False
        inner = chat

        def chat(messages: List[Message]) -> str:  # noqa: F811 — deliberate wrap
            nonlocal trace_bytes, trace_disabled
            text = inner(messages)
            if not trace_disabled:
                line = json.dumps({
                    "messages": messages,
                    "answer": text,
                    "time": time.time(),
                }, ensure_ascii=False) + "\n"
                if trace_bytes + len(line) <= TRACE_CAP:
                    with open(trace_file, "a", encoding="utf-8") as fh:
                        fh.write(line)
                    trace_bytes += len(line)
                else:
                    trace_disabled = True
                    print(f"--trace cap ({TRACE_CAP} bytes) reached;"
                          " tracing disabled — the model still answers.",
                          flush=True)
            return text

    # Auth is not optional on the CLI: the server binds a port any app on the
    # phone can reach, and a browser page can reach it too (DNS rebinding).
    # An explicit token wins; otherwise one is minted per launch and printed
    # once — the same model the console uses.
    token = args.token or secrets.token_urlsafe(32)

    server, _ = create_server(chat, args.host, args.port,
                              token=token, model_name=args.model)
    print(f"Buntuan Serve on http://{args.host}:{args.port}"
          f"  (model id: {args.model})")
    print(f"  auth: Authorization: Bearer {token}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if agent is not None:
            agent.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
