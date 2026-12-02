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
* Tool definitions are accepted and ignored. The harness has its own tool
  loop; mapping a client's JSON Schema tools onto it is the next step, and
  silently inventing tool calls would be worse than answering without them.

Both surfaces return the same ``chat`` output, so a model that works in one
client works in all of them.
"""
from __future__ import annotations

import hmac
import json
import secrets
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from kislap.core.modes import CHARS_PER_TOKEN
from kislap.serve.backend import BackendError

MAX_BODY = 8 * 1024 * 1024
DEFAULT_MODEL = "buntuan-1-nano"

Message = Dict[str, Any]
ChatFn = Callable[[List[Message]], str]


class ServeError(Exception):
    """A request the server refuses, with the status to answer with."""

    def __init__(self, message: str, status: int = 400, kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status = status
        self.kind = kind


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
    """Validate an OpenAI ``messages`` array and normalise it."""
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
        out.append({"role": role, "content": _text_of(item.get("content"))})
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


def _completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


def openai_response(text: str, model: str, prompt_tokens: int,
                    finish_reason: str = "stop") -> Dict[str, Any]:
    completion = estimate_tokens(text)
    return {
        "id": _completion_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion,
            "total_tokens": prompt_tokens + completion,
        },
    }


def anthropic_response(text: str, model: str, prompt_tokens: int,
                       stop_reason: str = "end_turn") -> Dict[str, Any]:
    return {
        "id": "msg_" + uuid.uuid4().hex[:24],
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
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
            header = self.headers.get("Authorization") or ""
            if not header.startswith("Bearer "):
                return False
            provided = header[len("Bearer "):].encode("utf-8")
            return hmac.compare_digest(provided, state["token"].encode("utf-8"))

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
            messages = openai_messages(body)
            model = str(body.get("model") or state["model"])
            text = self._chat(messages)
            prompt_tokens = sum(estimate_tokens(m["content"]) for m in messages)
            if body.get("stream"):
                completion = _completion_id()
                created = int(time.time())
                first = {
                    "id": completion, "object": "chat.completion.chunk",
                    "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {"role": "assistant",
                                                      "content": text},
                                 "finish_reason": None}],
                }
                last = {
                    "id": completion, "object": "chat.completion.chunk",
                    "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self._sse([f"data: {json.dumps(first)}\n\n",
                           f"data: {json.dumps(last)}\n\n",
                           "data: [DONE]\n\n"])
                return
            self._send(openai_response(text, model, prompt_tokens))

        def _anthropic(self, body: Dict[str, Any]) -> None:
            messages = anthropic_messages(body)
            model = str(body.get("model") or state["model"])
            text = self._chat(messages)
            prompt_tokens = sum(estimate_tokens(m["content"]) for m in messages)
            self._send(anthropic_response(text, model, prompt_tokens))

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
    parser.add_argument("--trace", default="",
                        help="append one JSON line per Session run to this file")
    args = parser.parse_args(argv)

    if args.demo and args.backend:
        print("--demo and --backend are alternatives; pick one.")
        return 2
    if not args.demo and not args.backend:
        print("No model backend is loaded. Pass --demo to exercise the API shape,")
        print("or --backend module:attribute for a real chat callable or Session.")
        return 2

    if args.demo:
        chat = echo_chat
    else:
        try:
            chat = load_backend(args.backend)
        except ServeError as e:
            print(f"cannot load the backend: {e}")
            return 2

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
