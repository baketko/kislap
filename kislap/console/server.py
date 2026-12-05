"""Kislap Console — local web UI for credentials and connectivity tests.

Binds 127.0.0.1 only. Serves a small HTML page plus a JSON API. **Every
``/api/*`` call requires the per-launch token** (``X-Kislap-Token``); the page
receives it in the URL fragment, which browsers never send to a server. A
loopback bind is not authorization: any other app on the phone can reach
127.0.0.1, so without the token it could overwrite or delete credentials.

    GET  /api/status          -> configured credentials (names/lengths only)
    POST /api/credential      -> {"name": str, "value": str}
    POST /api/delete          -> {"name": str}
    POST /api/test            -> {"name": "nim"|"kaggle"|"huggingface"}
    POST /api/import_nim      -> pull the NIM key from opencode's credential store
"""
from __future__ import annotations

import base64
import hmac
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

from kislap import nim
from kislap.console.vault import Vault

MAX_BODY = 64 * 1024
KAGGLE_TEST_URL = "https://www.kaggle.com/api/v1/datasets/list?page=1&pageSize=1"
HF_WHOAMI_URL = "https://huggingface.co/api/whoami-v2"

#: Per-client rate limit (OWASP A04). The console is small, but a flood of
#: credential tests (each an outbound HTTP call) would otherwise be free.
CONSOLE_RATE_LIMIT = 60
CONSOLE_RATE_WINDOW = 60.0
CONSOLE_RATE_BURST = 20


class _RateLimiter:
    """A token bucket per client (the same shape the serve layer uses)."""

    def __init__(self, limit: int, window: float, burst: int) -> None:
        self.limit = float(limit)
        self.window = float(window)
        self.burst = float(burst)
        self._buckets: Dict[str, Tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, last = self._buckets.get(key, (self.burst, now))
            tokens = min(self.burst,
                         tokens + (now - last) * (self.limit / self.window))
            if tokens < 1.0:
                self._buckets[key] = (tokens, now)
                return False
            self._buckets[key] = (tokens - 1.0, now)
            return True

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kislap Console</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 760px;
         padding: 0 1rem; background:#101418; color:#e8eaed; }
  h1 { font-size: 1.35rem; }
  h2 { font-size: 1.05rem; margin-top: 0; }
  .card { background:#171c22; border:1px solid #263039; border-radius:10px;
          padding:1rem 1.2rem; margin:1rem 0; }
  label { display:block; font-weight:600; margin-bottom:.3rem; }
  input { width:100%; padding:.5rem; border-radius:8px; border:1px solid #33404a;
          background:#0d1116; color:#e8eaed; box-sizing:border-box; }
  button { margin:.6rem .4rem 0 0; padding:.5rem .9rem; border-radius:8px; border:0;
           background:#2d7ff9; color:#fff; font-weight:600; cursor:pointer; }
  button.ghost { background:#22303c; }
  .muted { color:#9fb0be; font-size:.85rem; }
  .ok { color:#41d97b; } .bad { color:#ff6b6b; }
  code { background:#0d1116; padding:.1rem .3rem; border-radius:4px; }
  pre { background:#0d1116; padding:.7rem; border-radius:8px; overflow:auto; }
</style>
</head>
<body>
<h1>🌩️ Kislap Console</h1>
<p class="muted">Local-only credential vault (127.0.0.1). Values are stored at
<code>~/.kislap/vault.json</code> with 0600 permissions and never logged.</p>
<div class="card">
  <h2>NVIDIA NIM</h2>
  <p class="muted">Auto-import from opencode's credential store, or paste a key.</p>
  <button onclick="importNim()">Import from opencode</button>
  <button class="ghost" onclick="testCred('nim')">Test</button>
  <input id="nim" placeholder="nvapi-…" type="password">
  <button onclick="save('nvidia_nim_key','nim')">Save NIM key</button>
  <div id="nim-out" class="muted"></div>
</div>
<div class="card">
  <h2>Kaggle</h2>
  <p class="muted">Paste a <code>KGAT_…</code> token, or the contents of
  <code>kaggle.json</code>.</p>
  <input id="kaggle" placeholder="KGAT_…  (or kaggle.json contents)" type="password">
  <button onclick="save('kaggle','kaggle')">Save</button>
  <button class="ghost" onclick="testCred('kaggle')">Test</button>
  <div id="kaggle-out" class="muted"></div>
</div>
<div class="card">
  <h2>Hugging Face</h2>
  <input id="huggingface" placeholder="hf_…" type="password">
  <button onclick="save('huggingface','huggingface')">Save</button>
  <button class="ghost" onclick="testCred('huggingface')">Test</button>
  <div id="huggingface-out" class="muted"></div>
</div>
<div class="card">
  <h2>Status</h2>
  <pre id="status" class="muted">loading…</pre>
  <button class="ghost" onclick="refresh()">Refresh</button>
</div>
<script>
// The token arrives in the URL fragment (never sent to the server, never in a
// Referer); it is kept for the tab so a reload does not need the URL again.
const TOKEN = (() => {
  const m = location.hash.match(/token=([A-Za-z0-9_-]+)/);
  if (m) {
    sessionStorage.setItem('kislap_token', m[1]);
    history.replaceState(null, '', location.pathname);
    return m[1];
  }
  return sessionStorage.getItem('kislap_token') || '';
})();
async function api(path, payload) {
  const headers = {'X-Kislap-Token': TOKEN};
  if (payload) headers['Content-Type'] = 'application/json';
  const opts = payload
    ? {method:'POST', headers, body: JSON.stringify(payload)}
    : {headers};
  const r = await fetch(path, opts);
  if (r.status === 401) {
    show('status', {ok:false, error:'unauthorized — reopen the URL printed in the terminal'});
    throw new Error('unauthorized');
  }
  return r.json();
}
function show(id, data) {
  const el = document.getElementById(id);
  el.textContent = '';
  const span = document.createElement('span');
  span.className = data.ok ? 'ok' : 'bad';
  // textContent, not innerHTML: `detail` can come from a remote service's
  // error body, and this page must never turn that into markup.
  span.textContent = (data.ok ? '✓ ' : '✗ ') + (data.ok ? (data.detail || 'ok')
                                                       : (data.error || 'failed'));
  el.appendChild(span);
}
async function save(name, inputId) {
  const value = document.getElementById(inputId).value.trim();
  if (!value) { show(inputId + '-out', {ok:false, error:'empty value'}); return; }
  const r = await api('/api/credential', {name: name, value: value});
  show(inputId + '-out', r);
  refresh();
}
async function testCred(name) { show(name + '-out', await api('/api/test', {name: name})); }
async function importNim() {
  const r = await api('/api/import_nim', {});
  show('nim-out', r.ok ? {ok:true, detail:'imported ' + r.masked} : {ok:false, error:r.error});
  refresh();
}
async function refresh() {
  document.getElementById('status').textContent =
    JSON.stringify(await api('/api/status'), null, 2);
}
refresh();
</script>
</body>
</html>
"""


def api_status(state: Dict[str, Any]) -> Dict[str, Any]:
    vault: Vault = state["vault"]
    return {
        "ok": True,
        "version": "0.0.1",
        "credentials": vault.status(),
        "nim_in_opencode": bool(nim.key_from_opencode_db(state["opencode_db"])),
    }


def endpoint_import_nim(state: Dict[str, Any]) -> Dict[str, Any]:
    key = nim.key_from_opencode_db(state["opencode_db"])
    if not key:
        return {"ok": False, "error": "no NVIDIA key found in opencode store"}
    state["vault"].set("nvidia_nim_key", key)
    return {"ok": True, "saved": "nvidia_nim_key", "masked": nim.mask_key(key)}


def _nim_key(state: Dict[str, Any]) -> Optional[str]:
    return state["vault"].get("nvidia_nim_key") or nim.key_from_opencode_db(
        state["opencode_db"]
    )


def _test_nim(state: Dict[str, Any]) -> Dict[str, Any]:
    key = _nim_key(state)
    if not key:
        return {"ok": False, "error": "no key configured"}
    try:
        count = len(nim.NimClient(api_key=key, timeout=30).list_models())
    except nim.NimError as e:
        return {"ok": False, "error": f"nim: {e}"}
    return {"ok": True, "detail": f"{count} models available"}


def _test_kaggle(state: Dict[str, Any]) -> Dict[str, Any]:
    raw = state["vault"].get("kaggle")
    if not raw:
        return {"ok": False, "error": "no key configured"}
    headers: Dict[str, str] = {}
    parsed = None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        user, key = parsed.get("username"), parsed.get("key")
        if user and key:
            token = base64.b64encode(f"{user}:{key}".encode()).decode()
            headers["Authorization"] = f"Basic {token}"
        elif key:
            headers["Authorization"] = f"Bearer {key}"
        else:
            return {"ok": False, "error": "kaggle json missing key"}
    elif raw.startswith("KGAT_"):
        headers["Authorization"] = f"Bearer {raw}"
    elif ":" in raw:
        user, key = raw.split(":", 1)
        token = base64.b64encode(f"{user}:{key}".encode()).decode()
        headers["Authorization"] = f"Basic {token}"
    else:
        return {"ok": False, "error": "unrecognized kaggle credential format"}
    req = urllib.request.Request(KAGGLE_TEST_URL, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return {"ok": resp.status == 200, "detail": "kaggle auth ok"}
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"kaggle HTTP {e.code}"}
    except Exception as e:  # noqa: BLE001 - surface any connectivity error
        return {"ok": False, "error": f"kaggle unreachable: {type(e).__name__}"}


def _test_huggingface(state: Dict[str, Any]) -> Dict[str, Any]:
    token = state["vault"].get("huggingface")
    if not token:
        return {"ok": False, "error": "no key configured"}
    req = urllib.request.Request(
        HF_WHOAMI_URL, headers={"Authorization": f"Bearer {token}"}
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        name = data.get("name") or data.get("fullname") or "unknown"
        return {"ok": True, "detail": f"signed in as {name}"}
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"huggingface HTTP {e.code}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": f"huggingface unreachable: {type(e).__name__}"}


def endpoint_test(state: Dict[str, Any], name: str) -> Dict[str, Any]:
    if name == "nim":
        return _test_nim(state)
    if name == "kaggle":
        return _test_kaggle(state)
    if name == "huggingface":
        return _test_huggingface(state)
    return {"ok": False, "error": f"unknown credential: {name}"}


def create_server(
    vault: Optional[Vault] = None,
    host: str = "127.0.0.1",
    port: int = 8787,
    opencode_db: Optional[str] = None,
    token: Optional[str] = None,
) -> Tuple[ThreadingHTTPServer, Dict[str, Any]]:
    vault = vault or Vault()
    token = token or secrets.token_urlsafe(32)
    if len(token) < 16:
        raise ValueError("the console token must be at least 16 characters")
    state: Dict[str, Any] = {
        "vault": vault,
        "opencode_db": opencode_db or nim.OPENCODE_DB,
        "token": token,
        "limiter": _RateLimiter(CONSOLE_RATE_LIMIT, CONSOLE_RATE_WINDOW,
                                CONSOLE_RATE_BURST),
    }

    class Handler(BaseHTTPRequestHandler):
        server_version = "KislapConsole/0.0.1"

        def log_message(self, fmt, *args):  # quiet by design
            return

        # -- plumbing --
        def _host_ok(self) -> bool:
            """Reject requests whose Host is not this loopback server.

            Blocks DNS-rebinding: a page on evil.com re-resolving to 127.0.0.1
            would otherwise be treated as same-origin by the browser.
            """
            port = self.server.server_port
            allowed = {
                f"127.0.0.1:{port}",
                f"localhost:{port}",
                f"[::1]:{port}",
            }
            return (self.headers.get("Host") or "").strip().lower() in allowed

        def _origin_ok(self) -> bool:
            """Reject cross-site POSTs (CSRF) from other origins."""
            origin = self.headers.get("Origin")
            if origin is None:
                return True  # same-origin navigations omit it
            port = self.server.server_port
            allowed = {
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
                f"http://[::1]:{port}",
            }
            return origin.strip().lower() in allowed

        def _authorized(self) -> bool:
            """The per-launch token, compared in constant time.

            Loopback is not an authorization boundary on a phone: every app
            can connect to 127.0.0.1. The token is what makes the vault
            writable only by the browser tab the terminal opened.
            """
            provided = (self.headers.get("X-Kislap-Token") or "").encode("utf-8")
            expected = state["token"].encode("utf-8")
            return bool(provided) and hmac.compare_digest(provided, expected)

        def _send(self, obj: Any, code: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str, code: int = 200) -> None:
            body = html.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            # No external script/style/frame can load. Inline handlers are
            # allowed because the page uses them and has no markup sink left
            # (show() writes textContent).
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; connect-src 'self'; "
                "img-src data:; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Optional[Any]:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return None
            if length <= 0 or length > MAX_BODY:
                return None
            try:
                return json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return None

        # -- routes --
        def do_GET(self):
            if not self._host_ok():
                return self._send({"ok": False, "error": "bad host"}, 403)
            if self.path in ("/", "/index.html"):
                return self._send_html(INDEX_HTML)
            if not self._authorized():
                return self._send({"ok": False, "error": "unauthorized"}, 401)
            if self.path == "/api/status":
                return self._send(api_status(state))
            return self._send({"ok": False, "error": "not found"}, 404)

        def do_POST(self):
            if not self._host_ok():
                return self._send({"ok": False, "error": "bad host"}, 403)
            if not self._origin_ok():
                return self._send({"ok": False, "error": "cross-origin denied"}, 403)
            if not self._authorized():
                return self._send({"ok": False, "error": "unauthorized"}, 401)
            if not state["limiter"].allow(self.client_address[0]):
                return self._send({"ok": False, "error": "rate limit exceeded"},
                                  429)
            # Requiring JSON makes state-changing calls non-simple CORS
            # requests, so a cross-site <form>/fetch cannot forge them.
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return self._send(
                    {"ok": False, "error": "content-type must be application/json"}, 415
                )
            body = self._read_json()
            if body is None:
                return self._send({"ok": False, "error": "invalid json body"}, 400)
            route = self.path
            if route == "/api/credential":
                name, value = body.get("name"), body.get("value")
                if (
                    not isinstance(name, str)
                    or not name
                    or not isinstance(value, str)
                    or not value
                ):
                    return self._send(
                        {"ok": False, "error": "name and value required"}, 400
                    )
                state["vault"].set(name, value)
                return self._send({"ok": True, "saved": name})
            if route == "/api/delete":
                state["vault"].delete(str(body.get("name", "")))
                return self._send({"ok": True})
            if route == "/api/test":
                return self._send(endpoint_test(state, str(body.get("name", ""))))
            if route == "/api/import_nim":
                return self._send(endpoint_import_nim(state))
            return self._send({"ok": False, "error": "not found"}, 404)

    server = ThreadingHTTPServer((host, port), Handler)
    return server, state


def main(argv: Optional[list] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Kislap Console (local only)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--token", default=os.environ.get("KISLAP_CONSOLE_TOKEN", ""),
                        help="fixed token (default: a fresh random one per launch)")
    args = parser.parse_args(argv)
    server, state = create_server(host=args.host, port=args.port,
                                  token=args.token or None)
    print(f"Kislap Console on http://{args.host}:{args.port}/#token={state['token']}")
    print("  (the token is required on every /api call: X-Kislap-Token)")
    print("  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
