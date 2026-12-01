# Track 1 — Security audit

**Date:** 2026-12-01
**Scope:** `kislap/console/` (HTTP server + vault), `kislap/nim.py`, `kislap/core/mcp.py`,
`kislap/core/tools.py`, `kislap/sandbox/` (T0), `kislap/train/jobs.py` (bundler),
`scripts/` entry points.
**Method:** every file in scope was read in full; claims were checked by running the
code (the console tests start a real server on an ephemeral port). Findings that were
fixed carry the regression test that pins them.

---

## Trust model

| Thing | Trust |
|---|---|
| The phone's user, the repo's own code | trusted |
| Another app on the same phone | **untrusted** — can connect to `127.0.0.1` |
| A web page in any browser | **untrusted** — can attempt CSRF / DNS rebinding |
| Model output | **untrusted** — may contain markup, control tokens, tool calls |
| MCP server responses, HTTP error bodies, dataset text | **untrusted** |
| Credentials in `~/.kislap/vault.json` | secret; never logged, never in git |

The key correction this audit made: **a loopback bind is not an authorization
boundary.** On a desktop, `127.0.0.1` is roughly "this machine"; on Android every
installed app shares the loopback interface, so the console API was reachable by any
of them.

---

## Findings

| ID | Severity | Finding | Status |
|---|---|---|---|
| **S1** | **high** | Console API had **no authentication**; any local app could overwrite or delete every credential | **fixed** |
| **S2** | **medium** | `innerHTML` rendered server-provided `detail` (which can echo a remote error body) → markup injection in the origin that holds the vault UI | **fixed** |
| **S3** | medium | No CSP / `nosniff` / `no-store` on console responses | **fixed** |
| **S4** | low | The bundler `exec`s bundled kernel source in-process | accepted, documented |
| **S5** | low | The stdio MCP transport spawns a configured command | accepted by design |
| **S6** | low | A hand-edited vault could return a non-string as a credential (dict into an HTTP header) | **fixed** |
| **S7** | low | Vault is not encrypted at rest | accepted (M0 guarantee is 0600) |
| **S8** | info | No SSRF: every outbound URL is a fixed constant | verified |
| **S9** | info | Secrets are not logged; NIM errors carry status, not the key | verified |
| **S10** | low | `/api/status` reveals credential **names and lengths** | accepted (now token-gated) |
| **S11** | info | No rate limit on the token | non-issue (256-bit, constant-time compare) |
| **S12** | low | `preexec_fn` in T0 is not thread-safe | open, noted |

---

## S1 — Console had no authentication (high, fixed)

**Evidence (before):** `create_server` built a handler with `_host_ok` and
`_origin_ok` only. `POST /api/credential` wrote to the vault with no credential of
its own. The tests themselves connected without any token and succeeded.

**Impact:** any app on the phone (or a `curl` from another shell) could replace the
Kaggle/HF/NIM keys with its own, or delete them. The vault's 0600 permissions do not
help: the console process is the one doing the write, with the user's authority.

**Fix:**

- `create_server(..., token=None)` generates `secrets.token_urlsafe(32)` per launch
  (a fixed token is allowed via `--token` / `KISLAP_CONSOLE_TOKEN` for scripts, and
  must be at least 16 characters).
- Every `/api/*` request must send `X-Kislap-Token`; the comparison is
  `hmac.compare_digest` over bytes, so it does not leak timing.
- The page receives the token in the **URL fragment** (`/#token=…`), which browsers
  never send to the server and never include in `Referer`; the script moves it to
  `sessionStorage` and strips it from the address bar.
- Check order is host → origin → token → content-type; an unauthenticated request
  gets `401` before its body is parsed.

**Regression tests:** `tests/test_console_server.py` —
`test_the_api_requires_the_token`, `test_a_wrong_token_is_rejected`,
`test_a_write_without_the_token_is_rejected`, `test_a_short_fixed_token_is_refused`,
`test_the_page_does_not_contain_the_token`, `test_the_status_response_does_not_leak_the_token`.

---

## S2 — `innerHTML` with a remote-controlled string (medium, fixed)

**Evidence (before):** `show()` did
`el.innerHTML = '…' + (data.detail || 'ok') + '…'`, and `detail` can be built from a
service's error text (`f"nim: {e}"`, `f"kaggle unreachable: …"`).

**Impact:** markup injected into the console origin. That origin is where the user
pastes credentials, so a script there could read the inputs and POST them elsewhere.
The CSP did not exist, so nothing else mitigated it.

**Fix:** `show()` now creates a `<span>` and assigns `textContent`; there is no
markup sink left in the page. The page is also served with
`default-src 'none'; connect-src 'self'`, so even a hypothetical sink could not
exfiltrate to another host.

**Regression test:** the page contains no `innerHTML` assignment
(`tests/test_console_security.py::test_the_page_has_no_markup_sink`).

---

## S3 — Missing response hardening (medium, fixed)

`_send` / `_send_html` now set:

- `Cache-Control: no-store` (a credential page must not land in a cache),
- `X-Content-Type-Options: nosniff`,
- `Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline';
  script-src 'unsafe-inline'; connect-src 'self'; img-src data:; base-uri 'none';
  form-action 'none'`.

`script-src 'unsafe-inline'` is deliberate: the page uses inline `onclick`
handlers. The alternative (a nonce plus `addEventListener`) is a refactor, not a
security requirement, once S2 removed the markup sink. External script loading is
blocked either way.

**Regression test:** `test_security_headers_are_set`.

---

## S4 — `exec` in the bundler (low, accepted)

`kislap/train/jobs.py:190` installs bundled modules with
`exec(compile(_src, "<bundle:%s>" % _name, "exec"), _m.__dict__)`. This runs the
repo's own modules in the bundling process (on the phone) to produce the Kaggle
kernel.

**Why it is low:** the input is the local repo, which the same user already trusts;
an attacker who can add a module to the repo can run code directly. `bundle_sources`
also enforces path containment and scans for secrets (audit P8).

**Residual risk:** bundling has import-time side effects, and a future
"bundle this downloaded kernel" feature would turn it into remote code execution.
The guard is a rule: **`bundle_sources` may only read files from this repository.**
Recorded here so the rule survives.

---

## S5 — stdio MCP spawns a command (low, accepted by design)

`kislap/core/mcp.py` starts `subprocess.Popen([command, *args])` for the stdio
transport. The command comes from the caller's configuration, never from model
output. The model can call **tools**, not choose the server binary. If a future
feature lets the model add an MCP server, that is arbitrary code execution and needs
an explicit user confirmation — noted as a design constraint.

---

## S6 — Vault returned non-strings (low, fixed)

A hand-edited `vault.json` with `{"kaggle": {"key": "…"}}` made `Vault.get` return a
dict, which `_test_kaggle` would then pass to string operations, and `status()`
called `len()` on it. `get` now returns a value only if it is a `str`; `status`
reports length 0 for anything else and skips non-string names.

**Regression test:** `tests/test_vault.py::test_a_hand_edited_non_string_is_not_a_credential`.

---

## S7 — Vault at rest (low, accepted)

`~/.kislap/vault.json` is 0600 in a 0700 directory, written atomically
(`mkstemp` + `os.replace`), and `status()` never returns values. It is **not**
encrypted: on Android the file lives in app-private storage, so another app cannot
read it; a device backup or a rooted shell can. Encryption at rest is a later
upgrade, and the docstring says so rather than implying it exists.

---

## S8–S11 — Verified non-findings

- **No SSRF.** `_test_kaggle`, `_test_huggingface` and `_test_nim` use fixed
  constants (`KAGGLE_TEST_URL`, `HF_WHOAMI_URL`, `nim.DEFAULT_BASE_URL`); the
  request body only chooses *which* fixed check runs (`endpoint_test` whitelists
  `nim` / `kaggle` / `huggingface`). No user-supplied URL reaches `urlopen`.
- **No secret logging.** The console silences `log_message`; `NimError` carries the
  HTTP status and the API's message, not the key; `mask_key` is the only rendering
  of a key, and it keeps the last four characters.
- **Token strength.** 32 random bytes (256 bits) from `secrets`, compared in
  constant time. A rate limit would not change the guessability; it is not needed.
- **Status metadata.** Credential names and lengths are visible to the token
  holder only. Lengths are a weak fingerprint and are kept because the UI shows
  them; dropping them is a one-line change if that changes.

---

## S12 — T0 `preexec_fn` (low, open)

`kislap/sandbox/t0.py` uses `subprocess.run(..., preexec_fn=...)` to set rlimits.
`preexec_fn` is documented as unsafe in the presence of threads (it runs between
`fork` and `exec`). The sandbox is currently used from single-threaded CLI paths, so
there is no deadlock today; a future threaded server must not call it from a worker
thread. The fix, when needed, is `os.posix_spawn` with `setrlimit` in the child or a
tiny launcher process.

---

## OWASP Top 10 (2021) coverage

| Category | Where it applies | Result |
|---|---|---|
| A01 Broken access control | console API | **S1 fixed** (token); sandbox tiers deny network at T0 |
| A02 Cryptographic failures | vault at rest, TLS | TLS verified by `urllib`; vault plaintext by design (S7) |
| A03 Injection | console HTML, tool args, MCP headers | **S2 fixed**; tool args are typed, flat, parsed as JSON; header collisions rejected (audit F10) |
| A04 Insecure design | bundler `exec` (S4), MCP spawn (S5) | documented constraints |
| A05 Security misconfiguration | response headers | **S3 fixed** |
| A06 Vulnerable components | stdlib only | no third-party runtime deps on-device |
| A07 Auth failures | console token | **S1 fixed** |
| A08 Data integrity | HF commit provenance | parentCommit + sha256 (P1/P2) |
| A09 Logging failures | console, NIM | no secrets logged; console quiet |
| A10 SSRF | connectivity tests | fixed URLs only (S8) |

---

## What this audit did **not** cover

- The Kaggle/Colab kernels themselves (they run on someone else's host; secrets
  arrive through Kaggle's secret store, not the repo).
- The OpenCode credential database's own permissions (`nim.key_from_opencode_db`
  reads it read-only; its security is OpenCode's).
- Network-level attacks on the phone (a malicious proxy can see plaintext HTTP;
  every credential-bearing call in scope is HTTPS).

## Regression tests added

- `tests/test_console_server.py` — token required on read and write, wrong token,
  short token, token not leaked into the page or the status body, security headers.
- `tests/test_console_security.py` — the page has no `innerHTML` sink and no
  external script/style references; the CSP is present.
- `tests/test_vault.py` — non-string values are not credentials.
