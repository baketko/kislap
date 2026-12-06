"""Kaggle legacy REST client (stdlib only).

Why not the official CLI: kaggle-cli v2 needs ``rpds-py`` (Rust) which cannot
build on this device. The legacy REST API is alive and works with the same
``KGAT_`` token, so we drive it directly. Verified facts (2026-11):

- ``Authorization: Bearer <KGAT_...>`` authenticates on ``/api/v1/*`` and is
  enforced (invalid token -> 401).
- ``POST /api/v1/kernels/push`` takes a **JSON body** with camelCase fields
  (KernelPushRequest), not multipart.
- ``GET /api/v1/kernels/status?userName=&kernelSlug=`` -> ``{"status": ...}``
- ``GET /api/v1/kernels/output?userName=&kernelSlug=`` ->
  ``{"files": [{"fileName", "url", ...}], "log": "..."}``; output file URLs
  download without auth, the log text comes inline.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

DEFAULT_BASE_URL = "https://www.kaggle.com"

# Errors that can only happen *before* a byte of the request is written.
# Retrying a non-idempotent POST is safe for these and unsafe for anything
# else: a timeout or a reset after the body was sent leaves the server's
# action unknown, and a second push would create a second kernel version
# (audit P9).
NEVER_SENT_ERRORS = (ConnectionRefusedError, socket.gaierror, socket.herror)


def _never_sent(exc: BaseException) -> bool:
    """True when the failure provably happened before the request was sent."""
    if isinstance(exc, urllib.error.URLError):
        exc = getattr(exc, "reason", exc)
    return isinstance(exc, NEVER_SENT_ERRORS)


class KaggleApiError(Exception):
    pass


@dataclass
class KaggleApi:
    token: str
    base_url: str = DEFAULT_BASE_URL
    timeout: float = 60.0
    max_retries: int = 3
    retry_base_delay: float = 1.0

    # ---- plumbing --------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, str]] = None,
        json_body: Optional[dict] = None,
        auth: bool = True,
        timeout: Optional[float] = None,
        idempotent: bool = True,
    ) -> Dict[str, Any]:
        """Call ``_request_once`` with retries on transient failures only.

        Transient = connection/SSL errors and HTTP 5xx/429. 4xx never retries.

        ``idempotent=False`` is for requests with a side effect on the server
        (the kernel push). For those only failures that provably happened
        *before* the request was sent are retried: once the bytes are on the
        wire, the server may have acted, and a blind retry creates a second
        version that runs a second job (audit P9).
        """
        last: Optional[KaggleApiError] = None
        delay = self.retry_base_delay
        attempts = max(1, self.max_retries)
        for attempt in range(attempts):
            try:
                return self._request_once(
                    method, path, params=params, json_body=json_body,
                    auth=auth, timeout=timeout,
                )
            except KaggleApiError as e:
                msg = str(e)
                transient = (
                    msg.startswith("unreachable")
                    or msg.startswith("HTTP 5")
                    or msg.startswith("HTTP 429")
                )
                if not transient:
                    raise
                if not idempotent and not msg.startswith("unreachable-unsent:"):
                    raise KaggleApiError(
                        f"{msg} (not retried: {method} {path} is not idempotent "
                        f"and the request may already have been applied)"
                    ) from e
                last = e
                if attempt + 1 < attempts:
                    time.sleep(delay)
                    delay = min(delay * 2.0, 10.0)
        raise last or KaggleApiError("request failed")

    def _request_once(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Dict[str, str]] = None,
        json_body: Optional[dict] = None,
        auth: bool = True,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        url = self.base_url.rstrip("/") + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        data = json.dumps(json_body).encode("utf-8") if json_body is not None else None
        headers = {"Accept": "application/json", "User-Agent": "kislap/0.0.1"}
        if auth:
            headers["Authorization"] = f"Bearer {self.token}"
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                body = resp.read()
        except urllib.error.HTTPError as e:
            detail = e.read(500).decode("utf-8", "replace")
            raise KaggleApiError(f"HTTP {e.code} {detail}") from e
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            OSError,
            http.client.HTTPException,
        ) as e:
            # Covers RemoteDisconnected, resets, SSL EOF, timeouts — all
            # transient. ``http.client.HTTPException`` matters here:
            # ``IncompleteRead`` is an HTTPException, NOT an OSError, so a
            # truncated API response (very likely on the phone's proxy)
            # used to escape the retry path entirely.
            #
            # The prefix separates "never left the device" from "may have
            # been applied": only the former is safe to retry for a request
            # with server-side effects (P9).
            kind = "unreachable-unsent" if _never_sent(e) else "unreachable-sent"
            raise KaggleApiError(
                f"{kind}: {type(e).__name__}: {e}"
            ) from e
        if not body:
            return {}
        try:
            return json.loads(body)
        except json.JSONDecodeError as e:
            raise KaggleApiError(f"unreachable-sent: bad json ({e})") from e

    def _fetch_bytes(self, url: str, timeout: Optional[float] = None) -> bytes:
        last: Optional[Exception] = None
        attempts = max(1, self.max_retries)
        for attempt in range(attempts):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "kislap/0.0.1"})
                with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError as e:
                if 400 <= e.code < 500:
                    raise KaggleApiError(f"download failed: {e}") from e
                last = e
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                OSError,
                http.client.HTTPException,
            ) as e:
                last = e
            if attempt + 1 < attempts:
                time.sleep(min(1.0 * (attempt + 1), 5.0))
        raise KaggleApiError(f"download failed: {last}")

    def _head_matches(self, url: str, path: str,
                      probe_len: int = 1 << 16,
                      timeout: Optional[float] = None) -> bool:
        """True if the local file's head equals the remote's head.

        Used to decide whether a Range-resume is safe: a local file that does
        not share the remote's first bytes is a different file, not a partial
        download of this one.
        """
        with open(path, "rb") as fh:
            local_head = fh.read(probe_len)
        if not local_head:
            return False
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "kislap/0.0.1",
                "Range": f"bytes=0-{len(local_head) - 1}",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
            # Read exactly the probe length: a server that ignores the Range
            # and replies 200 would otherwise stream its whole body (a 554 MB
            # checkpoint) just to compare 64 KiB.
            return resp.read(len(local_head)) == local_head

    def _download_file(self, url: str, path: str,
                       timeout: Optional[float] = None) -> str:
        """Stream a URL to ``path``, resuming if the connection drops.

        A multi-hundred-megabyte checkpoint does not survive one phone
        connection: the first attempt at the 546 MB pilot checkpoint died
        with ``IncompleteRead`` after 7.7 MB. So the file is written
        incrementally and a retry asks for the **remaining bytes** with an
        HTTP ``Range`` header. Two guards keep a resume honest:

        - if the server ignores the range and replies ``200`` (the whole
          body), the file is rewritten from scratch rather than silently
          corrupted;
        - before resuming, the local head is compared against the remote
          head — a same-named but different file (an older kernel version's
          output) is rewritten from scratch instead of spliced.
        """
        attempts = max(1, self.max_retries)
        last: Optional[Exception] = None
        for attempt in range(attempts):
            offset = os.path.getsize(path) if os.path.exists(path) else 0
            try:
                if offset:
                    # Resuming assumes the local file is a **prefix of the
                    # same remote file**. A stale output under the same name
                    # (an older kernel version's parity fixture, say) is not:
                    # Range-resuming onto it splices two different files
                    # together — silent corruption, found live when the v2
                    # parity download appended to the v1 fixture. A 64 KiB
                    # head comparison is a cheap, decisive guard; any probe
                    # problem falls back to a safe fresh download.
                    try:
                        prefix_ok = self._head_matches(url, path, timeout=timeout)
                    except Exception:  # noqa: BLE001
                        prefix_ok = False
                    if not prefix_ok:
                        offset = 0
                headers = {"User-Agent": "kislap/0.0.1"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                    status = getattr(resp, "status", None) or resp.getcode()
                    resumed = offset > 0 and status == 206
                    mode = "ab" if resumed else "wb"
                    expected = resp.headers.get("Content-Length")
                    expected_len = int(expected) if expected and expected.isdigit() else None
                    written = 0
                    with open(path, mode) as fh:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            fh.write(chunk)
                            written += len(chunk)
                    # A truncated body looks like a clean EOF to a plain
                    # read, so the announced length is checked explicitly:
                    # a short read must trigger the resume, not be accepted
                    # as a complete file.
                    if expected_len is not None and written != expected_len:
                        raise http.client.IncompleteRead(
                            f"expected {expected_len} bytes, received {written}"
                        )
                return path
            except urllib.error.HTTPError as e:
                if e.code == 416:
                    # "Requested range not satisfiable": the local file is at
                    # least as large as the remote one — a stale same-named
                    # output, or an errored kernel run that produced less
                    # than the previous version. The local bytes are not a
                    # usable resume base: delete and retry from scratch
                    # instead of giving up on the file.
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                    last = e
                elif 400 <= e.code < 500:
                    raise KaggleApiError(f"download failed: {e}") from e
                else:
                    last = e
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                OSError,
                http.client.HTTPException,
            ) as e:
                last = e
            if attempt + 1 < attempts:
                time.sleep(min(1.0 * (attempt + 1), 5.0))
        raise KaggleApiError(f"download failed: {last}")

    # ---- kernels ---------------------------------------------------------

    def push_kernel(self, metadata: Dict[str, Any], code: str) -> Dict[str, Any]:
        """Create/update a kernel version from our metadata dict + code text.

        Not idempotent: every successful push is a new version that will be
        scheduled and run. See ``_request`` — an ambiguous failure is raised,
        never retried.

        Returns whatever the push endpoint returns (it may be empty).
        """
        body = {
            "id": None,
            "slug": metadata["id"],
            "newTitle": metadata["title"],
            "text": code,
            "language": metadata.get("language", "python"),
            "kernelType": metadata.get("kernel_type", "script"),
            "isPrivate": bool(metadata.get("is_private", True)),
            "enableGpu": bool(metadata.get("enable_gpu", False)),
            "enableTpu": bool(metadata.get("enable_tpu", False)),
            "enableInternet": bool(metadata.get("enable_internet", True)),
            "datasetDataSources": list(metadata.get("dataset_sources", [])),
            "competitionDataSources": list(metadata.get("competition_sources", [])),
            "kernelDataSources": list(metadata.get("kernel_sources", [])),
            "modelDataSources": list(metadata.get("model_sources", [])),
            "categoryIds": [],
        }
        return self._request(
            "POST", "/api/v1/kernels/push", json_body=body, idempotent=False
        )

    def kernel_status(self, owner: str, slug: str) -> Dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/kernels/status",
            params={"userName": owner, "kernelSlug": slug},
        )

    def kernel_output(self, owner: str, slug: str) -> Dict[str, Any]:
        """Every output file of a kernel, following the API's pagination.

        ``/api/v1/kernels/output`` returns one page of files and a
        ``nextPageToken`` when there are more. Reading only the first page
        silently loses every file after it — which is exactly what a
        multi-file kernel (a checkpoint *and* a log) produces. So the
        pages are walked to the end and the files are concatenated.
        """
        files: List[Dict[str, Any]] = []
        log = ""
        page_token: Optional[str] = None
        seen_tokens = set()
        while True:
            params: Dict[str, str] = {"userName": owner, "kernelSlug": slug}
            if page_token:
                params["pageToken"] = page_token
            page = self._request("GET", "/api/v1/kernels/output", params=params)
            if not isinstance(page, dict):
                raise KaggleApiError("unexpected output response: not an object")
            if page.get("log") and not log:
                log = page["log"]
            for item in page.get("files") or []:
                if not isinstance(item, dict):
                    raise KaggleApiError(f"unexpected file entry: {type(item).__name__}")
                url = item.get("url")
                name = item.get("fileName")
                if not url or not name:
                    # The other Kaggle listing shape is {"name", ...} with
                    # no URL. Silently skipping it would look like a
                    # successful download of an incomplete artifact set.
                    raise KaggleApiError(
                        f"unexpected file entry (no fileName/url): {sorted(item)}")
                files.append({"fileName": name, "url": url})
            page_token = page.get("nextPageToken") or None
            if not page_token:
                break
            if page_token in seen_tokens:
                raise KaggleApiError(
                    f"output pagination loop: token {page_token!r} repeated")
            seen_tokens.add(page_token)
        return {"files": files, "log": log}

    def download_output(self, owner: str, slug: str, dest_dir: str) -> List[str]:
        """Download all output files + the kernel log into ``dest_dir``."""
        response = self.kernel_output(owner, slug)
        os.makedirs(dest_dir, exist_ok=True)
        written: List[str] = []
        # Write the log first: it is the most diagnostic artifact, and a big
        # output file failing mid-download must not cost us the log.
        log = response.get("log")
        if log:
            log_path = os.path.join(dest_dir, f"{slug}.log")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(log)
            written.append(log_path)
        for item in response.get("files") or []:
            name = item.get("fileName") or "unnamed"
            url = item.get("url")
            if not url:
                continue
            safe = os.path.basename(name)  # never allow path traversal
            if not safe:
                continue
            path = os.path.join(dest_dir, safe)
            self._download_file(url, path)
            written.append(path)
        return written
