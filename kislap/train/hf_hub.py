"""Hugging Face Hub helper (stdlib only): whoami, create repo, upload files.

Publish the chosen tokenizer, checkpoints, datasets and the final model so
Kaggle/Colab kernels can pull them.

Endpoints (verified against huggingface_hub + live API, 2026-11):
- GET  /api/whoami-v2                              -> {"name": ...}
- POST /api/repos/create  {"type": ..., "name": ..., "private": bool}
- POST /api/{type}s/{repo_id}/commit/{revision}     NDJSON (see upload_file)

The old ``/upload/`` route returns 404 now, and a plain JSON
``{"operations": [...]}`` body to ``/commit/`` is silently accepted but
commits nothing — the payload must be newline-delimited JSON.
"""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

DEFAULT_ENDPOINT = "https://huggingface.co"


class HfHubError(Exception):
    pass


def multipart_body(
    fields: Dict[str, str], files: Sequence[Tuple[str, str, bytes]]
) -> Tuple[bytes, str]:
    """Build a multipart/form-data body. files: (field, filename, content)."""
    boundary = "----kislap" + uuid.uuid4().hex
    out = bytearray()
    for k, v in fields.items():
        out += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
        ).encode()
    for name, filename, content in files:
        out += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\nContent-Type: application/octet-stream\r\n\r\n'
        ).encode()
        out += content + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


@dataclass
class HfHub:
    token: str
    endpoint: str = DEFAULT_ENDPOINT
    timeout: float = 120.0
    max_retries: int = 3
    retry_base_delay: float = 1.0
    max_inline_bytes: int = 24 * 1024 * 1024

    def __post_init__(self) -> None:
        self._cached_username: Optional[str] = None

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[dict] = None,
        data: Optional[bytes] = None,
        content_type: Optional[str] = None,
        allow_status: Sequence[int] = (),
    ) -> Dict[str, Any]:
        url = self.endpoint.rstrip("/") + path
        headers = {
            "Authorization": f"Bearer {self.token}",
            "User-Agent": "kislap/0.0.1",
        }
        body = None
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        elif data is not None:
            body = data
            if content_type:
                headers["Content-Type"] = content_type
        last: Optional[HfHubError] = None
        delay = self.retry_base_delay
        attempts = max(1, self.max_retries)
        for attempt in range(attempts):
            try:
                req = urllib.request.Request(url, data=body, method=method, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    if not raw:
                        return {}
                    try:
                        return json.loads(raw)
                    except json.JSONDecodeError:
                        return {"raw": raw.decode("utf-8", "replace")}
            except urllib.error.HTTPError as e:
                detail = e.read(500).decode("utf-8", "replace")
                if e.code in allow_status:
                    return {"status": e.code, "detail": detail}
                if e.code in (429, 500, 502, 503, 504):
                    last = HfHubError(f"HTTP {e.code} {detail}")
                else:
                    raise HfHubError(f"HTTP {e.code} {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = HfHubError(f"unreachable: {type(e).__name__}: {e}")
            if attempt + 1 < attempts:
                time.sleep(delay)
                delay = min(delay * 2.0, 10.0)
        raise last or HfHubError("request failed")

    # ---- public API -----------------------------------------------------

    def whoami(self) -> Dict[str, Any]:
        return self._request("GET", "/api/whoami-v2")

    def username(self) -> str:
        if self._cached_username is None:
            self._cached_username = str(self.whoami().get("name") or "")
        return self._cached_username

    def create_repo(
        self, repo_id: str, repo_type: str = "model", private: bool = True
    ) -> Dict[str, Any]:
        """Create a repo. 409 (already exists) is treated as success.

        The API takes the bare repo *name*; the owner comes from the token.
        A foreign prefix is passed as ``organization``.
        """
        parts = [p for p in repo_id.split("/") if p]
        if not parts:
            raise HfHubError("empty repo_id")
        name = parts[-1]
        payload: Dict[str, Any] = {
            "type": repo_type,
            "name": name,
            "private": bool(private),
        }
        if len(parts) > 1 and parts[0].lower() != self.username().lower():
            payload["organization"] = parts[0]
        return self._request(
            "POST", "/api/repos/create", json_body=payload, allow_status=(409,)
        )

    def upload_file(
        self,
        repo_id: str,
        filename: str,
        content: bytes,
        *,
        repo_type: str = "model",
        revision: str = "main",
        path_in_repo: Optional[str] = None,
        commit_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Commit one file via the commit API (base64-inline).

        Notes (2026 API): the old ``/upload/`` route is gone; ``/commit/``
        requires the canonical owner case for POSTs. Files above
        ``max_inline_bytes`` need the LFS preupload flow (not implemented yet).
        """
        if len(content) > self.max_inline_bytes:
            raise HfHubError(
                f"file too large for inline commit ({len(content)} bytes); "
                "LFS flow not implemented yet"
            )
        parts = [p for p in repo_id.split("/") if p]
        if len(parts) == 2 and parts[0].lower() == self.username().lower():
            repo_id = f"{self.username()}/{parts[1]}"  # canonical owner case
        plural = "datasets" if repo_type == "dataset" else "models"
        path = path_in_repo or filename
        # The commit API speaks NDJSON: a header line, then one line per file.
        # (A plain JSON {"operations": [...]} body is silently ignored -> empty commit!)
        lines = [
            json.dumps(
                {
                    "key": "header",
                    "value": {
                        "summary": commit_summary or f"kislap: add {path}",
                        "description": "",
                    },
                }
            ),
            json.dumps(
                {
                    "key": "file",
                    "value": {
                        "content": base64.b64encode(content).decode("ascii"),
                        "path": path,
                        "encoding": "base64",
                    },
                }
            ),
        ]
        body = ("\n".join(lines) + "\n").encode("utf-8")
        return self._request(
            "POST",
            f"/api/{plural}/{repo_id}/commit/{revision}",
            data=body,
            content_type="application/x-ndjson",
        )
