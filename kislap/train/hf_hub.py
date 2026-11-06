"""Hugging Face Hub helper (stdlib only): whoami, create repo, upload files.

Publish the chosen tokenizer, checkpoints, datasets and the final model so
Kaggle/Colab kernels can pull them.

Endpoints (verified against huggingface_hub + live API):
- GET  /api/whoami-v2                              -> {"name": ...}
- POST /api/repos/create  {"type": ..., "name": ..., "private": bool}
- POST /api/{type}s/{repo_id}/upload/{revision}    multipart (file, path)
"""
from __future__ import annotations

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

    def create_repo(
        self, repo_id: str, repo_type: str = "model", private: bool = True
    ) -> Dict[str, Any]:
        """Create a repo. 409 (already exists) is treated as success."""
        payload = {"type": repo_type, "name": repo_id, "private": bool(private)}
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
    ) -> Dict[str, Any]:
        plural = "datasets" if repo_type == "dataset" else "models"
        path = f"/api/{plural}/{repo_id}/upload/{revision}"
        fields: Dict[str, str] = {}
        if path_in_repo:
            fields["path"] = path_in_repo
        body, ctype = multipart_body(fields, [("file", filename, content)])
        return self._request("POST", path, data=body, content_type=ctype)
