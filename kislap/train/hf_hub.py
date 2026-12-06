"""Hugging Face Hub helper (stdlib only): whoami, create repo, upload files.

Publish the chosen tokenizer, checkpoints, datasets and the final model so
Kaggle/Colab kernels can pull them.

Endpoints (verified against huggingface_hub + live API, 2026-11):
- GET  /api/whoami-v2                                -> {"name": ...}
- POST /api/repos/create  {"type": ..., "name": ..., "private": bool}
- POST /api/{type}s/{repo_id}/preupload/{revision}   -> the server picks the mode
- POST /{repo_id}.git/info/lfs/objects/batch         -> the LFS upload action
- PUT  <action href>                                 -> the bytes, streamed
- POST /api/{type}s/{repo_id}/commit/{revision}      NDJSON (see upload_path)
- GET  /api/{type}s/{repo_id}/revision/{revision}    -> the parent commit sha

The old ``/upload/`` route returns 404 now, and a plain JSON
``{"operations": [...]}`` body to ``/commit/`` is silently accepted but
commits nothing — the payload must be newline-delimited JSON.

**Large files (the LFS path).** A checkpoint is ~1.1 GB and a uint16 shard is
200 MB; base64-inlining either of them would need 1.5–2.7 GB of phone memory.
The server decides the storage mode: ``preupload`` is asked first, and if it
answers ``"lfs"`` the bytes are hashed, offered to the LFS batch endpoint,
**streamed** to the returned URL, and committed as an ``lfsFile`` operation.
Nothing larger than one chunk is ever held in memory.

**Provenance.** Every commit names its ``parentCommit``, read from the
revision API. Without it a commit is parentless, so two writers can land on
the same branch and the later one silently wins (audit P2). A retried commit
therefore carries the same parent and the same tree - a duplicate is a
content-identical extra commit, never a lost write.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

DEFAULT_ENDPOINT = "https://huggingface.co"

# The LFS basic transfer wants the whole object; the client streams it.
CHUNK_BYTES = 1 << 20
# The preupload endpoint wants a sample of the file (upstream sends 512).
SAMPLE_BYTES = 512
# The git-lfs media type, required on the batch call.
LFS_MEDIA_TYPE = "application/vnd.git-lfs+json"


class HfHubError(Exception):
    pass


class _DropAuthOnHostChange(urllib.request.HTTPRedirectHandler):
    """Follow a ``resolve/`` redirect without forwarding the bearer token.

    ``resolve/<rev>/<path>`` answers 302 to a pre-signed storage URL on
    another host. Forwarding ``Authorization`` there makes S3 reject the
    request ("only one auth mechanism"), and a Hub token on a third-party
    host is a leak even when the request succeeds.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_host = urllib.parse.urlsplit(req.full_url).netloc
            if urllib.parse.urlsplit(newurl).netloc != old_host:
                new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_DropAuthOnHostChange)


def open_stream(url: str, headers: Optional[Dict[str, str]] = None,
                timeout: float = 600.0):
    """Open a URL, dropping the token if the redirect crosses hosts."""
    req = urllib.request.Request(url, headers=dict(headers or {}))
    return _OPENER.open(req, timeout=timeout)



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


def sha256_file(path: str) -> Tuple[str, int, bytes]:
    """``(hex_digest, size, first_512_bytes)`` of a file, streamed.

    The file is read in chunks, so a 2 GB shard costs 1 MB of memory.
    """
    digest = hashlib.sha256()
    size = 0
    sample = b""
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(CHUNK_BYTES)
            if not chunk:
                break
            if not sample:
                sample = chunk[:SAMPLE_BYTES]
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size, sample


def git_blob_oid(content: bytes) -> str:
    """The git blob sha1 of ``content`` — how the Hub identifies a regular file."""
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def _plural(repo_type: str) -> str:
    return "datasets" if repo_type == "dataset" else "models"


class _Source:
    """One file to commit: a repo path, a size, a hash, and a byte stream.

    The size and the hash are fixed **before** ``preupload``, so the mode the
    server picks and the commit that follows describe the same bytes. A
    retry reopens the file instead of rewinding a failed stream.
    """

    repo_path: str = ""
    size: int = 0
    sha256: str = ""
    sample: bytes = b""

    def open(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def chunks(self) -> Iterator[bytes]:
        with self.open() as fh:
            while True:
                chunk = fh.read(CHUNK_BYTES)
                if not chunk:
                    return
                yield chunk


class BytesSource(_Source):
    """A file already in memory (small files only)."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self.size = len(data)
        self.sha256 = hashlib.sha256(data).hexdigest()
        self.sample = data[:SAMPLE_BYTES]

    def open(self):
        return io.BytesIO(self._data)


class PathSource(_Source):
    """A file on disk, hashed once and streamed afterwards."""

    def __init__(self, local_path: str) -> None:
        self.local_path = str(local_path)
        digest, size, sample = sha256_file(self.local_path)
        self.size, self.sha256, self.sample = size, digest, sample

    def open(self):
        return open(self.local_path, "rb")


@dataclass
class UploadInfo:
    """What we know about a file before uploading it."""

    path: str
    size: int
    sha256: str
    sample: bytes = b""

    def to_json(self) -> Dict[str, Any]:
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


@dataclass
class HfHub:
    token: str
    endpoint: str = DEFAULT_ENDPOINT
    timeout: float = 120.0
    # Seven parallel corpus jobs commit into one dataset repo, and the Hub
    # serialises commits per repo: a 409 "another commit is in progress" is
    # normal contention, not a failure. Three attempts (~3 s) lost that race.
    max_retries: int = 6
    retry_base_delay: float = 1.0
    max_inline_bytes: int = 24 * 1024 * 1024
    # A 1 GB PUT needs more than the API timeout, and it is a single stream
    # with its own retry loop, so it gets its own bound.
    transfer_timeout: float = 600.0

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
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        url = self.endpoint.rstrip("/") + path
        request_headers = {
            "Authorization": f"Bearer {self.token}",
            "User-Agent": "kislap/0.0.1",
        }
        if headers:
            request_headers.update(headers)
        body = None
        if json_body is not None:
            body = json.dumps(json_body).encode("utf-8")
            request_headers["Content-Type"] = "application/json"
        elif data is not None:
            body = data
            if content_type:
                request_headers["Content-Type"] = content_type
        last: Optional[HfHubError] = None
        delay = self.retry_base_delay
        attempts = max(1, self.max_retries)
        for attempt in range(attempts):
            try:
                req = urllib.request.Request(url, data=body, method=method,
                                             headers=request_headers)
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
                if e.code in (409, 429, 500, 502, 503, 504):
                    last = HfHubError(f"HTTP {e.code} {detail}")
                else:
                    raise HfHubError(f"HTTP {e.code} {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = HfHubError(f"unreachable: {type(e).__name__}: {e}")
            if attempt + 1 < attempts:
                # Jitter, because the jobs that lost the race are the jobs
                # that wake up together; without it they collide again.
                time.sleep(delay * (0.5 + random.random()))
                delay = min(delay * 2.0, 10.0)
        raise last or HfHubError("request failed")

    def _absolute(self, path: str) -> str:
        """A URL for an endpoint that may be absolute (the LFS href)."""
        if path.startswith("http://") or path.startswith("https://"):
            return path
        return self.endpoint.rstrip("/") + path

    def _canonical(self, repo_id: str) -> str:
        """The owner case the API demands on POSTs."""
        parts = [p for p in repo_id.split("/") if p]
        if len(parts) == 2 and parts[0].lower() == self.username().lower():
            return f"{self.username()}/{parts[1]}"
        return "/".join(parts)

    def _put_stream(
        self,
        url: str,
        source: _Source,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """PUT the file to the storage URL, streaming one chunk at a time.

        The ``Authorization: Bearer`` header is deliberately **not** sent: the
        href usually points at object storage on another host, and the token
        is scoped to the Hub. Only the headers the batch action returned are
        forwarded, which is how pre-signed storage URLs authorize themselves.
        """
        base_headers = dict(headers or {})
        base_headers["Content-Length"] = str(source.size)
        base_headers.setdefault("Content-Type", "application/octet-stream")
        last: Optional[HfHubError] = None
        delay = self.retry_base_delay
        attempts = max(1, self.max_retries)
        for attempt in range(attempts):
            fh = source.open()
            try:
                req = urllib.request.Request(
                    url, data=fh, method="PUT", headers=base_headers
                )
                with urllib.request.urlopen(req, timeout=self.transfer_timeout) as resp:
                    resp.read()
                    return {"status": getattr(resp, "status", 200)}
            except urllib.error.HTTPError as e:
                detail = e.read(500).decode("utf-8", "replace")
                # A 4xx from storage means the pre-signed URL is wrong or
                # expired: retrying the same URL cannot help.
                if 400 <= e.code < 500 and e.code != 429:
                    raise HfHubError(f"LFS upload HTTP {e.code} {detail}") from e
                last = HfHubError(f"LFS upload HTTP {e.code} {detail}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = HfHubError(f"LFS upload failed: {type(e).__name__}: {e}")
            finally:
                fh.close()
            if attempt + 1 < attempts:
                time.sleep(delay)
                delay = min(delay * 2.0, 10.0)
        raise last or HfHubError("LFS upload failed")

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

    def parent_commit(
        self, repo_id: str, repo_type: str = "model", revision: str = "main"
    ) -> Optional[str]:
        """The current head sha, or ``None`` for a repo with no commits."""
        out = self._request(
            "GET",
            f"/api/{_plural(repo_type)}/{self._canonical(repo_id)}/revision/{revision}",
            allow_status=(404,),
        )
        if out.get("status") == 404:
            return None
        sha = out.get("sha")
        return str(sha) if sha else None

    def preupload(
        self,
        repo_id: str,
        sources: Sequence[_Source],
        *,
        repo_type: str = "model",
        revision: str = "main",
    ) -> Dict[str, str]:
        """Ask the server which storage mode each file needs.

        Returns ``{repo_path: "lfs" | "regular"}``. An answer that omits a
        path is treated as ``regular``: the safe default is the one that
        cannot silently send a 1 GB body to a JSON endpoint.
        """
        payload = {
            "files": [
                {
                    "path": s.repo_path,
                    "size": s.size,
                    "sample": base64.b64encode(s.sample).decode("ascii"),
                    "sha256": s.sha256,
                }
                for s in sources
            ]
        }
        out = self._request(
            "POST",
            f"/api/{_plural(repo_type)}/{self._canonical(repo_id)}/preupload/{revision}",
            json_body=payload,
        )
        modes: Dict[str, str] = {s.repo_path: "regular" for s in sources}
        for entry in out.get("files") or []:
            path = entry.get("path")
            if path:
                modes[path] = str(entry.get("uploadMode") or "regular")
        return modes

    def lfs_batch(
        self,
        repo_id: str,
        objects: Sequence[Tuple[str, int]],
        *,
        repo_type: str = "model",
        revision: str = "main",
    ) -> Dict[str, Any]:
        """Offer ``(sha256, size)`` pairs to the git-lfs batch endpoint.

        Datasets live under ``/datasets/<repo>.git``; a model-style
        ``/<repo>.git`` URL answers 404 "Repository not found" even when the
        dataset exists and the token owns it.
        """
        payload = {
            "operation": "upload",
            "transfers": ["basic"],
            "ref": {"name": revision},
            "objects": [{"oid": oid, "size": size} for oid, size in objects],
        }
        return self._request(
            "POST",
            f"/{_plural(repo_type)}/{self._canonical(repo_id)}.git"
            "/info/lfs/objects/batch",
            data=json.dumps(payload).encode("utf-8"),
            content_type=LFS_MEDIA_TYPE,
            headers={"Accept": LFS_MEDIA_TYPE},
        )

    def _lfs_operation(
        self, source: _Source, repo_id: str, repo_type: str, revision: str
    ) -> Dict[str, Any]:
        """Upload one file through LFS and return its commit operation."""
        batch = self.lfs_batch(
            repo_id, [(source.sha256, source.size)], repo_type=repo_type, revision=revision
        )
        objects = batch.get("objects") or []
        if not objects:
            raise HfHubError(f"LFS batch returned no object for {source.repo_path}")
        obj = objects[0]
        if obj.get("error"):
            err = obj["error"]
            raise HfHubError(
                f"LFS batch rejected {source.repo_path}: {err.get('code')} {err.get('message')}"
            )
        actions = obj.get("actions") or {}
        upload = actions.get("upload")
        if upload is None:
            # No action means the object is already stored for this repo.
            pass
        else:
            self._put_stream(
                self._absolute(str(upload.get("href") or "")),
                source,
                upload.get("header") or {},
            )
        return {
            "key": "lfsFile",
            "value": {
                "path": source.repo_path,
                "algo": "sha256",
                "oid": source.sha256,
                "size": source.size,
            },
        }

    def _inline_operation(self, source: _Source) -> Dict[str, Any]:
        if source.size > self.max_inline_bytes:
            raise HfHubError(
                f"server asked for an inline commit of {source.size} bytes "
                f"(limit {self.max_inline_bytes}); refusing to buffer it. "
                "LFS must be enabled for this path on the Hub repo."
            )
        content = b"".join(source.chunks())
        return {
            "key": "file",
            "value": {
                "content": base64.b64encode(content).decode("ascii"),
                "path": source.repo_path,
                "encoding": "base64",
            },
        }

    def commit(
        self,
        repo_id: str,
        operations: Sequence[Dict[str, Any]],
        *,
        repo_type: str = "model",
        revision: str = "main",
        summary: str = "",
    ) -> Dict[str, Any]:
        """Commit pre-built operations as NDJSON, against an explicit parent.

        The parent is read, then named, so a concurrent writer is detected
        instead of silently overwritten. The Hub answers 412 when that parent
        moved, which is exactly what happens when seven corpus jobs commit
        into one repo: the fix is to re-read the parent and rebuild the
        header, not to retry the identical body (it would 412 forever).
        """
        attempts = max(1, self.max_retries)
        delay = self.retry_base_delay
        last: Optional[HfHubError] = None
        for attempt in range(attempts):
            header: Dict[str, Any] = {
                "summary": summary or "kislap: update",
                "description": "",
            }
            parent = self.parent_commit(repo_id, repo_type=repo_type, revision=revision)
            if parent:
                header["parentCommit"] = parent
            lines = [json.dumps({"key": "header", "value": header})]
            lines.extend(json.dumps(op) for op in operations)
            body = ("\n".join(lines) + "\n").encode("utf-8")
            try:
                return self._request(
                    "POST",
                    f"/api/{_plural(repo_type)}/{self._canonical(repo_id)}"
                    f"/commit/{revision}",
                    data=body,
                    content_type="application/x-ndjson",
                )
            except HfHubError as e:
                if "HTTP 412" not in str(e):
                    raise
                last = e
            if attempt + 1 < attempts:
                time.sleep(delay * (0.5 + random.random()))
                delay = min(delay * 2.0, 10.0)
        raise last or HfHubError("commit failed")

    def _upload_source(
        self,
        repo_id: str,
        source: _Source,
        *,
        repo_type: str,
        revision: str,
        commit_summary: Optional[str],
    ) -> Dict[str, Any]:
        mode = self.preupload(
            repo_id, [source], repo_type=repo_type, revision=revision
        ).get(source.repo_path, "regular")
        if mode == "lfs":
            op = self._lfs_operation(source, repo_id, repo_type, revision)
        else:
            op = self._inline_operation(source)
        return self.commit(
            repo_id,
            [op],
            repo_type=repo_type,
            revision=revision,
            summary=commit_summary or f"kislap: add {source.repo_path}",
        )

    def upload_paths(
        self,
        repo_id: str,
        items: Sequence[Tuple[str, str]],
        *,
        repo_type: str = "model",
        revision: str = "main",
        commit_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Commit many files from disk as **one** commit (``(local, repo_path)``).

        The Hub rate-limits *commit creation* (128 per repo per hour, answered
        as HTTP 429), not bytes. A slice is a handful of files — one train
        shard per 200 MB, plus ``val/``, ``meta.json`` and ``manifest.json`` —
        and uploading them one commit at a time spent nine commits per job.
        The 4 B build ran the repo out of commits mid-matrix and every
        remaining job died on 429 with its shard already built. Batching makes
        a slice one atomic commit, which is also a stronger version of the
        "manifest last" rule: the manifest is present only if its payload was.
        """
        if not items:
            raise HfHubError("upload_paths needs at least one file")
        sources: List[_Source] = []
        for local_path, repo_path in items:
            if not os.path.exists(local_path):
                raise HfHubError(f"no such file: {local_path}")
            source = PathSource(local_path)
            source.repo_path = repo_path
            sources.append(source)
        modes = self.preupload(repo_id, sources, repo_type=repo_type, revision=revision)
        operations: List[Dict[str, Any]] = []
        for source in sources:
            mode = modes.get(source.repo_path, "regular")
            if mode == "lfs":
                operations.append(
                    self._lfs_operation(source, repo_id, repo_type, revision)
                )
            else:
                operations.append(self._inline_operation(source))
        return self.commit(
            repo_id,
            operations,
            repo_type=repo_type,
            revision=revision,
            summary=commit_summary or f"kislap: add {len(sources)} files",
        )

    def download_path(
        self,
        repo_id: str,
        path_in_repo: str,
        local_path: str,
        *,
        repo_type: str = "model",
        revision: str = "main",
        sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Stream one file out of a repo, optionally pinned to its digest.

        ``resolve/`` redirects to storage, so the token is dropped on a host
        change (see :class:`_DropAuthOnHostChange`). The body lands in
        ``<name>.part`` and is renamed only after the digest matches, so an
        interrupted download can never be mistaken for a checkpoint.
        """
        url = (f"{self.endpoint.rstrip('/')}/{_plural(repo_type)}/"
               f"{self._canonical(repo_id)}/resolve/{revision}/{path_in_repo}")
        dest = Path(local_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        digest = hashlib.sha256()
        size = 0
        try:
            with open_stream(url, {"Authorization": f"Bearer {self.token}",
                                   "User-Agent": "kislap/0.0.1"},
                             timeout=self.transfer_timeout) as resp, \
                    open(part, "wb") as out:
                while True:
                    block = resp.read(CHUNK_BYTES)
                    if not block:
                        break
                    digest.update(block)
                    size += len(block)
                    out.write(block)
        except urllib.error.HTTPError as e:
            detail = e.read(300).decode("utf-8", "replace")
            e.close()
            if part.exists():
                part.unlink()
            raise HfHubError(f"HTTP {e.code} for {url}: {detail}") from e
        except BaseException:
            if part.exists():
                part.unlink()
            raise
        got = digest.hexdigest()
        if sha256 and got != sha256:
            part.unlink()
            raise HfHubError(
                f"{repo_id}/{path_in_repo}: sha256 {got[:12]} != {sha256[:12]}")
        os.replace(part, dest)
        return {"path": str(dest), "bytes": size, "sha256": got}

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
        """Commit one in-memory file, letting the server pick the mode.

        Small files still go inline (base64 in the NDJSON body); the moment
        the server says ``lfs`` this switches to the streamed LFS path, so
        there is no client-side size wall to trip over.
        """
        source = BytesSource(content)
        source.repo_path = path_in_repo or filename
        return self._upload_source(
            repo_id,
            source,
            repo_type=repo_type,
            revision=revision,
            commit_summary=commit_summary,
        )

    def upload_path(
        self,
        repo_id: str,
        local_path: str,
        *,
        repo_type: str = "model",
        revision: str = "main",
        path_in_repo: Optional[str] = None,
        commit_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Commit a file from disk without ever holding it in memory.

        This is the path for checkpoints (1.1 GB) and uint16 shards (200 MB):
        the hash is streamed, the PUT is streamed, and only one chunk is
        resident at a time.
        """
        if not os.path.exists(local_path):
            raise HfHubError(f"no such file: {local_path}")
        source = PathSource(local_path)
        source.repo_path = path_in_repo or Path(local_path).name
        return self._upload_source(
            repo_id,
            source,
            repo_type=repo_type,
            revision=revision,
            commit_summary=commit_summary,
        )
