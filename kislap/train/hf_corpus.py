"""Fetch a tokenized corpus back from the Hub, flattened and verified.

The corpus factory (``.github/workflows/tokenize.yml``) writes one directory
per slice — ``slices/j0/train_j0_00000.bin``, ``slices/j3/...`` — because
each job tokenizes different sources. Training does not want that shape:
``ShardLoader`` draws a uniformly random shard from **one** directory, so a
7-directory corpus would train on whichever directory it was pointed at.

This module therefore:

* discovers the slices from the Hub's tree API (no hard-coded count),
* downloads each file with the digest the slice's ``manifest.json`` recorded,
* flattens train shards into ``dest/`` and val shards into ``dest/val/``
  (the names already carry the job prefix, so they cannot collide), and
* re-hashes every file and refuses a mismatch.

Why verify on download rather than trust the size: a truncated 200 MB shard
looks like a smaller corpus, which trains quietly to a worse loss and is then
reported as a result. The sha256 in the manifest is the only thing that turns
that into an error.

The download is resumable in the cheap sense: a file that already exists with
the recorded size and hash is skipped, so a restarted Kaggle session does not
re-fetch 8 GB.

Stdlib only, like the rest of ``kislap/``. Heavy imports belong in the kernel.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .hf_hub import DEFAULT_ENDPOINT, sha256_file

_SLICE_RE = re.compile(r"^j(\d+)$")
_CHUNK = 1 << 20


class CorpusError(RuntimeError):
    """A slice is missing, incomplete, or does not match its manifest."""


class _DropAuthOnHostChange(urllib.request.HTTPRedirectHandler):
    """Follow the CDN redirect without the Hub token.

    ``resolve/`` answers 302 to a signed storage URL. Forwarding the bearer
    token there makes S3 reject the request ("only one auth mechanism"), and
    leaking the token to a third host is its own problem.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_host = urllib.parse.urlsplit(req.full_url).netloc
            if urllib.parse.urlsplit(newurl).netloc != old_host:
                new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_DropAuthOnHostChange)


def _headers(token: Optional[str]) -> Dict[str, str]:
    headers = {"User-Agent": "kislap/0.0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _get_json(url: str, token: Optional[str], timeout: float) -> object:
    req = urllib.request.Request(url, headers=_headers(token))
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        detail = e.read(300).decode("utf-8", "replace")
        e.close()
        raise CorpusError(f"HTTP {e.code} for {url}: {detail}") from e
    except urllib.error.URLError as e:
        raise CorpusError(f"unreachable {url}: {e}") from e


def list_slices(repo: str, *, token: Optional[str] = None,
                revision: str = "main", endpoint: str = DEFAULT_ENDPOINT,
                timeout: float = 60.0) -> List[str]:
    """Slice directory names (``j0``, ``j1``, …) sorted numerically."""
    url = f"{endpoint.rstrip('/')}/api/datasets/{repo}/tree/{revision}/slices"
    entries = _get_json(url, token, timeout)
    if not isinstance(entries, list):
        raise CorpusError(f"unexpected tree payload for {repo}/slices")
    names = [str(e.get("path", "")).rsplit("/", 1)[-1]
             for e in entries if e.get("type") == "directory"]
    found = [n for n in names if _SLICE_RE.match(n)]
    if not found:
        raise CorpusError(f"{repo}: no slices/jN directories under {revision}")
    return sorted(found, key=lambda n: int(_SLICE_RE.match(n).group(1)))


def _download(url: str, dest: Path, *, token: Optional[str],
              timeout: float = 600.0) -> None:
    """Stream one file to ``dest`` (via ``.part`` so a partial never lands)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers=_headers(token))
    try:
        with _OPENER.open(req, timeout=timeout) as resp, open(part, "wb") as out:
            while True:
                block = resp.read(_CHUNK)
                if not block:
                    break
                out.write(block)
        os.replace(part, dest)
    except urllib.error.HTTPError as e:
        detail = e.read(300).decode("utf-8", "replace")
        e.close()
        raise CorpusError(f"HTTP {e.code} for {url}: {detail}") from e
    except BaseException:
        if part.exists():
            part.unlink()
        raise


def fetch_slice(repo: str, name: str, dest: Path, *, token: Optional[str] = None,
                revision: str = "main", endpoint: str = DEFAULT_ENDPOINT,
                timeout: float = 600.0, log=print) -> Dict[str, object]:
    """Download one slice and verify it against its own manifest."""
    base = f"{endpoint.rstrip('/')}/datasets/{repo}/resolve/{revision}/slices/{name}"
    manifest = _get_json(f"{base}/manifest.json", token, timeout)
    if not isinstance(manifest, dict) or "files" not in manifest:
        raise CorpusError(f"{repo}/slices/{name}: manifest has no files list")

    total = 0
    for entry in manifest["files"]:
        rel = str(entry["path"])
        local = dest / rel
        want_sha, want_size = str(entry["sha256"]), int(entry["bytes"])
        if local.is_file() and local.stat().st_size == want_size:
            if sha256_file(str(local))[0] == want_sha:
                log(f"  skip {name}/{rel} (verified)")
                total += 1
                continue
        log(f"  get  {name}/{rel} ({want_size / 1e6:.1f} MB)")
        _download(f"{base}/{rel}", local, token=token, timeout=timeout)
        got_sha, got_size, _ = sha256_file(str(local))
        if got_size != want_size or got_sha != want_sha:
            local.unlink()
            raise CorpusError(
                f"{repo}/slices/{name}/{rel}: sha256 {got_sha[:12]} "
                f"({got_size} B) != manifest {want_sha[:12]} ({want_size} B)"
            )
        total += 1
    log(f"  ok   {name}: {total} file(s), {manifest.get('train_tokens', 0):,} train "
        f"/ {manifest.get('val_tokens', 0):,} val tokens")
    return manifest


def fetch_corpus(repo: str, dest: str, *, token: Optional[str] = None,
                 revision: str = "main", endpoint: str = DEFAULT_ENDPOINT,
                 slices: Optional[Sequence[str]] = None,
                 timeout: float = 600.0, log=print) -> Dict[str, object]:
    """Fetch every slice into one directory and write a merged manifest.

    ``dest`` ends up shaped exactly like ``prepare.py`` wrote it — train
    ``*.bin`` at the top, ``val/*.bin`` below — so ``ShardLoader`` and the
    kernel's val reader need no knowledge of the slicing.
    """
    root = Path(dest)
    root.mkdir(parents=True, exist_ok=True)
    names = list(slices) if slices is not None else list_slices(
        repo, token=token, revision=revision, endpoint=endpoint, timeout=timeout)

    train_tokens = val_tokens = 0
    files: List[Dict[str, object]] = []
    for name in names:
        manifest = fetch_slice(repo, name, root, token=token, revision=revision,
                               endpoint=endpoint, timeout=timeout, log=log)
        train_tokens += int(manifest.get("train_tokens") or 0)
        val_tokens += int(manifest.get("val_tokens") or 0)
        for entry in manifest["files"]:
            files.append({"path": str(entry["path"]), "sha256": entry["sha256"],
                          "bytes": entry["bytes"], "slice": name})

    # meta.json carries the vocabulary size the kernel checks the model
    # against; every slice was tokenized with the same tokenizer, so the
    # first slice speaks for all of them.
    meta_url = (f"{endpoint.rstrip('/')}/datasets/{repo}/resolve/{revision}"
                f"/slices/{names[0]}/meta.json")
    try:
        meta = _get_json(meta_url, token, timeout)
        (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except CorpusError:
        meta = {}

    merged = {"repo": repo, "revision": revision, "slices": names,
              "train_tokens": train_tokens, "val_tokens": val_tokens,
              "tokenizer_sha256": meta.get("tokenizer_sha256"),
              "vocab_size": meta.get("vocab_size"), "files": files}
    (root / "manifest.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
    log(f"corpus {repo}@{revision}: {train_tokens:,} train / {val_tokens:,} val "
        f"tokens in {len(names)} slice(s) -> {root}")
    return merged
