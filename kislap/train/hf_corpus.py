"""Fetch a tokenized corpus back from the Hub, flattened and verified.

The corpus factory (``.github/workflows/tokenize.yml``) writes one directory
per slice — ``slices/j0/train_j0_00000.bin``, ``slices/j3/...`` — because
each job tokenizes different sources. Training does not want that shape:
``ShardLoader`` draws a shard from **one** directory weighted by its token
count, so a 7-directory corpus would train on whichever directory it was
pointed at.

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

from .hf_hub import DEFAULT_ENDPOINT, open_stream, sha256_file

_SLICE_RE = re.compile(r"^j(\d+)$")
_CHUNK = 1 << 20


class CorpusError(RuntimeError):
    """A slice is missing, incomplete, or does not match its manifest."""


def _headers(token: Optional[str]) -> Dict[str, str]:
    headers = {"User-Agent": "kislap/0.0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _get_json(url: str, token: Optional[str], timeout: float) -> object:
    try:
        with open_stream(url, _headers(token), timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        detail = e.read(300).decode("utf-8", "replace")
        e.close()
        hint = ""
        if e.code in (401, 403, 404):
            # The Hub answers 404 for a private repo without a valid token,
            # exactly as it does for a repo that does not exist; on its own
            # the message points at the wrong cause (audit F8).
            hint = (" — a private dataset answers 404 without a valid token: "
                    "check the repo name and that HF_TOKEN is set")
        raise CorpusError(f"HTTP {e.code} for {url}: {detail}{hint}") from e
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
    try:
        with open_stream(url, _headers(token), timeout=timeout) as resp, \
                open(part, "wb") as out:
            while True:
                block = resp.read(_CHUNK)
                if not block:
                    break
                out.write(block)
        os.replace(part, dest)
    except urllib.error.HTTPError as e:
        detail = e.read(300).decode("utf-8", "replace")
        e.close()
        hint = ""
        if e.code in (401, 403, 404):
            # The Hub answers 404 for a private repo without a valid token,
            # exactly as it does for a repo that does not exist; on its own
            # the message points at the wrong cause (audit F8).
            hint = (" — a private dataset answers 404 without a valid token: "
                    "check the repo name and that HF_TOKEN is set")
        raise CorpusError(f"HTTP {e.code} for {url}: {detail}{hint}") from e
    except BaseException:
        if part.exists():
            part.unlink()
        raise


def free_bytes(path: Path) -> int:
    """Bytes available to this user at ``path``; ``-1`` when unknowable."""
    try:
        st = os.statvfs(path)
    except (OSError, AttributeError):
        return -1
    return int(st.f_bavail * st.f_frsize)


def fetch_slice(repo: str, name: str, dest: Path, *, token: Optional[str] = None,
                revision: str = "main", endpoint: str = DEFAULT_ENDPOINT,
                timeout: float = 600.0, log=print,
                manifest: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    """Download one slice and verify it against its own manifest.

    ``manifest`` lets a caller that already fetched it (the preflight in
    :func:`fetch_corpus` needs every size first) avoid a second request.
    """
    base = f"{endpoint.rstrip('/')}/datasets/{repo}/resolve/{revision}/slices/{name}"
    if manifest is None:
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
    if not names:
        raise CorpusError(f"{repo}: no slices found — nothing to download")

    # Fetch every manifest first: it is a few kilobytes, and it is the only
    # place the payload sizes exist. An 8 GB download that dies at 99% on a
    # full disk costs the whole session, and the error ("sha256 mismatch" on a
    # truncated file, or ENOSPC mid-PUT) names the wrong cause.
    manifests: Dict[str, Dict[str, object]] = {}
    for name in names:
        url = (f"{endpoint.rstrip('/')}/datasets/{repo}/resolve/{revision}"
               f"/slices/{name}/manifest.json")
        manifest = _get_json(url, token, timeout)
        if not isinstance(manifest, dict) or "files" not in manifest:
            raise CorpusError(f"{repo}/slices/{name}: manifest has no files list")
        manifests[name] = manifest

    # Consistency gate (audit F1): a slice built against a different
    # tokenizer, or a corpus missing one of its slices, still downloads and
    # still trains — on a mixture nobody chose. The manifests are already in
    # hand here, so the check costs nothing; `scripts/verify_corpus.py`
    # runs the same function standalone so an operator can look first.
    #
    # The 4 B corpus predates the manifest carrying the build targets, so a
    # slice whose manifest cannot answer "was it on target?" is filled from
    # the ``meta.json`` published in the same commit (audit R1). Without
    # this the quota and total checks silently did not run.
    from .corpus_check import (PROVENANCE_KEYS, check_manifests, merge_meta,
                               meta_url, needs_meta)

    for name, manifest in manifests.items():
        if not needs_meta(manifest):
            continue
        try:
            meta = _get_json(meta_url(endpoint, repo, revision, name), token, timeout)
        except CorpusError as e:
            log(f"  warn  {name}: no meta.json to check its quota against: {e}")
            continue
        if isinstance(meta, dict):
            merge_meta(manifest, meta)
            log(f"  meta  {name}: targets taken from meta.json "
                f"({ {k: manifest.get(k) for k in PROVENANCE_KEYS} })")

    summary, problems = check_manifests(manifests,
                                        require_complete=slices is None)
    if problems:
        raise CorpusError(
            f"{repo}: refusing to download an inconsistent corpus: "
            + "; ".join(problems))
    if not summary["target_checked"] or not summary["quotas_checked"]:
        # Loud, because the alternative is what audit R1 found: a "corpus
        # check" line that never compared a single token to its target.
        log(f"  warn  corpus check could not compare every slice with its "
            f"quota (target_checked={summary['target_checked']}, "
            f"quotas_checked={summary['quotas_checked']})")
    log(f"  ok   corpus check: {summary['slices']} slice(s), "
        f"job_count={summary['job_count']}, "
        f"{summary['train_tokens']:,} train tokens")

    need = sum(int(entry["bytes"]) for m in manifests.values()
               for entry in m["files"])
    free = free_bytes(root)
    if free >= 0 and need:
        already = sum(int(entry["bytes"]) for m in manifests.values()
                      for entry in m["files"]
                      if (root / str(entry["path"])).is_file())
        todo = max(0, need - already)
        if todo * 1.02 > free:
            raise CorpusError(
                f"{repo}: needs {todo / 1e9:.1f} GB more in {root} but only "
                f"{free / 1e9:.1f} GB is free ({need / 1e9:.1f} GB total, "
                f"{already / 1e9:.1f} GB already present)")

    train_tokens = val_tokens = 0
    files: List[Dict[str, object]] = []
    for name in names:
        manifest = fetch_slice(repo, name, root, token=token, revision=revision,
                               endpoint=endpoint, timeout=timeout, log=log,
                               manifest=manifests[name])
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
