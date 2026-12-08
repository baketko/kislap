"""Publish one corpus slice as a single Hub commit.

This is the slice-level half of ``scripts/upload_shards.py``, split out because
two callers need it now: the GitHub Actions job (which uploads as its own step)
and the Kaggle CPU kernel (which is the fallback when a hosted runner dies, and
which must publish from inside the session — its output is 8 GB, too much to
download to a phone and re-upload).

The rules it enforces, all learned the hard way on 2026-12-06:

* **One commit per slice.** The Hub rate-limits commit *creation* (HTTP 429,
  128 per repo per hour, on bytes or files). A per-file loop spent nine
  commits per job and the seven-job 4 B build ran out of budget mid-matrix.
* **The manifest is the last entry.** The Hub applies operations in order, so
  a manifest that a reader can see implies its payload arrived.
* **An empty build is an error.** A green upload of zero shards would let a
  broken source look like a finished slice.
* **``val/`` is counted separately.** It is part of the payload but not part
  of the training-token total; mixing them overstates the corpus.

Like the rest of ``kislap/train/`` it is stdlib-only, and it never resolves a
token: the caller owns that (vault on the phone, env on a runner,
``kaggle_secrets`` in a Kaggle session).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .hf_hub import HfHubError, sha256_file

#: Token shards are uint16, so bytes/2 is the token count exactly.
BYTES_PER_TOKEN = 2

#: The kinds of file a slice is made of, in manifest order.
KINDS = ("train", "val")


def collect_payloads(root: Path) -> Tuple[List[Path], List[Path]]:
    """``(train, val)`` ``*.bin`` files under ``root``, sorted.

    ``val/`` is identified by its parent directory name, which is how
    ``prepare.py`` lays it out (``<root>/train_j0_00000.bin``,
    ``<root>/val/val_j0_00000.bin``).
    """
    train: List[Path] = []
    val: List[Path] = []
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or path.suffix != ".bin":
            continue
        (val if path.parent.name == "val" else train).append(path)
    return train, val


def build_manifest(root: Path, prefix: str = "",
                   meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Describe a slice: every payload file plus the token accounting.

    Raises :class:`HfHubError` when there is nothing to upload — a slice with
    no train shard is a failed build, not an empty success.
    """
    root = Path(root)
    if meta is None:
        meta = {}
        candidate = root / "meta.json"
        if candidate.is_file():
            try:
                meta = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
    train, val = collect_payloads(root)
    if not train:
        raise HfHubError(f"no train *.bin under {root}: refusing to publish a "
                         "slice with no training tokens")

    entries: List[Dict[str, Any]] = []
    total_train = total_val = 0
    for kind, files in zip(KINDS, (train, val)):
        for path in files:
            size = path.stat().st_size
            if size % BYTES_PER_TOKEN:
                # tokens = bytes // 2 would round a stray byte away, and the
                # verifier repeats the same floor, so an odd shard is
                # self-blessed. A misaligned write is worse: every token after
                # it decodes as garbage while the sha matches (audit F7).
                raise HfHubError(
                    f"{path} is {size} bytes, not a whole number of uint16 "
                    "tokens — refusing to publish it")
            digest, _, _ = sha256_file(str(path))
            tokens = size // BYTES_PER_TOKEN
            entries.append({
                "path": str(path.relative_to(root)).replace(os.sep, "/"),
                "kind": kind,
                "bytes": size,
                "tokens": tokens,
                "sha256": digest,
            })
            if kind == "train":
                total_train += tokens
            else:
                total_val += tokens

    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "directory": str(root),
        "prefix": prefix,
        # Which slice this is, and against which tokenizer: the trainer's
        # vocabulary check reads the last two.
        "job_index": meta.get("job_index"),
        "job_count": meta.get("job_count"),
        "tokenizer_sha256": meta.get("tokenizer_sha256"),
        "vocab_size": meta.get("vocab_size"),
        # What this slice was asked to build, so the verifier can check the
        # slice against its own quota instead of a ±2 % band over the total
        # (audit F2). Absent on pre-2026-12-07 builds.
        "target_tokens": meta.get("target_tokens"),
        "global_target_tokens": meta.get("global_target_tokens"),
        # Build provenance (audit C13). Optional: the 4B corpus was published
        # before these lines existed, so `None` here means "not recorded",
        # not "not shuffled". `verify_corpus` ignores both.
        "versions": meta.get("versions"),
        "shuffle_buffer": meta.get("shuffle_buffer"),
        "train_tokens": total_train,
        "val_tokens": total_val,
        "shards": len(train),
        "files": entries,
    }


def upload_slice(hub, root: Path, repo: str, *, prefix: str = "",
                 repo_type: str = "dataset",
                 meta: Optional[Dict[str, Any]] = None,
                 log=print) -> Dict[str, Any]:
    """``build_manifest`` then ``upload_manifest`` — the one-shot form."""
    manifest = build_manifest(root, prefix=prefix, meta=meta)
    upload_manifest(hub, root, repo, manifest, repo_type=repo_type, log=log)
    return manifest


def upload_manifest(hub, root: Path, repo: str, manifest: Dict[str, Any], *,
                    repo_type: str = "dataset", log=print) -> Dict[str, Any]:
    """Publish every payload file of a slice, then its manifest, in one commit.

    Takes an already-built manifest so a caller that reported the mixture
    (``--dry-run``) does not hash several gigabytes a second time.

    The local ``manifest.json`` is written too, so a resumed session can
    compare what the Hub has with what it built.
    """
    root = Path(root)
    prefix = str(manifest.get("prefix") or "")

    def dest(rel: str) -> str:
        return f"{prefix.strip('/')}/{rel}".lstrip("/")

    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    items: List[Tuple[str, str]] = []
    for entry in manifest["files"]:
        local = root / entry["path"]
        log(f"upload {entry['path']} ({entry['bytes'] / 1e6:.0f} MB)")
        items.append((str(local), dest(entry["path"])))
    # ``meta*.json`` rides along: it is small, and it is what a human opens to
    # see which sources and quotas produced the slice.
    for name in sorted(p.name for p in root.glob("meta*.json")):
        items.append((str(root / name), dest(name)))
    items.append((str(manifest_path), dest("manifest.json")))

    hub.upload_paths(repo, items, repo_type=repo_type,
                     commit_summary=f"slice {prefix or '.'} "
                                    f"({manifest['shards']} shard(s))")
    log(f"uploaded {manifest['shards']} shard(s) to {repo}/{dest('')}")
    return manifest