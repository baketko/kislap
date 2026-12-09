"""Cross-slice consistency of a tokenized corpus — one implementation.

A sliced build is a set of independent jobs publishing independent
manifests; nothing in that process makes them agree. A slice built with a
different tokenizer, or missing altogether because its upload died, still
trains — it just trains on a mixture nobody chose, and the loss curve cannot
tell you.

The check is on the **manifests**, not the bytes: a few kilobytes, seconds to
run. ``hf_corpus.fetch_corpus`` calls it before downloading anything and
refuses an inconsistent corpus, and ``scripts/verify_corpus.py`` wraps the
same function in a CLI so an operator can look before spending GPU.

Every problem string names the slice it came from: "the corpus is
inconsistent" is not actionable.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .hf_hub import open_stream

BYTES_PER_TOKEN = 2

# How far a slice's realized train tokens may sit from its declared target.
# `prepare.py` checks the quota before appending a document, so a slice
# overshoots by at most one document (~tens of thousands of tokens on the 4B
# corpus); 0.1 % is two orders of magnitude above that and still far below
# one source's share, which is the failure this catches.
SLICE_TOLERANCE = 0.001
# The same idea for the whole corpus. 0.1 % of 4 B is 4 M tokens; a missing
# 2 % slice is 80 M. The old check used a flat ±2 %, which is exactly one
# source's share — a missing Filipino source passed it.
TOTAL_TOLERANCE = 0.001

_SLICE_NAME = re.compile(r"^j\d+$")

#: The fields ``check_manifests`` needs to compare a slice with what it was
#: asked to build. They live in ``meta.json`` (written by ``prepare.py``) and
#: in the manifest (copied by ``hf_slice.build_manifest`` since audit F2).
PROVENANCE_KEYS = ("target_tokens", "global_target_tokens")


def needs_meta(manifest: Dict[str, Any]) -> bool:
    """True when the manifest cannot answer "was this slice on target?".

    The 4 B corpus was published 2026-12-06, before ``build_manifest`` copied
    the targets into the manifest, so its manifests carry ``None`` for both
    fields while ``meta.json`` — uploaded in the same commit — has them. The
    verifier then skipped the per-slice and total comparisons and reported a
    corpus it had never compared to its targets as consistent (audit R1).
    """
    return any(manifest.get(k) is None for k in PROVENANCE_KEYS)


def merge_meta(manifest: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Fill the manifest's absent provenance fields from the slice's meta.json.

    Only absent fields are filled: a manifest that disagrees with its own
    ``meta.json`` is left alone so the disagreement surfaces instead of being
    papered over. Mutates and returns ``manifest`` so the caller's dict is
    what ``check_manifests`` sees.
    """
    for key in PROVENANCE_KEYS:
        if manifest.get(key) is None and isinstance(meta.get(key), int):
            manifest[key] = meta[key]
    return manifest


def _index(name: str) -> int:
    return int(name[1:])


def check_manifests(manifests: Dict[str, Dict[str, Any]],
                    target: Optional[int] = None,
                    require_complete: bool = True) -> Tuple[Dict[str, Any], List[str]]:
    """Cross-check ``{slice_name: manifest}``; returns ``(summary, problems)``.

    Pure: the caller fetches, this decides. ``target`` is the dispatch's
    global token target; when it is ``None`` the manifests' own
    ``global_target_tokens`` (written by ``hf_slice.build_manifest``) is used,
    and when that is absent no total check is possible — the per-slice and
    coverage checks still run.

    ``require_complete=False`` is for a caller that deliberately asked for a
    subset of slices: everything about the present slices is still checked,
    but a "missing" slice is not a problem.
    """
    problems: List[str] = []
    if not manifests:
        return {"slices": 0}, ["no slices: nothing to verify"]

    bad_names = sorted(n for n in manifests if not _SLICE_NAME.match(n))
    if bad_names:
        problems.append(f"slice names are not j<N>: {bad_names}")
    names = sorted((n for n in manifests if _SLICE_NAME.match(n)), key=_index)

    declared_counts = {m.get("job_count") for m in manifests.values()}
    counts = {c for c in declared_counts if isinstance(c, int)}
    if len(counts) > 1:
        problems.append(f"slices disagree on job_count: {sorted(counts)}")
    count = counts.pop() if len(counts) == 1 else None
    if count is None:
        # Without a count the coverage check cannot exist, and a slice whose
        # upload failed is indistinguishable from a corpus that never had it.
        problems.append("manifests carry no usable job_count: slice coverage "
                        "cannot be proven")
    else:
        expect = {f"j{i}" for i in range(count)}
        missing = sorted(expect - set(names), key=_index)
        extra = sorted(set(names) - expect, key=_index)
        if missing and require_complete:
            problems.append(f"job_count={count} but slices {missing} are absent")
        if extra:
            problems.append(f"job_count={count} but slices {extra} exist")

    shas = {n: m.get("tokenizer_sha256") for n, m in manifests.items()}
    if any(v is None for v in shas.values()):
        problems.append("some slice manifests carry no tokenizer_sha256")
    elif len(set(shas.values())) > 1:
        groups = {}
        for name, digest in shas.items():
            groups.setdefault(str(digest), []).append(name)
        problems.append("slices were built with different tokenizers: "
                        + ", ".join(f"{d[:12]}…={v}" for d, v in groups.items()))

    vocab = {m.get("vocab_size") for m in manifests.values()}
    if len(vocab - {None}) > 1:
        problems.append(f"slices disagree on vocab_size: {sorted(vocab, key=str)}")

    if target is None:
        declared = {m.get("global_target_tokens") for m in manifests.values()}
        declared = {t for t in declared if isinstance(t, int) and t > 0}
        if len(declared) == 1:
            target = declared.pop()
        elif len(declared) > 1:
            problems.append(f"slices disagree on global_target_tokens: "
                            f"{sorted(declared)}")

    total_train = total_val = 0
    rows = []
    for name in names:
        m = manifests[name]
        train = int(m.get("train_tokens") or 0)
        val = int(m.get("val_tokens") or 0)
        total_train += train
        total_val += val
        if train <= 0:
            problems.append(f"{name}: no training tokens")
        if val <= 0:
            problems.append(f"{name}: no validation tokens")

        # The manifest's own index must match the directory it lives in: a
        # slice published under the wrong `slices/jN/` otherwise passes every
        # other check (audit F9).
        idx = m.get("job_index")
        if idx is not None and int(idx) != _index(name):
            problems.append(f"{name}: manifest says job_index={idx}")
        files = m.get("files", [])
        train_files = [e for e in files if e.get("kind") == "train"]
        shards = m.get("shards")
        if shards is not None and int(shards) != len(train_files):
            problems.append(f"{name}: manifest says {shards} shards, "
                            f"files list {len(train_files)} train shard(s)")

        # Per-slice target, when the manifest records one (new builds do).
        # This is what catches "one source's slice is short" — an aggregate
        # band cannot see it if another slice ran long.
        want = m.get("target_tokens")
        quota_checked = isinstance(want, int) and want > 0
        if quota_checked:
            drift = abs(train - want) / want
            if drift > SLICE_TOLERANCE:
                problems.append(f"{name}: {train:,} train tokens is "
                                f"{drift:.2%} off its {want:,} quota")

        # uint16 makes tokens exactly bytes/2. A drift here means the manifest
        # was hand-edited or built by a different BYTES_PER_TOKEN.
        for entry in files:
            size = int(entry.get("bytes", 0))
            if size % BYTES_PER_TOKEN:
                problems.append(f"{name}: {entry.get('path')} is {size} B, "
                                f"not a whole uint16 array")
            if int(entry.get("tokens", -1)) != size // BYTES_PER_TOKEN:
                problems.append(f"{name}: {entry.get('path')} tokens != bytes/2")
        claimed = sum(int(e.get("tokens", 0)) for e in train_files)
        if claimed != train:
            problems.append(f"{name}: files sum to {claimed} train tokens, "
                            f"manifest says {train}")
        rows.append({"slice": name, "train_tokens": train, "val_tokens": val,
                     "shards": shards, "quota_checked": quota_checked})

    # Validation is **additive** — `resolve_quotas` gives every source
    # `val_quota` on top of its train quota — so the train total is the thing
    # to compare with the dispatch target, and the val total is reported, not
    # added in (the old comment claimed it was carved out; it is not).
    # A deliberate subset (``require_complete=False``) cannot be compared to
    # the whole-corpus target, so that check is skipped for it.
    target_checked = bool(target) and require_complete
    if target and total_train and require_complete:
        drift = abs(total_train - target) / target
        if drift > TOTAL_TOLERANCE:
            problems.append(f"total train tokens {total_train:,} is "
                            f"{drift:.1%} off the {target:,} target")

    summary = {
        "slices": len(names),
        "job_count": count,
        "tokenizer_sha256": next((v for v in shas.values() if v), None),
        "train_tokens": total_train,
        "val_tokens": total_val,
        "total_tokens": total_train + total_val,
        "target": target,
        # A check that could not run must not look like a check that passed.
        "target_checked": target_checked,
        "quotas_checked": all(row["quota_checked"] for row in rows),
        "rows": rows,
    }
    return summary, problems


def manifest_url(endpoint: str, repo: str, revision: str, name: str) -> str:
    return (f"{endpoint.rstrip('/')}/datasets/{repo}/resolve/{revision}"
            f"/slices/{name}/manifest.json")


def meta_url(endpoint: str, repo: str, revision: str, name: str) -> str:
    """The slice's build record, published in the same commit as its shards."""
    return (f"{endpoint.rstrip('/')}/datasets/{repo}/resolve/{revision}"
            f"/slices/{name}/meta.json")


def fetch_manifest(url: str, token: Optional[str],
                   timeout: float = 60.0) -> Dict[str, Any]:
    headers = {"User-Agent": "kislap/0.0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with open_stream(url, headers, timeout=timeout) as resp:
        return json.loads(resp.read())
