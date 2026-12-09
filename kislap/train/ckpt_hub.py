"""Keep a training checkpoint on the Hub so a dead session is not a lost run.

A Kaggle session is a hard 12-hour box. The pilot needs ~69 GPU-hours at
4 B tokens on 2xT4, so the run **cannot** finish in one session: it is
necessarily ~6 sessions of ~11 hours. Everything that makes that safe is
here, and it is deliberately small:

* ``restore`` downloads ``latest.pt`` into the run directory **before**
  training starts. The trainer resumes when that file exists, so "resume
  across sessions" needs nothing from ``pretrain.py`` but the file being in
  place.
* ``upload`` publishes the checkpoint the trainer just wrote, together with
  a tiny ``latest.json`` that names the step, the token count and the digest.

Why the sidecar and not the step inside the ``.pt``: reading a PyTorch
checkpoint requires torch, and this module stays stdlib so the phone can test
it. The sidecar is also the digest the download verifies against, which is
what turns "the upload was interrupted" into a retry instead of a silent
resume from a truncated 500 MB file.

The upload is one commit with two entries (``latest.pt``, then
``latest.json``): the Hub rate-limits commit creation, and the sidecar must
never describe a checkpoint that did not arrive.

Cost of the design: each session stores another ~500 MB checkpoint version.
That is fine for a handful of sessions and is not fine for fifty — the
storage budget is tracked in ``docs/research/free-tier-compute-2026-12.md``.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict

from .hf_hub import HfHubError, sha256_file

#: The checkpoint the trainer resumes from (``pretrain.py`` reads
#: ``<out-dir>/latest.pt``), and the sidecar that describes it.
CKPT_NAME = "latest.pt"
STATE_NAME = "latest.json"


class NoCheckpoint(HfHubError):
    """The repo has no checkpoint yet — a first session, not a failure."""


def restore(hub, repo: str, out_dir: str, *, filename: str = CKPT_NAME,
            state_name: str = STATE_NAME, repo_type: str = "model",
            revision: str = "main", log=print) -> Dict[str, Any]:
    """Fetch the checkpoint into ``out_dir`` unless it is already there.

    Raises :class:`NoCheckpoint` when the repo has no sidecar yet; every
    other error propagates, because silently training from scratch after a
    failed download would spend the GPU budget twice.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / state_name
    try:
        hub.download_path(repo, state_name, str(state_path),
                          repo_type=repo_type, revision=revision)
    except HfHubError as e:
        if "HTTP 404" in str(e) or "not found" in str(e).lower():
            raise NoCheckpoint(f"{repo}: no checkpoint yet") from e
        raise
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        state_path.unlink(missing_ok=True)
        raise HfHubError(f"{repo}: unreadable checkpoint state: {e}") from e
    if not state.get("sha256") or "step" not in state:
        state_path.unlink(missing_ok=True)
        raise HfHubError(f"{repo}: checkpoint state has no step/sha256")

    dest = root / filename
    if dest.is_file():
        got = sha256_file(str(dest))[0]
        if got == state["sha256"]:
            log(f"  keep {filename} (step {state['step']}, verified)")
            return dict(state, path=str(dest), skipped=True)
        log(f"  stale {filename} (sha {got[:12]} != {state['sha256'][:12]})")
        dest.unlink()

    log(f"  get  {filename} (step {state['step']}, "
        f"{int(state.get('bytes') or 0) / 1e6:.0f} MB)")
    hub.download_path(repo, filename, str(dest), repo_type=repo_type,
                      revision=revision, sha256=str(state["sha256"]))
    return dict(state, path=str(dest), skipped=False)


def _missing_repo(error: object) -> bool:
    """Does this Hub error mean "the repo is not there" (as opposed to auth)?"""
    text = str(error).lower()
    return "404" in text or "not found" in text or "repository not found" in text


def ensure_repo(hub, repo: str, *, repo_type: str = "model",
                private: bool = True, log=print) -> None:
    """Create the checkpoint repo if it does not exist yet.

    Called **before** training by the pilot kernel, because the publish step
    used to be the first code to touch the repo: the first real session
    trained for minutes and then died with
    ``checkpoint upload error: HTTP 404 {"error":"Repository not found"}``,
    which is a two-line fix that cost a GPU hour to discover. Creating the
    repo first turns a bad token or a renamed repo into a failure at minute
    two, before the accelerator is doing anything.

    ``create_repo`` already treats 409 (exists) as success, so this is safe
    to call on every session; a 401/403 propagates, because a token that
    cannot create the repo cannot push to it either.
    """
    hub.create_repo(repo, repo_type=repo_type, private=private)
    log(f"  repo {repo} ready")


def upload(hub, repo: str, out_dir: str, *, step: int, tokens: int,
           filename: str = CKPT_NAME, state_name: str = STATE_NAME,
           repo_type: str = "model", revision: str = "main",
           log=print) -> Dict[str, Any]:
    """Publish ``out_dir/latest.pt`` and its sidecar as one commit."""
    root = Path(out_dir)
    ckpt = root / filename
    if not ckpt.is_file():
        raise HfHubError(f"no checkpoint to upload: {ckpt}")
    digest, size, _ = sha256_file(str(ckpt))
    state = {
        "step": int(step),
        "tokens": int(tokens),
        "bytes": size,
        "sha256": digest,
        "filename": filename,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    state_path = root / state_name
    tmp = root / (state_name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, state_path)
    log(f"  put  {filename} (step {step}, {size / 1e6:.0f} MB)")
    items = [(str(ckpt), filename), (str(state_path), state_name)]
    try:
        out = hub.upload_paths(
            repo, items, repo_type=repo_type, revision=revision,
            commit_summary=f"ckpt step {step} ({tokens:,} tokens)")
    except HfHubError as e:
        # A repo that was never created must not cost the session: create it
        # and retry the same single commit once. Any other error (401, 429,
        # a digest mismatch) is real and propagates.
        if not _missing_repo(e):
            raise
        log(f"  create {repo} (upload said: {e})")
        ensure_repo(hub, repo, repo_type=repo_type, log=log)
        out = hub.upload_paths(
            repo, items, repo_type=repo_type, revision=revision,
            commit_summary=f"ckpt step {step} ({tokens:,} tokens)")
    log(f"  ok   step {step} published ({digest[:12]})")
    return dict(state, result=out)
