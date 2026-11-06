"""Dataset source audit for the Kislap pretraining mix (stdlib only).

Queries the HuggingFace datasets-server ``/size`` endpoint for candidate
corpora (Filipino, Taglish, English, code) and renders a markdown report.
Stdlib-only so it runs and is tested on-device.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional

SIZE_ENDPOINT = "https://datasets-server.huggingface.co/size"

CANDIDATES: List[Dict[str, str]] = [
    # ---- Filipino / Tagalog ------------------------------------------------
    {"group": "filipino", "dataset": "uonlp/CulturaX", "config": "fil"},
    {"group": "filipino", "dataset": "HuggingFaceFW/fineweb-2", "config": "fil_Latn"},
    {"group": "filipino", "dataset": "allenai/MADLAD-400", "config": "fil"},
    {"group": "filipino", "dataset": "wikimedia/wikipedia", "config": "20231101.tl"},
    {"group": "filipino", "dataset": "MaAIos/HLPT2.0-filipino-subset", "config": "default"},
    {"group": "filipino", "dataset": "MaAIos/c4-filipino-subset", "config": "default"},
    # ---- Taglish (small, task-level) ---------------------------------------
    {"group": "taglish", "dataset": "mggy/taglish-socialmedia-dataset", "config": "default"},
    # ---- English ------------------------------------------------------------
    {"group": "english", "dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-100BT"},
    {"group": "english", "dataset": "HuggingFaceTB/smollm-corpus", "config": "fineweb-edu-dedup"},
    {"group": "english", "dataset": "karpathy/climbmix-400b-shuffle", "config": "default"},
    # ---- Code ---------------------------------------------------------------
    {"group": "code", "dataset": "codeparrot/codeparrot-clean", "config": "default"},
    {"group": "code", "dataset": "bigcode/starcoderdata", "config": "default"},
    {"group": "code", "dataset": "bigcode/the-stack-dedup", "config": "default"},
]

FetchFn = Callable[..., Any]


def default_fetch(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "kislap/0.0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def human_bytes(n: Optional[int]) -> str:
    if not n:
        return "—"
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(n)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


def parse_size(payload: Dict[str, Any], config: Optional[str] = None) -> Dict[str, Any]:
    """Extract rows/bytes for ``config`` (or the default config) from /size JSON."""
    size = payload.get("size") or {}
    splits = size.get("splits") or []
    rows = 0
    bytes_ = 0
    matched = False
    for s in splits:
        if config and s.get("config") != config:
            continue
        matched = True
        rows += int(s.get("num_rows") or 0)
        bytes_ += int(
            s.get("num_bytes_parquet_files") or s.get("num_bytes_original_files") or 0
        )
    if not splits:
        rows = int(size.get("num_rows") or 0)
        bytes_ = int(
            size.get("num_bytes_parquet_files")
            or size.get("num_bytes_original_files")
            or 0
        )
        matched = rows > 0 or bytes_ > 0
    return {"rows": rows, "bytes": bytes_, "matched": matched}


def fetch_size(
    dataset: str,
    config: Optional[str] = None,
    *,
    fetch: FetchFn = default_fetch,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    params = {"dataset": dataset}
    if config and config != "default":
        params["config"] = config
    url = SIZE_ENDPOINT + "?" + urllib.parse.urlencode(params)
    raw = fetch(url, timeout)
    payload = json.loads(raw)
    if "error" in payload and not payload.get("size"):
        raise ValueError(str(payload["error"])[:200])
    parsed = parse_size(payload, config if config != "default" else None)
    if not parsed["matched"] and config and config != "default":
        raise ValueError(f"config '{config}' not found")
    return parsed


def run_audit(fetch: FetchFn = default_fetch) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for entry in CANDIDATES:
        item = dict(entry)
        try:
            info = fetch_size(entry["dataset"], entry["config"], fetch=fetch)
            item.update(
                ok=True,
                rows=info["rows"],
                bytes=info["bytes"],
                error=None,
            )
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            item.update(ok=False, rows=0, bytes=0, error=f"{type(e).__name__}: {e}")
        results.append(item)
    return results


def render_markdown(results: List[Dict[str, Any]]) -> str:
    lines = [
        "| group | dataset | config | rows | size | status |",
        "|---|---|---|---:|---:|---|",
    ]
    for r in results:
        status = "ok" if r["ok"] else f"error: {r['error']}"
        lines.append(
            f"| {r['group']} | `{r['dataset']}` | {r['config']} | "
            f"{int(r['rows']):,} | {human_bytes(r['bytes'])} | {status} |"
        )
    return "\n".join(lines)
