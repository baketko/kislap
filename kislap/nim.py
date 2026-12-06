"""NVIDIA NIM client — teachers for distillation data and Boosted mode.

The NIM API key normally lives in opencode's own credential store
(``~/.local/share/opencode/opencode.db`` → ``credential`` → integration
``nvidia``). We read it read-only; nothing here writes secrets anywhere.
"""
from __future__ import annotations

import http.client
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .core.modes import THINK_CLOSE, THINK_OPEN

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
OPENCODE_DB = os.path.join(
    os.path.expanduser("~"), ".local", "share", "opencode", "opencode.db"
)


class NimError(Exception):
    pass


def mask_key(key: str) -> str:
    """Mask a secret for display. Never show full keys anywhere.

    Only a *known constant* prefix is echoed back (``nvapi-`` for NIM keys):
    everything else is replaced, and at most the last 4 characters survive —
    the usual "identify the credential" tail. The previous versions leaked
    key material (``key[:9]`` showed 3 secret chars past ``nvapi-``; a naive
    ``key[:6]`` would leak a character of any *other* key shape, e.g. a
    ``KGAT_`` token).
    """
    if not key:
        return ""
    prefix = "nvapi-" if key.startswith("nvapi-") else ""
    if len(key) - len(prefix) <= 8:
        return prefix + "…"
    return prefix + "…" + key[-4:]


def key_from_opencode_db(db_path: str = OPENCODE_DB) -> Optional[str]:
    """Read the NVIDIA NIM api key from opencode's credential store (read-only)."""
    if not os.path.exists(db_path):
        return None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT value FROM credential WHERE integration_id = 'nvidia' AND active = 1"
            ).fetchone()
        finally:
            con.close()
    except sqlite3.Error:
        return None
    if not row or not row[0]:
        return None
    raw = row[0]
    try:
        data = json.loads(raw)
        key = data.get("key")
        return key or None
    except (json.JSONDecodeError, AttributeError):
        return raw if raw.startswith("nvapi-") else None


@dataclass
class NimClient:
    """Minimal, dependency-free NIM chat client with retry/backoff."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    timeout: float = 60.0
    max_retries: int = 3

    def _request(self, path: str, payload: Optional[dict] = None) -> dict:
        url = f"{self.base_url.rstrip('/')}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        method = "POST" if data is not None else "GET"
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                last_error = e
                if e.code not in (429, 500, 502, 503, 504):
                    raise NimError(f"HTTP {e.code}: {e.read()[:300]!r}") from e
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                OSError,
                http.client.HTTPException,
                json.JSONDecodeError,
            ) as e:
                # Flaky phone network: resets/SSL EOF/partial reads are transient.
                last_error = e
            if attempt + 1 < self.max_retries:
                time.sleep(1.5 * (attempt + 1))
        raise NimError(f"NIM request failed after {self.max_retries} attempts: {last_error}")

    def list_models(self) -> List[str]:
        data = self._request("/models")
        return sorted(m.get("id", "") for m in data.get("data", []) if m.get("id"))

    def chat(
        self,
        model: str,
        messages: Sequence[Dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.6,
        top_p: float = 0.95,
        stop: Optional[Sequence[str]] = None,
        reasoning_effort: Optional[str] = None,
        include_reasoning: bool = False,
    ) -> str:
        """One chat completion.

        ``reasoning_effort`` is the teacher's thinking-depth control
        (``low`` / ``high`` / ``max`` on GLM-5.3-Flash; also accepted by other
        reasoning models). It is passed through *unchanged* rather than
        defaulted here, because the model cards disagree: GLM-5.3-Flash
        defaults to ``max`` when the field is absent or unrecognised, which is
        exactly the wrong default for distilling a small student -- it would
        produce 2,000-token think blocks to teach a 500M model to be brief.
        A caller that does not pass it gets the teacher's own default; the
        distillation pipeline passes it explicitly.

        ``include_reasoning`` keeps the teacher's **own** reasoning instead of
        discarding it. NIM returns it in a separate ``reasoning_content``
        field on the message, next to ``content``; the API's own usage block
        counts it (``usage.completion_tokens_details.reasoning_tokens``). The
        default is to drop it, because the runtime shows a model's answer to a
        user and the dialect markers are an internal wire format.

        The distillation path sets it, and the reasoning is returned **in the
        harness's own dialect** -- wrapped in ``<|think|>…</|think|>`` and
        placed *before* the content, exactly where the runtime's parser expects
        it. Two reasons this is the right place to do it:

        * the reasoning is real teacher reasoning, captured where the API
          produced it, instead of a model asked to re-type its own thinking
          inline. Asked to do that, GLM emitted a think block on the first
          message and then stopped doing it -- so the SFT corpus lost the
          reasoning on two thirds of its turns, and the final answer had no
          think block at all (audit 14, measured on the live teacher);
        * the dialect stays in one place. ``kislap.core.modes`` already owns
          the markers, so the wire format has exactly one definition.

        If the teacher already inlined a think block in ``content``, the
        returned text is left alone: two blocks would confuse the parser and
        the compressor.
        """
        payload: Dict[str, Any] = {
            "model": model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if reasoning_effort:
            payload["reasoning_effort"] = str(reasoning_effort)
        if stop:
            payload["stop"] = list(stop)
        data = self._request("/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            raise NimError("NIM returned no choices")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        if not include_reasoning:
            return content
        reasoning = str(message.get("reasoning_content") or "").strip()
        if not reasoning or THINK_OPEN in content:
            return content
        return f"{THINK_OPEN}{reasoning}{THINK_CLOSE}\n{content}".strip()
