"""Durable memory: typed entries in a JSONL file, retrieved with BM25.

Memory is what lets a small model be useful across turns and sessions. The
design is deliberately boring because the requirement is reliability, not
novelty:

* **JSONL on disk** — append-only, human-readable, survives a crash (a
  half-written last line is skipped on load), and needs no server.
* **Typed entries** — ``fact``, ``decision``, ``artifact``, ``preference``.
  The type drives the prompt the model sees and the filters a caller can
  apply, so "what do we prefer?" and "what did we decide?" are different
  questions with different answers.
* **Every entry is sourced** — an entry without a source is a guess, and a
  guess in a Verified Mode system is a liability. ``confidence`` is recorded
  but never silently raised.
* **Retrieval = BM25 + recency** — deterministic, stdlib-only, and good
  enough that an embedding index is an optional enhancement rather than a
  dependency.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

from .textindex import BM25Index, Hit

MEMORY_TYPES = ("fact", "decision", "artifact", "preference")

# How much a fresh entry is favoured over an old one, at maximum. The
# recency factor multiplies the BM25 score by (1 + RECENCY_WEIGHT * decay).
RECENCY_WEIGHT = 0.25
# Half-life of the recency boost, in seconds (7 days).
RECENCY_HALF_LIFE = 7 * 24 * 3600.0


@dataclass
class MemoryEntry:
    """One remembered thing."""

    id: str
    type: str
    text: str
    source: str = ""
    confidence: float = 1.0
    timestamp: float = 0.0
    tags: List[str] = field(default_factory=list)

    def to_json(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "type": self.type,
            "text": self.text,
            "source": self.source,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
            "tags": list(self.tags),
        }

    @classmethod
    def from_json(cls, obj: Dict[str, object]) -> "MemoryEntry":
        try:
            confidence = float(obj.get("confidence", 1.0))
        except (TypeError, ValueError):
            confidence = 1.0
        try:
            timestamp = float(obj.get("timestamp", 0.0))
        except (TypeError, ValueError):
            timestamp = 0.0
        tags = obj.get("tags") or []
        if not isinstance(tags, list):
            tags = []
        return cls(
            id=str(obj.get("id", "")),
            type=str(obj.get("type", "fact")),
            text=str(obj.get("text", "")),
            source=str(obj.get("source", "")),
            confidence=max(0.0, min(1.0, confidence)),
            timestamp=timestamp,
            tags=[str(t) for t in tags],
        )

    def to_line(self) -> str:
        return json.dumps(self.to_json(), ensure_ascii=False, sort_keys=True)


class MemoryStore:
    """A durable, typed memory.

    The store owns the file format, the id scheme, the index and the
    retrieval policy. The caller only ever sees entries and hits.
    """

    def __init__(self, path: str, now: Optional[float] = None) -> None:
        self.path = path
        self._clock = now
        self._entries: List[MemoryEntry] = []
        self._index = BM25Index()
        self._seq = 0
        self.load()

    # -- time -----------------------------------------------------------

    def _now(self) -> float:
        if self._clock is not None:
            return self._clock
        return time.time()

    # -- persistence ----------------------------------------------------

    def load(self) -> int:
        """Read the store from disk. A corrupt line is skipped, not fatal."""
        self._entries = []
        self._index = BM25Index()
        self._seq = 0
        if not os.path.exists(self.path):
            return 0
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a half-written last line
                if not isinstance(obj, dict):
                    continue
                entry = MemoryEntry.from_json(obj)
                if not entry.id or not entry.text:
                    continue
                self._entries.append(entry)
                self._index.add(entry.id, self._index_text(entry))
                self._seq += 1
        return len(self._entries)

    def _append(self, entry: MemoryEntry) -> None:
        directory = os.path.dirname(os.path.abspath(self.path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(entry.to_line() + "\n")

    # -- writing --------------------------------------------------------

    def add(
        self,
        text: str,
        type: str = "fact",
        source: str = "",
        confidence: float = 1.0,
        tags: Optional[Sequence[str]] = None,
        entry_id: Optional[str] = None,
    ) -> MemoryEntry:
        """Remember something. Returns the stored entry."""
        text = (text or "").strip()
        if not text:
            raise ValueError("cannot store an empty memory")
        if type not in MEMORY_TYPES:
            raise ValueError(f"unknown memory type {type!r}; expected one of {MEMORY_TYPES}")
        stamp = self._now()
        self._seq += 1
        if entry_id:
            mem_id = entry_id
        else:
            digest = hashlib.sha256(
                f"{stamp:.6f}|{self._seq}|{type}|{text}".encode("utf-8")
            ).hexdigest()[:12]
            mem_id = f"mem_{digest}"
        entry = MemoryEntry(
            id=mem_id,
            type=type,
            text=text,
            source=source,
            confidence=max(0.0, min(1.0, float(confidence))),
            timestamp=stamp,
            tags=list(tags or []),
        )
        self._entries.append(entry)
        self._index.add(entry.id, self._index_text(entry))
        self._append(entry)
        return entry

    @staticmethod
    def _index_text(entry: MemoryEntry) -> str:
        """What the index sees — the text plus its type and tags."""
        parts = [entry.text, entry.type, *entry.tags]
        return " ".join(p for p in parts if p)

    # -- reading --------------------------------------------------------

    def entries(self, type: Optional[str] = None) -> List[MemoryEntry]:
        """All entries, oldest first, optionally filtered by type."""
        if type is None:
            return list(self._entries)
        return [e for e in self._entries if e.type == type]

    def get(self, mem_id: str) -> Optional[MemoryEntry]:
        for entry in self._entries:
            if entry.id == mem_id:
                return entry
        return None

    def remove(self, mem_id: str) -> bool:
        for i, entry in enumerate(self._entries):
            if entry.id == mem_id:
                del self._entries[i]
                self._index.remove(mem_id)
                self._rewrite()
                return True
        return False

    def _rewrite(self) -> None:
        directory = os.path.dirname(os.path.abspath(self.path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            for entry in self._entries:
                fh.write(entry.to_line() + "\n")

    def __len__(self) -> int:
        return len(self._entries)

    # -- retrieval ------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 5,
        types: Optional[Iterable[str]] = None,
        now: Optional[float] = None,
    ) -> List[Hit]:
        """Retrieve the entries most relevant to a query.

        The BM25 score is multiplied by a recency factor: a fresh entry can
        outrank an older, slightly better-matching one, but only by up to
        ``RECENCY_WEIGHT`` (25%).
        """
        allowed = None
        if types is not None:
            wanted = set(types)
            allowed = {e.id for e in self._entries if e.type in wanted}
            if not allowed:
                return []
        hits = self._index.search(query, k=max(k * 4, k), allowed=allowed)
        stamp = self._now() if now is None else now
        scored: List[Hit] = []
        for hit in hits:
            entry = self.get(hit.doc_id)
            if entry is None:
                continue
            age = max(0.0, stamp - entry.timestamp)
            decay = 0.5 ** (age / RECENCY_HALF_LIFE)
            factor = 1.0 + RECENCY_WEIGHT * decay
            scored.append(Hit(doc_id=hit.doc_id, score=hit.score * factor, tokens=hit.tokens))
        scored.sort(key=lambda h: (-h.score, h.doc_id))
        return scored[:k]

    def prompt_block(self, query: str, k: int = 5,
                     types: Optional[Iterable[str]] = None) -> str:
        """The memory the model should see for a query, as prompt text."""
        hits = self.search(query, k=k, types=types)
        if not hits:
            return ""
        lines = ["Relevant memory:"]
        for hit in hits:
            entry = self.get(hit.doc_id)
            if entry is None:
                continue
            source = f" (source: {entry.source})" if entry.source else ""
            lines.append(f"- [{entry.type}] {entry.text}{source}")
        return "\n".join(lines)

    def to_json(self) -> List[Dict[str, object]]:
        return [e.to_json() for e in self._entries]
