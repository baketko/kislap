"""Tools that put RAG and durable memory inside the flat dialect.

Both modules existed as libraries before this file and had no way for a
*model* to reach them — that was the finding behind audit tracks 7 and 13:
"RAG and memory are library-only". A capability the model cannot call is a
capability only the developer has, so the loop cannot be trained on it and
requirement 8 ("native tools: tool calling, MCP, RAG, memory…") is only half
met.

What is registered here:

* ``search_docs`` — query the RAG index. Returns **citation handles**, and
  every handle it returns is added to the verifier's citation table at the
  moment of the call, so an answer that cites a handle the tool actually
  produced is verifiable, and an answer that invents one is flagged.
* ``remember`` — write one typed memory entry. Returns its id.
* ``recall`` — search memory. Returns entries with ids and timestamps.

Deliberately *not* registered: a write tool that accepts an arbitrary type
(the types are a closed set in ``MEMORY_TYPES`` and a model should not
extend them), and ``forget`` (deletion is a developer action, not a model
action — a model that can delete its own memory can hide its own mistakes).
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from .memory import MEMORY_TYPES, MemoryStore
from .rag import RagIndex
from .tools import ToolRegistry, ToolSpec
from .verify import Verifier


def register_rag_tools(registry: ToolRegistry, index: RagIndex,
                       verifier: Optional[Verifier] = None) -> None:
    """Add the retrieval tools. The verifier link is the point: a citation
    the index actually produced is checkable evidence."""

    def search_docs(args: Dict[str, Any]) -> str:
        query = str(args["query"])
        k = int(args.get("limit", 3))
        chunks = index.search(query, k=k)
        # A search that ran and returned hits is a check that passed: the
        # retrieval really happened, so an answer citing one of these handles
        # is measured rather than remembered. An empty result is still a
        # passed check (the search ran) — the citation table is what makes an
        # answer flaggable, not the check count.
        if verifier is not None:
            verifier.add_check(f"search_docs returned {len(chunks)} hit(s)",
                               len(chunks) > 0)
        if not chunks:
            return "no documents matched"
        # Register each returned handle as a resolving citation BEFORE the
        # answer can cite it: this is what makes Verified Mode meaningful
        # for a retrieved answer rather than decorative.
        lines = []
        for chunk in chunks:
            if verifier is not None:
                verifier.add_citation(chunk.citation, {
                    "source": chunk.source,
                    "chunk": chunk.id,
                    "text": chunk.text[:400],
                })
            lines.append(json.dumps({
                "citation": chunk.citation,
                "source": chunk.source,
                "text": chunk.text,
            }, ensure_ascii=False))
        return "\n".join(lines)

    registry.register(
        ToolSpec("search_docs", "search the indexed documents; returns "
                  "citation handles you may cite",
                 (("query", "string", True), ("limit", "integer", False))),
        search_docs,
    )


def register_memory_tools(registry: ToolRegistry, store: MemoryStore,
                          verifier: Optional[Verifier] = None) -> None:

    def remember(args: Dict[str, Any]) -> str:
        entry = store.add(
            str(args["text"]), type=str(args["type"]),
            source=str(args.get("source", "agent")),
            tags=[t for t in str(args.get("tags", "")).split(",") if t],
        )
        # The store really persisted it: re-read it from disk and check it
        # came back. A "remembered" fact that does not round-trip through the
        # file is not a memory.
        round_trip = store.get(entry.id)
        if verifier is not None:
            verifier.add_check(f"memory {entry.id} round-tripped",
                               round_trip is not None and round_trip.text == entry.text)
        return f"stored memory {entry.id} (type={entry.type})"

    def recall(args: Dict[str, Any]) -> str:
        search_kwargs: Dict[str, Any] = {"k": int(args.get("limit", 5))}
        if args.get("type"):
            wanted = str(args["type"])
            if wanted not in MEMORY_TYPES:
                return (f"unknown memory type {wanted!r}; expected one of "
                        + ", ".join(sorted(MEMORY_TYPES)))
            search_kwargs["types"] = (wanted,)
        hits = store.search(str(args["query"]), **search_kwargs)
        if verifier is not None:
            verifier.add_check(f"recall returned {len(hits)} hit(s)",
                               len(hits) > 0)
        if not hits:
            return "no matching memory"
        lines = []
        for hit in hits:
            entry = store.get(hit.doc_id)
            if entry is None:
                continue
            lines.append(json.dumps(
                {"id": entry.id, "type": entry.type, "text": entry.text,
                 "timestamp": entry.timestamp, "score": round(hit.score, 6)},
                ensure_ascii=False))
        return "\n".join(lines) if lines else "no matching memory"

    registry.register(
        ToolSpec("remember", "store one durable memory entry "
                  f"(type must be one of {', '.join(sorted(MEMORY_TYPES))})",
                 (("text", "string", True), ("type", "string", True),
                  ("source", "string", False), ("tags", "string", False))),
        remember,
    )
    registry.register(
        ToolSpec("recall", "search durable memory; returns ids you may cite",
                 (("query", "string", True), ("type", "string", False),
                  ("limit", "integer", False))),
        recall,
    )