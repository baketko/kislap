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
* ``remember`` — write one typed memory entry. Returns its id and a
  citable handle.
* ``recall`` — search memory. Returns entries with ids and timestamps.

**Every tool returns its evidence in the verifier's own syntax.** A tool
that returns a fact but not the handle that proves it forces the model to
guess a citation format — and the guess is wrong, so the answer is flagged
"no evidence" and the teacher retries forever. The handle is printed at the
end of the output (``evidence: mem#1 [memory round-tripped]``) so the
model can copy it verbatim into its answer. This is what makes a RAG or
memory trajectory *checkable* instead of merely plausible (audit 14, found
by running the live GLM teacher rather than by reading the code).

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
        check_name = f"search_docs returned {len(chunks)} hit(s)"
        if verifier is not None:
            verifier.add_check(check_name, len(chunks) > 0)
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
                # The document itself is an artifact this run really
                # produced. Without this, an answer that names the file it
                # read is flagged as "names an artifact this run did not
                # produce" — the verifier's rule, met honestly (audit 14,
                # found by running the live teacher).
                verifier.add_artifact(chunk.source)
            lines.append(json.dumps({
                "citation": chunk.citation,
                "source": chunk.source,
                "text": chunk.text,
            }, ensure_ascii=False))
        # The evidence handle is repeated at the end, in the exact form the
        # verifier accepts, so the teacher can cite it without guessing.
        lines.append(f"evidence: [{check_name}]")
        return "\n".join(lines)

    registry.register(
        ToolSpec("search_docs", "search the indexed documents; returns "
                  "citation handles you may cite",
                 (("query", "string", True), ("limit", "integer", False))),
        search_docs,
    )


def _memory_handle(store: MemoryStore, entry_id: str) -> Optional[str]:
    """The citation handle of a stored entry: ``mem#<position>``.

    The handle is *positional* (``mem#1`` is the first entry the store
    accepted), not the entry's random id. Two reasons:

    * the verifier's citation grammar is ``source#position``
      (``notes.md#0``), and a handle in that shape is copyable from the
      tool output — the teacher can cite what it just read;
    * it is stable, so a replayed run cites the same handle and the
      training data is reproducible.

    The entry's own id is still in the tool output; the handle is the
    citable form.
    """
    for position, entry in enumerate(store.entries(), start=1):
        if entry.id == entry_id:
            return f"mem#{position}"
    return None


def register_memory_tools(registry: ToolRegistry, store: MemoryStore,
                          verifier: Optional[Verifier] = None) -> None:

    def remember(args: Dict[str, Any]) -> str:
        entry = store.add(
            str(args["text"]), type=str(args["type"]),
            source=str(args.get("source", "agent")),
            tags=[t for t in str(args.get("tags", "")).split(",") if t],
        )
        # The store really persisted it: re-read it from disk and check it
        # came back. A "remembered" fact that does not round-trip through
        # the file is not a memory.
        round_trip = store.get(entry.id)
        check_name = f"memory {entry.id} round-tripped"
        passed = round_trip is not None and round_trip.text == entry.text
        if verifier is not None:
            verifier.add_check(check_name, passed)
        handle = _memory_handle(store, entry.id)
        if verifier is not None and handle:
            verifier.add_citation(handle, {
                "source": "memory",
                "id": entry.id,
                "type": entry.type,
                "text": entry.text[:400],
            })
        # The evidence handle is repeated in the exact form the verifier
        # accepts (a citation handle and a bracketed check name), so the
        # model can cite what it just proved instead of guessing a format
        # (audit 14).
        return (f"stored memory {entry.id} (type={entry.type}) - "
                f"evidence: {handle or 'none'} [{check_name}]")

    def recall(args: Dict[str, Any]) -> str:
        search_kwargs: Dict[str, Any] = {"k": int(args.get("limit", 5))}
        if args.get("type"):
            wanted = str(args["type"])
            if wanted not in MEMORY_TYPES:
                return (f"unknown memory type {wanted!r}; expected one of "
                        + ", ".join(sorted(MEMORY_TYPES)))
            search_kwargs["types"] = (wanted,)
        hits = store.search(str(args["query"]), **search_kwargs)
        check_name = f"recall returned {len(hits)} hit(s)"
        if verifier is not None:
            verifier.add_check(check_name, len(hits) > 0)
        if not hits:
            return "no matching memory"
        lines = []
        for hit in hits:
            entry = store.get(hit.doc_id)
            if entry is None:
                continue
            handle = _memory_handle(store, entry.id)
            if verifier is not None and handle:
                verifier.add_citation(handle, {
                    "source": "memory",
                    "id": entry.id,
                    "type": entry.type,
                    "text": entry.text[:400],
                })
            lines.append(json.dumps(
                {"id": entry.id, "handle": handle, "type": entry.type,
                 "text": entry.text,
                 "timestamp": entry.timestamp, "score": round(hit.score, 6)},
                ensure_ascii=False))
        if not lines:
            return "no matching memory"
        lines.append(f"evidence: [{check_name}]")
        return "\n".join(lines)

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
