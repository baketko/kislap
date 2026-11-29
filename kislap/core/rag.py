"""RAG: chunk → index → retrieve → **cite**.

The last word is the important one. A small model asked a question will
happily answer from its weights whether or not the retrieved context
supported the answer. RAG without citations is just a longer prompt; RAG
*with* citations is a system where an answer can be checked against the
source that supposedly backed it — which is exactly what Verified Mode
needs (§5.8).

Every chunk therefore carries:

* a **source id** — the document it came from (a path, a URL, a dataset row
  id), so a claim can be traced to an artifact;
* a **position** — where in that document, so a claim can be located;
* a **citation id** — a short, stable handle (``src#3``) that fits in a
  model answer and resolves back to the document.

The index is BM25 (stdlib, deterministic). An embedding index can be layered
on later; nothing here depends on one.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .textindex import BM25Index, Hit

# Default chunk shape: long enough to carry a fact with its context, short
# enough that 64k of context can hold many of them.
DEFAULT_CHUNK_CHARS = 1200
DEFAULT_OVERLAP_CHARS = 150

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    """A retrieved piece of a document."""

    id: str
    text: str
    source: str
    position: int = 0
    score: float = 0.0

    @property
    def citation(self) -> str:
        """The short handle a model writes in its answer."""
        return f"{self.source}#{self.position}"

    def to_json(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "position": self.position,
            "score": round(self.score, 6),
            "citation": self.citation,
        }


@dataclass
class Document:
    """An indexed document and its chunks."""

    source: str
    text: str
    chunks: List[Chunk] = field(default_factory=list)
    digest: str = ""

    def to_json(self) -> Dict[str, object]:
        return {
            "source": self.source,
            "chars": len(self.text),
            "chunks": len(self.chunks),
            "digest": self.digest,
        }


def digest_text(text: str) -> str:
    """A stable content digest, used to detect a changed document."""
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def chunk_text(
    text: str,
    source: str,
    max_chars: int = DEFAULT_CHUNK_CHARS,
    overlap: int = DEFAULT_OVERLAP_CHARS,
) -> List[Chunk]:
    """Split a document into overlapping chunks.

    Paragraphs are the unit: a chunk never starts mid-sentence unless a
    single paragraph is longer than ``max_chars``, in which case it is
    split on sentence boundaries and only then on a hard character cut.
    The overlap keeps a fact that straddles a boundary retrievable.
    """
    text = text or ""
    if not text.strip():
        return []
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must satisfy 0 <= overlap < max_chars")

    chunks: List[Chunk] = []
    position = 0
    for paragraph in _split_long_paragraphs(text, max_chars):
        if len(paragraph) > max_chars:
            body = paragraph
            while body:
                piece = body[:max_chars]
                chunks.append(_make_chunk(piece, source, position))
                position += 1
                if len(body) <= max_chars:
                    break
                body = body[max_chars - overlap:]
            continue
        chunks.append(_make_chunk(paragraph, source, position))
        position += 1
    return chunks


def _split_long_paragraphs(text: str, max_chars: int) -> List[str]:
    """Paragraphs, with an over-long paragraph split on sentence ends."""
    parts: List[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            parts.append(paragraph)
            continue
        # Split on sentence boundaries, greedily.
        buffer = ""
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            if not sentence:
                continue
            if len(buffer) + len(sentence) + 1 <= max_chars:
                buffer = f"{buffer} {sentence}".strip() if buffer else sentence
                continue
            if buffer:
                parts.append(buffer)
            while len(sentence) > max_chars:
                parts.append(sentence[:max_chars])
                sentence = sentence[max_chars:]
            buffer = sentence
        if buffer:
            parts.append(buffer)
    return parts


def _make_chunk(text: str, source: str, position: int) -> Chunk:
    chunk_id = hashlib.sha256(
        f"{source}|{position}|{text}".encode("utf-8")
    ).hexdigest()[:12]
    return Chunk(id=chunk_id, text=text.strip(), source=source, position=position)


class RagIndex:
    """A retrievable, citable collection of documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self._index = BM25Index(k1=k1, b=b)
        self._chunks: Dict[str, Chunk] = {}
        self._documents: Dict[str, Document] = {}

    # -- building -------------------------------------------------------

    def add_document(self, source: str, text: str) -> Document:
        """Index a document. Re-adding the same source replaces it."""
        if not source:
            raise ValueError("a document needs a source id")
        self.remove_document(source)
        chunks = chunk_text(text, source)
        for chunk in chunks:
            self._chunks[chunk.id] = chunk
            self._index.add(chunk.id, chunk.text)
        document = Document(source=source, text=text, chunks=chunks, digest=digest_text(text))
        self._documents[source] = document
        return document

    def remove_document(self, source: str) -> bool:
        document = self._documents.pop(source, None)
        if document is None:
            return False
        for chunk in document.chunks:
            self._chunks.pop(chunk.id, None)
            self._index.remove(chunk.id)
        return True

    def clear(self) -> None:
        self._index.clear()
        self._chunks.clear()
        self._documents.clear()

    # -- inspecting -----------------------------------------------------

    def __len__(self) -> int:
        return len(self._documents)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    def sources(self) -> List[str]:
        return sorted(self._documents)

    def documents(self) -> List[Document]:
        return [self._documents[s] for s in self.sources()]

    def get(self, chunk_id: str) -> Optional[Chunk]:
        return self._chunks.get(chunk_id)

    # -- retrieving -----------------------------------------------------

    def search(self, query: str, k: int = 5,
               sources: Optional[Iterable[str]] = None) -> List[Chunk]:
        """Retrieve the chunks most relevant to a query."""
        allowed = None
        if sources is not None:
            wanted = set(sources)
            allowed = {c.id for c in self._chunks.values() if c.source in wanted}
            if not allowed:
                return []
        hits: List[Hit] = self._index.search(query, k=max(k * 4, k), allowed=allowed)
        results: List[Chunk] = []
        for hit in hits:
            chunk = self._chunks.get(hit.doc_id)
            if chunk is None:
                continue
            results.append(Chunk(id=chunk.id, text=chunk.text, source=chunk.source,
                                 position=chunk.position, score=hit.score))
        return results[:k]

    # -- citing ---------------------------------------------------------

    def citations(self, chunks: Sequence[Chunk]) -> Dict[str, Dict[str, object]]:
        """The citation table for a set of retrieved chunks.

        This is what a Verified Mode claim is checked against: every
        ``[source#position]`` handle in an answer must resolve here.
        """
        table: Dict[str, Dict[str, object]] = {}
        for chunk in chunks:
            table[chunk.citation] = {
                "source": chunk.source,
                "position": chunk.position,
                "chunk_id": chunk.id,
                "digest": self._documents[chunk.source].digest
                if chunk.source in self._documents else "",
                "chars": len(chunk.text),
            }
        return table

    def prompt_block(self, chunks: Sequence[Chunk]) -> str:
        """The retrieved context, formatted for the prompt, with citation handles."""
        if not chunks:
            return ""
        lines = ["Context (cite the source handle after each claim):"]
        for chunk in chunks:
            lines.append(f"[{chunk.citation}] {chunk.text}")
        return "\n\n".join(lines)

    def context_for(self, query: str, k: int = 5) -> Tuple[str, List[Chunk]]:
        """Search and format in one call — the common path."""
        chunks = self.search(query, k=k)
        return self.prompt_block(chunks), chunks

    def to_json(self) -> List[Dict[str, object]]:
        return [d.to_json() for d in self.documents()]
