"""A small, dependency-free BM25 index — the retrieval engine under both
durable memory and RAG.

Why BM25 and not embeddings:

* it is **stdlib-only**, so it runs on the phone and inside the local test
  gate with no model and no network;
* it is **deterministic** — the same corpus and query give the same ranking,
  which is what makes a retrieval claim reproducible;
* it degrades gracefully — an optional embedding index can be layered on
  top later, but the system is complete without one.

The implementation is textbook Okapi BM25: term-frequency saturation, a
length-normalisation factor, and an inverse-document-frequency weight.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Letters (including the Latin-extended range Filipino uses: ñ, á, é, í, ó, ú)
# and digits. Everything else is a separator.
_TOKEN_RE = re.compile(r"[^0-9A-Za-zÀ-ɏ]+")


def tokenize(text: str) -> List[str]:
    """Split text into lowercase word tokens.

    ``"Magandang umaga, Ka! "`` → ``["magandang", "umaga", "ka"]``.
    """
    if not text:
        return []
    return [t for t in _TOKEN_RE.split(text.lower()) if t]


@dataclass(frozen=True)
class Hit:
    """One search result."""

    doc_id: str
    score: float
    tokens: int = 0

    def to_json(self) -> Dict[str, object]:
        return {"doc_id": self.doc_id, "score": round(self.score, 6), "tokens": self.tokens}


class BM25Index:
    """An Okapi BM25 index over short documents.

    The index is a *deep* module: the caller adds documents and searches;
    the scoring internals, the IDF computation and the tie-breaking live
    inside. Ties break on ``doc_id`` so the ranking is stable across runs.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._docs: Dict[str, List[str]] = {}
        self._tf: Dict[str, Counter] = {}
        self._df: Counter = Counter()
        self._total_len = 0

    # -- building -------------------------------------------------------

    def add(self, doc_id: str, text: str) -> None:
        """Add (or replace) a document."""
        tokens = tokenize(text)
        self._docs[doc_id] = tokens
        self._tf[doc_id] = Counter(tokens)
        for term in set(tokens):
            self._df[term] += 1
        self._total_len += len(tokens)

    def remove(self, doc_id: str) -> bool:
        """Remove a document. Returns whether it was there."""
        if doc_id not in self._docs:
            return False
        for term in set(self._docs[doc_id]):
            self._df[term] -= 1
            if self._df[term] <= 0:
                del self._df[term]
        self._total_len -= len(self._docs[doc_id])
        del self._docs[doc_id]
        del self._tf[doc_id]
        return True

    def clear(self) -> None:
        self._docs.clear()
        self._tf.clear()
        self._df.clear()
        self._total_len = 0

    # -- measuring ------------------------------------------------------

    def __len__(self) -> int:
        return len(self._docs)

    @property
    def doc_ids(self) -> List[str]:
        return sorted(self._docs)

    @property
    def avg_doc_len(self) -> float:
        if not self._docs:
            return 0.0
        return self._total_len / len(self._docs)

    def idf(self, term: str) -> float:
        """The inverse document frequency of a term."""
        n = len(self._docs)
        df = self._df.get(term, 0)
        if df == 0:
            return 0.0
        # Robertson/Sparck-Jones IDF with the +1 guard (never negative).
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    # -- searching ------------------------------------------------------

    def score(self, doc_id: str, query_terms: Sequence[str]) -> float:
        """The BM25 score of one document against a query."""
        if doc_id not in self._docs:
            return 0.0
        tf = self._tf[doc_id]
        doc_len = len(self._docs[doc_id])
        avg = self.avg_doc_len or 1.0
        total = 0.0
        for term in query_terms:
            freq = tf.get(term, 0)
            if not freq:
                continue
            idf = self.idf(term)
            denom = freq + self.k1 * (1.0 - self.b + self.b * doc_len / avg)
            total += idf * (freq * (self.k1 + 1.0)) / denom
        return total

    def search(self, query: str, k: int = 5,
               allowed: Optional[Iterable[str]] = None) -> List[Hit]:
        """Rank documents against a query.

        ``allowed`` restricts the search to a subset of document ids (the
        memory store uses it for type filters). Results with a zero score
        are dropped — a document that shares no term with the query is not a
        weak match, it is not a match.
        """
        terms = tokenize(query)
        if not terms or not self._docs or k <= 0:
            return []
        allow = set(allowed) if allowed is not None else None
        hits: List[Hit] = []
        for doc_id in self._docs:
            if allow is not None and doc_id not in allow:
                continue
            score = self.score(doc_id, terms)
            if score <= 0.0:
                continue
            hits.append(Hit(doc_id=doc_id, score=score, tokens=len(self._docs[doc_id])))
        hits.sort(key=lambda h: (-h.score, h.doc_id))
        return hits[:k]


def rank(texts: Sequence[str], query: str, k: int = 5) -> List[Tuple[int, float]]:
    """Rank a plain list of strings (ids are their positions)."""
    index = BM25Index()
    for i, text in enumerate(texts):
        index.add(str(i), text)
    return [(int(h.doc_id), h.score) for h in index.search(query, k=k)]
