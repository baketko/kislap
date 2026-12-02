"""Corpus-mix policy and decontamination primitives for the data kernels.

Pure and stdlib-only so it is unit-tested on the phone. The Kaggle data
kernel (``kislap/train/kernels/pilot_data``) owns the heavy lifting —
streaming, tokenizing, shard writing — and calls into this module for the
policy decisions and the shingle hash. The hash here is the **stdlib
reference** of the same polynomial hash the bench kernel computes with
numpy (``kernels/bench/run.py::_shingle_hashes``): the corpus builder drops
documents whose 13-token shingles appear in the eval sets, so the bench's
later decontamination pass should find (near) zero — one definition, two
implementations, pinned equal by the data kernel at start-up.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

# --- decontamination constants (must match kernels/bench/run.py) ----------
NGRAM = 13
SHINGLE_BASE = 1_000_003
_MASK64 = (1 << 64) - 1


def shingle_hashes(ids: Sequence[int], n: int = NGRAM) -> List[int]:
    """Polynomial rolling hashes of every n-gram of a token-id sequence.

    h[i] = sum_j ids[i+j] * base**(n-1-j)  (mod 2**64)

    This mirrors the bench kernel's vectorised uint64 arithmetic, where the
    wraparound *is* the modulus: applying ``% 2**64`` per step yields the
    same residues. Documents shorter than ``n`` produce no shingles.
    """
    length = len(ids) - n + 1
    if length <= 0:
        return []
    base = SHINGLE_BASE
    out = []
    for i in range(length):
        h = 0
        for j in range(n):
            h = (h * base + ids[i + j]) & _MASK64
        out.append(h)
    return out


class ShingleSet:
    """A set of token n-gram hashes — the eval-side contamination probe."""

    def __init__(self, n: int = NGRAM):
        self.n = n
        self._hashes: set = set()

    def __len__(self) -> int:
        return len(self._hashes)

    @property
    def hashes(self) -> set:
        """The raw hash set — for kernels that probe with a faster
        (vectorised) implementation of the same hash function."""
        return self._hashes

    def add_ids(self, ids: Sequence[int]) -> None:
        self._hashes.update(shingle_hashes(ids, self.n))

    def contaminated(self, ids: Sequence[int]) -> bool:
        """True if any n-gram of ``ids`` was added to the set."""
        if len(ids) < self.n:
            return False
        hashes = self._hashes
        for h in shingle_hashes(ids, self.n):
            if h in hashes:
                return True
        return False


# --- mixture ---------------------------------------------------------------


def resolve_quotas(
    mix: Sequence[Tuple[str, str, "str | None", float]],
    target_tokens: int,
    val_tokens: int,
) -> List[Dict[str, object]]:
    """Turn a (group, dataset, config, share) mix into per-source quotas.

    The shares must cover the target (sum ≈ 1.0) and every share must be
    positive — a source with a zero share is a config mistake, not a source
    to silently skip. Quotas are integers; the rounding residue is given to
    the largest source so the quotas sum to exactly ``target_tokens``.
    """
    total = sum(m[3] for m in mix)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"mix shares sum to {total!r}, expected 1.0")
    if any(s <= 0 for *_rest, s in mix):
        raise ValueError("mix shares must all be positive")
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    quotas: List[Dict[str, object]] = []
    assigned = 0
    for group, dataset, config, share in mix:
        quota = int(target_tokens * share)
        assigned += quota
        quotas.append(
            {
                "group": group,
                "dataset": dataset,
                "config": config,
                "share": share,
                "quota": quota,
                "val_quota": int(val_tokens * share),
            }
        )
    largest = max(range(len(quotas)), key=lambda k: int(quotas[k]["quota"]))
    quotas[largest]["quota"] = int(quotas[largest]["quota"]) + target_tokens - assigned
    return quotas


class WeightedInterleaver:
    """Picks the next source to draw from, weighted by remaining quota.

    Sources are consumed in an interleaved order instead of sequentially so
    every written shard carries the corpus mixture rather than a block of a
    single source (the shard-order risk the audit flagged for the real run).
    Pure: the caller supplies the rng, so schedules are reproducible.
    """

    def __init__(self, quotas: Sequence[int], rng):
        self._remaining = [int(q) for q in quotas]
        self._rng = rng
        self._total = sum(self._remaining)

    def __len__(self) -> int:
        return self._total

    def next_index(self) -> int:
        """Index of the source to draw from, or -1 when every quota is met."""
        total = self._total
        if total <= 0:
            return -1
        pick = self._rng.randrange(total)
        for i, remaining in enumerate(self._remaining):
            if pick < remaining:
                return i
            pick -= remaining
        return -1  # unreachable; keeps type-checkers honest

    def credit(self, index: int, tokens: int) -> None:
        """Record that ``tokens`` were drawn from source ``index``."""
        if tokens <= 0:
            return
        before = self._remaining[index]
        self._remaining[index] = max(0, before - tokens)
        self._total -= before - self._remaining[index]

    def retire(self, index: int) -> None:
        """Take source ``index`` out of the schedule entirely.

        For a stream that ended before its quota: the scheduler must stop
        picking it (the under-delivery check handles the shortfall), and
        leaving the weight in would make ``next_index`` return it forever.
        """
        self.credit(index, self._remaining[index])
