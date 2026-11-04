"""Minimal byte-level BPE — the smoke-test tokenizer.

The production tokenizer (48k vocab, SuperBPE-style bake-off) is trained on
Kaggle/Colab with HuggingFace ``tokenizers``. This pure-stdlib implementation
exists so the full data pipeline has an end-to-end, dependency-free local test
that runs on-device.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

Token = Tuple[int, ...]  # sequence of byte values


@dataclass
class BPEModel:
    """A trained byte-level BPE model."""

    merges: List[Tuple[Token, Token]] = field(default_factory=list)
    vocab: List[Token] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._token_to_id: Dict[Token, int] = {t: i for i, t in enumerate(self.vocab)}

    # ---- encoding ---------------------------------------------------------

    def encode_tokens(self, text: str) -> List[Token]:
        tokens: List[Token] = [(b,) for b in text.encode("utf-8")]
        for a, b in self.merges:
            newt = a + b
            out: List[Token] = []
            j = 0
            while j < len(tokens):
                if j + 1 < len(tokens) and tokens[j] == a and tokens[j + 1] == b:
                    out.append(newt)
                    j += 2
                else:
                    out.append(tokens[j])
                    j += 1
            tokens = out
        return tokens

    def encode(self, text: str) -> List[int]:
        return [self._token_to_id[t] for t in self.encode_tokens(text)]

    def decode_tokens(self, tokens: Iterable[Token]) -> str:
        return b"".join(bytes(t) for t in tokens).decode("utf-8")

    def decode(self, ids: Iterable[int]) -> str:
        return self.decode_tokens([self.vocab[i] for i in ids])

    def __len__(self) -> int:
        return len(self.vocab)


def train_bpe(text: str, num_merges: int, min_freq: int = 2) -> BPEModel:
    """Train a byte-level BPE by most-frequent-pair merging."""
    tokens: List[Token] = [(b,) for b in text.encode("utf-8")]
    merges: List[Tuple[Token, Token]] = []
    for _ in range(int(num_merges)):
        counts = Counter(zip(tokens, tokens[1:]))
        if not counts:
            break
        (a, b), freq = counts.most_common(1)[0]
        if freq < min_freq:
            break
        merges.append((a, b))
        newt = a + b
        out: List[Token] = []
        j = 0
        while j < len(tokens):
            if j + 1 < len(tokens) and tokens[j] == a and tokens[j + 1] == b:
                out.append(newt)
                j += 2
            else:
                out.append(tokens[j])
                j += 1
        tokens = out
    vocab: List[Token] = [(i,) for i in range(256)] + [a + b for (a, b) in merges]
    return BPEModel(merges=merges, vocab=vocab)
