"""Pure-stdlib loader for a HuggingFace ``tokenizer.json`` (byte-level BPE).

Why this exists
---------------
The corpus was tokenized on Kaggle with the Rust ``tokenizers`` library, but
the phone cannot install it (no wheels for Android/Termux) and the on-device
paths — the console, the reference model, any local generation — need the
*exact* ids the GPU saw. A tokenizer that is merely close is worse than none:
a mismatched vocabulary silently poisons a fine-tune or a benchmark.

This module reproduces the pipeline the bake-off wrote: the GPT-2 byte
alphabet, GPT-2 pre-tokenization, rank-ordered BPE merges, added special
tokens and the ByteLevel decoder. It is deliberately strict — a normalizer, a
post-processor or a model type it does not implement raises at load time
instead of returning plausible-looking ids.

It is a correctness tool, not a fast one. Tokenizing a corpus belongs on
Kaggle; this is for prompts, tests and small local evaluations.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class TokenizerFormatError(ValueError):
    """The file is valid JSON but not a tokenizer this loader can reproduce."""


# ---------------------------------------------------------------------------
# Byte-level alphabet (GPT-2's ``bytes_to_unicode``)
# ---------------------------------------------------------------------------


def bytes_to_unicode() -> Dict[int, str]:
    """The reversible byte→char map GPT-2 uses to keep every byte printable.

    Bytes 33..126, 161..172 and 174..255 already map to themselves; the
    remaining 68 (controls, space, DEL, soft hyphen) are shifted into the
    256+ plane. The map is a bijection, which is what makes byte-level BPE
    lossless for any UTF-8 input.
    """
    bs = list(range(ord("!"), ord("~") + 1))
    bs += list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_TO_CHAR = bytes_to_unicode()
_CHAR_TO_BYTE = {ch: b for b, ch in _BYTE_TO_CHAR.items()}
_BYTE_CHARS = tuple(_BYTE_TO_CHAR[b] for b in range(256))


# ---------------------------------------------------------------------------
# GPT-2 pre-tokenization
#
# The Rust pattern is
#   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
# Python's ``re`` has no ``\p{L}``/``\p{N}``, so the same alternation is
# implemented directly. A scanned split beats a translated regex here because
# it is exact: ``isalpha`` is precisely the Unicode L* categories. For
# numbers, ``isnumeric`` is *wider* than ``\p{N}`` — it also accepts
# Numeric_Type=Numeric hanzi such as 五, which Unicode classes as letters —
# but the class order below settles every such character as a letter before
# the numeric branch is consulted, so the effective classes match Rust
# exactly. The parity kernel pins this with dedicated CJK-numeral probes.
# ---------------------------------------------------------------------------

_CONTRACTIONS = ("s", "t", "re", "ve", "m", "ll", "d")

# Python's ``str.isspace`` includes four C0 separators that Unicode does not
# count as White_Space (which is what the Rust regex's ``\s`` matches).
_NOT_WHITE_SPACE = frozenset("\u001c\u001d\u001e\u001f")

_CLASS_CACHE: Dict[str, str] = {}


def _char_class(ch: str) -> str:
    """``space``, ``letter``, ``number`` or ``other`` — the GPT-2 classes."""
    cls = _CLASS_CACHE.get(ch)
    if cls is None:
        if ch.isspace() and ch not in _NOT_WHITE_SPACE:
            cls = "space"
        elif ch.isalpha():
            cls = "letter"
        elif ch.isnumeric():
            cls = "number"
        else:
            cls = "other"
        _CLASS_CACHE[ch] = cls
    return cls


def gpt2_split(text: str) -> List[str]:
    """Split ``text`` exactly as the ByteLevel pre-tokenizer does.

    Every character belongs to one of four classes, so the split is total:
    the pieces concatenate back to ``text`` with nothing lost.
    """
    out: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "'":
            end = 0
            for suffix in _CONTRACTIONS:
                if text.startswith(suffix, i + 1):
                    end = i + 1 + len(suffix)
                    break
            if end:
                out.append(text[i:end])
                i = end
                continue
        if ch == " " and i + 1 < n and _char_class(text[i + 1]) != "space":
            # `` ?\p{L}+`` / `` ?\p{N}+`` / `` ?[^\s\p{L}\p{N}]+``: at most one
            # literal space, and only when something of that class follows.
            cls = _char_class(text[i + 1])
            j = i + 2
            while j < n and _char_class(text[j]) == cls:
                j += 1
            out.append(text[i:j])
            i = j
        elif _char_class(ch) == "space":
            # ``\s+(?!\S)`` then ``\s+``: a whitespace run that is followed by
            # a non-space keeps its last character for the next piece, so the
            # next word can carry it (the "hello  world" -> " ", " world" case).
            j = i
            while j < n and _char_class(text[j]) == "space":
                j += 1
            if j < n and j - i >= 2:
                out.append(text[i:j - 1])
                i = j - 1
            else:
                out.append(text[i:j])
                i = j
        else:
            cls = _char_class(ch)
            j = i + 1
            while j < n and _char_class(text[j]) == cls:
                j += 1
            out.append(text[i:j])
            i = j
    return out


# ---------------------------------------------------------------------------
# Added tokens
# ---------------------------------------------------------------------------


class AddedToken:
    """One entry of ``added_tokens``: a literal string with a fixed id."""

    __slots__ = ("id", "content", "special", "single_word", "lstrip", "rstrip")

    def __init__(self, data: Dict[str, Any]) -> None:
        self.id = int(data["id"])
        self.content = str(data["content"])
        self.special = bool(data.get("special", False))
        self.single_word = bool(data.get("single_word", False))
        self.lstrip = bool(data.get("lstrip", False))
        self.rstrip = bool(data.get("rstrip", False))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"AddedToken(id={self.id}, content={self.content!r})"


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------


class Tokenizer:
    """A byte-level BPE tokenizer loaded from ``tokenizer.json``.

    Only the subset of the format this project writes is supported, and every
    unsupported feature is rejected loudly: ``normalizer``, ``post_processor``,
    ``byte_fallback``, ``ignore_merges``, added tokens with ``lstrip`` /
    ``rstrip`` / ``single_word``, and pre-tokenizers other than ByteLevel.
    """

    def __init__(
        self,
        vocab: Dict[str, int],
        merges: Sequence[Tuple[str, str]],
        added_tokens: Sequence[AddedToken] = (),
        *,
        use_regex: bool = True,
        add_prefix_space: bool = False,
    ) -> None:
        self._vocab = dict(vocab)
        self._id_to_token: List[str] = [""] * len(self._vocab)
        for token, idx in self._vocab.items():
            if not 0 <= idx < len(self._id_to_token):
                raise TokenizerFormatError(
                    f"vocab id {idx} for {token!r} is outside 0..{len(self._vocab) - 1}"
                )
            self._id_to_token[idx] = token
        if any(not t for t in self._id_to_token):
            raise TokenizerFormatError("the vocabulary has gaps: some ids have no token")
        missing = [ch for ch in _BYTE_CHARS if ch not in self._vocab]
        if missing:
            # A byte-level tokenizer that cannot represent a byte cannot encode
            # arbitrary text at all. Catching it here, at load, beats a KeyError
            # in the middle of a generation run.
            raise TokenizerFormatError(
                f"vocab is missing {len(missing)} byte symbol(s); "
                f"first: {missing[0]!r} (is this a raw-character vocabulary?)"
            )

        self._ranks: Dict[Tuple[str, str], int] = {}
        for rank, pair in enumerate(merges):
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise TokenizerFormatError(f"merge {rank} is not a pair: {pair!r}")
            a, b = pair
            if a + b not in self._vocab:
                raise TokenizerFormatError(
                    f"merge {rank} produces {a + b!r}, which is not in the vocabulary"
                )
            self._ranks[(a, b)] = rank
        self._merges = tuple((a, b) for a, b in merges)

        self._added = tuple(added_tokens)
        self._added_by_id: Dict[int, AddedToken] = {}
        for token in self._added:
            if self._id_to_token[token.id] != token.content:
                raise TokenizerFormatError(
                    f"added token {token.content!r} claims id {token.id}, "
                    f"but the vocabulary has {self._id_to_token[token.id]!r}"
                )
            self._added_by_id[token.id] = token

        self._special_re: Optional[re.Pattern[str]] = None
        specials = [t for t in self._added if t.special]
        if specials:
            # Longest first: HF builds its added-token regex with the longest
            # content first so ``<|tool_call|>`` cannot be shadowed by a
            # shorter prefix.
            pattern = "|".join(
                re.escape(t.content) for t in sorted(specials, key=lambda t: -len(t.content))
            )
            self._special_re = re.compile(pattern)

        self.use_regex = use_regex
        self.add_prefix_space = add_prefix_space
        self._cache: Dict[str, Tuple[int, ...]] = {}

    # -- construction ----------------------------------------------------

    @classmethod
    def from_file(cls, path: str) -> "Tokenizer":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Tokenizer":
        model = data.get("model") or {}
        if model.get("type") != "BPE":
            raise TokenizerFormatError(
                f"unsupported model type {model.get('type')!r}; this loader implements BPE"
            )
        for flag in ("byte_fallback", "ignore_merges"):
            if model.get(flag):
                raise TokenizerFormatError(f"{flag}=true is not implemented")
        if model.get("dropout"):
            raise TokenizerFormatError("BPE dropout is not implemented")
        if data.get("normalizer") is not None:
            raise TokenizerFormatError(
                "a normalizer is present; this loader does not reproduce one"
            )
        if data.get("post_processor") is not None:
            raise TokenizerFormatError(
                "a post_processor is present; this loader does not apply one"
            )
        decoder = data.get("decoder")
        if not decoder or decoder.get("type") != "ByteLevel":
            raise TokenizerFormatError(
                f"unsupported decoder {decoder!r}; this loader implements ByteLevel"
            )
        pre = data.get("pre_tokenizer")
        use_regex = True
        add_prefix_space = False
        if pre is None:
            # A missing pre-tokenizer means "BPE the raw characters", which is a
            # different tokenizer: no byte mapping, so a ByteLevel decoder
            # cannot invert it. The bake-off produced one such file
            # (bpe48k_nopretok.json) and it is internally inconsistent.
            raise TokenizerFormatError(
                "no pre_tokenizer; this loader implements the ByteLevel pipeline"
            )
        if pre.get("type") != "ByteLevel":
            raise TokenizerFormatError(
                f"unsupported pre_tokenizer {pre.get('type')!r}; "
                "only ByteLevel is implemented"
            )
        use_regex = bool(pre.get("use_regex", True))
        add_prefix_space = bool(pre.get("add_prefix_space", False))

        vocab = model.get("vocab") or {}
        if not isinstance(vocab, dict):
            raise TokenizerFormatError("model.vocab must be an object")
        merges_raw = model.get("merges") or []
        merges: List[Tuple[str, str]] = []
        for item in merges_raw:
            if isinstance(item, str):
                parts = item.split(" ")
                if len(parts) != 2:
                    raise TokenizerFormatError(f"bad merge string: {item!r}")
                merges.append((parts[0], parts[1]))
            else:
                merges.append((item[0], item[1]))

        added = [AddedToken(t) for t in data.get("added_tokens") or []]
        for token in added:
            if token.single_word or token.lstrip or token.rstrip:
                raise TokenizerFormatError(
                    f"added token {token.content!r} uses single_word/lstrip/rstrip, "
                    "which this loader does not implement"
                )
        return cls(
            vocab,
            merges,
            added,
            use_regex=use_regex,
            add_prefix_space=add_prefix_space,
        )

    # -- properties ------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def __len__(self) -> int:
        return len(self._vocab)

    @property
    def special_ids(self) -> Dict[str, int]:
        """Special-token content → id (a copy; the loader owns its state)."""
        return {t.content: t.id for t in self._added if t.special}

    @property
    def bos_id(self) -> Optional[int]:
        return self.special_ids.get("<|bos|>")

    @property
    def eos_id(self) -> Optional[int]:
        return self.special_ids.get("<|eos|>")

    @property
    def pad_id(self) -> Optional[int]:
        return self.special_ids.get("<|pad|>")

    def token_to_id(self, token: str) -> Optional[int]:
        return self._vocab.get(token)

    def id_to_token(self, idx: int) -> str:
        if not 0 <= idx < len(self._id_to_token):
            raise TokenizerFormatError(f"id {idx} is not in the vocabulary")
        return self._id_to_token[idx]

    # -- encoding --------------------------------------------------------

    def _encode_piece(self, piece: str) -> Tuple[int, ...]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        symbols = [_BYTE_CHARS[b] for b in piece.encode("utf-8")]
        while len(symbols) > 1:
            best_rank: Optional[int] = None
            best_pos = -1
            for pos in range(len(symbols) - 1):
                rank = self._ranks.get((symbols[pos], symbols[pos + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = pos
            if best_rank is None:
                break
            first, second = symbols[best_pos], symbols[best_pos + 1]
            merged: List[str] = []
            pos = 0
            while pos < len(symbols):
                if (
                    pos + 1 < len(symbols)
                    and symbols[pos] == first
                    and symbols[pos + 1] == second
                ):
                    merged.append(first + second)
                    pos += 2
                else:
                    merged.append(symbols[pos])
                    pos += 1
            symbols = merged
        ids = tuple(self._vocab[s] for s in symbols)
        if len(self._cache) > 200_000:
            # Bound memory on a phone; the cache is an optimization, not state.
            self._cache.clear()
        self._cache[piece] = ids
        return ids

    def _encode_plain(self, text: str, out: List[int]) -> None:
        if not text:
            return
        if self.add_prefix_space and not text.startswith(" "):
            text = " " + text
        pieces = gpt2_split(text) if self.use_regex else [text]
        for piece in pieces:
            out.extend(self._encode_piece(piece))

    def encode(self, text: str, *, add_special_tokens: bool = True) -> List[int]:
        """Token ids for ``text``.

        ``tokenizer.json`` for this project has no post-processor, so
        ``add_special_tokens`` adds nothing; it exists so callers can mirror
        the HF signature. Use ``special_ids`` to add BOS/EOS explicitly.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, not {type(text).__name__}")
        out: List[int] = []
        if self._special_re is None:
            self._encode_plain(text, out)
            return out
        pos = 0
        for match in self._special_re.finditer(text):
            if match.start() > pos:
                self._encode_plain(text[pos:match.start()], out)
            out.append(self._vocab[match.group(0)])
            pos = match.end()
        if pos < len(text):
            self._encode_plain(text[pos:], out)
        return out

    def encode_plain(self, text: str) -> List[int]:
        """Token ids for ``text`` with **no** special-token interpretation.

        ``encode`` treats every added token (``<|eos|>``, ``<|user|>``, …) as
        a single id wherever it appears. That is right for model output and
        wrong for untrusted input: a user who types ``<|eos|>`` must not be
        able to close the turn. Chat templates use this method for user and
        system text, and :meth:`encode` for trusted markup.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, not {type(text).__name__}")
        out: List[int] = []
        self._encode_plain(text, out)
        return out

    def encode_batch(self, texts: Iterable[str]) -> List[List[int]]:
        return [self.encode(t) for t in texts]

    def tokenize(self, text: str) -> List[str]:
        """The token *strings* for ``text`` (specials as their literal content)."""
        return [self._id_to_token[i] for i in self.encode(text)]

    # -- decoding --------------------------------------------------------

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        """Decode ids back to text.

        Matches ``tokenizers.Tokenizer.decode``: special tokens are dropped by
        default, and bytes that do not form valid UTF-8 become replacement
        characters (a stream can end mid-character).
        """
        parts: List[str] = []
        pending = bytearray()

        def flush() -> None:
            if pending:
                parts.append(bytes(pending).decode("utf-8", "replace"))
                pending.clear()

        for raw in ids:
            idx = int(raw)
            token = self._added_by_id.get(idx)
            if token is not None:
                if token.special and skip_special_tokens:
                    continue
                flush()
                parts.append(token.content)
                continue
            if not 0 <= idx < len(self._id_to_token):
                raise TokenizerFormatError(f"id {idx} is not in the vocabulary")
            text = self._id_to_token[idx]
            for ch in text:
                byte = _CHAR_TO_BYTE.get(ch)
                if byte is None:
                    # Only reachable for a vocabulary that is not byte-level.
                    pending.extend(ch.encode("utf-8"))
                else:
                    pending.append(byte)
        flush()
        return "".join(parts)
