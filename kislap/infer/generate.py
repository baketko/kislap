"""The decode loop: prompt ids in, generated ids out.

:func:`generate` owns exactly four decisions, and nothing else:

1. **Where to stop** — an EOS id, any id in ``stop_ids``, a decoded stop
   string, ``max_new_tokens``, or the model's context limit. The finish
   reason says which one fired, so a caller can tell "the model ended the
   turn" from "we cut it off".
2. **How the cache is reused** — one prefill for the prompt, one ``step`` per
   generated token. The decoder is reset at the start, so a decoder instance
   can be reused across calls.
3. **What the sampler sees** — the history is the prompt plus everything
   generated, which is what repetition penalties and n-gram blocking need.
4. **What the text is** — when a ``decode`` function is supplied, the result
   carries the decoded text, cut at the first stop string if one matched.

The stop token is **not** appended to ``result.tokens``: the caller asked for
the content before it, and every caller would otherwise have to strip it.
``finish_reason`` and ``stop_token`` record what happened instead.

It deliberately does not know about chat roles, tools or modes. Those live in
:mod:`kislap.infer.chat`, which is one small adapter on top.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Protocol, Sequence

from .sampling import Sampler, SamplingParams

DecodeFn = Callable[[Sequence[int]], str]


class GenerationError(ValueError):
    """The request cannot be generated (bad prompt, bad budget, no room)."""


class Decoder(Protocol):
    """What :func:`generate` needs. ``IncrementalKislap`` satisfies it."""

    max_seq_len: int

    def reset(self) -> None: ...

    def prefill(self, token_ids: Sequence[int]) -> List[List[float]]: ...

    def step(self, token_id: int) -> List[float]: ...


@dataclass
class GenerationResult:
    """The outcome of one generation."""

    tokens: List[int] = field(default_factory=list)  # generated ids, stop id excluded
    prompt_tokens: int = 0
    finish_reason: str = "length"  # "eos" | "stop" | "stop_string" | "length" | "context"
    stop_token: Optional[int] = None
    text: Optional[str] = None
    matched_stop: Optional[str] = None

    @property
    def generated_tokens(self) -> int:
        return len(self.tokens)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + len(self.tokens)


def generate(
    decoder: Decoder,
    prompt_ids: Sequence[int],
    *,
    sampler: Optional[Sampler] = None,
    max_new_tokens: int = 128,
    eos_id: Optional[int] = None,
    stop_ids: Sequence[int] = (),
    stop_strings: Sequence[str] = (),
    decode: Optional[DecodeFn] = None,
    on_text: Optional[Callable[[str], None]] = None,
) -> GenerationResult:
    """Generate tokens until a stop condition fires.

    ``sampler`` defaults to greedy (``temperature=0``), which is fully
    deterministic; pass ``Sampler(SamplingParams(temperature=0.7, ...))`` to
    sample. ``stop_strings`` and ``on_text`` need ``decode`` — they compare
    text, because a marker can span two tokens.

    ``on_text`` receives the whole generated text after each token, not a
    delta. A byte-level tokenizer can end a prefix mid-character, so a delta
    can then contain a replacement character that the next token fixes; giving
    the caller the full string lets it replace rather than append.
    """
    prompt = [int(t) for t in prompt_ids]
    if not prompt:
        raise GenerationError("the prompt is empty; add a BOS/template first")
    if max_new_tokens < 0:
        raise GenerationError("max_new_tokens must be >= 0")
    if (stop_strings or on_text) and decode is None:
        raise GenerationError("stop_strings/on_text need a decode function")
    limit = int(decoder.max_seq_len)
    if len(prompt) > limit:
        raise GenerationError(
            f"prompt is {len(prompt)} tokens, the model accepts {limit}"
        )

    stops = {int(t) for t in stop_ids}
    sampler = sampler or Sampler(SamplingParams(temperature=0.0))

    result = GenerationResult(prompt_tokens=len(prompt))
    if decode is not None:
        result.text = ""
    if max_new_tokens == 0:
        return result

    decoder.reset()
    logits = decoder.prefill(prompt)[-1]
    history = list(prompt)
    finish = "length"

    while True:
        if len(result.tokens) >= max_new_tokens:
            finish = "length"
            break
        # `length` is the position the next token would occupy.
        if _position(decoder, history) >= limit:
            finish = "context"
            break

        token = sampler.sample(logits, history)
        if token == eos_id:
            result.stop_token = token
            finish = "eos"
            break
        if token in stops:
            result.stop_token = token
            finish = "stop"
            break

        result.tokens.append(token)
        history.append(token)
        if decode is not None:
            text = decode(result.tokens)
            result.text = text
            if stop_strings:
                cut = _first_stop(text, stop_strings)
                if cut is not None:
                    at, marker = cut
                    result.text = text[:at]
                    result.matched_stop = marker
                    finish = "stop_string"
                    if on_text is not None:
                        # a streaming caller must still see the tail up to
                        # the cut — this is the last on_text it receives
                        on_text(result.text)
                    break
            if on_text is not None:
                on_text(text)
        if len(result.tokens) >= max_new_tokens:
            finish = "length"
            break
        logits = decoder.step(token)

    result.finish_reason = finish
    if decode is not None and result.text is None:
        result.text = decode(result.tokens)
    return result


def _position(decoder: Decoder, history: Sequence[int]) -> int:
    """The decoder's own position, or the history length for a plain mock."""
    position = getattr(decoder, "length", None)
    return int(position) if position is not None else len(history)


def _first_stop(text: str, markers: Sequence[str]):
    best = None
    for marker in markers:
        if not marker:
            continue
        at = text.find(marker)
        if at >= 0 and (best is None or at < best[0]):
            best = (at, marker)
    return best
