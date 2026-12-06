"""Self-speculative decoding: the same model, verified in batches.

The idea
--------
Autoregressive decoding is *latency-bound*, not compute-bound: one matmul per
generated token, and a phone's FLOPs sit idle waiting for the next call. If
tokens are *proposed* cheaply and then *verified in one batched pass over N
tokens*, N proposals cost one forward instead of N sequential ones. The speedup
is the acceptance rate times the lookahead.

The draft here is **the same model at a smaller width** — every Nth layer gives
a valid model (an early-exit trunk), so a 275M model owns its own draft for
free: no second checkpoint, no extra weights, nothing extra to load on a phone.
The draft is *passed in*, not built here, so a caller can hand it the full model
(acceptance 1.0, no speedup) or a 4-layer truncation (real speedup) and the
choice is visible in :class:`SpeculativeStats`.

Why the output is provably identical
------------------------------------
With greedy sampling, verification accepts a draft token only when the target's
own argmax equals it, and the first divergence is replaced by the target's
argmax. The emitted sequence is therefore **exactly** the sequence
:func:`~kislap.infer.generate.generate` produces alone. That identity is the
test, not a claim — ``tests/test_infer_speculative.py``. If it ever fails, the
bug is in this module.

Cost
----
The draft runs extra forward passes per block, so the win is real only while
the acceptance rate is high. ``SpeculativeStats`` records both, so a caller (or
an audit) sees the measured ratio rather than assuming one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, Sequence

from .generate import GenerationResult

Prompt = Sequence[int]


class SpeculativeDecoder(Protocol):
    """What :func:`speculative_generate` needs beyond a plain decoder.

    ``advance(ids)`` returns one logits row per token — a *batched* pass, which
    is what makes verification cheap — and ``truncate(position)`` rolls the
    cache back after rejected drafts. Both the stdlib
    (:class:`kislap.infer.cache.IncrementalKislap`) and the torch
    (:class:`kislap.train.kv_cache.TorchIncrementalKislap`) decoders have both.
    """

    max_seq_len: int

    def reset(self) -> None: ...

    def advance(self, token_ids: Sequence[int]) -> List[List[float]]: ...

    def truncate(self, position: int) -> int: ...


@dataclass
class SpeculativeStats:
    """The measured cost of one speculative run — reported, not assumed."""

    lookahead: int = 0
    proposals: int = 0        # draft tokens offered
    accepted: int = 0         # draft tokens the target agreed with
    rejected: int = 0         # draft tokens the target overrode
    bonus: int = 0            # extra tokens from the verifying pass
    rounds: int = 0           # target forward passes over a proposal block

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposals if self.proposals else 0.0

    @property
    def tokens_per_round(self) -> float:
        """Emitted tokens per target forward pass — the speedup ratio."""
        emitted = self.accepted + self.bonus
        return emitted / self.rounds if self.rounds else 0.0

    def to_json(self) -> dict:
        return {
            "lookahead": self.lookahead,
            "proposals": self.proposals,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "bonus": self.bonus,
            "rounds": self.rounds,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "tokens_per_round": round(self.tokens_per_round, 4),
        }


def _argmax(row: Sequence[float]) -> int:
    best = 0
    for index in range(1, len(row)):
        if row[index] > row[best]:
            best = index
    return best


def _propose(draft: SpeculativeDecoder, row: Sequence[float], count: int,
             eos_id: Optional[int], stop: Sequence[int]) -> List[int]:
    """Greedily propose up to ``count`` tokens from the draft's own ``row``.

    ``row`` is the draft's prediction for the position the first proposal
    occupies. Each accepted proposal is appended and the draft is advanced by
    exactly that one token, so the draft's cache advances in step with the
    proposal and never re-reads the context.
    """
    proposal: List[int] = []
    current: Sequence[float] = row
    while len(proposal) < count:
        next_id = _argmax(current)
        if next_id == eos_id or next_id in stop:
            break
        proposal.append(next_id)
        if len(proposal) >= count:
            break
        current = draft.advance([next_id])[-1]
    return proposal


def speculative_generate(
    target: SpeculativeDecoder,
    draft: SpeculativeDecoder,
    prompt_ids: Sequence[int],
    *,
    max_new_tokens: int = 128,
    lookahead: int = 4,
    eos_id: Optional[int] = None,
    stop_ids: Sequence[int] = (),
    stop_strings: Sequence[str] = (),
    decode: Optional[Any] = None,
    on_text: Optional[Any] = None,
) -> tuple:
    """Generate greedily, verifying draft blocks in one batched pass.

    Returns ``(GenerationResult, SpeculativeStats)``. Greedy is the only mode
    supported here: a *sampled* target would make the acceptance rule
    (``argmax(draft) == argmax(target)``) meaningless, so this path serves the
    fast exact case and :func:`~kislap.infer.generate.generate` remains the
    path for sampling.
    """
    if int(lookahead) < 1:
        raise ValueError("lookahead must be >= 1")
    if int(max_new_tokens) < 0:
        raise ValueError("max_new_tokens must be >= 0")

    prompt = [int(t) for t in prompt_ids]
    stop = set(int(i) for i in stop_ids)
    result = GenerationResult(prompt_tokens=len(prompt))
    stats = SpeculativeStats(lookahead=int(lookahead))
    generated: List[int] = []

    # One prefill each, and the row that prefill returns is each model's
    # prediction for the position the next token occupies. Advancing twice
    # here would put the prompt in the cache twice.
    target.reset()
    target_row: Sequence[float] = target.advance(prompt)[-1]
    draft.reset()
    draft_row: Sequence[float] = draft.advance(prompt)[-1]

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        room = target.max_seq_len - len(prompt) - len(generated)
        if room <= 0:
            result.finish_reason = "context"
            break
        # Each round emits at most ``want + 1`` tokens (the accepted block plus the
# target's own bonus token), so ``want`` is capped one below what remains —
# otherwise the final round overshoots ``max_new_tokens``.
        want = min(int(lookahead), max(0, remaining - 1), room)

        proposal = _propose(draft, draft_row, want, eos_id, stop)

        if not proposal:
            # The draft wants to stop. The *target* must confirm that: a draft
            # should never be able to end a turn on its own, or the output
            # would depend on which model happened to be doing the drafting.
            stats.rounds += 1
            decision = _argmax(target_row)
            if decision == eos_id or decision in stop:
                result.finish_reason = "eos" if decision == eos_id else "stop"
                result.stop_token = decision
                break
            generated.append(decision)
            stats.bonus += 1
            target_row = target.advance([decision])[-1]
            draft_row = draft.advance([decision])[-1]
            continue

        stats.proposals += len(proposal)
        # One batched pass over the whole proposal. ``advance`` consumes its
        # argument, so ``rows[i]`` is the target's preference for the position
        # *after* ``proposal[i]`` — not for ``proposal[i]`` itself. The row for
        # ``proposal[0]``'s position is ``target_row`` from the last prefill
        # (or the last verifying pass). So the verification list is
        # ``[target_row] + rows``, one longer than the proposal.
        rows = target.advance(proposal)
        stats.rounds += 1
        verification = [target_row] + rows

        accepted = 0
        for index, token in enumerate(proposal):
            if _argmax(verification[index]) == token:
                accepted += 1
            else:
                break
        # The target's own next token: the preference at the first position
        # the draft got wrong, or — when the whole block was accepted — the
        # position after the last proposal token. ``verification[accepted]``
        # is both, because the list is one longer than the proposal.
        next_id = _argmax(verification[accepted])

        # Roll both caches back past the rejected suffix. Leftover draft
        # tokens would otherwise stay in the context, and the next pass would
        # attend to tokens the model never committed.
        if accepted < len(proposal):
            at = len(prompt) + len(generated) + accepted
            target.truncate(at)
            draft.truncate(at)

        if next_id == eos_id or next_id in stop:
            generated.extend(proposal[:accepted])
            stats.accepted += accepted
            stats.rejected += len(proposal) - accepted
            result.finish_reason = "eos" if next_id == eos_id else "stop"
            result.stop_token = next_id
            break

        # Put the target's own next token into both caches. After the
        # truncation above the caches are at ``accepted`` positions in either
        # branch, so one token leaves them exactly level with ``generated`` —
        # but only if the context has room for it. A block that filled the
        # window must end the run, not push past it.
        if len(prompt) + len(generated) + accepted >= target.max_seq_len:
            generated.extend(proposal[:accepted])
            stats.accepted += accepted
            stats.rejected += len(proposal) - accepted
            result.finish_reason = "context"
            break
        target_row = target.advance([next_id])[-1]
        draft_row = draft.advance([next_id])[-1]

        generated.extend(proposal[:accepted])
        generated.append(next_id)
        stats.accepted += accepted
        stats.rejected += len(proposal) - accepted
        stats.bonus += 1

    result.tokens = generated
    if result.finish_reason == "length":
        result.finish_reason = "length"
    if decode is not None:
        text = decode(list(result.tokens))
        if stop_strings:
            cut = len(text)
            for marker in stop_strings:
                at = text.find(marker)
                if 0 <= at < cut:
                    cut = at
            text = text[:cut]
            result.matched_stop = next(
                (m for m in stop_strings if m in text), None)
        result.text = text
        if on_text is not None:
            on_text(result.text)
    return result, stats