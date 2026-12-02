"""Token sampling: temperature, top-k, top-p, min-p and loop breakers.

A small model's failure modes are not exotic. It repeats itself, it fixates on
a token it has already said, and at temperature 0 it can fall into a cycle
that never emits EOS. The sampler is where those failures are cheap to fix,
so this module is deliberately stricter than the usual one:

* **Every filter is deterministic and total.** Ties break on the lowest token
  id, the RNG is seeded, and the same ``(logits, history, seed)`` always
  produces the same id. A test can therefore pin a whole generation.
* **NaN is an error, not a token.** A NaN logit means the model (or the
  quantized kernel) is broken; silently sampling from the rest hides it.
  ``-inf`` is allowed and means "masked", because the n-gram and repetition
  filters use it.
* **The probability mass is renormalized once, at the end.** Applying
  top-k, top-p and min-p to probabilities that were each renormalized
  separately changes what the thresholds mean; here every filter only *masks*
  and the final draw uses one softmax.
* **Loop breakers are part of the sampler.** ``repetition_penalty`` and
  ``no_repeat_ngram_size`` are how a 275M model gets out of a loop without a
  bigger model, so they ship with the sampler rather than in a prompt.

The sampler knows nothing about models or tokenizers: it takes logits and a
history of ids, and returns an id.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence


class SamplerError(ValueError):
    """The logits or the parameters cannot produce a valid token."""


@dataclass(frozen=True)
class SamplingParams:
    """How to turn logits into the next token.

    ``temperature=0`` is greedy. ``top_k=0`` disables the k filter.
    ``top_p=1.0`` disables nucleus filtering. ``min_p=0`` disables the
    relative-probability floor. ``repetition_penalty=1.0`` disables the
    penalty, and ``no_repeat_ngram_size=0`` disables n-gram blocking.
    """

    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    repetition_window: int = 64
    no_repeat_ngram_size: int = 0
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise SamplerError("temperature must be >= 0 (0 = greedy)")
        if self.top_k < 0:
            raise SamplerError("top_k must be >= 0 (0 = disabled)")
        if not 0.0 < self.top_p <= 1.0:
            raise SamplerError("top_p must be in (0, 1]")
        if not 0.0 <= self.min_p <= 1.0:
            raise SamplerError("min_p must be in [0, 1]")
        if self.repetition_penalty <= 0:
            raise SamplerError("repetition_penalty must be > 0")
        if self.repetition_window < 0:
            raise SamplerError("repetition_window must be >= 0")
        if self.no_repeat_ngram_size < 0:
            raise SamplerError("no_repeat_ngram_size must be >= 0")


def _softmax(scores: Sequence[float]) -> List[float]:
    """Softmax that maps an all-masked row to a clear error, not to NaN."""
    if not scores:
        raise SamplerError("cannot sample from an empty logit row")
    top = max(scores)
    if top == -math.inf:
        raise SamplerError("every token is masked (-inf); nothing to sample")
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


class Sampler:
    """A seeded, deterministic sampler.

    One instance carries one RNG, so a sequence of calls is reproducible from
    the seed. Create a new sampler per generation to get the same output for
    the same prompt.
    """

    def __init__(
        self,
        params: Optional[SamplingParams] = None,
        *,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.params = params or SamplingParams()
        if rng is not None and self.params.seed is not None:
            raise SamplerError("pass seed in SamplingParams or rng, not both")
        self.rng = rng or random.Random(self.params.seed)

    # -- filters ---------------------------------------------------------

    def _apply_repetition(self, scores: List[float], history: Sequence[int]) -> None:
        penalty = self.params.repetition_penalty
        if penalty == 1.0 or not history:
            return
        window = self.params.repetition_window
        recent = history[-window:] if window else history
        for token in set(recent):
            if not 0 <= token < len(scores):
                continue
            # CTRL's rule: divide positive logits, multiply negative ones.
            # The sign is what makes "less likely" monotone in either case.
            if scores[token] > 0.0:
                scores[token] /= penalty
            else:
                scores[token] *= penalty

    def _apply_ngram_block(self, scores: List[float], history: Sequence[int]) -> None:
        n = self.params.no_repeat_ngram_size
        if n <= 0 or len(history) < n:
            return
        prefix = tuple(history[-(n - 1):]) if n > 1 else ()
        banned = set()
        last = len(history) - n + 1
        for i in range(last):
            if tuple(history[i:i + n - 1]) == prefix:
                banned.add(history[i + n - 1])
        for token in banned:
            if 0 <= token < len(scores):
                scores[token] = -math.inf

    # -- selection -------------------------------------------------------

    def sample(self, logits: Sequence[float], history: Sequence[int] = ()) -> int:
        """Return the next token id for ``logits`` given the ids so far."""
        scores = [float(v) for v in logits]
        for value in scores:
            if math.isnan(value):
                raise SamplerError("logits contain NaN; the model is broken")
            if value == math.inf:
                raise SamplerError("logits contain +inf; the model is broken")

        self._apply_repetition(scores, history)
        self._apply_ngram_block(scores, history)

        if self.params.temperature == 0.0:
            return self._argmax(scores)

        temperature = self.params.temperature
        scores = [s / temperature for s in scores]
        order = self._order(scores)

        if self.params.top_k:
            order = order[: self.params.top_k]
        if self.params.top_p < 1.0:
            order = self._nucleus(order, scores, self.params.top_p)
        if self.params.min_p > 0.0:
            order = self._min_p(order, scores, self.params.min_p)

        probs = _softmax([scores[i] for i in order])
        return self._draw(order, probs)

    @staticmethod
    def _argmax(scores: Sequence[float]) -> int:
        best = max(scores)
        if best == -math.inf:
            raise SamplerError("every token is masked (-inf); nothing to sample")
        # `index` returns the first maximum, i.e. the lowest id on a tie.
        return scores.index(best)

    @staticmethod
    def _order(scores: Sequence[float]) -> List[int]:
        """Ids sorted by score descending, ties by id ascending."""
        return sorted(range(len(scores)), key=lambda i: (-scores[i], i))

    @staticmethod
    def _nucleus(order: List[int], scores: Sequence[float], top_p: float) -> List[int]:
        probs = _softmax([scores[i] for i in order])
        kept: List[int] = []
        cumulative = 0.0
        for token, p in zip(order, probs):
            kept.append(token)
            cumulative += p
            if cumulative >= top_p:
                break
        return kept

    @staticmethod
    def _min_p(order: List[int], scores: Sequence[float], min_p: float) -> List[int]:
        # The floor anchors on the *full* softmax's top probability (the HF
        # convention): each filter masks relative to the whole distribution
        # (the class docstring promises exactly that), so stacking top_k /
        # top_p before min_p must not raise the floor by renormalising over
        # the survivors.
        full = _softmax(list(scores))
        floor = min_p * full[order[0]]
        return [token for token in order if full[token] >= floor]

    def _draw(self, order: Sequence[int], probs: Sequence[float]) -> int:
        threshold = self.rng.random()
        cumulative = 0.0
        for token, p in zip(order, probs):
            cumulative += p
            if threshold < cumulative:
                return token
        # Floating-point addition can leave the total a hair below 1.0.
        return order[-1]
