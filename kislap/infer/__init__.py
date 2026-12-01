"""The inference engine: cache, sampling, generation, chat.

The training stack runs on a GPU. This package is the other side of the
contract: the code that turns logits into text, cheaply enough to run a
conversation on the phone.

It is stdlib-only and split into four deep modules:

* :mod:`kislap.infer.cache` — a KV cache over the reference model, with
  logits pinned to the full-forward oracle;
* :mod:`kislap.infer.sampling` — temperature/top-k/top-p/min-p, repetition
  penalty and no-repeat n-grams, deterministic under a seed;
* :mod:`kislap.infer.generate` — the decode loop: prefill, sample, stop;
* :mod:`kislap.infer.chat` — the chat template and the ``ModelFn`` adapter
  that lets a local model drive :class:`kislap.core.loop.AgentLoop`.
"""
from .cache import (
    ContextLengthError,
    IncrementalKislap,
    UnsupportedConfigError,
)
from .chat import ChatModel, ContextOverflowError, RoleTokenError, chat_ids
from .generate import GenerationError, GenerationResult, generate
from .sampling import Sampler, SamplerError, SamplingParams

__all__ = [
    "ChatModel",
    "ContextLengthError",
    "ContextOverflowError",
    "GenerationError",
    "GenerationResult",
    "IncrementalKislap",
    "RoleTokenError",
    "Sampler",
    "SamplerError",
    "SamplingParams",
    "UnsupportedConfigError",
    "chat_ids",
    "generate",
]
