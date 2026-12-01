"""The chat template and the bridge from a local model to the agent loop.

The template is the contract between training and inference. It has to be
written down once, in code, and used by both sides:

    <|bos|><|system|>…<|eos|><|user|>…<|eos|><|assistant|>…

Every message is ``<|role|>`` + content + ``<|eos|>``; the generation prompt
ends with ``<|assistant|>`` and the model emits content then ``<|eos|>``.
``<|eos|>`` is the turn terminator because the vocabulary has no dedicated
end-of-turn token, and reusing the document separator matches pretraining.

Trust rules
-----------
``encode`` turns any special token in the text into its single id. That is
right for text the model or the harness produced (an assistant trace with
``<|think|>``, a tool result block with ``<|tool_result|>``) and wrong for
text a user typed: a prompt containing ``<|eos|>`` must not close the turn.
So **system and user content are encoded with ``encode_plain``** and only
trusted roles get special-token interpretation. This is a security property,
not a formatting choice, and ``tests/test_infer_chat.py`` pins it.

The adapter
-----------
:class:`ChatModel` implements :data:`kislap.core.loop.ModelFn` — a callable
from a list of message dicts to a string — by formatting the conversation,
running :func:`kislap.infer.generate.generate` and decoding the result. The
loop does not know a model is local, and the model does not know it is being
driven by a loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from ..data.tokenizer import Tokenizer
from ..model.reference import ReferenceKislap
from .cache import IncrementalKislap
from .generate import Decoder, GenerationResult, generate
from .sampling import Sampler, SamplingParams

Message = Dict[str, str]

ROLE_TOKENS: Dict[str, str] = {
    "system": "<|system|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
    "tool": "<|tool_result|>",
}

#: Roles whose content may contain control tokens. The harness writes tool
#: blocks and the model wrote the assistant turns; a user did not.
TRUSTED_ROLES = frozenset({"assistant", "tool"})

#: Tokens that end a turn early if the model starts emitting them. EOS is
#: handled separately (it is the normal ending). `<|tool_call|>` is *not*
#: here: it starts a tool call, which is the whole point of the harness.
DEFAULT_STOP_TOKENS = ("<|user|>", "<|system|>", "<|assistant|>", "<|tool_result|>")


class RoleTokenError(ValueError):
    """The tokenizer cannot express the chat template."""


class ContextOverflowError(RoleTokenError):
    """The conversation does not fit even after dropping old turns."""


def _require(size: int, missing: List[str]) -> None:
    if missing:
        raise RoleTokenError(
            "the tokenizer is missing the special token(s) "
            + ", ".join(repr(m) for m in missing)
            + "; the chat template cannot be expressed"
        )


def chat_ids(
    messages: Sequence[Message],
    tokenizer: Tokenizer,
    *,
    bos: bool = True,
    add_generation_prompt: bool = True,
) -> List[int]:
    """Token ids for a conversation, in the training template.

    ``messages`` are ``{"role", "content"}`` dicts — the same shape
    :class:`kislap.core.loop.AgentLoop` uses. ``tool`` messages carry the
    already-marked-up block from ``ToolResult.to_block()``. The result ends
    with ``<|assistant|>`` when ``add_generation_prompt`` is true.
    """
    special = tokenizer.special_ids
    needed = set(ROLE_TOKENS.values()) | {"<|eos|>"}
    missing = sorted(token for token in needed if token not in special)
    _require(len(messages), missing)

    ids: List[int] = []
    if bos and "<|bos|>" in special:
        ids.append(special["<|bos|>"])

    for message in messages:
        if not isinstance(message, dict):
            raise RoleTokenError(f"a message must be a dict, not {type(message).__name__}")
        role = message.get("role")
        content = message.get("content", "")
        if role not in ROLE_TOKENS:
            raise RoleTokenError(
                f"unknown role {role!r}; expected one of {sorted(ROLE_TOKENS)}"
            )
        if not isinstance(content, str):
            raise RoleTokenError(
                f"content for role {role!r} must be str, not {type(content).__name__}"
            )
        if role == "tool":
            # The block already contains <|tool_result|>…</|tool_result|>.
            ids.extend(tokenizer.encode(content))
        else:
            ids.append(special[ROLE_TOKENS[role]])
            if role in TRUSTED_ROLES:
                ids.extend(tokenizer.encode(content))
            else:
                ids.extend(tokenizer.encode_plain(content))
        ids.append(special["<|eos|>"])

    if add_generation_prompt:
        ids.append(special["<|assistant|>"])
    return ids


@dataclass
class ChatReply:
    """One assistant turn plus the numbers behind it."""

    text: str
    result: GenerationResult
    dropped_messages: int = 0


class ChatModel:
    """A :data:`kislap.core.loop.ModelFn` backed by a local decoder.

    Construct with a *factory* so every call gets a fresh cache (a conversation
    is not re-entrant)::

        chat = ChatModel(lambda: IncrementalKislap(model), tokenizer)
        chat(messages)          # -> str, exactly what AgentLoop expects
        chat.reply(messages)    # -> ChatReply (text, ids, finish reason, …)

    ``max_new_tokens`` is the per-turn budget. ``max_prompt_tokens`` bounds
    the formatted conversation; when it is exceeded the oldest non-system
    turns are dropped (``dropped_messages`` counts them) and the last turn is
    never dropped. If even the last turn does not fit, :class:`ContextOverflowError`
    is raised instead of silently truncating a half-message.
    """

    def __init__(
        self,
        decoder_factory: Callable[[], Decoder],
        tokenizer: Tokenizer,
        *,
        sampler: Optional[Sampler] = None,
        max_new_tokens: int = 256,
        max_prompt_tokens: Optional[int] = None,
        stop_strings: Sequence[str] = (),
    ) -> None:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if max_prompt_tokens is not None and max_prompt_tokens <= 0:
            raise ValueError("max_prompt_tokens must be positive")
        self._factory = decoder_factory
        self.tokenizer = tokenizer
        self.sampler = sampler or Sampler(SamplingParams(temperature=0.0))
        self.max_new_tokens = max_new_tokens
        self.max_prompt_tokens = max_prompt_tokens
        self.stop_strings = tuple(stop_strings)
        # Validate the template at construction: a tokenizer without the
        # role tokens is a configuration error, not a per-call surprise.
        chat_ids([], tokenizer, bos=False, add_generation_prompt=False)

    @classmethod
    def from_model(
        cls,
        model: ReferenceKislap,
        tokenizer: Tokenizer,
        **kwargs,
    ) -> "ChatModel":
        """Convenience constructor for a :class:`ReferenceKislap`."""
        return cls(lambda: IncrementalKislap(model), tokenizer, **kwargs)

    # -- the ModelFn contract -------------------------------------------

    def __call__(self, messages: Sequence[Message]) -> str:
        return self.reply(messages).text

    def reply(self, messages: Sequence[Message]) -> ChatReply:
        decoder = self._factory()
        limit = int(decoder.max_seq_len)
        budget = self.max_prompt_tokens or (limit - 1)
        budget = min(budget, limit - 1)
        if budget <= 0:
            raise ContextOverflowError(
                f"the model window ({limit}) leaves no room for a prompt"
            )

        selected, dropped = self._fit(messages, budget)
        ids = chat_ids(selected, self.tokenizer)
        if len(ids) > budget:
            raise ContextOverflowError(
                f"the conversation needs {len(ids)} prompt tokens, "
                f"only {budget} fit"
            )

        stop_ids = self._stop_ids()
        result = generate(
            decoder,
            ids,
            sampler=self.sampler,
            max_new_tokens=min(self.max_new_tokens, limit - len(ids)),
            eos_id=self.tokenizer.eos_id,
            stop_ids=sorted(stop_ids),
            stop_strings=self.stop_strings,
            decode=lambda ids: self.tokenizer.decode(ids, skip_special_tokens=False),
        )
        text = self._text(result, stop_ids)
        return ChatReply(text=text, result=result, dropped_messages=dropped)

    # -- internals -------------------------------------------------------

    def _stop_ids(self) -> set:
        special = self.tokenizer.special_ids
        ids = {special[token] for token in DEFAULT_STOP_TOKENS if token in special}
        return ids

    def _text(self, result: GenerationResult, stop_ids: set) -> str:
        tokens = list(result.tokens)
        # The stop id is recorded in `finish_reason`; it is not part of the
        # answer. Everything else is decoded with specials *visible* so the
        # loop can still find <|think|> and <|tool_call|> markers.
        if tokens and (tokens[-1] in stop_ids or tokens[-1] == self.tokenizer.eos_id):
            tokens.pop()
        return self.tokenizer.decode(tokens, skip_special_tokens=False)

    def _fit(self, messages: Sequence[Message], budget: int) -> tuple:
        """Drop whole old turns until the template fits ``budget``."""
        messages = list(messages)
        if not messages:
            return messages, 0
        head: List[Message] = []
        rest = messages
        if messages[0].get("role") == "system":
            head, rest = messages[:1], messages[1:]

        dropped = 0
        while True:
            candidate = head + rest
            if len(chat_ids(candidate, self.tokenizer)) <= budget:
                return candidate, dropped
            if len(rest) <= 1:
                break
            rest = rest[1:]
            dropped += 1
        raise ContextOverflowError(
            "the most recent turn alone does not fit the prompt budget "
            f"({budget} tokens)"
        )
