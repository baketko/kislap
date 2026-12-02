"""Backends for Buntuan Serve: turn a chat callable into a real model.

:mod:`kislap.serve.server` owns the wire formats and nothing else. This module
owns the other half: given the harness (:class:`~kislap.core.session.Session`)
or a raw :class:`~kislap.infer.chat.ChatModel`, produce the ``chat(messages) ->
str`` callable the server needs.

Two backends, because they answer different questions:

``session_backend``
    Full harness. The last user message is the task; earlier messages are
    history; a client's system prompt is honoured. Tools, memory, RAG,
    compaction, Verified Mode and the language policy all apply. A **trace**
    list can be passed to record every :class:`SessionResult`, which is what
    makes a served conversation replayable.

``chat_model_backend``
    Raw completion. No harness, no policy — exactly the messages the client
    sent, one reply. Use it to prove the weights work, or when the client
    (OpenCode, Cline, …) brings its own loop.

The split matters: a client like OpenCode *has* a tool loop and will be
confused if the server also runs one. ``chat_model_backend`` is the honest
default for those clients; ``session_backend`` is for clients that expect the
server to be the agent.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

Message = Dict[str, Any]


class BackendError(Exception):
    """The request cannot be answered by this backend (maps to a 4xx/5xx)."""


def split_messages(messages: Sequence[Message]) -> Tuple[str, List[Message], str]:
    """Split wire messages into ``(system, history, task)``.

    * every ``system`` message is concatenated into the system prompt,
    * the **last** user message is the task,
    * everything before it is history,
    * ``tool`` messages and assistant turns are kept as history (a client
      replaying a conversation should not lose its own turns).
    """
    if not messages:
        raise BackendError("no messages")
    systems: List[str] = []
    task: Optional[str] = None
    task_index = -1
    for index, message in enumerate(messages):
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            raise BackendError(f"message {index} content is not text")
        if role == "system":
            systems.append(content)
        elif role == "user":
            task = content
            task_index = index
    if task is None or not task.strip():
        raise BackendError("a non-empty user message is required")
    history = [
        dict(m) for i, m in enumerate(messages[:task_index])
        if m.get("role") != "system"
    ]
    return "\n\n".join(s.strip() for s in systems if s.strip()), history, task


def session_backend(
    session: Any,
    *,
    trace: Optional[List[Dict[str, Any]]] = None,
) -> Callable[[List[Message]], str]:
    """A chat callable that runs every request through the harness.

    Messages after the last user turn (trailing assistant/tool turns) are
    dropped from the replayed history: the wire formats end with the turn
    being answered, and the Session's own memory carries anything older.

    ``trace``, when given, receives ``result.to_json()`` for each request.
    That is the replayable log the P7 gate asks for, and it is caller-owned
    so nothing is hidden in module state.
    """

    def chat(messages: List[Message]) -> str:
        system, history, task = split_messages(messages)
        result = session.run(task, history=history, system=system)
        if trace is not None:
            trace.append(result.to_json())
        if result.loop.stop_reason == "model_error":
            # An empty answer with a 200 would look like the model chose to say
            # nothing. It did not: it crashed, and the client must see that.
            error = result.loop.last_error or "the model failed"
            raise BackendError(f"model error: {error}")
        return result.answer

    return chat


def chat_model_backend(model: Any) -> Callable[[List[Message]], str]:
    """A chat callable that calls a ``ChatModel``-like object directly.

    ``model`` must expose ``chat(messages) -> str`` (as
    :class:`kislap.infer.chat.ChatModel` does) or be callable with messages.
    """
    method = getattr(model, "chat", None)
    if method is None and not callable(model):
        raise TypeError("model must have a .chat(messages) method or be callable")

    def chat(messages: List[Message]) -> str:
        if not messages:
            raise BackendError("no messages")
        for index, message in enumerate(messages):
            if message.get("role") not in ("system", "user", "assistant", "tool"):
                raise BackendError(f"message {index} has an unknown role")
            if not isinstance(message.get("content"), str):
                raise BackendError(f"message {index} content is not text")
        text = method(messages) if method is not None else model(messages)
        if not isinstance(text, str):
            raise BackendError("the model returned a non-string")
        return text

    return chat
