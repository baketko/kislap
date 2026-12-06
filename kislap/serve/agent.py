"""The agent surface: one command that wires the harness to a model.

The serving layer deliberately knows nothing about policy — it owns
translation and transport. This module is where the **harness** meets the
**server**: workspace tools, MCP servers, durable memory, a RAG index and
the reasoning mode are assembled into a
:class:`~kislap.core.session.Session`, and the session is handed back as a
plain ``chat(messages) -> str`` callable.

It exists because of the project's own audit finding: the capability modules
had **no production callers**. With this module there is one entry point
that reaches all of them:

.. code-block:: bash

    python -m kislap.serve --checkpoint latest.pt --tokenizer bpe32k.json \\
        --tools workspace:./project --mcp-config mcp.json --memory ./memory.jsonl

Every part is optional; with none of them the server stays a plain chat
endpoint. Nothing here invents a capability: the workspace tools are the
ones in :mod:`kislap.core.workspace`, the MCP tools come from the servers
the config names, and the memory and index are the project's own stores.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from kislap.core.modes import DEFAULT_MODE, MODES, Mode, mode_from_name
from kislap.core.rag import RagIndex
from kislap.core.session import Session, SessionConfig
from kislap.core.tools import ToolRegistry
from kislap.core.workspace import Workspace

#: The file extensions a RAG directory is indexed from.
RAG_SUFFIXES = (".md", ".txt", ".py", ".json", ".yaml", ".yml", ".rst")

#: How many bytes one indexed document may contribute.
MAX_RAG_BYTES = 256_000


class AgentConfigError(ValueError):
    """The agent wiring on the command line does not make sense."""


@dataclass
class AgentWiring:
    """The assembled session, plus what went wrong while assembling it."""

    session: Session
    tool_names: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    mcp_failures: Dict[str, str] = field(default_factory=dict)
    mcp_session: Optional[Any] = None

    def close(self) -> None:
        """Release the MCP clients (subprocesses) the session owns."""
        if self.mcp_session is not None:
            self.mcp_session.close()


def parse_tools_spec(spec: str) -> Tuple[str, str]:
    """``workspace:./dir`` → ``("workspace", "./dir")``.

    Only the workspace is supported today, and the spec says so out loud:
    an unknown tool set is a configuration error, not a silent no-op.
    """
    kind, sep, path = (spec or "").partition(":")
    if not sep or not kind.strip() or not path.strip():
        raise AgentConfigError(
            f"cannot parse the tool spec {spec!r}; expected 'workspace:<dir>'")
    kind = kind.strip()
    if kind != "workspace":
        raise AgentConfigError(
            f"unknown tool set {kind!r}; only 'workspace:<dir>' is supported")
    return kind, path.strip()


def _index_directory(rag: RagIndex, directory: str,
                     warnings: List[str]) -> int:
    """Index every text file in a directory. Returns the document count."""
    count = 0
    for root, _dirs, files in os.walk(directory):
        for name in sorted(files):
            if not name.endswith(RAG_SUFFIXES):
                continue
            path = os.path.join(root, name)
            try:
                if os.path.getsize(path) > MAX_RAG_BYTES:
                    warnings.append(f"skipped {path}: larger than "
                                    f"{MAX_RAG_BYTES} bytes")
                    continue
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError as e:
                warnings.append(f"skipped {path}: {e.strerror or e}")
                continue
            rag.add_document(os.path.relpath(path, directory), text)
            count += 1
    return count


def build_agent(chat: Callable[[List[Dict[str, str]]], str], *,
                tools_spec: str = "", mcp_config: str = "",
                memory_path: str = "", rag_dir: str = "",
                mode: Any = DEFAULT_MODE,
                max_tool_rounds: Optional[int] = None,
                require_tool_call: bool = False,
                ) -> AgentWiring:
    """Assemble a :class:`Session` around a chat callable.

    Every argument is optional; with none of them the result is a session
    with no tools, no memory and no index — a plain agent loop, which is the
    right behaviour for a stateless one-shot call.
    """
    warnings: List[str] = []
    registry = ToolRegistry()
    mcp_session = None

    if tools_spec:
        kind, path = parse_tools_spec(tools_spec)
        root = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(root):
            raise AgentConfigError(f"the workspace {root!r} is not a directory")
        Workspace(root).register(registry, write=True, run=True)

    if mcp_config:
        from kislap.core.mcp_config import load_and_launch
        try:
            mcp_session = load_and_launch(mcp_config, registry)
        except (OSError, ValueError) as e:
            raise AgentConfigError(f"cannot load the MCP config: {e}") from None
        for name, reason in mcp_session.failures.items():
            warnings.append(f"MCP server {name!r} failed: {reason}")

    memory = None
    if memory_path:
        from kislap.core.memory import MemoryStore
        memory = MemoryStore(memory_path)

    rag = None
    if rag_dir:
        rag = RagIndex()
        root = os.path.abspath(os.path.expanduser(rag_dir))
        if not os.path.isdir(root):
            raise AgentConfigError(f"the RAG directory {root!r} does not exist")
        count = _index_directory(rag, root, warnings)
        warnings.append(f"indexed {count} document(s) from {root}")

    if isinstance(mode, Mode):
        selected = mode
    else:
        if str(mode).strip().lower() not in MODES:
            raise AgentConfigError(
                f"unknown mode {mode!r}; expected one of "
                f"{', '.join(sorted(MODES))}")
        selected = mode_from_name(mode)

    config = SessionConfig(
        mode=selected,
        max_tool_rounds=max_tool_rounds,
        remember=memory is not None,
        require_tool_call=require_tool_call,
    )
    session = Session(chat, tools=registry, config=config, memory=memory, rag=rag)
    return AgentWiring(session=session, tool_names=list(registry.names()),
                       warnings=warnings, mcp_session=mcp_session,
                       mcp_failures=dict(mcp_session.failures) if mcp_session else {})
