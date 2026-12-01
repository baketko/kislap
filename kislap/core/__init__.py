"""Buntuan Core — the agent harness.

The harness is the part of the project that turns a small model into
something useful: a tool dialect, a mode policy, a memory store, retrieval,
compaction and an MCP client. Everything here is **stdlib-only** so it runs
on the phone and inside the local test gate.

Modules
-------
``tools``      the flat tool-call dialect and the registry/dispatcher
``modes``      think / flash / boost as a budgeted runtime policy
``loop``       the model ⇄ tool loop with a replayable trace
``memory``     durable typed memory (JSONL + BM25 retrieval)
``rag``        chunk → index → retrieve → cite
``compaction`` structured context compaction that survives a restart
``mcp``        a stdlib MCP client (streamable HTTP + stdio)
``session``    the composition: recall → compact → act → check → repair
"""
from .loop import AgentLoop, LoopConfig, LoopResult, run_task
from .memory import MEMORY_TYPES, MemoryEntry, MemoryStore
from .modes import BOOST, FLASH, THINK, Mode, mode_from_name, mode_from_prompt
from .rag import Chunk, RagIndex, chunk_text
from .session import Session, SessionConfig, SessionResult
from .textindex import BM25Index, Hit, tokenize
from .tools import ToolCall, ToolRegistry, ToolResult, ToolSpec

__all__ = [
    "AgentLoop",
    "LoopConfig",
    "LoopResult",
    "run_task",
    "Mode",
    "FLASH",
    "THINK",
    "BOOST",
    "mode_from_name",
    "mode_from_prompt",
    "ToolSpec",
    "ToolCall",
    "ToolResult",
    "ToolRegistry",
    "BM25Index",
    "Hit",
    "tokenize",
    "MemoryStore",
    "MemoryEntry",
    "MEMORY_TYPES",
    "RagIndex",
    "Chunk",
    "Session",
    "SessionConfig",
    "SessionResult",
    "chunk_text",
]
