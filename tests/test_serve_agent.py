"""Tests for the agent surface (kislap.serve.agent).

The audit's sharpest finding about the harness was that its capability
modules had **no production caller**. These tests pin the wiring that
gives them one:

* the workspace tools are registered and really read a file;
* an MCP server's tools are registered alongside them;
* a RAG directory is indexed and its citations reach the prompt;
* memory persists the exchange to disk;
* a broken configuration is an error, never a silent no-op.
"""
import json
import os
import sys
import tempfile
import unittest

from kislap.serve.agent import (
    AgentConfigError,
    build_agent,
    parse_tools_spec,
)

STDIO_SERVER = '''
import json, sys
TOOLS = [{"name": "ping", "description": "Reply pong",
           "inputSchema": {"type": "object",
                           "properties": {"text": {"type": "string"}},
                           "required": ["text"]}}]
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    if method == "tools/list":
        out = {"jsonrpc": "2.0", "id": msg.get("id"), "result": {"tools": TOOLS}}
    elif method == "tools/call":
        text = (msg.get("params") or {}).get("arguments", {}).get("text", "")
        out = {"jsonrpc": "2.0", "id": msg.get("id"),
               "result": {"content": [{"type": "text", "text": text}], "isError": False}}
    else:
        out = {"jsonrpc": "2.0", "id": msg.get("id"),
               "error": {"code": -32601, "message": "no such method"}}
    sys.stdout.write(json.dumps(out) + "\\n")
    sys.stdout.flush()
'''


class ScriptedModel:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, messages):
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0)


class TestToolsSpec(unittest.TestCase):
    def test_a_workspace_spec_parses(self):
        self.assertEqual(parse_tools_spec("workspace:./project"),
                         ("workspace", "./project"))

    def test_an_unknown_tool_set_is_refused(self):
        with self.assertRaises(AgentConfigError):
            parse_tools_spec("database:./db")

    def test_a_malformed_spec_is_refused(self):
        with self.assertRaises(AgentConfigError):
            parse_tools_spec("workspace")


class TestBuildAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.script = os.path.join(self.root, "server.py")
        with open(self.script, "w", encoding="utf-8") as handle:
            handle.write(STDIO_SERVER)

    def tearDown(self):
        self.tmp.cleanup()

    def _mcp_config(self):
        path = os.path.join(self.root, "mcp.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"mcpServers": {
                "local": {"command": [sys.executable, self.script]},
            }}, handle)
        return path

    def test_the_workspace_tools_are_registered(self):
        with open(os.path.join(self.root, "notes.md"), "w", encoding="utf-8") as fh:
            fh.write("kumusta")
        wiring = build_agent(ScriptedModel([]), tools_spec=f"workspace:{self.root}")
        try:
            self.assertIn("read_file", wiring.tool_names)
            self.assertIn("write_file", wiring.tool_names)
            self.assertIn("run_command", wiring.tool_names)
        finally:
            wiring.close()

    def test_a_tool_call_actually_reads_the_file(self):
        with open(os.path.join(self.root, "notes.md"), "w", encoding="utf-8") as fh:
            fh.write("kumusta")
        call = ('<|tool_call|>\n{"tool": "read_file", "args": {"path": "notes.md"}}\n'
                '<|/tool_call|>')
        model = ScriptedModel([call, "The file says kumusta."])
        wiring = build_agent(model, tools_spec=f"workspace:{self.root}")
        try:
            result = wiring.session.run("what does notes.md say?")
            self.assertEqual(result.answer, "The file says kumusta.")
            self.assertTrue(result.loop.tool_results[0].ok)
            self.assertIn("kumusta", result.loop.tool_results[0].content)
        finally:
            wiring.close()

    def test_mcp_tools_join_the_same_registry(self):
        wiring = build_agent(ScriptedModel([]), mcp_config=self._mcp_config())
        try:
            self.assertIn("mcp__local__ping", wiring.tool_names)
            self.assertTrue(wiring.mcp_failures == {})
        finally:
            wiring.close()

    def test_a_broken_mcp_server_is_a_warning_not_a_crash(self):
        path = os.path.join(self.root, "bad.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"mcpServers": {
                "broken": {"command": [sys.executable, "-c", "import sys; sys.exit(1)"]},
            }}, handle)
        wiring = build_agent(ScriptedModel([]), mcp_config=path)
        try:
            self.assertIn("broken", wiring.mcp_failures)
            self.assertTrue(any("broken" in w for w in wiring.warnings))
        finally:
            wiring.close()

    def test_a_missing_workspace_is_an_error(self):
        with self.assertRaises(AgentConfigError):
            build_agent(ScriptedModel([]),
                        tools_spec=f"workspace:{os.path.join(self.root, 'nope')}")

    def test_an_unknown_mode_is_an_error(self):
        with self.assertRaises(AgentConfigError):
            build_agent(ScriptedModel([]), mode="turbo")

    def test_a_rag_directory_is_indexed(self):
        docs = os.path.join(self.root, "docs")
        os.makedirs(docs)
        with open(os.path.join(docs, "one.md"), "w", encoding="utf-8") as fh:
            fh.write("the vault token is stored in the vault file")
        model = ScriptedModel(["done"])
        wiring = build_agent(model, rag_dir=docs)
        try:
            result = wiring.session.run("where is the token stored?")
            system = model.seen[0][0]["content"]
            self.assertIn("vault", system)
            self.assertEqual(result.answer, "done")
        finally:
            wiring.close()

    def test_memory_persists_the_exchange(self):
        path = os.path.join(self.root, "memory.jsonl")
        wiring = build_agent(ScriptedModel(["remembered"]), memory_path=path)
        try:
            wiring.session.run("the task")
        finally:
            wiring.close()
        with open(path, "r", encoding="utf-8") as fh:
            self.assertIn("remembered", fh.read())


if __name__ == "__main__":
    unittest.main()
