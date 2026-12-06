"""Contract tests for the MCP config launcher (kislap.core.mcp_config).

The launcher is the missing piece between "a config file" and "tools in the
registry", so the properties pinned here are the ones that matter to a
harness:

* a valid config parses into validated servers, in file order;
* a malformed transport field is an **error**, never a silent skip;
* two servers whose names sanitise to the same prefix are refused (their
  tool names would collide);
* a stdio server starts as a real subprocess and its tools land in the
  registry under the ``mcp__server__tool`` namespace;
* the child process gets a **scrubbed** environment plus the config's
  allow-listed keys — it must not inherit the parent's secrets;
* a broken server does not take the other servers down (and ``strict=True``
  rolls everything back and raises);
* a disabled server is not started.
"""
import json
import os
import socket
import sys
import tempfile
import unittest
from unittest import mock

from kislap.core.mcp import McpError, StreamableHttpTransport
from kislap.core.mcp_config import (
    McpConfigError,
    McpLaunchError,
    build_client,
    launch,
    load_config,
    parse_config,
)
from kislap.core.tools import ToolCall, ToolRegistry

STDIO_SERVER = '''
import json, os, sys
TOOLS = [
    {"name": "echo", "description": "Echo the input",
     "inputSchema": {"type": "object",
                     "properties": {"text": {"type": "string"}},
                     "required": ["text"]}},
    {"name": "env", "description": "Read one environment variable",
     "inputSchema": {"type": "object",
                     "properties": {"name": {"type": "string"}},
                     "required": ["name"]}},
]
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    if method == "tools/list":
        out = {"jsonrpc": "2.0", "id": msg.get("id"), "result": {"tools": TOOLS}}
    elif method == "tools/call":
        args = (msg.get("params") or {}).get("arguments", {})
        if "text" in args:
            text = args.get("text", "")
        else:
            text = os.environ.get(args.get("name", ""), "absent")
        out = {"jsonrpc": "2.0", "id": msg.get("id"),
               "result": {"content": [{"type": "text", "text": text}], "isError": False}}
    else:
        out = {"jsonrpc": "2.0", "id": msg.get("id"),
               "error": {"code": -32601, "message": "no such method"}}
    sys.stdout.write(json.dumps(out) + "\\n")
    sys.stdout.flush()
'''


def write_config(tmpdir, config):
    path = os.path.join(tmpdir, "mcp.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    return path


class TestParsing(unittest.TestCase):
    def test_a_string_command_plus_args(self):
        specs = parse_config({"mcpServers": {
            "local": {"command": "python3", "args": ["server.py"]},
        }})
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0].command, ("python3", "server.py"))
        self.assertEqual(specs[0].transport, "stdio")
        self.assertTrue(specs[0].enabled)

    def test_a_command_list(self):
        specs = parse_config({"mcpServers": {
            "local": {"command": ["python3", "server.py"]},
        }})
        self.assertEqual(specs[0].command, ("python3", "server.py"))

    def test_an_http_server(self):
        specs = parse_config({"mcpServers": {
            "remote": {"url": "https://example.com/mcp",
                       "headers": {"Authorization": "Bearer x"}},
        }})
        self.assertEqual(specs[0].transport, "http")
        self.assertEqual(specs[0].headers["Authorization"], "Bearer x")
        client = build_client(specs[0])
        try:
            self.assertIsInstance(client.transport, StreamableHttpTransport)
        finally:
            client.close()

    def test_a_disabled_server_is_kept_but_marked(self):
        specs = parse_config({"mcpServers": {
            "off": {"command": ["nope"], "enabled": False},
        }})
        self.assertFalse(specs[0].enabled)

    def test_unknown_keys_are_ignored(self):
        specs = parse_config({"mcpServers": {
            "local": {"command": ["x"], "type": "local", "icon": "hammer"},
        }, "someOtherClient": {"x": 1}})
        self.assertEqual(specs[0].command, ("x",))

    def test_both_transports_is_an_error(self):
        with self.assertRaises(McpConfigError):
            parse_config({"mcpServers": {
                "x": {"command": ["a"], "url": "https://example.com"},
            }})

    def test_no_transport_is_an_error(self):
        with self.assertRaises(McpConfigError):
            parse_config({"mcpServers": {"x": {"env": {"A": "1"}}}})

    def test_a_non_http_url_is_an_error(self):
        with self.assertRaises(McpConfigError):
            parse_config({"mcpServers": {"x": {"url": "file:///etc/passwd"}}})

    def test_a_private_url_is_refused_by_default(self):
        # OWASP A10: a config-file URL that resolves into the host's own
        # network is an SSRF pivot. 127.0.0.1 and 169.254.169.254 are the
        # classic targets.
        for url in ("http://127.0.0.1:8080/mcp",
                    "http://169.254.169.254/latest/meta-data",
                    "http://10.0.0.5/mcp",
                    "http://[::1]:9000/mcp"):
            with self.assertRaises(McpConfigError):
                parse_config({"mcpServers": {"x": {"url": url}}})

    def test_a_dns_name_parses_without_a_network_lookup(self):
        # The parse-time guard is deliberately **offline**: it inspects the
        # literal host in the URL and nothing else. A resolver outage (or a
        # phone whose DNS is unreachable) must not decide whether a config
        # file is valid, and a parse-time DNS answer is stale by the time
        # the socket opens. The authoritative check lives at the socket
        # (kislap.core.mcp.assert_public_host / assert_public_peer).
        #
        # The patch makes a lookup fail the test outright: parsing must not
        # touch the network at all.
        with mock.patch("socket.getaddrinfo",
                        side_effect=AssertionError("parse must not resolve")):
            specs = parse_config({"mcpServers": {
                "x": {"url": "https://no-such-host.invalid/mcp"}}})
        self.assertEqual(specs[0].url, "https://no-such-host.invalid/mcp")

    def test_a_dns_name_that_resolves_private_is_refused_at_connect_time(self):
        # The name parses, but the transport refuses the private peer. The
        # resolver is patched so the test proves the *connect-time* check
        # and not the box's DNS.
        specs = parse_config({"mcpServers": {
            "x": {"url": "http://rebind.example:9000/mcp"}}})
        fake = [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                 ("169.254.169.254", 9000))]
        with mock.patch("socket.getaddrinfo", return_value=fake):
            client = build_client(specs[0])
            try:
                with self.assertRaises(McpError) as caught:
                    client.transport.request("tools/list")
                self.assertIn("private", str(caught.exception))
            finally:
                client.close()

    def test_a_private_url_can_be_opted_into(self):
        specs = parse_config({"mcpServers": {
            "local": {"url": "http://127.0.0.1:9000/mcp",
                      "allow_private": True},
        }})
        self.assertEqual(specs[0].url, "http://127.0.0.1:9000/mcp")
        self.assertTrue(specs[0].allow_private)
        client = build_client(specs[0])
        try:
            self.assertTrue(client.transport.allow_private)
        finally:
            client.close()

    def test_a_non_string_env_value_is_an_error(self):
        with self.assertRaises(McpConfigError):
            parse_config({"mcpServers": {"x": {"command": ["a"], "env": {"N": 5}}}})

    def test_a_missing_mcp_servers_key_is_an_error(self):
        with self.assertRaises(McpConfigError):
            parse_config({"servers": {}})

    def test_colliding_sanitised_names_are_refused(self):
        with self.assertRaises(McpConfigError):
            parse_config({"mcpServers": {
                "a b": {"command": ["x"]},
                "a_b": {"command": ["y"]},
            }})

    def test_a_command_list_with_args_is_refused(self):
        with self.assertRaises(McpConfigError):
            parse_config({"mcpServers": {
                "x": {"command": ["a"], "args": ["b"]},
            }})


class TestLaunch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.script = os.path.join(self.tmp.name, "server.py")
        with open(self.script, "w", encoding="utf-8") as handle:
            handle.write(STDIO_SERVER)

    def tearDown(self):
        self.tmp.cleanup()

    def _config(self, **overrides):
        config = {"mcpServers": {
            "local": {"command": [sys.executable, self.script],
                      "env": {"ALLOWED": "yes"}},
        }}
        config["mcpServers"].update(overrides)
        return config

    def test_a_server_starts_and_its_tools_land_in_the_registry(self):
        path = write_config(self.tmp.name, self._config())
        specs = load_config(path)
        registry = ToolRegistry()
        session = launch(specs, registry)
        try:
            self.assertTrue(session.ok)
            self.assertEqual(session.tools["local"],
                             ["mcp__local__echo", "mcp__local__env"])
            self.assertIn("mcp__local__echo", registry.names())
            result = registry.dispatch(ToolCall(
                id="1", tool="mcp__local__echo", args={"text": "kumusta"}))
            self.assertTrue(result.ok)
            self.assertEqual(result.content, "kumusta")
        finally:
            session.close()

    def test_the_child_gets_a_scrubbed_environment(self):
        path = write_config(self.tmp.name, self._config())
        registry = ToolRegistry()
        os.environ["KISLAP_MCP_SENTINEL"] = "topsecret"
        session = launch(load_config(path), registry)
        try:
            allowed = registry.dispatch(ToolCall(
                id="1", tool="mcp__local__env", args={"name": "ALLOWED"}))
            self.assertEqual(allowed.content, "yes")
            secret = registry.dispatch(ToolCall(
                id="2", tool="mcp__local__env", args={"name": "KISLAP_MCP_SENTINEL"}))
            self.assertEqual(secret.content, "absent")
        finally:
            session.close()
            os.environ.pop("KISLAP_MCP_SENTINEL", None)

    def test_a_disabled_server_is_not_started(self):
        path = write_config(self.tmp.name, self._config(
            off={"command": ["definitely-not-a-real-binary"], "enabled": False}))
        session = launch(load_config(path))
        try:
            self.assertTrue(session.ok)
            self.assertNotIn("off", session.tools)
            self.assertNotIn("off", session.failures)
        finally:
            session.close()

    def test_a_broken_server_does_not_stop_the_others(self):
        path = write_config(self.tmp.name, self._config(
            broken={"command": [sys.executable, "-c", "import sys; sys.exit(1)"]}))
        registry = ToolRegistry()
        session = launch(load_config(path), registry)
        try:
            self.assertFalse(session.ok)
            self.assertIn("broken", session.failures)
            self.assertIn("local", session.tools)
            self.assertIn("mcp__local__echo", registry.names())
        finally:
            session.close()

    def test_strict_rolls_back_and_raises(self):
        path = write_config(self.tmp.name, {
            "mcpServers": {
                "broken": {"command": [sys.executable, "-c", "import sys; sys.exit(1)"]},
                "local": {"command": [sys.executable, self.script]},
            }})
        registry = ToolRegistry()
        with self.assertRaises(McpLaunchError):
            launch(load_config(path), registry, strict=True)
        self.assertEqual(registry.names(), [])


if __name__ == "__main__":
    unittest.main()
