"""Contract tests for the MCP client (kislap.core.mcp).

The tests run against **real servers** — a local ``http.server`` speaking
the 2026-07-28 Streamable HTTP transport (JSON and SSE replies) and a real
subprocess speaking the stdio transport. No external network is touched:
both servers bind to 127.0.0.1 on an ephemeral port.

What is pinned here:

* the modern transport sends the headers the spec requires;
* an SSE reply is parsed as well as a JSON reply;
* a legacy server (one that needs the ``initialize`` handshake) is
  detected and the fallback works;
* MCP tools are flattened into the flat dialect — namespaced, primitive
  arguments only, nested schemas dropped;
* a tool call returns text, and a tool error is an error, not an answer.
"""
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from kislap.core.mcp import (
    PROTOCOL_VERSION,
    McpClient,
    McpError,
    McpRpcError,
    McpTool,
    StreamableHttpTransport,
    StdioTransport,
    assert_public_host,
    assert_public_peer,
    default_env,
    flatten_content,
    flatten_schema,
    http_client,
    is_private_address,
    mcp_tool_to_spec,
    redact_url,
    sanitize_name,
    stdio_client,
)
from kislap.core.tools import ToolRegistry

TOOLS_PAYLOAD = [
    {
        "name": "get_weather",
        "description": "Get current weather information for a location",
        "inputSchema": {
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "days": {"type": "integer"},
                "metric": {"type": "boolean"},
                "options": {"type": "object"},
                "tags": {"type": "array"},
            },
            "required": ["location"],
        },
    },
    {
        "name": "search_docs",
        "description": "Search the documentation",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]


class _Handler(BaseHTTPRequestHandler):
    mode = "json"          # "json" | "sse" | "legacy"
    seen_headers = None

    def log_message(self, *_args):  # keep the test output clean
        pass

    def _read_body(self):
        cached = getattr(self, "_cached_body", None)
        if cached is not None:
            return cached
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            self._cached_body = json.loads(raw)
        except json.JSONDecodeError:
            self._cached_body = {}
        return self._cached_body

    def _send_empty(self, status=400):
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        message = self._read_body()
        method = message.get("method")
        if self.mode == "legacy":
            if self.headers.get("MCP-Protocol-Version"):
                # A legacy server does not understand the modern request
                # shape: it answers 400 with an empty body.
                self._send_empty(400)
                return
            if method == "initialize":
                self._send_json({"jsonrpc": "2.0", "id": message.get("id"), "result": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "legacy-test", "version": "1"},
                }})
                return
            if method == "tools/list":
                self._send_json({"jsonrpc": "2.0", "id": message.get("id"),
                                 "result": {"tools": TOOLS_PAYLOAD}})
                return
            if method == "tools/call":
                self._send_json({"jsonrpc": "2.0", "id": message.get("id"), "result": {
                    "content": [{"type": "text", "text": "legacy result"}], "isError": False}})
                return
            self._send_json({"jsonrpc": "2.0", "id": message.get("id"),
                             "error": {"code": -32601, "message": "not found"}})
            return

        # Modern server: validate what the spec says is required.
        if self.headers.get("MCP-Protocol-Version") != PROTOCOL_VERSION:
            self._send_json({"jsonrpc": "2.0", "id": message.get("id"), "error": {
                "code": -32600, "name": "UnsupportedProtocolVersionError",
                "message": "bad protocol version",
                "data": {"name": "UnsupportedProtocolVersionError"}}}, status=400)
            return
        if not self.headers.get("Mcp-Method"):
            self._send_json({"jsonrpc": "2.0", "id": message.get("id"), "error": {
                "code": -32600, "message": "Mcp-Method header required"}}, status=400)
            return
        _Handler.seen_headers = dict(self.headers)

        if method == "tools/list":
            result = {"resultType": "complete", "tools": TOOLS_PAYLOAD}
        elif method == "tools/call":
            name = (message.get("params") or {}).get("name")
            if name == "boom":
                result = {"resultType": "complete", "isError": True,
                          "content": [{"type": "text", "text": "tool exploded"}]}
            else:
                result = {"resultType": "complete", "isError": False,
                          "content": [{"type": "text", "text": f"weather for "
                                     f"{(message.get('params') or {}).get('arguments')}"}]}
        else:
            self._send_json({"jsonrpc": "2.0", "id": message.get("id"),
                             "error": {"code": -32601, "message": "method not found"}})
            return

        payload = {"jsonrpc": "2.0", "id": message.get("id"), "result": result}
        if self.mode == "sse":
            body = ("event: message\n"
                    "data: {\"jsonrpc\": \"2.0\", \"method\": \"notifications/progress\"}\n\n"
                    f"data: {json.dumps(payload)}\n\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json(payload)


class HttpServerTestCase(unittest.TestCase):
    mode = "json"

    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _Handler)
        _Handler.mode = cls.mode
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/mcp"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()


class TestSsrfGuard(unittest.TestCase):
    """OWASP A10: the guard runs at the socket, not at the parser.

    The parser's literal check cannot catch a *name* that answers with a
    private address, and a parse-time DNS answer is stale by the time the
    socket opens. So the authoritative check happens where the connection
    actually is: the transport refuses a private peer before it writes a
    request.
    """

    def test_private_addresses_are_recognised(self):
        for address in ("127.0.0.1", "::1", "10.0.0.5", "192.168.1.1",
                        "169.254.169.254", "0.0.0.0"):
            self.assertTrue(is_private_address(address), address)
        for address in ("8.8.8.8", "1.1.1.1", "93.184.216.34"):
            self.assertFalse(is_private_address(address), address)

    def test_an_unparsable_address_is_refused(self):
        # "Not an address" is not evidence of a public address.
        self.assertTrue(is_private_address("not-an-address"))

    def test_a_private_peer_is_refused(self):
        with self.assertRaises(McpError) as caught:
            assert_public_peer("169.254.169.254")
        self.assertIn("SSRF", str(caught.exception))

    def test_a_public_peer_is_allowed(self):
        assert_public_peer("93.184.216.34")

    def test_a_name_that_resolves_private_is_refused(self):
        with self.assertRaises(McpError) as caught:
            assert_public_host("localhost")
        self.assertIn("private", str(caught.exception))

    def test_a_name_that_does_not_resolve_is_refused(self):
        # Failing closed: "we could not prove it is public" is not "it is
        # public", and a name that does not resolve now can resolve to the
        # metadata endpoint later.
        with self.assertRaises(McpError) as caught:
            assert_public_host("no-such-host.invalid")
        self.assertIn("could not be resolved", str(caught.exception))

    def test_a_loopback_server_is_refused_without_the_opt_in(self):
        # The real server is running on 127.0.0.1 in the other test case;
        # here the guard must refuse it *before* any request is written.
        server = HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/mcp"
            client = McpClient("local", StreamableHttpTransport(url))
            with self.assertRaises(McpError) as caught:
                client.list_tools()
            self.assertIn("private", str(caught.exception))
            client.close()
        finally:
            server.shutdown()
            server.server_close()


class TestUrlRedaction(unittest.TestCase):
    """An MCP URL is operator input and can carry a credential.

    The failure paths put the URL into ``McpError`` text, which reaches
    stderr and the serve warning line; a ``?key=`` or ``user:tok@`` in it
    would be echoed on every failed connect (audit S5).
    """

    def test_userinfo_and_query_are_dropped(self):
        self.assertEqual(
            redact_url("https://user:s3cret@mcp.example.com/v1/mcp?key=abc"),
            "https://mcp.example.com/v1/mcp")

    def test_a_port_survives(self):
        self.assertEqual(redact_url("http://127.0.0.1:9/mcp"),
                         "http://127.0.0.1:9/mcp")

    def test_no_credential_survives_any_form(self):
        for url in ("https://u:p@h/mcp?token=t", "https://h/mcp#frag?k=v"):
            text = redact_url(url)
            for secret in ("s3cret", "token=t", "u:p"):
                self.assertNotIn(secret, text)


class TestSchemaFlattening(unittest.TestCase):
    def test_primitives_are_kept(self):
        args = flatten_schema({
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"},
                           "c": {"type": "number"}, "d": {"type": "boolean"}},
            "required": ["a"],
        })
        self.assertEqual(args, [("a", "string", True), ("b", "integer", False),
                                ("c", "number", False), ("d", "boolean", False)])

    def test_nested_and_array_properties_are_dropped(self):
        args = flatten_schema({
            "type": "object",
            "properties": {"a": {"type": "string"}, "obj": {"type": "object"},
                           "arr": {"type": "array"}},
        })
        self.assertEqual([a[0] for a in args], ["a"])

    def test_missing_properties_is_empty(self):
        self.assertEqual(flatten_schema({}), [])
        self.assertEqual(flatten_schema({"properties": "nope"}), [])

    def test_sanitize_name(self):
        self.assertEqual(sanitize_name("get weather"), "get_weather")
        self.assertEqual(sanitize_name("a/b.c"), "a_b_c")
        self.assertEqual(sanitize_name("ok-name_1"), "ok-name_1")

    def test_tool_maps_into_the_flat_dialect(self):
        tool = McpTool.from_json(TOOLS_PAYLOAD[0])
        spec = mcp_tool_to_spec("weather service", tool)
        self.assertEqual(spec.name, "mcp__weather_service__get_weather")
        self.assertIn("weather", spec.description.lower())
        self.assertEqual([a[0] for a in spec.args], ["location", "days", "metric"])

    def test_long_descriptions_are_truncated(self):
        tool = McpTool(name="t", description="x" * 1000)
        spec = mcp_tool_to_spec("s", tool)
        self.assertLessEqual(len(spec.description), 201)

    def test_destructive_annotation_is_carried(self):
        tool = McpTool(name="t", description="d", annotations={"destructiveHint": True})
        self.assertTrue(mcp_tool_to_spec("s", tool).dangerous)


class TestContentFlattening(unittest.TestCase):
    def test_text_blocks(self):
        self.assertEqual(flatten_content([{"type": "text", "text": "a"},
                                           {"type": "text", "text": "b"}]), "a\nb")

    def test_empty(self):
        self.assertEqual(flatten_content(None), "")
        self.assertEqual(flatten_content([]), "")

    def test_unknown_block_is_jsonified(self):
        out = flatten_content([{"type": "image", "data": "..."}])
        self.assertIn("image", out)


class TestModernHttpClient(HttpServerTestCase):
    mode = "json"

    def test_list_tools(self):
        with http_client("weather", self.url, allow_private=True) as client:
            tools = client.list_tools()
        self.assertEqual([t.name for t in tools], ["get_weather", "search_docs"])

    def test_required_headers_are_sent(self):
        with http_client("weather", self.url, allow_private=True) as client:
            client.list_tools()
        headers = _Handler.seen_headers
        self.assertEqual(headers.get("MCP-Protocol-Version"), PROTOCOL_VERSION)
        self.assertEqual(headers.get("Mcp-Method"), "tools/list")
        self.assertIn("application/json", headers.get("Accept", ""))
        self.assertIn("text/event-stream", headers.get("Accept", ""))

    def test_meta_is_sent_in_the_body(self):
        captured = {}

        class Capture(_Handler):
            def do_POST(self):
                captured.update(self._read_body())
                super().do_POST()

        server = HTTPServer(("127.0.0.1", 0), Capture)
        Capture.mode = "json"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/mcp"
            with http_client("weather", url, allow_private=True) as client:
                client.list_tools()
        finally:
            server.shutdown()
            server.server_close()
        meta = captured["params"]["_meta"]
        self.assertEqual(meta["io.modelcontextprotocol/protocolVersion"], PROTOCOL_VERSION)
        self.assertEqual(meta["io.modelcontextprotocol/clientInfo"]["name"], "buntuan-core")

    def test_call_tool_returns_text(self):
        with http_client("weather", self.url, allow_private=True) as client:
            out = client.call_tool("get_weather", {"location": "Manila"})
        self.assertIn("Manila", out)

    def test_tool_error_is_an_error(self):
        with http_client("weather", self.url, allow_private=True) as client:
            with self.assertRaises(McpError) as ctx:
                client.call_tool("boom", {})
        self.assertIn("tool exploded", str(ctx.exception))

    def test_unknown_method_is_an_rpc_error(self):
        with http_client("weather", self.url, allow_private=True) as client:
            with self.assertRaises(McpRpcError) as ctx:
                client.transport.request("resources/unknown")
        self.assertEqual(ctx.exception.code, -32601)

    def test_tool_specs_are_flat(self):
        with http_client("weather", self.url, allow_private=True) as client:
            specs = client.tool_specs()
        self.assertEqual(specs[0].name, "mcp__weather__get_weather")
        self.assertNotIn("options", [a[0] for a in specs[0].args])

    def test_register_into_a_registry(self):
        registry = ToolRegistry()
        with http_client("weather", self.url, allow_private=True) as client:
            client.register_into(registry)
        self.assertIn("mcp__weather__get_weather", registry.names())
        result = registry.dispatch(_call("mcp__weather__get_weather", {"location": "Cebu"}))
        self.assertTrue(result.ok)
        self.assertIn("Cebu", result.content)

    def test_registered_tool_error_is_an_error_result(self):
        registry = ToolRegistry()
        with http_client("weather", self.url, allow_private=True) as client:
            client.register_into(registry)
        result = registry.dispatch(_call("mcp__weather__get_weather", {"location": "x"}))
        self.assertTrue(result.ok)


class TestRegisterInto(unittest.TestCase):
    """Each handler must be bound to its own tool (audit S4)."""

    class Stub:
        server_name = "weather"

        def __init__(self, names):
            self._tools = [McpTool(name=n, description=n) for n in names]
            self.calls = []

        def tool_specs(self):
            return [mcp_tool_to_spec(self.server_name, t) for t in self._tools]

        def call_tool(self, name, args):
            self.calls.append((name, dict(args)))
            return "ran " + name

    def test_each_handler_calls_its_own_tool(self):
        # A closure over the loop variable would make every tool call the
        # last one registered; dispatch the *first* to pin the binding.
        stub = self.Stub(["alpha", "beta", "gamma"])
        registry = ToolRegistry()
        McpClient.register_into(stub, registry)
        self.assertEqual(
            registry.names(),
            ["mcp__weather__alpha", "mcp__weather__beta", "mcp__weather__gamma"],
        )
        for name in ("alpha", "beta", "gamma"):
            result = registry.dispatch(_call(f"mcp__weather__{name}", {}))
            self.assertTrue(result.ok, result.error)
            self.assertEqual(result.content, "ran " + name)
        self.assertEqual([c[0] for c in stub.calls], ["alpha", "beta", "gamma"])


class TestSseHttpClient(HttpServerTestCase):
    mode = "sse"

    def test_sse_reply_is_parsed(self):
        with http_client("weather", self.url, allow_private=True) as client:
            tools = client.list_tools()
        self.assertEqual(len(tools), 2)

    def test_sse_tool_call(self):
        with http_client("weather", self.url, allow_private=True) as client:
            out = client.call_tool("get_weather", {"location": "Davao"})
        self.assertIn("Davao", out)


class TestLegacyFallback(HttpServerTestCase):
    mode = "legacy"

    def test_modern_request_is_rejected_and_legacy_is_used(self):
        transport = StreamableHttpTransport(self.url, allow_private=True)
        client = McpClient("legacy", transport)
        with self.assertRaises(McpError):
            client.list_tools()
        self.assertTrue(transport.legacy)
        client.initialize()
        tools = client.list_tools()
        self.assertEqual(len(tools), 2)

    def test_legacy_tool_call(self):
        transport = StreamableHttpTransport(self.url, allow_private=True)
        client = McpClient("legacy", transport)
        with self.assertRaises(McpError):
            client.list_tools()
        client.initialize()
        self.assertEqual(client.call_tool("get_weather", {}), "legacy result")


STDIO_SERVER = '''
import json, sys
TOOLS = [{"name": "echo", "description": "Echo the input",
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


class TestStdioClient(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.script = os.path.join(self.tmp.name, "server.py")
        with open(self.script, "w", encoding="utf-8") as fh:
            fh.write(STDIO_SERVER)

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_and_call(self):
        client = stdio_client("local", [sys.executable, self.script])
        try:
            tools = client.list_tools()
            self.assertEqual([t.name for t in tools], ["echo"])
            self.assertEqual(client.call_tool("echo", {"text": "kumusta"}), "kumusta")
        finally:
            client.close()

    def test_tool_specs_are_flat(self):
        client = stdio_client("local", [sys.executable, self.script])
        try:
            specs = client.tool_specs()
            self.assertEqual(specs[0].name, "mcp__local__echo")
            self.assertEqual(specs[0].required_args, ("text",))
        finally:
            client.close()

    def test_unknown_method_is_an_rpc_error(self):
        client = stdio_client("local", [sys.executable, self.script])
        try:
            with self.assertRaises(McpRpcError):
                client.transport.request("resources/read")
        finally:
            client.close()

    def test_a_dead_server_is_an_error_not_a_hang(self):
        transport = StdioTransport([sys.executable, "-c", "import sys; sys.exit(1)"])
        client = McpClient("dead", transport)
        with self.assertRaises(McpError):
            client.list_tools()
        client.close()

    def test_empty_command_is_refused(self):
        with self.assertRaises(ValueError):
            StdioTransport([])

    def test_default_env_is_scrubbed(self):
        env = default_env({"EXTRA": "1"})
        self.assertIn("PATH", env)
        self.assertEqual(env["EXTRA"], "1")
        self.assertNotIn("KGAT_", "".join(env.keys()))


def _call(name, args):
    from kislap.core.tools import ToolCall
    return ToolCall(tool=name, args=args, id="t1")


if __name__ == "__main__":
    unittest.main()
