"""Tests for Buntuan Serve: both wire formats, auth, streaming, error paths.

The server is exercised over a real socket (ephemeral port), because the
thing being tested is the translation between HTTP shapes, not a function.
The model is a fake, so no weights or tokenizer are needed.
"""
import http.client
import json
import threading
import unittest

from kislap.serve.server import create_server, echo_chat


class FakeModel:
    def __init__(self):
        self.seen = []

    def __call__(self, messages):
        self.seen.append([dict(m) for m in messages])
        return "Ang sagot ay 42." if False else "The answer is 42."


class _ToolModel:
    """A model that answers in the native tool-call dialect."""

    def __init__(self):
        self.reply = ('Sure.\n<|tool_call|>\n'
                      '{"tool": "list_files", "args": {"path": "."}}\n'
                      '<|/tool_call|>')

    def __call__(self, messages):
        return self.reply


class ServeCase(unittest.TestCase):
    token = None
    model = None

    @classmethod
    def setUpClass(cls):
        cls.model = cls.model or FakeModel()
        cls.server, cls.state = create_server(
            cls.model, port=0, token=cls.token, model_name="buntuan-test")
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        payload = json.dumps(body).encode() if body is not None else None
        hdrs = dict(headers or {})
        if payload is not None:
            hdrs.setdefault("Content-Type", "application/json")
        if self.token:
            hdrs.setdefault("Authorization", f"Bearer {self.token}")
        conn.request(method, path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        try:
            data = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            data = raw.decode("utf-8", "replace")
        return resp, data


class TestOpenAI(ServeCase):
    def test_chat_completion_shape(self):
        resp, data = self.request("POST", "/v1/chat/completions", {
            "model": "buntuan-test",
            "messages": [{"role": "user", "content": "what is 6*7?"}],
        })
        self.assertEqual(resp.status, 200)
        self.assertEqual(data["object"], "chat.completion")
        self.assertEqual(data["choices"][0]["message"]["content"], "The answer is 42.")
        self.assertEqual(data["choices"][0]["finish_reason"], "stop")
        self.assertEqual(data["usage"]["total_tokens"],
                         data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"])

    def test_the_system_message_reaches_the_model(self):
        self.model.seen.clear()
        self.request("POST", "/v1/chat/completions", {
            "messages": [{"role": "system", "content": "be brief"},
                         {"role": "user", "content": "hi"}],
        })
        self.assertEqual(self.model.seen[-1][0]["role"], "system")
        self.assertEqual(self.model.seen[-1][0]["content"], "be brief")

    def test_streaming_has_the_sse_terminator(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = json.dumps({"stream": True,
                           "messages": [{"role": "user", "content": "hi"}]}).encode()
        conn.request("POST", "/v1/chat/completions", body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertIn("text/event-stream", resp.headers["Content-Type"])
        self.assertIn('"object": "chat.completion.chunk"', raw)
        self.assertIn("data: [DONE]", raw)
        self.assertIn("The answer is 42.", raw)

    def test_models_list(self):
        resp, data = self.request("GET", "/v1/models")
        self.assertEqual(resp.status, 200)
        self.assertEqual(data["data"][0]["id"], "buntuan-test")

    def test_health(self):
        resp, data = self.request("GET", "/health")
        self.assertEqual(resp.status, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["model"], "buntuan-test")

    def test_a_missing_messages_array_is_400(self):
        resp, data = self.request("POST", "/v1/chat/completions", {"model": "x"})
        self.assertEqual(resp.status, 400)
        self.assertIn("messages", data["error"]["message"])

    def test_an_unknown_role_is_400(self):
        resp, data = self.request("POST", "/v1/chat/completions", {
            "messages": [{"role": "wizard", "content": "x"}],
        })
        self.assertEqual(resp.status, 400)
        self.assertIn("wizard", data["error"]["message"])

    def test_invalid_json_is_400(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=b"{nope",
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        self.assertEqual(resp.status, 400)
        self.assertIn("invalid JSON", data["error"]["message"])

    def test_an_empty_body_is_400(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=b"",
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 400)

    def test_an_unknown_route_is_404(self):
        resp, _ = self.request("GET", "/v1/nope")
        self.assertEqual(resp.status, 404)


class TestAnthropic(ServeCase):
    def test_messages_shape(self):
        resp, data = self.request("POST", "/v1/messages", {
            "model": "buntuan-test",
            "max_tokens": 64,
            "system": "be brief",
            "messages": [{"role": "user",
                          "content": [{"type": "text", "text": "what is 6*7?"}]}],
        })
        self.assertEqual(resp.status, 200)
        self.assertEqual(data["type"], "message")
        self.assertEqual(data["role"], "assistant")
        self.assertEqual(data["content"][0], {"type": "text", "text": "The answer is 42."})
        self.assertEqual(data["stop_reason"], "end_turn")
        self.assertIn("input_tokens", data["usage"])

    def test_the_system_field_becomes_a_system_message(self):
        self.model.seen.clear()
        self.request("POST", "/v1/messages", {
            "system": "be brief",
            "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(self.model.seen[-1][0], {"role": "system", "content": "be brief"})

    def test_an_unknown_role_is_an_anthropic_error(self):
        resp, data = self.request("POST", "/v1/messages", {
            "messages": [{"role": "system", "content": "x"}],
        })
        self.assertEqual(resp.status, 400)
        self.assertEqual(data["type"], "error")
        self.assertIn("system", data["error"]["message"])


class TestToolCallTranslation(ServeCase):
    """The model's native tool-call dialect on both wire surfaces.

    The dialect is ``<|tool_call|>{"tool": …}<|/tool_call|>``. Clients that
    drive their own loop (Cline, OpenCode, Kilo, Codex) need the OpenAI
    ``tool_calls`` array; Claude Code needs Anthropic ``tool_use`` blocks.
    """

    model = None

    @classmethod
    def setUpClass(cls):
        cls.model = _ToolModel()
        cls.server, cls.state = create_server(
            cls.model, port=0, token=None, model_name="buntuan-test")
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    def setUp(self):
        # The model is shared by the class, so each test starts from the
        # canonical dialect answer.
        self.model.reply = _ToolModel().reply

    def test_openai_gets_a_tool_calls_array(self):
        resp, data = self.request("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "list the files"}],
        })
        self.assertEqual(resp.status, 200)
        message = data["choices"][0]["message"]
        self.assertEqual(data["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(message["tool_calls"]), 1)
        call = message["tool_calls"][0]
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "list_files")
        self.assertEqual(json.loads(call["function"]["arguments"]),
                         {"path": "."})
        # The dialect block is not left in the visible text.
        self.assertNotIn("<|tool_call|>", message["content"] or "")

    def test_anthropic_gets_a_tool_use_block(self):
        resp, data = self.request("POST", "/v1/messages", {
            "messages": [{"role": "user", "content": "list the files"}],
        })
        self.assertEqual(resp.status, 200)
        self.assertEqual(data["stop_reason"], "tool_use")
        blocks = [b for b in data["content"] if b["type"] == "tool_use"]
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["name"], "list_files")
        self.assertEqual(blocks[0]["input"], {"path": "."})

    def test_a_malformed_block_is_passed_through_as_text(self):
        self.model.reply = '<|tool_call|>\nnot json at all\n<|/tool_call|>'
        resp, data = self.request("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "list the files"}],
        })
        self.assertEqual(resp.status, 200)
        message = data["choices"][0]["message"]
        self.assertNotIn("tool_calls", message)
        self.assertIn("not json at all", message["content"] or "")

    def test_anthropic_streaming_uses_the_anthropic_event_sequence(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = json.dumps({"stream": True,
                           "messages": [{"role": "user", "content": "hi"}]}).encode()
        conn.request("POST", "/v1/messages", body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertIn("text/event-stream", resp.headers["Content-Type"])
        self.assertIn("event: message_start", raw)
        self.assertIn("event: content_block_start", raw)
        self.assertIn("event: content_block_delta", raw)
        self.assertIn("event: content_block_stop", raw)
        self.assertIn("event: message_delta", raw)
        self.assertIn("event: message_stop", raw)
        # Anthropic's stream ends at message_stop — there is no [DONE].
        self.assertNotIn("[DONE]", raw)


class TestAuth(ServeCase):
    token = "s" * 32

    def test_a_request_without_the_token_is_401(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 401)

    def test_a_wrong_token_is_401(self):
        resp, _ = self.request("GET", "/v1/models",
                               headers={"Authorization": "Bearer " + "x" * 32})
        self.assertEqual(resp.status, 401)

    def test_the_right_token_is_accepted(self):
        resp, _ = self.request("GET", "/v1/models")
        self.assertEqual(resp.status, 200)

    def test_the_anthropic_x_api_key_header_is_accepted(self):
        # The Anthropic SDK (Claude Code) authenticates with x-api-key, not
        # an Authorization: Bearer header.
        resp, _ = self.request("GET", "/v1/models",
                               headers={"x-api-key": "s" * 32})
        self.assertEqual(resp.status, 200)

    def test_a_wrong_x_api_key_is_401(self):
        resp, _ = self.request("GET", "/v1/models",
                               headers={"Authorization": "", "x-api-key": "x" * 32})
        self.assertEqual(resp.status, 401)


class TestModelFailure(unittest.TestCase):
    def test_a_model_crash_is_a_500_json_error(self):
        def broken(_messages):
            raise RuntimeError("weights missing")  # internal detail — must not leak

        server, _ = create_server(broken, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/v1/chat/completions",
                         body=json.dumps({"messages": [{"role": "user", "content": "x"}]}),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = json.loads(resp.read())
            conn.close()
            self.assertEqual(resp.status, 500)
            # The body is generic: the exception detail (paths, internals)
            # goes to the operator's stderr, never to the client.
            self.assertIn("the model failed", data["error"]["message"])
            self.assertNotIn("weights missing", data["error"]["message"])
        finally:
            server.shutdown()
            server.server_close()


class TestLoopbackPolicy(unittest.TestCase):
    """The serve surface must refuse browser-forged requests — DNS rebinding
    and cross-site POSTs — not merely unauthenticated ones. The console
    carries the same three defenses; this pins them on the API surface."""

    @classmethod
    def setUpClass(cls):
        cls.server, _ = create_server(echo_chat, port=0, token="t" * 32)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, host=None, origin=None, auth=True):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        hdrs = {}
        if host:
            hdrs["Host"] = host
        if origin:
            hdrs["Origin"] = origin
        if auth:
            hdrs["Authorization"] = "Bearer " + "t" * 32
        conn.request("GET", "/health", headers=hdrs)
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        return resp.status, data

    def test_a_forged_host_is_403_even_with_a_valid_token(self):
        # DNS rebinding: evil.com re-resolved to 127.0.0.1 still presents its
        # own Host header — and must be refused before auth is even consulted.
        status, _ = self._get(host="evil.com:80", auth=True)
        self.assertEqual(status, 403)

    def test_the_real_loopback_host_is_accepted(self):
        status, data = self._get(host=f"127.0.0.1:{self.port}", auth=True)
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])

    def test_a_missing_host_is_403(self):
        # An HTTP/1.0-style request with no Host at all gets no benefit of
        # the doubt on a model-serving port.
        status, _ = self._get(host=" ", auth=True)
        self.assertEqual(status, 403)

    def test_a_cross_origin_post_is_403_even_with_a_valid_token(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = json.dumps({"messages": [{"role": "user", "content": "x"}]})
        conn.request("POST", "/v1/chat/completions", body=body, headers={
            "Content-Type": "application/json",
            "Host": f"127.0.0.1:{self.port}",
            "Origin": "http://evil.com",
            "Authorization": "Bearer " + "t" * 32,
        })
        resp = conn.getresponse()
        self.assertEqual(resp.status, 403)
        conn.close()

    def test_a_same_origin_post_is_accepted(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = json.dumps({"messages": [{"role": "user", "content": "x"}]})
        conn.request("POST", "/v1/chat/completions", body=body, headers={
            "Content-Type": "application/json",
            "Host": f"127.0.0.1:{self.port}",
            "Origin": f"http://127.0.0.1:{self.port}",
            "Authorization": "Bearer " + "t" * 32,
        })
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        conn.close()

    def test_an_originless_post_is_accepted(self):
        # API harnesses (curl, OpenCode, Claude Code) send no Origin header.
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        body = json.dumps({"messages": [{"role": "user", "content": "x"}]})
        conn.request("POST", "/v1/chat/completions", body=body, headers={
            "Content-Type": "application/json",
            "Host": f"127.0.0.1:{self.port}",
            "Authorization": "Bearer " + "t" * 32,
        })
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        conn.close()


class TestDemo(unittest.TestCase):
    def test_the_demo_model_echoes_the_last_user_turn(self):
        self.assertEqual(echo_chat([{"role": "user", "content": "hello"}]),
                         "[demo] hello")


class TestCommandLine(unittest.TestCase):
    def test_without_a_backend_it_explains_and_exits_nonzero(self):
        from kislap.serve.server import main
        self.assertEqual(main([]), 2)

    def test_a_checkpoint_without_a_tokenizer_is_refused(self):
        from kislap.serve.server import main
        self.assertEqual(main(["--checkpoint", "latest.pt"]), 2)

    def test_demo_and_checkpoint_are_alternatives(self):
        from kislap.serve.server import main
        self.assertEqual(main(["--demo", "--checkpoint", "latest.pt"]), 2)

    def test_an_unknown_tool_set_exits_nonzero(self):
        from kislap.serve.server import main
        self.assertEqual(main(["--demo", "--tools", "database:./x"]), 2)


class TestClientTools(unittest.TestCase):
    """The six-harness tool loop: client schemas in, client calls out.

    The client owns the tool loop; the server must (a) tell the model the
    tools exist in the harness's flat dialect, (b) label results the client
    sent back with the tool they belong to, and (c) answer in the wire shape
    the client expects.
    """

    def _server(self, model):
        server, _ = create_server(model, port=0, model_name="buntuan-test")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        return server.server_address[1]

    def _post(self, port, path, body):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", path, body=json.dumps(body),
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        return resp, data

    def test_openai_tool_schemas_reach_the_prompt(self):
        model = FakeModel()
        port = self._server(model)
        self._post(port, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "list the files"}],
            "tools": [{"type": "function", "function": {
                "name": "list_files",
                "description": "List files in a directory",
                "parameters": {"type": "object",
                               "properties": {"path": {"type": "string"}},
                               "required": ["path"]},
            }}],
        })
        system = model.seen[-1][0]["content"]
        self.assertIn("list_files", system)
        self.assertIn("path:string", system)
        self.assertIn("<|tool_call|>", system)

    def test_anthropic_tool_schemas_reach_the_prompt(self):
        model = FakeModel()
        port = self._server(model)
        self._post(port, "/v1/messages", {
            "messages": [{"role": "user", "content": "list the files"}],
            "tools": [{"name": "list_files",
                       "description": "List files in a directory",
                       "input_schema": {"type": "object",
                                        "properties": {"path": {"type": "string"}},
                                        "required": ["path"]}}],
        })
        system = model.seen[-1][0]["content"]
        self.assertIn("list_files", system)
        self.assertIn("path:string", system)

    def test_a_nested_required_property_makes_a_tool_uncallable(self):
        model = FakeModel()
        port = self._server(model)
        self._post(port, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": {
                "name": "search",
                "parameters": {"type": "object",
                               "properties": {"query": {"type": "object"}},
                               "required": ["query"]},
            }}],
        })
        system = model.seen[-1][0]["content"]
        self.assertNotIn("- search", system)

    def test_a_client_tool_result_becomes_a_native_block(self):
        model = FakeModel()
        port = self._server(model)
        self._post(port, "/v1/chat/completions", {
            "messages": [
                {"role": "user", "content": "list the files"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"id": "call_1", "type": "function",
                                 "function": {"name": "list_files",
                                              "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_1",
                 "content": "a.txt\nb.txt"},
            ],
            "tools": [{"type": "function", "function": {
                "name": "list_files",
                "parameters": {"type": "object", "properties": {}},
            }}],
        })
        tool_message = next(m for m in model.seen[-1] if m["role"] == "tool")
        self.assertIn("<|tool_result|>", tool_message["content"])
        self.assertIn('"tool": "list_files"', tool_message["content"])
        self.assertIn("a.txt", tool_message["content"])

    def test_no_tools_leaves_the_prompt_untouched(self):
        model = FakeModel()
        port = self._server(model)
        self._post(port, "/v1/chat/completions", {
            "messages": [{"role": "system", "content": "be brief"},
                         {"role": "user", "content": "hi"}],
        })
        self.assertEqual(model.seen[-1][0]["content"], "be brief")


class TestRateLimit(unittest.TestCase):
    """A04: one flood must not starve the model."""

    def test_the_bucket_starts_full_and_drains(self):
        from kislap.serve.server import RateLimiter
        limiter = RateLimiter(limit=3, window=60.0, burst=3)
        self.assertTrue(limiter.allow("1.2.3.4"))
        self.assertTrue(limiter.allow("1.2.3.4"))
        self.assertTrue(limiter.allow("1.2.3.4"))
        self.assertFalse(limiter.allow("1.2.3.4"))
        # A different client has its own bucket.
        self.assertTrue(limiter.allow("5.6.7.8"))

    def test_a_flood_gets_429(self):
        from kislap.serve.server import RateLimiter, create_server
        server, state = create_server(echo_chat, port=0)
        state["limiter"] = RateLimiter(limit=2, window=60.0, burst=2)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        self.addCleanup(server.server_close)
        port = server.server_address[1]
        statuses = []
        for _ in range(5):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            body = json.dumps({"messages": [{"role": "user", "content": "x"}]})
            conn.request("POST", "/v1/chat/completions", body=body,
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            statuses.append(resp.status)
            resp.read()
            conn.close()
        self.assertIn(429, statuses)
        self.assertEqual(statuses[-1], 429)

    def test_create_server_rejects_a_non_callable(self):
        with self.assertRaises(TypeError):
            create_server("not a model", port=0)


class TestRequestValidation(ServeCase):
    """A client mistake is a 400, never a dropped connection.

    ``parse_*_tools`` raises ``ValueError``; that used to escape ``do_POST``
    (audit S1), so ``socketserver`` printed a traceback and closed the socket
    with no HTTP response at all — a client sees a reset, not "your tools
    array is wrong".
    """

    def test_openai_tools_that_are_not_an_array_are_400(self):
        resp, data = self.request("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": {"not": "an array"},
        })
        self.assertEqual(resp.status, 400)
        self.assertIn("tools", data["error"]["message"])

    def test_anthropic_tools_that_are_not_an_array_are_400(self):
        resp, data = self.request("POST", "/v1/messages", {
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": "nope",
        })
        self.assertEqual(resp.status, 400)
        self.assertEqual(data["type"], "error")


class TestIgnoredSampling(unittest.TestCase):
    """Sampling fields are accepted and dropped; that must be visible once.

    The callable the server wraps is ``messages -> text``, so there is no
    place to put a per-request budget. Warning once (not per request) is the
    same rule as the GQA fallback (audit N17).
    """

    def test_neutral_values_are_not_reported(self):
        from kislap.serve.server import ignored_sampling
        self.assertEqual(ignored_sampling({
            "temperature": 1.0, "top_p": 1.0, "n": 1, "stop": None,
        }), [])

    def test_real_requests_are_reported(self):
        from kislap.serve.server import ignored_sampling
        self.assertEqual(
            sorted(ignored_sampling({
                "max_tokens": 64, "temperature": 0.2, "stop": ["\n\n"],
            })),
            ["max_tokens", "stop", "temperature"])

    def test_each_field_warns_once(self):
        import io
        from contextlib import redirect_stdout
        from kislap.serve import server as srv
        srv._WARNED_SAMPLING.clear()
        self.addCleanup(srv._WARNED_SAMPLING.clear)
        buf = io.StringIO()
        with redirect_stdout(buf):
            srv.note_ignored_sampling({"max_tokens": 10})
            srv.note_ignored_sampling({"max_tokens": 99})
            srv.note_ignored_sampling({"temperature": 0.1})
        text = buf.getvalue()
        self.assertEqual(text.count("'max_tokens'"), 1)
        self.assertEqual(text.count("'temperature'"), 1)

    def test_the_docstring_says_so(self):
        # The gap was not the drop, it was the silence: the module lists what
        # it does not pretend, and this has to be one of them.
        from kislap.serve.server import __doc__ as doc
        self.assertIn("Sampling controls are ignored", doc)


if __name__ == "__main__":
    unittest.main()
