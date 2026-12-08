"""Tests for the Serve backends: wire messages → Session / ChatModel.

These are the tests that make the "compatibility" claim mean something: a
client's own system prompt must survive, a crash must be an error rather than
an empty answer, and the trace must record every run.
"""
import unittest

from kislap.core.session import Session, SessionConfig
from kislap.serve.backend import (
    BackendError,
    chat_model_backend,
    session_backend,
    split_messages,
)
from kislap.serve.server import create_server


class RecordingModel:
    def __init__(self, replies=("ok",)):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, messages):
        self.seen.append([dict(m) for m in messages])
        if not self.replies:
            raise AssertionError("more calls than scripted")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class TestSplitMessages(unittest.TestCase):
    def test_the_last_user_message_is_the_task(self):
        system, history, task = split_messages([
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer one"},
            {"role": "user", "content": "second"},
        ])
        self.assertEqual(system, "be brief")
        self.assertEqual(task, "second")
        self.assertEqual([m["content"] for m in history], ["first", "answer one"])

    def test_system_messages_are_concatenated_and_never_in_history(self):
        system, history, _ = split_messages([
            {"role": "system", "content": "one"},
            {"role": "system", "content": "two"},
            {"role": "user", "content": "go"},
        ])
        self.assertEqual(system, "one\n\ntwo")
        self.assertEqual(history, [])

    def test_no_user_message_is_an_error(self):
        with self.assertRaises(BackendError):
            split_messages([{"role": "system", "content": "x"}])

    def test_an_empty_task_is_an_error(self):
        with self.assertRaises(BackendError):
            split_messages([{"role": "user", "content": "   "}])

    def test_no_messages_is_an_error(self):
        with self.assertRaises(BackendError):
            split_messages([])

    def test_non_text_content_is_an_error(self):
        with self.assertRaises(BackendError):
            split_messages([{"role": "user", "content": [{"type": "text"}]}])

    def test_a_trailing_assistant_turn_is_refused(self):
        with self.assertRaises(BackendError) as caught:
            split_messages([
                {"role": "user", "content": "what is the weather?"},
                {"role": "assistant", "content": "let me look"},
            ])
        self.assertIn("not the user turn", str(caught.exception))
        self.assertIn("assistant", str(caught.exception))

    def test_a_trailing_tool_result_is_refused(self):
        with self.assertRaises(BackendError) as caught:
            split_messages([
                {"role": "user", "content": "what is the weather?"},
                {"role": "assistant", "content": ""},
                {"role": "tool", "content": "sunny"},
            ])
        self.assertIn("not the user turn", str(caught.exception))
        self.assertIn("tool", str(caught.exception))

    def test_a_system_message_after_the_task_is_accepted(self):
        system, history, task = split_messages([
            {"role": "user", "content": "go"},
            {"role": "system", "content": "be brief"},
        ])
        self.assertEqual(task, "go")
        self.assertEqual(system, "be brief")
        self.assertEqual(history, [])

    def test_a_client_tool_loop_after_the_task_is_refused(self):
        # A client that ran its own tools sends the call *and* the result
        # after the task. The session cannot consume them, so half-replaying
        # the conversation (and losing the result) must be an error instead.
        with self.assertRaises(BackendError) as caught:
            split_messages([
                {"role": "user", "content": "look it up"},
                {"role": "assistant", "content": "calling search"},
                {"role": "tool", "content": "the answer is 42"},
            ])
        message = str(caught.exception)
        self.assertIn("not the user turn", message)
        self.assertIn("assistant, tool", message)

    def test_one_message_after_the_task_is_enough_to_refuse(self):
        with self.assertRaises(BackendError):
            split_messages([
                {"role": "user", "content": "go"},
                {"role": "assistant", "content": "partial"},
            ])

    def test_trailing_system_messages_are_still_accepted(self):
        system, history, task = split_messages([
            {"role": "user", "content": "go"},
            {"role": "system", "content": "a late reminder"},
        ])
        self.assertEqual(task, "go")
        self.assertEqual(history, [])
        self.assertIn("a late reminder", system)


class TestSessionBackend(unittest.TestCase):
    def test_the_client_system_prompt_reaches_the_model(self):
        model = RecordingModel(["done"])
        chat = session_backend(Session(model))
        self.assertEqual(chat([
            {"role": "system", "content": "You are reviewing a patch."},
            {"role": "user", "content": "review it"},
        ]), "done")
        system = model.seen[0][0]["content"]
        self.assertTrue(system.startswith("You are reviewing a patch."))
        # The harness's own mode text is still there, after the client's.
        self.assertIn("Reasoning modes", system)
        self.assertLess(system.index("You are reviewing"),
                        system.index("Reasoning modes"))

    def test_history_is_carried_into_the_prompt(self):
        model = RecordingModel(["done"])
        chat = session_backend(Session(model))
        chat([
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
            {"role": "user", "content": "now this"},
        ])
        contents = [m["content"] for m in model.seen[0]]
        self.assertIn("earlier question", contents)
        self.assertIn("earlier answer", contents)
        self.assertIn("now this", contents)

    def test_a_model_crash_raises_rather_than_answering_empty(self):
        chat = session_backend(Session(RecordingModel([RuntimeError("no weights")])))
        with self.assertRaises(BackendError) as caught:
            chat([{"role": "user", "content": "hi"}])
        self.assertIn("no weights", str(caught.exception))

    def test_the_trace_records_every_run(self):
        trace = []
        chat = session_backend(Session(RecordingModel(["one", "two"])), trace=trace)
        chat([{"role": "user", "content": "a"}])
        chat([{"role": "user", "content": "b"}])
        self.assertEqual(len(trace), 2)
        self.assertEqual(trace[0]["answer"], "one")
        self.assertEqual(trace[1]["answer"], "two")
        self.assertIn("ok", trace[0])
        self.assertIn("loop", trace[0])

    def test_a_flagged_answer_is_still_returned(self):
        chat = session_backend(Session(
            RecordingModel(["Ang build ay passing at the tests are green."]),
            config=SessionConfig(max_repairs=0),
        ))
        self.assertEqual(chat([{"role": "user", "content": "green?"}]),
                         "Ang build ay passing at the tests are green.")

    def test_verified_mode_still_needs_a_verifier(self):
        from kislap.core.verify import Verifier
        session = Session(RecordingModel(["x [check]"]),
                          verifier=Verifier(checks={"check": True}),
                          config=SessionConfig(verified=True))
        trace = []
        chat = session_backend(session, trace=trace)
        self.assertEqual(chat([{"role": "user", "content": "go"}]), "x [check]")
        self.assertTrue(trace[0]["verified"])


class TestChatModelBackend(unittest.TestCase):
    def test_an_object_with_chat_is_used(self):
        class Model:
            def __init__(self):
                self.seen = None

            def chat(self, messages):
                self.seen = messages
                return "reply"

        model = Model()
        self.assertEqual(chat_model_backend(model)([{"role": "user", "content": "hi"}]),
                         "reply")
        self.assertEqual(model.seen[0]["content"], "hi")

    def test_a_bare_callable_is_used(self):
        self.assertEqual(chat_model_backend(lambda m: "x" * len(m))(
            [{"role": "user", "content": "ab"}]), "x")

    def test_a_non_model_is_refused_at_construction(self):
        with self.assertRaises(TypeError):
            chat_model_backend(object())

    def test_an_unknown_role_is_refused(self):
        chat = chat_model_backend(lambda m: "x")
        with self.assertRaises(BackendError):
            chat([{"role": "wizard", "content": "hi"}])

    def test_a_non_string_reply_is_refused(self):
        chat = chat_model_backend(lambda m: 42)
        with self.assertRaises(BackendError):
            chat([{"role": "user", "content": "hi"}])


class TestBackendOverHttp(unittest.TestCase):
    """The seam that matters: BackendError becomes a 502, not a 200 with ''."""

    def test_a_backend_error_is_502(self):
        import http.client
        import json
        import threading

        def chat(_messages):
            raise BackendError("model error: boom")

        server, _ = create_server(chat, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1],
                                              timeout=10)
            conn.request("POST", "/v1/chat/completions",
                         body=json.dumps({"messages": [{"role": "user",
                                                        "content": "x"}]}),
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            data = json.loads(resp.read())
            conn.close()
            self.assertEqual(resp.status, 502)
            self.assertIn("boom", data["error"]["message"])
        finally:
            server.shutdown()
            server.server_close()


class TestLoadBackend(unittest.TestCase):
    def test_a_module_attribute_is_resolved(self):
        from kislap.serve.server import load_backend
        chat = load_backend("kislap.serve.server:echo_chat")
        self.assertEqual(chat([{"role": "user", "content": "hi"}]), "[demo] hi")

    def test_a_session_is_wrapped(self):
        from kislap.serve.server import load_backend
        chat = load_backend(__name__ + ":DEMO_SESSION")
        self.assertEqual(chat([{"role": "user", "content": "hi"}]), "session says hi")

    def test_a_bad_spec_is_refused(self):
        from kislap.serve.server import ServeError, load_backend
        for spec in ("no-colon", "nope_module:x", "kislap.serve.server:nope"):
            with self.assertRaises(ServeError):
                load_backend(spec)


class DemoSession:
    """A Session-shaped object, for the CLI resolution test."""

    def run(self, task, history=(), system=""):
        from kislap.core.session import SessionResult

        class _Loop:
            stop_reason = "answer"
            last_error = ""

            def to_json(self):
                return {}

        result = SessionResult(answer=f"session says {task}", loop=_Loop())
        return result


DEMO_SESSION = DemoSession()


class TestServeWithSession(unittest.TestCase):
    def test_a_session_answers_over_both_wire_formats(self):
        import http.client
        import json
        import threading

        trace = []
        server, _ = create_server(session_backend(DEMO_SESSION, trace=trace), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            for path, body in (
                ("/v1/chat/completions",
                 {"messages": [{"role": "user", "content": "one"}]}),
                ("/v1/messages",
                 {"messages": [{"role": "user", "content": [{"type": "text",
                                                             "text": "two"}]}]}),
            ):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("POST", path, body=json.dumps(body),
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = json.loads(resp.read())
                conn.close()
                self.assertEqual(resp.status, 200)
                text = (data["choices"][0]["message"]["content"]
                        if "choices" in data else data["content"][0]["text"])
                self.assertTrue(text.startswith("session says "))
            self.assertEqual(len(trace), 2)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
