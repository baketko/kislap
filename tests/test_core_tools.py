"""Contract tests for the tool-call dialect (kislap.core.tools).

The dialect is the load-bearing part of the agent product: if the model can
be made to emit something the runtime cannot parse, the whole harness is
decorative. These tests pin the parse rules, the dispatcher's error
behaviour, and the promise that no tool failure can crash the loop.
"""
import unittest

from kislap.core.tools import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    ToolCall,
    ToolCallError,
    ToolRegistry,
    ToolResult,
    ToolSpec,
    extract_tool_blocks,
    parse_calls,
    tool_result_message,
)

READ_FILE = ToolSpec(
    name="read_file",
    description="Read a UTF-8 text file.",
    args=(("path", "string", True),),
)
LIST_DIR = ToolSpec(
    name="list_dir",
    description="List a directory.",
    args=(("path", "string", True), ("recursive", "boolean", False)),
)


class TestToolSpec(unittest.TestCase):
    def test_rejects_bad_name(self):
        with self.assertRaises(ValueError):
            ToolSpec(name="", description="x")
        with self.assertRaises(ValueError):
            ToolSpec(name="two words", description="x")

    def test_rejects_unsupported_arg_type(self):
        with self.assertRaises(ValueError):
            ToolSpec(name="t", description="x", args=(("a", "object", True),))

    def test_required_and_optional(self):
        self.assertEqual(READ_FILE.required_args, ("path",))
        self.assertEqual(LIST_DIR.required_args, ("path",))
        self.assertEqual(LIST_DIR.optional_args, ("recursive",))

    def test_prompt_line_is_one_line(self):
        line = LIST_DIR.prompt_line()
        self.assertIn("list_dir", line)
        self.assertIn("path:string", line)
        self.assertIn("recursive:boolean?", line)
        self.assertNotIn("\n", line)


class TestToolCallParse(unittest.TestCase):
    def test_parses_flat_call(self):
        call = ToolCall.parse('{"tool": "read_file", "args": {"path": "a.py"}, "id": "t1"}')
        self.assertEqual(call.tool, "read_file")
        self.assertEqual(call.args, {"path": "a.py"})
        self.assertEqual(call.id, "t1")

    def test_accepts_missing_args_and_id(self):
        call = ToolCall.parse('{"tool": "ping"}')
        self.assertEqual(call.args, {})
        self.assertEqual(call.id, "")

    def test_rejects_empty_line(self):
        with self.assertRaises(ToolCallError):
            ToolCall.parse("   ")

    def test_rejects_invalid_json(self):
        with self.assertRaises(ToolCallError) as ctx:
            ToolCall.parse("{not json")
        self.assertIn("invalid JSON", str(ctx.exception))

    def test_rejects_non_object(self):
        with self.assertRaises(ToolCallError):
            ToolCall.parse("[1,2,3]")

    def test_rejects_missing_tool_name(self):
        with self.assertRaises(ToolCallError):
            ToolCall.parse('{"args": {}}')

    def test_rejects_nested_args(self):
        with self.assertRaises(ToolCallError) as ctx:
            ToolCall.parse('{"tool": "x", "args": {"a": {"b": 1}}}')
        self.assertIn("nested", str(ctx.exception))

    def test_rejects_list_args(self):
        with self.assertRaises(ToolCallError):
            ToolCall.parse('{"tool": "x", "args": {"a": [1]}}')

    def test_rejects_non_string_id(self):
        with self.assertRaises(ToolCallError):
            ToolCall.parse('{"tool": "x", "id": 7}')

    def test_strips_code_fence(self):
        call = ToolCall.parse('```json\n{"tool": "ping"}\n```')
        self.assertEqual(call.tool, "ping")

    def test_round_trip(self):
        call = ToolCall(tool="read_file", args={"path": "a.py"}, id="t1")
        again = ToolCall.parse(call.to_json())
        self.assertEqual(again.to_json(), call.to_json())


class TestExtractBlocks(unittest.TestCase):
    def test_extracts_one_block(self):
        text = f"before\n{TOOL_CALL_OPEN}\n{{\"tool\": \"a\"}}\n{TOOL_CALL_CLOSE}\nafter"
        lines, rest = extract_tool_blocks(text)
        self.assertEqual(lines, ['{"tool": "a"}'])
        self.assertTrue(any("before" in r for r in rest))
        self.assertTrue(any("after" in r for r in rest))

    def test_extracts_multiple_blocks(self):
        text = (
            f"{TOOL_CALL_OPEN}\n{{\"tool\": \"a\"}}\n{TOOL_CALL_CLOSE}\n"
            f"{TOOL_CALL_OPEN}\n{{\"tool\": \"b\"}}\n{TOOL_CALL_CLOSE}"
        )
        lines, _ = extract_tool_blocks(text)
        self.assertEqual(len(lines), 2)

    def test_unterminated_block_still_yields_lines(self):
        text = f"{TOOL_CALL_OPEN}\n{{\"tool\": \"a\"}}\n{{\"tool\": \"b\"}}"
        lines, _ = extract_tool_blocks(text)
        self.assertEqual(len(lines), 2)

    def test_no_block_returns_empty_calls(self):
        lines, rest = extract_tool_blocks("just text")
        self.assertEqual(lines, [])
        self.assertEqual(rest, ["just text"])

    def test_a_swapped_close_fence_is_accepted(self):
        # Audit track 13: the repo was internally inconsistent — ``</|think|>``
        # (pipe-slash) for thinking but ``<|/tool_call|>`` (slash-pipe) for
        # tools — so a model shown both in ONE prompt copies whichever it saw
        # nearer the fence it is writing. A live Nemotron teacher produced
        # exactly this and its valid call was rejected as malformed.
        swapped = "</|tool_call|>"
        self.assertNotEqual(swapped, TOOL_CALL_CLOSE)
        text = f"{TOOL_CALL_OPEN}\n{{\"tool\": \"list_dir\", \"args\": {{\"path\": \".\"}}}}\n{swapped}"
        lines, rest = extract_tool_blocks(text)
        self.assertEqual(lines, ['{"tool": "list_dir", "args": {"path": "."}}'])
        self.assertEqual(rest, [])
        calls, errors = parse_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(errors, [])

    def test_both_fence_orders_coexist(self):
        body = '{"tool": "a"}'
        text = (f"{TOOL_CALL_OPEN}\n{body}\n</|tool_call|>\n"
                f"prose\n{TOOL_CALL_OPEN}\n{{\"tool\": \"b\"}}\n{TOOL_CALL_CLOSE}")
        lines, _rest = extract_tool_blocks(text)
        self.assertEqual(len(lines), 2)
        self.assertIn("prose", "\n".join(_rest))

    def test_an_unclosed_swapped_block_still_degrades(self):
        # Truncation, not a spelling choice: everything after the open fence
        # is offered as a call, exactly as before.
        text = f"{TOOL_CALL_OPEN}\n{{\"tool\": \"a\"}}\n{{\"tool\": \"b\"}}"
        lines, _ = extract_tool_blocks(text)
        self.assertEqual(len(lines), 2)


class TestParseCalls(unittest.TestCase):
    def test_splits_calls_and_errors(self):
        text = (
            f"{TOOL_CALL_OPEN}\n"
            '{"tool": "read_file", "args": {"path": "a"}}\n'
            "{broken\n"
            f"{TOOL_CALL_CLOSE}"
        )
        calls, errors = parse_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(errors), 1)
        self.assertIn("invalid JSON", errors[0])


class TestToolResult(unittest.TestCase):
    def test_block_shape(self):
        res = ToolResult(id="t1", tool="read_file", ok=True, content="hello")
        block = res.to_block()
        self.assertTrue(block.startswith("<|tool_result|>"))
        self.assertTrue(block.endswith("<|/tool_result|>"))
        self.assertIn('"ok": true', block)

    def test_error_block_carries_error(self):
        res = ToolResult(id="t1", tool="x", ok=False, error="boom")
        self.assertIn('"error": "boom"', res.to_block())
        self.assertEqual(res.to_json()["error"], "boom")


class TestRegistry(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def read_file(args):
            self.calls.append(args)
            return "file contents"

        self.registry = ToolRegistry([READ_FILE])
        self.registry.register(READ_FILE, read_file) if False else None
        # re-register with a real handler (register refuses duplicates)
        self.registry = ToolRegistry()
        self.registry.register(READ_FILE, read_file)
        self.registry.register(LIST_DIR, lambda args: "a.py")

    def test_names_sorted(self):
        self.assertEqual(self.registry.names(), ["list_dir", "read_file"])

    def test_dispatch_success(self):
        res = self.registry.dispatch(ToolCall(tool="read_file", args={"path": "a.py"}, id="t1"))
        self.assertTrue(res.ok)
        self.assertEqual(res.content, "file contents")
        self.assertEqual(res.id, "t1")

    def test_unknown_tool_is_an_error_result(self):
        res = self.registry.dispatch(ToolCall(tool="nope", id="t1"))
        self.assertFalse(res.ok)
        self.assertIn("unknown tool", res.error)
        self.assertIn("read_file", res.error)  # the available list is offered

    def test_missing_required_arg_is_an_error_result(self):
        res = self.registry.dispatch(ToolCall(tool="read_file", args={}))
        self.assertFalse(res.ok)
        self.assertIn("missing required argument", res.error)

    def test_wrong_arg_type_is_an_error_result(self):
        res = self.registry.dispatch(ToolCall(tool="read_file", args={"path": 7}))
        self.assertFalse(res.ok)
        self.assertIn("must be a string", res.error)

    def test_bool_is_not_an_integer(self):
        spec = ToolSpec(name="f", description="x", args=(("n", "integer", True),))
        reg = ToolRegistry()
        reg.register(spec, lambda a: "ok")
        res = reg.dispatch(ToolCall(tool="f", args={"n": True}))
        self.assertFalse(res.ok)

    def test_handler_crash_becomes_an_error_result(self):
        def boom(_args):
            raise RuntimeError("kaboom")

        reg = ToolRegistry()
        reg.register(READ_FILE, boom)
        res = reg.dispatch(ToolCall(tool="read_file", args={"path": "x"}))
        self.assertFalse(res.ok)
        self.assertIn("RuntimeError", res.error)
        self.assertIn("kaboom", res.error)

    def test_non_string_content_is_jsonified(self):
        reg = ToolRegistry()
        reg.register(READ_FILE, lambda a: {"k": 1})
        res = reg.dispatch(ToolCall(tool="read_file", args={"path": "x"}))
        self.assertEqual(res.content, '{"k": 1}')

    def test_duplicate_registration_is_refused(self):
        with self.assertRaises(ValueError):
            self.registry.register(READ_FILE, lambda a: "")

    def test_prompt_block_lists_every_tool(self):
        block = self.registry.prompt_block()
        self.assertIn("read_file", block)
        self.assertIn("list_dir", block)
        self.assertIn(TOOL_CALL_OPEN, block)

    def test_prompt_block_empty_when_no_tools(self):
        self.assertEqual(ToolRegistry().prompt_block(), "")


class TestToolResultMessage(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(tool_result_message([]), "")

    def test_one_line_per_result(self):
        results = [
            ToolResult(id="t1", tool="a", ok=True, content="x"),
            ToolResult(id="t2", tool="b", ok=False, error="e"),
        ]
        msg = tool_result_message(results)
        self.assertEqual(msg.count("<|tool_result|>"), 2)
        self.assertIn("t1", msg)
        self.assertIn("t2", msg)


if __name__ == "__main__":
    unittest.main()
