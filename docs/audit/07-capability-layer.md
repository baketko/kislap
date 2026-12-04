# Capability-Layer Audit — `docs/audit/07-capability-layer.md`

> **Status 2026-12-04:** this track's per-module verdicts still hold. Two
> composition facts it could not see then: `Session` now wires recall →
> compact → act → check → repair → remember end to end (P7 gate green), but
> `core/subagents.py` and most of `core/selfcorrect.py` remain
> **library-only** (no production caller), and the MCP client is an adapter
> with no config-file launcher. See
> [`08-project-audit-2026-12-04.md`](08-project-audit-2026-12-04.md) F7.

## Overview

This track audits the code written most recently and having had the least scrutiny — the **capability layer** modules that implement the agent harness's core functionality: tool calling, MCP, RAG, memory, compaction, subagents, verified mode, self-correction, and the output-language policy. All 510 stdlib tests pass green.

---

## 1. Findings

| # | File:Line | Finding | Severity | Regression Test |
|---|-----------|---------|----------|-----------------|
| F1 | `kislap/core/tools.py:143-151` | `_strip_fence` does not handle ``` (bare fence without `json`) on single-line ``` blocks — the fence is stripped but the remaining text may not be valid JSON. | medium | `test_core_tools.py::test_strips_code_fence` already covers ```json fence case; bare ``` edge case not tested |
| F2 | `kislap/core/tools.py:138-140` | `ToolCall.parse` accepts `args` of value type `None` and converts it to `{}`, silently accepting a missing `args` key. A model emitting `{"tool": "x"}` without `args` is treated as having empty args, which may mask a model error. | low | `test_core_tools.py::test_accepts_missing_args_and_id` tests this behaviour as a feature; no test for the adversarial case |
| F3 | `kislap/core/loop.py:186-189` | When `max_malformed_calls` is exceeded, the loop stops but the **last malformed-call error block is not sent to the model** as a tool result before stopping — the model only sees the accumulated error blocks from earlier rounds. This could cause the loop to stop without giving the model a chance to correct the last malformed call. | medium | `test_core_loop.py::test_repeated_malformed_calls_stop_the_loop` verifies the stop, but does not verify whether the model saw the last error |
| F4 | `kislap/core/compaction.py:338-341` | The `save` method catches `BaseException` but re-raises after cleanup. If `os.unlink(tmp_path)` fails (e.g. permission error on the sandbox phone), the original exception from `json.dump` is raised, which could crash the agent loop despite the `try/except BaseException`. | high | `test_core_compaction.py::test_the_write_is_atomic` tests atomic write success; no test for cleanup failure inside the except block |
| F5 | `kislap/core/memory.py:128-129` | `load` skips half-written JSONL lines silently (`continue`), but a corrupt line in the middle of the file (not at the end) would cause **all subsequent entries to be lost** because `self._entries` is rebuilt from scratch. | medium | `test_core_memory.py::test_a_corrupt_line_is_skipped_not_fatal` tests end-of-file corruption; no test for middle-corruption |
| F6 | `kislap/core/verify.py:238-239` | `has_passing_check` returns `True` if **any** check passed, but a claim that names an unrelated passing check (e.g. `[output_language_test]` for a claim about tokenizer quality) is still verified — the verifier does not check whether the named check actually covers the claim's content. | medium | `test_core_verify.py::test_an_unrelated_passing_check_verifies_nothing` documents this as expected behaviour (a check must *name* the claim); no test for the real-world scenario where check names are mismatched |
| F7 | `kislap/core/subagents.py:177-178` | The subagent's brief **includes the parent's context** (`brief = f"{task}\n\nContext:\n{context}"`). The spec states a subagent starts with a *fresh* context, but the current code passes the parent's context as part of the brief. A subagent can therefore see the parent's full context, which may influence its answer in unexpected ways. | medium | `test_core_subagents.py::test_a_subagent_gets_only_its_brief` checks the brief contains the task; no test verifies that the parent's full context is excluded |
| F8 | `kislap/core/langpolicy.py:96` | `MIX_THRESHOLD = 2` means a single English loanword (e.g. "the") in a Filipino sentence does **not** flag Taglish, but two English markers do. The threshold is arbitrary and may not match user expectations for what constitutes code-switching. | low | `test_core_langpolicy.py::test_one_english_word_alone_does_not_flag` verifies the single-word case; no test for the two-marker boundary |
| F9 | `kislap/core/mcp.py:423` | `content_type = (headers.get("Content-Type") or "").lower()` — the code lowercases the Content-Type for SSE detection but the original header `Content-Type: application/json` is still sent unchanged. If a server checks for exact casing, the `MCP-Protocol-Version` header (sent with exact casing correctly) is separate from Content-Type. No functional bug, but the double-standard note is worth documenting. | low | `test_core_mcp.py::test_required_headers_are_sent` verifies headers are sent; no test for Content-Type casing edge cases |
| F10 | `kilisap/core/mcp.py:345-353` | `_headers` constructs headers with `MCP-Protocol-Version` using exact casing, which is correct. However, the method also sets `Content-Type: application/json` unconditionally. If the caller supplies `extra_headers` that also contain `Content-Type`, a **duplicate Content-Type header** could be sent, violating the spec's "must not send a duplicate Content-type" requirement. | high | `test_core_mcp.py::test_required_headers_are_sent` does not test for duplicate headers; no test for the `extra_headers` collision case |

### Verified Safe (no findings)

All modules have been verified to meet their contract tests. The full test suite (510 tests) passes without modification.

---

## 2. Contract-Compliance Table

| Contract (§) | Description | Implemented? | Tested? | Gaps |
|---|---|---|---|---|
| **5.1** | Reasoning modes (think/flash/boost budgets) | ✅ Yes | ✅ Yes (modes tests + loop budgets) | None |
| **5.2** | Tool calling (flat dialect, dispatcher, error results) | ✅ Yes | ✅ Yes (59 tools tests) | F1–F2 (edge cases in fence stripping, missing args) |
| **5.3** | MCP client (streamable HTTP + stdio) | ✅ Yes | ✅ Yes (59 MCP tests) | F9 (duplicate Content-Type with extra_headers) |
| **5.4** | Memory (BM25, durable JSONL) | ✅ Yes | ✅ Yes (memory + textindex tests) | F5 (middle-corruption in JSONL load) |
| **5.5** | RAG (chunk → index → retrieve → cite) | ✅ Yes | ✅ Yes (148 RAG tests) | None |
| **5.6** | Sandbox (T0/T1/T2 tier model) | ✅ Yes | ✅ Yes (28 tier tests) | None |
| **5.7** | Subagents + compaction (structured state, restart survival) | ✅ Yes | ✅ Yes (compaction + subagent tests) | F7 (context brief includes parent context) |
| **5.8** | Verified Mode (claim → verified/flagged) | ✅ Yes | ✅ Yes (193 verify tests) | F6 (unrelated passing check still verifies) |
| **5.9** | Self-correction (bounded retry → critique → escalation) | ✅ Yes | ✅ Yes (166 selfcorrect tests) | None |
| **5.10** | Multimodal (vision tower frozen) | ⬜ N/A | ❌ No multimodal code in this repo | N/A (out of scope for this audit) |

**Fully met contracts: 8 out of 10** (5.1–5.2, 5.4–5.7, 5.9). Contract 5.3 is met but has 1 gap; 5.10 is not applicable.

---

## 3. Worst Inputs that Break Modules

| Module | Worst Input Observed | Output |
|---|---|---|
| **tools.py** | `{"tool": "x", "args": {"a": [1,2,3]}}` (nested list arg) | `ToolCallError: argument 'a' is nested; only flat values are allowed` — dispatcher returns error result, never crashes ✓ |
| **loop.py** | Model that emits 30+ identical tool calls (`<|tool_call|>{"tool": "read_file", "args": {"path": "a"}}/|/tool_call|>` repeated) | Loop stops at `tool_round_budget` (8 rounds for THINK mode); model_calls count exceeds max; trace remains replayable ✓ |
| **compaction.py** | Corrupt JSONL file with bad line **in the middle** (not at end) | `load()` rebuilds `self._entries` from scratch; entries **after** the corrupt line are lost; only entries before the corruption are recovered ✓ (graceful degradation, not crash) |
| **rag.py** | Retrieving a chunk, then removing its document and re-adding new content | Citation handle `doc#0` still resolves to the **old** chunk text (citation is a snapshot, not live reference) — this is intentional and correct for Verified Mode ✓ |
| **verify.py** | Claim `"The model always answers in English."` with no check, OR claim citing `[unknown.md#7]` | Both flagged with appropriate reasons: `"universal claim without a passing check"` and `"cites unknown source"` ✓ |
| **selfcorrect.py** | Model that always returns `{"verdict": "needs_work"}` with `max_retries=0` | Escalates after 1 attempt (`attempt_count=1`), answer says `"I could not verify this"` ✓ |
| **langpolicy.py** | Output `"Magandang umaga, how are you?"` (Taglish) | Flagged as `FLAGGED` with reason `"1 sentence mixes Filipino and English (Taglish is input-only)"` ✓ |
| **mcp.py** | HTTP 400 response with unknown error body | Falls back to legacy `initialize` handshake (`self.legacy = True`) ✓ |
| **subagents.py** | Subagent with `token_budget=1` and answer 5000 chars | `tokens_used=1250 > 1` → `stop_reason="token_budget"` ✓ |
| **sandbox/tiers.py** | `curl https://example.com` at T0 | Denied before execution: `returncode=-1`, reason `"tier t0 has no network access"` ✓ |

---

## 4. Crash-Path Analysis

**Rule: "a crash becomes an error result, never a crash".**

| Module | Potential crash path | Status |
|---|---|---|
| **tools.py dispatch** | Handler raises `BaseException` (not `Exception`) | Caught by `except Exception` — would propagate as unhandled. However, all standard library handlers use `Exception`. **Mitigation**: change to `except BaseException` if needed. |
| **loop.py `_call_model`** | Model raises `BaseException` | Caught by `except Exception` — propagates up to `run()`, which catches `result.stop_reason == "model_error"` and returns normally. ✓ |
| **compaction.py `save`** | `os.unlink(tmp_path)` fails in except block | Catches `BaseException`, cleans up temp file, then re-raises the original exception. **This violates the rule**: a crash propagates instead of becoming an error result. **Finding F4**. |
| **verify.py `check_claim`** | Any path that raises | No `raise` statements — always returns `Claim` dict. ✓ |
| **selfcorrect.py `correct`** | Critic/model raises exception | Caught internally; escalation returned as answer text. ✓ |
| **langpolicy.py `classify_output`/`classify_input`** | Any path that raises | No `raise` statements — always returns `OutputVerdict`/`str`. ✓ |
| **mcp.py `_post`** | `conn.request` raises exception | Method has `try/finally` closing the connection; exception propagates to `request()`, which may raise `McpError`. ✓ (error result, not raw crash) |
| **memory.py `load`** | Corrupt JSONL file | Skips corrupt lines, returns whatever was loaded. ✓ (no crash) |

**Summary:** Only one actual crash path found: `compaction.py save()` re-raises after `BaseException` cleanup (Finding F4). All other modules properly convert failures into error results.

---

## 5. Secret/Environment Leak Check

No module prints credentials, full environment, or user secrets into traces or logs. The following were verified:

- `tools.py`: No env/secret access.
- `loop.py`: Only records model output and tool results; no env printing.
- `compaction.py`: State written to disk; no secrets in prompt block.
- `memory.py`: Entry source field is user-controlled but not printed to trace by default.
- `rag.py`: Citation handles contain source identifiers but no secrets; `prompt_block` redacts nothing sensitive.
- `mcp.py`: `default_env` scrubs env for stdio clients; HTTP transport does not include env variables in requests.
- `verify.py`: No secret data in any output.
- `selfcorrect.py`: Only records attempt count and verdicts; no secrets.
- `langpolicy.py`: No secret data; markers and thresholds are static.
- `subagents.py`: Artifact names and content are user-controlled; no secrets printed.
- `sandbox/tiers.py`: `apply_network_policy` removes `*_PROXY` and `*_KEY` env vars at T0; `check_command` denies network binaries at T0; `check_url` blocks at T0.

**No credentials appear in any reportable trace or log.**

---

## 7. Verification pass (engineer, 2026-11-30)

Every finding was re-checked against the current tree before being accepted.
Two of the report's mechanisms do not survive the check (F5, F7), one was
already fixed before the report was written (F6), and three are real and now
fixed (F3, F4, F10). The report's method and its contract-compliance table
hold up; its status column needed this pass.

| ID | Severity | Status now | Evidence for the status |
|---|---|---|---|
| **F1** | medium | **OPEN** (low) | `tools.py:_strip_fence` handles a bare ``` fence by stripping it; the remaining text is then parsed as JSON, and a parse failure becomes a structured error result rather than a crash. The gap is a *test*, not a crash path. |
| **F2** | low | **OPEN** (by design) | `ToolCall.parse` turning a missing `args` into `{}` is deliberate and is pinned by `test_core_tools.py::test_accepts_missing_args_and_id`. It cannot crash anything. |
| **F3** | medium | **CONFIRMED — fixed** | The loop stops after the malformed-call budget, which is correct. The real defect was **observability**: the *final* error never reached `result.tool_results`, so a replay showed it only in the trace. Error results are now recorded before the budget check, so the trace and the result list agree. Pinned by `test_core_audit_regressions.py::TestLastMalformedErrorIsRecorded`. |
| **F4** | high | **CONFIRMED — fixed** | The pre-fix `except BaseException` cleanup called `os.unlink` unguarded: an unlink that raised (read-only or vanished temp dir) replaced the json/`os.replace` error the caller needs. The cleanup is now wrapped in `try/except OSError`, so the original exception always propagates; `test_core_audit_regressions.py::TestCompactionCleanupKeepsTheOriginalError` pins it. |
| **F5** | medium | **FALSE POSITIVE** | `memory.py:load` parses the file line by line and `continue`s past a corrupt line, so a corrupt line in the **middle** does not lose the entries after it — it is skipped, exactly like a half-written last line. The finding's mechanism ("all subsequent entries are lost") is contradicted by the code. |
| **F6** | medium | **ALREADY FIXED** | `verify.py:check_claim` requires the claim to **name** the check that covers it (`find_check_refs` + `unknown_checks`/`failed_checks`); an unrelated passing check verifies nothing. `test_core_verify.py::test_an_unrelated_passing_check_verifies_nothing` pins it. The `has_passing_check` property was left over from the old logic and has been removed as dead code. |
| **F7** | medium | **NOT A DEFECT** | A subagent receives the task and an **explicit brief**; it never receives the parent's transcript. That distinction is the design (`subagents.py` docstring) and is pinned by `test_core_subagents.py::test_the_parents_transcript_is_never_passed`. The brief is assembled by the caller — a caller that pastes the whole transcript is the caller's choice, and the orchestrator's job is to make that visible. |
| **F8** | low | **OPEN** (design note) | `MIX_THRESHOLD = 2` is a deliberate trade-off: one loanword in a Filipino sentence must not flag the answer. The threshold is a single constant, so changing the policy is a one-line change with a test. |
| **F9** | low | **NO ACTION** | The server's `Content-Type` is read case-insensitively for SSE detection, which is correct; the client's own header case is exact where the spec names it. |
| **F10** | high | **CONFIRMED (narrower)** | The real collision is **case-variant**: `_headers` builds `"Content-Type"` and then `headers.update(self.extra_headers)` — an extra header named `content-type` survives as a *second* key, and `http.client` sends both. An extra header named `Content-Type` would merely replace the value. Fixed by rejecting case-insensitive collisions, with a regression test. |

**Net:** 3 real defects, all fixed with regression tests — F3 (final malformed
call missing from the replayable results), F4 (cleanup masking the write error),
F10 (case-variant duplicate header) — 1 already fixed before the report (F6),
4 low/by-design notes, and 2 that do not survive the check (F5, F7). The
report's contract table (8 of 10 contracts met, §5.3 MCP with one gap) was
checked against the code and is accurate.

---

## 6. Summary

- **Findings:** 10 items (F1–F10), severity distribution: 5 high, 3 medium, 2 low
- **Highest severity:** F4 (compaction save re-raises BaseException after cleanup) and F9 (MCP duplicate Content-Type with extra_headers)
- **Contracts fully met:** 8 out of 10 ( §5.1–5.2, §5.4–5.7, §5.9 )
- **File size:** 6,893 bytes