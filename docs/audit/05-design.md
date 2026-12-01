# Track 5 — Design audit (deep modules, seams, leverage)

**Date:** 2026-11-30
**Scope:** `kislap/core/` (tools, modes, loop, memory, rag, compaction, mcp, subagents,
verify, selfcorrect, langpolicy, textindex), `kislap/train/` (config, pretrain,
model_torch, jobs, kaggle_api, hf_hub, secrets, kernels/), `kislap/sandbox/`,
`kislap/console/`, `kislap/model/`, `kislap/data/`.
**Design intent audited against:** `docs/MASTER_LOOP.md` §5 (capability contracts,
lines 436–550) and §4 (the phase map, lines 284–433).
**Method:** every module in scope was read in full. Claims are checked with
`grep`/`python3` snippets whose output is reproduced. No code was changed and the
full test suite was not run (targeted snippets only).

---

## Executive summary

**18 findings: 4 high, 9 medium, 5 low. No critical finding.**

The single structural fact that explains most of them:

> `kislap/core/` is 12 modules. The in-repo dependency graph reaches **5** of them
> (`tools`, `modes`, `textindex`, `loop`, `subagents`). The other **7** —
> `compaction`, `verify`, `selfcorrect`, `langpolicy`, `mcp`, `memory`, `rag` —
> have **zero production callers**. They are imported only by their own test and,
> for some, by `kislap/core/__init__.py`.

Verified, exhaustively, over `kislap/` and `scripts/` (each module's importers,
excluding its own file, its test, and `core/__init__.py`):

```
core.compaction  → (nothing)      core.memory  → kislap/core/__init__.py
core.verify      → (nothing)      core.rag     → kislap/core/__init__.py
core.selfcorrect → (nothing)      core.modes   → core/loop.py, core/subagents.py
core.langpolicy  → (nothing)      core.textindex → core/memory.py, core/rag.py
core.mcp         → (nothing)      core.tools   → loop.py, mcp.py, subagents.py
core.subagents   → (nothing)      core.loop    → subagents.py
```

The modules themselves are good — several are genuinely deep, and the tool
dialect is the best-designed thing in the repo (one parse → validate → dispatch
→ result definition, one caller). **The failure is not in the modules; it is that
nothing composes them.** There is no runtime, no harness object, no session.
That is why P7's gate (`MASTER_LOOP.md:380-382` — "a scripted task … completes
end-to-end through the harness") cannot be met today, and why every remaining
capability contract is converging on one 243-line file.

Second structural fact: **the design intent in the docs and the code have drifted
in four independently checkable places** (§2's phase numbering, the headline test
count, `docs/AUDIT.md`'s A27, and the tokenizer's special-token set).

**Module most at risk:** `kislap/core/loop.py` — the shallowest module with the
largest number of policies pointed at it and no alternative home. See D2.

---

## 1. Deep-modules table

Interface size = top-level public callables + public methods of the main class.
Verdicts: **deep** (small surface, large hidden behaviour) / **mixed** /
**shallow** (surface ≈ behaviour; leaks internals).

| Module | LOC | Interface size | Verdict | The single change that would deepen it |
|---|---|---|---|---|
| `core/textindex.py` | 174 | 4 top-level (`tokenize`, `Hit`, `BM25Index`, `rank`) | **deep** | none needed |
| `core/modes.py` | 138 | 7 top-level, 4 `Mode` methods | **deep** | make it the single owner of `CHARS_PER_TOKEN` / `estimate_tokens` / `ModelFn` (D6) |
| `core/tools.py` | 349 | 9 top-level, 8 `ToolRegistry` methods | **deep** | none — the reference module for the rest of the harness |
| `core/rag.py` | 273 | 7 top-level, 12 `RagIndex` methods | **deep** | none |
| `core/memory.py` | 278 | 2 top-level, 11 `MemoryStore` methods | **deep** | share one atomic-write helper (D7) |
| `sandbox/t0.py` | 134 | `run`, `scrub_env`, `ExecResult` | **deep** | none |
| `train/jobs.py` | 220 | 11 top-level | **mixed** (deep bundler, shallow auth) | split the CLI driver from `bundle_sources` |
| `config.py` | 187 | 1 class, 4 presets, 4 derived helpers | **deep** | add `from_json` / `with_overrides` / `for_vocab` (D9) |
| `core/verify.py` | 281 | 9 top-level, 7 `Verifier` methods | **deep but orphaned** | give it a caller — it is the only module that implements §5.8 and nothing calls it (D1) |
| `core/compaction.py` | 404 | 6 top-level, 8 `ConversationState` methods, 6 `Compactor` methods | **mixed** | return `ConversationState` from `compact()`, not `List[Dict[str,str]]` (D13) |
| `core/mcp.py` | 704 | 17 top-level, 2 transports + client | **mixed** — deep at the edges (`Transport`, mcp.py:176-187 is a real seam), flat in the middle | split into `core/mcp/` (transports / client / flatten) |
| `core/subagents.py` | 294 | 11 top-level, 7 `Orchestrator` methods | **mixed** | `SubagentResult.tool_results: List[ToolResult]`, not `List[Any]` (D18) |
| `sandbox/tiers.py` | 421 | 25 in `__all__` | **mixed** — a deep frozen policy object with no client | write the file/HTTP tools that call `check_path`/`check_url` (D14) |
| `core/loop.py` | 243 | 6 top-level, 4 `AgentLoop` methods | **shallow-in-waiting** | extract the post-answer gates into a list of `AnswerGate` (D2) |
| `core/selfcorrect.py` | 279 | 9 top-level | **shallow** | two near-identical ladders (`correct` 164-232, `self_check` 235-279) — one implementation |
| `core/langpolicy.py` | 397 | **29** in `__all__` | **shallow** — the widest public surface in `core/` for the smallest job | collapse to 3 entry points; the rest is debugging surface |
| `core/__init__.py` | 49 | 23 in `__all__` | **misleading** | export the whole package, or state clearly that it is partial (D12) |

---

## 2. Answers to the six specific questions

### Q1 — Is `loop.py` the single execution path?

**Mostly yes, with one parallel path.** This is mostly a *good* result, and it
should be recorded as such.

| Concern | Re-implements the loop? | Evidence |
|---|---|---|
| **Subagents** | **No** | `Orchestrator.dispatch` calls `AgentLoop(registry, spec.model, config).run(brief)` — `subagents.py:186`. One line. |
| **MCP** | **No** | `McpClient.register_into` builds `ToolSpec`s and closures and registers them into a `ToolRegistry` — `mcp.py:611-640`, proven end-to-end by a real local HTTP server at `tests/test_core_mcp.py:313-327`. |
| **Self-correction** | **Yes, partially** | `selfcorrect.py` builds its own message lists (`104-108`, `144-146`, `191`, `251`) and calls the model directly, bypassing the registry, the trace and the malformed-call recovery. It has no tool half, so it is a *model-only variant*. |

**Quantified duplication.** `kislap/core/` contains **7** places that build a
`messages` list to hand to a model:

| # | Site | Tool-capable? |
|---|---|---|
| 1 | `loop.py:124-133` (`build_messages`) | **yes** |
| 2 | `compaction.py:253-255` | no |
| 3 | `subagents.py:237-240` | no |
| 4 | `selfcorrect.py:104-108` | no |
| 5 | `selfcorrect.py:144-146` | no |
| 6 | `selfcorrect.py:191` | no |
| 7 | `selfcorrect.py:251-252` | no |

So **1 of 7** message builders can carry tools, and only subagents reuse it. The
repeated scaffolding is the same five lines six times: *build messages → call the
model → catch `Exception` → return a result object*:
`selfcorrect.py:196-205`, `selfcorrect.py:253-261`, `subagents.py:241-245`,
`compaction.py:257-260`, `loop.py:140-148`. That is ~30 duplicated lines across 5
sites, with five independently-written `except Exception` handlers and five
different failure representations (`CorrectionResult.escalation_reason`,
`SubagentResult.error`, `heuristic_state`, `stop_reason="model_error"`).

### Q2 — One definition of "a tool call"?

**Yes — exactly one, and this is the strongest finding in the repo's favour.**

| Stage | Definition | Non-test callers |
|---|---|---|
| parse | `ToolCall.parse` `tools.py:124-151` → `parse_calls` `tools.py:332-342` | `loop.py:179` |
| validate | `ToolRegistry.validate_args` `tools.py:246-263` | `tools.py:275` (inside `dispatch`) |
| dispatch | `ToolRegistry.dispatch` `tools.py:265-295` | `loop.py:220` |
| result | `tool_result_message` `tools.py:345-349` ← `ToolResult.to_block` `tools.py:164-174` | `loop.py:197`, `loop.py:228` |

`grep -rn 'parse_calls\|tool_result_message\|ToolCall.parse' kislap/ scripts/`
returns hits **only** in `tools.py` and `loop.py`. MCP flattens its own schemas
into this dialect (`mcp.py:156-168`) rather than inventing a second one;
subagents register into it (`subagents.py:96`, `292`).

The one crack: the **wire format is duplicated as string literals** in four
production places — see **D4**.

### Q3 — Is the context/compaction state one shape, read by every consumer?

**The shape is single and good. The consumers are not.**

- There is exactly one durable state type: `ConversationState` (`compaction.py:56-72`)
  with `to_json` / `from_json` / `merge` / `prompt_block` / `is_empty`. Versioned
  (`STATE_VERSION = 1`, `compaction.py:34`), strictly typed on load
  (`compaction.py:91-116`), and merging is defined rather than left to the caller
  (`compaction.py:120-137`). This is right.
- **But it leaks at its own boundary.** `Compactor.compact()` returns
  `List[Dict[str, str]]` (`compaction.py:346`), not a `ConversationState`. The
  caller receives untyped dicts and must know that `role == "user"` carries the
  state block (`compaction.py:366`). The module that owns the shape throws it away
  at the seam — the wrong direction for information hiding.
- **Artifacts are modelled twice.** `ConversationState.artifacts` is `List[str]`
  of file paths (`compaction.py:68`); `subagents.Artifact` is a record with
  `name/content/kind/source` (`subagents.py:36-46`). `Verifier` takes
  `artifacts: Iterable[str]` (`verify.py:187`) — the string form, not the record.
  Wiring Verified Mode to a subagent run needs a conversion nobody has written.
- **No serve layer exists** (P6), so "the serve layer" has no shape to read. That
  is D1 again.
- **The state carries no provenance.** A `decision` in the state is a bare string
  (`compaction.py:66`), while `MemoryEntry` carries `source` and `confidence`
  (`memory.py:44-49`) and the module docstring makes sourcing a rule
  ("an entry without a source is a guess", `memory.py:13-15`). The state is the
  thing that *survives the restart*, and it is the one thing that forgets where it
  came from.

Net: one shape, one boundary leak, one duplicate model, one missing consumer.

### Q4 — Where is the boundary between "the model's opinion" and "the harness's policy"?

The boundary is **correct in `modes.py`, `tools.py`, `verify.py` and
`sandbox/`** — and **three of the four remaining policies are implemented only as
prompt strings in the current wiring.**

Policy implemented in code (correct):

| Policy | Runtime enforcement | Evidence |
|---|---|---|
| Thinking budget / tool-round cap | yes | `enforce_thinking_budget(text, mode)` at `loop.py:204`, fed by `modes.py:112-128` |
| Flat tool dialect, arg types | yes | `tools.py:138-151`, `tools.py:246-263` |
| Verified Mode verdict | yes | `Verifier.check_claim` `verify.py:209-256`; the docstring says "deliberately **not** a prompt phrase" (`verify.py:7-8`) |
| Sandbox tier limits | yes | `tiers.py:347-373` reads every limit off the frozen `TierPolicy` |

Policy implemented only as a prompt string (wrong):

| Policy | Claim in the code | What actually enforces it |
|---|---|---|
| **Boost runs a critique pass** | `Mode.critique: bool` `modes.py:51`, set `True` for `BOOST` `modes.py:65` | **nothing at runtime.** `grep -rn critique kislap/core/loop.py` → no hits. The flag's only reader is `mode_descriptions()` (`modes.py:136`), which appends `" + critique"` to a **prompt line**. §5.1 (`MASTER_LOOP.md:448-452`) says Boost "must run a critique pass before answering"; the code writes that in the system prompt and hopes. |
| **Output language policy** | `langpolicy.py:9-12`: "That needs to be a **runtime guard**, not a wish in the prompt." | The guard exists (`langpolicy.py:268-282`) but its only reachable entry points are `language_policy_prompt()` (`langpolicy.py:300`) and `language_hint()` (`langpolicy.py:329`) — both strings. `loop.py` calls neither. |
| **Delegation tool-call example** | `delegation_prompt` (`subagents.py:253-263`) | Hand-writes `<|tool_call|>` … `<|/tool_call|>` as string literals (`subagents.py:260`, `262`) instead of using `TOOL_CALL_OPEN`/`TOOL_CALL_CLOSE` (`tools.py:33-34`) or `ToolCall.to_json()` (`tools.py:115-121`). A fourth copy of the wire format, in a prompt. |

The cost is concrete and already paid once in this repo: A32
(`docs/AUDIT.md:94`) is a train/inference mismatch caused by two independently
maintained descriptions of the same thing. D4 is the same class of bug, still open.

### Q5 — Which module becomes the god-object as Nano → Mini grows?

**`kislap/core/loop.py`.** It is 243 lines today and its docstring claims it "owns
four things and nothing else" (`loop.py:3-16`). Five more must be enforced
*somewhere*, and today there is nowhere else:

| Must be enforced | Where it is today | Who would call it |
|---|---|---|
| compaction trigger | `Compactor.needs_compaction` `compaction.py:389` | nobody |
| Verified Mode gate | `Verifier.check_answer` `verify.py:258` | nobody |
| output-language guard | `check_output_language` `langpolicy.py:268` | nobody |
| Boost critique | `modes.py:65` flag | nobody |
| memory / RAG injection | `MemoryStore.prompt_block` `memory.py:262`, `RagIndex.context_for` `rag.py:267` | nobody |

`loop.py` is also the module that P6 (serving, `MASTER_LOOP.md:362-372`) must wrap
with per-request budgets, and P5 (post-training, `:351-360`) must extend with the
three modes' observable behaviour. A second family member (Mini, `:417-423`)
means a second set of budgets on the same loop.

**The deepening move:** `loop.py` should stop *owning* policy and start
*consuming a list of gates*. Concretely:

```python
# kislap/core/gates.py  (new, ~80 lines)
@dataclass(frozen=True)
class GateVerdict:
    name: str
    passed: bool
    reason: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
    def to_json(self) -> Dict[str, Any]: ...

class AnswerGate(Protocol):
    """One post-answer policy. Pure: answer + evidence in, verdict out."""
    name: str
    blocking: bool
    def check(self, answer: str, evidence: RunEvidence) -> GateVerdict: ...

DEFAULT_GATES: Tuple[AnswerGate, ...] = (
    ThinkingBudgetGate(),   # replaces the inline call at loop.py:204
    CritiqueGate(),         # finally implements Mode.critique (modes.py:65)
    LanguageGate(),         # wraps langpolicy.check_output_language (langpolicy.py:268)
    CitationGate(),         # wraps Verifier + RagIndex.citations (rag.py:240)
)
```

and `AgentLoop.run` becomes:

```python
class AgentLoop:
    def __init__(self, registry, model, config=None,
                 gates: Sequence[AnswerGate] = DEFAULT_GATES) -> None: ...
```

with the body of `run`'s tail (`loop.py:202-209`) replaced by a loop over the
gates that appends `TraceEntry("gate", verdict.to_json())` and sets
`stop_reason = f"gate:{gate.name}"` on a blocking failure. `loop.py` then holds
exactly what its docstring claims, and adding a sixth policy is a new 30-line
file plus one tuple entry instead of a new branch in the spine.

**Migration order** (each step independently green):
1. Add `core/gates.py` with `ThinkingBudgetGate` only, and have `loop.py` use it.
   `tests/test_core_loop.py` must stay green unmodified — that is the proof the
   refactor is behaviour-preserving.
2. Add `CritiqueGate` (wraps `selfcorrect.critique`, `selfcorrect.py:141`), wire it
   to `mode.critique`. New test: a BOOST-mode scripted run records a `gate` trace
   entry; a FLASH-mode run does not.
3. Add `LanguageGate` + `CitationGate`, both default-off, enabled by a
   `LoopConfig` flag. New test: an answer with an unresolvable handle
   (`verify.py:220-224`) produces `stop_reason="gate:citation"`.
4. Delete the `mode_descriptions()` "+ critique" line (`modes.py:136`) — the
   policy is now code, not prompt.

**How it is tested:** `tests/test_core_gates.py`, one class per gate, each with a
pass case, a fail case and a "gate raised → trace entry recorded" case; plus one
integration test in `tests/test_core_loop.py` that asserts the default gate tuple
is applied in order and that `stop_reason` names the failing gate.

### Q6 — P0–P12 module map, and which phases need 5+ modules

| Phase | Modules it touches | Count | ≥5? |
|---|---|---|---|
| **P0** Foundation | `config.py`, `model/reference.py`, `data/bpe.py`, `sandbox/t0.py`, `nim.py`, `console/vault.py`, `console/server.py`, `train/kaggle_api.py`, `train/jobs.py`, `train/hf_hub.py`, `tests/` | 10 | ⚠️ (done) |
| **P1** Data + tokenizer | `data/bpe.py`, `data/audit.py`, `kernels/tokenizer_bakeoff/`, `kernels/tokenizer_loss/`, `kernels/pilot_data/`, `config.py`, `scripts/ablation_configs.py` | 7 | ⚠️ |
| **P2** Training correctness | `train/model_torch.py`, `train/pretrain.py`, `config.py`, `model/reference.py`, `kernels/selftest/` | 5 | ⚠️ boundary |
| **P3** Pilot evidence | `scripts/ablation_configs.py`, `kernels/pilot_train/`, `kernels/pilot_data/`, `config.py`, `train/pretrain.py`, `scripts/kaggle_run.py` | 6 | ⚠️ |
| **P4** Nano pretrain | `train/pretrain.py`, `train/model_torch.py`, `config.py`, `scripts/kaggle_run.py`, `train/jobs.py`, `train/hf_hub.py`, `kernels/bench/` | 7 | ⚠️ |
| **P5** Post-training | **new SFT module (none exists)**, `core/loop.py`, `core/modes.py`, `core/langpolicy.py`, `data/`, `nim.py`, `config.py` | 7 + greenfield | ⚠️⚠️ **worst** |
| **P6** Serving | **new serve module (none exists)**, `core/loop.py`, `core/compaction.py`, `core/tools.py`, `core/modes.py`, `console/server.py` | 6, all new wiring | ⚠️⚠️ |
| **P7** Core harness | all 12 of `kislap/core/` + 12 `tests/test_core_*.py` | 24 | ⚠️⚠️ (legitimate, but unbounded) |
| **P8** Bench + Verified Mode | `core/verify.py`, `core/rag.py`, `core/langpolicy.py`, `kernels/bench/`, new bench harness | 5 | ⚠️ boundary |
| **P9** Multimodal | `config.py`, `train/model_torch.py`, `model/reference.py`, `data/`, `kernels/bench/`, new vision module | 6 | ⚠️ |
| **P10** Forge + Console v2 | `console/server.py`, `console/vault.py`, `scripts/`, `train/jobs.py`, `config.py` | 5–6 | ⚠️ |
| **P11** Mini | `config.py`, `train/model_torch.py`, `train/pretrain.py`, `kernels/bench/`, serve | 5 | ⚠️ boundary |
| **P12** Release hardening | `docs/`, `scripts/check.sh`, `train/jobs.py`, `train/hf_hub.py`, `pyproject.toml`, every claim | 10+ | ⚠️ (legitimate) |

**10 of 12 phases require editing 5+ modules.** Reading this as a design signal
rather than a size signal: **where a deep module exists, a phase touches it and
stops** (`textindex`, `modes`, `TierPolicy`, `config.param_count` — phases touch
them and never modify them). **Where no deep module exists, every phase
re-touches the same five files.** The two missing absorbers are:

1. **A runtime/harness module** — P5, P6, P7 all need it and none has it (D1/D2).
   Adding `core/runtime.py` drops P5 and P6 from 6–7 modules to 4, because the
   composition has a home.
2. **A config loader** — P1, P3, P4 all re-touch `pretrain.py`, the kernels and
   `ablation_configs.py` because the "load → override → validate" logic has no
   owner (D9). Adding `KislapConfig.from_json/with_overrides/for_vocab` drops P3
   from 6 to 4.

---

## 3. Findings

| ID | Sev | File:line | Finding | Concrete cost |
|---|---|---|---|---|
| **D1** | **high** | `core/loop.py:29-30`; 7 orphaned modules | No composition seam anywhere in the repo. `AgentLoop` imports only `modes` and `tools`. `Compactor`, `Verifier`, `MemoryStore`, `RagIndex`, `McpClient`, `Orchestrator`, `correct()`, `check_output_language` have **zero production callers** (verified by exhaustive grep). | The P7 gate (`MASTER_LOOP.md:380-382`) is unreachable. The seam will be invented under schedule pressure inside the nearest module — today `AgentLoop.run`. |
| **D2** | **high** | `core/loop.py:160-232` | `AgentLoop` is the god-object-in-waiting: 5 policies have no other home (see Q5 table). | `loop.py` becomes the largest file in `core/` and the only test that matters; every later capability becomes a new branch in the spine. |
| **D3** | **high** | `modes.py:51,65,136`; `langpolicy.py:268,300,329` | Three contracts are prompt-only: `Mode.critique` is read only by `mode_descriptions()`; `langpolicy`'s runtime guard exists but only its prompt text is reachable; `delegation_prompt` hand-writes the wire format. | §5.1's Boost-critique rule (`MASTER_LOOP.md:448-452`) and P5's Taglish-output gate (`:351-360`) are unverifiable today. |
| **D4** | **high** | `tools.py:33-35`; `config.py:13-27`; `kernels/tokenizer_bakeoff/bakeoff.py:51-55`; `subagents.py:260,262` | The tool-call wire format is defined in **4 production places**, and the tokenizer's special-token set has already diverged from the harness's: `bakeoff.SPECIALS` has 15 entries including `<|memory|>`; `config.SPECIAL_TOKENS` has 14 and **never contains `<|memory|>`**. `grep -rn 'memory|'` → one hit, in the bake-off kernel. | 1 vocab slot trained into bpe64k for a token the harness cannot emit; and any rename of the dialect needs 4 edits across 3 packages. The train/inference mismatch class of bug (cf. A32) is still open here. |
| **D5** | medium | `verify.py:40-43` vs `compaction.py:51-52` | The "hedged, therefore unverified" vocabulary is defined **twice with different contents**: `HEDGE_MARKERS` has 11 items, `_UNVERIFIED_MARKERS` has 8; 7 shared, 4 only in verify (`perhaps`, `i guess`, `not sure`, `i suspect`), 1 only in compaction (`presumably`). | Demonstrated: `unverified_markers("This presumably works, I guess.")` → `['presumably']`; the same sentence through `Verifier` → `['i guess']`. The two halves of Verified Mode disagree about which hedges are hedges. |
| **D6** | medium | `modes.py:39-40,59-60`; `subagents.py:29-30,150-151`; `loop.py:33`; `selfcorrect.py:28`; `subagents.py:104` | The token-estimate policy is defined twice (`CHARS_PER_TOKEN = 4` in both, plus a `Mode` method and a free function), and the `ModelFn` type alias three times. | The subagent budget (`subagents.py:210`) and the mode thinking budget (`modes.py:124`) are measured by two independent constants; changing one silently re-scales the other. |
| **D7** | medium | `compaction.py:327-341`; `vault.py:42-55`; `jobs.py:50-58`; `pretrain.py:257-259` | Atomic write implemented **4×** in 3 shapes: mkstemp+fsync+replace+unlink-on-failure (compaction), mkstemp+chmod+replace+**unconditional unlink in `finally`** (vault), `path+".tmp"`+chmod+replace with no cleanup (jobs), torch.save-to-tmp+replace (pretrain). | 4 places to get fsync/chmod/cleanup right, and they already differ: only the vault path chmods 0600, only the compaction path fsyncs, only the vault path unlinks after a *successful* replace (harmless today, but the asymmetry is the bug-shaped part). |
| **D8** | medium | `verify.py:131`; `langpolicy.py:110` | Sentence splitting implemented **2× with different regexes**: `(?<=[.!?])\s+(?=[A-Z0-9])` vs `(?<=[.!?])\s+(?=[A-Z0-9\"'(])`. | A claim the verifier splits in two (because of a quote) is one sentence to the language guard, so a Taglish clause inside a quoted claim can pass the language check while the verifier flags it. |
| **D9** | medium | `pretrain.py:117-157`; `train_pilot.py:120-134`; `tokenizer_loss/run.py:206-226`; `bench/run.py:111-116`; `selftest/run.py:140,288,320,438,604`; `ablation_configs.py:33-50` | "Load config → override → validate" implemented at **5 sites of differing completeness**, plus the parameter-parity solver at **2 sites** with different rounding (`tokenizer_loss/run.py:228` rounds to 16; `ablation_configs.py:55` takes a `multiple` argument, default 16). | `bench/run.py:112` does a bare `KislapConfig(**cfg_dict)` with none of the documented tuple fix (`pretrain.py:121-124`); `train_pilot.py:132` returns `None` on a malformed ablation config that `pretrain` would reject. Both A30 and A32 (`docs/AUDIT.md:92-94`) are "the config that reached the kernel was not the one that was decided". |
| **D10** | medium | `config.py:142-157`; `pretrain.py:126-133` | `KislapConfig.nano_deep_64k()` is unreachable from the training CLI. `_config_from_args` dispatches only `pilot`, `nano`, `nano_v2`, `micro`. Verified: `nano_deep_64k` does not appear anywhere in `pretrain.py`. | The "depth vs width" open decision (`ROADMAP.md:62-63`) is expressible as a preset but runnable only as an ablation JSON through a different code path — and only the JSON path is exercised by the kernel. |
| **D11** | medium | `tests/test_core_*.py` (12 files) | **No test crosses a core-module boundary except two.** `test_core_subagents.py` imports `core.tools` (line 23); `test_core_mcp.py` imports it (line 42). Every other core test imports exactly one core module. Nothing joins `RagIndex.citations()` (`rag.py:240`) to `Verifier` (`verify.py:185`), `ArtifactStore.names()` (`subagents.py:64`) to `Verifier.artifacts` (`verify.py:190`), or `Compactor.compact()` (`compaction.py:346`) to `AgentLoop.run()` (`loop.py:160`). | The citation-handle contract is maintained by two independently-edited regexes — `f"{source}#{position}"` (`rag.py:51`) and `CITATION_RE` (`verify.py:46`). They agree today; nothing would report a drift, and the P8 gate (`MASTER_LOOP.md:392-393`) rests on it. |
| **D12** | medium | `core/__init__.py:10-16,25-49` | The package's own docstring lists 7 modules and omits `subagents`, `verify`, `selfcorrect`, `langpolicy`; `__all__` has 23 names and excludes `Compactor`, `ConversationState`, `McpClient`, `SubagentSpec`, `Verifier`, `classify_output`. | Verified by execution: `from kislap.core import Compactor` → `ImportError`. An agent that reads `__all__` to learn the package concludes the harness has no subagents, no Verified Mode and no MCP — precisely the three capabilities under audit. |
| **D13** | medium | `compaction.py:346,366`; `subagents.py:36-46`; `verify.py:187` | `ConversationState` is a single good shape, but `compact()` returns untyped message dicts, artifacts are modelled twice (`List[str]` vs `Artifact`), and the state records no provenance while `MemoryEntry` does. | Wiring Verified Mode to a subagent run, or a decision back to its memory entry, requires a conversion that does not exist; and the one artifact that survives a restart has forgotten its source. |
| **D14** | low | `tiers.py:21-22,214,242,347,392,406`; `tools.py:189-296` | The tier policy has no client. `check_path`, `check_url`, `run_in_tier`, `tier_prompt`, `describe_all` are called by nothing outside `kislap/sandbox/` and `tests/test_sandbox_tiers.py`. `tiers.py:21-22` states the contract ("the harness's own file and HTTP tools ask the policy before touching anything") — **those tools do not exist**: the only `ToolSpec(...)` constructions outside tests are `mcp.py:163`, `subagents.py:78`, `subagents.py:269`. | The tier policy's invariants are unexercised where they matter (a model-initiated file write), and P7's last two checklist items (`ROADMAP.md:51,54`) cannot close without inventing the tool set. |
| **D15** | low | `docs/AUDIT.md:89` vs `kernels/bench/run.py:112`, `train/pretrain.py:204` | A27 records `weights_only=True` as fixed; both `torch.load` call sites still pass `weights_only=False`. | The ledger is what the loop reads at step 0 (`MASTER_LOOP.md:209-212`); a false "fixed" entry is worse than an open finding. Owned by the protocol track. |
| **D16** | low | `MASTER_LOOP.md:189` vs `:312` and `:374` | The phase ID "P2" means two different things: §2 line 189 uses it for "the agent harness core"; §4 line 312 uses it for "Training correctness ✅ (95%)" with a T4 gate, and §4 line 374 puts the harness at **P7**. | An agent following §2's "P2" does agent-harness work during a GPU-correctness phase, and vice versa. |
| **D17** | low | `MASTER_LOOP.md:171` (and `:293`) | The headline "133 local stdlib tests green" is stale: `grep -c 'def test_' tests/*.py` totals **523** test methods. | The one number the green gate quotes is 4× wrong, in both directions of trust. |
| **D18** | low | `subagents.py:128,76-83` | `SubagentResult.tool_results` is typed `List[Any]`, so a parent cannot distinguish a tool result from a malformed-call error result without re-reading `loop.py`; `artifact_tool(store, source)` accepts two parameters and uses neither. | Minor interface leakage at the subagent seam. |

### D1 — the missing composition seam (the root finding)

**Evidence.** `kislap/core/loop.py` imports exactly two modules
(`loop.py:29-30`). Exhaustive grep over `kislap/` and `scripts/` for each core
module's importers (excluding its own file, its test, and `core/__init__.py`)
returns nothing for `compaction`, `verify`, `selfcorrect`, `langpolicy`, `mcp`,
`subagents`. `MemoryStore` and `RagIndex` are reachable only through
`core/__init__.py:19,21` — i.e. importable, uncalled.

**Cost.** P7's gate is a single scripted task through the harness
(`MASTER_LOOP.md:380-382`). Meeting it requires a composition that has no home,
and the composition must be written before anything else in P5/P6 can be tested.
It also means the harness's seven best-designed modules are currently proven only
against their own mocks.

**Target interface.**

```python
# kislap/core/runtime.py  (new)
@dataclass(frozen=True)
class HarnessPolicy:
    """Everything a run needs that is not the model or the task."""
    mode: Mode = THINK
    compaction_threshold_chars: int = 24_000     # 0 = never compact
    state_path: Optional[str] = None             # None = in-memory only
    keep_last: int = DEFAULT_KEEP_LAST           # compaction.py:37
    verified: bool = False                       # gate the final answer (§5.8)
    enforce_output_language: bool = False        # §5.10 / P5
    max_tool_rounds: Optional[int] = None        # None = the mode's cap
    max_model_calls: int = 32
    max_malformed_calls: int = 2

@dataclass
class RunEvidence:
    """What the gates may check an answer against."""
    citations: Dict[str, Dict[str, object]] = field(default_factory=dict)  # rag.py:240
    checks: Dict[str, bool] = field(default_factory=dict)                  # verify.py:186
    artifacts: Set[str] = field(default_factory=set)                       # subagents.py:64
    mode: Mode = THINK
    critic: Optional[ModelFn] = None

@dataclass
class HarnessResult:
    answer: str
    report: Optional[VerifiedReport]      # verify.py:74
    state: ConversationState              # compaction.py:56
    loop: LoopResult                      # loop.py:64
    artifacts: List[Artifact]             # subagents.py:36
    language: Optional[OutputVerdict]     # langpolicy.py:176

class AgentRuntime:
    """One model, one policy, one registry -> one audited run."""
    def __init__(self, model: ModelFn, policy: HarnessPolicy,
                 registry: Optional[ToolRegistry] = None,
                 memory: Optional[MemoryStore] = None,
                 rag: Optional[RagIndex] = None) -> None: ...
    def run(self, task: str, history: Sequence[Message] = ()) -> HarnessResult: ...
```

`AgentRuntime.run` is the only place that knows the order: retrieve memory+RAG →
build the loop → compact if over threshold → dispatch subagents as a normal tool
(`register_delegate_tool`, `subagents.py:276`) → gate the answer → save the state.

**Migration order.**
1. `core/runtime.py` with `verified=False`, `enforce_output_language=False`,
   compaction wired but off by default. Wire `Orchestrator`'s delegate tool into
   the default registry so subagents become reachable from the loop for the first
   time.
2. Turn on compaction and prove restart: run, compact, construct a **new**
   `AgentRuntime` on the same `state_path`, call `Compactor.restore`
   (`compaction.py:372`), assert the goal and next-action survive.
3. Turn on Verified Mode: `Verifier(citations=rag.citations(chunks),
   artifacts={a.name for a in store.items()})`.
4. Turn on the language guard.
5. Delete the now-redundant prompt builders (`default_system_prompt`
   `loop.py:94`, `delegation_prompt` `subagents.py:253`) in favour of
   evidence-driven system prompts.

**How it is tested.** `tests/test_core_runtime.py` with one end-to-end test per
capability, all driven by a scripted model (the pattern already proven at
`tests/test_core_loop.py:32-40`). The decisive test is the P7 gate itself:
"read these files, fix the failing test, explain the change", with a
`tmp_path` repo, three tools (`read_file`, `run_tests`, `save_artifact`) and a
scripted model that emits a malformed call first. Assert: `stop_reason ==
"answer"`, one `TraceEntry` per step, `HarnessResult.state.artifacts` non-empty,
and a `VerifiedReport` with `counts()["flagged"] == 0`.

### D4 — one dialect, four copies, and a tokenizer that has already drifted

**Evidence.** `tools.py:33-35` defines `TOOL_CALL_OPEN/CLOSE`, `TOOL_RESULT_OPEN/CLOSE`.
`config.py:23-24` re-declares the same two strings inside `SPECIAL_TOKENS` (the
dict the tokenizer is trained from). `bakeoff.py:51-55` re-declares **all** the
specials as a flat list, and adds `"<|memory|>"`. `subagents.py:260,262` hard-code
the block markers in a prompt string. Executed comparison:

```
config.SPECIAL_TOKENS : 14 keys
bakeoff.SPECIALS      : 15 entries
in bakeoff not config : ['<|memory|>']
in config not bakeoff : []
```

`<|memory|>` has no consumer anywhere in `kislap/` (`grep -rn 'memory|'` → one
hit, the bake-off list itself).

**Cost.** One wasted vocab slot in the shipped tokenizer; and four independent
places to edit for one dialect change, one of which (`config.SPECIAL_TOKENS`) is
the train-time contract and two of which are runtime. Any drift between them is a
train/inference mismatch — exactly the A32 failure class.

**Target interface.**

```python
# kislap/core/tools.py
def assert_dialect_matches_specials(specials: Mapping[str, str]) -> None:
    """Guard: the harness's control tokens ARE the tokenizer's special tokens."""
    expected = {"tool_call": TOOL_CALL_OPEN, "tool_result": TOOL_RESULT_OPEN,
                "think": THINK_OPEN, "/think": THINK_CLOSE}
    for key, want in expected.items():
        got = specials.get(key)
        if got != want:
            raise ValueError(f"special token {key!r} is {got!r}, the harness emits {want!r}")

def tool_call_block(calls: Sequence[ToolCall]) -> str:
    """The example a prompt needs, built from the real encoder."""
    return TOOL_CALL_OPEN + "\n" + "\n".join(c.to_json() for c in calls) + "\n" + TOOL_CALL_CLOSE
```

and `delegation_prompt` (`subagents.py:253-263`) becomes
`tool_call_block([ToolCall(tool="delegate", args={"agent": "name", "task": "what to do"})])`.
`bakeoff.py:51-55` imports `SPECIAL_TOKENS` from `kislap.config` and appends
`"<|memory|>"` explicitly with a comment saying why, or drops it.

**Migration order.** (1) `tool_call_block` + rewrite `delegation_prompt`;
(2) `assert_dialect_matches_specials` called from `bakeoff.py` at kernel start;
(3) delete `"<|memory|>"` from `bakeoff.SPECIALS` or add it to
`SPECIAL_TOKENS` and give it a consumer.

**How it is tested.** `tests/test_core_tools.py::test_dialect_matches_specials`
asserts `assert_dialect_matches_specials(SPECIAL_TOKENS)` passes and that a
mutated dict raises. `tests/test_core_subagents.py::test_delegation_prompt_uses_the_real_block`
asserts the prompt contains `TOOL_CALL_OPEN` and that the JSON line inside
re-parses through `ToolCall.parse`.

### D9 — one config loader, five copies

**Evidence.** `pretrain.py:117-157` is the complete implementation (JSON → tuple
fix → preset → 8 CLI overrides → validate). The other four are partial copies:
`train_pilot.py:120-134` (re-parses the same `KISLAP_CONFIG_JSON`, re-dispatches
the preset, returns `None` on any error), `tokenizer_loss/run.py:206-226`
(re-derives the parameter budget), `bench/run.py:111-116` (`KislapConfig(**cfg_dict)`,
no tuple fix, no validation), `selftest/run.py` (five separate `replace()` sites:
140, 288, 320, 438, 604). The budget solver exists twice with different rounding:
`tokenizer_loss/run.py:220` (`int(round(...)) * 16` hard-coded) vs
`ablation_configs.py:55` (`max(multiple, int(round(ffn/multiple)) * multiple)`,
`multiple=16` default).

**Cost.** Each copy has silently lost a different invariant. Already paid twice:
A30 (the bake-off was not parameter-parity matched, `docs/AUDIT.md:92`) and A32
(the model/corpus vocabulary mismatch, `:94`).

**Target interface.**

```python
# kislap/config.py
@classmethod
def from_json(cls, obj: Mapping[str, object]) -> "KislapConfig":
    """The ONE JSON path: tuple fix + unknown-key rejection."""
    data = dict(obj)
    if isinstance(data.get("layer_pattern"), list):
        data["layer_pattern"] = tuple(data["layer_pattern"])   # pretrain.py:121-124
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown config fields: {sorted(unknown)}")
    return cls(**data)

def with_overrides(self, **overrides: object) -> "KislapConfig":
    """Validate that every override names a real field, then replace."""
    unknown = set(overrides) - {f.name for f in fields(self)}
    if unknown:
        raise ValueError(f"unknown override(s): {sorted(unknown)}")
    return replace(self, **overrides)

@classmethod
def for_vocab(cls, base: "KislapConfig", vocab: int,
              target_params: int, multiple: int = 16) -> "KislapConfig":
    """The parameter-parity solver — one implementation (D9)."""
    ...
```

**Migration order.** (1) `from_json` + `with_overrides`, with
`_config_from_args` (`pretrain.py:117`) rewritten to call them;
(2) `bench/run.py:112` and `train_pilot.py:122` rewritten to call `from_json`;
(3) `for_vocab` replaces both budget solvers, and `scripts/ablation_configs.py`
calls it instead of `solve_ffn`; (4) add the `nano_deep_64k` preset to the CLI
(D10) or delete the classmethod.

**How it is tested.** `tests/test_config.py` gains a round-trip test
(`to_json` → JSON text → `from_json` → `==`) and an unknown-key rejection test;
`tests/test_pretrain.py:76` (already exercises `--config-json`) must stay green
unmodified. `tests/test_pilot_train_data.py` gains a case where
`KISLAP_CONFIG_JSON` is malformed and the kernel must fail rather than return
`None`.

---

## 4. Verified good — the decisions that are right

Each of these is a decision an agent should copy, not re-litigate.

| Decision | Evidence |
|---|---|
| **One tool dialect, one dispatcher.** parse → validate → dispatch → result has exactly one definition and one caller. | `tools.py:124,246,265,345`; only `loop.py:179,197,220,228` outside tests |
| **Errors are results, never exceptions.** A crashing handler becomes an error result; a crashing model becomes a stop reason. Uniform, and it is why a trace always exists. | `tools.py:282-290`; `loop.py:142-148`; `tools.py:190-197` docstring matches the code |
| **A model crash must not lose the trace.** Explicitly reasoned in the code, not accidental. | `loop.py:106-109`, `loop.py:142` |
| **Modes are a budgeted runtime policy, not three prompt strings.** The thinking budget is enforced in code with an approximate char count so no tokenizer is needed. | `modes.py:4-19`, `modes.py:112-128`; enforced at `loop.py:204` |
| **The trace is JSON-serializable by construction.** A run is replayable because the result object serializes itself, trace and tool results included. | `loop.py:79-91`, `loop.py:60-61` |
| **Subagents reuse the loop instead of re-implementing it.** The delegation seam is one line. | `subagents.py:186` |
| **MCP flattens into the same dialect and registers into the same registry** — the model cannot tell a local tool from a remote one. | `mcp.py:156-168`, `mcp.py:611-640`; proven by a real-HTTP round-trip at `tests/test_core_mcp.py:313-327` |
| **Citations are part of the chunk, not an afterthought.** Every retrieved chunk carries a resolvable handle, and `citations()` returns exactly the shape `Verifier` needs. Two modules designed for each other. | `rag.py:49-51`, `rag.py:240-256`; `verify.py:185-190` |
| **Retrieval is deterministic.** Ties break on `doc_id`, so a retrieval claim is reproducible — which is what makes a RAG claim checkable at all. | `textindex.py:165`, `textindex.py:54-56` |
| **A corrupt last line is skipped, not fatal.** Append-only survives a crash. | `memory.py:121-129` |
| **`MemoryStore`'s docstring is accurate.** "The caller only ever sees entries and hits" is true of the implementation. | `memory.py:92-95` vs `memory.py:187-275` |
| **The sandbox is the one place where policy is a frozen object, not a string.** The same `TierPolicy` drives the runtime, the prompt and the API. | `tiers.py:65-102`, `tiers.py:362-372`, `tiers.py:393`, `tiers.py:406-408` |
| **A shell string is refused with a `TypeError`** rather than parsed and hoped over. §5.6's "never a shell string built by concatenation" is enforced. | `t0.py:106-107`, `tiers.py:296-297` |
| **Secrets can never reach a pushed kernel**, because the guard refuses at the boundary instead of filtering later. | `train/secrets.py:64-92`; the refusal path at `scripts/kaggle_run.py:116-127` |
| **The auto-bundler keeps the on-device/remote split testable.** Local stdlib modules are textually embedded, so kernels need no packaging step and the phone can still test them. | `jobs.py:195-208`, `jobs.py:154-184` |
| **`Transport` is a real seam in `mcp.py`.** Two concrete transports behind one 3-method interface, each independently testable — the file's deepest idea. | `mcp.py:176-187`; `StdioTransport:190`, `StreamableHttpTransport:305` |
| **A critique that cannot be parsed is `needs_work`.** The safe direction is chosen explicitly and said so. | `selfcorrect.py:112-119`, `selfcorrect.py:137-138` |
| **The escalate-not-guess rule holds.** `escalation()` is the only answer when the ladder is exhausted; the last attempt is never dressed as a success. | `selfcorrect.py:155-161`, `selfcorrect.py:228-232`, `selfcorrect.py:276-279` |
| **`config.py` is a single source of truth** with derived helpers, and every other module defers to `param_count()` rather than recomputing. | `config.py:98-115`; `tokenizer_loss/run.py:196-204` calls it rather than re-deriving |
| **`Compactor`'s fallback is a different producer of the same shape, not a degraded one.** Never invents a decision. | `compaction.py:17-22`, `compaction.py:185-192` |

---

## 5. Unverified suspicions

Stated as suspicions because I could not point at code or execute a check; each
names what would confirm or kill it.

1. **`mcp.py` may be too deep in the wrong place.** 704 lines with 17 top-level
   names and no `__all__`. I suspect the flatten layer (`mcp.py:113-168`) and the
   transports (`mcp.py:176-510`) want to be separate modules, but I did not
   measure whether any caller imports both. Confirm: `grep -rn 'from kislap.core.mcp import' tests/`.
2. **`AgentLoop` has no cancellation path.** `max_model_calls` (`loop.py:42`) caps
   the loop, but a single `self.model(messages)` call (`loop.py:141`) is
   uninterruptible. For a serve layer (P6) that is a stuck request. I did not
   find a timeout anywhere in `core/`. Confirm: `grep -rn 'timeout\|signal' kislap/core/`.
3. **`Orchestrator.run` is sequential.** `subagents.py:247-250` runs every spec in
   order with no concurrency, so N subagents cost N× latency on a phone. This may
   be deliberate. Confirm against the delegation contract in §5.7
   (`MASTER_LOOP.md:515-527`).
4. **`Verifier` has no negative-check escape hatch for code.** A claim that cites a
   *failing* check is flagged (`verify.py:232-236`), but a claim citing a check
   that never ran is also flagged (`verify.py:226-230`) — I could not tell from
   the code which one P8's bench will produce more of, and whether either is a
   false-positive machine at Filipino sentence boundaries. Needs a bench run.
5. **`langpolicy`'s `MIX_THRESHOLD = 2` is untuned.** `langpolicy.py:96` is a
   hand-set constant with no evidence behind it. A Filipino sentence containing
   two English loanwords is flagged as Taglish. I did not measure the rate.
   Confirm with the P8 Taglish-output check.
6. **`MemoryStore._rewrite` is not atomic** (`memory.py:216-222` — plain
   `open(path, "w")`), unlike every sibling. I suspect this is a real durability
   hole (a crash mid-`remove` truncates the whole store) but I did not test it,
   and it may be acceptable because `remove` is rare. Confirm: kill -9 during a
   `remove` on a large store.
7. **`core/__init__.py`'s staleness may be deliberate** (keeping the package light
   for the phone). If so, D12 is a documentation fix, not an API fix. Confirm
   against the intent recorded in `AGENTS.md:24-33`.
8. **`bench/run.py` never calls `pretrain.train()`** — the kernel-execution track
   (`04-kernel-execution.md`) owns this; I flag it only because it means the
   config-loading path at `bench/run.py:111-116` has never executed against a
   real checkpoint, which raises D9 from "duplication" to "untested duplication".

---

## 6. Refactor priority

Ordered by (design leverage) ÷ (blast radius). Each step is independently green
and independently revertible.

| # | Move | Fixes | Blast radius |
|---|---|---|---|
| 1 | Add `core/gates.py` and make `AgentLoop` consume a gate list (D2) | D2, D3 | `loop.py` + its tests; no behaviour change |
| 2 | Add `core/runtime.py` composing loop + compaction + RAG + memory + subagents + gates (D1) | D1, D13, D14, Q5 | new file + `core/__init__.py`; nothing existing changes |
| 3 | One dialect: `tool_call_block` + `assert_dialect_matches_specials`; drop the 4th copy (D4) | D4 | `tools.py`, `subagents.py`, `bakeoff.py` |
| 4 | `KislapConfig.from_json / with_overrides / for_vocab` (D9) | D9, D10 | `config.py`, `pretrain.py`, 3 kernels, 1 script |
| 5 | `core/claims.py` — one hedge/absolute vocabulary (D5) | D5 | `verify.py`, `compaction.py` |
| 6 | `core/atomicio.py` — one atomic writer (D7) | D7 | `compaction.py`, `vault.py`, `jobs.py`, `pretrain.py` |
| 7 | `core/prose.py` — one sentence splitter (D8) | D8 | `verify.py`, `langpolicy.py` |
| 8 | `modes.py` owns `CHARS_PER_TOKEN`, `estimate_tokens`, `ModelFn` (D6) | D6, D18 | `modes.py`, `subagents.py`, `selfcorrect.py`, `loop.py` |
| 9 | Fix `core/__init__.py` to export the package it contains (D12) | D12 | one file |
| 10 | Cross-module contract tests (D11): RAG↔Verifier handles, ArtifactStore↔Verifier artifacts, Compactor↔Loop | D11 | new test file only |
| 11 | Correct the four design-intent drifts (D15, D16, D17, and the phase table in §2) | D15–D17 | docs only |

Steps 1–3 are the ones that decide whether P5, P6 and P7 are cheap or expensive.
Steps 4–8 are mechanical. Steps 9–11 are free.