# Context Compaction Specification

**Status:** SPEC mode — design only, no implementation implied  
**Date:** 2026-09-24  
**Scope:** `alexd` inference requests (agent, planner, retry, synthesis)

## Source tasks

This specification consolidates the following Continuity tasks:

- `24a0f851-ed21-4a16-8c73-78cb7df0f459` — *Gestion de la taille du contexte LLM dans alexd*
- `02f8cf87-2dcc-4ba1-945c-9ce29eda9ac0` — *Hard check et compaction structurée du contexte*
- `600579de-41b6-407a-8a81-f14110d66e7c` — *Model catalog with context windows and conversation compaction*
- `7c8d7168-1870-4ec3-8643-4e71e87e28db` — completed hard-check task
- `e2aba428-92f8-4388-acb0-d9b706af924a` — completed oldest-first truncation task

The two completed child tasks are treated as requirements to verify, not as
evidence that every runtime path is already safe.

## Problem statement

The configured `num_ctx` is not a guarantee that the serialized prompt fits in
that window. Observed prompts exceeded the effective window (including values
above 8k and up to roughly 12k tokens), causing slow or rejected inferences.
Reducing `num_ctx` without rebuilding the prompt is unsafe: the transport could
silently truncate the request or fail after an expensive placement attempt.

## Goals

1. No LLM request is sent with a serialized prompt larger than its effective
   `num_ctx`.
2. Compaction is deterministic, structured, independent of Ollama transport,
   and directly unit-testable.
3. Compaction preserves the information needed to continue the current task:
   system constraints, the active user objective, active invariants, recent
   tool calls/results, and the most recent conversation messages.
4. Every compaction, truncation, refusal, and overflow is observable.
5. The mechanism can be invoked before retrying a rejected inference with a
   smaller context window.

## Non-goals

- Do not summarize content with an additional LLM call in the safety path.
- Do not silently drop the latest user request or the latest tool result.
- Do not solve model placement, VRAM sizing, or endpoint selection here.
- Do not change `num_ctx` merely because the prompt is short.

## Terminology and budget

- `requested_num_ctx`: context requested by the caller.
- `effective_num_ctx`: model/catalog/endpoint limit actually accepted by the
  pool.
- `prompt_tokens`: tokens in the serialized messages sent to Ollama.
- `output_budget`: reserved `num_predict` tokens.
- `safety_margin`: configurable reserved headroom for tokenizer variance and
  protocol framing.
- `input_budget = effective_num_ctx - output_budget - safety_margin`.

The hard-check compares the tokenizer's count of the exact serialized request
against `input_budget`. Character or byte length is not an acceptable proxy.
If the exact production tokenizer is unavailable, the request must fail closed
and emit a structured error rather than being sent unchecked.

## Required pipeline

Every inference path — agent, planner, retry, verification, and synthesis —
must execute this pipeline immediately before the HTTP call:

1. Resolve model, endpoint, `effective_num_ctx`, `num_predict`, policy version,
   and safety margin.
2. Build the structured message representation.
3. Count the exact serialized prompt.
4. If it fits, send it unchanged.
5. If it does not fit, compact deterministically.
6. Count again. If it still does not fit, remove only eligible oldest history
   segments and count again.
7. If the protected minimum still does not fit, do not send the request;
   return a typed `ContextBudgetExceeded` error with structured diagnostics.

There must be no code path that changes `num_ctx` after step 3 while reusing the
old serialized prompt.

## Structured message classes

Messages are classified before compaction:

1. **System constraints** — always retained; may only be shortened by a
   separately versioned, deterministic template reduction.
2. **Active user objective** — always retained in full.
3. **Active task invariants** — working directory, requested files, acceptance
   checks, safety constraints, and current agent/tool permissions; always kept.
4. **Recent tool calls and results** — retain the latest relevant calls and all
   results needed to interpret the current objective.
5. **Recent conversation messages** — retain newest first.
6. **Old history** — first eligible content for removal.

The default policy removes complete old message groups, never arbitrary bytes or
partial UTF-8 text. Tool calls and their matching results are removed together
unless the result is explicitly marked as an active invariant.

## Structured context envelope

The compactor must operate on a structured context envelope rather than on an
already-concatenated string of messages. The envelope is divided into logical
sections:

```text
Context
├── runtime
│   ├── conversation_id, agent_name
│   ├── model, endpoint
│   ├── requested_num_ctx, effective_num_ctx, num_predict
│   └── policy_version
├── system
│   ├── base_agent_prompt, agent_role
│   ├── safety_constraints
│   └── output_protocol
├── workspace
│   ├── cwd
│   ├── AGENT.md
│   └── repository_metadata
├── capabilities
│   ├── tools, tool_schemas, enabled_tools
│   ├── skills_catalog, loaded_skills
│   └── agent_permissions
├── task
│   ├── current_user_objective
│   ├── acceptance_criteria, target_files
│   ├── invariants
│   └── completion_state
├── conversation
│   ├── recent_messages, older_messages
│   ├── agent_outputs
│   ├── tool_calls, tool_results
│   └── previous_summary
└── compaction
    ├── policy_version
    ├── tokens_before, tokens_after
    └── removed_messages, removed_tokens
```

Runtime metadata is available to alexd for routing and instrumentation. Only
the fields useful to the agent need to be rendered into the model prompt. The
agent must receive at least its role, active tools and permissions, loaded
skills, `AGENT.md` constraints, current `cwd`, user objective, acceptance
criteria, and relevant recent tool results.

### Context retention classes

Each envelope field has an explicit retention class:

1. **Protected:** system prompt, agent role, safety constraints, current user
   objective, `cwd`, active permissions, active tool definitions, acceptance
   criteria, and task invariants.
2. **Retained when relevant:** loaded skills, `AGENT.md`, repository metadata,
   recent tool calls and results, and the latest agent outputs.
3. **Summarizable:** older conversation messages and old tool results that are
   not referenced by an active invariant.
4. **Discardable:** stale history and redundant observations with no bearing on
   the current objective.

The compactor must never remove a protected field, the latest user objective,
or a tool result marked as required for validation. Skills are split between a
small catalog (names and summaries) and loaded skill bodies; only loaded skill
bodies consume their full token budget.

The envelope and retention decisions must be serializable for diagnostics and
covered by unit tests independently of the Ollama transport.

## Deterministic compaction algorithm

The compactor receives a message list, token budget, protected-message policy,
and policy version, and returns a new message list plus a decision record.

```text
compact(messages, input_budget, policy):
    classify messages and identify protected entries
    count exact serialized prompt
    while count > input_budget:
        remove the oldest eligible complete message group
        preserve protected entries and the latest user objective
        recount exact serialized prompt
    if count > input_budget:
        return ContextBudgetExceeded(decision, protected_tokens, budget)
    return CompactedMessages(messages, decision)
```

The algorithm must be stable: identical input, tokenizer, budget, and policy
version produce identical output. “Truncate the beginning” means removing old
eligible groups, never truncating the end of the conversation.

## Smaller-context retry

When the inference pool rejects a combination or all candidates at the current
window are shadow-banned, the caller may retry with the next configured smaller
context window (for example 16k → 8k → 4k → 2k):

1. select a smaller supported window;
2. run compaction against that window and its output budget;
3. perform the hard-check again;
4. send only the rebuilt prompt;
5. record the reason and selected window.

If no supported window can contain the protected minimum, fail immediately with
an actionable error. Never wait for a long cooldown while holding an unchanged
oversized prompt.

## Structured compaction summary

Compaction must produce a versioned, structured summary rather than an
unconstrained paragraph. The summary is part of the context envelope and must
be independently inspectable:

```text
CompactionSummary
├── objective                 # current user objective, verbatim when possible
├── acceptance_criteria       # checks that still define success
├── constraints               # safety, permissions, agent and repository rules
├── cwd                       # current working directory
├── files
│   ├── inspected             # path, purpose, optional digest
│   ├── modified              # path, change summary, optional digest
│   └── required              # expected artifacts not yet verified
├── decisions                 # decision, rationale, and source turn
├── tool_state                # successful/failed operations and relevant outputs
├── errors                    # unresolved errors and recovery attempts
├── open_questions            # issues that still need an answer
├── completed_steps           # verified completed work
├── next_action               # one concrete recommended next step
└── provenance                # policy version, source message range, timestamp
```

Protected fields (`objective`, `acceptance_criteria`, `constraints`, `cwd`,
`required`, and unresolved `errors`) must be retained verbatim or with a
machine-checkable representation. Every other field may be summarized, but the
summary must preserve enough provenance to locate the source messages when they
are still available. The summary schema is versioned and covered by fixture
tests so that a policy change cannot silently alter its meaning.

## Tool-output cleanup

Tool results are classified independently from conversation messages. Before
compaction, the cleanup policy must:

1. preserve the latest result required to validate the current task;
2. preserve errors, exit codes, paths, digests, and concise status lines;
3. replace large re-fetchable outputs (file dumps, logs, directory listings)
   with a typed reference containing path/query, line range, digest, byte count,
   and a short excerpt;
4. remove duplicate reads and repeated identical command output;
5. keep paired tool-call/result records structurally valid.

The cleanup operation must be deterministic and must never claim that a result
was observed when it was only inferred. A subsequent agent may re-fetch a
referenced result, but the reference itself remains visible in the summary.
Instrument removed bytes/tokens, removed result count, duplicate count, and
re-fetch count separately from ordinary message compaction.

## External memory and task ledger

The conversation context is not the system of record for a long-running task.
Alex must maintain a durable task ledger outside the prompt, associated with the
conversation and workspace. The ledger contains the structured summary above,
active invariants, artifact paths and digests, decisions, unresolved errors,
and the next action. Writes are versioned and atomic.

The ledger is updated after a verified tool result, task-state transition,
compaction, or explicit user correction. A new or compacted context loads the
ledger first, then retrieves only relevant historical messages and tool
references. The ledger must not contain secrets or silently replace the source
conversation; it is a recovery index with provenance.

Integration tests must cover restart/reload, concurrent updates, stale-version
conflicts, missing artifacts, and recovery when the container is stopped. The
agent must be able to continue from the ledger with an empty transcript except
for the current request.

## Preventive compaction and hysteresis

Compaction must be triggered before the hard limit. The trigger uses the
projected next-turn budget:

```text
if (prompt_tokens + expected_tool_tokens + num_predict + safety_margin)
       >= compact_threshold * effective_num_ctx:
    compact()
```

The initial threshold is 0.80 of `effective_num_ctx`, configurable by policy.
After compaction, do not compact again until usage rises above a separate
`recompact_threshold` (initially 0.90) or a major state transition occurs.
This hysteresis prevents repeated compaction on every turn. A large tool result,
model/window downgrade, retry, or explicit context reset may trigger an earlier
compaction.

Metrics and events must distinguish preventive from emergency compactions:
`trigger=threshold|tool_output|window_change|retry|manual|overflow`. Alerts
must fire when emergency (`overflow`) compactions occur, even if the request
eventually succeeds.

## API design (proposed)

The implementation should expose a transport-independent component equivalent
to:

```rust
struct ContextBudget {
    effective_num_ctx: u32,
    num_predict: u32,
    safety_margin: u32,
}

struct CompactionDecision {
    policy_version: String,
    before_tokens: u32,
    after_tokens: u32,
    removed_messages: u32,
    removed_tokens: u32,
    protected_tokens: u32,
    truncated: bool,
    reason: String,
}

fn prepare_request(
    messages: &[Message],
    budget: ContextBudget,
    policy: &CompactionPolicy,
) -> Result<PreparedMessages, ContextBudgetExceeded>;
```

The transport layer may only accept `PreparedMessages`; it must not accept an
unvalidated raw message list.

## Observability

Prometheus metrics must include `model`, `agent`, `endpoint`, and
`policy_version` labels where applicable:

- `alex_llm_context_tokens_before`
- `alex_llm_context_tokens_after`
- `alex_llm_context_window_tokens`
- `alex_llm_context_compaction_total`
- `alex_llm_context_compaction_failed_total`
- `alex_llm_context_truncation_total`
- `alex_llm_context_overflow_total`
- `alex_llm_context_compaction_duration_seconds`
- `alex_llm_context_removed_messages`

Emit structured WARN logs on every initial overflow and every refusal, including
conversation/agent, model, endpoint, requested/effective window, output budget,
before/after tokens, removed messages, policy version, and reason.

Emit SSE conversation events:

- `context_compaction_started`
- `context_compaction_completed`
- `context_compaction_failed`
- `context_overflow_refused`

## Tests

### Unit tests

- exact-fit, one-token-over, zero-budget, and UTF-8 boundaries;
- preservation of system constraints and latest user objective;
- preservation/removal of paired tool calls and results;
- active invariants and working directory retention;
- deterministic output and policy-version changes;
- refusal when protected content alone exceeds the budget;
- smaller-window retry rebuilds the prompt rather than reusing serialization.

### Integration tests

- agent, planner, retry, verification, and synthesis paths;
- long conversations with repeated reads and tool output;
- assertion that the HTTP request body never exceeds the effective window;
- shadow-banned 8k/16k combination falling back to a working 4k/2k window;
- all smaller windows unavailable, producing a fast typed failure;
- SSE event ordering and metric increments;
- UTF-8, malformed tool output, cancellation, and concurrent requests.

## Acceptance criteria

- 100% of production inference paths pass the hard-check.
- Zero requests are sent above the effective input budget.
- Zero silent truncations.
- 99% of calls use at most 80% of the effective window.
- p95 compaction latency < 500 ms; alert threshold > 1 s.
- Every refusal has a WARN log, metrics, and an SSE event.
- A moulinette comparison demonstrates reduced timeout rate without increasing
  incorrect artifact or context-continuity results.

## Implementation record — 2026-09-26

> Notes, not specification. Written by Claude while implementing, as dated
> statements of what the code does and what was measured. It records; it does
> not decide. Where it disagrees with the sections above, the sections above
> are the design and this is the state of the build.

Compaction runs when the pool refuses a window and names a smaller one
(`ContextTierUnavailable`), not on a threshold of its own. Four passes, each
giving up what the one before it kept, and each reached only when the previous
one leaves the request over the offered rung.

| # | Gives up | Measured worth |
|---|---|---|
| 1 | Whole assistant turns, oldest first | variable |
| 2 | The objective | up to ~4000 tokens |
| 3 | Unused tools, and the guidance blocks of the system prompt | ~2200 tokens |
| 4 | Reply reserve, 1024 → 512 | 512 tokens |

**Pass 1 — turns.** The unit of removal is an assistant turn and everything it
produced, never a single message: an assistant announcing `write_file` and the
tool result reporting the write are one fact in two rows, and dropping the
result alone reads as a tool that never answered, so the model calls it again.
The newest turn is never dropped. The system prompt is in no pass.

**Pass 2 — the objective.** `HeadPolicy::Compactable`. Reached from both ways
pass 1 comes up short: an objective already over the rung, and one still over
once everything else has gone. A request of 12521 tokens had nothing removable
at all under pass 1 alone.

**Pass 3 — capability.** Sheds tools this turn has not called, keeping
`finish_task` always, and cuts `## Project Guidelines` and the skills
paragraph. Advice goes; persona and tool inventory stay. The distinction is
whether losing it makes an agent worse or makes it a different agent.

**Pass 4 — reply reserve.** 1024 of a 4096 rung is a quarter of the window held
for an answer that is a hundred tokens on a tool call. 512 is where the pool's
own `num_predict` reduction stops. Below it is the protected floor combination,
which exists to be protected and not aimed at. Required opening
`LlmProvider::chat_with_tools` to take `max_tokens`.

### What leaves comes back

Each removed span is summarised in one pass sized against a fixed small rung,
and the note is placed after the head. Without it compaction feeds the failure
it was called in to fix: the contexts that outgrow their window are the same
ones repeating tool calls, median 7 against 0 elsewhere.

The summariser elides bulky argument values before reading them — a
`write_file` body is on disk and the prompt already says to omit what left its
result in a file. One fixture went from 4828 characters over two passes to 344
over one.

### Measurements

Against 1672 real `prompt_eval_count` values, 2026-09-26:

- No tier ran past 71% of its window; medians 29–41%.
- 937 of 1672 requests would have fitted one rung lower untouched.
- Floor composition after the objective work: tool schemas 2188 tokens, reply
  reserve 1024, guidelines 355, skills paragraph 200, tool inventory 131,
  persona 97.
- Floor before the objective and evidence work: 8216–9785 tokens. After:
  4773–5185.
- A summarising pass costs 4.9–12.0 seconds, uncorrelated with how much it
  removes — GPU contention dominates.
- One evening: 231 refusals, 95 spans summarised, 94 walled by a floor
  exceeding the offered rung. All 94 were offers of 4096.

### Divergences from the spec above

- **Preventive compaction and hysteresis** is not implemented. Compaction is
  reactive. Continuity task `ca44ab8a-0fc6-428a-b84f-89c6b61e1f91` carries the
  design questions, including whether it should act on the stored conversation
  or only on the request.
- **Structured compaction summary** is a `## Work` section of
  `{goal, action, result}` grouped by goal, not the versioned `CompactionSummary`
  object. The goal is the plan step's title, never asked of the model: these
  agents omit `check_command` while it sits in `required`.
- **The external task ledger** exists only as `conversations.task_id` (v73) and
  a `TaskReference` in the envelope. Nothing writes it yet.
- **The `context_compaction_*` SSE events** are one event,
  `context_compacted`, carrying both rungs, both token counts, the messages
  removed and how many summarising inferences paid for it.

### Known gaps

- The plain-chat path (`BackendInstance::chat`) compacts but does not
  summarise: the summariser calls `chat`, so a summary there would recurse into
  the call it is rescuing.
- That path's wiring is untested. `BackendInstance::Ollama` holds a concrete
  `OllamaProvider` rather than a trait object, so the line calling the
  compaction decision cannot be mocked.
- The retry guard has been wrong once per pass added. It asked whether messages
  were removed while passes 3 and 4 fit a request without touching the
  conversation, and refused turns it had just rescued. It now asks whether the
  request changed — messages, tools or reserve.

## Alerts and rollout

Alert on any `context_overflow_total`, `context_compaction_failed_total`, or
`context_overflow_refused` event; on input/window ratio > 0.9 for five minutes;
on p95 compaction > 1 s; and on a 20% increase in compaction rate versus the
baseline.

Roll out behind a feature flag. First run shadow instrumentation without changing
requests, then enable compaction for retries, then for all calls. Keep the
policy version in every metric and log so before/after moulinette runs remain
comparable.
