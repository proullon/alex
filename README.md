# alex

Artificial Life Extension Xeno — **a collection of agents that work together**,
on your own hardware. A centralised Rust daemon (`alexd`) holds the
conversations, decides who speaks, and spreads the inference across whatever
GPUs are on the network; several clients connect to it over HTTP REST on port
8080.

An agent here is a row: a model, a prompt, a set of tools, optionally a
container and a worker to run on. What makes agents useful is not any one of
them but the **configuration** they are put in — and the same daemon serves very
different ones without being rebuilt.

## What a configuration looks like

| Configuration | Participants | What it is for |
|---|---|---|
| **Solo** | one prose agent | A persona to think with: `companion` pushes back, `literary` critiques a draft. No tools, sub-second replies. |
| **Toolbearer** | one container agent | `command` in a Docker container with coding tools, an explicit `finish_task` completion signal, a step budget, artifact checks and a planner fallback. This is the one that writes code. |
| **Daemon-side specialist** | one agent, no container | `archiviste` has only `vault_search` / `vault_read` / `vault_list` and answers from the user's notes, citing note and line. No Docker at all. |
| **Cross-examination** | two or more prose agents | Everyone answers the same message, then answers each other, bounded by a round budget. Two agents on two GPUs think at the same time. |
| **Addressed** | a roster, one recipient | `@literary, ce paragraphe tient debout ?` — that agent answers and the others stay out, even though they are in the room. An agent named but absent is invited. |
| **Delegated** | an orchestrator and a coding agent | A classifier decides whether a message needs execution; if it does, an inner tool loop runs in a container and a synthesis call reports back. |

Each of those is a participant list and a few settings, not a different
programme. The daemon that answers "café ou thé ?" in 300 ms is the one that
clones a repository and opens a pull request.

## Objectives

Alex supports several LLM backends (local Ollama, OpenAI) rather than being tied
to a single provider, and distributes inference across the machines that have
VRAM — a desktop, a laptop, a borrowed GPU — instead of requiring one expensive
card.

The founding goal is a human-model interface over the whole of the user's
infrastructure, physical hosts and services alike.

## Recent agent-loop changes

### 2026-09-26 — First multi-agent solve (milestone)

Two agents coordinated inside one conversation and finished a task neither had
been able to finish alone. In conversation `alex` (id 886), the request was to
handle `Ctrl+h` in `handle_key` in `alex/src/tui.rs`. `rustacean` failed
repeatedly — planner fallbacks, budget exhaustion, and context-tier refusals
(`no endpoint can serve num_ctx=16384 right now`). `alex` (agent 7) then
addressed `command` (agent 1) directly, by name, without being told to:

> @command locate the `handle_key` function definition and its contents within
> `/workspace/alex/alex/src/tui.rs`. Once you have the full block, I will
> provide the snippet to edit to add the check for `Ctrl+h`.

`command` did the lookup with `find_block` and reported back with evidence —
the block at `tui.rs:1083-1086` in the container's own clone, and a clean
`cargo build`. Those line numbers are the container working tree's, not this
repo's, and the snippet was retyped by the model from a `sed` read rather than
extracted by `quote`, so it is a report, not a verified extent.

Still, that is the first time agents split a problem between themselves and
closed it as a group rather than one agent succeeding on its own.

The exchange is also readable as-is. Both agents write markdown unprompted:
`alex` quotes identifiers and paths with inline backticks in its delegation,
and `command` wrapped the located block in a fenced `rust` code block inside
its own `finish_task` summary. Nothing in the daemon formats that — it comes out of
the transcript ready to read.

The raw conversation is exported at `alex-conversation.jsonl` (238 messages,
2026-02-26 → 2026-09-26, one JSON object per line, chronological).

### 2026-09-21 — Recent conversation context for coding agents

Delegated coding loops now receive the last ten user/assistant messages in
addition to their task envelope. A routing-only envelope such as `@pythoner` is
labelled as routing metadata, and the original user request in that recent
window is explicitly identified as the objective. This keeps specialist agents
from treating Alex's mention as an empty task.

### 2026-09-22 — Shorter agent budgets

The default agent budget is now 20 LLM steps and 60 tool calls (previously 40
and 120). Runaway loops should fail with a recorded budget error instead of
consuming the moulinette wall-clock timeout.

### 2026-09-21 — Inference queue metric

The Ollama pool now exports `alex_llm_inference_queue`, the number of inference
requests waiting for a free compatible endpoint slot. The Alex Grafana
dashboard includes a time-series panel for this gauge; a sustained value above
zero means all endpoints that can host the requested model are busy.
The same panel also plots `alex_llm_inference_in_flight`, the number of
inferences currently holding a pool slot. GPU labels use the configured
endpoint name rather than its IP address.

The `alex_llm_num_ctx_tokens` histogram now measures up to 131072 tokens
(instead of 65536), leaving headroom when the context cap is increased.

### 2026-09-21 — Interrupt an in-flight turn

`POST /conversations/:id/agent/stop` now cancels the whole active turn, not
just its Docker container. The cancellation is shared by every participant and
coding-agent loop in that turn: loops stop before starting another iteration,
and an Ollama inference is interrupted as soon as the cancellation signal is
received. This prevents a stopped Moulinette run (or a manually cancelled
conversation) from continuing to consume the GPU in the background.

### 2026-09-21 — Explicit completion for delegated coding tasks

The coding loop no longer treats every prose response as the end of a
delegated task. A model can describe the work it has done while still intending
to perform another step, which caused premature hand-offs and incomplete
artifacts in the moulinette. Coding agents now receive a `finish_task` tool and
must call it with a concise summary and a read-only validation command once the
requested work is complete. The daemon rejects that call when the agent has not
performed a successful action, when a `must_write_target` agent has not written
its declared target, or when the validation fails. Planner steps continue to use
their artifact check as the authoritative completion signal. Prose-only agents
keep their normal reply semantics because their answer is the deliverable.

The explicit tool protocol was chosen over a magic completion string: tool
calls are structured, easier to validate, and cannot be confused with text the
agent is quoting or generating as part of its answer.

### 2026-09-24 — Validation belongs inside the agent loop

Direct coding agents now call `finish_task` with both their summary and a
read-only `check_command`. The daemon validates the command with the same rules
as planner checks, executes it against the final workspace, and accepts
completion only on exit code 0. A failure or timeout is returned to the same
agent loop so it can repair the artifact and try again. Checks have a 120-second
timeout, and their command, output and exit status remain in attempt evidence.

This replaces the old `verify_artifacts` post-processing gate. That gate asked a
second LLM, after the agent had stopped, to invent a shell command from the task
and the agent's summary. It could choose a weak check, never ran when the agent
exhausted its budget first, and treated an unavailable model, an empty command,
an execution error or a depleted verification budget as success. There is no
longer a separate completion-check inference, retry loop or
`ALEXD_SKIP_COMPLETION_CHECK` switch.

Planner checks retain their earlier behavior: the daemon reruns the fixed
`check_command` after mutating tool batches and feeds failures back into the
step. Single-step plans now retain that check when they take the direct-loop
fast path; previously the optimization discarded it.

### 2026-09-21 — Alex routes before solving

The moulinette logs showed Alex sometimes starting an analysis or partial
solution before calling the specialist best suited to the request. Alex's
persona now imposes an explicit order: inspect the participants and their
capabilities, choose the best agent, and mention it immediately with `@name`.
Alex must not begin the work, provide an intermediate analysis, or produce a
partial solution before that routing decision. Existing installations receive
the updated prompt through schema migration v50.

### 2026-09-21 — Delegations preserve the original objective

Alex's routing prompt now requires a delegation to choose one best specialist
and include the original request and its constraints in the same message.
`@agent` mentions are routing metadata, never a replacement for the task. This
prevents coding-agent loops from receiving only a list of mentions after the
conversation context is narrowed. Existing installations receive this prompt
through schema migration v55.

## Components

- **alexd** — daemon server (Rust/Axum), listens on `0.0.0.0:8080`, intended to
  run under systemd. Stores messages in SQLite (`/var/lib/alex/data.db`).
- **alex** — CLI client (Rust/Clap), including an interactive TUI.
- **alexk** (`clients/android/`) — Android app (Kotlin/Jetpack Compose).
- **`clients/nvim/`** — Neovim plugin, talks to the daemon with curl via `jobstart()`.
- **ollama** — Ollama manager library (Rust): Docker lifecycle, endpoint pool,
  context-window arithmetic.
- **agent** — agent manager library (Rust): container lifecycle, exec API,
  metrics, the continuity credential.
- **command-agent** — agent container image (Rust/Docker). Runs shell commands
  and file operations on behalf of the LLM.
- **moulinette** — the regression suite: exercises given to Alex, validated by a
  command run inside the container.
- **benchmarks/** — Python adapters for public benchmarks (IFEval,
  Terminal-Bench through Harbor).
- **alex.yaml** — the palette, in the Tessera
  format. See *Palette* below.

## Palette

Colour is declared once, in `alex.yaml`, and derived for every client. Consumers
reference a **role** — `bg`, `text`, `accent`, `ok`/`warn`/`error`/`info` —
never a colour name, so a scheme can be swapped without touching them.

```sh
tessera palette check alex.yaml   # rules, before anything is derived
make palette                      # css, json, gpl, swatch, xml, kt, rs, d2 -- tessera >= 0.12.5
make palette-check                # fail if a derived file, or Android's copy, drifted
```

Two schemes: `bench`, a lit workbench in an unlit room, which is the default
because a terminal is dark; and `noon`, the same roles on a light ground.

**The per-agent hues are not roles.** They are a tessera *series*: six colours
at one lightness, separated only by hue, so that a round of four participants
reads as four speakers rather than four identical `[assistant]` headers. They
are peers — no agent outranks another — and a member is picked by position, not
by meaning. Each scheme has its own: `voices` for `bench`, and `voices_day` for
`noon`, because the night voices reach 7.2:1 on the dark ground and 2:1 on the
light one. Tessera derives them like everything else: `--ts-series-N` in CSS,
`ts_<scheme>_series_N` in `colors.xml`, `tessera<Scheme>Series()` in Compose,
and `bench::series()` in `tessera.rs`, which the TUI includes as it is.

**Android is a real consumer, not a copy.** Compose wants `primary` /
`onSurface` / `surfaceVariant`, not `accent` / `text`. Tessera emits that
mapping itself as `TesseraColors.kt`, with the package line Android needs passed
by `make palette`; the target copies it into the app's source tree.

It used to be mapped a second time, here, and the two disagreed where it
counted: every on-accent slot went to the scheme's own surface, so the light
scheme put chalk on the orange accent at **2.87:1** — under the 3:1 floor for
UI, let alone 4.5:1 for text. Tessera uses the dark ink in both schemes and
reaches 5.45:1. The arithmetic was never the problem; having two mappings for
one decision was. (Before any of this the app had no `MaterialTheme` wrapper at
all and ran Compose's default purple while everything else used the palette.)

**Status is never colour alone.** The four status roles are stepped about 0.08
apart in lightness rather than chosen as four pleasing hues at one lightness:
under deuteranopia green and red collapse, and lightness is the only channel
left. Even so, `tessera palette check` reports that with no colour vision at all
the closest pair is 0.072 apart — which is not fixable in a palette. Every
status carries a glyph as well as a colour.

## Architecture

All clients communicate with `alexd` over HTTP JSON. The daemon loads the last
10 messages from SQLite before each LLM call to provide conversational context.
The base system prompt is defined in `crates/engine/src/lib.rs`.

```
 Architecture overview (two-layer agent)

 User ──POST /chat──> alexd (orchestrator)
                        │
                        ├── needs_delegation(message)?
                        │         │
                        │    NO   │   YES
                        │    │    │    │
                        │    ▼    │    ▼
                        │  simple │  coding_agent_loop
                        │  chat   │    │
                        │    │    │    ├── LLM + tool set
                        │    │    │    ├── POST /exec ──> agent container
                        │    │    │    ├── <── stdout/stderr/exit_code
                        │    │    │    └── ... (loop until done)
                        │    │    │    │
                        │    │    │    ▼
                        │    │    │  agent result
                        │    │    │    │
                        │    │    │    ▼
                        │    │    │  LLM synthesises response
                        │    │    │    │
                        │    ▼    ▼    ▼
                        └──> save messages, return reply
```

### Two-layer agent architecture

Agent-enabled conversations use a classify-then-route pattern:

1. **Classification** (`needs_delegation`) — a short LLM call answering YES/NO:
   does the user message require code execution?
2. **NO → simple chat** — the orchestrator calls the LLM with the full
   conversation history and system prompt. No tools are exposed.
3. **YES → coding agent** — `coding_agent_loop` runs an inner tool-call loop
   inside a Docker container. Its messages are ephemeral (not stored in the DB).
   The result is returned to the orchestrator, which calls the LLM once more to
   synthesise a user-facing response.

**Key design choice: the orchestrator LLM never sees tool definitions.** Small
models misuse tools when they are available — they will delegate "Hello" to a
coding agent. The classification gate prevents this structurally.

**`do:` override.** A user message starting with `do:` (case-insensitive) skips
step 1 entirely and goes straight to the coding agent. The classifier is a
heuristic and sometimes routes an action to plain chat; this gives a
deterministic escape hatch without rephrasing. The prefix is stripped before the
task reaches the agent — it is routing syntax, not part of the task. A bare
`do:` with nothing after it falls through to normal classification.

Each agent record has an optional `model` field (schema v4). When set, the
coding agent uses that model; otherwise it inherits the conversation's model.

### Per-role LLM configuration

Each role in the pipeline has tuned `think` and `num_predict` parameters to
balance speed, cost and quality. The defaults live in `crates/llm/src/lib.rs`
(`OllamaProvider` impl) and `crates/engine/src/lib.rs` (classifier, planner). The
classifier bypasses the `LlmProvider` trait and calls `OllamaManager::chat()`
directly with explicit options.

| Role | Constant | Model | think | num_predict | Purpose |
|------|----------|-------|-------|-------------|---------|
| Classifier | `CLASSIFIER_MODEL` | `qwen3.5:9b` | false | 32 | YES/NO delegation gate |
| Coding agent | per-agent `model` | `qwen3.5:9b` | false | 728 | Tool calls need room for JSON arguments |
| Chat / synthesis | conversation `model` | `qwen3.5:9b` | model default | 1024 | User-facing responses need quality |

**Thinking is disabled for tool calls.** Qwen3 models default to a thinking mode
where they generate internal reasoning in `<think>` tokens before producing
visible output. For tool-call requests this burns the whole `num_predict` budget
on thinking and produces an empty visible response. In moulinette benchmarks,
89% of empty responses (51/57) were caused by thinking-budget exhaustion, each
wasting ~26s. Plain chat calls keep thinking enabled, since reasoning improves
answer quality there.

```
# Same prompt, same tool call result — thinking just wastes tokens:
think:true   → eval_count=109  (88 thinking + 21 visible)  ~2.6s
think:false  → eval_count=21   (21 visible)                 ~0.5s
```

**A message's model is its author's.** `agents.model`, falling back to
`DEFAULT_MODEL` — not the conversation's. It used to be the conversation's,
overridden by the agent only on the delegated path, so `agents.model` had no
effect at all for a prose agent: measured 2026-09-18, a conversation on
`qwen3:1.7b` with `companion` as its participant, whose `agents.model` is
`qwen3:8b`, answered with `qwen3:1.7b`. A multi-agent conversation where
everyone speaks with one model is not a multi-agent conversation.

**The backend belongs to the speaker too** (`agents.backend`, schema v13).
`agents.model` is meaningless without it — `gpt-4` is an OpenAI name,
`qwen3.5:9b` an Ollama one — and a conversation-level backend forced every
participant onto one provider:

```sh
curl -X POST localhost:8080/agents -H "Authorization: Bearer $TOKEN" \
     -d '{"name":"gpt-4","image":"","model":"gpt-4","backend":"openai"}'
```

`NULL` means ollama, so every agent predating the column is unchanged.
`conversations.backend` and `conversations.model` remain only as the fallback
for an agent that declares neither, which is what keeps existing conversations
working.

`ALEXD_SKIP_SYNTHESIS=1` drops the orchestrator call that summarizes a completed
agent loop. The live value is reported by `GET /status`.

**All Ollama calls have a 100s HTTP timeout** (`crates/llm/src/api.rs`). Any call
exceeding it is stuck or narrating.

### Agent kinds: container agents vs prose agents

An agent row with a **non-empty `image`** is a container agent: work is
delegated to it, it runs the tool loop, and its `system_prompt` is ignored (the
coding loop has its own hardcoded prompt).

An agent row with an **empty `image`** and no explicit tools is a prose agent.
Nothing is delegated to it — `has_agent` is false, so the conversation never
routes into a container that does not exist — and its `system_prompt` becomes
the chat persona.

**A conversation sets context, never identity.** An agent's persona is its own
`system_prompt`, or `SYSTEM_PROMPT` when it has none; a container agent never
supplies one, because agent 1 still carries a stale one from 2026-02 describing
tool use.

`conversations.system_prompt` is **appended** to that, under *Contexte de cette
conversation*. It used to replace it, which was defensible while a conversation
held one agent and is not now: one conversation prompt made every participant
speak with a single voice and erased exactly what distinguishes them. The two
conversations that use the field — `pando`, `tessera` — carry project context
every participant should have; only the identity half was never the
conversation's to set.

Agent rows are runtime state, not code: they live in SQLite and are created
through `POST /agents`. **`alex agent list` is the source of truth**, not this
table. As of 2026-09-19:

| id | name | enabled | tools | model | role |
|----|------|---------|-------|-------|------|
| 1 | command | yes | default | `qwen3.5:9b` | coding agent, runs the tool loop |
| 2 | writer | yes | *(none)* | `qwen3.5:9b` | rédacteur: the one agent allowed to write prose in a human's place |
| 3 | literary | yes | *(none)* | `qwen3.5:9b` | blog critique, French, never writes final text |
| 5 | companion | yes | *(none)* | `qwen3:8b` | opinionated interlocutor, French |
| 6 | archiviste | yes | `vault_search,vault_read,vault_list` | `qwen3.5:9b` | answers from the user's notes, cites note and line |
| 7 | alex | yes | *(none)* | `qwen3.5:9b` | orchestrator, answers when the others pass |
| 8 | continuity | yes | `continuity` | `qwen3.5:4b` | reads the planner, places new tasks, shares them |
| 33 | eclaireur | yes | `web_search,web_fetch,quote` | `qwen3.5:4b` | searches the web through SearXNG, reads one page, cites it; no shell, no container |
| 16 | veilleur | yes | `alexd_api,logs,infra_report,service_status,quote,question` | `qwen3.5:4b` | the state of a service, a unit's journal, and what Alex itself is doing; no container |
| 11 | controleur | no | `logs,service_status,read_file,find_block,quote,finish_task,cd,mkdir` | `qwen3.5:9b` | "what broke": the journal next to the unit's state |
| 12 | analyste | yes | `sql_query,write_file,read_file,quote,question,skill_lookup,skill_load,cd,mkdir` | `qwen3.5:4b` | read-only SQL, with its report written to a file rather than a reply. Enabled by v97, which also rewrote its persona around `sql_query`: v94 had equipped it for SQL while its prompt still described moulinette reports in `analysis/`, work it has neither `git` nor a shell to reach |

**This table is a sample and it drifts.** Rows live in SQLite, so `alex agent
list` is the answer to what exists and what is enabled — several entries above
say `yes` for an agent that has since been turned off. On 2026-10-10 the roster
was 33 configured, 15 enabled: half the names are off, which is why v94 equipped
existing rows rather than adding more.

Les agents de langage `rustacean`, `gopher`, `kotliner` et `pythoner` peuvent
créer et modifier leurs fichiers source avec `write_file`, en plus de leur
outil de build ou d'exécution (`cargo`, `go`, `gradle`, `python3`). Ils n'ont
pas de shell général.
| 9 | coder | same as `command` | `devstral:24b` | the heavy coding agent, for work driven from outside |

There is no `image` column: the container belongs to the conversation.

**`host` was retired in v24.** It was the 1.7B conversational agent, kept for
sub-second replies — ~300-550ms against a coding model's 3-30s. Two limits were
measured and both were inherent to the size rather than to the prompt: it
parroted its own previous turn (given an exact sentence to repeat for
hand-offs, it reused that sentence for an unrelated question), and it invented
facts despite being told not to.

`companion` does the same job one size up and made it redundant. The argument
that kept `host` alive was latency, and the gate measurement of 2026-09-19
undercut it: about 100ms separates 0.6B from 8B on a short prompt, so the small
model was buying far less than it cost in quality. Its messages are still in the
history under `agent4`; nothing was reattributed.

**companion.** `qwen3:8b` is the largest model that holds a sub-second reply:
measured warm, 877ms for 31 tokens against `qwen3.5:9b`'s 2118ms. The budget is
roughly 33 tokens per second, so brevity is a hard constraint in its prompt
rather than a stylistic preference — a long answer breaks the latency that makes
it worth having. Through the daemon: 566ms for a greeting, 948ms for an opinion,
446ms for a hand-off. The size buys real pushback — asked whether Python is the
right language for a local agent it disagreed and proposed Rust — which the 1.7B
never managed.

**It fabricates, and convincingly.** Asked the weather it answered "Il fait
18°C, ciel couvert", despite being told never to invent a fact, date or figure.
The 1.7B's vague "un peu chaud" was self-evidently unreliable; a specific
temperature reads as data. Scaling improved the reasoning and made the
hallucinations more plausible — do not treat it as a source of fact.

The literary agent is deliberately **not** a coding agent: critique and framing
need no tools, and giving it the coding tool set would only invite it to start
editing the blog.

**A UUID never travels through the model.** The task lists it reads print names
only. Measured 2026-09-19 on a fifteen-task list from `qwen3.5:4b`: one UUID
came back malformed — thirteen hex characters in the last group — and one was
invented outright, its head from nowhere and its tail copied off a real
neighbour in the same list. Asked an hour later to close that invented task, the
agent correctly reported it did not exist, which is a confusing way to learn
that the earlier answer had been wrong.

The persona already said *je n'invente jamais un UUID*. It could not help:
copying thirty-six hex characters is transcription, not reasoning, and no
instruction makes a 4B model reliable at it. So the identifier stops passing
through the model at all — `resolve_continuity_id` takes a piece of the name,
and an ambiguous one is refused with the candidates rather than resolved to the
first match. The refusal asks for a longer name, deliberately not for one of the
UUIDs it just listed.

**A question about an agent's tools is not a tool-using task**, and the
classifier is right to say so. Asked "which skills does this container give
you?", `coder` was routed to plain chat — `classification=NO delegate=false` —
where it has no tools at all, and answered, accurately, that it could not load
a skill. Read as a refusal that looks like a model ignoring its instructions;
it was the truth, and the tools had been withheld one layer up.

`do:` is the escape hatch for exactly this. With it the same agent calls
`skill_lookup` and `skill_load`. Exercise 54 carries the prefix for that reason
and says so; exercise 50 does not need it, because its task is an action.

**`coder` is `command` one size up**, and the row says so literally: v34 copied
`command`'s prompt and tool set rather than re-deriving them, so the two differ
only in their model. They diverge from there — two rows, two prompts, and
editing one does not touch the other, which is the point of having both.

`devstral:24b` because iteration count beats throughput for a coding agent.
Measured 2026-08-25: devstral is *slower per token* than `qwen3-coder:30b`
(8.1 against 14.3 tok/s) and finishes far sooner, needing five to ten times
fewer agent-loop iterations. Exercise 27: 57 LLM calls and 47 tool calls for the
coder, 9 and 5 for devstral. Switching turned four timeouts into none and cut a
five-exercise run from 3363s to 1850s.

**It costs the whole card.** 14.3 GB of 16 evicts every chat model while it
runs, and the pool cannot place it elsewhere — the other endpoints are 6 GB and
4 GB. A turn crossing between `coder` and a prose agent pays a full model swap.
That is acceptable for a session dedicated to one repository and wrong for a
conversation someone is also chatting in.

**It exists to be driven from outside.** The intended caller is not a human
typing in the TUI but another agent — Claude Code, working on `pando` — handing
over a task and reading the result:

```sh
curl -X POST localhost:8080/conversations -H "Authorization: Bearer $TOKEN" \
     -d '{"title":"pando","image":"command-agent:latest"}'
curl -X PUT localhost:8080/conversations/<id>/agents -H "Authorization: Bearer $TOKEN" \
     -d '{"agent_ids":[9]}'
curl -X POST localhost:8080/chat -H "Authorization: Bearer $TOKEN" \
     -d '{"conversation_id":<id>,"content":"…","timeout_secs":900}'
```

The image has to be named at creation: it belongs to the conversation, and a
conversation that never runs a tool never creates a container. `pando` lives at
`git@forge.lan:owner/pando.git` and the container carries the SSH key and
`tea`, so the agent clones and opens pull requests as itself.

**`continuity` is the second daemon-only agent**, after `archiviste`. Its whole
tool set is the one tool, so it takes none of the machinery built for the coding
agent: no container, no delegation classifier, no planner gate.

Its mission is to answer *where does this go* before *make this*. A task posted
at the root is lost among the projects, so the persona makes it read the tree
first and offer two plausible parents rather than guess one. It also carries the
rule that reads backwards — **"A blocks B" means A is a child of B**, the
prerequisite goes *under* the thing it holds up — because getting that wrong
builds a tree that plans in the wrong order and reports no error.

It acts as the `alex` account, so what it creates is invisible to the user until
it is shared. The persona tells it to share to the user's login on its own initiative:
a task he cannot see is a task that does not exist for him. An unknown login
comes back as a 404 naming it, which is why the tool passes the API's error
through verbatim rather than reporting a silent no-op as success.

### Agent tools

The default set is nine tools (`DEFAULT_AGENT_TOOLS` in `crates/engine/src/lib.rs`).
Three further tools exist but are granted only explicitly (`EXTRA_TOOL_NAMES`).

| Tool | Runs in | Purpose |
|------|---------|---------|
| `run_command` | container | Execute shell commands |
| `write_file` | container | Create a file with exact content — no shell escaping |
| `edit_file` | container | Line-range edit with SHA256 compare-and-swap |
| `read_file` | container | Read a file with line numbers, windowed |
| `find_block` | container | Locate a block of code without reading the whole file |
| `continuity` | daemon | Create and update tasks in the continuity planner |
| `skill_lookup` | container | Search discovered skills, metadata only |
| `skill_load` | container | Pin a skill's instructions into the system prompt |
| `vault_search` | daemon | Search the allowlisted Obsidian vault |
| `vault_read` | daemon | Read a window of an allowlisted note |
| `vault_list` | daemon | List allowlisted notes |
| `web_search` | daemon | Search the web through the SearXNG instance on the server; titles, URLs, snippets, capped small |
| `web_fetch` | daemon | Read one public page as numbered text, windowed or filtered by `find`; HTML reduced to text, private addresses refused |
| `logs` | daemon | One unit's journal on this host, or one Prometheus instant query; units are whitelisted per host |
| `sql_query` | daemon | One read-only SQL query against a named database; read-only is enforced by PostgreSQL, not by this code |
| `alexd_api` | daemon | Alex's own state: version, live settings, roster, conversations, and the trace of a conversation's turns |
| `ssh_exec` | daemon | One command, chosen **by name** from a per-host whitelist, on another machine. Not a shell: the model supplies no program and no flags |
| `quote` | daemon | Capture output verbatim and place it in the reply. Returns a handle, never the text, so the evidence cannot be retyped or forged. `path` reads a file, `output` writes the capture to one, and the two are easy to swap — see the 2026-10-12 section below |

`write_file` sends file content as a JSON string directly to the container's
filesystem, bypassing the shell entirely. This eliminates the quoting and
escaping errors that occur when writing files through `printf | tee` or
heredocs.

The vault tools are deliberately **not** in the default set: the coding agent
has no business reading the user's notes, and every extra tool worsens small-model
tool selection. They exist to be granted to an agent that is *for* the vault.

#### Daemon-side tools that reach outside the daemon

`web_search`, `logs`, `sql_query` and `ssh_exec` all follow one contract, and it
is the contract rather than the code that bounds them:

- **A file per tool under `/var/lib/alex/`**, re-read on every call, declaring
  what may be reached: the SearXNG URL, the readable units, the named database
  connections, the hosts and their commands. The repository ships each one in
  `config/` with its reasoning in the header.
- **Absent or malformed means the tool refuses and says so**, naming the missing
  file. It never degrades into reaching something else, and the refusal tells
  the agent to report rather than find another way — a model told only "no"
  rephrases, which is the shape of most loop-detector kills.
- **The model names a declaration, never a target.** A connection name, not a
  URL; a unit name, not a `journalctl` line; a command name, not a command
  line. Anything not declared cannot be reached at all.
- **The real guarantee lives outside this code where it can.** `sql_query`
  opens every connection with `default_transaction_read_only=on`, so PostgreSQL
  refuses a write however it is phrased — a keyword blacklist would pass
  `WITH x AS (DELETE … RETURNING *) SELECT * FROM x`. `ssh_exec` expects a
  dedicated unprivileged account on the far side.

`ssh_exec` is the riskiest of the four and the only one whose security boundary
is a config file: the code stops the model passing a command line, but only
`ssh.toml` decides which commands exist. Its key must also live **outside**
`/var/lib/alex/ssh`, because `crates/container/src/docker.rs` copies that whole directory
into every agent container — a key there would be held by every agent with a
shell, and `vet_key_path` refuses such a path on every call.

### Per-agent tool sets

`agents.tools` (schema v10) is a comma-separated list of tool names. What an
agent *can do* is what makes it a kind, more than its prompt or its model.

`agents.enabled` (schema v51) controls whether the agent can be selected or
invoked. Disabled agents remain visible in `GET /agents` and can be re-enabled
without recompiling or recreating them:

```sh
curl -X PATCH localhost:8080/agents/6 -H "Authorization: Bearer $TOKEN" \
     -H 'Content-Type: application/json' -d '{"enabled":false}'
curl -X PATCH localhost:8080/agents/6 -H "Authorization: Bearer $TOKEN" \
     -H 'Content-Type: application/json' -d '{"enabled":true}'
```

Les mêmes opérations sont disponibles depuis le client :

```sh
alex agent disable archiviste
alex agent enable archiviste
```

`alex agent enable NAME --conversation CONVERSATION` conserve le comportement
historique qui ajoute l'agent à une conversation précise.

### Adaptation automatique du mode d'inférence (2026-09-23)

Chaque agent possède un mode de puissance persistant : `extra-fast`, `fast`,
`normal`, `intense` ou `extra-intense`. Il peut être modifié explicitement avec
`alex agent update NAME --power-mode fast` ou via `PATCH /agents/:id`.

Avant chaque inférence Ollama, Alex lit la profondeur de la file GPU. Si elle
est non nulle, il descend temporairement d'un niveau pour cette requête et
émet un événement SSE `InferenceModeChanged`, par exemple :

```text
mode normal -> fast (inference queue depth=1)
```

Le réglage en base n'est pas modifié : l'inférence suivante repart du mode
configuré et peut être à nouveau rétrogradée. Les coefficients appliqués au
budget `num_predict` sont :

| mode | budget relatif |
|---|---:|
| `extra-fast` | 50 % |
| `fast` | 75 % |
| `normal` | 100 % |
| `intense` | 150 % |
| `extra-intense` | 200 % |

Pour OpenAI, le mode règle aussi `reasoning_effort` : `extra-fast` utilise
`low`, `fast` et `normal` utilisent `medium`, et les deux modes intenses
utilisent `high`.

Méthode d'observation : recherche dans le journal `alexd` des lignes
`reducing inference power mode under GPU pressure`, puis comparaison avec les
événements SSE de la conversation. Le 23/09/2026, les rétrogradations ont été
observées pour `alex`, `command`, `rustacean`, `pythoner`, `archiviste` et
`raymond`, avec une file de profondeur 1 à 3. La fonctionnalité réduit donc le
budget d'une requête en attente de GPU sans désactiver ni faire échouer l'agent.

```sh
curl -X PATCH localhost:8080/agents/1 -H "Authorization: Bearer $TOKEN" \
     -d '{"tools":"run_command,write_file,edit_file,read_file"}'   # coding
curl -X PATCH localhost:8080/agents/6 -H "Authorization: Bearer $TOKEN" \
     -d '{"tools":"vault_search,vault_read,vault_list"}'           # archiviste
curl -X PATCH localhost:8080/agents/3 -d '{"tools":""}'   # no tools at all
curl -X PATCH localhost:8080/agents/1 -d '{"tools":"-"}'  # back to the default set
```

Three states, all distinct:

| value | meaning |
|---|---|
| `NULL` | the full default set — what every agent had before v10, so the migration changes no behaviour |
| `""` | no tools; a container agent reduced to plain chat without deleting its image |
| a list | exactly those tools, in that order |

`"-"` on PATCH restores `NULL`. It exists because `""` is already meaningful
here: `"-"` is the clear-to-default sentinel, because `""` already means
"no tools at all".

**Why this matters:** qwen3-coder starts emitting `<function=...>` as text once
the tool count passes roughly five
([ollama#11621](https://github.com/ollama/ollama/issues/11621)), and the default
set is nine. `parse_xml_tool_calls()` recovers those, but not generating them is
better than parsing them.

An unknown name is rejected by `PATCH /agents/:id` with the list of valid names.
The agent loop only warns and skips, which is the right split: a typo arriving
through the API should fail the request that made it, while a row hand-edited in
SQLite should cost one capability rather than the whole agent.

Note that `find_block` is used in **3.5%** of tool calls (devstral) and **6.1%**
(qwen3.5:9b), measured 2026-09-09, with a 100% success rate in both runs.
Dropping a tool from a set is a real trade-off, not free.

### Agents without a container

**The tool list sent to a model is a suggestion; the agent's tool set is the
rule.** A model writes the tool it believes the task needs whether or not it was
offered one — the archiviste, asked to compile a project, called `run_command`
with `tool_count=3 tools=vault_search,vault_read,vault_list` in the same log
line, and the dispatcher ran it because it matched the name globally. It then
created a container from an empty image. Every tool call is now checked against
the agent's own set before execution, and a refusal goes back as a tool result:
the model asked for something it cannot have, which is a thing to be told rather
than a reason to lose the attempt.

**A daemon-only agent is a tool loop and nothing else.** No classifier gate, no
planner, no artifact verification — each of those needs a container, and an
agent whose whole tool set runs in the daemon has none.

The planner has three entrances: the gate's *question*, the blind fallback
after a failure, and the agent handing over at the end of its turn. There used
to be a fourth — a classifier asked up front whether a task "needed a plan",
and routed straight past the agent when it said yes. It went in 0.35.26.

Planning belongs to the planner. The agent's turn has three outcomes: it
answers the questions put to it, it closes its tasks, or it asks a question —
and every one of those reaches the planner through the agent rather than around
it. A separate model predicting, before any work, which branch the turn would
need was a fourth party guessing at a judgement that already had an owner.

It was not deciding anything either. Over the two full moulinette runs of
2026-10-13 and 2026-10-14 it fired twelve times and answered NO twelve times;
the branch it guarded was never taken. And it was unfit to decide: its prompt
carried twenty-two few-shot examples, and they were the moulinette's own
exercises with the answers written in — a classifier holding the benchmark's
answers makes the benchmark measure the classifier.

The refusal lives in `plan_and_execute` itself, which every entrance goes
through — `planning_is_possible()` asks the agent's tool set. A refusal at the
end does not stop the cost at the start, which is what the removed classifier
kept proving: measured on a live archiviste turn on 2026-09-19, **4.8 seconds
asking a model whether the agent wanted a plan it could never run**, to reach a
branch that refuses on the next line. A gate that cannot act on its answer
should not ask the question.



`vault_*` and `continuity` run in the daemon, so an agent whose whole tool set
is daemon-side needs no Docker at all — `archiviste` is exactly that. Two
changes made it possible:

- `has_agent` is now "non-empty image **or** an explicit non-empty `tools`", so
  a tool-bearing agent is delegable without an image. Deliberately keyed on an
  *explicit* list: a NULL `tools` means the full coding set, so testing
  "resolves to any tools" would turn every prose agent into a delegating one.
- The loop skips `ensure_running` and the `MODEL.md` probe when
  `needs_container()` is false — no container create, no per-conversation
  volume.

The architecture previously assumed every agent was a coding agent.

### Context window management

The coding agent accumulates messages (system, user, assistant+tool_calls, tool
results) across iterations. Without compaction these overflow the model's
context window and Ollama silently drops the oldest messages — causing the agent
to lose earlier tool results (SHAs, file contents, command outputs).

`compact_agent_messages()` runs before each LLM call with a two-phase approach:

1. **Truncate tool results** — shrink large outputs while preserving iteration
   structure (assistant→tool pairs).
2. **Summarise overflow** — if still over budget, summarise the oldest
   iterations via a resumer LLM call.

Token estimation (`estimate_messages_tokens`, `estimate_tools_tokens`) accounts
for message content, tool_calls on assistant messages (function name + JSON
arguments), and tool definitions (name + description + JSON schema). Each LLM
call logs `estimated_tokens` against `actual_tokens` (from Ollama's
`prompt_eval_count`) and warns if the estimate undershoots — that means
compaction may fire too late.

The cap lives in `crates/llm/src/lib.rs` and is a **runtime knob**, not a constant:
`coding_agent_max_ctx()` reads an atomic defaulting to
`DEFAULT_CODING_AGENT_MAX_CTX` (32,768), set through `PATCH /config`.

**It is the largest rung, deliberately.** The cap is what `minimal_num_ctx`
falls back to when no rung holds the prompt, so it is a real window that gets
loaded — and at 65,536 it was a fifth window outside the ladder, on no worker's
account. On 2026-09-29 tower held `{qwen3.5:9b, 65536}` at 11.8 GB against its
8 GB of dedicated VRAM, every call on it ran past two minutes, and eighteen
requests queued behind the one worker that had it while another sat idle. The
prompt-fill figures say the room was not wanted either: no call has ever passed
71% of its window, and the medians sit between 18% and 41%.

Both chat paths clamp the model's catalogue window to it. One of them did not:
`LlmProvider::chat`, which the gate, the planner and the synthesis use, took
`context_window(model)` raw — 128,000 for qwen3.5:9b, a window no worker in the
fleet can hold.
`coding_agent_compact_ctx()` returns the same value, so compaction triggers at
75% of whatever the cap currently is — raising the window without raising the
trigger would summarise messages that now fit, and measure the summariser
instead of the window.

65,536 replaced 16,384 once the coding agent moved from devstral:24b (14.3 GB of
a 16 GB card, where a larger KV cache meant OOM) to a 9B model (6.6 GB).
Measured on the RX 7600 XT, 2026-09-13, resident size reported by Ollama:

| num_ctx | VRAM | headroom |
|---|---|---|
| 16384 | 9.1 GB | 6.9 GB |
| 32768 | 9.9 GB | 6.1 GB |
| 65536 | 11.3 GB | 4.7 GB |
| 131072 | 14.4 GB | 1.6 GB, and 2.5 GB spills to CPU |

About 0.8 GB of KV cache per 16k. 65536 leaves 4.7 GB, and 131072 is refused by
arithmetic rather than policy.

**That headroom no longer holds a chat agent.** It was sized for `host`
(1.4 GB), which is what made chat replies sub-second while the coding agent
stayed resident. `host` was retired in v24 and the smallest remaining chat
model is `companion` at 5.2 GB, so at a 65536 cap the two no longer co-reside
and a turn crossing between coding and chat pays a model swap. The same
arithmetic applies to the gate, which now runs `qwen3:8b`: 11.3 + 5.2 is over
16. Lowering the cap to 32768 (9.9 GB) brings it back under.

`minimal_num_ctx` then picks the smallest tier (4K → 8K → 16K → 32K → cap) that
fits the requirement, so the cap is a ceiling and not the window every call
gets.

**It took the message bytes alone until 2026-09-19**, and doubled them — the
doubling standing in, per its own comment, for "the reply and any tool-call
overhead". Doubling the messages does not cover the tools. The eight coding
tools estimate at 2121 tokens and go to the model on every call, so a turn
whose messages were small kept the 4096 tier while needing far more, and Ollama
made room by dropping the oldest messages without saying so.

Measured the day it was found, over six hours of ordinary traffic: **23 of 311
calls had a prompt past 90% of its window**, several within ten tokens of a 4096
ceiling while `num_predict` asked for 1024. That is the sizing, not the model —
`coding_agent_max_ctx` was 65536 throughout.

The rule dates from 2026-02-25, when the loop had two tools and the doubling
was enough. It stopped being enough as the set grew; by our own estimator the
tipping point is 2026-03-06, when `find_block` and `continuity` brought the
definitions to ~1850 tokens. That date is an estimate — our estimator reads
high against Ollama's tokeniser — while the 4086-in-4096 measurements are
Ollama's own count and are not.

The caller now passes the whole requirement: messages, tool definitions, and
the room the reply needs.
That distinction is why `LlmTiming` carries `num_ctx`: the trace records what
was **actually sent**, filled in by `api.rs` from the options it built, because
Ollama does not echo them back. `MIN_CODING_AGENT_MAX_CTX` (4,096) is the floor
— below the first tier the table collapses and every call runs in a window too
small for the tool definitions alone.

### What a reply is allowed to be: `num_predict`

`AGENT_TOOL_NUM_PREDICT_CAP` (1,024) caps what the model may generate in one
tool-calling turn. It is deliberately low, because it is *added to* the window
requirement in the same expression that sizes `num_ctx` — every token reserved
for the reply is a token of KV cache the call has to carry, and on a 24B
already short of VRAM that is the scarce resource. It is a cap, not a target:
a reply that ends after 40 tokens costs the same whatever this says.

**What it costs when it is too small.** A cut reply is not a shorter reply. A
tool call missing its closing brace fails to parse, the turn is rejected with
nothing executed, and the call is paid for anyway — in the logs this reads as
the model declining to act, not as a budget being exceeded. Measured
2026-09-19 on devstral:24b: a `write_file` carrying 67 lines of Rust encodes to
~934 tokens of JSON, which fits 1,024 only if the model emits nothing before
the call, and it habitually emits a sentence first. Three consecutive attempts
at that file reported `tool_calls_executed: 0`.

**Sizing the cap from the tool set was considered and rejected.** Giving
`write_file` a wider cap than `run_command` is right today and unexplainable in
a fortnight: the constant would be correct for a reason nobody remembers, and
the next tool added would silently inherit the wrong one. The failure it causes
— a turn that does nothing and says so vaguely — is exactly the kind nobody
traces back to a dispatch table.

**Truncation is detected and paid for only when it happens.** Ollama sends
`done_reason: "length"` when generation stopped at the cap; `ChatResponse`
deserialises it and `LlmTiming.truncated` carries it out. On truncation the
provider replays that one call at `AGENT_TOOL_NUM_PREDICT_RETRY` (4,096), with
the window recomputed from the wider cap — the two are one budget, and a wider
cap that did not widen the window would buy nothing. The common turn is
unchanged; the long turn pays one extra call instead of failing.

`alex_llm_truncated_total{model,cap}` counts them. The two caps answer
different questions: `cap="1024"` says how often the cheap first attempt is too
small, which is what would justify moving the default; `cap="4096"` counts
retries that were cut as well, the only sign that the wider cap is also wrong
— and those turns still fail.

### `write_file_from_task`: naming an extent instead of retyping it

`write_file` makes the model regenerate the file content token by token, which
is the most expensive thing it can do. The same 2026-09-19 measurement: 67
lines of Rust is ~934 tokens of generation, at 1.7–5 tok/s on devstral:24b —
minutes of GPU spent copying text that was already in the prompt, verbatim. It
is also where the copy goes wrong, because a model that retypes is a model that
can paraphrase.

`write_file_from_task` takes `path`, `start_marker` and `end_marker` instead of
`content`. The daemon cuts the extent out of the task text itself and writes
it. The call is about twenty tokens, the content cannot be mangled in transit,
and the file leaves the `num_predict` budget entirely.

Both markers match whole lines, trimmed, and both are included: a model asked
for the first and last line of the content answers with lines of the content,
not with the lines around it. The start is the first match; the end is the
**last** match at or after it but **before the block starts again**. Cutting at
the first `}` would truncate any source file at its first block; taking the
last one in the whole task overshoots, so the search stops at the next line
identical to the start marker — where a second copy of the block begins.

That bound is not hypothetical. The retry path replays the objective into the
task verbatim, so a task retried twice carries three copies of the content.
Measured 2026-09-20: a 110-line Kotlin file was written as 381 lines and 13356
bytes, the extent having run from the first copy's first line to the last
copy's closing brace. Bounding it also makes the tool idempotent — the same
task replayed writes the same file. A marker that is absent fails loudly and
names itself, because the model cannot see the task the way the daemon holds it
and would otherwise retry on a guess.

Execution delegates to `execute_write_file` once the extent is cut, so sha
handling, scratch-path rules and the container call stay in one place: this is
a different way to *name* content, not a different way to write it.

Schema v41 grants it to every agent whose row already carries `write_file`,
and `AgentTool::CODING` carries it too, so a coding agent created later starts
with both. The rule is the tool set, not a list of names: a list would be right
the day it is written and stale at the next agent added. `write_file` stays
alongside it, because content the task does not quote still has to come from
the model.

That grant is also why the variant had to exist in `AgentTool`. The column is
read through `parse_list`, which drops names it cannot parse — a migration
writing `write_file_from_task` into a vocabulary that does not know it would
have succeeded in SQL and delivered nothing.

### How much of a file read_file hands over

`read_file` returns a file whole only up to `ollama::read_file_max_chars()`, a
fifth of the live context window (`READ_FILE_CTX_DIVISOR`), converted to
characters through the same estimator the rest of the pipeline uses. Past that
it refuses and points at `find_block` or `line_begin`/`line_end`.

| window | budget | limit | previously |
|---|---|---|---|
| 16384 | 3276 tokens | 8736 chars | 2000 |
| 32768 | 6553 tokens | 17474 chars | 2000 |
| 65536 | 13107 tokens | 34952 chars | 2000 |

**It was a hardcoded 2000 characters, and the trace showed what that cost.**
Over the 2026-09-14 three-window sweep, **41% of all `read_file` calls were
refused** (52 of 127); the smallest refused file was 2016 characters and the
median 4124 — respectively 16 and some 2000 characters over a limit worth about
750 tokens, against a window of 16384. The agent then re-read the same 66-line
file up to six times in one exercise and fell back to `run_command cat`, which
its own system prompt forbids in as many words (`NEVER cat/head/tail (use
read_file)`). It was right to disobey: the sanctioned tool would not give it the
file. That accounts for a good part of the ~20% of tool calls that are exact
repeats.

Deriving the limit from the window is the point, not the particular fraction: a
fixed limit goes stale every time the window moves, and this one had — the
window went 16384 → 65536 while the 2000 stayed put.

Note the container-side reader has its **own, separate** cap of 2000 *lines*
(`default_limit()` in `command-agent/src/main.rs`), so `result.content` is
already windowed before alexd measures it. The refusal message says "read N
characters" rather than "total size", because for any file past that line cap
the two are different numbers.

Both call sites — the planner's preload and the agent loop's own `read_file` —
go through `read_file_too_large_message()`.

### Planner fallback

When the coding agent fails (returns an error or an empty result), the
orchestrator invokes `plan_and_execute()` before giving up. This planner
fallback:

1. Calls the LLM with `PLANNER_PROMPT` to decompose the original task into
   numbered steps (one file write, one command, or one edit each).
2. Executes each step sequentially via `coding_agent_loop`.
3. If a step fails, prepends the failure context to the next step so the agent
   can adapt.
4. Returns a combined summary of all step results.

This handles multi-step tasks (e.g. Rust workspaces) where small models burn
their token budget on a single attempt.

#### The write allowlist comes from the declared targets

A plan step states the paths it will write. That list is the allowlist, and
`explicit_task_targets` — which reads the task prose — is only the fallback for
a caller that has no plan.

**It used to be the other way round**, and a real run showed what that costs. A
step declared `targets: ["/workspace/pando/.gitignore"]` and could not write it.
The task text said to add `**/*.rs.bk` to that file, so the glob was scraped as
a path and became the single permitted target; meanwhile `.gitignore` was
disqualified by a rule requiring a filename not to start with a dot. The write
was refused for being off-target while being the target, and the error named
the agent.

Two things follow, both now enforced by `a_glob_in_the_prose_is_not_a_write_permission`:
a token containing `*` or `?` is a pattern and never a path, and a leading dot
does not disqualify a filename.

#### A step's label says what verified it

`checked:` means the step declared a `check` and reached the success arm — the
failing paths return `CHECK_BUDGET_EXHAUSTED` or `Err` before it.
`unverified:` means there was no check, so nothing observed the outcome.

Neither says `done`, and that word is what had to go. `Ok(r)` from the agent
loop means the model stopped calling tools, which it does just as readily after
failing as after succeeding. Observed on a real run, recorded as an
accomplished step:

> The repository is clean and on the main branch. I will now create and switch
> to the `chore/gitignore` branch, then proceed to create or modify the
> `.gitignore` file as needed.

A narration in the future tense, marked done. `plan_and_execute` labels every
step `unverified` flatly, because it runs them all through the unchecked loop
and never has an oracle at all.

#### Tool error feedback

To protect planner steps from clobbering each other, the coding agent tools
return rich error context:

- **write_file** rejects files that already exist and returns the current
  content, forcing the agent to use `edit_file` instead. This prevents a later
  planner step from overwriting work done by an earlier step (e.g. step 6
  overwriting `lib.rs` and deleting functions written in step 3).
- **edit_file** uses line-range addressing with SHA256 compare-and-swap instead
  of string matching. The LLM specifies `start_line`, `end_line`, `new_content`
  and `if_sha` (from `read_file`). On SHA mismatch (file changed since the last
  read), the tool returns the current file content with line numbers and the new
  SHA for immediate retry. This eliminated the old string-matching failure modes
  (not_found, AMBIGUOUS_MATCH) that caused 33% failure rates with small models.

Line-range operations: replace (`start_line=5, end_line=10`), insert before line
5 (`start_line=5, end_line=4`), delete (`new_content=""`), append at EOF
(`start_line=N+1, end_line=N`). The old `append_file` tool was removed —
edit_file's append mode replaces it.

### Check retry limits

A failing artifact check is fed back to the agent so it can fix the problem,
bounded by two separate limits in `coding_agent_loop_with_check`:

- `MAX_CHECK_FAILURES` (16) — total failures for the step, however varied.
- `MAX_IDENTICAL_CHECK_FAILURES` (2) — consecutive failures with the *same* exit
  code and the *same* output, tracked by `CheckFailureStreak`.

The second exists because the first is far too loose for a stalled agent. Once
check commands became well-formed, honest failures started driving long retry
loops: run 15h56 sent exercises 27 and 28 to the 730s wall, and exercise 38
re-ran one failing command eight times. A check that fails twice identically has
said everything it can — whatever the agent changed in between did not move it.

Failures whose output *differs* keep the full 16-failure allowance, because
changing output means the agent is making progress (`3 errors` → `2 errors` →
`1 error` is not a stall). Hitting either limit escalates the same way, via
`CHECK_BUDGET_EXHAUSTED`.

### XML tool-call recovery

Some models emit tool calls as literal text in the message body instead of as
structured calls. qwen3-coder does this once the tool count passes roughly five
([ollama#11621](https://github.com/ollama/ollama/issues/11621),
[goose#6883](https://github.com/block/goose/issues/6883)), and Ollama's own
parser drops them intermittently even when they are well-formed
([ollama#17276](https://github.com/ollama/ollama/issues/17276)). The default
tool set is nine, so it is over that line.

`parse_xml_tool_calls()` recovers them. Both agent loops run it on any
`LlmResponse::Text` before the acted-or-fail nudge, converting

```text
<function=write_file>
<parameter=path>
/workspace/fib.py
</parameter>
</function>
```

into a real `ToolCall`. Details that matter:

- Values keep their interior whitespace; only the emitter's single wrapping
  newline is stripped, because `content` is usually file content.
- Arguments are coerced using the **tool's own JSON schema** (`coerce_xml_arg`).
  Without this, `edit_file`'s `start_line` would arrive as the string `"5"`,
  `as_u64()` would return `None`, and the edit would silently land on line 0.
  Only params declared `integer`/`number`/`boolean` are converted, so file
  content of `"42"` stays a string.
- Prose returns `None`, so the acted-or-fail nudge still fires when the model
  genuinely narrated instead of acting.

This is a strict recovery layer: it changes nothing when the model behaves.

### Two directories: /workspace and /alex

The agent container has two distinct persistent directories, each backed by its
own per-conversation Docker volume (`crates/container/src/docker.rs`):

- **`/workspace`** (`alex-agent-{id}-data`) — deliverables and cloned repos.
  This is what moulinette validation commands check.
- **`/alex`** (`alex-agent-{id}-scratch`) — the agent's private scratch space
  for intermediate analysis, plans and summaries.

`remove_volume()` deletes both. Keeping scratch out of `/workspace` matters
because scratch must never be mistaken for output, and because the workspace
listing (`find /workspace -maxdepth 3`) fed to the model would otherwise fill up
with the model's own notes.

**`thinker` was removed in v29**, and with it the gate that kept it under
`/alex/`. It was a second LLM call the agent could trigger as a tool: read
these files whole, write prose to a scratch file, hand back only the path. It
existed because `read_file` truncated at 2000 characters — a limit that has
since become a fifth of the live window, 34952 characters at the current cap,
so the problem it solved had largely dissolved underneath it.

What it cost while it lasted is worth keeping on record. Small models passed the
file they wanted to *read* as `output_path`; the tool then overwrote a source
file with generated prose and the agent read its own output back believing it
was source. Observed in exercise 38: the agent cloned the alex repo to
`/workspace/alex`, invented plausible filenames under its `analysis/` directory,
and spent the run consuming its own hallucinated summaries. A tool whose output
path is chosen by the model is a tool that will overwrite something.

Note the near-collision this design has to defend against: `/alex` (scratch)
against `/workspace/alex` (a clone of this very repo). The agent prompts call it
out explicitly.

### 2026-09-28 — Scratch the agent cannot write to

*Not implemented. This records a diagnosis and a design constraint, not a
behaviour of the daemon.*

The coding prompt has always advertised `/alex` as the place for "intermediate
files, analysis, task decomposition". Nothing can decompose a task into it.

Every tool returns its result into the conversation. `continuity children`,
`find_block`, `ls`, `grep`, `run_command` — the output lands in the message
vector, is counted against the window, and is compacted away later. The only
way to get something into `/alex` is `write_file`, which makes the model
retype the content token by token. So the single strategy an agent can express
is *hold everything in context*, and it applies it faithfully.

Exercise `25_continuity_recap` is where this becomes measurable. It asks for a
recap of every task under Alex: 182 direct children on 2026-09-28, a `show` per
child against `max_tool_calls=60`, and a summary that would have to carry 182
UUIDs. It timed out at 730 s with 99 `continuity` calls, 38 LLM calls, zero
file reads and zero edits, the calls repeating identical `children` and `show`
requests. It is impossible by construction, and its difficulty grows with every
task created in the graph.

The strategy that would work is the Unix one: `children` to a file, split the
done ones and the open ones into two files, recap each, combine. Three tool
calls return three receipts; nothing but the receipts crosses the model. That
requires tools to accept an `output` path, which they do not.

**Why this is not a free win.** `thinker`, above, is exactly what an
output-path parameter looks like when the model picks the path: small models
passed the file they wanted to *read* as `output_path`, the tool overwrote a
source file with generated prose, and the agent then consumed its own output
believing it was source. Any `output` parameter inherits that failure mode. The
constraints it implies — refuse anything outside `/alex`, never index the
result as a read in `FilesContext`, return a receipt rather than a head — are
what separate this from reintroducing the same bug under a new name.

`write_file_from_task` (schema v41) is the precedent in the other direction:
writing a file by naming an extent instead of regenerating it, measured at 934
tokens to retype 67 lines the model already had. `output` is the same economy
applied to a tool's result instead of the model's own.

Tracked as continuity `02e625e4-0709-4259-9c5b-39d4f5924714`.

### 2026-10-12 — A result on disk can be cited, and the predicted bug arrived

*Implemented in 0.34.5, daemon and exercises. The section above ends on "that
requires tools to accept an `output` path, which they do not"; they have since.
What was still missing is the other half — a result on disk is only useful if it
can be **cited** — and the failure mode that section predicted for any `output`
parameter, which duly arrived.*

`quote` was in `REDIRECTABLE_TOOLS`, so `output` sent its result through the
generic redirect — and a quote's result is the receipt, `Captured N bytes from
X. Put [[quote:1]] in your reply…`. That sentence was written to the target
path, over whatever was there, and the captured text was never saved at all.
`handle_quote` now writes the body itself and the generic pass skips `quote`;
the receipt gains `The text is also at <path>`, so the model keeps the handle
and knows the file exists. The write is shared with `apply_output_redirect` as
`write_scratch`.

Nothing said a redirected result could be cited later, either.
`output_redirect_prompt` described reading a file back in pieces with
`find_block` and `read_file`, which is not why a turn puts a result on disk:
`quote` with no argument captures only the call immediately before it, so a
result worth citing after doing something else has to be on disk first. That
sentence is now in the paragraph.

And `quote` had no arm in the event-label match, so it fell through to the
`command` argument it does not have. **Every `quote` call ever made was logged
as `tool_call:` — the empty string** — so no exercise could assert that a
citation had happened. `quote_label` is extracted and tested; the label carries
the path, because citing a file is citing an earlier result while citing with
no path can only be the previous call.

**The 2026-09-28 prediction, verbatim.** That section warned that any `output`
parameter inherits `thinker`'s failure mode: *"small models passed the file they
wanted to read as `output_path`, the tool overwrote a source file"*. Both halves
arrived on 2026-10-11.

- Told to leave a passage at `/scratch/rfc.txt`, `eclaireur` passed it as
  `path` — the parameter that *reads* — and cited the file it was supposed to
  create. `path` and `output` point in opposite directions, and a task phrased
  "leave it at X" makes `path` the obvious home for X.
- On exercise 66 a model wrote `run_command "sha256sum … > /scratch/digest.txt"
  output=/scratch/digest.txt`: the shell wrote the digest, the redirect
  overwrote it with the command's own (empty) stdout, and the receipt said
  `Wrote 1 lines (14 bytes)` — which reads as success. **Still open**; the guard
  would be refusing an `output` path that appears in the command string.

The mitigations that section listed — refuse anything outside `/scratch`,
return a receipt rather than a head — were necessary and not sufficient. Two
more were needed, both about telling the caller which way a path points: the
schema now says `path` is a file read FROM and `output` a file written TO, and
the failure says it too. The old message asked for "a readable `path`" from an
agent that had just passed one, which is a refusal that teaches nothing.

**What it opens.** An agent with no file tools can now leave evidence that a
check reads. `eclaireur` holds exactly `web_search`, `web_fetch`, `quote` and no
container, so it could never close a task by observing a workspace — which is
why a chain starting with a search could not start at all. Exercise
`60_eclaireur_proves_its_search` has asserted that deposit since it was written
and **passed for the first time on 2026-10-12**. It had failed the seven
preceding runs — 8, 9 and 10 October — every one of them on `Event log does not
contain "tool_call:web_search"`, so the deposit its own header describes was
never reached, let alone true. Seven identical failures is also how long an
exercise can sit red without anyone reading the reason: its header offered an
infrastructure excuse in advance ("SearXNG must answer"), and that is the one
that got used.

It also makes the Unix strategy the section above describes expressible for
citations and not only for reads: a result to a file, the file quoted where the
evidence belongs, and nothing but a receipt crossing the model.

`66_a_result_is_quoted_from_scratch` is the exercise that measures it, and it
asserts four things together because any three pass without the mechanism: the
result is on disk, the digest is in the reply, the event shows the citation came
from the **file**, and no `write_file` retyped it there. A sha256 rather than a
file, deliberately — a file can be quoted directly with `path`, and the
`/scratch` round trip would not be exercised.

It is also where the difficulty now sits. Across its first four runs the
exercise passed twice; in the attempts that failed, the model read the file back
with `read_file` and retyped the digest instead of citing it. Nothing is broken
when that happens — the answer is even correct — which is precisely why the
event assertion is the one that discriminates, and why retyping is what
`expect_events_absent` exists to catch.

Two tool contracts cost whole turns on the way here, both on conversation 15660.
`question action=answer` took the answer only in `answer` while `ask` takes it in
`text` — the name the model has just seen in the same schema — and `lawrence`
sent `text` seven times running, refused seven times. Both names are accepted
now. The lesson is the smaller one: two names for one thing is a choice no
caller can make correctly from the schema, and a refusal that names the
parameter it wanted without naming the one it got teaches nothing.

### One conversation per article: conversations.path

`conversations.path` (schema v9) binds a conversation to a workspace path, so an
editor reopening a file finds the same conversation instead of starting a new
one. The mapping lives in the daemon rather than the client, so it works from
any machine.

```sh
curl -X POST localhost:8080/conversations -H "Authorization: Bearer $TOKEN" \
     -d '{"title":"Alex","path":"content/fr/posts/2026/alex","agent_id":3}'
curl "localhost:8080/conversations/by-path?path=content/fr/posts/2026/alex" \
     -H "Authorization: Bearer $TOKEN"
```

**What counts as an article:** the Hugo page bundle when there is one, otherwise
the file. Posts since 2025 are bundles (`content/fr/posts/2025/continuity/` with
`index.md` plus images); older ones are single `.md` files. The bundle is
already Hugo's unit, already groups the text with its assets, and survives a
post gaining an illustration halfway through.

The unique index is over non-NULL paths only — SQLite treats NULLs as distinct,
so the many conversations without a path do not collide.

### Direct inference: `POST /infer`

One prompt in, one answer out. **No conversation is created, no history is
loaded, nothing is persisted.**

```sh
curl -X POST localhost:8080/infer -H "Authorization: Bearer $TOKEN" \
     -d '{"prompt":"En trois mots maximum: capitale de la France ?","think":false}'
{"model":"qwen3.5:9b","response":"Paris.","elapsed_ms":3558,
 "prompt_tokens":22,"completion_tokens":3}

alex infer --model qwen3:8b "reformule ceci en une phrase: ..."
```

It exists because the alternative was to borrow a conversation. A caller like
`needle suggest`, wanting one suggestion for one object, had to post into
`Default` — which dragged ten messages of unrelated context into the prompt and
left its own behind. Here the answer depends on the prompt and nothing else,
which is also what makes it reproducible.

It goes through `state.ollama`, so it uses the endpoint pool and its placement
rules like every other call. Ollama only: the point is the local GPUs, and an
OpenAI call needs no pool.

**The model allowlist is a boundary, not a preference.** `/infer` takes a model
name from the caller, and `ensure_model` *pulls* one that is missing — so
without a list a single request makes the daemon download arbitrary weights
from the internet, fill the disk, and then run them. The list bounds what can be
pulled as much as what can be answered with, and a refusal names both the model
and what would have been accepted:

```json
{"error": "model \"deepseek-r1:671b\" is not available for direct inference",
 "allowed": ["qwen3.5:9b", "qwen3:14b", "qwen3:8b", "qwen3:1.7b"]}
```

Deliberately **not** reachable through `PATCH /config`, unlike the numeric
knobs: an agent can curl the daemon from inside its container, and widening this
through the same API an agent can call would defeat it. The operator changes it
with `ALEXD_INFER_MODELS`, which needs a restart and a shell. An empty override
falls back to the default list rather than silently disabling the endpoint.

**Reasoning is off unless asked for**, which is the opposite of the model's own
default. Measured against the deployed daemon on *capitale de la France ?*:

| `think` | elapsed | completion tokens | answer |
|---|---|---|---|
| model default (on) | 33 699 ms | 1024 | `""` |
| `false` | 262 ms | 2 | `Paris` |

Thinking spent the entire output budget and returned **nothing**. It is the same
failure the coding agent hits — 89% of its empty responses were thinking-budget
exhaustion — and it bites harder here, because a single-shot endpoint has no
second turn in which to recover. `{"think": true}` or `alex infer --think` opts
back in.

An empty answer is a 200 as far as HTTP is concerned, so the daemon logs
`empty=true` and warns: otherwise the only trace of a turn that produced nothing
is a token count nobody is reading.

`alex infer` writes only the answer to stdout — the model, timing and token
counts go to stderr, so a script can capture the one without the other — and
exits non-zero on failure: 2 for a refusal, 1 for a daemon-side error.

### Posting without waiting: the conversation runner

`POST /chat` answers synchronously and keeps that contract — moulinette times a
turn by it, the CLI prints its body, the benchmark adapters depend on it.
Interactive clients use `POST /conversations/:id/messages` instead, which stores
the message and returns `202 Accepted` in about **2 ms**:

```sh
curl -X POST localhost:8080/conversations/3/messages -H "Authorization: Bearer $TOKEN" \
     -d '{"content":"et tant qu on y est, regarde les logs"}'
{"message_id":412,"conversation_id":3,"queued":true}
```

`queued: true` means a turn was already running, so this message will be picked
up by that runner's next pass rather than starting a second one. **Nothing
blocks the composer.** A message typed while a model is thinking is durable
immediately and answered when the conversation gets to it.

**One runner per conversation** (`AppState.turns`, a `HashSet` behind a sync
mutex held only across the insert — an async lock here would be a lock held
across an inference). The runner loops: read the unread messages, answer them,
look again. That loop is the whole mechanism — messages that arrived during a
turn are unread when it ends, so nobody has to retry.

**Schema v11** carries two things:

- `messages.agent_id` — who spoke. An id is an agent, `NULL` is the human (and
  every row written before v11, where authorship was never recorded). `0` used
  to mean the conversation's own voice, from before an agent existed for that
  role; v20 rewrote it onto `alex`. Keeping it as an alias would have meant
  every reader of this table has to know that, and counting by author would
  show two rows for one speaker.
- `conversation_cursors(conversation_id, agent_id, last_read_message_id)` — how
  far each agent has read. `agent_id = 0` is the conversation itself; a NULL
  there would be distinct from every other NULL in the primary key, the same
  trap `conversations.path` had to work around. The migration seeds every
  existing conversation as caught up, or every agent would wake to its whole
  history as unread and answer a question from months ago.

**A `tool` row is never unread to anyone.** Tool results and failure dumps are
an agent's internal trace, written with no author, so the author test below
never excluded them and they were unread to *everyone*. With one agent that was
noise in its own context; with several, one agent's `AGENT_FAILED` dump became
every other agent's input and the objective grew with each turn.

**What "unread" means is otherwise decided by the role, not by the author id.** Testing
`agent_id != mine` looks equivalent and is not: an agentless conversation writes
its replies under author 0, the same value its cursor uses, while the human's
messages are NULL — so either the replies come back unread for ever, or a
`COALESCE` swallows the human along with them. The predicate is:

```sql
AND m.role != 'tool'
AND NOT (m.role = 'assistant' AND COALESCE(m.agent_id, 0) = :agent)
```

This is not a hypothetical. The first version answered itself 32 times against a
live daemon before that line was right; `an_agentless_conversation_does_not_read_its_own_replies`
is there so it cannot come back.

**A turn's history is what its agent had read or written** — not everything
below the messages it is answering. `load_history_for_turn` takes the cursor
value from *before* the pass advanced it:

```sql
AND (id <= :read_through OR (role = 'assistant' AND COALESCE(agent_id, 0) = :agent))
```

A plain `id < first_unread` cutoff looks like it does the same job and drops the
agent's own last answer: a reply written during the previous pass has a *higher*
id than a message the user queued mid-inference, so the agent reopens a subject
it has just closed.

**The cursor advances before the turn runs, not after.** The messages stay in
the database and in history either way; what the cursor carries is "still owed
an answer". Clearing it first costs one answer when a turn dies. Clearing it
afterwards would replay the same failing turn for as long as it keeps failing.

Every persisted message is broadcast as a `message` SSE event, the human's own
included, so a client can treat the stream as the single account of what the
conversation contains instead of reconciling an optimistic echo against a reply
arriving by another route. The TUI and the Android app both reload history on
that event rather than merging it.

### The container belongs to the conversation

`conversations.image` (schema v14). One container per conversation, used by
whichever participants need one; `needs_container()` still asks the question of
the agent, from its tool set.

`agents.image` used to carry both the image *and* the role of deciding "this
agent is delegable". The second job had no answer once a conversation could hold
several container agents — the `!` path picked one of them arbitrarily.

Splitting them exposed something the empty image had been hiding: with the image
gone, only `agents.tools` can say whether an agent is a coding one, and `NULL`
there means *the full default set*. Read literally, every prose agent would have
become a coding agent. So the v14 migration makes the distinction explicit — an
agent with no image and no declared tools had none, and now says so with `''`.

**The column itself went in v25.** By then every runtime read of
`agent.image` was preceded by an assignment from `conversations.image`, so the
field was already dead — except in one place: a new conversation copied its
image off the named agent's row. That is how a description of an agent quietly
decided a container. Now a conversation's image is its own, and `None` resolves
to `DEFAULT_CONTAINER_IMAGE` at the moment a tool actually needs one, so a
conversation that never runs a tool never creates a container.

`Agent::image` survives as a runtime field, filled from the conversation so the
loops read one field instead of threading a second through fifteen call sites.
It is `#[serde(skip)]`: a `GET /agents` printing `"image": ""` for every agent
would read as "no container" rather than "not an agent property" — the same
confusion the column caused.

`POST /conversations` takes an `image`, and falls back to the named agent's when
it is absent — the same rule the migration applied, so a client creating a
conversation with `agent_id` and expecting a container still gets one.

### An agent may pass

Before answering, each participant is asked whether it has anything useful to
add — *vu ton rôle et tes outils, dois-tu répondre ?* — and a `non` keeps it out
of the round. Without it every participant answers every message, which is what
made a roster of four exhausting.

The gate runs on `qwen3:8b`, and the size is the point. It fired on `qwen3:0.6b`
first, chosen for latency on the assumption that a yes/no question needs no
capacity. Measured 2026-09-19 on twelve agent/message pairs with known answers —
the archivist asked about notes, the blog critic asked about a paragraph, the
shell agent asked to build, and a bare `Merci !` that nobody should answer:

| model | correct | median |
|---|---|---|
| `qwen3:0.6b` | 3/12 | 97ms |
| `qwen3:1.7b` | 5/12 | 142ms |
| `qwen3:8b` | 12/12 | ~195ms |

The small models fail in one direction: they answer `OUI` to nearly everything,
`Merci !` included. **A gate that never closes is not a cheap gate, it is no
gate** — and that is what the moulinette saw, a round of two where neither
participant was filtered.

The latency argument did not survive either: about 100ms separates 0.6B from 8B,
against the seconds a spurious reply costs. (Those medians were taken while a
moulinette run shared the GPU, so they are an upper bound.) `qwen3:8b` is already
`companion`'s model and stays resident beside the others, so the change costs no
VRAM.

It fires once per participant per round, so four agents pay four calls before
anyone speaks. The gates run **in parallel**, for the same reason the answers
do: asking in turn would pay the sum before anyone spoke, and the gate exists to
make a round cheaper, not to add a serial prologue.

Two ways of not running it, both deliberate. A **lone participant** has nobody
to defer to, so asking can only produce silence. An agent named with **`@`** has
already been told it is wanted — being addressed *is* the answer.

**On any doubt it answers.** A failed or unparseable gate returns yes: a
redundant reply costs one inference, a wrong silence costs the question.

### `alex` is in every conversation

Schema v15 seeds an `alex` agent and seats it in every conversation, existing
and new. It is an ordinary participant — no image, no tools — which is what
makes it removable: a presence that could not be removed would have to be stored
as an absence somewhere, and that is the table it is already in.

**It is held back from the round and answers only if everyone else passed.**
What it responds to is the *absence* of the others, which is not known until
they have decided — so it cannot be in the same wave. That is the hole it exists
to fill: a question that would otherwise get no reply at all. It joins caught
up, so it answers no back catalogue.

See [docs/spec-agent-alex.md](docs/spec-agent-alex.md) for the decisions and
what is still open.

### Agents know who else is in the room

An agent cannot address another without knowing it exists: `@literary` is only
writable by something that has been told there is a `literary`. Every
participant's system prompt therefore carries the others, one line each, with
how to reach them:

```
Autres participants de cette conversation :
- companion: interlocuteur qui donne son avis : conversation brève, aucun outil
- archiviste: agent de RAG sur le vault Obsidian ; cite la note et la ligne

Pour t'adresser à l'un d'eux, écris @son_nom dans ta réponse : lui seul la lira,
et les autres passeront leur tour.
```

The line comes from `agents.summary` (schema v18). **A summary describes in the
third person; it never addresses.** The field was first seeded by truncating
each persona, which made every line a second-person self-address — *Tu es
l'archiviste des notes de l'utilisateur*. Injected into **another** agent's system
prompt that is an instruction to *be* the archiviste, and a roster of four such
lines tells a small model it is four different things. v19 replaced them with
written descriptions, and `POST`/`PATCH /agents` refuses a summary that opens
with *Tu es* or *You are*: the field exists because personas are the wrong
thing to hand round, so accepting one would give it away.

Personas are too long as well as wrong in form — the seven total about 3900
characters and would fill the reader's context before it reached the message.
A summary is one line, and three participants cost roughly 280.

**Two lists: who is in the room, and who can be called in.** The second one is
what makes the invitation machinery reachable. Naming an absent agent is what
seats it, but for a while nothing ever told a speaker that the absent agent
existed — so no agent could invite one it had not been told about, and a lone
participant got no roster at all.

That is how the exercise about `alex` dispatching failed. Asked for something
only the archivist could find, `alex` answered *je ne connais pas cette adresse
IP* without naming anyone — correct behaviour for an agent that had never been
told an archivist exists, and nothing to do with its prompt.

```
Autres participants de cette conversation :
- literary: critique et cadrage des billets de blog ; n'écrit jamais le texte final

Agents absents de cette conversation, que tu peux appeler :
- archiviste: agent de RAG sur le vault Obsidian ; cite la note et la ligne
- command: …

Pour t'adresser à l'un d'eux, écris @son_nom dans ta réponse : lui seul la lira,
et les autres passeront leur tour. Nommer un agent absent le fait rejoindre la
conversation, et il répondra dans le tour en cours.
```

The speaker is left out of both — an agent does not need to be told what it is.
`None` only when there is genuinely nobody else. One line per agent keeps the
whole thing to a few hundred characters even at seven.

### Several agents in one conversation

`conversation_agents` (schema v12) is the participant list. Every agent on it
answers each new message — the human's, and each other's.

```sh
alex agent participants pessimiste optimiste -c duo
alex agent participants -c duo            # nobody: back to plain chat

curl localhost:8080/conversations/2/agents -H "Authorization: Bearer $TOKEN"
curl -X PUT localhost:8080/conversations/2/agents -H "Authorization: Bearer $TOKEN" \
     -d '{"agent_ids":[3,4]}'
```

`conversations.agent_id` stays as the host, and as what every other route still
reads — `agent/start`, `agent/exec`, the `!` shell path. The migration seeds the
list from it, so a one-agent list behaves exactly as that one agent did.

A conversation with no participant list still answers, under author `0`. An
agent added to a running conversation starts **caught up**: its cursor is seeded
at the current head, because an agent invited into a long conversation should
join it, not answer its back catalogue.

**A round is one parallel wave.** Every participant with something unread is
asked the same question about the same snapshot, and they all write afterwards.
Sequential would be the wrong shape twice over: it would let an agent scheduled
second read the first one's reply, so the order of a list would silently decide
who answers whom, and it would leave the second GPU idle. Concurrent, the round
costs the slowest answer rather than the sum.

**`@name` addresses one agent.** A message naming agents is answered by those
agents and nobody else, and an agent named but absent is added to the
conversation first — `POST` returns it in `invited` so a client can say so
rather than leave a new name to appear in the banner unexplained.

```sh
curl -X POST localhost:8080/conversations/2/messages -H "Authorization: Bearer $TOKEN" \
     -d '{"content":"@literary, ce paragraphe tient debout ?"}'
{"message_id":412,"conversation_id":2,"queued":false,"invited":["literary"]}
```

The scope is stored on the message (`metadata.mentions`) and **inherited by the
replies it produces**. Without that inheritance a scoped question broadcasts at
round two: the mentioned agent's answer would be unread to everyone else, and
they would all pile in. Matching is case-insensitive and on whole names, with
trailing punctuation trimmed, so `@literary,` names `literary` while
`@commander` never resolves to `command`.

Measured against a live daemon, on a conversation whose participants were `host`
and `companion` (`host` has since been retired; the measurement stands as taken):

```
participants before  [4, 5]
participants after   [3, 4, 5]        literary invited by the mention

41636  user       humain    [scope]  @literary, un billet doit-il répondre à une question ?
41637  assistant  literary  [scope]  Oui, un billet doit répondre à une question — sans ça…
```

Both participants are in the conversation and did not answer. One reply, and the
turn closed rather than opening a second round.

**An agent naming an agent is a mention too.** Every assistant reply has its
text scanned the same way a human message does, so `@archiviste` written by
`alex` invites the archivist and hands it the turn. Until v0.10.0 only messages
posted by a human went through the parser, which made half of `alex` inert: its
prompt tells it to name the agent that can answer, and naming one did nothing.

The names an agent writes are **unioned** with the mentions its turn arrived
with rather than replacing them, so a scoped exchange stays scoped while still
reaching the newcomer. The author is dropped from its own list — a model opening
with its own name is common, and left in it the reply would look addressed to
the one reader that never reads it.

```
2  assistant  writer  meta={"mentions":[3]}    @alex  Le mot "rhizome" est une métaphore…
3  assistant  alex    meta={"mentions":[3,2]}  C'est pertinent, mais… @writer, qu'en pensez-vous ?
4  assistant  writer  meta={"mentions":[3,2]}  Le terme "rhizome" possède effectivement…
```

Three rounds, and the exchange is between the agents rather than between each
agent and the user.

**`alex` speaks when the others pass — and only then.** It is held out of the
gate and asked afterwards, because what it answers to is the *absence* of the
others, which is not known until they have decided.

The subtlety is that "no other participant spoke" covers two situations and only
one of them is the hole alex exists to fill. An agent does not re-read its own
message, so the round *after* it answers contains no other agent at all — not
because anyone passed, but because nobody had anything unread. Read as "everyone
passed", alex comments on a question that has just been answered. Observed
before the guard: `writer` answered, `alex` said it was staying silent and named
`writer`, and `writer` repeated itself verbatim. Three rounds and 16s to say one
thing once.

So alex takes the round when it has something unread **and** one of three things
is true: it was named, the others were in the round and every one of them
passed, or it is the only participant and has nobody to defer to.

**Agents replying to agents is bounded by `max_agent_rounds`** (default 3),
tunable at runtime like the other knobs:

```sh
curl -X PATCH localhost:8080/config -H "Authorization: Bearer $TOKEN" \
     -d '{"max_agent_rounds":2}'
```

An agent's reply is unread to every other agent, so without the bound the first
user message would open rounds for ever. Zero is refused: a conversation whose
agents never speak is what an empty participant list is for. Measured on two
prose agents at `max_agent_rounds: 2`:

```
round=1 participants=2     both answer the human, 0.4 ms apart
  optimiste   "Oui, c'est une excellente idée !"
  pessimiste  "Peut-être, mais les réparations vont coûter cher."
round=2 participants=2     each answers the other
  optimiste   "Mais tu trouveras des solutions créatives…"
  pessimiste  "La solitude finira par te ronger."
[budget spent, turn closed]
```

**Closing a turn stops at the last agent reply, not at the conversation head.**
When the budget runs out every participant's cursor is advanced to
`last_assistant_message_id`, which ends the cross-talk. Advancing to the head
instead would swallow a message the user posted during the final round; stopping
at the last reply leaves anything said after it unread, and that is what opens
the next turn.

**Clients show two banners**, both driven by the daemon rather than by local
state. The participant list comes from `GET /conversations/:id/agents`; who is
answering right now comes from a `thinking` event:

```json
{"type":"thinking","conversation_id":2,"agents":["command","literary"]}
{"type":"thinking","conversation_id":2,"agents":["literary"]}
{"type":"thinking","conversation_id":2,"agents":[]}
```

It is emitted when the round starts and again as each participant finishes, so
the banner empties out instead of clearing all at once, and an empty list needs
no timeout to be understood. It has to come from the server: with several agents
on one conversation, and other devices posting to it, a local "sending" flag
could neither name them nor be right. The TUI puts the roster above the
conversation and the thinkers below it, both on a permanently reserved row so
the message pane does not jump by a line whenever an agent starts or stops;
Android carries the roster in the title and the thinkers above the composer.

A message landing also refreshes the roster, because an `@mention` may have just
added someone — otherwise a new name appears in the banner with nothing to
explain it.

Each turn runs **as its participant**: `source.agent_id` selects the prompt, the
model and the tool set. That is what makes a round a conversation between
different agents rather than one agent answering several times.

### SSE event broadcasting

Two events describe the conversation itself rather than the progress of a turn:
`message` for every persisted message (the human's included, so a client can
treat the stream as the one account of what the conversation contains) and
`thinking` for the set of agents currently answering.

Both `POST /chat` and `POST /chat/stream` publish live events (classification,
tool calls, planner steps) to a per-conversation broadcast channel. Subscribers
on `GET /conversations/:id/events` receive them regardless of which endpoint the
caller used.

`event_bus()` returns a conversation's channel, creating it on first use;
`release_event_bus()` drops it only when `receiver_count() == 0`. Both `/chat`
and `/chat/stream` go through them, so a turn reuses whatever bus exists rather
than inserting a fresh one and orphaning existing subscribers.

The bus deliberately outlives a turn. It used to be created inside `/chat` and
removed when the turn ended, which meant `GET /conversations/:id/events` on an
idle conversation returned an immediately-closed stream — a client could only
receive anything by subscribing at the exact instant it sent. That is why the
Android app subscribes in the same breath as its POST, and why an editor panel
held open between turns could not work at all.

Subscribing yields an immediate `joined` event naming the conversation's agent
("literary joined the conversation"), falling back to "alex" when the
conversation has none. It is synthesised for that subscriber rather than
broadcast, so it appears exactly once when a panel opens instead of notifying
every existing watcher each time a client reconnects. It also proves the stream
is live — otherwise a panel showing nothing is indistinguishable from one that
never connected.

Releasing only unwatched buses keeps the map bounded: without it there would be
one channel per conversation ever created.

This is the prerequisite for both the editor panel (bidirectional, not
request/response) and proactive agent messages, which need somewhere to go when
no request is in flight.

### Direct shell commands

Start a chat prompt with `!` to run the remaining text directly in the
conversation's agent container, without calling a model. For example, `!ls -la`
lists `/workspace`, and `!cd project && cargo test` runs its tests. Each command
starts in `/workspace`; files persist in the conversation container. The reply
includes stdout, stderr and the exit code, and is saved in conversation history.
Both `/chat` and `/chat/stream` support this syntax. **`!` ensures the
conversation's container rather than requiring one**: it reads
`conversations.image`, falls back to `command-agent:latest`, starts it if it is
not running, and records the image on the conversation so the container is
owned rather than merely present.

It used to resolve the image through the speaking agent and refuse when that
agent had none — so with several participants, whether `!` worked depended on
who happened to be answering. And it refused outright in a conversation with no
container, when running a command in one was the whole request. A bare `!` is
still rejected: there is no command to run.

### Agent task focus and recovery

Delegated work starts with the current objective. A fresh task receives
workspace locations mentioned in recent replies as unverified hints, without
carrying over old requests. Explicit follow-ups (`try again`, `continue`,
`fix it`, `do all`, and similar phrases) retain the previous objective and
recent replies describing its outcome. Unrecognised wording starts a fresh task;
include the objective or an explicit continuation when referring to earlier
work.

Both coding loops keep a separate record of tool results, successful file edits
and automatic verification commands. Recovery uses these recorded facts instead
of an LLM-generated summary. Latest file access and earlier successful access
are retained even when conversational messages are compacted. Recovery includes
the last 12 tool actions and four checks, with output excerpts and omission
counts; shell command side effects are not inferred as file edits.

After eight recognisable inspection calls without a successful file edit, the
agent gets one checkpoint to identify the responsible component, the intended
change and the missing evidence. A prose checkpoint is intermediate, so it
cannot end the turn as a completed task. It consumes the existing inference
budget and does not increase the retry allowance. Read-only tasks can continue
to an evidence-backed answer.

## LLM backends

Each conversation stores a `backend` and a `model`. The chat handler branches on
the backend:

- **ollama** (default) — uses a local Ollama instance. If Ollama is already
  running natively, the daemon connects directly; otherwise it falls back to
  managing a Docker container. Default model: `qwen3.5:9b` (`DEFAULT_MODEL`).
- **openai** — calls the OpenAI API. Requires a key at `/var/lib/alex/key`.

New conversations default to the `ollama` backend. The OpenAI key is optional —
the daemon starts without it and returns an error only if a conversation
actually uses the `openai` backend.

### Distributed Ollama GPU pool

Alex can distribute Ollama inference across several machines instead of
requiring one large, expensive GPU. This makes the system decentralised: a
daemon can combine the GPU capacity of a desktop, a laptop and other trusted
nodes, while agents remain orchestrated from one `alexd` instance. Adding a
worker is incremental and does not require replacing the main machine's GPU.

Workers are listed in the `ALEXD_INFRA` TOML inventory:

```toml
[[ollama_endpoint]]
name = "desktop"
url = "127.0.0.1:11434"
gpu_memory_bytes = 17179869184  # 16 GiB
max_parallel = 1

[[ollama_endpoint]]
name = "laptop"
url = "192.0.2.75:11434"
gpu_memory_bytes = 6442450944   # 6 GiB
max_parallel = 1
```

At runtime, `alexd` maintains an in-memory table for every endpoint. It polls
Ollama's loaded-model state, derives free GPU memory from `size_vram`, and marks
whether inference is running. Requests are queued when all suitable endpoint
slots are busy, then routed to the worker with the most available GPU memory.
`max_parallel` prevents a small GPU from being overwhelmed; set it above one
only when the worker can fit multiple model contexts.

The table is available through the authenticated `GET /ollama/endpoints`. An
idle pool:

```json
[
  {"name":"desktop","url":"http://127.0.0.1:11434","loaded_model":null,"free_gpu_bytes":17179869184,"inference_running":false,"last_error":null},
  {"name":"laptop","url":"http://192.0.2.75:11434","loaded_model":null,"free_gpu_bytes":6442450944,"inference_running":false,"last_error":null}
]
```

While a request is running on the larger GPU, the same table shows its model and
reduced free capacity:

```json
[
  {"name":"desktop","url":"http://127.0.0.1:11434","loaded_model":"qwen3.5:9b","free_gpu_bytes":8533311104,"inference_running":true,"last_error":null},
  {"name":"laptop","url":"http://192.0.2.75:11434","loaded_model":null,"free_gpu_bytes":6442450944,"inference_running":false,"last_error":null}
]
```

#### Placement: what gates, and what only ranks

Two different questions, deliberately kept apart, because one is measured and
the other is estimated.

**The hard limit is the weights.** A model is only ever sent to a worker whose
`max_model_bytes` is at least the size of its weights, as read from `/api/tags`.
That number is a fact: identical on every worker, and independent of whether a
load succeeded. `max_model_bytes` defaults to `gpu_memory_bytes`, so by default
the weights have to fit in VRAM. Raise it where partial CPU/GPU offload is
deliberate — laptop runs a 9.3 GB model on a 6 GB card on purpose, and that
entry is how the intent is stated rather than guessed at by a ratio:

```toml
[[ollama_endpoint]]
name = "laptop"
gpu_memory_bytes = 6442450944
max_model_bytes  = 17179869184   # partial offload, on purpose

[[ollama_endpoint]]
name = "small"
gpu_memory_bytes = 4294967296
# no max_model_bytes: a model whose weights exceed these 4 GB is never sent
# here, even when this is the only idle worker.
```

**The full footprint only ranks.** Weights understate what a model costs: 6.6 GB
of weights is 11.3 GB resident at a 65536 window. So a worker where the whole
thing fits is tried before one where only the weights do — the second will run
the model, spilling to the CPU, rather than be refused.

It ranks instead of gating because the estimate is calibrated on **one model**.
Used as a gate it refused `devstral:24b` on a 16 GB card where it demonstrably
ran at 14.3 GB resident, overestimating by 80% on an architecture with different
attention. Ranking is where a good-but-uncertain estimate belongs; a gate needs
a number you can defend.

The margin is **derived from `coding_agent_max_ctx`**, not fixed, and exposed as
`inference_headroom_ratio` in `GET /config`. Raising the window raises what every
model costs, so the preference follows it; a fixed margin would go stale the way
the hardcoded `read_file` limit did. It is a fraction of the model's own weights
rather than an absolute figure, because the KV cache scales with the model —
charging a 1.7B model what a 9B one costs would say a 4 GB card cannot hold
`qwen3:1.7b`, which it plainly does.

Calibration: qwen3.5:9b on the RX 7600 XT, 6.6 GB of weights at 9.1 / 9.9 / 11.3
/ 14.4 GB resident for 16k / 32k / 64k / 128k. The fit predicts 2-6% above those
measurements. **Architectures differ several-fold in KV per token.**

What the two rules give on a real library, with the workers above:

| model | weights | + margin | accepted | preferred |
|---|---|---|---|---|
| qwen3:1.7b | 1.36 GB | 2.44 GB | desktop, laptop, small | all three |
| qwen3:8b | 5.23 GB | 9.39 GB | desktop, laptop | both |
| qwen3.5:9b | 6.59 GB | 11.85 GB | desktop, laptop | both |
| qwen3:14b | 9.28 GB | 16.67 GB | desktop, laptop | both |
| devstral:24b | 14.33 GB | 25.76 GB | desktop, laptop | none — runs with spill |
| qwen3-coder:30b | 18.56 GB | 33.35 GB | none | — |

**An endpoint that cannot hold the model is never chosen, even when it is the
only one idle**: the pool waits for a capable worker instead. Capacity used to be
only a sort key, so once the larger workers were busy a request fell through to
whatever was free — which is how `qwen3.5:9b` came to be started on a 4 GB card.
Waiting beats an inference that spills nearly all of its weights, and it is far
easier to diagnose.

Beware `free_gpu_bytes` when reading a status by eye: it is
`gpu_memory_bytes − Σ size_vram`, and `size_vram` is what Ollama *managed to
place* on the GPU, not what the model needs. A card that failed to load a model
reports plenty of free VRAM precisely because the model is not there. That is why
placement uses `/api/tags` sizes and never this figure.

When no worker can hold the model the call fails naming the model, its weight and
the workers that refused it, because "nothing is big enough" and "nothing is up"
are different problems. A model the pool has never seen is allowed everywhere:
sizes are learned from `/api/tags` while polling, and refusing an unknown model
would make the first request to a fresh pool fail.

Placement is the pool's, for every agent. See
[docs/ollama-worker.md](docs/ollama-worker.md) for worker installation, GPU
variants, security guidance and routing examples.

### Context tiers, refusals and the floor

A request does not ask for a window of its own size. `minimal_num_ctx` picks
the smallest rung that holds it from `CONTEXT_TIERS` — 4096, 8192, 16384,
32768 — because a window is VRAM whether or not it is filled, and a rung too
high keeps a model resident that another agent needs.

A combination that fails or crawls is taken out of rotation:
`(endpoint, model, num_ctx, num_predict)`, keyed on `num_ctx * num_predict`
so a ban also covers everything heavier on the same endpoint. A slow call
earns `SHADOW_BAN_TIMEOUT`, a day, on the reasoning that repeating a known CPU
spill every few minutes is worse than standing down.

**Slow against its own forecast, not slow in absolute terms.** The 30s and 60s
limits are a floor, and they were the whole test until 2026-09-29. They cannot
tell "this combination does not fit on this GPU" — what the mechanism is for —
from "this call had a lot to do". A 32768-token window with 2048 of output is a
minute of honest work on a card that spills, and it earned a day-long ban on
the *lightest* combination at that window; since a shadow ban covers everything
heavier, the window was gone for the day on both workers. 94 turns died with
`no rung reachable` and the run lost six exercises against its predecessor.

A call must now clear both the floor and `TimingProfile::predict` for that
endpoint — three times it for the day-long ban, twice for the five-minute one.
The forecast was already computed for the prediction metric and only observed.
With no forecast yet, the absolute limits decide alone, as they always did, so
this can only ever ban less than before and never more: the evidence was of
bans firing on legitimate work, and a mechanism that amputates the fleet is
worse than one that is late.

When every endpoint is blocked, the pool gives up `num_predict` first, halving
it to a floor of 512, because that costs nothing. Only when that is exhausted
does it look at the window — and it **refuses rather than shrinking it**.
Lowering `num_ctx` under a prompt built for the larger window truncates it, and
the pool does not own the messages. `ContextTierUnavailable { requested,
largest }` hands the caller a rung that is free and lets it compact honestly.

**The floor is never banned.** 4096 tokens of window with 256 of output is what
remains once everything else is given up: tool schemas alone cost 1500–2400 and
the system prompt another 800, so nothing useful fits below it. Banning it is
banning the pool — and it is circular, because the summariser that compaction
depends on runs at exactly that combination. Take it away and compaction cannot
run, so nothing can move onto a smaller window, so the refusals compaction
exists to answer have no answer left.

Measured on 2026-09-26: the bans walked down the ladder, 25 refusals at 16384
offering 8192 and then 10 at 8192 offering 4096, with 45 standing at once. One
more step would have been an offer of nothing at all, until the next day.

### Placement is the pool's, not the agent's

`agents.ollama_host` (schema v8) pinned one agent's inference to one machine. It
predated the pool, and keeping both meant two mechanisms answering the same
question, with the pinned one winning silently — a placement log could not show
that a decision had been overruled, because the override never reached the
scheduler. Every row in the field was `NULL`, so the column was carrying no
configuration at all, only the possibility of disagreement. Dropped in v23.

What replaces it is the endpoint pool: weights gate (an endpoint that cannot
hold the model is not a candidate) and footprint ranks. `alex_llm_inference_by_model_seconds`
carries an `endpoint` label so who actually served is a measurement rather than
an assumption.

`laptop` became the first remote worker on 2026-09-17. Its RTX 4050 6GB runs
`qwen3:14b` through Ollama's Vulkan backend with a partial CPU/GPU offload.
`server` remains a Raspberry Pi 4 and the VPS has 1 vCPU and 2 GB; neither is
an inference target.

Note that `update_agent` is a partial update: a field left absent is untouched,
so patching `tools` cannot wipe `model`.

### Routing to the model, not to the free GPU

Ranking used to be room-for-the-context, then free VRAM. That sends work to the
emptiest worker, which is how a model gets evicted from the one that had it.
What it costs, measured on 2026-09-28 with a mixed 4b/9b roster:

| endpoint | load per call | total per call | share spent loading | resident | warm | swapped |
|---|---|---|---|---|---|---|
| `desktop` | 3.94s | 9.38s | **37%** | 0 | 18 | **20 (53%)** |
| `tower` | 0.20s | 2.99s | 3% | **32** | 0 | 1 (3%) |

`desktop` spent better than a third of its inference time putting models back in
VRAM, and **not one of its calls found the model already there**. `tower`, left
alone with one model, answered 32 of 33 calls resident. Same pool, same run.

The key is now four decisions in order:

1. **it has to fit** — an endpoint that cannot hold the weights is not a
   candidate at all, and one where the context would spill to the CPU ranks
   below one where it does not;
2. **whoever already holds it wins** — `/api/ps` already told the pool which
   models are resident where, and nothing read it;
3. **otherwise the smallest worker it fits in** — by capacity, not by free
   VRAM. This is the bootstrap case, and it decides everything after it:
   ranking a first load by free VRAM puts it on the largest card, which then
   holds a small model and has to evict it the moment something large arrives;
4. **the emptiest of equals**, as a tiebreak.

#### Residency is `{model, num_ctx}`, not `{model}`

Ollama sizes the KV cache when it loads a model, so the same model at 8192 and
at 16384 are two different allocations: **asking for the other window reloads
it.** `/api/ps` says which one is resident, in `context_length`.

That is what the load metric had been calling a swap. On 2026-09-28, with a
single model on a pool that was never idle for more than 72 seconds — median
gap between calls, 3 seconds — 22% to 41% of calls still paid over a second of
load. Nothing was evicting anything and nothing was expiring. `num_ctx` simply
changed from one call to the next **46% of the time**, across eight distinct
combinations:

| `num_ctx` | `num_predict` | calls |
|---|---|---|
| 16384 | 2048 | 113 |
| 8192 | 1024 | 105 |
| 16384 | 1024 | 78 |
| 8192 | 2048 | 37 |
| 4096 | 128 | 29 |
| … | | |

So the rank is three-valued rather than a boolean: **2** resident at this
window, **1** resident at another (weights in VRAM, KV cache rebuilt — cheaper
than cold, not free), **0** absent. An Ollama too old to report
`context_length` answers 1 and not 2: the weights are certainly there, the
window is unknown, and claiming a free call that cannot be verified is the more
expensive mistake.

This also puts a price on tier compaction that was not in the equation. Every
step down to a smaller window saves tokens and costs a model reload; whether
that trade pays depends on how much was saved, and until now only one side of
it was being measured.

#### One window per worker, so waiting can beat moving

A worker holds **one** window of a given model, however much VRAM is left over.
Measured on 2026-09-29 against an idle worker: two *different* models sat on it
at once, while the same model asked for at `num_ctx` 2048 and then at 8192 left
a single instance at 8192 — the second request evicted the first rather than
joining it.

That makes placement asymmetric. Sending a request to a worker that already
holds another window of the same model does not merely fail to reuse anything,
it **destroys** what was there, and the next call for the old window reloads in
turn. So the ranking says which worker is best, and a second decision says
whether taking a free one is better than waiting for a busy one. In cost order:

1. a **free resident** — no load at all;
2. a **free and empty** worker — loading there destroys nothing, so it beats
   waiting;
3. otherwise, if a resident exists but is busy, **wait for it** rather than
   evict a window on a free worker;
4. with no resident to protect, the best free worker.

Rule 3 is the one that costs something, and the numbers say it pays: a reload
cost tower about 21s, against roughly 6.6s of inference to wait out. The same
figures also say why rule 2 exists — not every reload is expensive. desktop
reloads in 0.9s because the model fits its 16 GB whole, while tower spills into
shared memory beyond its 8 GB dedicated. A policy that only ever waited would
queue behind a worker while a cheap one sat idle.

**How many windows the fleet can hold is a count of workers**, then, not a
packing of footprints. `GET /ollama/tiers?model=…` answers it per model, with
the footprint of each rung and which worker would hold it:

```
qwen3.5:9b   weights 6.59 GB   configured 4   sustainable 2
    num_ctx   4096 :  8.63 GB -> nobody
    num_ctx   8192 :  8.84 GB -> nobody
    num_ctx  16384 :  9.27 GB -> desktop
    num_ctx  32768 : 10.13 GB -> tower

qwen3.5:4b   weights 3.39 GB   configured 4   sustainable 3
    num_ctx   4096 :  4.44 GB -> laptop
    num_ctx   8192 :  4.55 GB -> desktop
    num_ctx  16384 :  4.77 GB -> nobody
    num_ctx  32768 :  5.21 GB -> tower
```

Two workers against four rungs: two rungs are covered and the other two reload
on every call. **Which two are covered is a choice**, and the rungs claim a
worker **largest first, straight down** — one rung per worker the fleet can
sustain. Two workers hold 32768 and 16384; a third unlocks 8192, a fourth 4096.
A rung no free worker can hold is skipped without being assigned and the next
one down is tried, so capacity stays a hard gate.

A big window costs VRAM, and VRAM is paid once when the model loads. What it
does not buy is speed: a prompt uses the tokens it has, not the capacity
reserved for it. So the roomiest rung a worker can hold is the one worth giving
it.

This kept the *extremes* until 2026-10-01 — the cheapest window and the widest
— on the reasoning that range beats the middle. The traffic disagreed. Measured
that day over 1052 calls on a two-worker fleet running `[4096, 32768]`:

| rung | calls | share | fill |
|---|---|---|---|
| 4096 | 99 | 9.4% | |
| 32768 | 953 | **90.6%** | 95.6% of all calls used under **half** their window, 63.1% under a quarter |

A whole worker sat on a rung serving 9% of the traffic. Those calls were not at
32768 because they needed it: a five-thousand-token prompt does not fit 4096,
and the only larger rung on offer was the top one — so it reserved four times
the cache it used and tied up the one worker holding that rung. Keeping the
large windows instead puts the bulk of the traffic on a window it actually
needs, and leaves the widest for prompts that are genuinely wide.

Each rung takes the worker **measured cheapest at that window**, and the
smallest that can hold it when nothing has been measured yet. A large rung only
fits on a large worker, so letting a small one take it on capacity grounds is
how a fleet ends up unable to place its widest window with room to spare —
laptop takes the 4b at 4096 and leaves desktop for a rung that needs the room.

`cargo test -p ollama show_the_fleets_ladder -- --nocapture` prints it without
a daemon.

**The allocation is a placement rule, not only a report.** The ranking consults
it above capacity, so a request goes where its window lives. Without that the
sort fell through to smallest-capacity-first, which is right for choosing where
a *model* should live and says nothing about a *window*: on 2026-09-29 the
32768 traffic landed on whichever worker happened to be ranked first, with no
allocation to hold it anywhere.

The *destination* that episode argued for has since been overturned by
measurement. It read tower taking 88% of the 32768 calls as the defect, on the
grounds that the window spilled 2.1 GB past its 8 GB of dedicated VRAM while
desktop had 16 GB to spare. Reasonable, and wrong: tower serves that window in
4.3s and desktop in 20.0s. Spilling was the visible fact; it was not the
expensive one. See *Heterogeneous pooling* below — what changed is not the
mechanism but what gets to rank with it.

**And the ladder follows.** The rungs the pool asks for are no longer the four
compiled in: every five minutes the daemon re-derives how many the fleet can
hold and narrows to them, keeping the ends first. On the fleet above that is
`[4096, 32768]` for qwen3.5:9b — a prompt that used to get 8192 now gets 32768,
which costs 1.3 GB more of KV cache on a worker that has it, and saves a model
reload on every call.

Not a startup step, because the fleet is not fixed: a worker drops, is disabled
through `PATCH /ollama/endpoints/:name`, or comes back, and the number of
windows that can be resident changes with it. A ladder derived at boot would be
wrong from the first outage until the next restart. It is logged only when it
changes, and `GET /config` reports it as `context_tiers`.

Compaction reads the same ladder, which is the point: aiming at a rung the pool
no longer asks for would save tokens for a window nobody wants. And the floor
is whatever the smallest remaining rung is, so nothing compacts below what can
actually be requested.

Never fewer than two rungs, whatever the fleet says. One rung is not a ladder —
everything above it falls through to the model's own maximum, 65536 where the
largest rung is 32768, which is the opposite of the saving this is for.

Smallest-fit plus residency partitions the pool without anyone declaring a
policy. A worker that takes a model keeps winning that model's calls, so it
keeps it; small cards settle on small models and the large ones are left for
what only they can hold. `alex_llm_model_load_seconds`,
`alex_llm_model_load_share` and `alex_llm_model_loads_total{kind}` are what
says whether that is happening — the last one split into `resident` (under
50ms), `warm` (under a second) and `swapped`, because an average hides the
answer: a hundred resident calls and one ten-second swap average to a tenth of
a second, which reads as nothing.

#### Heterogeneous pooling: VRAM says what fits, not what is fast

Two cards of the same generation are interchangeable and nothing above matters.
A fleet assembled from whatever was lying around is a different problem, and
this one is: desktop is a Radeon RX 7600 XT, 16 GB at 288 GB/s; tower a GeForce
RTX 3060 Ti, 8 GB at 448 GB/s. The roomier card is the slower one.

Decode is memory-bound, so the number that decides throughput is bandwidth, and
the number that decides whether a window fits at all is capacity. They are
independent, and on this fleet they point in opposite directions. Measured
2026-10-01 on `qwen3.5:9b`:

| | 4096 | 32768 |
|---|---|---|
| desktop (16 GB, 288 GB/s) | 3.2s | **20.0s** |
| tower (8 GB, 448 GB/s) | 5.3s | **4.3s** |

Ranking rungs by capacity put the 32768 window on desktop — it is the card with
room, and that reasoning is sound right up to the point where the window is
placed on the machine that serves it five times slower. The pool then did
exactly what it should: `decide` compared waiting against displacing, found
that going to desktop cost more than queueing for tower, and refused. One worker
served the large window, the queue reached **9.07s a call**, and the fleet was
effectively half its size.

So capacity gates and **measurement ranks**. `tier_capacity` keeps VRAM as a
hard filter — a window that does not fit is not a candidate however fast the
card — and among the workers that do fit, picks the one whose observed calls at
*that window* are cheapest. The measurement is an EWMA keyed `(endpoint,
num_ctx)`, fed by every call that completes.

Three properties fall out of doing it this way:

- **A worker is not one speed.** The same card is 3.2s at one rung and 20.0s at
  another. An average per endpoint hides precisely the difference the ladder
  exists to exploit, which is why the key carries the window.
- **Nothing is configured.** No clock speed, no bandwidth figure, no model of
  the architecture. Those are all already inside the observed duration, because
  it is what the call took. A hardware constant is a lie the moment a card or a
  driver changes; an average is right again after a few calls.
- **An unmeasured worker is never assumed fast.** No evidence is not evidence
  of speed, so cold fleets fall back to smallest-fit and the ranking corrects
  itself as calls land.

The same discipline runs through the displacement rule. Both sides of it are
priced where the work would actually run:

```text
wait      = (queued + 1) * infer_here
displace  = infer_there + 2 * reload_there
```

The reload is charged twice because evicting a window on a two-worker fleet
means someone reloads it back almost immediately. Two deep on tower is 16.3s of
waiting against 19.0s of moving to desktop, so it waits; three deep is 21.7s and
it goes. Neither number appears in the code — a constant would have been right
for one card.

The first version of that rule priced both sides with the *resident's*
inference time, which is the one mistake the comparison cannot survive, since
its whole premise is that the candidate is a different machine. Billing desktop's
20.0s at tower's 5.4s sent a third of the large-window traffic to the slower
card on 2026-09-30.

**The rule to keep: measure the outcome, never model the machine.** If the
placement code ever needs a hardware parameter, that is a sign a measurement is
missing, not that a specification is.

#### What the finished policy does — measured 2026-10-01

The three pieces landed together: rungs claimed largest-first one per worker,
the rung going to the worker measured cheapest at it, and a displacement priced
on both machines. The ladder they produce for `qwen3.5:9b` on this fleet is
`[16384, 32768]`, and the allocation reads `16384 -> desktop, 32768 -> tower`.

**The allocation is a starting point, and the traffic overrides it.** Nothing
asked for 32768 in the first hour, so the displacement rule put tower on 16384
as well and left the allocation unused. Both cards ended up serving the window
that demand actually wanted — the pool *opens* two rungs, the traffic decides
which are used, and a rung nobody needs costs nothing to have offered.

Over 974 calls, the full run, as the exercises got heavier:

| endpoint | num_ctx | calls | share | per call |
|---|---|---|---|---|
| tower | 16384 | 511 | 52.4% | **3.99s** |
| desktop | 16384 | 206 | 21.1% | 9.51s |
| tower | 32768 | 182 | 18.7% | 9.03s |
| desktop | 32768 | 76 | 7.8% | 22.95s |

Two things worth reading off it. **A window costs speed, not only VRAM**: the
same card serves 16384 in 3.99s and 32768 in 9.03s, so the ladder is not only
about what fits — moving traffic down a rung is worth roughly a factor of two.
And **the fast card carries the load**: tower takes 71% of all calls because
that is what the measurements rank it to do, without a line of configuration
saying so.

Against the previous run on the same fleet and the same exercises
(2026-10-01 08h43, ladder `[4096, 32768]`), per call:

| | before | after |
|---|---|---|
| queue | 6.57s | **4.97s** |
| 32768's share of traffic | 100% | 27% |

The early part of that run is much faster still — 1.48s of queue and 3.90s of
inference over the first 221 calls — and that is the light half of the suite,
not a result. Quoted because the shape matters: the policy's gain is largest
where prompts are small, which is most of them, and shrinks to nothing on the
tasks whose prompts genuinely need the top rung.

The cost this leaves on the table is `tower`'s 49 swapped loads: it serves both
rungs, so it reloads on every crossing. One worker per rung is the shape that
avoids it, and a third GPU is what would buy it.

### Hardware reference

The main machine is `desktop`: Intel i9-12900KF, 64 GB RAM, AMD Radeon RX 7600 XT
(Navi 33, gfx1102, **16 GB VRAM**, ROCm). Roughly 35 tok/s for a 9B model.

**Iteration count beats tok/s for the coding agent** (measured 2026-08-25):
devstral:24b is *slower* per token than qwen3-coder:30b (8.1 vs 14.3 tok/s) yet
finishes far faster, because it needs 5-10x fewer agent-loop iterations.
Exercise 27: 57 LLM calls / 47 tool calls (coder) against 9 / 5 (devstral).
Exercise 37: 64 calls / 517s against 3 calls / 25s. When judging a coding-agent
model, measure calls-to-completion, not throughput.

**VRAM is the binding constraint.** writer/literary (6.6 GB) + companion
(3.4 GB) is 10.0 GB, so those co-reside. `companion` moved to `qwen3.5:4b` on
2026-09-19 for a second reason: at 3.4 GB it fits the 4 GB `small` endpoint, so
the pool can actually place it somewhere other than desktop — which is the first
time a chat agent has been placeable off the main card. devstral (14.3 GB) does
not fit alongside them, so a turn crossing between the coding agent and a chat
agent pays a model swap. qwen3-coder:30b (19.2 GB) loads only 77% on the GPU,
i.e. 4.4 GB runs on the CPU.

### Recommended Ollama models

| Model | Parameters | VRAM | Tool support | Notes |
|-------|-----------|------|--------------|-------|
| `qwen3.5:9b` | 9B | 6.6 GB | yes | Default everywhere. Newest general Qwen that fits 16 GB fully. |
| `qwen3:8b` | 8B | 5.2 GB | yes | `companion`. Largest model holding a sub-second reply. |
| `qwen3:1.7b` | 1.7B | 1.4 GB | yes | No agent uses it since `host` was retired. `qwen3:0.6b` is incoherent in French. |
| `devstral:24b` | 24B | 14.3 GB | yes | Strong coding agent, but leaves no room for a chat model. |
| `qwen3-coder:30b` | 30B (MoE, ~3B active) | 19.2 GB | yes | Does not fit; spills to CPU. Emits XML tool calls. |

Newer Qwen generations (qwen3.6, qwen3.8) ship only at 27B+ — they skipped the
9B tier.

## Context compaction

Compaction here is not about overflow. Measured against 1672 real
`prompt_eval_count` values on 2026-09-26, no tier ever ran past 71% of its
window and the medians sat at 29–41% — and 937 of those 1672 requests would
have fitted one rung lower untouched. What a smaller window buys is VRAM and
one less model swap, so the question the code asks is never "does it fit" but
**"does it fit one rung down"**.

It runs when the pool refuses a window and names a smaller one. Both coding
loops go through `chat_with_tools_compacting`, and everything else — the
planner, the gate, `simple_chat` — through `BackendInstance::chat`, which
retries on the smaller rung without summarising: the summariser calls `chat`
itself, so a summary there would recurse into the call it is rescuing.

**What moves, and what does not.** The unit of removal is the assistant turn
and everything it produced, never a single message: an assistant announcing
`write_file` and the result reporting the write are one fact in two rows, and
dropping the result alone reads as a tool that never answered — so the model
calls it again. Turns go oldest first; the newest never goes, because a request
that fits by forgetting what it was doing has not been compacted, it has been
emptied.

Two passes. The first protects the objective, because an objective is what the
turn is for. The second lets it be compacted too, reached both when it was
already over the rung and when it is still over after everything else has gone.
The system prompt is in neither: an agent without its instructions is not a
smaller agent, it is a different one.

**What leaves comes back as a note.** Each removed span is summarised in one
pass sized against a fixed small rung, and the note is placed after the head.
Without it compaction feeds the failure it was called in to fix: the contexts
that outgrow their window are the same ones repeating tool calls, median 7
against 0 elsewhere, and a compaction that forgets failures hands the model an
objective with no reason not to retry them.

### The floor

What compaction cannot touch: system prompt, objective, tool schemas, and the
reserved output. On the language agents it is most of the request. When it
alone exceeds the offered rung, compaction says so by name rather than cutting
to no effect — the answer there is a smaller tool set, not more cutting.

Measured over an evening: 29 compactions against 6 requests walled by their
floor, with floors between 8216 and 9785 tokens against a 8192 window. Two of
those missed by 24 and 57 tokens.

A summarising pass costs 4.9 to 12.0 seconds, uncorrelated with how many
messages it removes — GPU contention dominates, not the work. A conversation
sitting just above a rung boundary can therefore compact every 15–30 seconds,
which is a treadmill and an argument for reducing the floor rather than
compacting harder.

## The Obsidian vault: read-only, allowlisted

Three daemon-side tools — `vault_search`, `vault_read`, `vault_list` — over a
chosen subset of the vault. Configured in `/var/lib/alex/vault.toml`; absent or
malformed means the tools report themselves unavailable, the way a missing
`infra.toml` disables monitoring rather than stopping the daemon.

```toml
root = "/srv/vault"
allow = ["infra.md", "projects"]
```

**`root` must be a path outside `/home`, never a symlink into it.** alexd runs
as `User=alex` with `ProtectHome=true`, so anything resolved through `/home` is
invisible to the daemon and fails as "not found".

**Read-only by construction** — there is no write tool to expose, so no prompt
can talk one into existence.

**Allowlist, never a denylist.** A denylist exposes every new personal note by
default until someone remembers to exclude it. Enforcement is doubled: ripgrep
is only ever pointed at the allowed roots, *and* `resolve()` re-validates each
path.

`resolve()` rejects absolute paths, any `..`, anything escaping the root once
symlinks are canonicalised, and anything outside the allowlist. Matching is
component-wise, so `projects` does not admit `projects-private` — the
same boundary bug `is_scratch_path` had to defend against with `/alexander.md`.

Reads are always windowed: the two largest notes are 136k and 299k characters,
against a 16k context.

## Runtime config: GET/PATCH /config

The agent step budget and the coding agent's context cap are tunable at runtime,
with no restart:

```sh
curl localhost:8080/config -H "Authorization: Bearer $TOKEN"
curl -X PATCH localhost:8080/config -H "Authorization: Bearer $TOKEN" \
     -d '{"max_llm_steps":12}'
curl -X PATCH localhost:8080/config -H "Authorization: Bearer $TOKEN" \
     -d '{"coding_agent_max_ctx":32768}'
curl -X PATCH localhost:8080/config -H "Authorization: Bearer $TOKEN" \
     -d '{"max_agent_rounds":2}'
```

Both persist to the `preferences` table and are restored at startup, so a value
set through the API survives a restart. `ALEXD_MAX_LLM_STEPS`,
`ALEXD_CODING_AGENT_MAX_CTX` and `ALEXD_MAX_AGENT_ROUNDS` override the stored
values — the escape hatch if a
stored setting ever makes the daemon unusable. Zero steps is refused: it would
make every attempt fail before its first call. A context cap below 4,096 is
refused for the reason given above. A turn already in flight keeps the budget it
started with.

**Every field is validated before any is applied.** A PATCH carrying one good
value and one bad one changes nothing: a partial apply would leave a
configuration nobody asked for, and the caller would read the 400 as "nothing
happened".

Both values appear in `GET /status`, which is what the moulinette report header
reads — so two runs that differ only in window are distinguishable from their
reports alone. `moulinette --max-ctx <n>` PATCHes the daemon before the run and
aborts if it cannot: a suite that quietly ran at the wrong window is a
measurement that would be compared against the others as if it were valid.

Alongside them, `DEFAULT_MAX_LLM_STEPS` is 25 and `MAX_TOOL_CALLS` is 120 (a
compile-time constant, not tunable).

**The step budget is the main lever on cost, and a direct one:** a step is
almost entirely the inference itself. An earlier version of this document
claimed the opposite — that a step is mostly the cargo build or pytest run it
triggers, and that container work was 62-79% of wall clock. That was wrong, and
it was load-bearing enough to be worth stating plainly. Measured 2026-09-09 by
attributing every gap between consecutive log lines to the activity preceding
it, over two full suite runs:

| | qwen3.5:9b | devstral:24b |
|---|---|---|
| **waiting on Ollama** | **85.5%** | **87.0%** |
| other daemon work | 6.4% | 8.6% |
| container lifecycle (create/remove/volumes) | 4.2% | 3.9% |
| file tools | 3.2% | 0.1% |
| **container commands, incl. every build and test** | **0.7%** | **0.4%** |

`run_command` averages 0.2-0.4s over 556 and 172 calls. The builds are not the
cost; the thinking is.

Two things follow. Cutting round trips (batching independent tool calls into one
response — devstral already does it in 15% of responses, qwen3.5:9b in 4%)
attacks the dominant term rather than a rounding error. And a wall-clock timeout
means a model thought too long too many times, not that a build was slow.

Beware the naive measurement: summing Ollama's own `chat timing` lines gives
~20%, because only 469 of 1389 chat calls emit one.

## GET /metrics

Prometheus text format, behind the same bearer token as everything else — the
series names leak which models and tools are in use.

```sh
curl localhost:8080/metrics -H "Authorization: Bearer $TOKEN"
```

| series | labels | what |
|---|---|---|
| `alex_llm_inference_seconds` | — | every Ollama call, retries included |
| `alex_llm_inference_by_model_seconds` | `model`, `endpoint` | the same, split by model and by the worker that served it |
| `alex_model_pull_seconds` | — | first-use pulls, kept out of inference |
| `alex_container_exec_seconds` | `kind` | shell in the container: builds, tests |
| `alex_file_tool_seconds` | `tool` | read/write/edit/find_block |
| `alex_container_lifecycle_seconds` | `op` | docker create/start/stop/remove |
| `alex_llm_prompt_fill_ratio` | `model` | prompt tokens as a fraction of the window that call was given |
| `alex_llm_num_ctx_tokens` | `model` | the window actually sent, which is not the configured cap |
| `alex_llm_chat_completion_tokens` | `model`, `endpoint` | tokens generated per chat inference; use `histogram_quantile` for p50/p75/p95/p99 |
| `alex_llm_malformed_tool_call_total` | `agent`, `model`, `outcome` | tool calls Ollama rejected as malformed JSON; `retried` was asked again with tools, `fallback` went without them after three broken attempts |
| `alex_uptime_seconds` | — | gauge, the denominator for a single scrape |

**`prompt_fill_ratio` is the series this endpoint was missing.** The window
sizing ignored the tool definitions for six months and nothing said so: the
configured cap read 65536 while calls ran at 4096 with the prompt ten tokens
under the ceiling. Finding it took reading a trace by hand. The ratio makes it a
number — anything past 0.95 is a conversation Ollama is truncating to make room
for the reply — and its buckets crowd the top, because the difference between
10% and 40% full is nothing and the difference between 90% and 99% is whether
the conversation survives.

`num_ctx_tokens` sits beside it because the cap is a ceiling and not the window
every call gets. Watching the cap tells you nothing; that was the whole shape of
the bug.

### A Grafana dashboard

`docs/grafana-alex.json`, thirty-six panels, importable as is. Prompt fill comes
first and the rest follows the pipeline: inference latency, where the pool
actually placed the work, model loads kept separate from thinking, file tools,
container lifecycle, container commands, tool calls by outcome and their error
rate, puis trois panneaux de latence
d'inférence détaillée (p50/p95/p99) ventilés par modèle, endpoint GPU,
`num_ctx` et `num_predict`. Le panneau de seuil KV cache met en évidence les
ruptures de latence p95 par combinaison de fenêtre, budget de sortie et GPU.

**A panel can be empty for two different reasons**, and the dashboard says so
in its header. Labelled series are `HistogramVec`, and one of those emits
nothing at all until it has a child with label values — so `prompt_fill_ratio`
does not exist until the first inference. Forcing a placeholder child would put
a fictional model name in the data, so the unlabelled series are materialised
at boot and the labelled ones are not.

**`endpoint` is what makes a placement question answerable.** The suite run at
concurrency 2 took 34% longer in wall clock than serial, with three workers
configured — and the obvious suspect is that placement gates on weights, so the
exercises queue on the few endpoints large enough to hold the model. Without
the label that stays a hypothesis: `count` per endpoint says who actually
served, and the distribution says whether it was queuing.

One endpoint is one GPU here, but `host:port` is what the code knows and what
tells two daemons on one machine apart, so it is the endpoint that is labelled.

#### Observation KV-cache (2026-09-23)

Le run `analysis/moulinette-2026-09-23-12h57` montre un coude de latence
compatible avec le coût du KV cache :

| `num_ctx` | appels | p50 | p95 | maximum |
|---:|---:|---:|---:|---:|
| 4096 | 111 | 2,6 s | 13,4 s | 98,4 s |
| 8192 | 396 | 12,6 s | 83,2 s | 181,9 s |
| 16384 | 118 | 16,9 s | 102,9 s | 119,6 s |

Méthode : extraction de `trace.turns[]` dans le JSON du run, regroupement par
`ctx_window`, tri des `duration_ms`, puis sélection des rangs p50 et p95. Le
p95 est multiplié par environ six entre 4096 et 8192 ; le seuil critique se
situe donc probablement dans cet intervalle.

Cette mesure ne permet pas encore d'attribuer le coude à un GPU précis : les
traces de la moulinette ne conservent pas le label `endpoint`. Le panel Grafana
doit donc être lu par modèle et GPU, et idéalement agréger par `num_ctx` plutôt
que fragmenter les séries par `num_predict` lorsqu'on cherche le seuil.
The three spellings `with_endpoint` accepts are normalised to one, because a
series that splits when someone rewrites a config is worse than no series.

**Histograms, not means — that distinction is the point.** An earlier version of
this endpoint exposed a mean per phase and nearly repeated the mistake it was
built to correct: `run_command` averages 0.2-0.4s, an average that blends
hundreds of `mkdir`s with a handful of `cargo build`s. Almost every failed
exercise dies at the wall clock, so the tail is the whole question.

Timers fire on `Drop`, so an early `?` still counts and a call that spent 40s
failing and retrying is recorded as 40s. `model_pull` is separate because a
first-use pull is minutes and would read as the model being slow to think;
lifecycle is separate from exec because it is per-conversation overhead, not
work the task asked for — and it measured 4% of wall clock, more than every
build and test combined.

**No Prometheus server is needed** and none runs here. The text format reads
fine through curl; a collector is only needed for `histogram_quantile` and
retention. The endpoint is scrapeable unchanged if that half of the stack is
ever woken.

Counters are monotonic since boot, so measuring one run means scraping before
and after and subtracting — or `rate()` over the window, once something scrapes.

## Infrastructure monitoring

`crates/tools/src/infra.rs` implements a background poller:

1. **Inventory** — a TOML file (`/var/lib/alex/infra.toml`, override with
   `ALEXD_INFRA`) declares `[[host]]`, `[[service]]` and `[[ollama_endpoint]]`
   entries. See `alexd/infra.example.toml`. Missing or malformed files degrade
   to "monitoring disabled" — the daemon still boots.
2. **Probes** — hosts are checked for reachability (`ping`, `tcp:<port>`, or the
   aliases `ssh`/`http`/`https`); services are checked with an HTTP GET (any
   answered 2xx/3xx/4xx = up, 5xx or transport error = down). All probes run
   concurrently with a 5s timeout.
3. **Poller** — `spawn_poller()` runs in a tokio task, probing every 60s
   (`POLL_INTERVAL`), fires immediately on startup, logs UP↔DOWN transitions and
   writes the result into `AppState.infra` (`Arc<RwLock<InfraSnapshot>>`). Never
   blocks chat. No-op when the inventory is empty.
4. **Explicit access** — full detail (JSON) is served at `GET /infra` for
   clients and on-demand checks. Infrastructure snapshots are **not**
   automatically added to chat system prompts or delegated tasks: unrelated
   monitoring data was distracting agents from the user's objective.
   `moulinette/exercises/39_infra_awareness.toml` checks the `/infra` endpoint
   without requiring automatic model awareness.

**Known gap.** The `continuity` entry in `infra.toml` probes
`http://desktop.lan:3000/tasks`, which now answers 401. Per the rule above that
still counts as UP, so the probe verifies reachability and nothing more. Fixing
it needs a per-service opt-in in `infra.rs` — the poller deliberately sends a
credential to no target but the daemon itself, and continuity being Alex's own
service is not something the inventory format can currently express.

## Interrupting a turn

`POST /conversations/:id/cancel`, and **Escape** in the TUI's message pane. A
turn is minutes of inference and a handful of tool calls, and there was no way
to stop one short of killing the daemon.

**Cooperative, not a kill.** The flag is set and the loop reaches its next
checkpoint, which is after the inference in flight — so a file being written is
written, and the agent reports what it did instead of vanishing mid-sentence.
The `turn_cancelled` event fires when the cancellation is *requested*, because
the several seconds until the loop notices are seconds in which a person needs
to know their key registered. The TUI says "asked to stop", never "stopped".

A cancelled coding loop returns its `## Work` log, the same one a failed turn
carries: the work already done is exactly what the person who pressed the key
wants to see. Two guards used to drop it on the way out — they exist to keep a
cancelled turn out of the planner fallback, which is right, and they discarded
the report with it. The report went to a `tool` row, which every client filters,
so pressing Escape looked exactly like nothing happening. They now return early
only when there is nothing to say, and the planner fallback is skipped where it
is decided.

`/show-tool` in the TUI toggles those `tool` rows. Hidden by default because
they are kilobytes of machine text between two human lines, and available
because they are where a diagnosis lives — and invisible exactly when something
has gone wrong.

**The moulinette asks too.** An exercise that times out cancels its turn before
fetching history, and Ctrl-C cancels every exercise still in flight. Aborting a
task stops the harness waiting; it does not stop the daemon working, and a turn
left running for nobody puts the next exercise behind an inference no one is
waiting for — which is how one timeout costs a run twice.

**SIGTERM asks every running turn to stop**, then waits. It used to only refuse
new turns and wait for the running ones to finish on their own, which meant a
turn that had just started its plan ran its full budget while systemd counted
down — hence a 300-second drain. Asking brings that to
`ALEXD_DRAIN_TIMEOUT_SECS`, 60 by default, with `TimeoutStopSec=90` in the unit
leaving thirty seconds to stop containers and close. A second signal still cuts
immediately: stopping twice means no longer wanting to wait.

## Authentication

Every alexd endpoint sits behind a bearer-token middleware (`require_auth` in
`alexd/src/lib.rs`).

**Server.** The token comes from `ALEXD_TOKEN`, falling back to
`/var/lib/alex/token` (mirroring the existing `/var/lib/alex/key`). Generate one
with:

```sh
openssl rand -hex 32 | sudo tee /var/lib/alex/token
sudo chown alex:alex /var/lib/alex/token
sudo chmod 600 /var/lib/alex/token
sudo systemctl restart alexd
```

**alexd runs as `User=alex`, not root.** `sudo tee` plus `chmod 600` alone
leaves the token owned by root and unreadable by the daemon, hence the explicit
`chown`.

An unreadable or empty token file is **fatal** — alexd logs the reason and exits
rather than starting unauthenticated. Only a *missing* file means "no auth".
That distinction exists because the first deployment silently ran open for
exactly this reason: the file was chmod-600'd to root after a successful start,
and the next restart swallowed the read error.

**When no token is configured the daemon runs unauthenticated** and logs a loud
startup warning. That is deliberate — it lets auth be deployed without breaking
a running setup — but it is only defensible on a trusted LAN: `GET /history`
exposes every conversation and `POST /chat` can burn the OpenAI key.

**No loopback exemption.** Auth applies to 127.0.0.1 exactly as it does to
anything else. Caddy will eventually terminate TLS in front of alexd and proxy
from localhost, so trusting loopback would silently disable auth for the entire
internet the moment the reverse proxy lands.

**Clients.** All of them treat a missing token as "send no header", so they keep
working against a daemon without auth:

| Client | Token source |
|---|---|
| `alex` CLI, TUI, moulinette | `ALEX_TOKEN`, else `~/.config/alex/token` (`crates/client/src/auth.rs`) |
| nvim plugin | same, read in `clients/nvim/lua/alex/chat.lua` |
| alexk (Android) | `BuildConfig.ALEX_TOKEN`, baked in at build time from the `ALEX_TOKEN` env var or the `alexToken` Gradle property |

The CLI and the TUI find the daemon at `ALEX_URL`, `http://127.0.0.1:8080` when
it is unset; moulinette takes `--url`.

The Android token deliberately does **not** come from `clients/android/local.properties`:
that file was tracked in git until 0.35.58, so a token placed there would have
been committed, and the environment is where the CLI already reads it. Build
with `ALEX_TOKEN=... make android`, or set `alexToken` in
`~/.gradle/gradle.properties`.

**A build without it warns**, and the value is registered as a task input.
Gradle does not treat `System.getenv` as one, so a `BuildConfig` generated
without the token stayed in place and the generator reported up to date — a
later build *with* the variable changed nothing, and the app kept sending no
header. That is how an APK came to answer every call with 401 while the daemon
was fine.

Note that a health check receiving a 401 still counts as UP in `infra.rs`, which
treats any answered 2xx/3xx/4xx as reachable — so enabling auth does not make
alexd look down to its own monitor.

### The continuity credential

Separate from everything above, and pointing the other way: `/var/lib/alex/token`
is what clients present **to** alexd; the continuity token is what Alex presents
**to** continuity. They are never the same file. Sharing one would ship alexd's
own bearer token into every agent container, where an agent could read it out of
its environment and impersonate the daemon.

Continuity enforces auth and scopes every query to the calling account, so an
unauthenticated call is not a reduced view — it is a 401. Agents need a real
credential, and the one they get is the **`alex` account's**: tasks the agents
create are owned by `alex` and reach the user through continuity's sharing,
rather than everyone using one identity.

**Source** (`crates/continuity/src/lib.rs`): `CONTINUITY_TOKEN`, falling back to
`/var/lib/alex/continuity-token`. A file that is empty or unreadable is reported
as an error; a *missing* file means "no credential" and warns.

Unlike alexd's own token, **an unusable continuity token is not fatal**. That
one fails closed because an unreadable file would serve every endpoint
unauthenticated; this one carries no such consequence — a misfiled token costs
the agents their task tracker, and taking chat and history down with it would be
the larger outage. It is an error in the log plus a warning per container.

`/var/lib/alex` is `drwx------ alex:alex`, so any process that is not `alex`
gets `EACCES` from the directory traversal whether the file is there or not —
the error deliberately does not claim the file exists, and clients running as
another user (moulinette) should use `CONTINUITY_TOKEN`.

Install it with:

```sh
make install-continuity-token TOKEN_FILE=/path/to/token
```

which does `install -o alex -g alex -m 600` and restarts alexd. Mint the token
on the continuity side with `continuityd --token-add alex`; it is printed once
and only its SHA-256 digest is stored, so a lost token has to be reissued.

Do **not** put it in a systemd `Environment=` drop-in: `systemctl show alexd -p
Environment` prints those to any user on the host with no sudo.

**Delivery to containers** (`crates/container/src/docker.rs`): `docker run` gets a bare
`-e CONTINUITY_TOKEN` and the value is handed to the docker client through its
own environment. `-e NAME=value` would put the secret in argv, readable from
`ps` by any user for as long as container creation takes. `CONTINUITY_API`
alongside it is not a secret and stays inline. The name matches what the
continuity CLI already reads, so the binary baked into the image picks it up
with no wrapper and no config file.

alexd loads the token once at boot and hands it to `AgentManager::new`, rather
than each `docker::start` re-reading the file — so a token that goes bad cannot
turn into a per-conversation surprise, and a misconfigured one is a boot failure
the operator sees at once.

## HTTP API

Every route requires the bearer token.

| Method | Path | Purpose |
|---|---|---|
| GET | `/status` | Version, agents, models, live settings |
| GET | `/infra` | Infrastructure snapshot |
| GET | `/ollama/endpoints` | Live Ollama pool table |
| POST | `/chat` | Send a message, get the reply |
| POST | `/infer` | One prompt, one answer, nothing persisted |
| POST | `/chat/stream` | The same, streamed as SSE |
| GET | `/history?limit=N` | Recent messages |
| GET POST | `/conversations` | List, create |
| GET PATCH DELETE | `/conversations/:id` | Read, update, delete |
| GET | `/conversations/by-path?path=…` | Find the conversation bound to a path |
| GET | `/conversations/:id/trace` | Per-attempt trace record |
| GET | `/conversations/:id/events` | SSE event subscription |
| POST | `/conversations/:id/agent/start` | Create and start the container |
| GET | `/conversations/:id/agent/status` | Container state |
| POST | `/conversations/:id/agent/exec` | Run a command in the container |
| POST | `/conversations/:id/agent/stop` | Stop or detach |
| POST | `/conversations/:id/agent/attach` | Attach a caller-owned container |
| GET PUT | `/conversations/:id/agents` | List, replace the participant list |
| GET POST | `/agents` | List, create |
| PATCH | `/agents/:id` | Partial update |
| GET PATCH | `/config` | Runtime knobs |
| GET | `/metrics` | Prometheus text format |

## Installation

### alexd

```sh
mkdir -p /var/lib/alex
touch /var/lib/alex/data.db
chown -R alex /var/lib/alex
```

To enable the OpenAI backend (optional):

```sh
echo YOUR_OPENAI_KEY > /var/lib/alex/key
```

The Ollama backend requires either a native Ollama install or Docker. To install
Ollama and pull the models the default configuration uses:

```sh
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3.5:9b   # classifier, planner, chat, coding agent
ollama pull qwen3:1.7b   # host agent
ollama pull qwen3:8b     # companion agent
```

To add remote inference machines and route individual agents to them, follow the
[Ollama worker installation procedure](docs/ollama-worker.md).

Then `make install` for the first-time systemd setup, and `make upgrade` to
rebuild in release mode and restart the service.

### Agent SSH key

Agent containers can use SSH (e.g. `git clone` over SSH) via a key pair stored
on the host. Generate the key and populate `known_hosts`:

```sh
mkdir -p /var/lib/alex/ssh
ssh-keygen -t ed25519 -f /var/lib/alex/ssh/id_ed25519 -N ""
chmod 700 /var/lib/alex/ssh
chmod 600 /var/lib/alex/ssh/id_ed25519
ssh-keyscan github.com gitlab.com >> /var/lib/alex/ssh/known_hosts
```

The directory is bind-mounted read-only into every agent container at
`/home/agent/.ssh`. Add the public key (`/var/lib/alex/ssh/id_ed25519.pub`) to
your Git hosting services to allow the agent to clone private repositories.

### Neovim plugin

```
Plug '~/path/to/alex/clients/nvim'
lua << EOF
  require("alex").setup({
    endpoint = "http://127.0.0.1:8080/chat"
  })
EOF
```

### Android app

```sh
ALEX_TOKEN=... make android
```

`make android` cleans before building. Kotlin's incremental compilation fails
reproducibly here once a file references a class from a package another build
added — `Unresolved reference 'AlexBenchScheme'` while the file is plainly
there, after `Incremental compilation failed: Failed to close caches`. A clean
build takes eight seconds; diagnosing a phantom takes longer.

alexk's default server is baked in at build time from `ALEX_URL` (or the
`alexUrl` Gradle property), like the token; a build without it opens on the
server setting. Build with a name that hairpins — one that reaches the daemon
from mobile data and from inside the LAN alike — so one setting covers both.
A saved value wins over the default. A host typed without a scheme becomes
`https`, never `http`, and cleartext is refused for every name except
`localhost` and the emulator's `10.0.2.2` — the bearer token must never cross a
network in clear.

## Build

```sh
cargo build                       # debug
cargo build --release             # release
cargo test                        # workspace tests
cargo clippy -- -Dwarnings        # lint
RUST_LOG=info cargo run -p alexd  # run the daemon locally
make command-agent-image          # rebuild the agent container image
make android                      # build and install the Android app
```

## Agent image toolchains

`command-agent/Dockerfile` ships Rust (rustup, stable + clippy), Go and a
Kotlin/JVM stack, so the agent can build any of Pando's three implementations:

| toolchain | source | why not apt |
|---|---|---|
| Go 1.27 | go.dev tarball, `GOTOOLCHAIN=local` | bookworm ships 1.19; `local` stops `go mod init` fetching a newer toolchain at run time |
| OpenJDK 17 | apt | fine as is |
| Gradle 9.7 | services.gradle.org zip | bookworm ships 4.4 |
| Kotlin | the Gradle plugin, not a system `kotlinc` | Gradle brings the compiler it needs |

`/opt/kotlin-template` is a minimal Kotlin/JVM application (JDK 17,
`kotlin-test`, JUnit 5). It exists for two reasons: the agent copies it instead
of running the interactive `gradle init`, whose flags shift between releases;
and the image build runs one `gradle build` on it as the `agent` user, which
leaves the plugin, compiler, stdlib and test libraries in `/home/agent/.gradle`
(196 MB). Measured in a fresh container, a build takes 9s online and 7s with
`--offline`, so the cache covers everything and the first Kotlin task in a
conversation does not spend minutes downloading.
`moulinette/exercises/AGENT_KOTLIN.md` carries the rules that go with it
(`gradle -p <dir>` instead of `cd`, `--no-daemon`, never touch `plugins {}`).

The image is 2.2 GB, up from about 1.3 GB, and a rebuild is dominated by
downloads rather than compilation — the Gradle layer alone took 667s on
2026-09-13. Bump `GO_VERSION` and `GRADLE_VERSION` at the top of the runtime
stage when upstream moves; the Kotlin plugin version lives in the template's
`build.gradle.kts`.

## Agent skills and Gitea

The command-agent image includes tea 0.16.0 (verified SHA256). Rebuild it with
`make command-agent-image` and deploy the updated daemon to enable skill
discovery. Existing containers retain their image and environment: recreate them
when ready, preserving the `alex-agent-<id>-data` and `alex-agent-<id>-scratch`
named volumes. Changes outside these volumes need saving before recreation.

Give the Gitea **Alex** account repository write access and create an API token
for that account with the repository permissions needed to read and create PRs.
Build the private agent image using the existing token file:

```sh
make command-agent-image GITEA_URL=http://forge.lan:3000 GITEA_TOKEN_FILE="$HOME/.alex.tea"
```

`GITEA_TOKEN_FILE` defaults to `~/.alex.tea`. BuildKit mounts it only during the
configuration step: it is never copied into the build context or passed in argv.
The resulting image intentionally contains Alex's authenticated tea
configuration at `/home/agent/.config/tea/config.yml` (mode 600); keep this
image private. Tea uses the login `alex` on the forge named by `GITEA_URL`, which the build requires. No
token is installed on the host and the daemon does not read Gitea credentials.
Git continues using the separately provisioned SSH key. Confirm the connection
with `docker run --rm command-agent:latest tea repos list`. Rebuild the image
and recreate containers to rotate the token. The Makefile refreshes the
configuration layer even when BuildKit has cached previous secrets.

Skills live in `command-agent/skills/`, one directory and one `SKILL.md` each.

Adding a skill means rebuilding the image: `COPY skills /opt/alex/skills` in
the Dockerfile, so `make command-agent-image` and then recreate the
conversations' containers.

## Skills — specification

Skills are reusable workflows that Alex discovers and loads **on demand**. A
skill describes how to perform a task, such as preparing a feature branch and
opening a Gitea PR. `AGENTS.md`, `AGENT.md` and `MODEL.md` keep project
constraints; they do not need to repeat these procedures. User instructions and
project constraints take precedence over skills. Loading a skill does not
authorize unrelated actions, publication or merging.

### 2026-09-24 — A skill can activate its tools

**Initial need.** The Continuity workflow was correctly moved out of shell
examples and described as a structured `continuity` tool, but that exposed a
gap in the skills contract: `skill_load` could load instructions only. The tool
still had to be present in every general-purpose agent's initial tool list, even
when almost every turn did not use it. This made the skill's claim incomplete
and spent schema/context budget up front — precisely where small models become
less reliable as the number of tools grows.

**Feature.** A skill may now declare tools in its frontmatter:

```yaml
---
name: continuity
description: Manage Alex's planning tasks in Continuity.
tools:
  - continuity
---
```

Discovery returns that metadata. On a successful `skill_load`, alexd retains
the instructions and activates the declared tool schemas for the current coding
attempt. It then rebuilds the system prompt's **Available tools** inventory, so
the next inference sees both the workflow and the capability needed to follow
it. Activation is idempotent, applies in both coding loops and survives context
compaction with the active skill. Reloading refreshes the skill without adding
duplicate tools. A new attempt, retry, planner step or conversation starts from
its configured base tools and must load the skill again.

`continuity` is the first dynamically loadable tool. General-purpose coding
agents no longer carry it in their base set; loading the bundled `continuity`
skill adds it on demand. The dedicated Continuity agent retains the tool in its
static configuration because it has no discovery step to perform.

**Security boundary.** Frontmatter is a request, not authority. alexd validates
every requested name against a deliberately small daemon-side allowlist,
currently containing only `continuity`, and resolves the accepted name through
the same canonical tool registry as statically configured tools. A workspace
skill therefore cannot grant itself shell commands, `vault_*`, monitoring or
infrastructure tools merely by naming them. Loadable tools must also be
daemon-side: container creation is decided before the first skill can be
loaded. Unknown or disallowed requests fail atomically, leaving the previously
active instructions and tools unchanged. Older command-agent images that omit
the `tools` field remain compatible and request no tools.

This boundary limits capability escalation; it does not make a workspace skill
trusted prose. Loading a skill still injects its body into the system context,
so workspace skill roots should be treated like repository instructions and
reviewed accordingly. The user request and project constraints remain higher
priority, and activating a tool does not authorize an unrelated action.

### Format and discovery

A skill is a directory containing `SKILL.md`, with optional `references/`,
`scripts/` and `assets/`. Only the entrypoint is loaded automatically by
`skill_load`; referenced resources are read or executed explicitly when needed.

```markdown
---
name: gitea-feature-pr
description: Create a feature branch and open or update a pull request on Gitea.
tools: []
---
Read the repository guidelines, identify the base branch, and prepare changes
on a feature branch. See references/review.md for the project review checklist.
```

`name` must start with a lowercase letter or digit and contain only lowercase
letters, digits and hyphens, at most 64 characters. `description` is a nonempty
YAML string, at most 600 characters; multiline YAML strings are supported. Keep
it specific enough for the model to decide when to load the skill. `tools` is
optional and defaults to an empty list; it accepts at most eight unique tool
names using lowercase letters, digits and underscores. Syntax validation occurs
during discovery, while alexd applies the stricter security allowlist during
load. The body is Markdown. Invalid metadata, unreadable files and files over
64 KiB are excluded from discovery. A load refuses an empty body or a body over
16 KiB rather than silently truncating instructions.

Discovery reads direct child directories (`*/SKILL.md`) of these container
locations. Later locations override earlier ones **by name**, so a workspace can
replace a bundled workflow:

| Priority | Location | Lifetime |
| --- | --- | --- |
| 1 | `/opt/alex/skills` | Bundled from `command-agent/skills` at image build |
| 2 | `/alex/skills` | Persistent, specific to the conversation |
| 3 | `/workspace/.claude/skills` | Workspace, Claude-compatible layout |
| 4 | `/workspace/.agents/skills` | Workspace, highest priority |

Discovery is refreshed on every lookup/load. No rebuild is needed for skills
added to persistent directories. Nested repositories are not recursively
scanned: expose their skill directories under a discovery root. When valid
duplicate names occur within one root, the last directory in lexical order wins.
An invalid local file does not hide a valid lower-priority definition.

### Model tools

Both coding-agent loops expose the following discovery tools in their default
tool set. Agents with an explicit `agents.tools` list must include
`skill_lookup` and `skill_load` to use skills. Both require a command-agent
container. A successful load may append allowlisted tools declared by that
skill; all other capabilities still come exclusively from `agents.tools`.
Calls are traced like other tool calls and consume the normal tool budget.

| Tool | Arguments | Result |
| --- | --- | --- |
| `skill_lookup` | `query` (default empty), `offset` (default 0), `limit` (default 10, maximum 20) | `skills` metadata, `total`, `next_offset` |
| `skill_load` | `name` (required, exact discovered name) | Load acknowledgement with name, path, base directory, SHA256, active skill names and active declared tools |

An empty lookup query lists all valid skills. Nonempty queries are limited to
200 characters and split into whitespace-separated terms. Matching is
case-insensitive against names and descriptions, with any matching term
sufficient. Exact names rank first, then the number of matching terms, then name
order. This is deterministic lexical search, not embeddings or semantic search;
use a shorter query or list skills when a query has no matches. Results contain
**no instruction bodies**. Pass `next_offset` to retrieve another page.

Alex is instructed to look up relevant skills before specialised workflows, and
to load a skill directly when the user names it. Selection is performed by the
model; arbitrary user wording is not a deterministic trigger or slash command.
The initial prompt contains the usage policy and tool definitions, not a full
catalogue or all skill bodies.

Example tool sequence for a Gitea PR request:

```json
{"name":"skill_lookup","arguments":{"query":"gitea"}}
{"name":"skill_load","arguments":{"name":"gitea-feature-pr"}}
```

After loading, Alex follows the workflow using its normal repository tools.
Relative resource paths resolve from the returned `base_dir`. Neither lookup nor
load executes skill scripts or Git commands.

### Context lifecycle and limits

A successful load reads the current file and pins its complete Markdown body,
source path, base directory, SHA256 and declared tools in the system prompt's
**Active skills** reference section. The tool result is a small acknowledgement,
avoiding a second copy of the instructions. Active skills and activated tools
survive the existing context compaction in both coding loops; they do not depend
on an old tool result remaining in history. The SHA256 covers the complete
source file, including frontmatter.

Loading the same name again refreshes and replaces the active version. A file
changed on disk does not mutate active instructions until explicitly reloaded.
Failed loads leave all active skills unchanged. Each coding attempt starts with
an empty set: skills are not persisted in conversation history and are not
inherited by another conversation, retry or planner step. A delegated step must
look up and load the skills it needs.

At most four skills can be active. Their combined rendered references must fit
within one quarter of `min(model context window, coding-agent maximum context)`
estimated tokens, further reduced to leave space for the base prompt, user task,
tool schemas and 1024 tokens of working context. If that budget is exceeded,
loading fails without truncating the body or evicting another skill. Keep the
entrypoint short and move detailed procedures into references. There is
currently no unload tool.

### Transport, errors and compatibility

The daemon calls `AgentManager::skills` → `POST /skills` in the container with
`action: "lookup"` or `action: "load"`. The container invokes the shared
`alex-skills --request` helper using JSON over stdin, without shell
interpolation. Loads accept a discovered name, never an arbitrary path. The
endpoint returns `success: false` with an error on invalid arguments,
unavailable service, missing, unreadable, empty or oversized skills. A lookup
with no matches is a successful empty result. The daemon also reports
`skill_context_budget_exceeded` when it cannot retain the complete instructions,
and `skill_requests_disallowed_tool` when frontmatter requests a capability
outside the daemon allowlist.

**That budget is a quarter of the window the agent actually runs in**, further
bounded by what is left after the prompt, the tools and the message. It was a
quarter of `min(context_window, 8192)` — a constant written beside a window
that has since gone 16384 → 65536, so the budget stayed at 2048 tokens while
the agent's context grew thirty-two-fold.

Found the day `git` and `tea` joined `gitea-feature-pr`: two skills of roughly
450 tokens each fit, the third did not, and the one refused was the workflow
that matters. Shortening them was the wrong first move — the limit had gone
stale, exactly as `read_file`'s hardcoded 2000 characters had. The skills are
terser anyway, since a loaded skill sits in the prompt and every token there
competes with the task.

Note the cost is the JSON, not the file: the active-skill block serialises the
whole value and escapes every newline, which ran about 20% above a byte count
of the Markdown.

The helper has a 10-second timeout; the HTTP client has a 15-second timeout.
Older images without `/skills` yield an explicit unavailable error. Deploy the
updated daemon and recreate agent containers from the rebuilt image to activate
this feature; preserve the named workspace and scratch volumes. No host skill or
credential installation is needed. CLI commands `alex-skills` and
`alex-skills --list` remain available for manual inspection, but the model tools
use the structured endpoint, outside the shell's 10 KiB output cap.

### Validation

Unit tests cover metadata-only lookup, ranking/pagination, priority, loading,
refresh, invalid names, size limits, context retention through compaction and
unchanged state after failed loads. They also cover declared-tool metadata,
allowlist rejection, idempotent activation, prompt-inventory refresh and removal
when a reloaded skill no longer declares a tool. The image smoke test exercises
the real `/skills` endpoint with a workspace override. A scripted provider
integration test exercises both complete coding loops against the rebuilt image
without an LLM service or publishing a PR:

```sh
python3 -m unittest discover -s command-agent/scripts -p 'test_*.py'
cargo test -p agent -p alexd -p command-agent
docker run --rm -i command-agent:latest python3 - < command-agent/scripts/smoke_image.py
cargo test -p alexd skills_work_in_both_agent_loops -- --ignored
```

The Python tests require PyYAML. The last two checks need Docker; the
integration test uses a disposable container and removes it afterwards. The
bundled `gitea-feature-pr` skill provides the initial production workflow.

## Moulinette

`moulinette/` is the regression suite: each exercise is a task given to Alex,
validated by a command run inside the conversation's container. Exercises live
in `moulinette/exercises/*.toml`.

An exercise that fails without timing out is retried up to `MAX_RETRIES` (4)
times, and needs `SUCCESSES_FOR_PASS` (2) wins to count as a PASS. Exactly one
win is FLAKY; none is FAIL. On a suite this noisy a single lucky run is not
evidence. Timeouts are never retried — at ~730s each they would dominate the run
without saying anything a failure has not already said.

```sh
cargo build --release -p moulinette
make run-moulinette
```

`--max-ctx <n>` PATCHes the daemon's context cap before the run and aborts if it
cannot, so a suite never quietly runs at the wrong window. `--json` emits a
machine-readable report; `moulinette/src/bin/compare.rs` diffs two of them.

**`--concurrency <n>`** runs several exercises at once. Exercises are
independent — each owns its conversation, container and event collector — and
the unit of concurrency is the whole first-attempt-plus-retries pipeline, so an
exercise burning four retries does not hold back the ones behind it. Retries of
the *same* exercise stay sequential, because each is evidence about the
previous.

What it buys depends entirely on the endpoint pool. With a single worker the
pool serialises inference, so only the ~14% of wall clock that is not inference
overlaps. With several workers the exercises land on different GPUs and the
inference overlaps too: measured 2026-09-17 on desktop + laptop, both with
`qwen3.5:9b` resident, exercises 1 and 3 at concurrency 2 summed 111.0s of work
and the run took 75.2s.

The default is **1**, deliberately: every report in `analysis/` was measured
sequentially, and silently changing what a bare `moulinette` means would make
the archive incomparable. The value is recorded in both report formats, because
a per-exercise duration measured at 4 is not the same quantity as one measured
at 1. `--stop-on-failure` forces it back to 1 — with N in flight, N-1 exercises
past the failing one have already started, and the flag would be a lie.

## Public benchmarks

`benchmarks/` contains a Python CLI for official IFEval scoring and a Harbor
external-agent adapter for Terminal-Bench. See
[benchmarks/README.md](benchmarks/README.md) for pinned sources, installation
and commands.

IFEval sends raw prompts into separate Alex conversations and counts failed
attempts in its denominators. Harbor owns the trial container and verifier; Alex
attaches its normal execution tools with
`POST /conversations/:id/agent/attach` (`container`, `port`). This is a local
Linux Docker bridge attachment, authenticated like other daemon routes. It is
not persisted across daemon restarts. Stop detaches caller-owned containers
without destroying them and keeps a tombstone to prevent accidental fallback to
a new Alex container. `COMMAND_AGENT_PORT` overrides the execution service's
default port 3000; the adapter uses 18373. The ignored
`test_benchmark_harbor_e2e` test runs a complete isolated Harbor trial with
scripted inference, without production state or a real model.

## Key dependencies

- **alexd** — axum 0.7, tokio, sqlx 0.7 (SQLite), reqwest 0.12, serde
- **alex** — clap 4, reqwest 0.12, tokio, serde_json, ratatui, pulldown-cmark
- **alexk** — Jetpack Compose 1.7.3, Material3, Kotlin Serialization 1.7.1, SDK 26-34
