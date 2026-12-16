# Public benchmarks for Alex

Two adapters evaluate Alex through its HTTP API, with fresh conversations and
upstream graders. They do not change production configuration or tune prompts to
individual questions. No failed model attempt is automatically retried.

- **IFEval**: pinned Google source/data, all 541 prompts, strict/loose prompt and
  instruction accuracy. Each prompt is passed verbatim, and the raw reply reaches
  the official grader. Errors/timeouts receive an empty response and remain in
  the denominator. `attempts.jsonl` retains errors and SSE events.
- **Terminal-Bench**: a Harbor external agent. Harbor builds the task environment,
  Alex operates **inside that exact container**, then Harbor runs the task's
  official verifier. No copying of the task into an unrelated Alex sandbox.

## Installation

From the repository root, with Python 3.12 or newer:

```sh
python3 -m venv benchmarks/.venv
benchmarks/.venv/bin/pip install -e 'benchmarks[ifeval,terminal]'
```

Authentication uses `ALEX_TOKEN`, or `~/.config/alex/token`. Set `ALEX_URL` if the
daemon is not at `http://127.0.0.1:8080`. Tokens are not written to reports.

Reports record Alex's version/configuration, agent configurations, model choice,
budgets and events. Keep those reports alongside the Harbor job configuration.
In Ollama mode, an agent's configured model can override the conversation model;
check the recorded agent configuration and actual `agent_start` events. The
adapters never patch a shared production agent to change that override.

## IFEval

Download the pinned upstream source, data and tokenizer resources once:

```sh
benchmarks/.venv/bin/alex-bench prepare-ifeval
```

Run a small seeded subset, then the full evaluation:

```sh
benchmarks/.venv/bin/alex-bench ifeval --model qwen3.5:9b \
  --limit 10 --seed 0 --output-dir benchmarks/results/ifeval-smoke

benchmarks/.venv/bin/alex-bench ifeval --model qwen3.5:9b \
  --output-dir benchmarks/results/ifeval-full
```

By default this evaluates Alex's chat path, including its normal system prompt,
without assigning a tool agent. To evaluate routing and tool use as well, pass
`--agent-id 1`. `--backend openai`, `--timeout 300`, and
`--max-planner-depth 0` are also supported. These are different configurations:
label them separately in comparisons.

Each output directory must be empty. It contains:

- `run.json`: source revision/hashes, selected keys, configuration, dependencies;
- `attempts.jsonl`: raw responses, conversation IDs, events, errors and elapsed time;
- `responses.jsonl`: the official prompt/response exchange format;
- `eval_results_strict.jsonl`, `eval_results_loose.jsonl`: official grader outputs;
- `summary.json`: all four accuracy measures, sample count and error count.

A subset is explicitly marked `full_dataset: false`. Grader exceptions abort the
run rather than silently dropping a question. Conversations remain in Alex for
inspection; their containers are stopped after each question.

## Terminal-Bench through Harbor

### Requirements

- **alexd 0.3.122 or newer**, including `POST /conversations/:id/agent/attach`;
- native Linux Docker, with Harbor and alexd accessing **the same Docker daemon**;
- a Docker bridge network reachable from alexd (not Docker Desktop or host networking);
- the task container's default Docker hostname (its short container ID);
- a Linux `command-agent` binary matching the task architecture, preferably static;
- a container agent in Alex (default agent ID 1).

This first adapter supports Linux Docker environments. It does not claim support
for Harbor's cloud environments or Windows tasks. Alex keeps its actual shell,
read, write, edit and find-block implementations. The adapter does not add the
Alex image's extra packages, skills or personal credentials to task images.

Build a portable execution-service binary. This compiles only `command-agent`:

```sh
docker build -f benchmarks/Dockerfile.command-agent \
  --output type=local,dest=benchmarks/.cache/bin command-agent
export ALEX_COMMAND_AGENT_BINARY="$PWD/benchmarks/.cache/bin/command-agent"
```

The service runs as the task's default agent user on port 18373. `/workspace` is
aliased to the task's working directory when absent. An existing `/workspace`
pointing elsewhere is unsupported and setup fails; task files are never moved.
The environment must provide a POSIX shell, `setsid`, and permit this alias.

Start with the included wiring test (this is **not** a benchmark score):

```sh
ALEX_BENCH_TIMEOUT=90 benchmarks/.venv/bin/harbor run \
  --path benchmarks/smoke/terminal \
  --agent alex_bench.terminal:AlexAgent --model qwen3.5:9b \
  --n-concurrent 1 --n-attempts 1 --max-retries 0 \
  --jobs-dir benchmarks/results/terminal-smoke
```

Then run a fixed Terminal-Bench release with Harbor's official environments and
verifiers, for example version 2.0:

```sh
benchmarks/.venv/bin/harbor run --dataset terminal-bench@2.0 \
  --agent alex_bench.terminal:AlexAgent --model qwen3.5:9b \
  --n-concurrent 1 --n-attempts 1 --max-retries 0 \
  --jobs-dir benchmarks/results/terminal-bench-2.0
```

Use the same dataset release as the comparison you want to make. Harbor's
`--include-task-name` filter can select a task for debugging; filtered runs are not full
benchmark scores. Harbor produces the official rewards and job/trial reports.
The agent log directory additionally contains `alex.json`, `events.json`,
`reply.txt` and, when available, `trace.json`.

Optional environment settings:

| Variable | Default | Meaning |
|---|---|---|
| `ALEX_URL` | `http://127.0.0.1:8080` | Alex daemon |
| `ALEX_BACKEND` | `ollama` | Conversation backend |
| `ALEX_BENCH_AGENT_ID` | `1` | Existing container agent |
| `ALEX_BENCH_PLANNER_DEPTH` | `0` | Alex planner depth |
| `ALEX_BENCH_TIMEOUT` | `900` | Alex server deadline in seconds |

Harbor also enforces each task's own timeout. The earlier deadline wins.
Benchmark clients set `cancel_on_disconnect` on `/chat/stream`, so Harbor
cancellation also stops Alex's pending turn. Normal chat clients keep their
existing background-completion behavior. Use
concurrency 1 on a shared local GPU. `do:` forces Alex's public agent route and is
stripped before the task reaches the coding agent. The adapter never supplies
verifier code or reference solutions to the model.

The attachment is temporary and in-memory. Stopping an attached agent detaches
it without deleting Harbor's container; a detached conversation cannot silently
start another container. Do not restart alexd during a benchmark. On completion the adapter detaches Alex and stops its execution service, preserving
background workloads required by the task. On failure or cancellation it kills
the service process group. Harbor owns environment teardown.

## Tests

```sh
benchmarks/.venv/bin/python -m unittest discover -s benchmarks/tests -v
cargo test -p agent -p alexd --lib --test integration -- --skip test_agent_e2e
```

Tests check raw prompts/replies, SSE errors, fresh conversations, failure
accounting, Harbor integration and external-container lifecycle. The included
Harbor smoke task additionally exercises real container execution when run
against an upgraded daemon.

The deterministic end-to-end test starts a temporary Alex server and scripted
Ollama responses, runs the real Harbor Docker task, and asserts its verifier
reward. It uses neither production state nor a real model:

```sh
ALEX_BENCH_PYTHON="$PWD/benchmarks/.venv/bin/python" \
ALEX_COMMAND_AGENT_BINARY="$PWD/benchmarks/.cache/bin/command-agent" \
cargo test -p alexd --test integration test_benchmark_harbor_e2e -- --ignored --nocapture
```

## Sources

- [Google IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval),
  revision `8025cf1351da4d3cb8c289afe2d11247623fbdfb`; downloaded source retains its
  upstream Apache 2.0 notices.
- [Harbor custom-agent interface](https://harborframework.com/docs/agents),
  package pinned to `harbor==0.23.0`.
- [Terminal-Bench](https://www.tbench.ai/).
