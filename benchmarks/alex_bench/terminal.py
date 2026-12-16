"""Harbor external agent using Alex's actual tools inside the trial container.

Requires native Linux Docker shared by Harbor and alexd. Harbor alone owns the
container and runs its official verifier after Alex finishes.
"""
import asyncio
import hashlib
import json
import importlib.metadata
import os
import shlex
import uuid
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from . import __version__
from .client import AlexClient


class AlexAgent(BaseAgent):
    @staticmethod
    def name():
        return "alex"

    def version(self):
        return __version__

    async def setup(self, environment: BaseEnvironment):
        if environment.type() != "docker":
            raise ValueError("Alex adapter requires Harbor's Docker environment on the alexd Linux host")
        self.binary = Path(os.environ["ALEX_COMMAND_AGENT_BINARY"]).resolve()
        if not self.binary.is_file():
            raise ValueError("ALEX_COMMAND_AGENT_BINARY must be a Linux command-agent executable")
        # Unique path; never replace files supplied by a benchmark task.
        self.remote_dir = f"/tmp/alex-bench-{uuid.uuid4().hex}"
        self.port = 18373
        result = await environment.exec(f"mkdir {shlex.quote(self.remote_dir)}", timeout_sec=10)
        self._check(result)
        await environment.upload_file(self.binary, f"{self.remote_dir}/command-agent")
        result = await environment.exec(
            f"chmod 755 {self.remote_dir}/command-agent && "
            # Preserve the task's default cwd. Alex's tools use /workspace.
            'if [ ! -e /workspace ]; then ln -s "$PWD" /workspace; fi; '
            'test /workspace -ef "$PWD" && command -v setsid >/dev/null',
            timeout_sec=10,
        )
        self._check(result)
        result = await environment.exec(
            f"COMMAND_AGENT_PORT={self.port} setsid {self.remote_dir}/command-agent "
            f">{self.remote_dir}/server.log 2>&1 </dev/null &",
            timeout_sec=10,
        )
        self._check(result)
        # Docker's default hostname is the short container ID. Reject custom
        # hostnames rather than accidentally attaching to another container.
        result = await environment.exec("hostname", timeout_sec=10)
        self._check(result)
        self.container = (result.stdout or "").strip()
        import re
        if not re.fullmatch(r"[0-9a-f]{12,64}", self.container):
            raise ValueError("Harbor container must use Docker's default container-ID hostname")

    @staticmethod
    def _check(result):
        if result.return_code:
            raise RuntimeError(f"Environment setup failed ({result.return_code}): {result.stderr}")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext):
        model = self.model_name or os.environ.get("ALEX_MODEL")
        if not model:
            raise ValueError("Pass Harbor --model with the Alex conversation model")
        timeout = int(os.getenv("ALEX_BENCH_TIMEOUT", "900"))
        if timeout <= 0:
            raise ValueError("ALEX_BENCH_TIMEOUT must be positive")
        events, cid = [], None
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        async with AlexClient() as client:
            metadata = {
                "adapter_version": __version__, "alex": await client.snapshot(),
                "harbor_version": importlib.metadata.version("harbor"),
                "command_agent_sha256": hashlib.sha256(self.binary.read_bytes()).hexdigest(),
                "timeout_secs": timeout, "model": model,
                "backend": os.getenv("ALEX_BACKEND", "ollama"),
                "agent_id": int(os.getenv("ALEX_BENCH_AGENT_ID", "1")),
                "max_planner_depth": int(os.getenv("ALEX_BENCH_PLANNER_DEPTH", "0")),
                "container": self.container,
            }
            context.metadata = metadata
            try:
                conv = await client.create("Terminal-Bench", metadata["backend"], model,
                                           metadata["agent_id"], metadata["max_planner_depth"])
                cid = conv["id"]
                metadata["conversation_id"] = cid
                # Give the uploaded service a short startup grace period. These
                # retries never rerun a model attempt or mutate the task files.
                for attempt in range(10):
                    try:
                        await client.request("POST", f"/conversations/{cid}/agent/attach",
                                             json={"container": self.container, "port": self.port})
                        break
                    except Exception:
                        if attempt == 9:
                            raise
                        await asyncio.sleep(0.5)
                # do: is Alex's public routing syntax; the agent sees the exact
                # original instruction, with no benchmark answers or test files.
                reply = await client.chat(cid, "do: " + instruction, timeout, events)
                (self.logs_dir / "reply.txt").write_text(reply)
            except BaseException as exc:
                metadata["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                # Detach first so a lingering request cannot spawn a replacement
                # container. On failure kill the whole service group. On success
                # preserve background workloads the task intentionally started.
                if cid is not None:
                    try:
                        await client.detach(cid)
                    except Exception as exc:
                        metadata["detach_error"] = str(exc)
                    try:
                        trace = await client.trace(cid)
                        (self.logs_dir / "trace.json").write_text(json.dumps(trace, indent=2))
                    except Exception as exc:
                        metadata["trace_error"] = str(exc)
                try:
                    target = '-"$pid"' if "error" in metadata else '"$pid"'
                    result = await environment.exec(
                        # /proc identifies our unique binary; kill its session.
                        f"for p in /proc/[0-9]*/exe; do "
                        f'if [ "$(readlink "$p")" = "{self.remote_dir}/command-agent" ]; then '
                        'pid=${p#/proc/}; pid=${pid%/exe}; '
                        f'kill -KILL -- {target}; fi; done',
                        timeout_sec=10,
                    )
                    self._check(result)
                except Exception as exc:
                    metadata["cleanup_error"] = str(exc)
                (self.logs_dir / "events.json").write_text(json.dumps(events, indent=2))
                (self.logs_dir / "alex.json").write_text(json.dumps(metadata, indent=2))
                usage = [e for e in events if e.get("type") == "llm_call"]
                if usage:
                    context.n_input_tokens = sum(e.get("prompt_tokens", 0) for e in usage)
                    context.n_output_tokens = sum(e.get("completion_tokens", 0) for e in usage)
                if "cleanup_error" in metadata or "detach_error" in metadata:
                    raise RuntimeError("Trial cleanup failed; see alex.json")
