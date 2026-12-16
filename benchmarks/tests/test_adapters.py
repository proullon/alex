import asyncio
import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from alex_bench.client import AlexClient
from alex_bench.ifeval import summarize, score, run


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_sse_events_reply_and_server_deadline(self):
        received = []
        def handler(request):
            received.append(json.loads(request.content))
            return httpx.Response(200, text=': keepalive\n\ndata: {"type":"llm_call","prompt_tokens":7}\n\ndata: {"type":"reply","content":"  EXACT\\n"}\n\n')
        events = []
        async with AlexClient(transport=httpx.MockTransport(handler)) as client:
            reply = await client.chat(42, "unchanged prompt", 17, events)
        self.assertEqual(reply, "  EXACT\n")
        self.assertEqual(received, [{"conversation_id": 42, "content": "unchanged prompt", "timeout_secs": 17, "cancel_on_disconnect": True}])
        self.assertEqual(len(events), 2)

    async def test_stream_error_is_not_a_successful_answer(self):
        for text in ('data: {"type":"error","message":"timeout"}\n\n', ': closed\n\n'):
            async with AlexClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, text=text))) as client:
                with self.assertRaises(RuntimeError):
                    await client.chat(1, "prompt", 1, [])

    async def test_http_error_does_not_retry_a_model_attempt(self):
        requests = []
        def handler(request):
            requests.append(request)
            return httpx.Response(503)
        async with AlexClient(transport=httpx.MockTransport(handler)) as client:
            with self.assertRaises(httpx.HTTPStatusError):
                await client.chat(1, "prompt", 1, [])
        self.assertEqual(len(requests), 1)


@dataclasses.dataclass
class Result:
    follow_all_instructions: bool
    follow_instruction_list: list


class GradingTests(unittest.TestCase):
    def test_errors_remain_in_both_denominators(self):
        records = [{"error": None, "scores": {m: {"follow_all_instructions": True,
                   "follow_instruction_list": [True, True]} for m in ("strict", "loose")}},
                   {"error": "timeout", "scores": {m: {"follow_all_instructions": False,
                   "follow_instruction_list": [False]} for m in ("strict", "loose")}}]
        summary = summarize(records)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["strict"]["prompt_accuracy"], .5)
        self.assertEqual(summary["strict"]["instruction_accuracy"], 2/3)

    def test_raw_response_reaches_both_official_graders(self):
        calls = []
        def grader(example, responses):
            calls.append(responses)
            return Result(True, [True])
        official = SimpleNamespace(test_instruction_following_strict=grader,
                                   test_instruction_following_loose=grader)
        score(official, SimpleNamespace(prompt="original"), " \nanswer\n ")
        self.assertEqual(calls, [{"original": " \nanswer\n "}] * 2)


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_new_conversations_raw_prompts_and_failed_attempt_artifacts(self):
        class FakeClient:
            seen = []
            closed = []
            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass
            async def snapshot(self): return {}
            async def create(self, *args): return {"id": len(self.seen) + 1}
            async def chat(self, cid, prompt, timeout, events):
                self.seen.append((cid, prompt))
                if cid == 2: raise RuntimeError("timeout")
                return "unchanged answer"
            async def detach(self, cid): self.closed.append(cid)
        def grader(example, responses):
            return Result(bool(responses[example.prompt]), [bool(responses[example.prompt])])
        official = SimpleNamespace(read_prompt_list=lambda p: [SimpleNamespace(key=k, prompt=f"prompt {k}") for k in (1, 2)],
                                   test_instruction_following_strict=grader,
                                   test_instruction_following_loose=grader)
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(source_dir=tmp, limit=None, seed=0, output_dir=tmp,
                url=None, model="test", backend="ollama", agent_id=None,
                max_planner_depth=0, timeout=1)
            with patch("alex_bench.ifeval.load_official", return_value=(official, Path(tmp), {})), \
                 patch("alex_bench.ifeval.AlexClient", return_value=FakeClient()):
                await run(args)
            self.assertEqual(FakeClient.seen, [(1, "prompt 1"), (2, "prompt 2")])
            self.assertEqual(FakeClient.closed, [1, 2])
            summary = json.loads((Path(tmp)/"summary.json").read_text())
            self.assertEqual(summary["strict"]["prompt_accuracy"], .5)
            attempts = [json.loads(s) for s in (Path(tmp)/"attempts.jsonl").read_text().splitlines()]
            self.assertEqual(attempts[1]["error"], "RuntimeError: timeout")
            with self.assertRaises(ValueError), patch("alex_bench.ifeval.load_official", return_value=(official, Path(tmp), {})):
                await run(args)


class HarborTests(unittest.IsolatedAsyncioTestCase):
    async def test_trial_uses_attached_environment_and_records_usage(self):
        from alex_bench.terminal import AlexAgent
        from harbor.models.agent.context import AgentContext
        actions = []
        class FakeEnvironment:
            async def exec(self, command, **kwargs):
                actions.append(("exec", command))
                return SimpleNamespace(return_code=0, stdout="", stderr="")
        class FakeClient:
            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass
            async def snapshot(self): return {"status": {"version": "test"}}
            async def create(self, *args): return {"id": 77}
            async def request(self, method, path, **kwargs):
                actions.append((path, kwargs))
                return {"attached": True}
            async def chat(self, cid, prompt, timeout, events):
                actions.append(("prompt", prompt))
                events.append({"type": "llm_call", "prompt_tokens": 12, "completion_tokens": 4})
                return "done"
            async def detach(self, cid): actions.append(("detach", cid))
            async def trace(self, cid): return {"trace": []}
        with tempfile.TemporaryDirectory() as tmp, patch("alex_bench.terminal.AlexClient", return_value=FakeClient()):
            agent = AlexAgent(logs_dir=Path(tmp), model_name="test-model")
            agent.binary = Path(tmp) / "binary"
            agent.binary.write_bytes(b"test executable")
            agent.remote_dir, agent.port, agent.container = "/tmp/test", 18373, "abc123def456"
            context = AgentContext()
            await agent.run("Exact task", FakeEnvironment(), context)
            self.assertEqual(actions[0][0], "/conversations/77/agent/attach")
            self.assertIn(("prompt", "do: Exact task"), actions)
            self.assertIn(("detach", 77), actions)
            self.assertEqual(context.n_input_tokens, 12)
            self.assertEqual(context.n_output_tokens, 4)
            self.assertTrue((Path(tmp)/"events.json").exists())

            # Harbor cancels run() when its task deadline expires. Detach and
            # terminate the tool process group before letting cancellation escape.
            actions.clear()
            async def cancelled_chat(*args):
                raise asyncio.CancelledError()
            with patch.object(FakeClient, "chat", cancelled_chat):
                with self.assertRaises(asyncio.CancelledError):
                    await agent.run("Timed-out task", FakeEnvironment(), AgentContext())
            self.assertIn(("detach", 77), actions)
            cleanup = [command for kind, command in actions if kind == "exec"]
            self.assertIn('kill -KILL -- -"$pid"', cleanup[-1])
