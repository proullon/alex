"""Alex HTTP client. Streaming preserves intermediate events and server deadlines."""
import json
import os
from pathlib import Path

import httpx


def token():
    if "ALEX_TOKEN" in os.environ:
        return os.environ["ALEX_TOKEN"].strip()
    path = Path.home() / ".config/alex/token"
    return path.read_text().strip() if path.exists() else ""


class AlexClient:
    def __init__(self, url=None, transport=None):
        credential = token()
        self.http = httpx.AsyncClient(
            base_url=(url or os.getenv("ALEX_URL", "http://127.0.0.1:8080")).rstrip("/"),
            headers={"Authorization": f"Bearer {credential}"} if credential else {},
            timeout=30, transport=transport,
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.http.aclose()

    async def request(self, method, path, **kwargs):
        response = await self.http.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json()

    async def snapshot(self):
        return {name: await self.request("GET", f"/{name}")
                for name in ("status", "config", "agents")}

    async def create(self, title, backend, model, agent_id=None, max_planner_depth=0):
        return await self.request("POST", "/conversations", json={
            "title": title, "backend": backend, "model": model,
            "agent_id": agent_id, "max_planner_depth": max_planner_depth,
        })

    async def chat(self, conversation_id, prompt, timeout, events):
        reply = None
        async with self.http.stream(
            "POST", "/chat/stream", json={"conversation_id": conversation_id,
                "content": prompt, "timeout_secs": timeout, "cancel_on_disconnect": True},
            timeout=httpx.Timeout(timeout + 30, connect=10),
        ) as response:
            response.raise_for_status()
            data = []
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    data.append(line[5:].lstrip(" "))
                elif not line and data:
                    event = json.loads("\n".join(data))
                    data.clear()
                    events.append(event)
                    if event.get("type") == "error":
                        raise RuntimeError(event.get("message", "Alex error"))
                    if event.get("type") == "reply":
                        reply = event["content"]
        if reply is None:
            raise RuntimeError("Alex stream ended without a reply")
        return reply

    async def detach(self, conversation_id):
        return await self.request("POST", f"/conversations/{conversation_id}/agent/stop")

    async def trace(self, conversation_id):
        return await self.request("GET", f"/conversations/{conversation_id}/trace")
