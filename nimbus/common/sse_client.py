"""Minimal client for the agent API (used by the CLI, tests, eval and load scripts)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import httpx


@dataclass
class ChatResult:
    status_code: int
    request_id: str | None = None
    text: str = ""
    events: list = field(default_factory=list)
    done: dict | None = None
    error: dict | None = None
    http_error: dict | None = None
    client_ttft_ms: float | None = None   # first non-empty text delta seen by the client
    total_ms: float | None = None
    proposals: list = field(default_factory=list)
    tool_events: list = field(default_factory=list)

    @property
    def state(self) -> str:
        if self.done:
            return self.done.get("state", "completed")
        if self.error:
            return self.error.get("state", "failed")
        return f"http_{self.status_code}"


def _parse(buf_lines):
    event, data = "message", []
    for line in buf_lines:
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
    return event, json.loads("\n".join(data)) if data else {}


def _handle(res: ChatResult, event: str, data: dict, t0: float):
    res.events.append({"event": event, "data": data, "t_ms": round((time.perf_counter() - t0) * 1000, 1)})
    if event == "meta":
        res.request_id = data.get("request_id")
    elif event == "delta":
        if res.client_ttft_ms is None and data.get("text", "").strip():
            res.client_ttft_ms = (time.perf_counter() - t0) * 1000
        res.text += data.get("text", "")
    elif event == "done":
        res.done = data
    elif event == "error":
        res.error = data
    elif event == "proposal":
        res.proposals.append(data)
    elif event in ("tool_call", "tool_result"):
        res.tool_events.append({"event": event, **data})


def send_message(client: httpx.Client, base: str, token: str, cid: str, text: str, idem: str | None = None,
                 headers: dict | None = None, timeout: float = 180, stop_after_events: int | None = None,
                 on_event=None) -> ChatResult:
    h = {"Authorization": f"Bearer {token}", **(headers or {})}
    body = {"text": text} | ({"idempotency_key": idem} if idem else {})
    t0 = time.perf_counter()
    with client.stream("POST", f"{base}/v1/conversations/{cid}/messages", json=body, headers=h, timeout=timeout) as r:
        res = ChatResult(status_code=r.status_code, request_id=r.headers.get("X-Request-Id"))
        if r.status_code != 200:
            r.read()
            try:
                res.http_error = r.json()
            except ValueError:
                res.http_error = {"raw": r.text[:300]}
            res.total_ms = (time.perf_counter() - t0) * 1000
            return res
        buf: list[str] = []
        n = 0
        for line in r.iter_lines():
            if line == "":
                if buf and not all(x.startswith(":") for x in buf):
                    ev, data = _parse(buf)
                    _handle(res, ev, data, t0)
                    n += 1
                    if on_event:
                        on_event(ev, data)
                    if stop_after_events and n >= stop_after_events:
                        break  # simulate the client going away
                buf = []
            else:
                buf.append(line)
    res.total_ms = (time.perf_counter() - t0) * 1000
    return res


async def asend_message(client: httpx.AsyncClient, base: str, token: str, cid: str, text: str,
                        idem: str | None = None, headers: dict | None = None, timeout: float = 180) -> ChatResult:
    h = {"Authorization": f"Bearer {token}", **(headers or {})}
    body = {"text": text} | ({"idempotency_key": idem} if idem else {})
    t0 = time.perf_counter()
    async with client.stream("POST", f"{base}/v1/conversations/{cid}/messages", json=body, headers=h,
                             timeout=timeout) as r:
        res = ChatResult(status_code=r.status_code, request_id=r.headers.get("X-Request-Id"))
        if r.status_code != 200:
            await r.aread()
            try:
                res.http_error = r.json()
            except ValueError:
                res.http_error = {"raw": r.text[:300]}
            res.total_ms = (time.perf_counter() - t0) * 1000
            return res
        buf: list[str] = []
        async for line in r.aiter_lines():
            if line == "":
                if buf and not all(x.startswith(":") for x in buf):
                    ev, data = _parse(buf)
                    _handle(res, ev, data, t0)
                buf = []
            else:
                buf.append(line)
    res.total_ms = (time.perf_counter() - t0) * 1000
    return res


class AgentAPI:
    """Thin sync wrapper over the REST endpoints."""

    def __init__(self, base: str, token: str, client: httpx.Client | None = None, admin_token: str | None = None):
        self.base, self.token, self.admin_token = base.rstrip("/"), token, admin_token
        self.c = client or httpx.Client(timeout=60)

    @property
    def h(self):
        return {"Authorization": f"Bearer {self.token}"}

    def new_conversation(self, title: str | None = None) -> str:
        r = self.c.post(f"{self.base}/v1/conversations", json={"title": title}, headers=self.h)
        r.raise_for_status()
        return r.json()["conversation_id"]

    def chat(self, cid: str, text: str, idem: str | None = None, config: str | None = None, **kw) -> ChatResult:
        headers = {}
        if config:
            headers = {"X-Agent-Config": config, "X-Admin-Token": self.admin_token or ""}
        return send_message(self.c, self.base, self.token, cid, text, idem, headers=headers, **kw)

    def remember(self, key, value):
        return self.c.post(f"{self.base}/v1/memory", json={"memory_key": key, "value": value}, headers=self.h)

    def update_memory(self, key, value):
        return self.c.put(f"{self.base}/v1/memory/{key}", json={"value": value}, headers=self.h)

    def delete_memory(self, key):
        return self.c.delete(f"{self.base}/v1/memory/{key}", headers=self.h)

    def memory(self):
        return self.c.get(f"{self.base}/v1/memory", headers=self.h)

    def proposals(self, cid):
        return self.c.get(f"{self.base}/v1/conversations/{cid}/proposals", headers=self.h)

    def confirm(self, proposal_id, sha, idem):
        return self.c.post(f"{self.base}/v1/proposals/{proposal_id}/confirm",
                           json={"content_sha256": sha, "idempotency_key": idem}, headers=self.h)

    def request(self, rid):
        return self.c.get(f"{self.base}/v1/requests/{rid}", headers=self.h)

    def messages(self, cid):
        return self.c.get(f"{self.base}/v1/conversations/{cid}/messages", headers=self.h)
