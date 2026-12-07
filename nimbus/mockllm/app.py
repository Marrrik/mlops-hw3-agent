"""Controllable OpenAI-compatible LLM simulator for tests and failure drills (no paid calls).

Scripts are queued per namespace (header X-Nimbus-Namespace). Actions:
  {"kind": "text", "text": "...", "chunk": 8, "delay_s": 0}
  {"kind": "tool_calls", "calls": [{"name": "get_account", "arguments": "{}"}]}
  {"kind": "error", "status": 429 | 500 | 503, "retry_after": 1}
  {"kind": "hang", "seconds": 60}                  # no bytes at all
  {"kind": "partial_drop", "text": "...", "chunk": 4}  # some text, then the connection breaks
Without a script the simulator answers with a short text that cites the first document in context."""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def create_mock_app() -> FastAPI:
    app = FastAPI(title="LLM simulator")
    scripts: dict[str, deque] = defaultdict(deque)
    log: dict[str, list] = defaultdict(list)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "mock-llm", "object": "model"}]}

    @app.post("/admin/scripts/{ns}")
    async def set_script(ns: str, actions: list[dict]):
        scripts[ns] = deque(actions)
        return {"queued": len(actions)}

    @app.get("/admin/log/{ns}")
    async def get_log(ns: str):
        return log.get(ns, [])

    @app.delete("/admin/{ns}")
    async def reset(ns: str):
        scripts.pop(ns, None)
        log.pop(ns, None)
        return {"ok": True}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        ns = request.headers.get("X-Nimbus-Namespace", "default")
        entry = {"t": time.time(), "messages": body.get("messages"), "tools": [t["function"]["name"] for t in body.get("tools", [])],
                 "max_tokens": body.get("max_tokens"), "completed": False, "aborted": False}
        log[ns].append(entry)
        action = scripts[ns].popleft() if scripts[ns] else _default_action(body)
        kind = action.get("kind")
        if kind == "error":
            headers = {"Retry-After": str(action["retry_after"])} if action.get("retry_after") is not None else {}
            entry["completed"] = True
            return JSONResponse({"error": {"message": f"simulated {action['status']}"}}, status_code=action["status"],
                                headers=headers)
        prompt_tokens = len(json.dumps(body.get("messages"), ensure_ascii=False)) // 3

        async def gen():
            cid = f"chatcmpl-{uuid.uuid4().hex[:10]}"
            try:
                if kind == "hang":
                    await asyncio.sleep(action.get("seconds", 60))
                    return
                if kind == "tool_calls":
                    for i, c in enumerate(action["calls"]):
                        yield _chunk(cid, {"tool_calls": [{"index": i, "id": f"call_{i}_{uuid.uuid4().hex[:6]}",
                                                           "type": "function", "function": {"name": c["name"], "arguments": ""}}]})
                        yield _chunk(cid, {"tool_calls": [{"index": i, "function": {"arguments": c.get("arguments", "{}")}}]})
                    yield _chunk(cid, {}, finish="tool_calls")
                    out_tokens = 20
                else:
                    text = action.get("text", "")
                    n = max(int(action.get("chunk", 8)), 1)
                    for i in range(0, len(text), n):
                        if action.get("delay_s"):
                            await asyncio.sleep(action["delay_s"])
                        yield _chunk(cid, {"content": text[i:i + n]})
                    if kind == "partial_drop":
                        raise ConnectionResetError("simulated broken stream")
                    yield _chunk(cid, {}, finish="stop")
                    out_tokens = len(text) // 3
                usage = {"prompt_tokens": prompt_tokens, "completion_tokens": out_tokens,
                         "total_tokens": prompt_tokens + out_tokens}
                yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'model': 'mock-llm', 'choices': [], 'usage': usage})}\n\n"
                yield "data: [DONE]\n\n"
                entry["completed"] = True
            except (asyncio.CancelledError, GeneratorExit):
                entry["aborted"] = True
                raise

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


def _chunk(cid: str, delta: dict, finish: str | None = None) -> str:
    return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "model": "mock-llm",
                                  "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]},
                                 ensure_ascii=False) + "\n\n"


_DOC_RE = re.compile(r'<document id="([a-z0-9_]+)" version="(\d+)"')


def _default_action(body: dict) -> dict:
    msgs = body.get("messages") or []
    if msgs and msgs[-1].get("role") == "tool":
        return {"kind": "text", "text": "Готово: результат инструмента учтён."}
    last_user = next((m.get("content") or "" for m in reversed(msgs) if m.get("role") == "user"), "")
    m = _DOC_RE.search(last_user)
    cite = f" [{m.group(1)} v{m.group(2)}]" if m else ""
    return {"kind": "text", "text": f"Тестовый ответ симулятора.{cite}"}
