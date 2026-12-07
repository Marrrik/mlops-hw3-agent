"""OpenAI-compatible streaming chat client with bounded retries, timeouts and usage accounting."""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field

import httpx

from .config import LLMConfig


class LLMError(Exception):
    def __init__(self, code: str, message: str = "", retryable: bool = False, retry_after: float | None = None,
                 streamed: bool = False):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.retryable, self.retry_after, self.streamed = \
            code, message, retryable, retry_after, streamed


@dataclass
class LLMResult:
    text: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    usage_source: str = "provider"
    ttft_ms: float | None = None        # first chunk of any kind from the provider
    first_text_ms: float | None = None  # first non-empty content delta
    duration_ms: float = 0.0
    model: str | None = None


class LLMClient:
    def __init__(self, base_url: str, api_key: str, transport: httpx.AsyncBaseTransport | None = None,
                 namespace_header: bool = True):
        self.base_url = base_url.rstrip("/")
        self._key = api_key
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=None, transport=transport,
                                        limits=httpx.Limits(max_connections=64, max_keepalive_connections=16))
        self.namespace_header = namespace_header
        self._sem: asyncio.Semaphore | None = None
        self._sem_size = 0

    def _semaphore(self, n: int) -> asyncio.Semaphore:
        if self._sem is None or self._sem_size != n:
            self._sem, self._sem_size = asyncio.Semaphore(n), n
        return self._sem

    def _headers(self, namespace: str | None) -> dict:
        h = {"Content-Type": "application/json"}
        if self._key:
            h["Authorization"] = f"Bearer {self._key}"
        if namespace and self.namespace_header:
            h["X-Nimbus-Namespace"] = namespace  # used only by the local simulator to pick a script
        return h

    async def models(self) -> list[str]:
        r = await self.client.get("/models", headers=self._headers(None), timeout=5)
        r.raise_for_status()
        return [m["id"] for m in r.json().get("data", [])]

    def build_body(self, cfg: LLMConfig, messages: list[dict], tools: list[dict] | None, max_tokens: int) -> dict:
        body = {"model": cfg.model, "messages": messages, "stream": True,
                "stream_options": {"include_usage": True}, "temperature": cfg.temperature, "top_p": cfg.top_p,
                "max_tokens": max_tokens}
        if cfg.seed is not None:
            body["seed"] = cfg.seed
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        body.update(cfg.extra_body or {})
        return body

    async def stream_once(self, cfg: LLMConfig, body: dict, on_text, namespace: str | None,
                          deadline: float) -> LLMResult:
        """One HTTP call. Raises LLMError; `streamed=True` on the error means text already reached the user."""
        res = LLMResult()
        t0 = time.monotonic()
        tool_acc: dict[int, dict] = {}
        streamed = False
        remaining = deadline - t0
        if remaining <= 0:
            raise LLMError("deadline_exceeded", "no time left for an LLM call")
        call_budget = min(cfg.call_timeout_s, remaining)
        timeout = httpx.Timeout(connect=cfg.connect_timeout_s, read=cfg.first_token_timeout_s, write=10, pool=5)
        try:
            async with asyncio.timeout(call_budget):
                async with self.client.stream("POST", "/chat/completions", json=body,
                                              headers=self._headers(namespace), timeout=timeout) as resp:
                    if resp.status_code != 200:
                        raw = (await resp.aread()).decode("utf-8", "replace")[:500]
                        ra = resp.headers.get("Retry-After")
                        retry_after = float(ra) if ra and ra.replace(".", "", 1).isdigit() else None
                        if resp.status_code == 429:
                            raise LLMError("rate_limited", raw, True, retry_after)
                        if resp.status_code >= 500:
                            raise LLMError("provider_5xx", f"{resp.status_code} {raw}", True, retry_after)
                        raise LLMError("provider_4xx", f"{resp.status_code} {raw}", False)
                    first = True
                    lines = resp.aiter_lines()
                    while True:
                        wait = cfg.first_token_timeout_s if first else cfg.idle_timeout_s
                        try:
                            line = await asyncio.wait_for(lines.__anext__(), timeout=wait)
                        except StopAsyncIteration:
                            break
                        except asyncio.TimeoutError:
                            raise LLMError("first_token_timeout" if first else "stream_idle_timeout",
                                           f"no data for {wait}s", not streamed, None, streamed)
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        if first:
                            res.ttft_ms = (time.monotonic() - t0) * 1000
                            first = False
                        try:
                            chunk = json.loads(data)
                        except ValueError:
                            raise LLMError("bad_stream", data[:200], not streamed, None, streamed)
                        if chunk.get("error"):
                            raise LLMError("provider_stream_error", str(chunk["error"])[:300], not streamed, None,
                                           streamed)
                        res.model = chunk.get("model") or res.model
                        if chunk.get("usage"):
                            res.input_tokens = chunk["usage"].get("prompt_tokens")
                            res.output_tokens = chunk["usage"].get("completion_tokens")
                        for ch in chunk.get("choices") or []:
                            delta = ch.get("delta") or {}
                            text = delta.get("content")
                            if text:
                                if res.first_text_ms is None:
                                    res.first_text_ms = (time.monotonic() - t0) * 1000
                                res.text += text
                                streamed = True
                                await on_text(text)
                            for tc in delta.get("tool_calls") or []:
                                acc = tool_acc.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                                if tc.get("id"):
                                    acc["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    acc["name"] += fn["name"]
                                if fn.get("arguments"):
                                    acc["arguments"] += fn["arguments"]
                            if ch.get("finish_reason"):
                                res.finish_reason = ch["finish_reason"]
        except LLMError:
            raise
        except TimeoutError as exc:
            raise LLMError("call_timeout", f"LLM call exceeded {call_budget:.1f}s", not streamed, None, streamed) from exc
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise LLMError("connect_error", type(exc).__name__, True) from exc
        except httpx.ReadTimeout as exc:
            raise LLMError("first_token_timeout", "read timeout", not streamed, None, streamed) from exc
        except (httpx.RemoteProtocolError, httpx.ReadError) as exc:
            raise LLMError("stream_broken", type(exc).__name__, not streamed, None, streamed) from exc
        res.tool_calls = [{"id": v["id"] or f"call_{i}", "name": v["name"], "arguments": v["arguments"]}
                          for i, v in sorted(tool_acc.items())]
        res.duration_ms = (time.monotonic() - t0) * 1000
        if res.input_tokens is None:
            res.usage_source = "estimated"
            res.input_tokens = max(1, len(json.dumps(body["messages"], ensure_ascii=False)) // 3)
            res.output_tokens = max(0, (len(res.text) + sum(len(t["arguments"]) for t in res.tool_calls)) // 3)
        return res

    async def close(self):
        await self.client.aclose()


def backoff_delay(cfg: LLMConfig, attempt: int, retry_after: float | None) -> float:
    if retry_after is not None:
        return min(retry_after, cfg.backoff_max_s)
    return min(cfg.backoff_base_s * (2 ** attempt), cfg.backoff_max_s) * (0.5 + random.random() / 2)
