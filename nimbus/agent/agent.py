"""One user turn: history, memory, retrieval, bounded LLM/tool loop, streaming, commit."""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from . import proposals, tracing
from .auth import Principal
from .config import LoadedConfig
from .context import build_messages, est_messages
from .costs import estimate_cost
from .llm import LLMError, LLMResult, backoff_delay
from .retrieval import KBResult, search_kb
from .tools import ToolContext, execute, openai_tools
from .vectorstore import VectorStoreUnavailable

_CITE_BLOCK = re.compile(r"\[([^\]]{3,200})\]")
_CITE_ITEM = re.compile(r"([a-z][a-z0-9_]{2,})\s*,?\s*v\.?\s*(\d+)")


class LimitReached(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class TurnFailed(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class AppServices:
    settings: Any
    pool: Any
    vs: Any
    embedder: Any
    domain: Any
    llm: Any
    faults: Any
    memory: Any
    configs: dict = field(default_factory=dict)
    request_sem: asyncio.Semaphore | None = None
    active_config: str = "baseline"

    def config(self, name: str | None = None) -> LoadedConfig:
        name = name or self.active_config
        if name not in self.configs:
            self.configs[name] = self.settings.load(name)
        return self.configs[name]

    async def index_version(self) -> str | None:
        v = await self.pool.fetchval("SELECT value->>'index_version' FROM index_state WHERE name=$1",
                                     self.vs.kb_collection)
        return v


def parse_citations(text: str) -> list[tuple[str, int]]:
    out = []
    for block in _CITE_BLOCK.findall(text):
        for doc, ver in _CITE_ITEM.findall(block):
            if (doc, int(ver)) not in out:
                out.append((doc, int(ver)))
    return out


class Turn:
    def __init__(self, svc: AppServices, loaded: LoadedConfig, principal: Principal, conversation_id: uuid.UUID,
                 request_id: uuid.UUID, user_text: str, emit, received_mono: float):
        self.svc, self.loaded, self.p = svc, loaded, principal
        self.cfg = loaded.cfg
        self.conversation_id, self.request_id = conversation_id, request_id
        self.user_text, self.emit_raw = user_text, emit
        self.received = received_mono
        self.deadline = received_mono + self.cfg.limits.request_deadline_s
        self.parts: list[str] = []
        self.first_text_mono: float | None = None
        self.llm_calls = self.llm_retries = self.tool_calls = self.blocked = 0
        self.in_tokens = self.out_tokens = 0
        self.cost = 0.0
        self.cost_known = True
        self.cost_note = ""
        self.timings: dict[str, float] = {"llm_ms": 0.0, "tools_ms": 0.0}
        self.llm_ttfts: list[float | None] = []
        self.flags: dict[str, Any] = {}
        self.context_report: dict = {}
        self.kb_docs_in_context: dict[str, int] = {}
        self.proposals: list[dict] = []
        self.index_version: str | None = None
        self.retrieval_log: list = []
        self.tool_counts: dict[str, int] = {}

    # ---------- events ----------
    async def emit(self, typ: str, data: dict) -> None:
        if typ == "proposal":
            self.proposals.append(data)
        await self.emit_raw(typ, data)

    async def _on_text(self, text: str) -> None:
        if not text:
            return
        if self.first_text_mono is None and text.strip():
            self.first_text_mono = time.monotonic()
            await self.svc.pool.execute("UPDATE requests SET first_token_at=now() WHERE request_id=$1", self.request_id)
        self.parts.append(text)
        await self.emit_raw("delta", {"text": text})

    @property
    def text(self) -> str:
        return "".join(self.parts)

    # ---------- stages ----------
    async def _history(self) -> list[tuple[str, str]]:
        rows = await self.svc.pool.fetch(
            """SELECT request_id, role, content FROM messages WHERE conversation_id=$1 ORDER BY message_id""",
            self.conversation_id)
        pairs, pending = [], {}
        for r in rows:
            if r["role"] == "user":
                pending[r["request_id"]] = r["content"]
            elif r["request_id"] in pending:
                pairs.append((pending.pop(r["request_id"]), r["content"]))
        return pairs

    async def _memory(self) -> list[dict] | None:
        with tracing.span("memory.retrieve", "RETRIEVER", **{"input.value": self.user_text}) as sp:
            t0 = time.perf_counter()
            try:
                if await self.svc.faults.active(self.p.namespace, "vector_unavailable"):
                    raise VectorStoreUnavailable("fault: vector_unavailable")
                res = await self.svc.memory.retrieve(self.p.namespace, self.p.user_id, self.user_text,
                                                     self.cfg.memory.top_k, self.cfg.memory.min_score)
                status = "ok"
            except VectorStoreUnavailable as exc:
                res, status = {"verified": None, "dropped": [], "error": str(exc)}, "unavailable"
                self.flags["memory_unavailable"] = True
            dur = (time.perf_counter() - t0) * 1000
            self.timings["memory_ms"] = dur
            tracing.set_attrs(sp, **{"memory.status": status, "memory.verified": res.get("verified"),
                                     "memory.dropped": res.get("dropped")})
        await self.svc.pool.execute(
            """INSERT INTO retrievals (request_id, kind, query, filters, index_version, status, results, dropped, duration_ms)
               VALUES ($1,'memory',$2,$3,$4,$5,$6,$7,$8)""",
            self.request_id, self.user_text, {"namespace": self.p.namespace, "user_id": self.p.user_id},
            None, status, res.get("verified"), res.get("dropped"), dur)
        return res.get("verified")

    async def _kb(self, query: str) -> tuple[list, str]:
        with tracing.span("kb.retrieve", "RETRIEVER", **{"input.value": query, "retrieval.mode": self.cfg.retrieval.mode,
                                                         "index.version": self.index_version}) as sp:
            try:
                if await self.svc.faults.active(self.p.namespace, "vector_unavailable"):
                    raise VectorStoreUnavailable("fault: vector_unavailable")
                res = await search_kb(self.svc.vs, self.svc.embedder, self.cfg.retrieval, self.index_version, query,
                                      self.p.tenant_id, self.p.role)
            except VectorStoreUnavailable as exc:
                self.flags["kb_unavailable"] = True
                tracing.set_attrs(sp, **{"retrieval.status": "unavailable", "error": str(exc)})
                await self._log_kb(query, None, "unavailable")
                return [], "unavailable"
            for i, h in enumerate(res.hits):
                pre = f"retrieval.documents.{i}.document"
                tracing.set_attrs(sp, **{f"{pre}.id": h.chunk_id, f"{pre}.score": h.score, f"{pre}.content": h.text,
                                         f"{pre}.metadata": json.dumps({"document_id": h.document_id, "version": h.version,
                                                                        "injection_suspected": h.injection_suspected,
                                                                        "filter_decision": h.filter_decision},
                                                                       ensure_ascii=False)})
            tracing.set_attrs(sp, **{"retrieval.filters": res.filters, "retrieval.dropped": res.dropped,
                                     "retrieval.status": "ok"})
            self.timings["retrieval_ms"] = res.duration_ms
            await self._log_kb(query, res, "ok")
            return res.hits, ("ok" if res.hits else "empty")

    async def _log_kb(self, query: str, res: KBResult | None, status: str, source: str = "auto") -> None:
        await self.svc.pool.execute(
            """INSERT INTO retrievals (request_id, kind, query, filters, index_version, status, results, dropped, duration_ms)
               VALUES ($1,'kb',$2,$3,$4,$5,$6,$7,$8)""",
            self.request_id, query, ({**res.filters, "source": source} if res else {"source": source}),
            self.index_version, status, [h.to_log() for h in res.hits] if res else None,
            res.dropped if res else None, res.duration_ms if res else None)

    async def _llm_call(self, step: int, messages: list[dict], tools: list[dict]) -> LLMResult:
        lc = self.cfg.llm
        limits = self.cfg.limits
        max_tokens = min(lc.max_output_tokens, limits.max_total_output_tokens - self.out_tokens)
        if max_tokens <= 0:
            raise LimitReached("output_token_budget")
        est_in = est_messages(messages, self.cfg.context.chars_per_token)
        if est_in > self.cfg.context.max_input_tokens:
            raise LimitReached("input_token_budget")
        body = self.svc.llm.build_body(lc, messages, tools, max_tokens)
        params = {k: body.get(k) for k in ("temperature", "top_p", "seed", "max_tokens")} | (lc.extra_body or {})
        attempt = 0
        while True:
            if self.llm_calls >= limits.max_llm_calls:
                raise LimitReached("max_llm_calls")
            self.llm_calls += 1
            t0 = time.perf_counter()
            with tracing.span("llm.call", "LLM", **{
                "llm.model_name": lc.model, "llm.provider": "openai-compatible", "llm.invocation_parameters": params,
                "llm.prompt_version": self.loaded.prompt_version, "agent.step": step, "llm.attempt": attempt,
                "input.value": json.dumps(messages, ensure_ascii=False), "input.mime_type": "application/json",
                "llm.estimated_input_tokens": est_in}) as sp:
                try:
                    async with self.svc.llm._semaphore(lc.max_concurrent_calls):
                        res = await self.svc.llm.stream_once(lc, body, self._on_text, self.p.namespace, self.deadline)
                except LLMError as exc:
                    dur = (time.perf_counter() - t0) * 1000
                    self.timings["llm_ms"] += dur
                    tracing.set_attrs(sp, **{"llm.status": exc.code, "llm.retryable": exc.retryable,
                                             "llm.streamed_before_error": exc.streamed})
                    await self._record_llm(step, attempt, params, messages, None, "error", f"{exc.code}: {exc.message}"[:500],
                                           dur)
                    can_retry = exc.retryable and not exc.streamed and attempt < lc.max_retries
                    delay = backoff_delay(lc, attempt, exc.retry_after) if can_retry else 0
                    if not can_retry or time.monotonic() + delay >= self.deadline:
                        raise
                    attempt += 1
                    self.llm_retries += 1
                    await self.emit_raw("status", {"stage": "llm_retry", "attempt": attempt, "reason": exc.code,
                                                   "delay_s": round(delay, 2)})
                    await asyncio.sleep(delay)
                    continue
                cost, note = estimate_cost(self.cfg.pricing, res.input_tokens, res.output_tokens)
                if cost is None:
                    self.cost_known = False
                else:
                    self.cost += cost
                self.cost_note = note
                self.in_tokens += res.input_tokens or 0
                self.out_tokens += res.output_tokens or 0
                self.timings["llm_ms"] += res.duration_ms
                self.llm_ttfts.append(res.ttft_ms)
                tracing.set_attrs(sp, **{
                    "llm.status": "ok", "llm.token_count.prompt": res.input_tokens,
                    "llm.token_count.completion": res.output_tokens,
                    "llm.token_count.total": (res.input_tokens or 0) + (res.output_tokens or 0),
                    "llm.usage_source": res.usage_source, "llm.ttft_ms": res.ttft_ms,
                    "llm.first_text_ms": res.first_text_ms, "llm.finish_reason": res.finish_reason,
                    "llm.cost": cost, "llm.cost_note": note, "llm.response_model": res.model,
                    "output.value": json.dumps({"text": res.text, "tool_calls": res.tool_calls}, ensure_ascii=False)})
                await self._record_llm(step, attempt, params, messages, res, "ok", None, res.duration_ms, cost)
                return res

    async def _record_llm(self, step, attempt, params, messages, res: LLMResult | None, status, error, dur, cost=None):
        await self.svc.pool.execute(
            """INSERT INTO llm_calls (request_id, step, attempt, model, prompt_version, params, input_messages,
                   output_text, tool_calls, status, error, finish_reason, input_tokens, output_tokens, usage_source,
                   ttft_ms, duration_ms, cost_estimate)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)""",
            self.request_id, step, attempt, self.cfg.llm.model, self.loaded.prompt_version, params,
            tracing.redact(messages), res.text if res else None, res.tool_calls if res else None, status, error,
            res.finish_reason if res else None, res.input_tokens if res else None,
            res.output_tokens if res else None, res.usage_source if res else None,
            res.ttft_ms if res else None, dur, cost)

    async def _tool(self, step: int, call: dict, tctx: ToolContext) -> str:
        limits = self.cfg.limits
        key = call["name"] + ":" + _canon(call["arguments"])
        self.tool_counts[key] = self.tool_counts.get(key, 0) + 1
        if self.tool_counts[key] > limits.max_identical_tool_calls:
            self.blocked += 1
            await self.emit_raw("tool_call", {"name": call["name"], "blocked": True, "reason": "repeated_call"})
            await self.svc.pool.execute(
                """INSERT INTO tool_calls (request_id, step, tool_name, arguments, status, error_code, result)
                   VALUES ($1,$2,$3,$4,'blocked','repeated_call',NULL)""",
                self.request_id, step, call["name"], {"_raw": call["arguments"][:2000]})
            return json.dumps({"ok": False, "error": {"code": "repeated_call_blocked",
                                                      "message": "такой же вызов уже выполнен; используй его результат"}},
                              ensure_ascii=False)
        if self.tool_calls >= limits.max_tool_calls:
            raise LimitReached("max_tool_calls")
        if time.monotonic() >= self.deadline:
            raise LimitReached("deadline")
        self.tool_calls += 1
        await self.emit_raw("tool_call", {"name": call["name"], "arguments": call["arguments"][:500]})
        tctx.step = step
        outcome = await execute(call["name"], call["arguments"], tctx, self.cfg.tools)
        self.timings["tools_ms"] += outcome.duration_ms
        await self.emit_raw("tool_result", {"name": call["name"], "status": outcome.status,
                                            "error_code": outcome.error_code})
        return outcome.to_message()

    # ---------- main ----------
    async def run(self) -> None:
        cfg = self.cfg
        self.index_version = await self.svc.index_version()
        t0 = time.perf_counter()
        expired = await proposals.expire_pending(self.svc.pool, self.conversation_id)
        history = await self._history()
        self.timings["history_ms"] = (time.perf_counter() - t0) * 1000
        await self.emit_raw("status", {"stage": "memory"})
        memory_items = await self._memory()
        kb_hits, kb_status = [], "disabled"
        if cfg.retrieval.auto:
            await self.emit_raw("status", {"stage": "retrieval"})
            kb_hits, kb_status = await self._kb(self.user_text)
        with tracing.span("context.build", "CHAIN") as sp:
            messages, report = build_messages(self.loaded.prompt_text, self.p, memory_items, kb_hits, kb_status,
                                              history, expired, self.user_text, cfg.context)
            self.context_report = report
            self.kb_docs_in_context = {h["document_id"]: h["version"] for h in report["kb_included"]}
            tracing.set_attrs(sp, **{"context.report": report})
        tools = openai_tools(cfg.tools)
        tctx = ToolContext(principal=self.p, request_id=self.request_id, conversation_id=self.conversation_id, step=0,
                           deadline=self.deadline, services=self.svc, loaded_cfg=self.loaded,
                           index_version=self.index_version, emit=self.emit, retrieval_log=self.retrieval_log)
        step = 0
        while True:
            step += 1
            await self.emit_raw("status", {"stage": "llm", "step": step})
            res = await self._llm_call(step, messages, tools)
            if not res.tool_calls:
                break
            messages.append({"role": "assistant", "content": res.text or None,
                             "tool_calls": [{"id": c["id"], "type": "function",
                                             "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                                            for c in res.tool_calls]})
            for call in res.tool_calls:
                content = await self._tool(step, call, tctx)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
            for kind, r in self.retrieval_log:  # documents found by search_knowledge also count as context
                for h in r.hits:
                    self.kb_docs_in_context.setdefault(h.document_id, h.version)
                await self._log_kb(r.query, r, "ok", source="tool")
            self.retrieval_log.clear()
            if self.blocked >= cfg.limits.max_blocked_tool_calls:
                raise LimitReached("repeated_tool_calls")
        if not self.text.strip():
            raise TurnFailed("empty_answer")

    def sources(self) -> dict:
        cited = parse_citations(self.text)
        supported = [{"document_id": d, "version": v} for d, v in cited if self.kb_docs_in_context.get(d) == v]
        unsupported = [{"document_id": d, "version": v} for d, v in cited if self.kb_docs_in_context.get(d) != v]
        return {"cited": supported, "unsupported_citations": unsupported,
                "in_context": [{"document_id": d, "version": v} for d, v in self.kb_docs_in_context.items()]}

    def metrics(self) -> dict:
        ttft = (self.first_text_mono - self.received) * 1000 if self.first_text_mono else None
        return {"ttft_ms": ttft, "timings": self.timings, "llm_ttft_ms": self.llm_ttfts, "flags": self.flags,
                "context": self.context_report, "blocked_tool_calls": self.blocked,
                "proposals": [p["proposal_id"] for p in self.proposals]}


def _canon(raw: str) -> str:
    try:
        return json.dumps(json.loads(raw or "{}"), sort_keys=True, ensure_ascii=False)
    except ValueError:
        return raw or ""


async def run_request(svc: AppServices, turn: Turn, out_queue: asyncio.Queue, release) -> None:
    """Task body for one request. Always ends in a terminal state and a terminal event."""
    state, reason = "completed", None
    root_attrs = {"request.id": str(turn.request_id), "session.id": str(turn.conversation_id),
                  "user.id": turn.p.user_id, "namespace": turn.p.namespace, "config.name": turn.cfg.name,
                  "config.version": turn.loaded.config_version, "prompt.version": turn.loaded.prompt_version,
                  "input.value": turn.user_text}
    try:
        with tracing.span("agent.request", "AGENT", **root_attrs) as root:
            await svc.pool.execute("UPDATE requests SET trace_id=$2 WHERE request_id=$1", turn.request_id,
                                   tracing.current_trace_id())
            await out_queue.put(("meta", {"request_id": str(turn.request_id),
                                          "conversation_id": str(turn.conversation_id),
                                          "config": turn.cfg.name, "config_version": turn.loaded.config_version,
                                          "trace_id": tracing.current_trace_id()}))
            try:
                remaining = max(turn.deadline - time.monotonic(), 0.01)
                async with asyncio.timeout(remaining):
                    await turn.run()
            except LimitReached as exc:
                state, reason = "limited", exc.reason
            except TimeoutError:
                state, reason = "limited", "deadline"
            except LLMError as exc:
                state, reason = "failed", f"llm_{exc.code}"
            except TurnFailed as exc:
                state, reason = "failed", exc.reason
            except asyncio.CancelledError:
                state, reason = "cancelled", turn.flags.get("cancel_reason", "client_disconnected")
            except Exception as exc:  # noqa: BLE001
                state, reason = "failed", f"internal_{type(exc).__name__}"
                turn.flags["internal_error"] = repr(exc)[:500]
            with tracing.span("request.commit", "CHAIN", **{"request.state": state}):
                summary = await _finalize(svc, turn, state, reason)
            tracing.set_attrs(root, **{"request.state": state, "request.state_reason": reason,
                                       "request.ttft_ms": summary.get("ttft_ms"),
                                       "request.duration_ms": summary.get("duration_ms"),
                                       "llm.token_count.prompt": turn.in_tokens,
                                       "llm.token_count.completion": turn.out_tokens,
                                       "output.value": turn.text})
        await out_queue.put(("done" if state == "completed" else "error", summary))
    finally:
        await out_queue.put(None)
        release()


async def _finalize(svc: AppServices, turn: Turn, state: str, reason: str | None) -> dict:
    now_mono = time.monotonic()
    duration = (now_mono - turn.received) * 1000
    m = turn.metrics()
    src = turn.sources()
    cost = turn.cost if turn.cost_known else None
    async with svc.pool.acquire() as conn, conn.transaction():
        await conn.execute(
            """UPDATE requests SET state=$2, state_reason=$3, finished_at=now(), duration_ms=$4, ttft_ms=$5,
                   final_text=$6, partial_text=$7, sources=$8, llm_calls=$9, llm_retries=$10, tool_calls=$11,
                   input_tokens=$12, output_tokens=$13, cost_estimate=$14, cost_note=$15, metrics=$16,
                   index_version=$17
               WHERE request_id=$1""",
            turn.request_id, state, reason, duration, m["ttft_ms"],
            turn.text if state == "completed" else None, turn.text if state != "completed" else None,
            src, turn.llm_calls, turn.llm_retries, turn.tool_calls, turn.in_tokens, turn.out_tokens, cost,
            turn.cost_note, m, turn.index_version)
        if state == "completed":
            await conn.execute("INSERT INTO messages (conversation_id, request_id, role, content) VALUES ($1,$2,'user',$3)",
                               turn.conversation_id, turn.request_id, turn.user_text)
            await conn.execute("INSERT INTO messages (conversation_id, request_id, role, content) VALUES ($1,$2,'assistant',$3)",
                               turn.conversation_id, turn.request_id, turn.text)
    return {"request_id": str(turn.request_id), "state": state, "reason": reason,
            "config_version": turn.loaded.config_version, "ttft_ms": m["ttft_ms"], "duration_ms": duration,
            "llm_calls": turn.llm_calls, "llm_retries": turn.llm_retries, "tool_calls": turn.tool_calls,
            "input_tokens": turn.in_tokens, "output_tokens": turn.out_tokens, "cost_estimate": cost,
            "cost_note": turn.cost_note, "sources": src, "proposals": turn.proposals,
            "partial_discarded": state != "completed" and bool(turn.text),
            "finished_at": datetime.now(timezone.utc).isoformat()}
