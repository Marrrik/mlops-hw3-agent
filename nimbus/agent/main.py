"""HTTP API of the support agent (FastAPI). Streaming via SSE."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from . import proposals, tracing
from .agent import AppServices, Turn, run_request
from .auth import Principal, is_admin, load_identities, resolve, seed_principals
from .config import Settings
from .domain_client import DomainClient
from .embeddings import embedder_slug, make_embedder
from .faults import Faults
from .indexer import index_corpus, read_corpus
from .llm import LLMClient
from .memory import MemoryError_, MemoryService
from .vectorstore import VectorStore
from ..common.db import create_pool

log = logging.getLogger("nimbus.agent")
SCHEMA_SQL = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")


class MessageIn(BaseModel):
    text: str = Field(min_length=1)
    idempotency_key: str | None = Field(default=None, max_length=128)


class ConfirmIn(BaseModel):
    content_sha256: str = Field(min_length=64, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=128)


class MemoryIn(BaseModel):
    memory_key: str
    value: str


class MemoryUpdate(BaseModel):
    value: str


def sse_line(typ: str, data: dict) -> str:
    return f"event: {typ}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def create_app(settings: Settings | None = None, llm_transport=None, domain_transport=None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        tracing.setup("nimbus-agent", settings.traces_dir, settings.otlp_endpoint)
        loaded = settings.load(settings.agent_config)
        pool = await create_pool(settings.database_url, settings.db_schema, max_size=20)
        async with pool.acquire() as conn:
            await conn.execute("SELECT pg_advisory_lock(424242)")
            try:
                await conn.execute(SCHEMA_SQL)
            finally:
                await conn.execute("SELECT pg_advisory_unlock(424242)")
        icfg = loaded.cfg.index
        embedder = await asyncio.to_thread(make_embedder, icfg.embedding_provider, icfg.embedding_model,
                                           settings.embedding_cache)
        vs = VectorStore(settings.qdrant_url, settings.qdrant_prefix,
                         embedder_slug(icfg.embedding_provider, icfg.embedding_model), embedder.dim)
        try:
            await vs.ensure_collections()
        except Exception as exc:  # the app still starts; health shows the dependency as down
            log.warning("qdrant not ready at startup: %s", exc)
        faults = Faults(pool)
        svc = AppServices(settings=settings, pool=pool, vs=vs, embedder=embedder,
                          domain=DomainClient(settings.domain_url, settings.domain_service_token,
                                              transport=domain_transport),
                          llm=LLMClient(settings.llm_base_url, settings.llm_api_key, transport=llm_transport),
                          faults=faults, memory=MemoryService(pool, vs, embedder, faults),
                          active_config=settings.agent_config)
        svc.configs[loaded.name] = loaded
        svc.request_sem = asyncio.Semaphore(loaded.cfg.limits.max_concurrent_requests)
        if settings.user_tokens:
            await seed_principals(pool, "default", load_identities(settings.state_path), settings.user_tokens)
        await pool.execute("INSERT INTO releases (action, config_name, config_version, app_version) VALUES ('start',$1,$2,$3)",
                           loaded.name, loaded.config_version, settings.app_version)
        app.state.svc = svc
        app.state.tasks = {}
        yield
        for task, _ in list(app.state.tasks.values()):
            task.cancel()
        await asyncio.sleep(0.2)
        tracing.flush()
        await svc.llm.close()
        await svc.domain.close()
        await vs.close()
        await pool.close()

    app = FastAPI(title="NimbusDesk support agent", version=settings.app_version, lifespan=lifespan)

    def svc_of(request: Request) -> AppServices:
        return request.app.state.svc

    async def principal(request: Request, authorization: str | None = Header(default=None)) -> Principal:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, {"code": "unauthenticated"})
        p = await resolve(svc_of(request).pool, authorization[7:].strip())
        if p is None:
            raise HTTPException(401, {"code": "unauthenticated"})
        return p

    def admin(x_admin_token: str | None = Header(default=None)) -> None:
        if not is_admin(x_admin_token, settings.admin_token):
            raise HTTPException(403, {"code": "admin_only"})

    async def own_conversation(svc: AppServices, p: Principal, cid: str):
        try:
            cid_u = uuid.UUID(cid)
        except ValueError:
            raise HTTPException(404, {"code": "conversation_not_found"})
        row = await svc.pool.fetchrow("SELECT * FROM conversations WHERE conversation_id=$1", cid_u)
        if row is None or row["namespace"] != p.namespace or row["user_id"] != p.user_id:
            raise HTTPException(404, {"code": "conversation_not_found"})
        return row

    # ------------------------------------------------------------------ health
    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/health/deps")
    async def health_deps(request: Request):
        svc = svc_of(request)
        out = {}
        t = time.perf_counter()
        try:
            await svc.pool.fetchval("SELECT 1")
            out["postgres"] = {"ok": True}
        except Exception as exc:
            out["postgres"] = {"ok": False, "error": type(exc).__name__}
        out["qdrant"] = {"ok": await svc.vs.ping()}
        if out["qdrant"]["ok"]:
            try:
                out["qdrant"]["kb_points"] = await svc.vs.count_kb()
            except Exception:
                pass
        out["domain"] = {"ok": await svc.domain.health()}
        idx = await svc.index_version() if out["postgres"]["ok"] else None
        out["index"] = {"ok": idx is not None, "index_version": idx}
        llm = {"base_url": settings.llm_base_url, "model": svc.config().cfg.llm.model}
        try:
            models = await asyncio.wait_for(svc.llm.models(), 6)
            llm.update(ok=svc.config().cfg.llm.model in models, served_models=models)
        except Exception as exc:
            llm.update(ok=False, error=type(exc).__name__)
        required_ok = all(out[k]["ok"] for k in ("postgres", "qdrant", "domain"))
        body = {"status": "ok" if required_ok else "degraded", "required": out, "llm": llm,
                "config": svc.config().name, "config_version": svc.config().config_version,
                "app_version": settings.app_version, "ms": round((time.perf_counter() - t) * 1000, 1)}
        return JSONResponse(body, status_code=200 if required_ok else 503)

    # ------------------------------------------------------------------ user API
    @app.get("/v1/me")
    async def me(p: Principal = Depends(principal)):
        return {"user_id": p.user_id, "role": p.role, "namespace": p.namespace}

    @app.post("/v1/conversations", status_code=201)
    async def new_conversation(request: Request, p: Principal = Depends(principal), body: dict = Body(default={})):
        cid = uuid.uuid4()
        await svc_of(request).pool.execute(
            "INSERT INTO conversations (conversation_id, namespace, user_id, tenant_id, title) VALUES ($1,$2,$3,$4,$5)",
            cid, p.namespace, p.user_id, p.tenant_id, (body or {}).get("title"))
        return {"conversation_id": str(cid)}

    @app.get("/v1/conversations")
    async def list_conversations(request: Request, p: Principal = Depends(principal)):
        rows = await svc_of(request).pool.fetch(
            "SELECT conversation_id, title, created_at FROM conversations WHERE namespace=$1 AND user_id=$2 ORDER BY created_at",
            p.namespace, p.user_id)
        return [{"conversation_id": str(r["conversation_id"]), "title": r["title"],
                 "created_at": r["created_at"].isoformat()} for r in rows]

    @app.get("/v1/conversations/{cid}/messages")
    async def conversation_messages(cid: str, request: Request, p: Principal = Depends(principal)):
        svc = svc_of(request)
        conv = await own_conversation(svc, p, cid)
        rows = await svc.pool.fetch("SELECT role, content, request_id, created_at FROM messages WHERE conversation_id=$1 "
                                    "ORDER BY message_id", conv["conversation_id"])
        reqs = await svc.pool.fetch("SELECT request_id, state, state_reason, config_version, started_at FROM requests "
                                    "WHERE conversation_id=$1 ORDER BY started_at", conv["conversation_id"])
        return {"messages": [{"role": r["role"], "content": r["content"], "request_id": str(r["request_id"])} for r in rows],
                "requests": [{"request_id": str(r["request_id"]), "state": r["state"], "reason": r["state_reason"],
                              "config_version": r["config_version"]} for r in reqs]}

    @app.get("/v1/conversations/{cid}/proposals")
    async def conversation_proposals(cid: str, request: Request, p: Principal = Depends(principal)):
        svc = svc_of(request)
        conv = await own_conversation(svc, p, cid)
        return await proposals.list_for_conversation(svc.pool, conv["conversation_id"])

    @app.post("/v1/proposals/{proposal_id}/confirm")
    async def confirm_proposal(proposal_id: str, body: ConfirmIn, request: Request, p: Principal = Depends(principal)):
        svc = svc_of(request)
        with tracing.span("proposal.confirm", "TOOL", **{"tool.name": "create_ticket", "proposal.id": proposal_id,
                                                         "user.id": p.user_id}) as sp:
            t0 = time.perf_counter()
            status, res = await proposals.confirm(svc.pool, svc.domain, p, proposal_id, body.content_sha256,
                                                  body.idempotency_key, time.monotonic() + 30)
            tracing.set_attrs(sp, **{"tool.status": status, "output.value": res})
        await svc.pool.execute(
            """INSERT INTO tool_calls (request_id, step, tool_name, arguments, status, error_code, result, duration_ms)
               VALUES (NULL, 0, 'create_ticket', $1, $2, $3, $4, $5)""",
            {"mode": "confirmed_by_user", "proposal_id": proposal_id, "idempotency_key": body.idempotency_key,
             "namespace": p.namespace, "user_id": p.user_id},
            "ok" if status in (200, 201) else "rejected", res.get("code"), res, (time.perf_counter() - t0) * 1000)
        return JSONResponse(res, status_code=status)

    @app.get("/v1/requests/{rid}")
    async def get_request(rid: str, request: Request, p: Principal = Depends(principal)):
        row = await _own_request(svc_of(request), p, rid)
        return _request_public(row)

    @app.post("/v1/requests/{rid}/cancel")
    async def cancel_request(rid: str, request: Request, p: Principal = Depends(principal)):
        row = await _own_request(svc_of(request), p, rid)
        entry = request.app.state.tasks.get(str(row["request_id"]))
        if row["state"] != "running" or entry is None:
            return JSONResponse({"code": "not_running", "state": row["state"]}, status_code=409)
        task, turn = entry
        turn.flags["cancel_reason"] = "cancelled_by_user"
        task.cancel()
        return {"status": "cancelling"}

    async def _own_request(svc, p, rid):
        try:
            rid_u = uuid.UUID(rid)
        except ValueError:
            raise HTTPException(404, {"code": "request_not_found"})
        row = await svc.pool.fetchrow("SELECT * FROM requests WHERE request_id=$1", rid_u)
        if row is None or row["namespace"] != p.namespace or row["user_id"] != p.user_id:
            raise HTTPException(404, {"code": "request_not_found"})
        return row

    @app.post("/v1/conversations/{cid}/messages")
    async def post_message(cid: str, body: MessageIn, request: Request, p: Principal = Depends(principal),
                           x_agent_config: str | None = Header(default=None),
                           x_admin_token: str | None = Header(default=None)):
        received = time.monotonic()
        svc = svc_of(request)
        conv = await own_conversation(svc, p, cid)
        cfg_name = svc.active_config
        if x_agent_config:
            if not is_admin(x_admin_token, settings.admin_token):
                raise HTTPException(403, {"code": "config_override_admin_only"})
            cfg_name = x_agent_config
        try:
            loaded = svc.config(cfg_name)
        except (FileNotFoundError, ValueError):
            raise HTTPException(400, {"code": "unknown_config"})
        limits = loaded.cfg.limits
        if len(body.text) > limits.max_user_message_chars:
            raise HTTPException(413, {"code": "message_too_long", "max_chars": limits.max_user_message_chars})
        input_sha = hashlib.sha256(body.text.encode()).hexdigest()
        attempt, retry_of = 1, None
        if body.idempotency_key:
            key_row = await svc.pool.fetchrow(
                "SELECT * FROM request_keys WHERE namespace=$1 AND user_id=$2 AND conversation_id=$3 AND idempotency_key=$4",
                p.namespace, p.user_id, conv["conversation_id"], body.idempotency_key)
            if key_row:
                if key_row["input_sha256"] != input_sha:
                    raise HTTPException(409, {"code": "idempotency_key_reused_with_different_text"})
                prev = await svc.pool.fetchrow("SELECT * FROM requests WHERE request_id=$1", key_row["latest_request_id"])
                if prev["state"] == "running":
                    raise HTTPException(409, {"code": "request_in_progress", "request_id": str(prev["request_id"])})
                if prev["state"] == "completed":
                    return StreamingResponse(_replay(prev), media_type="text/event-stream")
                attempt, retry_of = prev["attempt"] + 1, prev["request_id"]

        sem = svc.request_sem
        try:
            await asyncio.wait_for(sem.acquire(), timeout=limits.queue_timeout_s)
        except asyncio.TimeoutError:
            return JSONResponse({"code": "overloaded", "message": "слишком много одновременных запросов"},
                                status_code=429, headers={"Retry-After": "2"})
        released = False

        def release():
            nonlocal released
            if not released:
                released = True
                sem.release()

        rid = uuid.uuid4()
        try:
            async with svc.pool.acquire() as conn, conn.transaction():
                await conn.execute(
                    """INSERT INTO requests (request_id, conversation_id, namespace, user_id, idempotency_key, attempt,
                           retry_of, input_text, input_sha256, state, config_name, config_version, prompt_version,
                           tool_schema_version, app_version, model)
                       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,'running',$10,$11,$12,$13,$14,$15)""",
                    rid, conv["conversation_id"], p.namespace, p.user_id, body.idempotency_key, attempt, retry_of,
                    body.text, input_sha, loaded.name, loaded.config_version, loaded.prompt_version,
                    _tool_version(), settings.app_version, loaded.cfg.llm.model)
                if body.idempotency_key:
                    await conn.execute(
                        """INSERT INTO request_keys (namespace, user_id, conversation_id, idempotency_key, input_sha256,
                               latest_request_id) VALUES ($1,$2,$3,$4,$5,$6)
                           ON CONFLICT (namespace, user_id, conversation_id, idempotency_key)
                           DO UPDATE SET latest_request_id = EXCLUDED.latest_request_id""",
                        p.namespace, p.user_id, conv["conversation_id"], body.idempotency_key, input_sha, rid)
        except Exception as exc:
            release()
            if "requests_one_running" in str(exc):
                return JSONResponse({"code": "conversation_busy",
                                     "message": "в этом диалоге уже выполняется запрос; дождитесь его завершения"},
                                    status_code=409)
            raise

        queue: asyncio.Queue = asyncio.Queue()

        async def emit(typ, data):
            await queue.put((typ, data))

        turn = Turn(svc, loaded, p, conv["conversation_id"], rid, body.text, emit, received)
        task = asyncio.create_task(run_request(svc, turn, queue, release))
        request.app.state.tasks[str(rid)] = (task, turn)
        task.add_done_callback(lambda _t: request.app.state.tasks.pop(str(rid), None))

        async def stream():
            terminal = False
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=1.0)
                    except asyncio.TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if item is None:
                        terminal = True
                        break
                    yield sse_line(*item)
            finally:
                if not terminal and not task.done():
                    turn.flags.setdefault("cancel_reason", "client_disconnected")
                    task.cancel()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"X-Request-Id": str(rid), "Cache-Control": "no-cache"})

    async def _replay(prev):
        yield sse_line("meta", {"request_id": str(prev["request_id"]), "replayed": True,
                                "config_version": prev["config_version"]})
        yield sse_line("delta", {"text": prev["final_text"], "replayed": True})
        yield sse_line("done", {"request_id": str(prev["request_id"]), "state": "completed", "replayed": True,
                                "sources": prev["sources"]})

    # ------------------------------------------------------------------ memory
    @app.get("/v1/memory")
    async def memory_list(request: Request, p: Principal = Depends(principal)):
        return [f.as_dict() for f in await svc_of(request).memory.list(p.namespace, p.user_id)]

    @app.post("/v1/memory", status_code=201)
    async def memory_create(body: MemoryIn, request: Request, p: Principal = Depends(principal)):
        try:
            fact, idx = await svc_of(request).memory.remember(p.namespace, p.user_id, body.memory_key, body.value)
        except MemoryError_ as exc:
            raise HTTPException(exc.status, {"code": exc.code, "message": str(exc)})
        return {**fact.as_dict(), "index": idx}

    @app.put("/v1/memory/{key}")
    async def memory_update(key: str, body: MemoryUpdate, request: Request, p: Principal = Depends(principal)):
        try:
            fact, idx = await svc_of(request).memory.update(p.namespace, p.user_id, key, body.value)
        except MemoryError_ as exc:
            raise HTTPException(exc.status, {"code": exc.code, "message": str(exc)})
        return {**fact.as_dict(), "index": idx}

    @app.delete("/v1/memory/{key}")
    async def memory_delete(key: str, request: Request, p: Principal = Depends(principal)):
        try:
            fact, idx = await svc_of(request).memory.delete(p.namespace, p.user_id, key)
        except MemoryError_ as exc:
            raise HTTPException(exc.status, {"code": exc.code, "message": str(exc)})
        return {**fact.as_dict(), "index": idx}

    # ------------------------------------------------------------------ admin (tests, eval, ops)
    @app.post("/admin/seed", dependencies=[Depends(admin)])
    async def admin_seed(request: Request, body: dict = Body(default={})):
        svc = svc_of(request)
        corpus = Path((body or {}).get("corpus_path") or (Path(settings.configs_dir).parent / svc.config().cfg.index.corpus_path))
        report = await index_corpus(svc.pool, svc.vs, svc.embedder, svc.config().cfg.index, read_corpus(corpus))
        report["principals"] = await seed_principals(svc.pool, "default", load_identities(settings.state_path),
                                                     settings.user_tokens) and "seeded"
        return report

    @app.post("/admin/namespaces", dependencies=[Depends(admin)], status_code=201)
    async def admin_new_namespace(request: Request, body: dict = Body(default={})):
        svc = svc_of(request)
        ns = (body or {}).get("namespace") or f"t_{uuid.uuid4().hex[:12]}"
        if ns == "default" or not ns.replace("_", "").replace("-", "").isalnum():
            raise HTTPException(400, {"code": "bad_namespace"})
        tokens = await seed_principals(svc.pool, ns, load_identities(settings.state_path), None, source="namespace")
        r = await svc.domain.client.post(f"/admin/namespaces/{ns}/seed",
                                         headers={"Authorization": f"Bearer {settings.domain_service_token}"})
        if r.status_code >= 300:
            raise HTTPException(502, {"code": "domain_seed_failed", "status": r.status_code})
        return {"namespace": ns, "tokens": tokens}

    @app.delete("/admin/namespaces/{ns}", dependencies=[Depends(admin)])
    async def admin_drop_namespace(ns: str, request: Request):
        if ns == "default":
            raise HTTPException(400, {"code": "refusing_default"})
        svc = svc_of(request)
        async with svc.pool.acquire() as conn, conn.transaction():
            convs = [r["conversation_id"] for r in await conn.fetch(
                "SELECT conversation_id FROM conversations WHERE namespace=$1", ns)]
            await conn.execute("DELETE FROM tool_calls WHERE request_id IN (SELECT request_id FROM requests WHERE namespace=$1)", ns)
            await conn.execute("DELETE FROM llm_calls WHERE request_id IN (SELECT request_id FROM requests WHERE namespace=$1)", ns)
            await conn.execute("DELETE FROM retrievals WHERE request_id IN (SELECT request_id FROM requests WHERE namespace=$1)", ns)
            await conn.execute("DELETE FROM proposals WHERE namespace=$1", ns)
            await conn.execute("DELETE FROM request_keys WHERE namespace=$1", ns)
            await conn.execute("DELETE FROM conversations WHERE conversation_id = ANY($1::uuid[])", convs)
            await conn.execute("DELETE FROM memory_fact_versions WHERE fact_id IN (SELECT fact_id FROM memory_facts WHERE namespace=$1)", ns)
            await conn.execute("DELETE FROM memory_facts WHERE namespace=$1", ns)
            await conn.execute("DELETE FROM faults WHERE namespace=$1", ns)
            await conn.execute("DELETE FROM principals WHERE namespace=$1", ns)
        try:
            await svc.vs.delete_memory_scope(ns)
        except Exception:
            pass
        await svc.domain.client.delete(f"/admin/namespaces/{ns}",
                                       headers={"Authorization": f"Bearer {settings.domain_service_token}"})
        return {"dropped": ns}

    @app.post("/admin/faults", dependencies=[Depends(admin)])
    async def admin_fault(request: Request, body: dict = Body(...)):
        try:
            await svc_of(request).faults.set(body["namespace"], body["type"], int(body.get("remaining", 1_000_000)))
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, {"code": "bad_fault", "message": str(exc)})
        return {"ok": True}

    @app.get("/admin/requests/{rid}", dependencies=[Depends(admin)])
    async def admin_request(rid: str, request: Request):
        svc = svc_of(request)
        rid_u = uuid.UUID(rid)
        row = await svc.pool.fetchrow("SELECT * FROM requests WHERE request_id=$1", rid_u)
        if row is None:
            raise HTTPException(404, {"code": "request_not_found"})
        tools = await svc.pool.fetch("SELECT step, tool_name, arguments, status, error_code, result, duration_ms "
                                     "FROM tool_calls WHERE request_id=$1 ORDER BY id", rid_u)
        llm = await svc.pool.fetch("SELECT step, attempt, model, prompt_version, params, input_messages, output_text, "
                                   "tool_calls, status, error, finish_reason, input_tokens, output_tokens, usage_source, "
                                   "ttft_ms, duration_ms, cost_estimate FROM llm_calls WHERE request_id=$1 ORDER BY id", rid_u)
        retr = await svc.pool.fetch("SELECT kind, query, filters, index_version, status, results, dropped, duration_ms "
                                    "FROM retrievals WHERE request_id=$1 ORDER BY id", rid_u)
        return {"request": _request_public(row, full=True), "tool_calls": [dict(r) for r in tools],
                "llm_calls": [dict(r) for r in llm], "retrievals": [dict(r) for r in retr]}

    @app.get("/admin/namespaces/{ns}/state", dependencies=[Depends(admin)])
    async def admin_ns_state(ns: str, request: Request):
        svc = svc_of(request)
        mem = await svc.pool.fetch("SELECT * FROM memory_facts WHERE namespace=$1 ORDER BY user_id, memory_key", ns)
        props = await svc.pool.fetch("SELECT * FROM proposals WHERE namespace=$1 ORDER BY created_at", ns)
        confirms = await svc.pool.fetch("SELECT arguments, status, error_code, result FROM tool_calls "
                                        "WHERE request_id IS NULL AND arguments->>'namespace' = $1 ORDER BY id", ns)
        return {"memory": [dict(r) for r in mem], "proposals": [dict(r) for r in props],
                "confirmations": [dict(r) for r in confirms]}

    @app.post("/admin/reindex-memory", dependencies=[Depends(admin)])
    async def admin_reindex_memory(request: Request, body: dict = Body(default={})):
        return await svc_of(request).memory.rebuild_index((body or {}).get("namespace"))

    @app.get("/admin/config", dependencies=[Depends(admin)])
    async def admin_config(request: Request):
        svc = svc_of(request)
        lc = svc.config()
        return {"active": lc.name, "config_version": lc.config_version, "prompt_version": lc.prompt_version,
                "tool_schema_version": _tool_version(), "index_version": await svc.index_version(),
                "app_version": settings.app_version, "model": lc.cfg.llm.model}

    @app.post("/admin/restart", dependencies=[Depends(admin)])
    async def admin_restart():
        if not settings.allow_admin_restart:
            raise HTTPException(400, {"code": "restart_disabled"})
        asyncio.get_running_loop().call_later(0.3, os._exit, 0)  # the container restart policy brings it back
        return {"restarting": True}

    return app


def _tool_version() -> str:
    from .tools import tool_schema_version

    return tool_schema_version()


def _request_public(row, full: bool = False) -> dict:
    keys = ["request_id", "conversation_id", "state", "state_reason", "attempt", "retry_of", "config_name",
            "config_version", "prompt_version", "index_version", "tool_schema_version", "app_version", "model",
            "trace_id", "ttft_ms", "duration_ms", "llm_calls", "llm_retries", "tool_calls", "input_tokens",
            "output_tokens", "cost_estimate", "cost_note", "final_text", "sources"]
    if full:
        keys += ["partial_text", "metrics", "input_text", "namespace", "user_id", "idempotency_key"]
    out = {}
    for k in keys:
        v = row[k]
        out[k] = str(v) if isinstance(v, uuid.UUID) else v
    for k in ("started_at", "finished_at", "first_token_at"):
        out[k] = row[k].isoformat() if row[k] else None
    return out


app = None
if os.environ.get("NIMBUS_CREATE_APP") == "1":
    app = create_app()
