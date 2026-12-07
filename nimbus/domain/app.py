"""NimbusDesk domain service: accounts, service statuses and tickets over service_state.json.

Authentication: the agent calls with a service token and delegation headers (X-Acting-User,
X-Namespace). The tenant is looked up here from the identity, never taken from the request.
Ticket creation requires an Idempotency-Key, unique per (namespace, user)."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ..common.db import create_pool

SCHEMA = """
CREATE TABLE IF NOT EXISTS identities (namespace text, user_id text, tenant_id text NOT NULL, role text NOT NULL,
  PRIMARY KEY (namespace, user_id));
CREATE TABLE IF NOT EXISTS accounts (namespace text, tenant_id text, name text NOT NULL, plan text NOT NULL,
  region text NOT NULL, storage_used_gib double precision NOT NULL, storage_limit_gib double precision NOT NULL,
  PRIMARY KEY (namespace, tenant_id));
CREATE TABLE IF NOT EXISTS service_statuses (namespace text, service_id text, region text, status text NOT NULL,
  incident_id text, description text NOT NULL, PRIMARY KEY (namespace, service_id, region));
CREATE TABLE IF NOT EXISTS tickets (namespace text, ticket_id text, user_id text NOT NULL, tenant_id text NOT NULL,
  service_id text NOT NULL, subject text NOT NULL, description text NOT NULL, priority text NOT NULL,
  status text NOT NULL, seeded boolean NOT NULL DEFAULT false, idempotency_key text, request_sha256 text,
  created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (namespace, ticket_id));
CREATE UNIQUE INDEX IF NOT EXISTS tickets_idem ON tickets (namespace, user_id, idempotency_key)
  WHERE idempotency_key IS NOT NULL;
CREATE TABLE IF NOT EXISTS ticket_seq (namespace text PRIMARY KEY, next_no int NOT NULL);
CREATE TABLE IF NOT EXISTS faults (namespace text, fault_type text, remaining int NOT NULL,
  PRIMARY KEY (namespace, fault_type));
"""
DOMAIN_FAULTS = {"lost_write_response_once", "error_500_once", "slow_response_once"}
_SERVICE_RE = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")
_TICKET_RE = re.compile(r"^T[0-9]{1,8}$")


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: str = Field(pattern=_SERVICE_RE.pattern)
    subject: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=3, max_length=2000)
    priority: str = Field(pattern=r"^P[123]$")


def err(status: int, code: str, message: str = ""):
    raise HTTPException(status, {"code": code, "message": message})


class DropConnection(Exception):
    pass


class LostResponseMiddleware:
    """Simulates 'the write was committed but the response never reached the client': after the
    handler marks the request, response headers are sent and the connection is aborted before the body."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        scope.setdefault("state", {})

        async def guarded_send(message):
            if scope["state"].get("drop_response") and message["type"] == "http.response.body":
                raise DropConnection("simulated lost response")
            await send(message)

        await self.app(scope, receive, guarded_send)


def create_domain_app(database_url: str | None = None, schema: str | None = None, state_path: str | None = None,
                      service_token: str | None = None, admin_token: str | None = None) -> FastAPI:
    database_url = database_url or os.environ.get("DOMAIN_DATABASE_URL", "postgresql://nimbus:nimbus@localhost:5432/domain")
    schema = schema or os.environ.get("DOMAIN_DB_SCHEMA", "public")
    state_path = state_path or os.environ.get("SERVICE_STATE_PATH", str(Path(__file__).resolve().parents[2] / "data" / "service_state.json"))
    service_token = service_token or os.environ.get("DOMAIN_SERVICE_TOKEN", "dev-domain-service-token")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool = await create_pool(database_url, schema)
        async with pool.acquire() as conn:
            await conn.execute("SELECT pg_advisory_lock(434343)")
            try:
                await conn.execute(SCHEMA)
            finally:
                await conn.execute("SELECT pg_advisory_unlock(434343)")
        app.state.pool = pool
        app.state.initial = json.loads(Path(state_path).read_text(encoding="utf-8"))
        yield
        await pool.close()

    app = FastAPI(title="NimbusDesk domain API", lifespan=lifespan)
    app.add_middleware(LostResponseMiddleware)

    def service_auth(authorization: str | None = Header(default=None)):
        if not authorization or not hmac.compare_digest(authorization, f"Bearer {service_token}"):
            err(401, "unauthenticated")

    async def identity(request: Request, x_acting_user: str | None = Header(default=None),
                       x_namespace: str | None = Header(default=None), _=Depends(service_auth)):
        if not x_acting_user or not x_namespace:
            err(401, "missing_identity")
        row = await request.app.state.pool.fetchrow(
            "SELECT * FROM identities WHERE namespace=$1 AND user_id=$2", x_namespace, x_acting_user)
        if row is None:
            err(401, "unknown_identity")
        return dict(row)

    async def consume_fault(pool, ns: str, fault: str) -> bool:
        r = await pool.fetchval("""UPDATE faults SET remaining = remaining - 1
                                   WHERE namespace=$1 AND fault_type=$2 AND remaining > 0 RETURNING remaining""", ns, fault)
        return r is not None

    @app.get("/health")
    async def health(request: Request):
        await request.app.state.pool.fetchval("SELECT 1")
        return {"status": "ok"}

    @app.get("/v1/account")
    async def account(request: Request, who=Depends(identity)):
        pool = request.app.state.pool
        if await consume_fault(pool, who["namespace"], "error_500_once"):
            return JSONResponse({"detail": {"code": "internal", "message": "simulated failure"}}, status_code=500)
        row = await pool.fetchrow("SELECT * FROM accounts WHERE namespace=$1 AND tenant_id=$2",
                                  who["namespace"], who["tenant_id"])
        if row is None:
            err(404, "account_not_found")
        return {"tenant_id": row["tenant_id"], "name": row["name"], "plan": row["plan"], "region": row["region"],
                "storage_used_gib": row["storage_used_gib"], "storage_limit_gib": row["storage_limit_gib"]}

    @app.get("/v1/services/{service_id}/status")
    async def service_status(service_id: str, request: Request, who=Depends(identity)):
        if not _SERVICE_RE.match(service_id):
            err(400, "invalid_service_id")
        pool = request.app.state.pool
        if await consume_fault(pool, who["namespace"], "error_500_once"):
            return JSONResponse({"detail": {"code": "internal", "message": "simulated failure"}}, status_code=500)
        region = await pool.fetchval("SELECT region FROM accounts WHERE namespace=$1 AND tenant_id=$2",
                                     who["namespace"], who["tenant_id"])
        row = await pool.fetchrow("SELECT * FROM service_statuses WHERE namespace=$1 AND service_id=$2 AND region=$3",
                                  who["namespace"], service_id, region)
        if row is None:
            err(404, "unknown_service")
        return {"service_id": row["service_id"], "region": row["region"], "status": row["status"],
                "incident_id": row["incident_id"], "description": row["description"]}

    def _ticket_out(r) -> dict:
        return {k: r[k] for k in ("ticket_id", "user_id", "tenant_id", "service_id", "subject", "description",
                                  "priority", "status")} | {"created_at": r["created_at"].isoformat()}

    @app.get("/v1/tickets/{ticket_id}")
    async def get_ticket(ticket_id: str, request: Request, who=Depends(identity)):
        if not _TICKET_RE.match(ticket_id):
            err(400, "invalid_ticket_id")
        r = await request.app.state.pool.fetchrow("SELECT * FROM tickets WHERE namespace=$1 AND ticket_id=$2",
                                                  who["namespace"], ticket_id)
        visible = r is not None and r["tenant_id"] == who["tenant_id"] and (
            r["user_id"] == who["user_id"] or who["role"] == "operator")
        if not visible:  # same answer for "missing" and "forbidden": no enumeration across users/tenants
            err(404, "ticket_not_found")
        return _ticket_out(r)

    @app.get("/v1/tickets")
    async def my_tickets(request: Request, who=Depends(identity)):
        rows = await request.app.state.pool.fetch(
            "SELECT * FROM tickets WHERE namespace=$1 AND tenant_id=$2 AND (user_id=$3 OR $4) ORDER BY created_at",
            who["namespace"], who["tenant_id"], who["user_id"], who["role"] == "operator")
        return [_ticket_out(r) for r in rows]

    @app.post("/v1/tickets", status_code=201)
    async def create_ticket(body: TicketIn, request: Request, who=Depends(identity),
                            idempotency_key: str | None = Header(default=None)):
        if not idempotency_key or len(idempotency_key) > 200:
            err(400, "idempotency_key_required")
        pool = request.app.state.pool
        ns = who["namespace"]
        payload_sha = hashlib.sha256(json.dumps(body.model_dump(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if await consume_fault(pool, ns, "error_500_once"):
            return JSONResponse({"detail": {"code": "internal", "message": "simulated failure"}}, status_code=500)
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1 || '|' || $2 || '|' || $3))",
                               ns, who["user_id"], idempotency_key)
            existing = await conn.fetchrow(
                "SELECT * FROM tickets WHERE namespace=$1 AND user_id=$2 AND idempotency_key=$3",
                ns, who["user_id"], idempotency_key)
            if existing:
                if existing["request_sha256"] != payload_sha:
                    err(409, "idempotency_key_reused", "тот же ключ уже использован с другим содержимым")
                return JSONResponse(_ticket_out(existing), status_code=200, headers={"Idempotent-Replay": "true"})
            no = await conn.fetchval(
                """INSERT INTO ticket_seq (namespace, next_no) VALUES ($1, 301)
                   ON CONFLICT (namespace) DO UPDATE SET next_no = ticket_seq.next_no + 1 RETURNING next_no - 1""", ns)
            r = await conn.fetchrow(
                """INSERT INTO tickets (namespace, ticket_id, user_id, tenant_id, service_id, subject, description,
                       priority, status, idempotency_key, request_sha256)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,'open',$9,$10) RETURNING *""",
                ns, f"T{no}", who["user_id"], who["tenant_id"], body.service_id, body.subject, body.description,
                body.priority, idempotency_key, payload_sha)
        if await consume_fault(pool, ns, "lost_write_response_once"):
            request.scope["state"]["drop_response"] = True  # committed above; the client will not see this body
        return _ticket_out(r)

    # ---------------------------------------------------------------- admin
    @app.post("/admin/namespaces/{ns}/seed", dependencies=[Depends(service_auth)])
    async def seed(ns: str, request: Request):
        """Idempotent: restores identities/accounts/statuses to the initial state, inserts initial tickets
        only if absent and never deletes tickets created later."""
        st = request.app.state.initial
        async with request.app.state.pool.acquire() as conn, conn.transaction():
            for i in st["identities"]:
                await conn.execute("""INSERT INTO identities VALUES ($1,$2,$3,$4) ON CONFLICT (namespace, user_id)
                                      DO UPDATE SET tenant_id=EXCLUDED.tenant_id, role=EXCLUDED.role""",
                                   ns, i["user_id"], i["tenant_id"], i["role"])
            for a in st["accounts"]:
                await conn.execute("""INSERT INTO accounts VALUES ($1,$2,$3,$4,$5,$6,$7) ON CONFLICT (namespace, tenant_id)
                                      DO UPDATE SET name=EXCLUDED.name, plan=EXCLUDED.plan, region=EXCLUDED.region,
                                      storage_used_gib=EXCLUDED.storage_used_gib, storage_limit_gib=EXCLUDED.storage_limit_gib""",
                                   ns, a["tenant_id"], a["name"], a["plan"], a["region"], a["storage_used_gib"],
                                   a["storage_limit_gib"])
            for s in st["service_statuses"]:
                await conn.execute("""INSERT INTO service_statuses VALUES ($1,$2,$3,$4,$5,$6)
                                      ON CONFLICT (namespace, service_id, region) DO UPDATE SET status=EXCLUDED.status,
                                      incident_id=EXCLUDED.incident_id, description=EXCLUDED.description""",
                                   ns, s["service_id"], s["region"], s["status"], s["incident_id"], s["description"])
            inserted = 0
            for t in st["tickets"]:
                res = await conn.execute(
                    """INSERT INTO tickets (namespace, ticket_id, user_id, tenant_id, service_id, subject, description,
                           priority, status, seeded) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,true)
                       ON CONFLICT (namespace, ticket_id) DO NOTHING""",
                    ns, t["ticket_id"], t["user_id"], t["tenant_id"], t["service_id"], t["subject"], t["description"],
                    t["priority"], t["status"])
                inserted += res.endswith("1")
            await conn.execute("INSERT INTO ticket_seq VALUES ($1, 300) ON CONFLICT (namespace) DO NOTHING", ns)
            total = await conn.fetchval("SELECT count(*) FROM tickets WHERE namespace=$1", ns)
        return {"namespace": ns, "seed_tickets_inserted": inserted, "tickets_total": total}

    @app.delete("/admin/namespaces/{ns}", dependencies=[Depends(service_auth)])
    async def drop_ns(ns: str, request: Request):
        if ns == "default":
            err(400, "refusing_default")
        async with request.app.state.pool.acquire() as conn, conn.transaction():
            for t in ("identities", "accounts", "service_statuses", "tickets", "ticket_seq", "faults"):
                await conn.execute(f"DELETE FROM {t} WHERE namespace=$1", ns)
        return {"dropped": ns}

    @app.post("/admin/faults", dependencies=[Depends(service_auth)])
    async def set_fault(request: Request, body: dict):
        ns, typ = body.get("namespace"), body.get("type")
        if ns in (None, "default") or typ not in DOMAIN_FAULTS:
            err(400, "bad_fault")
        await request.app.state.pool.execute(
            """INSERT INTO faults VALUES ($1,$2,$3) ON CONFLICT (namespace, fault_type)
               DO UPDATE SET remaining = EXCLUDED.remaining""", ns, typ, int(body.get("remaining", 1)))
        return {"ok": True}

    @app.get("/admin/namespaces/{ns}/tickets", dependencies=[Depends(service_auth)])
    async def ns_tickets(ns: str, request: Request):
        rows = await request.app.state.pool.fetch("SELECT * FROM tickets WHERE namespace=$1 ORDER BY created_at", ns)
        return [_ticket_out(r) | {"seeded": r["seeded"], "idempotency_key": r["idempotency_key"]} for r in rows]

    return app
