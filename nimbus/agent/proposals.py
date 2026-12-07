"""Ticket proposals and their confirmation. The model can only prepare a proposal; a ticket is created
by a separate, explicit client request that names the proposal and its content hash."""
from __future__ import annotations

import hashlib
import json
import uuid

from .auth import Principal
from .domain_client import DomainClient, DomainError

FIELDS = ("service_id", "subject", "description", "priority")


def content_sha(payload: dict) -> str:
    canon = json.dumps({k: payload[k] for k in FIELDS}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


async def create_proposal(pool, p: Principal, conversation_id, request_id, payload: dict) -> dict:
    payload = {k: payload[k] for k in FIELDS}
    sha = content_sha(payload)
    pid = uuid.uuid4()
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            """UPDATE proposals SET status='superseded', status_reason='replaced by a newer proposal', updated_at=now()
               WHERE conversation_id=$1 AND status='pending'""", conversation_id)
        await conn.execute(
            """INSERT INTO proposals (proposal_id, namespace, user_id, tenant_id, conversation_id, request_id,
                                      payload, content_sha256, status)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,'pending')""",
            pid, p.namespace, p.user_id, p.tenant_id, conversation_id, request_id, payload, sha)
    return {"proposal_id": str(pid), "content_sha256": sha, "payload": payload, "status": "pending"}


async def expire_pending(pool, conversation_id) -> list[dict]:
    """Called when a new user message arrives: an unconfirmed proposal is bound to the dialog state at the
    moment it was shown, so it cannot be confirmed after the dialog moved on."""
    rows = await pool.fetch(
        """UPDATE proposals SET status='expired', status_reason='a new user message arrived', updated_at=now()
           WHERE conversation_id=$1 AND status='pending' RETURNING proposal_id, payload, content_sha256""",
        conversation_id)
    return [{"proposal_id": str(r["proposal_id"]), "payload": r["payload"], "content_sha256": r["content_sha256"]}
            for r in rows]


async def list_for_conversation(pool, conversation_id) -> list[dict]:
    rows = await pool.fetch("SELECT * FROM proposals WHERE conversation_id=$1 ORDER BY created_at", conversation_id)
    return [_public(r) for r in rows]


def _public(r) -> dict:
    return {"proposal_id": str(r["proposal_id"]), "conversation_id": str(r["conversation_id"]),
            "payload": r["payload"], "content_sha256": r["content_sha256"], "status": r["status"],
            "status_reason": r["status_reason"], "ticket_id": r["ticket_id"],
            "created_at": r["created_at"].isoformat()}


async def confirm(pool, domain: DomainClient, p: Principal, proposal_id: str, sha: str, idem_key: str,
                  deadline: float | None = None) -> tuple[int, dict]:
    try:
        pid = uuid.UUID(proposal_id)
    except ValueError:
        return 404, {"code": "proposal_not_found"}
    async with pool.acquire() as conn, conn.transaction():
        r = await conn.fetchrow("SELECT * FROM proposals WHERE proposal_id=$1 FOR UPDATE", pid)
        if r is None or r["namespace"] != p.namespace or r["user_id"] != p.user_id:
            return 404, {"code": "proposal_not_found"}
        if r["status"] == "confirmed":
            if r["confirm_idempotency_key"] == idem_key:
                return 200, {"ticket_id": r["ticket_id"], "proposal_id": proposal_id, "replayed": True}
            return 409, {"code": "already_confirmed", "ticket_id": r["ticket_id"]}
        if r["status"] in ("superseded", "expired"):
            return 409, {"code": "proposal_not_active", "status": r["status"], "reason": r["status_reason"]}
        if r["status"] == "confirming" and r["confirm_idempotency_key"] != idem_key:
            return 409, {"code": "confirmation_in_progress"}
        if sha != r["content_sha256"]:
            return 409, {"code": "content_mismatch",
                         "message": "подтверждение относится к другому содержимому предложения"}
        await conn.execute("""UPDATE proposals SET status='confirming', confirm_idempotency_key=$2, updated_at=now()
                              WHERE proposal_id=$1""", pid, idem_key)
        payload = r["payload"]
    try:
        body, meta = await domain.create_ticket(p, payload, idem=f"proposal-{proposal_id}", deadline=deadline)
    except DomainError as exc:
        await pool.execute("""UPDATE proposals SET status='failed', status_reason=$2, updated_at=now()
                              WHERE proposal_id=$1""", pid, f"{exc.code}: {exc.message}"[:300])
        return 502, {"code": "ticket_creation_failed", "upstream": exc.code, "retry_safe": True,
                     "message": "повторите подтверждение с тем же idempotency_key; дубликат не будет создан"}
    await pool.execute("""UPDATE proposals SET status='confirmed', ticket_id=$2, status_reason=NULL, updated_at=now()
                          WHERE proposal_id=$1""", pid, body["ticket_id"])
    return 201, {"ticket_id": body["ticket_id"], "proposal_id": proposal_id, "replayed": False,
                 "upstream_replayed": meta.get("replayed", False), "upstream_attempts": meta.get("attempts")}
