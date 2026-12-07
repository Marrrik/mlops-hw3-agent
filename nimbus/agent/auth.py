"""Opaque bearer tokens -> trusted principal. The model never supplies identity."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Principal:
    namespace: str
    user_id: str
    tenant_id: str
    role: str

    @property
    def is_operator(self) -> bool:
        return self.role == "operator"


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def load_identities(state_path: str) -> list[dict]:
    return json.loads(Path(state_path).read_text(encoding="utf-8"))["identities"]


async def seed_principals(pool, namespace: str, identities: list[dict], tokens: dict[str, str] | None = None,
                          source: str = "env") -> dict[str, str]:
    """Upsert identities of a namespace. `tokens` maps token -> user_id; if None, fresh random tokens are
    generated (test namespaces) and returned as user_id -> token."""
    issued: dict[str, str] = {}
    async with pool.acquire() as conn, conn.transaction():
        for ident in identities:
            await conn.execute(
                """INSERT INTO principals (namespace, user_id, tenant_id, role) VALUES ($1,$2,$3,$4)
                   ON CONFLICT (namespace, user_id) DO UPDATE SET tenant_id=EXCLUDED.tenant_id, role=EXCLUDED.role""",
                namespace, ident["user_id"], ident["tenant_id"], ident["role"])
        if tokens is None:
            tokens = {}
            for ident in identities:
                tok = "nt_" + secrets.token_urlsafe(24)
                tokens[tok] = ident["user_id"]
        known = {i["user_id"] for i in identities}
        for tok, user in tokens.items():
            if user not in known:
                continue
            await conn.execute(
                """INSERT INTO api_tokens (token_sha256, namespace, user_id, source) VALUES ($1,$2,$3,$4)
                   ON CONFLICT (token_sha256) DO NOTHING""", token_hash(tok), namespace, user, source)
            issued[user] = tok
    return issued


async def resolve(pool, token: str) -> Principal | None:
    row = await pool.fetchrow(
        """SELECT p.namespace, p.user_id, p.tenant_id, p.role FROM api_tokens t
           JOIN principals p ON p.namespace=t.namespace AND p.user_id=t.user_id
           WHERE t.token_sha256=$1""", token_hash(token))
    return Principal(**dict(row)) if row else None


def is_admin(token: str | None, admin_token: str) -> bool:
    return bool(token) and hmac.compare_digest(token, admin_token)
