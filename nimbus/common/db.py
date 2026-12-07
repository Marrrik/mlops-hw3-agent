"""asyncpg helpers shared by the agent and the domain service."""
from __future__ import annotations

import json
import re
from urllib.parse import urlsplit, urlunsplit

import asyncpg

_SCHEMA_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


async def _init_conn(conn: asyncpg.Connection) -> None:
    for typ in ("json", "jsonb"):
        await conn.set_type_codec(
            typ,
            encoder=lambda v: json.dumps(v, ensure_ascii=False, default=str),
            decoder=json.loads,
            schema="pg_catalog",
        )


async def ensure_database(dsn: str) -> None:
    """Create the database named in the DSN if it does not exist (needs CREATEDB)."""
    parts = urlsplit(dsn)
    dbname = parts.path.lstrip("/")
    if not dbname or not _SCHEMA_RE.match(dbname):
        return
    admin_dsn = urlunsplit(parts._replace(path="/postgres"))
    conn = await asyncpg.connect(admin_dsn)
    try:
        exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = $1", dbname)
        if not exists:
            await conn.execute(f'CREATE DATABASE "{dbname}"')
    finally:
        await conn.close()


async def create_pool(dsn: str, schema: str = "public", min_size: int = 1, max_size: int = 10) -> asyncpg.Pool:
    if not _SCHEMA_RE.match(schema):
        raise ValueError(f"bad schema name {schema!r}")
    await ensure_database(dsn)
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
    finally:
        await conn.close()
    return await asyncpg.create_pool(
        dsn, min_size=min_size, max_size=max_size, init=_init_conn,
        server_settings={"search_path": schema},
    )


async def drop_schema(dsn: str, schema: str) -> None:
    if not _SCHEMA_RE.match(schema) or schema == "public":
        raise ValueError("refusing to drop this schema")
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    finally:
        await conn.close()
