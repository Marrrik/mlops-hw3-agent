"""Print the deployed configuration and how many dialogs/messages exist (to show nothing was lost)."""
from __future__ import annotations

import asyncio
import json
import os

import asyncpg
import httpx


async def counts() -> dict:
    conn = await asyncpg.connect(os.environ["DATABASE_URL"])
    try:
        return {
            "conversations": await conn.fetchval("SELECT count(*) FROM conversations"),
            "messages": await conn.fetchval("SELECT count(*) FROM messages"),
            "requests_by_config": {r["config_version"]: r["n"] for r in await conn.fetch(
                "SELECT config_version, count(*) n FROM requests GROUP BY 1 ORDER BY 1")},
            "releases": [dict(action=r["action"], config=r["config_version"], at=r["created_at"].isoformat())
                         for r in await conn.fetch("SELECT * FROM releases ORDER BY id DESC LIMIT 3")],
        }
    finally:
        await conn.close()


def main():
    cfg = httpx.get(f"{os.environ.get('APP_URL', 'http://app:8000')}/admin/config",
                    headers={"X-Admin-Token": os.environ["ADMIN_TOKEN"]}, timeout=30).json()
    print(json.dumps({"deployed": cfg, "db": asyncio.run(counts())}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
