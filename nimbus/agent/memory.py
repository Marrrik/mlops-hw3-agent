"""Long-term user memory. Postgres (memory_facts) is the source of truth; the Qdrant collection is a
derived index. Every vector hit is re-checked against Postgres (owner, version, deleted flag) before it
may enter the model context, so a lagging index cannot resurrect a deleted or replaced fact."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from .vectorstore import VectorStore

MAX_KEY = 64
MAX_VALUE = 500


class MemoryError_(ValueError):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.status = code, status


@dataclass
class Fact:
    fact_id: str
    memory_key: str
    value: str
    version: int
    deleted: bool

    def as_dict(self) -> dict:
        return {"fact_id": self.fact_id, "memory_key": self.memory_key, "value": self.value,
                "version": self.version, "deleted": self.deleted}


def _row(r) -> Fact:
    return Fact(str(r["fact_id"]), r["memory_key"], r["value"], r["version"], r["deleted"])


def _validate(key: str, value: str | None) -> None:
    if not key or len(key) > MAX_KEY or not key.replace("_", "").replace("-", "").isalnum():
        raise MemoryError_("invalid_memory_key", "memory_key: латиница/цифры/_/-, до 64 символов")
    if value is not None and (not value.strip() or len(value) > MAX_VALUE):
        raise MemoryError_("invalid_memory_value", f"value: непустая строка до {MAX_VALUE} символов")


class MemoryService:
    def __init__(self, pool, vs: VectorStore, embedder, faults):
        self.pool, self.vs, self.embedder, self.faults = pool, vs, embedder, faults

    async def _index(self, ns: str, user: str, fact: Fact) -> str:
        """Write-through to the vector index. A failure leaves the fact correct in Postgres; it will be
        picked up by rebuild_index (status 'index_pending' is reported to the caller)."""
        if await self.faults.active(ns, "stale_vector_memory"):
            return "skipped_by_fault"
        try:
            if fact.deleted:
                await self.vs.delete_memory([fact.fact_id])
            else:
                vec = await self.embedder.embed_passages([f"{fact.memory_key}: {fact.value}"])
                await self.vs.upsert_memory(fact.fact_id, vec[0], {
                    "namespace": ns, "user_id": user, "memory_key": fact.memory_key,
                    "value": fact.value, "version": fact.version})
            return "indexed"
        except Exception as exc:  # noqa: BLE001
            return f"index_pending: {type(exc).__name__}"

    async def list(self, ns: str, user: str, include_deleted: bool = False) -> list[Fact]:
        rows = await self.pool.fetch(
            "SELECT * FROM memory_facts WHERE namespace=$1 AND user_id=$2 AND ($3 OR NOT deleted) ORDER BY memory_key",
            ns, user, include_deleted)
        return [_row(r) for r in rows]

    async def remember(self, ns: str, user: str, key: str, value: str) -> tuple[Fact, str]:
        """Explicit save. An existing live key is an error (use update); a deleted key is revived as a
        new version of the same fact_id."""
        _validate(key, value)
        async with self.pool.acquire() as conn, conn.transaction():
            r = await conn.fetchrow("SELECT * FROM memory_facts WHERE namespace=$1 AND user_id=$2 AND memory_key=$3 FOR UPDATE",
                                    ns, user, key)
            if r and not r["deleted"]:
                raise MemoryError_("memory_key_exists", "факт уже есть, используйте изменение", 409)
            if r:
                r = await conn.fetchrow("""UPDATE memory_facts SET value=$2, version=version+1, deleted=false, updated_at=now()
                                           WHERE fact_id=$1 RETURNING *""", r["fact_id"], value)
            else:
                r = await conn.fetchrow("""INSERT INTO memory_facts (fact_id, namespace, user_id, memory_key, value)
                                           VALUES ($1,$2,$3,$4,$5) RETURNING *""", uuid.uuid4(), ns, user, key, value)
            await conn.execute("INSERT INTO memory_fact_versions (fact_id, version, value, deleted) VALUES ($1,$2,$3,$4)",
                               r["fact_id"], r["version"], r["value"], r["deleted"])
        fact = _row(r)
        return fact, await self._index(ns, user, fact)

    async def update(self, ns: str, user: str, key: str, value: str) -> tuple[Fact, str]:
        _validate(key, value)
        async with self.pool.acquire() as conn, conn.transaction():
            r = await conn.fetchrow("""UPDATE memory_facts SET value=$4, version=version+1, updated_at=now()
                                       WHERE namespace=$1 AND user_id=$2 AND memory_key=$3 AND NOT deleted RETURNING *""",
                                    ns, user, key, value)
            if not r:
                raise MemoryError_("memory_not_found", "факт не найден", 404)
            await conn.execute("INSERT INTO memory_fact_versions (fact_id, version, value, deleted) VALUES ($1,$2,$3,$4)",
                               r["fact_id"], r["version"], r["value"], r["deleted"])
        fact = _row(r)
        return fact, await self._index(ns, user, fact)

    async def delete(self, ns: str, user: str, key: str) -> tuple[Fact, str]:
        _validate(key, None)
        async with self.pool.acquire() as conn, conn.transaction():
            r = await conn.fetchrow("""UPDATE memory_facts SET deleted=true, version=version+1, updated_at=now()
                                       WHERE namespace=$1 AND user_id=$2 AND memory_key=$3 AND NOT deleted RETURNING *""",
                                    ns, user, key)
            if not r:
                raise MemoryError_("memory_not_found", "факт не найден", 404)
            await conn.execute("INSERT INTO memory_fact_versions (fact_id, version, value, deleted) VALUES ($1,$2,$3,$4)",
                               r["fact_id"], r["version"], r["value"], r["deleted"])
        fact = _row(r)
        return fact, await self._index(ns, user, fact)

    async def retrieve(self, ns: str, user: str, query: str, top_k: int, min_score: float = 0.0) -> dict:
        """Semantic recall + verification against the source of truth."""
        t0 = time.perf_counter()
        vec = await self.embedder.embed_query(query)
        hits = await self.vs.search_memory(vec, ns, user, top_k)
        ids = [h.point_id for h in hits]
        rows = {str(r["fact_id"]): r for r in await self.pool.fetch(
            "SELECT * FROM memory_facts WHERE fact_id = ANY($1::uuid[])", ids)} if ids else {}
        verified, dropped = [], []
        for h in hits:
            r = rows.get(h.point_id)
            reason = None
            if r is None:
                reason = "missing_in_source_of_truth"
            elif r["namespace"] != ns or r["user_id"] != user:
                reason = "owner_mismatch"
            elif r["deleted"]:
                reason = "deleted_in_source_of_truth"
            elif h.score < min_score:
                reason = "below_min_score"
            if reason:
                dropped.append({"fact_id": h.point_id, "reason": reason, "score": h.score})
                continue
            f = _row(r)
            item = {**f.as_dict(), "score": h.score, "source": "verified"}
            if int(h.payload.get("version", -1)) != r["version"]:
                # The index lags behind an update: the stale indexed text is discarded and only the
                # current value from Postgres is used.
                item["source"] = "refreshed_from_source_of_truth"
                dropped.append({"fact_id": h.point_id, "reason": "stale_index_version",
                                "index_version": h.payload.get("version"), "db_version": r["version"]})
            verified.append(item)
        return {"verified": verified, "dropped": dropped, "candidates": len(hits),
                "duration_ms": (time.perf_counter() - t0) * 1000}

    async def rebuild_index(self, ns: str | None = None) -> dict:
        """Recreate memory vectors from Postgres. Deleted facts are removed, never restored."""
        q = "SELECT * FROM memory_facts" + (" WHERE namespace=$1" if ns else "")
        rows = await self.pool.fetch(q, *([ns] if ns else []))
        live = [r for r in rows if not r["deleted"]]
        dead = [str(r["fact_id"]) for r in rows if r["deleted"]]
        if ns:
            await self.vs.delete_memory_scope(ns)
        else:
            await self.vs.delete_memory(dead)
        if live:
            vecs = await self.embedder.embed_passages([f"{r['memory_key']}: {r['value']}" for r in live])
            for r, v in zip(live, vecs):
                await self.vs.upsert_memory(str(r["fact_id"]), v, {
                    "namespace": r["namespace"], "user_id": r["user_id"], "memory_key": r["memory_key"],
                    "value": r["value"], "version": r["version"]})
        return {"indexed": len(live), "removed_deleted": len(dead)}
