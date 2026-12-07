"""Qdrant wrapper: one collection for knowledge-base chunks, one for user memory."""
from __future__ import annotations

import uuid
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient, models


class VectorStoreUnavailable(RuntimeError):
    pass


@dataclass
class Hit:
    point_id: str
    score: float
    payload: dict


POINT_NS = uuid.UUID("6f0c7f43-2f43-4d5c-9b0a-6a0c6f6b2b10")


def point_id_for(key: str) -> str:
    return str(uuid.uuid5(POINT_NS, key))


class VectorStore:
    def __init__(self, url: str, prefix: str, embed_slug: str, dim: int, timeout: float = 5.0):
        self.client = AsyncQdrantClient(url=url, timeout=timeout, check_compatibility=False)
        self.kb_collection = f"{prefix}kb_{embed_slug}"
        self.memory_collection = f"{prefix}memory_{embed_slug}"
        self.dim = dim

    async def _guard(self, coro):
        try:
            return await coro
        except VectorStoreUnavailable:
            raise
        except Exception as exc:  # connection refused, timeouts, 5xx
            if _is_transport_error(exc):
                raise VectorStoreUnavailable(f"{type(exc).__name__}: {exc}") from exc
            raise

    async def ping(self) -> bool:
        try:
            await self.client.get_collections()
            return True
        except Exception:
            return False

    async def ensure_collections(self) -> None:
        async def _ensure():
            if not await self.client.collection_exists(self.kb_collection):
                await self.client.create_collection(
                    self.kb_collection,
                    vectors_config={"dense": models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
                    sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
                )
                for field in ("document_id", "status", "scope", "tenant_id", "source_kind"):
                    await self.client.create_payload_index(self.kb_collection, field,
                                                           models.PayloadSchemaType.KEYWORD)
                await self.client.create_payload_index(self.kb_collection, "active", models.PayloadSchemaType.BOOL)
            if not await self.client.collection_exists(self.memory_collection):
                await self.client.create_collection(
                    self.memory_collection,
                    vectors_config={"dense": models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
                )
                for field in ("namespace", "user_id"):
                    await self.client.create_payload_index(self.memory_collection, field,
                                                           models.PayloadSchemaType.KEYWORD)
        await self._guard(_ensure())

    async def drop_collections(self) -> None:
        for c in (self.kb_collection, self.memory_collection):
            if await self.client.collection_exists(c):
                await self.client.delete_collection(c)

    # ---- knowledge base -------------------------------------------------
    async def upsert_chunks(self, points: list[tuple[str, list[float], tuple[list[int], list[float]], dict]]) -> None:
        structs = [
            models.PointStruct(
                id=pid,
                vector={"dense": dense, "sparse": models.SparseVector(indices=sp[0], values=sp[1])},
                payload=payload,
            )
            for pid, dense, sp, payload in points
        ]
        await self._guard(self.client.upsert(self.kb_collection, points=structs, wait=True))

    async def set_document_active(self, document_id: str, active_version: int | None) -> None:
        """Deactivate every version of a document except `active_version` (None = all inactive)."""
        must_not = [models.FieldCondition(key="version", match=models.MatchValue(value=active_version))] \
            if active_version is not None else []
        flt = models.Filter(must=[models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))],
                            must_not=must_not)
        await self._guard(self.client.set_payload(self.kb_collection, payload={"active": False}, points=flt, wait=True))
        if active_version is not None:
            flt_on = models.Filter(must=[
                models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)),
                models.FieldCondition(key="version", match=models.MatchValue(value=active_version)),
            ])
            await self._guard(self.client.set_payload(self.kb_collection, payload={"active": True}, points=flt_on, wait=True))

    async def count_kb(self) -> int:
        res = await self._guard(self.client.count(self.kb_collection, exact=True))
        return res.count

    @staticmethod
    def kb_filter(tenant_id: str, role: str) -> models.Filter:
        access = [
            models.FieldCondition(key="scope", match=models.MatchValue(value="public")),
            models.Filter(must=[
                models.FieldCondition(key="scope", match=models.MatchValue(value="tenant")),
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
            ]),
        ]
        if role == "operator":
            access.append(models.Filter(must=[
                models.FieldCondition(key="scope", match=models.MatchValue(value="operator")),
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
            ]))
        return models.Filter(must=[
            models.FieldCondition(key="active", match=models.MatchValue(value=True)),
            models.FieldCondition(key="status", match=models.MatchValue(value="current")),
            models.Filter(should=access),
        ])

    async def search_kb_dense(self, vector: list[float], flt: models.Filter, limit: int) -> list[Hit]:
        res = await self._guard(self.client.query_points(
            self.kb_collection, query=vector, using="dense", query_filter=flt, limit=limit, with_payload=True))
        return [Hit(str(p.id), float(p.score), p.payload or {}) for p in res.points]

    async def search_kb_sparse(self, sparse: tuple[list[int], list[float]], flt: models.Filter, limit: int) -> list[Hit]:
        if not sparse[0]:
            return []
        res = await self._guard(self.client.query_points(
            self.kb_collection, query=models.SparseVector(indices=sparse[0], values=sparse[1]), using="sparse",
            query_filter=flt, limit=limit, with_payload=True))
        return [Hit(str(p.id), float(p.score), p.payload or {}) for p in res.points]

    # ---- memory -----------------------------------------------------------
    async def upsert_memory(self, fact_id: str, vector: list[float], payload: dict) -> None:
        await self._guard(self.client.upsert(
            self.memory_collection, points=[models.PointStruct(id=fact_id, vector={"dense": vector}, payload=payload)],
            wait=True))

    async def delete_memory(self, fact_ids: list[str]) -> None:
        if fact_ids:
            await self._guard(self.client.delete(self.memory_collection,
                                                 points_selector=models.PointIdsList(points=fact_ids), wait=True))

    async def delete_memory_scope(self, namespace: str, user_id: str | None = None) -> None:
        must = [models.FieldCondition(key="namespace", match=models.MatchValue(value=namespace))]
        if user_id:
            must.append(models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)))
        await self._guard(self.client.delete(self.memory_collection,
                                             points_selector=models.FilterSelector(filter=models.Filter(must=must)),
                                             wait=True))

    async def search_memory(self, vector: list[float], namespace: str, user_id: str, limit: int) -> list[Hit]:
        flt = models.Filter(must=[
            models.FieldCondition(key="namespace", match=models.MatchValue(value=namespace)),
            models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
        ])
        res = await self._guard(self.client.query_points(
            self.memory_collection, query=vector, using="dense", query_filter=flt, limit=limit, with_payload=True))
        return [Hit(str(p.id), float(p.score), p.payload or {}) for p in res.points]

    async def close(self) -> None:
        await self.client.close()


def _is_transport_error(exc: Exception) -> bool:
    import httpx

    try:
        from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
    except Exception:  # pragma: no cover
        ResponseHandlingException = UnexpectedResponse = ()  # type: ignore
    if isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError, ResponseHandlingException)):
        return True
    if isinstance(exc, UnexpectedResponse) and getattr(exc, "status_code", 0) >= 500:
        return True
    return False
