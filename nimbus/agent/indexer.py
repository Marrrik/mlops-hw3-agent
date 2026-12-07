"""Knowledge-base ingestion: chunking, embedding, idempotent upsert, version switch-over."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .config import IndexConfig, sha
from .embeddings import embedder_slug, sparse_doc_vector, tokenize
from .vectorstore import VectorStore, point_id_for

_SENT_RE = re.compile(r"(?<=[.!?…])\s+")


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    version: int
    chunk_index: int
    text: str
    start: int
    end: int


def read_corpus(path: Path) -> list[dict]:
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            docs.append(json.loads(line))
    return docs


def chunk_document(doc: dict, max_chars: int, overlap: int) -> list[Chunk]:
    """Sentence-based chunks. Offsets point into the original document text."""
    text = doc["text"]
    sentences: list[tuple[int, int]] = []
    pos = 0
    for part in _SENT_RE.split(text):
        start = text.find(part, pos)
        end = start + len(part)
        sentences.append((start, end))
        pos = end
    chunks: list[Chunk] = []
    i = 0
    while i < len(sentences):
        j = i
        while j + 1 < len(sentences) and sentences[j + 1][1] - sentences[i][0] <= max_chars:
            j += 1
        start, end = sentences[i][0], sentences[j][1]
        idx = len(chunks)
        chunks.append(Chunk(f"{doc['document_id']}:v{doc['version']}:c{idx}", doc["document_id"],
                            int(doc["version"]), idx, text[start:end], start, end))
        if j + 1 >= len(sentences):
            break
        i = max(j + 1 - overlap, i + 1)
    return chunks


def active_versions(docs: list[dict]) -> dict[str, int | None]:
    """The version that takes part in normal search: the highest version marked current."""
    act: dict[str, int | None] = {}
    for d in docs:
        act.setdefault(d["document_id"], None)
        if d["status"] == "current":
            cur = act[d["document_id"]]
            act[d["document_id"]] = max(int(d["version"]), cur or 0)
    return act


def index_version_for(cfg: IndexConfig, docs: list[dict]) -> str:
    corpus = json.dumps(sorted(docs, key=lambda d: (d["document_id"], d["version"])), sort_keys=True, ensure_ascii=False)
    params = json.dumps({"provider": cfg.embedding_provider, "model": cfg.embedding_model,
                         "max": cfg.chunk_max_chars, "overlap": cfg.chunk_overlap_sentences}, sort_keys=True)
    return f"{embedder_slug(cfg.embedding_provider, cfg.embedding_model)}@{sha(params + corpus)}"


async def index_corpus(pool, vs: VectorStore, embedder, cfg: IndexConfig, docs: list[dict]) -> dict:
    await vs.ensure_collections()
    act = active_versions(docs)
    index_version = index_version_for(cfg, docs)
    all_chunks: list[tuple[dict, Chunk]] = []
    for d in docs:
        for c in chunk_document(d, cfg.chunk_max_chars, cfg.chunk_overlap_sentences):
            all_chunks.append((d, c))
    lengths = [len(tokenize(c.text)) for _, c in all_chunks] or [1]
    avg_len = sum(lengths) / len(lengths)
    dense = await embedder.embed_passages([f"{d['title']}. {c.text}" for d, c in all_chunks])
    points = []
    for (d, c), vec in zip(all_chunks, dense):
        active = act[d["document_id"]] == int(d["version"])
        payload = {
            "chunk_id": c.chunk_id, "document_id": d["document_id"], "version": int(d["version"]),
            "title": d["title"], "text": c.text, "scope": d["scope"], "tenant_id": d.get("tenant_id"),
            "status": d["status"], "source_kind": d.get("source_kind", "manual"), "active": active,
            "chunk_index": c.chunk_index, "start_char": c.start, "end_char": c.end, "index_version": index_version,
        }
        points.append((point_id_for(c.chunk_id), vec, sparse_doc_vector(f"{d['title']} {c.text}", avg_len), payload))
    if points:
        await vs.upsert_chunks(points)
    for doc_id, ver in act.items():
        await vs.set_document_active(doc_id, ver)

    async with pool.acquire() as conn, conn.transaction():
        for d in docs:
            active = act[d["document_id"]] == int(d["version"])
            content_sha = hashlib.sha256(d["text"].encode()).hexdigest()
            await conn.execute(
                """INSERT INTO kb_documents (document_id, version, title, text, scope, tenant_id, status, source_kind,
                                             content_sha256, active, index_version, indexed_at)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11, now())
                   ON CONFLICT (document_id, version) DO UPDATE SET title=EXCLUDED.title, text=EXCLUDED.text,
                     scope=EXCLUDED.scope, tenant_id=EXCLUDED.tenant_id, status=EXCLUDED.status,
                     source_kind=EXCLUDED.source_kind, content_sha256=EXCLUDED.content_sha256,
                     active=EXCLUDED.active, index_version=EXCLUDED.index_version, indexed_at=now()""",
                d["document_id"], int(d["version"]), d["title"], d["text"], d["scope"], d.get("tenant_id"),
                d["status"], d.get("source_kind", "manual"), content_sha, active, index_version)
        for d, c in all_chunks:
            active = act[d["document_id"]] == int(d["version"])
            await conn.execute(
                """INSERT INTO kb_chunks (chunk_id, point_id, document_id, version, chunk_index, text, start_char,
                                          end_char, active, collection, index_version)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                   ON CONFLICT (chunk_id) DO UPDATE SET text=EXCLUDED.text, start_char=EXCLUDED.start_char,
                     end_char=EXCLUDED.end_char, active=EXCLUDED.active, collection=EXCLUDED.collection,
                     index_version=EXCLUDED.index_version""",
                c.chunk_id, point_id_for(c.chunk_id), c.document_id, c.version, c.chunk_index, c.text, c.start, c.end,
                active, vs.kb_collection, index_version)
        # Documents whose version became inactive in this corpus are switched off in SQL as well.
        for doc_id, ver in act.items():
            await conn.execute("UPDATE kb_documents SET active = (version = $2) WHERE document_id = $1",
                               doc_id, ver if ver is not None else -1)
            await conn.execute("UPDATE kb_chunks SET active = (version = $2) WHERE document_id = $1",
                               doc_id, ver if ver is not None else -1)
        await conn.execute(
            """INSERT INTO index_state (name, value, updated_at) VALUES ($1, $2, now())
               ON CONFLICT (name) DO UPDATE SET value = EXCLUDED.value, updated_at = now()""",
            vs.kb_collection, {"index_version": index_version, "avg_len": avg_len, "documents": len(docs),
                               "chunks": len(all_chunks), "embedding_model": cfg.embedding_model,
                               "embedding_provider": cfg.embedding_provider})
    return {"index_version": index_version, "documents": len(docs), "chunks": len(all_chunks),
            "active_documents": sum(1 for v in act.values() if v is not None), "collection": vs.kb_collection,
            "points_in_store": await vs.count_kb()}
