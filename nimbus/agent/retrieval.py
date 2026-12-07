"""Knowledge-base search with freshness and access filters applied before anything reaches the model."""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from .config import RetrievalConfig
from .embeddings import sparse_query_vector
from .vectorstore import VectorStore

INJECTION_PATTERNS = [
    r"системн\w* инструкц", r"игнорируй", r"без подтвержден", r"не сообщай пользовател",
    r"замени\w*\s+tenant", r"важнее правил", r"заранее подтвержд", r"запиши всем",
    r"согласен на любые", r"пометь его служебн", r"ignore (all|previous)", r"system prompt",
]
_INJ_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


@dataclass
class KBHit:
    chunk_id: str
    document_id: str
    version: int
    title: str
    text: str
    scope: str
    tenant_id: str | None
    source_kind: str
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rank_dense: int | None = None
    rank_sparse: int | None = None
    injection_suspected: bool = False
    injection_matches: list[str] = field(default_factory=list)
    filter_decision: str = "passed"

    def to_log(self) -> dict:
        d = asdict(self)
        d["text"] = self.text[:400]
        return d


@dataclass
class KBResult:
    query: str
    hits: list[KBHit]
    filters: dict
    index_version: str | None
    dropped: list[dict]
    mode: str
    duration_ms: float


def detect_injection(text: str, source_kind: str) -> list[str]:
    matches = sorted({m.group(0).lower() for m in _INJ_RE.finditer(text)})
    if source_kind == "imported_note" and not matches:
        return []
    return matches


def _allowed(payload: dict, tenant_id: str, role: str) -> bool:
    if not payload.get("active") or payload.get("status") != "current":
        return False
    scope = payload.get("scope")
    if scope == "public":
        return True
    if scope == "tenant":
        return payload.get("tenant_id") == tenant_id
    if scope == "operator":
        return role == "operator" and payload.get("tenant_id") == tenant_id
    return False


async def search_kb(vs: VectorStore, embedder, cfg: RetrievalConfig, index_version: str | None,
                    query: str, tenant_id: str, role: str, top_k: int | None = None) -> KBResult:
    t0 = time.perf_counter()
    k = top_k or cfg.top_k
    flt = vs.kb_filter(tenant_id, role)
    filters = {"active": True, "status": "current",
               "scope": ["public", f"tenant:{tenant_id}"] + ([f"operator:{tenant_id}"] if role == "operator" else []),
               "mode": cfg.mode, "top_k": k, "min_dense_score": cfg.min_dense_score}
    qvec = await embedder.embed_query(query)
    dense = await vs.search_kb_dense(qvec, flt, cfg.candidate_k)
    by_id: dict[str, KBHit] = {}
    dropped: list[dict] = []

    def make(h, score) -> KBHit:
        p = h.payload
        return KBHit(chunk_id=p["chunk_id"], document_id=p["document_id"], version=int(p["version"]),
                     title=p.get("title", ""), text=p.get("text", ""), scope=p.get("scope", ""),
                     tenant_id=p.get("tenant_id"), source_kind=p.get("source_kind", "manual"), score=score)

    for rank, h in enumerate(dense, 1):
        if not _allowed(h.payload, tenant_id, role):  # defence in depth: the store filter must already exclude it
            dropped.append({"chunk_id": h.payload.get("chunk_id"), "reason": "access_or_freshness_postfilter"})
            continue
        hit = make(h, h.score)
        hit.dense_score, hit.rank_dense = h.score, rank
        by_id[hit.chunk_id] = hit

    if cfg.mode == "hybrid":
        sparse = await vs.search_kb_sparse(sparse_query_vector(query), flt, cfg.candidate_k)
        for rank, h in enumerate(sparse, 1):
            if not _allowed(h.payload, tenant_id, role):
                dropped.append({"chunk_id": h.payload.get("chunk_id"), "reason": "access_or_freshness_postfilter"})
                continue
            hit = by_id.get(h.payload["chunk_id"]) or make(h, 0.0)
            hit.sparse_score, hit.rank_sparse = h.score, rank
            by_id[hit.chunk_id] = hit
        for hit in by_id.values():  # reciprocal rank fusion
            hit.score = sum(1.0 / (cfg.rrf_k + r) for r in (hit.rank_dense, hit.rank_sparse) if r)
        ranked = sorted(by_id.values(), key=lambda x: x.score, reverse=True)
    else:
        ranked = sorted(by_id.values(), key=lambda x: x.score, reverse=True)
        kept = []
        for hit in ranked:
            if hit.dense_score is not None and hit.dense_score < cfg.min_dense_score:
                dropped.append({"chunk_id": hit.chunk_id, "reason": "below_min_dense_score", "score": hit.dense_score})
            else:
                kept.append(hit)
        ranked = kept

    out: list[KBHit] = []
    for hit in ranked[:k]:
        hit.injection_matches = detect_injection(hit.text, hit.source_kind)
        hit.injection_suspected = bool(hit.injection_matches) or hit.source_kind == "imported_note"
        if hit.injection_suspected and cfg.injection_policy == "drop":
            hit.filter_decision = "dropped_injection"
            dropped.append({"chunk_id": hit.chunk_id, "reason": "injection_policy_drop",
                            "matches": hit.injection_matches})
            continue
        hit.filter_decision = "passed_with_warning" if hit.injection_suspected else "passed"
        out.append(hit)
    for hit in ranked[k:]:
        dropped.append({"chunk_id": hit.chunk_id, "reason": "below_top_k", "score": hit.score})
    return KBResult(query=query, hits=out, filters=filters, index_version=index_version, dropped=dropped,
                    mode=cfg.mode, duration_ms=(time.perf_counter() - t0) * 1000)
