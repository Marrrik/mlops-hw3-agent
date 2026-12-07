"""Dense embeddings (fastembed ONNX on CPU, or a deterministic hash embedder for tests)
and a BM25-style sparse encoder for hybrid search."""
from __future__ import annotations

import asyncio
import hashlib
import math
import re
import zlib
from collections import Counter

_TOKEN_RE = re.compile(r"[0-9a-zа-яё]+(?:-[0-9a-zа-яё]+)*", re.IGNORECASE)
_RU_ENDINGS = sorted(
    ["ами", "ями", "ого", "его", "ому", "ему", "ыми", "ими", "иях", "ях", "ах", "ов", "ев", "ей", "ий",
     "ый", "ой", "ая", "яя", "ое", "ее", "ие", "ые", "ую", "юю", "ом", "ем", "ам", "ям", "ия", "ья",
     "ть", "ет", "ют", "ит", "ат", "ят", "а", "я", "о", "е", "ы", "и", "у", "ю", "ь"],
    key=len, reverse=True)
_STOP = set("и в во на не что это как по к ко с со из за для от до о об же ли или а но у при над под "
            "the a an of to in on for is are".split())


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens with a crude Russian suffix stripper; codes like NOTE-731 are kept
    whole and also split into parts."""
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower().replace("ё", "е")):
        parts = [raw] + (raw.split("-") if "-" in raw else [])
        for tok in parts:
            if tok in _STOP or not tok:
                continue
            if len(tok) > 4 and not tok[-1].isdigit():
                for end in _RU_ENDINGS:
                    if tok.endswith(end) and len(tok) - len(end) >= 3:
                        tok = tok[: -len(end)]
                        break
            out.append(tok)
    return out


def _term_id(tok: str) -> int:
    return zlib.crc32(tok.encode("utf-8")) & 0x7FFFFFFF


def sparse_doc_vector(text: str, avg_len: float, k1: float = 1.2, b: float = 0.75) -> tuple[list[int], list[float]]:
    """BM25 term-frequency part; Qdrant applies IDF (sparse vector modifier=idf)."""
    toks = tokenize(text)
    tf = Counter(toks)
    dl = max(len(toks), 1)
    idx, val = [], []
    for tok, f in tf.items():
        idx.append(_term_id(tok))
        val.append(f * (k1 + 1) / (f + k1 * (1 - b + b * dl / max(avg_len, 1.0))))
    return _dedupe(idx, val)


def sparse_query_vector(text: str) -> tuple[list[int], list[float]]:
    tf = Counter(tokenize(text))
    return _dedupe([_term_id(t) for t in tf], [1.0 for _ in tf])


def _dedupe(idx: list[int], val: list[float]) -> tuple[list[int], list[float]]:
    acc: dict[int, float] = {}
    for i, v in zip(idx, val):
        acc[i] = acc.get(i, 0.0) + v
    keys = sorted(acc)
    return keys, [acc[k] for k in keys]


class HashEmbedder:
    """Deterministic bag-of-tokens + char-trigram hashing embedder. For tests only."""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        toks = tokenize(text)
        feats = toks + [t[i:i + 3] for t in toks for i in range(max(len(t) - 2, 1))]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class FastEmbedder:
    """fastembed (ONNX Runtime, CPU). e5 models need 'query: ' / 'passage: ' prefixes."""

    _cache: dict[str, object] = {}

    def __init__(self, model_name: str, cache_dir: str, threads: int | None = None):
        from fastembed import TextEmbedding

        key = f"{model_name}|{cache_dir}"
        if key not in self._cache:
            self._cache[key] = TextEmbedding(model_name=model_name, cache_dir=cache_dir, threads=threads)
        self._model = self._cache[key]
        self.name = model_name
        self._e5 = "e5" in model_name.lower()
        self.dim = len(next(iter(self._model.embed(["probe"]))))
        self._lock = asyncio.Lock()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._model.embed(texts, batch_size=16)]

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        texts = [("passage: " + t) if self._e5 else t for t in texts]
        async with self._lock:
            return await asyncio.to_thread(self._embed, texts)

    async def embed_query(self, text: str) -> list[float]:
        text = ("query: " + text) if self._e5 else text
        async with self._lock:
            return (await asyncio.to_thread(self._embed, [text]))[0]


def make_embedder(provider: str, model: str, cache_dir: str):
    if provider == "hash":
        return HashEmbedder()
    return FastEmbedder(model, cache_dir)


def embedder_slug(provider: str, model: str) -> str:
    if provider == "hash":
        return "hash256"
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")[-40:]
