"""Retriever over catalogue chunks: BM25, dense, or hybrid (reciprocal rank fusion)."""

from __future__ import annotations

from dataclasses import dataclass

from ..data.catalog import Chunk
from .bm25 import BM25Index
from .dense import DenseIndex, EmbedFn


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(
        self, chunks: list[Chunk], embed: EmbedFn | None = None, mode: str = "bm25", rrf_k: int = 60
    ):
        if mode not in {"bm25", "dense", "hybrid"}:
            raise ValueError(f"unknown retrieval mode {mode!r}")
        if mode != "bm25" and embed is None:
            raise ValueError(f"mode {mode!r} needs an embedding function")
        self.chunks, self.mode, self.rrf_k = chunks, mode, rrf_k
        texts = [c.text for c in chunks]
        self.bm25 = BM25Index(texts) if mode in {"bm25", "hybrid"} else None
        self.dense = DenseIndex(texts, embed) if mode in {"dense", "hybrid"} else None

    def search(self, query: str, k: int = 4) -> list[Hit]:
        if self.mode == "bm25":
            ranked = self.bm25.search(query, k)
        elif self.mode == "dense":
            ranked = self.dense.search(query, k)
        else:
            ranked = self._fuse(query, k)
        return [Hit(self.chunks[r.index], r.score) for r in ranked]

    def _fuse(self, query: str, k: int):
        from .bm25 import ScoredDoc

        depth = max(k * 4, 20)
        fused: dict[int, float] = {}
        for ranked in (self.bm25.search(query, depth), self.dense.search(query, depth)):
            for rank, doc in enumerate(ranked):
                fused[doc.index] = fused.get(doc.index, 0.0) + 1.0 / (self.rrf_k + rank + 1)
        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [ScoredDoc(i, s) for i, s in best]
