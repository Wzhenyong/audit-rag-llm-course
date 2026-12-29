"""Retrieval pipeline (flow #6, #7) with pluggable strategies + multi-channel recall."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import RECALL_K, TOP_K
from .index import Embedder, Reranker, VectorStore, rrf_fuse, lexical_rewrite, tokenize_zh


@dataclass
class Hit:
    chunk_id: str
    text: str
    title: str = ""
    section_path: str = ""
    page: int = 0
    chunk_type: str = "text"
    score: float = 0.0
    dense_score: float | None = None
    bm25_score: float | None = None
    rerank_score: float | None = None
    source_url: str = ""

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "title": self.title,
            "section_path": self.section_path,
            "page": self.page,
            "chunk_type": self.chunk_type,
            "score": self.score,
            "dense_score": self.dense_score,
            "bm25_score": self.bm25_score,
            "rerank_score": self.rerank_score,
            "text": self.text,
            "source_url": self.source_url,
        }


def _to_hit(chunk: dict, score: float, dense=None, bm25=None, rerank=None) -> Hit:
    return Hit(
        chunk_id=chunk.get("chunk_id", ""),
        text=chunk.get("text", ""),
        title=chunk.get("title", ""),
        section_path=chunk.get("section_path", ""),
        page=chunk.get("page_start", chunk.get("page", 0)),
        chunk_type=chunk.get("chunk_type", "text"),
        score=score,
        dense_score=dense,
        bm25_score=bm25,
        rerank_score=rerank,
        source_url=chunk.get("source_url", ""),
    )


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, reranker: Reranker | None = None,
                 top_k: int = TOP_K, recall_k: int = RECALL_K, rrf_k: int = 60):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.top_k = top_k
        self.recall_k = recall_k
        self.rrf_k = rrf_k

    # ------------------------------------------------------------- channels
    def dense(self, query: str, k: int | None = None) -> list[Hit]:
        k = k or self.recall_k
        res = self.store.dense_search(query, k, self.embedder)
        return [_to_hit(self.store.chunks[i], s, dense=s) for i, s in res]

    def sparse(self, query: str, k: int | None = None) -> list[Hit]:
        k = k or self.recall_k
        res = self.store.bm25_search(query, k)
        return [_to_hit(self.store.chunks[i], s, bm25=s) for i, s in res]

    def hybrid(self, query: str, k: int | None = None, use_rewrite: bool = True) -> list[Hit]:
        """Multi-channel recall: dense (+ rewritten query) + BM25, fused with RRF."""
        k = k or self.recall_k
        q = query
        rankings: list[list[tuple[int, float]]] = []
        dense_res = self.store.dense_search(q, min(k * 2, self.store.n_chunks), self.embedder)
        rankings.append(dense_res)
        if use_rewrite:
            q2 = lexical_rewrite(query)
            if q2 != q:
                rankings.append(self.store.dense_search(q2, min(k * 2, self.store.n_chunks), self.embedder))
        rankings.append(self.store.bm25_search(q, min(k * 2, self.store.n_chunks)))
        fused = rrf_fuse(rankings, rrf_k=self.rrf_k)[:k]
        dense_map = {i: s for i, s in dense_res}
        bm25_map = {i: s for i, s in self.store.bm25_search(q, min(k * 2, self.store.n_chunks))}
        return [_to_hit(self.store.chunks[i], s, dense=dense_map.get(i), bm25=bm25_map.get(i)) for i, s in fused]

    # ------------------------------------------------------------- pipeline
    def retrieve(self, query: str, mode: str = "hybrid", use_rerank: bool = True,
                 top_k: int | None = None, recall_k: int | None = None) -> list[Hit]:
        """mode: dense | sparse | hybrid. Returns top_k hits (reranked if requested)."""
        top_k = top_k or self.top_k
        recall_k = recall_k or max(self.recall_k, top_k)
        if mode == "dense":
            cands = self.dense(query, recall_k)
        elif mode == "sparse":
            cands = self.sparse(query, recall_k)
        elif mode == "hybrid":
            cands = self.hybrid(query, recall_k)
        else:
            raise ValueError(mode)

        if use_rerank and self.reranker is not None and cands:
            dicts = [h.to_dict() for h in cands]
            ranked = self.reranker.rerank(query, dicts, top_n=top_k)
            hits = []
            for d in ranked:
                hits.append(Hit(
                    chunk_id=d["chunk_id"], text=d["text"], title=d.get("title", ""),
                    section_path=d.get("section_path", ""), page=d.get("page", 0),
                    chunk_type=d.get("chunk_type", "text"), score=d.get("rerank_score", 0.0),
                    dense_score=d.get("dense_score"), bm25_score=d.get("bm25_score"),
                    rerank_score=d.get("rerank_score"), source_url=d.get("source_url", ""),
                ))
            return hits
        return cands[:top_k]


__all__ = ["Retriever", "Hit"]
