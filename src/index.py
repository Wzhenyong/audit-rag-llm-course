"""Embedding + vector index + sparse (BM25) index + hybrid retrieval (flows #4-#6)."""
from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import (
    EMBED_MODEL,
    RRF_K,
    ROOT,
)

INDEX_DIR = ROOT / "data" / "processed" / "index"

# Model registry: name -> (hf_id, dim, note). Dimension used only for reporting.
EMBED_CANDIDATES = {
    "bge-small-zh-v1.5": ("BAAI/bge-small-zh-v1.5", 512, "轻量中文 BGE，512 维"),
    "bge-base-zh-v1.5": ("BAAI/bge-base-zh-v1.5", 768, "中文 BGE base，768 维"),
    "m3e-base": ("moka-ai/m3e-base", 768, "M3E 中文句向量，768 维"),
    "text2vec-base-chinese": ("shibing624/text2vec-base-chinese", 768, "Text2Vec 中文，768 维"),
    "gte-base-zh": ("thenlper/gte-base-zh", 768, "GTE 中文 base，768 维"),
}


class Embedder:
    def __init__(self, model_name: str | None = None, device: str | None = None, batch_size: int = 32, max_length: int = 512):
        self.model_name = model_name or EMBED_MODEL
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device or ("cuda" if self._cuda() else "cpu")
        self._model = None

    @staticmethod
    def _cuda() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    def _load(self):
        if self._model is not None:
            return self._model
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(self.model_name, device=self.device)
        self._model.max_seq_length = self.max_length
        return self._model

    def encode(self, texts: list[str], normalize: bool = True, show_progress: bool = False) -> np.ndarray:
        model = self._load()
        vecs = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype="float32")

    # BGE-zh-v1.5 / m3e / gte all benefit from a retrieval instruction on the query side.
    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a query with the model-specific retrieval instruction prefix."""
        name = (self.model_name or "").lower()
        if any(k in name for k in ("bge-small", "bge-base", "bge-large")):
            text = self.QUERY_INSTRUCTION + query
        else:
            text = query
        return self.encode([text])

    @property
    def dim(self) -> int:
        # avoid loading model just to get dim if registry knows it
        for k, (hf, d, _n) in EMBED_CANDIDATES.items():
            if hf == self.model_name:
                return d
        return int(self._load().get_sentence_embedding_dimension())


class Reranker:
    """Cross-encoder reranker (bge-reranker-base by default)."""

    def __init__(self, model_name: str | None = None, device: str | None = None, max_length: int = 512):
        self.model_name = model_name or os.environ.get("RAG_RERANK_MODEL", "BAAI/bge-reranker-base")
        self.device = device or ("cuda" if Embedder._cuda() else "cpu")
        self.max_length = max_length
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        from sentence_transformers import CrossEncoder
        self._model = CrossEncoder(self.model_name, device=self.device, max_length=self.max_length)
        return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        m = self._load()
        pairs = [(query, p) for p in passages]
        scores = m.predict(pairs, batch_size=16, show_progress_bar=False)
        return [float(s) for s in scores]

    def rerank(self, query: str, items: list[dict], top_n: int = 5) -> list[dict]:
        """items: list of dicts with 'text'. Returns items with 'rerank_score', sorted desc."""
        if not items:
            return []
        scores = self.score(query, [it.get("text", "") for it in items])
        for it, s in zip(items, scores):
            it["rerank_score"] = s
        return sorted(items, key=lambda x: x["rerank_score"], reverse=True)[:top_n]


# --------------------------------------------------------------------- FAISS
def embed_input(chunk: dict) -> str:
    """Text fed to the embedding model: title + section path + chunk body.

    The body is what gets displayed/cited; the title prefix is critical for
    queries that name a standard by number (e.g. "审计准则第1101号...").
    """
    title = (chunk.get("title") or "").strip()
    section = (chunk.get("section_path") or "").strip()
    body = (chunk.get("text") or "").strip()
    prefix = ""
    if title:
        prefix += f"《{title}》"
    if section:
        prefix += f"{section}\n"
    elif title:
        prefix += "\n"
    return prefix + body


def build_faiss_index(vectors: np.ndarray, index_type: str = "flat", nlist: int = 64) -> "FAISSIndex":
    import faiss  # type: ignore
    dim = int(vectors.shape[1])
    n = vectors.shape[0]
    if index_type == "flat" or n < nlist * 4:
        index = faiss.IndexFlatIP(dim)
    elif index_type == "ivf":
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
    elif index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, 32)
        index.metric_type = faiss.METRIC_INNER_PRODUCT
    else:
        raise ValueError(index_type)
    index.add(vectors)
    return FAISSIndex(index)


class FAISSIndex:
    def __init__(self, index):
        self.index = index

    def search(self, query_vecs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores, ids = self.index.search(query_vecs.astype("float32"), k)
        return scores, ids

    def save(self, path: Path):
        import faiss  # type: ignore
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))

    @staticmethod
    def load(path: Path) -> "FAISSIndex":
        import faiss  # type: ignore
        return FAISSIndex(faiss.read_index(str(path)))

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)


# ---------------------------------------------------------------------- BM25
def tokenize_zh(text: str) -> list[str]:
    """Chinese-friendly tokenizer: jieba if available, else char bigrams."""
    try:
        import jieba  # type: ignore
        toks = [t.strip() for t in jieba.lcut(text) if t.strip()]
        return [t.lower() for t in toks]
    except Exception:
        t = text.lower()
        # fallback: CJK char bigrams + ascii words
        import re
        out = re.findall(r"[a-z0-9]+", t)
        cjk = re.findall(r"[\u4e00-\u9fff]", t)
        out.extend("".join(cjk[i : i + 2]) for i in range(max(0, len(cjk) - 1)))
        return out or [t[:2]]


class BM25Index:
    def __init__(self, texts: list[str] | None = None, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.texts = texts or []
        self.retriever = None
        if self.texts:
            self.build(self.texts)

    def build(self, texts: list[str]):
        from rank_bm25 import BM25Okapi  # type: ignore
        self.texts = texts
        corpus = [tokenize_zh(t) for t in texts]
        self.retriever = BM25Okapi(corpus, k1=self.k1, b=self.b)

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        if self.retriever is None:
            return []
        toks = tokenize_zh(query)
        scores = self.retriever.get_scores(toks)
        order = np.argsort(-np.asarray(scores))[:k]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump({"texts": self.texts, "k1": self.k1, "b": self.b}, f)

    @staticmethod
    def load(path: Path) -> "BM25Index":
        with open(path, "rb") as f:
            d = pickle.load(f)
        return BM25Index(d["texts"], d.get("k1", 1.5), d.get("b", 0.75))


# ------------------------------------------------------------------ stores
class VectorStore:
    """Persisted collection: chunks + embeddings + FAISS + BM25."""

    def __init__(self, dirpath: Path | None = None):
        self.dir = Path(dirpath or INDEX_DIR)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.chunks: list[dict] = []
        self.vectors: np.ndarray | None = None
        self.faiss: FAISSIndex | None = None
        self.bm25: BM25Index | None = None
        self.meta: dict = {}

    # ---- build & persist
    def build(self, chunks: list[dict], embedder: Embedder, index_type: str = "flat"):
        # Documents usually cited by their title/number (e.g. "第1101号"), so we
        # prepend title + section path to the embedded text. The stored chunk text
        # stays clean for citation / display.
        texts = [embed_input(c) for c in chunks]
        t0 = time.time()
        vectors = embedder.encode(texts)
        embed_sec = time.time() - t0
        t1 = time.time()
        faiss_idx = build_faiss_index(vectors, index_type=index_type)
        faiss_sec = time.time() - t1
        t2 = time.time()
        bm25 = BM25Index(texts)
        bm25_sec = time.time() - t2
        self.chunks = chunks
        self.vectors = vectors
        self.faiss = faiss_idx
        self.bm25 = bm25
        self.meta = {
            "embed_model": embedder.model_name,
            "embed_dim": int(vectors.shape[1]),
            "n_chunks": len(chunks),
            "n_docs": len({c.get("doc_id") for c in chunks}),
            "index_type": index_type,
            "embed_sec": round(embed_sec, 2),
            "faiss_sec": round(faiss_sec, 2),
            "bm25_sec": round(bm25_sec, 2),
        }
        return self

    def save(self):
        (self.dir / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        np.save(self.dir / "vectors.npy", self.vectors)
        if self.faiss is not None:
            self.faiss.save(self.dir / "index.faiss")
        if self.bm25 is not None:
            self.bm25.save(self.dir / "bm25.pkl")
        (self.dir / "meta.json").write_text(json.dumps(self.meta, ensure_ascii=False, indent=1), encoding="utf-8")
        return self.dir

    def load(self):
        self.chunks = json.loads((self.dir / "chunks.json").read_text(encoding="utf-8"))
        vp = self.dir / "vectors.npy"
        if vp.exists():
            self.vectors = np.load(vp)
        if (self.dir / "index.faiss").exists():
            self.faiss = FAISSIndex.load(self.dir / "index.faiss")
        if (self.dir / "bm25.pkl").exists():
            self.bm25 = BM25Index.load(self.dir / "bm25.pkl")
        if (self.dir / "meta.json").exists():
            self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        return self

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    def chunk_by_id(self, cid: str) -> dict | None:
        for c in self.chunks:
            if c.get("chunk_id") == cid:
                return c
        return None

    # ---- retrieval
    def dense_search(self, query: str, k: int, embedder: Embedder) -> list[tuple[int, float]]:
        qv = embedder.encode_query(query)
        scores, ids = self.faiss.search(qv, min(k, self.n_chunks))
        out = []
        for s, i in zip(scores[0], ids[0]):
            if int(i) >= 0:
                out.append((int(i), float(s)))
        return out

    def bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        return self.bm25.search(query, k)

    def hybrid_search(self, query: str, k: int, embedder: Embedder, dense_k: int = 30, sparse_k: int = 30, rrf_k: int = RRF_K) -> list[tuple[int, float]]:
        """RRF fusion of dense and sparse rankings. Returns (chunk_idx, rrf_score)."""
        dense = self.dense_search(query, dense_k, embedder)
        sparse = self.bm25_search(query, sparse_k)
        return rrf_fuse([dense, sparse], rrf_k=rrf_k)[:k]


def rrf_fuse(rankings: list[list[tuple[int, float]]], rrf_k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion over multiple ranked lists of (id, score)."""
    agg: dict[int, float] = {}
    for rank_list in rankings:
        for rank, (idx, _score) in enumerate(rank_list):
            agg[idx] = agg.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
    return sorted(agg.items(), key=lambda x: -x[1])


def lexical_rewrite(query: str) -> str:
    """Light query normalisation for audit terminology (multi-channel recall helper)."""
    q = query.strip()
    q = q.replace(" ", "")
    return q


__all__ = [
    "Embedder", "Reranker", "VectorStore", "BM25Index", "FAISSIndex",
    "build_faiss_index", "rrf_fuse", "tokenize_zh", "EMBED_CANDIDATES",
    "lexical_rewrite", "embed_input",
]
