"""Ablation experiments E1-E5 for the retrieval pipeline (no LLM required).

Outputs results/E1_chunking.json ... results/E5_topk.json and results/ablation_summary.json.

E1 chunking: strategy {structure,fixed,recursive} x size {256,512,1024} x overlap {0,64,128}
E2 embedding: 4 candidates (bge-small/base, m3e-base, gte-base-zh) - fixed chunking
E3 retrieval: dense | sparse (BM25) | hybrid (RRF) - fixed embedding
E4 rerank: without vs with bge-reranker-base
E5 top-k: k in {1,3,5,10,20}

Run: python scripts/run_ablation.py [--fast]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.chunk import chunk_docs, load_parsed  # noqa: E402
from src.index import EMBED_CANDIDATES, Embedder, Reranker, VectorStore  # noqa: E402
from src.retrieval import Retriever  # noqa: E402
from src.evaluate import evaluate_retrieval, save_result  # noqa: E402
from src.utils import set_seed  # noqa: E402

RESULTS = ROOT / "results"
TESTSET = ROOT / "eval" / "testset.jsonl"
INDEX_DIR = ROOT / "data" / "processed" / "index"

# local model dirs (downloaded from ModelScope)
EMBED_PATHS = {
    "bge-small-zh-v1.5": ROOT / "models" / "bge-small-zh-v1.5",
    "bge-base-zh-v1.5": ROOT / "models" / "bge-base-zh-v1.5",
    "m3e-base": ROOT / "models" / "m3e-base",
    "gte-base-zh": ROOT / "models" / "gte-base-zh",
}
RERANK_PATH = ROOT / "models" / "bge-reranker-base"


def load_testset() -> list[dict]:
    return [json.loads(l) for l in TESTSET.read_text(encoding="utf-8").splitlines() if l.strip()]


def index_corpus_docs() -> list[dict]:
    """Index corpus: unique official PDFs + samples (same selection as build_index_corpus)."""
    import re, hashlib
    dicts = load_parsed()
    def norm_title(t):
        t = re.sub(r"^3\.\d+\.", "", t)
        t = re.sub(r"^[12]\.", "", t)
        t = re.sub(r"（[^）]*修订）", "", t)
        return re.sub(r"\s+", "", t)
    official, samples = [], []
    for d in dicts:
        title, fmt = d.get("title", ""), d.get("fmt", "")
        if fmt == "pdf" and "扫描件" not in title:
            official.append(d)
        elif fmt in ("docx", "table"):
            samples.append(d)
        elif fmt == "md" and title in ("审计报告要素示例", "审计准则条款对照表"):
            samples.append(d)
    seen, kept = set(), []
    for d in official:
        key = (norm_title(d.get("title", "")), re.sub(r"\s+", "", "".join(b.get("text", "") for b in d.get("blocks", []))[:300]))
        if key in seen:
            continue
        seen.add(key)
        kept.append(d)
    return kept + samples


def build_store_for_chunks(chunks, embed_name, index_dir: Path):
    emb = Embedder(str(EMBED_PATHS.get(embed_name, embed_name)), batch_size=64)
    store = VectorStore(index_dir)
    store.build(chunks, emb)
    store.save()
    return store, emb, emb.model_name


def run_e1(testset, docs, base_embed="bge-small-zh-v1.5") -> dict:
    """Chunking strategy x size x overlap, using dense retrieval (k=5) only."""
    sizes = [256, 512, 1024]
    overlaps = [0, 64, 128]
    strategies = ["structure", "fixed", "recursive"]
    out = []
    emb_path = str(EMBED_PATHS[base_embed])
    emb = Embedder(emb_path, batch_size=64)
    for strat in strategies:
        for size in sizes:
            for ov in overlaps:
                # invalid combo guard: overlap >= size
                if ov >= size:
                    continue
                tag = f"{strat}_{size}_{ov}"
                t0 = time.time()
                chunks = chunk_docs(docs, strategy=strat, size=size, overlap=ov)
                store = VectorStore(INDEX_DIR / "ablation" / tag)
                store.build([{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "title": c.title, "text": c.text,
                              "section_path": c.section_path, "page_start": c.page_start,
                              "page_end": c.page_end, "chunk_type": c.chunk_type, "source_url": c.source_url,
                              "strategy": c.strategy} for c in chunks], emb)
                store.save()
                ret = Retriever(store, emb, None, top_k=5, recall_k=20)
                res = evaluate_retrieval(ret, testset, ks=(1, 3, 5), mode="dense", use_rerank=False)
                s = res["summary"]
                s.update({"strategy": strat, "size": size, "overlap": ov, "n_chunks": store.n_chunks,
                          "build_sec": round(time.time() - t0, 1)})
                out.append({"config": tag, "summary": s})
                print(f"E1 {tag:28s} n={store.n_chunks:5d} R@5={s.get('recall@5',0):.3f} MRR={s['mrr']:.3f} nDCG@5={s.get('ndcg@5',0):.3f} ({time.time()-t0:.0f}s)", flush=True)
                # free memory
                store.chunks = None
                del store
    return {"experiment": "E1_chunking", "runs": out}


def run_e2(testset, docs, base_chunks) -> dict:
    out = []
    for name in ["bge-small-zh-v1.5", "bge-base-zh-v1.5", "m3e-base", "gte-base-zh"]:
        t0 = time.time()
        emb = Embedder(str(EMBED_PATHS[name]), batch_size=64)
        store = VectorStore(INDEX_DIR / "ablation" / f"embed_{name}")
        store.build([{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"], "text": c["text"],
                      "section_path": c.get("section_path", ""), "page_start": c.get("page_start", 1),
                      "page_end": c.get("page_end", 1), "chunk_type": c.get("chunk_type", "text"),
                      "source_url": c.get("source_url", ""), "strategy": c.get("strategy", "")} for c in base_chunks], emb)
        store.save()
        ret = Retriever(store, emb, None, top_k=5, recall_k=20)
        res = evaluate_retrieval(ret, testset, ks=(1, 3, 5), mode="dense", use_rerank=False)
        s = res["summary"]
        s.update({"embed_model": name, "embed_dim": store.meta.get("embed_dim"),
                  "embed_sec": store.meta.get("embed_sec"), "n_chunks": store.n_chunks,
                  "index_bytes": (INDEX_DIR / "ablation" / f"embed_{name}" / "index.faiss").stat().st_size if (INDEX_DIR / "ablation" / f"embed_{name}" / "index.faiss").exists() else 0})
        out.append({"config": name, "summary": s})
        print(f"E2 {name:24s} dim={s['embed_dim']} R@5={s.get('recall@5',0):.3f} MRR={s['mrr']:.3f} lat={s['avg_latency_sec']:.3f}s dense_only", flush=True)
        del store, emb
    return {"experiment": "E2_embedding", "runs": out}


def run_e3_e4(testset, store, emb, reranker) -> tuple[dict, dict]:
    ret = Retriever(store, emb, reranker, top_k=5, recall_k=20)
    e3 = []
    for mode in ["dense", "sparse", "hybrid"]:
        res = evaluate_retrieval(ret, testset, ks=(1, 3, 5, 10), mode=mode, use_rerank=False)
        e3.append({"config": mode, "summary": res["summary"]})
        print(f"E3 {mode:8s} R@5={res['summary'].get('recall@5',0):.3f} MRR={res['summary']['mrr']:.3f}", flush=True)
    e4 = []
    for mode in ["dense", "hybrid"]:
        for rr in [False, True]:
            res = evaluate_retrieval(ret, testset, ks=(1, 3, 5, 10), mode=mode, use_rerank=rr)
            e4.append({"config": f"{mode}_rerank={rr}", "summary": res["summary"]})
            print(f"E4 {mode:8s} rerank={rr} R@5={res['summary'].get('recall@5',0):.3f} MRR={res['summary']['mrr']:.3f} lat={res['summary']['avg_latency_sec']:.3f}s", flush=True)
    return ({"experiment": "E3_retrieval", "runs": e3}, {"experiment": "E4_rerank", "runs": e4})


def main() -> None:
    set_seed()
    fast = "--fast" in sys.argv
    testset = load_testset()
    docs = index_corpus_docs()
    print(f"testset={len(testset)} docs={len(docs)}")
    base_file = ROOT / "data" / "processed" / "chunks_index.jsonl"
    base_chunks = [json.loads(l) for l in base_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    RESULTS.mkdir(exist_ok=True)

    only = [a for a in sys.argv[1:] if a.startswith("--only=")]
    only = only[0].split("=")[1].split(",") if only else ["E1", "E2", "E3", "E4", "E5"]

    if "E1" in only:
        r = run_e1(testset, docs)
        save_result("E1_chunking", r)
    if "E2" in only or "E3" in only or "E4" in only or "E5" in only:
        emb = Embedder(str(EMBED_PATHS["bge-small-zh-v1.5"]), batch_size=64)
        store = VectorStore(INDEX_DIR).load()
        if "E2" in only:
            save_result("E2_embedding", run_e2(testset, docs, base_chunks))
        reranker = Reranker(str(RERANK_PATH)) if ("E4" in only or "E5" in only) else None
        if "E3" in only or "E4" in only:
            e3, e4 = run_e3_e4(testset, store, emb, reranker)
            if "E3" in only:
                save_result("E3_retrieval", e3)
            if "E4" in only:
                save_result("E4_rerank", e4)
        if "E5" in only:
            ret = Retriever(store, emb, reranker, top_k=20, recall_k=20)
            e5 = []
            for mode in ["dense", "hybrid"]:
                for k in [1, 3, 5, 10, 20]:
                    res = evaluate_retrieval(ret, testset, ks=(1, 3, 5, 10, 20), mode=mode, use_rerank=True, top_k=k, recall_k=20)
                    e5.append({"config": f"{mode}_top{k}", "summary": res["summary"]})
                    print(f"E5 {mode:8s} top{k:2d} R@5={res['summary'].get('recall@5',0):.3f} MRR={res['summary']['mrr']:.3f}", flush=True)
            save_result("E5_topk", {"experiment": "E5_topk", "runs": e5})


if __name__ == "__main__":
    main()
