"""Final configuration ablation: E3 retrieval / E4 rerank / E5 top-k on the best
embedding (gte-base-zh) and best chunking (structure, 512/64, index_gte).

Run: python scripts/run_ablation_final.py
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

from src.index import Embedder, Reranker, VectorStore  # noqa: E402
from src.retrieval import Retriever  # noqa: E402
from src.evaluate import evaluate_retrieval, save_result  # noqa: E402
from src.utils import set_seed  # noqa: E402

RES = ROOT / "results"
TESTSET = ROOT / "eval" / "testset.jsonl"


def main():
    set_seed()
    items = [json.loads(l) for l in TESTSET.read_text(encoding="utf-8").splitlines() if l.strip()]
    store = VectorStore(ROOT / "data" / "processed" / "index_gte").load()
    emb = Embedder(str(ROOT / "models" / "gte-base-zh"), batch_size=64)
    rr = Reranker(str(ROOT / "models" / "bge-reranker-base"))
    ret = Retriever(store, emb, rr, top_k=5, recall_k=20)

    e3 = []
    for mode in ["dense", "sparse", "hybrid"]:
        res = evaluate_retrieval(ret, items, ks=(1, 3, 5, 10), mode=mode, use_rerank=False)
        e3.append({"config": mode, "summary": res["summary"]})
        print(f"FINAL E3 {mode:8s} R@5={res['summary']['recall@5']:.3f} MRR={res['summary']['mrr']:.3f} nDCG@5={res['summary']['ndcg@5']:.3f}", flush=True)
    save_result("E3_retrieval_final", {"experiment": "E3_retrieval_final", "embed": "gte-base-zh", "runs": e3})

    e4 = []
    for mode in ["dense", "hybrid"]:
        for use in [False, True]:
            res = evaluate_retrieval(ret, items, ks=(1, 3, 5, 10), mode=mode, use_rerank=use)
            e4.append({"config": f"{mode}_rerank={use}", "summary": res["summary"]})
            print(f"FINAL E4 {mode:8s} rerank={use} R@5={res['summary']['recall@5']:.3f} MRR={res['summary']['mrr']:.3f} lat={res['summary']['avg_latency_sec']:.3f}s", flush=True)
    save_result("E4_rerank_final", {"experiment": "E4_rerank_final", "embed": "gte-base-zh", "runs": e4})

    e5 = []
    for mode in ["dense", "hybrid"]:
        for use in [False, True]:
            for k in [1, 3, 5, 10, 20]:
                res = evaluate_retrieval(ret, items, ks=(1, 3, 5, 10), mode=mode, use_rerank=use, top_k=k, recall_k=20)
                e5.append({"config": f"{mode}_rerank={use}_top{k}", "summary": res["summary"]})
                print(f"FINAL E5 {mode:8s} rerank={use} top{k:2d} R@5={res['summary']['recall@5']:.3f} MRR={res['summary']['mrr']:.3f}", flush=True)
    save_result("E5_topk_final", {"experiment": "E5_topk_final", "embed": "gte-base-zh", "runs": e5})


if __name__ == "__main__":
    main()
