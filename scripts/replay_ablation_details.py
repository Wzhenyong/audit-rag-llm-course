"""Replay E1-E5 retrieval evaluations on frozen indexes and store per-question records.

This does NOT change the experiment design or hyper-parameters: it loads the
already-built ablation indexes (data/processed/index/ablation/* and index_gte),
re-runs the dense/BM25/hybrid retrievals described in the report, and writes
per-question details (retrieved chunk ids + metrics) next to the summaries
(results/E*_details.jsonl). Browser/CPU-only for E3-E5; E1/E2 reuse the local
embedding models bundled in the project.

Outputs:
  results/E1_chunking_details.jsonl
  results/E2_embedding_details.jsonl
  results/E3_retrieval_final_details.jsonl
  results/E4_rerank_final_details.jsonl
  results/E5_topk_final_details.jsonl
  results/E1-E5_summary_check.json   (recomputed mean vs stored summary)
  logs/replay_ablation_details.log

Run: python scripts/replay_ablation_details.py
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
from src.evaluate import evaluate_retrieval  # noqa: E402
from src.utils import set_seed  # noqa: E402

RESULTS = ROOT / "results"
TESTSET = ROOT / "eval" / "testset.jsonl"
INDEX = ROOT / "data" / "processed" / "index"
INDEX_ABL = INDEX / "ablation"
EMBED_PATHS = {
    "bge-small-zh-v1.5": ROOT / "models" / "bge-small-zh-v1.5",
    "bge-base-zh-v1.5": ROOT / "models" / "bge-base-zh-v1.5",
    "m3e-base": ROOT / "models" / "m3e-base",
    "gte-base-zh": ROOT / "models" / "gte-base-zh",
}


def load_items():
    return [json.loads(l) for l in TESTSET.read_text(encoding="utf-8").splitlines() if l.strip()]


def rows_compact(rows):
    """Keep qid/question/type + metrics + top retrieved ids (not the full chunk text)."""
    out = []
    for r in rows:
        out.append({
            "qid": r.get("qid"),
            "question": r.get("question"),
            "type": r.get("type"),
            "quotes": r.get("quotes"),
            "retrieved_ids": r.get("retrieved_ids"),
            "retrieved_titles": r.get("retrieved_titles"),
            "recall@5": r.get("recall@5"),
            "ndcg@5": r.get("ndcg@5"),
            "mrr": r.get("mrr"),
            "latency_sec": r.get("latency_sec"),
        })
    return out


def write_details(name: str, rows: list[dict]):
    p = RESULTS / f"{name}.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {p.name}: {len(rows)} rows", flush=True)


def replay_e1(items, checks):
    """E1: 27 chunking configs were evaluated with dense retrieval (bge-small)."""
    emb = Embedder(str(EMBED_PATHS["bge-small-zh-v1.5"]), batch_size=64)
    e1 = json.loads((RESULTS / "E1_chunking.json").read_text(encoding="utf-8"))
    all_rows = []
    for run in e1["runs"]:
        cfg = run["config"]
        store_dir = INDEX_ABL / cfg
        if not (store_dir / "chunks.json").exists():
            print("  skip (missing index)", cfg, flush=True)
            continue
        store = VectorStore(store_dir).load()
        ret = Retriever(store, emb, None, top_k=5, recall_k=20)
        res = evaluate_retrieval(ret, items, ks=(1, 3, 5), mode="dense", use_rerank=False)
        rows = rows_compact(res["rows"])
        for r in rows:
            r["config"] = cfg
        all_rows.extend(rows)
        s = res["summary"]
        stored = run["summary"]
        checks.append({"config": cfg, "metric": "recall@5",
                       "stored": round(stored.get("recall@5", 0), 4),
                       "recomputed": round(s.get("recall@5", 0), 4)})
        print(f"E1 {cfg} R@5 stored={stored.get('recall@5'):.4f} recomputed={s.get('recall@5'):.4f}", flush=True)
    write_details("E1_chunking_details", all_rows)


def replay_e2(items, checks):
    emb_models = ["bge-small-zh-v1.5", "bge-base-zh-v1.5", "m3e-base", "gte-base-zh"]
    e2 = json.loads((RESULTS / "E2_embedding.json").read_text(encoding="utf-8"))
    all_rows = []
    for name in emb_models:
        store_dir = INDEX_ABL / f"embed_{name}"
        if not (store_dir / "chunks.json").exists():
            print("  skip (missing index)", name, flush=True)
            continue
        emb = Embedder(str(EMBED_PATHS[name]), batch_size=64)
        store = VectorStore(store_dir).load()
        ret = Retriever(store, emb, None, top_k=5, recall_k=20)
        res = evaluate_retrieval(ret, items, ks=(1, 3, 5), mode="dense", use_rerank=False)
        rows = rows_compact(res["rows"])
        for r in rows:
            r["config"] = name
        all_rows.extend(rows)
        s = res["summary"]
        stored = next((x["summary"] for x in e2["runs"] if x["config"] == name), {})
        checks.append({"config": name, "metric": "recall@5",
                       "stored": round(stored.get("recall@5", 0), 4),
                       "recomputed": round(s.get("recall@5", 0), 4)})
        print(f"E2 {name} R@5 stored={stored.get('recall@5'):.4f} recomputed={s.get('recall@5'):.4f}", flush=True)
    write_details("E2_embedding_details", all_rows)


def replay_final(items, checks):
    store = VectorStore(ROOT / "data" / "processed" / "index_gte").load()
    emb = Embedder(str(EMBED_PATHS["gte-base-zh"]), batch_size=64)
    rr = Reranker(str(ROOT / "models" / "bge-reranker-base"))
    ret = Retriever(store, emb, rr, top_k=5, recall_k=20)

    # E3: dense / sparse / hybrid, no rerank
    e3 = json.loads((RESULTS / "E3_retrieval_final.json").read_text(encoding="utf-8"))
    all_rows = []
    for mode in ["dense", "sparse", "hybrid"]:
        res = evaluate_retrieval(ret, items, ks=(1, 3, 5, 10), mode=mode, use_rerank=False)
        rows = rows_compact(res["rows"])
        for r in rows:
            r["config"] = mode
        all_rows.extend(rows)
        s = res["summary"]
        stored = next((x["summary"] for x in e3["runs"] if x["config"] == mode), {})
        checks.append({"config": mode, "experiment": "E3", "metric": "recall@5",
                       "stored": round(stored.get("recall@5", 0), 4),
                       "recomputed": round(s.get("recall@5", 0), 4)})
        print(f"E3 {mode} R@5 stored={stored.get('recall@5'):.4f} recomputed={s.get('recall@5'):.4f}", flush=True)
    write_details("E3_retrieval_final_details", all_rows)

    # E4: dense / hybrid with & without rerank
    e4 = json.loads((RESULTS / "E4_rerank_final.json").read_text(encoding="utf-8"))
    all_rows = []
    for mode in ["dense", "hybrid"]:
        for use in [False, True]:
            res = evaluate_retrieval(ret, items, ks=(1, 3, 5, 10), mode=mode, use_rerank=use)
            rows = rows_compact(res["rows"])
            for r in rows:
                r["config"] = f"{mode}_rerank={use}"
            all_rows.extend(rows)
            s = res["summary"]
            cfg = f"{mode}_rerank={use}"
            stored = next((x["summary"] for x in e4["runs"] if x["config"] == cfg), {})
            checks.append({"config": cfg, "experiment": "E4", "metric": "recall@5",
                           "stored": round(stored.get("recall@5", 0), 4),
                           "recomputed": round(s.get("recall@5", 0), 4)})
            print(f"E4 {cfg} R@5 stored={stored.get('recall@5'):.4f} recomputed={s.get('recall@5'):.4f}", flush=True)
    write_details("E4_rerank_final_details", all_rows)

    # E5: top-k sweep, dense & hybrid with/without rerank
    e5 = json.loads((RESULTS / "E5_topk_final.json").read_text(encoding="utf-8"))
    all_rows = []
    for mode in ["dense", "hybrid"]:
        for use in [False, True]:
            for k in [1, 3, 5, 10, 20]:
                cfg = f"{mode}_rerank={use}_top{k}"
                res = evaluate_retrieval(ret, items, ks=(1, 3, 5, 10, 20), mode=mode, use_rerank=use,
                                         top_k=k, recall_k=20)
                rows = rows_compact(res["rows"])
                for r in rows:
                    r["config"] = cfg
                all_rows.extend(rows)
                s = res["summary"]
                stored = next((x["summary"] for x in e5["runs"] if x["config"] == cfg), {})
                checks.append({"config": cfg, "experiment": "E5", "metric": "recall@5",
                               "stored": round(stored.get("recall@5", 0), 4),
                               "recomputed": round(s.get("recall@5", 0), 4)})
                print(f"E5 {cfg} R@5 stored={stored.get('recall@5'):.4f} recomputed={s.get('recall@5'):.4f}", flush=True)
    write_details("E5_topk_final_details", all_rows)


def main():
    set_seed()
    items = load_items()
    checks = []
    t0 = time.time()
    print("== E1 ==", flush=True)
    replay_e1(items, checks)
    print("== E2 ==", flush=True)
    replay_e2(items, checks)
    print("== E3/E4/E5 ==", flush=True)
    replay_final(items, checks)
    out = {"n_questions_answerable": sum(1 for i in items if i.get("type") != "refusal"),
           "elapsed_sec": round(time.time() - t0, 1),
           "checks": checks,
           "mismatches": [c for c in checks if abs(c["stored"] - c["recomputed"]) > 5e-3]}
    (RESULTS / "E1-E5_summary_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done in {out['elapsed_sec']}s, mismatches={len(out['mismatches'])}", flush=True)


if __name__ == "__main__":
    main()
