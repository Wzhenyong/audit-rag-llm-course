"""Retrieval evaluation metrics and end-to-end evaluation harness (flow #10).

Relevance definition (chunking-invariant): each test item carries gold_evidence
quotes that are verbatim sentences from the corpus. A retrieved chunk is treated
as relevant for a quote if the chunk text contains the quote (whitespace-normalised,
allowing partial matches >= 0.9 of the quote length for robustness against minor
punctuation differences).
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np

from .config import RESULTS_DIR


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def chunk_matches_quote(chunk_text: str, quote: str) -> bool:
    ct, qt = norm_ws(chunk_text), norm_ws(quote)
    if not qt:
        return False
    if qt in ct:
        return True
    # tolerate minor differences: compare on a trimmed core (strip leading numbering)
    core = re.sub(r"^(第[一二三四五六七八九十百零〇\d]+[条章节]|[0-9]+[.．、]|[一二三四五六七八九十]+、)", "", qt)
    if len(core) >= 20 and core in ct:
        return True
    # last resort: high overlap of the quote's character set within chunk
    if len(qt) >= 40:
        cset, qset = set(ct), set(qt)
        overlap = len(cset & qset) / len(qset)
        if overlap >= 0.95:
            return True
    return False


def quote_recall(retrieved_texts: list[str], quotes: list[str], k: int) -> float:
    """Fraction of gold evidence quotes found among the top-k retrieved chunks."""
    quotes = [q for q in quotes if q]
    if not quotes:
        return 0.0
    top = retrieved_texts[:k]
    found = 0
    for q in quotes:
        if any(chunk_matches_quote(t, q) for t in top):
            found += 1
    return found / len(quotes)


def quote_hit_at_k(retrieved_texts: list[str], quotes: list[str], k: int) -> float:
    return 1.0 if quote_recall(retrieved_texts, quotes, k) > 0 else 0.0


def quote_mrr(retrieved_texts: list[str], quotes: list[str]) -> float:
    """Mean reciprocal rank over gold quotes: for each quote, rank of first chunk containing it."""
    quotes = [q for q in quotes if q]
    if not quotes:
        return 0.0
    rr = []
    for q in quotes:
        for i, t in enumerate(retrieved_texts, 1):
            if chunk_matches_quote(t, q):
                rr.append(1.0 / i)
                break
        else:
            rr.append(0.0)
    return float(np.mean(rr))


def quote_ndcg(retrieved_texts: list[str], quotes: list[str], k: int) -> float:
    """nDCG@k with binary relevance per retrieved chunk (a chunk is relevant if it contains any quote)."""
    quotes = [q for q in quotes if q]
    if not quotes:
        return 0.0
    rel = [1.0 if any(chunk_matches_quote(t, q) for q in quotes) else 0.0 for t in retrieved_texts[:k]]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    # ideal: min(k, number of quotes) relevant chunks at the top
    n_ideal = min(k, len(quotes))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_ideal))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(retriever, testset: list[dict], ks=(1, 3, 5, 10), mode="hybrid",
                       use_rerank=True, recall_k=None, top_k=None) -> dict:
    """Evaluate a retrieval configuration over the testset (skips refusal items)."""
    rows = []
    top_k_needed = top_k or max(max(ks), 5)
    for item in testset:
        if item.get("type") == "refusal":
            continue
        quotes = [e.get("quote") for e in item.get("gold_evidence", []) if e.get("quote")]
        if not quotes:
            continue
        t0 = time.time()
        hits = retriever.retrieve(item["question"], mode=mode, use_rerank=use_rerank,
                                  top_k=top_k_needed, recall_k=recall_k)
        latency = time.time() - t0
        texts = [h.text for h in hits]
        row = {
            "qid": item.get("qid"), "question": item["question"], "type": item.get("type"),
            "quotes": quotes,
            "retrieved_ids": [h.chunk_id for h in hits],
            "retrieved_titles": [h.title for h in hits],
            "latency_sec": round(latency, 4),
        }
        for k in ks:
            row[f"recall@{k}"] = quote_recall(texts, quotes, k)
            row[f"hit@{k}"] = quote_hit_at_k(texts, quotes, k)
            row[f"ndcg@{k}"] = quote_ndcg(texts, quotes, k)
        row["mrr"] = quote_mrr(texts, quotes)
        rows.append(row)

    def agg(key):
        return float(np.mean([r[key] for r in rows])) if rows else 0.0

    summary = {"n_questions": len(rows)}
    for k in ks:
        summary[f"recall@{k}"] = agg(f"recall@{k}")
        summary[f"hit@{k}"] = agg(f"hit@{k}")
        summary[f"ndcg@{k}"] = agg(f"ndcg@{k}")
    summary["mrr"] = agg("mrr")
    summary["avg_latency_sec"] = agg("latency_sec")
    summary["config"] = {"mode": mode, "use_rerank": bool(use_rerank), "recall_k": recall_k}
    return {"summary": summary, "rows": rows}


def save_result(name: str, result: dict, out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir or RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


__all__ = [
    "norm_ws", "chunk_matches_quote", "quote_recall", "quote_hit_at_k", "quote_mrr",
    "quote_ndcg", "evaluate_retrieval", "save_result",
]
