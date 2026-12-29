"""End-to-end generation evaluation: two-phase (7B answers, then 3B judge).

Phase 1: run full RAG pipeline (retrieve -> rerank -> prompt -> 7B answer) and save
         answers + citation checks + refusal status.
Phase 2: load 3B judge model and score answers (correctness / faithfulness /
         answer relevancy / context relevance) - sequential load avoids OOM on 8GB.

Run: python scripts/run_e2e.py [--limit N] [--no-rerank] [--no-citation-constraint] [--no-refusal] [--no-judge]
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.index import Embedder, Reranker, VectorStore  # noqa: E402
from src.retrieval import Retriever  # noqa: E402
from src.generate import Generator, REFUSAL_PHRASE  # noqa: E402
from src.llm import LLMClient  # noqa: E402
from src.utils import set_seed  # noqa: E402
from src.local_llm import get_local_llm  # noqa: E402

RESULTS = ROOT / "results"
TESTSET = ROOT / "eval" / "testset.jsonl"

JUDGE_SYSTEM = "你是一个严格的问答评估员。只输出 JSON，不要输出其他文字。"

JUDGE_PROMPT = """根据【问题】【参考答案】【回答】评估回答质量，只输出一个 JSON 对象：
{{
  "correctness": 0或1,          // 回答是否与参考答案一致（数值、条文要点一致即算正确）
  "faithfulness": 0到1,         // 回答是否完全基于所给资料，无编造
  "answer_relevancy": 0到1,     // 回答是否切题
  "context_relevance": 0到1     // 所给资料是否与问题相关
}}
【问题】{question}
【参考答案】{reference}
【回答】{answer}
"""


def parse_json(output: str) -> dict:
    m = re.search(r"\{.*?\}", output or "", re.S)
    if not m:
        return {}
    for txt in (m.group(0), m.group(0).replace("'", '"')):
        try:
            return json.loads(txt)
        except Exception:
            continue
    # last resort: key: value lines
    d = {}
    for k in ("correctness", "faithfulness", "answer_relevancy", "context_relevance"):
        mm = re.search(k + r'"?\s*[:：]\s*([0-9.]+)', output or "")
        if mm:
            try:
                d[k] = float(mm.group(1))
            except Exception:
                pass
    return d


def free_gpu():
    import torch
    try:
        from src.local_llm import _INSTANCES
        _INSTANCES.clear()
    except Exception:
        pass
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    set_seed()
    limit = None
    mode = "hybrid"
    use_rerank = True
    do_judge = True
    tag = "full"
    for a in sys.argv[1:]:
        if a.startswith("--limit="):
            limit = int(a.split("=")[1])
        if a.startswith("--mode="):
            mode = a.split("=")[1]
        if a == "--no-rerank":
            use_rerank = False
        if a == "--no-judge":
            do_judge = False
    use_citation_constraint = "--no-citation-constraint" not in sys.argv
    use_refusal = "--no-refusal" not in sys.argv
    if not use_rerank:
        tag = "norerank"
    if not use_citation_constraint:
        tag = "nocit"
    if not use_refusal:
        tag = "norefusal"

    items = [json.loads(l) for l in TESTSET.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit:
        items = items[:limit]

    # ---------------- Phase 1: answers with 7B
    details_path = RESULTS / f"E7_details_{tag}.jsonl"
    details_path.parent.mkdir(exist_ok=True)
    judge_only = "--judge-only" in sys.argv
    rows = []
    if not judge_only:
        # Load the generation model BEFORE the reranker: on an 8GB GPU the reranker
        # (~1GB) + 7B-4bit (~5.2GB) + CUDA context must fit together; loading order
        # avoids repeated VRAM eviction that made the first generation take ~80s.
        llm_ans = LLMClient(backend="local_hf", model=str(ROOT / "models" / "Qwen2.5-7B-Instruct"),
                            temperature=0, max_tokens=400)
        from src.local_llm import get_local_llm as _get_llm
        _get_llm(str(ROOT / "models" / "Qwen2.5-7B-Instruct"), max_new_tokens=400, temperature=0).load()
        store = VectorStore(ROOT / "data" / "processed" / "index_gte").load()
        emb = Embedder(str(ROOT / "models" / "gte-base-zh"), batch_size=64)
        rr = Reranker(str(ROOT / "models" / "bge-reranker-base")) if use_rerank else None
        if rr is not None:
            rr._load()
        ret = Retriever(store, emb, rr, top_k=5, recall_k=20)
        gen = Generator(ret, llm_ans, top_k=5, threshold=None,
                        use_citation_constraint=use_citation_constraint, use_refusal=use_refusal)
    if judge_only and details_path.exists():
        rows = [json.loads(l) for l in details_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"== judge-only: loaded {len(rows)} existing answers", flush=True)
    elif not judge_only:
        print(f"== Phase 1: generating answers for {len(items)} questions (7B 4-bit)", flush=True)
        with open(details_path, "w", encoding="utf-8") as fout:
            for i, it in enumerate(items, 1):
                ans = gen.answer(it["question"], mode=mode, use_rerank=use_rerank, top_k=5)
                row = {
                    "qid": it["qid"], "type": it["type"], "question": it["question"],
                    "answer": ans.answer, "refused": ans.refused, "refusal_reason": ans.refusal_reason,
                    "citations": [{"label": c.label, "chunk_id": c.chunk_id, "title": c.title,
                                   "section_path": c.section_path, "page": c.page} for c in ans.citations],
                    "citation_check": ans.citation_check,
                    "latency_sec": round(ans.latency_sec, 2),
                    "prompt_tokens": ans.prompt_tokens, "completion_tokens": ans.completion_tokens,
                    "gold_answer": it["gold_answer"], "error": ans.raw_error,
                    "gold_evidence": [e.get("quote") for e in it.get("gold_evidence", [])],
                }
                rows.append(row)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                cc = ans.citation_check
                print(f"[{i}/{len(items)}] {it['qid']} {it['type']:10s} refused={ans.refused} cit={cc.get('n_valid',0)}/{cc.get('n_citations',0)} lat={ans.latency_sec:.1f}s", flush=True)

    # ---------------- Phase 2: judge with 3B (reload process memory)
    if do_judge:
        print("== Phase 2: judging with 3B 4-bit", flush=True)
        # drop the 7B singleton so it can be freed
        from src import local_llm as llm_mod
        llm_mod._INSTANCES.clear()
        if not judge_only:
            del gen, llm_ans
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        llm_judge = LLMClient(backend="local_hf", model=str(ROOT / "models" / "Qwen2.5-3B-Instruct"),
                              temperature=0, max_tokens=160)
        judged_path = Path(str(details_path) + ".judged")
        with open(judged_path, "w", encoding="utf-8") as fout:
            for i, row in enumerate(rows, 1):
                if row["type"] == "refusal" or row["refused"] or not row["answer"] or row["error"]:
                    row["judge"] = {}
                else:
                    prompt = JUDGE_PROMPT.format(question=row["question"], reference=row["gold_answer"], answer=row["answer"])
                    jr = llm_judge.complete(prompt, system=JUDGE_SYSTEM, max_tokens=160)
                    row["judge"] = parse_json(jr.text)
                    row["judge_raw"] = jr.text[:500]
                    row["judge_latency_sec"] = round(jr.latency_sec, 2)
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
                if i % 10 == 0:
                    print(f"  judged {i}/{len(rows)}", flush=True)
        # replace details with judged version
        judged_path.replace(details_path)

    # ---------------- aggregate
    stats = {"n": 0, "refusal_total": 0, "refusal_correct": 0, "answerable_total": 0,
             "answerable_false_refusal": 0, "citation_valid_total": 0, "citation_all_total": 0,
             "answers_with_citation": 0, "answerable_answers": 0,
             "judge_correctness": [], "faithfulness": [], "answer_relevancy": [], "context_relevance": [],
             "latency_answer": [], "latency_judge": [], "errors": 0}
    for row in rows:
        stats["n"] += 1
        if row.get("error"):
            stats["errors"] += 1
        if row["type"] == "refusal":
            stats["refusal_total"] += 1
            if row["refused"]:
                stats["refusal_correct"] += 1
        else:
            stats["answerable_total"] += 1
            if row["refused"]:
                stats["answerable_false_refusal"] += 1
            cc = row["citation_check"]
            stats["answerable_answers"] += 1
            if cc.get("has_any_citation"):
                stats["answers_with_citation"] += 1
            stats["citation_valid_total"] += cc.get("n_valid", 0)
            stats["citation_all_total"] += cc.get("n_citations", 0)
            stats["latency_answer"].append(row["latency_sec"])
            jd = row.get("judge") or {}
            if "correctness" in jd:
                try:
                    stats["judge_correctness"].append(float(jd["correctness"]))
                except Exception:
                    pass
            for key in ("faithfulness", "answer_relevancy", "context_relevance"):
                if key in jd:
                    try:
                        stats[key].append(float(jd[key]))
                    except Exception:
                        pass
            if row.get("judge_latency_sec"):
                stats["latency_judge"].append(row["judge_latency_sec"])

    def mean(xs):
        return float(sum(xs) / len(xs)) if xs else 0.0

    summary = {
        "config": {"mode": mode, "use_rerank": use_rerank, "use_citation_constraint": use_citation_constraint,
                    "use_refusal": use_refusal, "top_k": 5, "llm": "Qwen2.5-7B-Instruct-4bit",
                    "judge": "Qwen2.5-3B-Instruct-4bit" if do_judge else "none", "limit": limit},
        "n": stats["n"],
        "errors": stats["errors"],
        "refusal_accuracy": stats["refusal_correct"] / max(1, stats["refusal_total"]),
        "refusal_correct": stats["refusal_correct"], "refusal_total": stats["refusal_total"],
        "false_refusal_rate": stats["answerable_false_refusal"] / max(1, stats["answerable_total"]),
        "citation_precision": stats["citation_valid_total"] / max(1, stats["citation_all_total"]),
        "citation_coverage": stats["answers_with_citation"] / max(1, stats["answerable_answers"]),
        "citation_valid_total": stats["citation_valid_total"], "citation_all_total": stats["citation_all_total"],
        "judge_correctness": mean(stats["judge_correctness"]),
        "n_judged": len(stats["judge_correctness"]),
        "faithfulness": mean(stats["faithfulness"]),
        "answer_relevancy": mean(stats["answer_relevancy"]),
        "context_relevance": mean(stats["context_relevance"]),
        "avg_latency_answer_sec": mean(stats["latency_answer"]),
        "avg_latency_judge_sec": mean(stats["latency_judge"]),
    }
    (RESULTS / f"E7_e2e_{tag}.json").write_text(json.dumps({"summary": summary}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
