"""Aggregate all experiment results into tables used by the report.

Reads results/*.json and writes report/results_tables.md (markdown tables) plus
a consolidated results/summary.json for quick reference.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REP = ROOT / "report"


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt(x, nd=3):
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def md_table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "（无数据）"
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [head, sep]
    for r in rows:
        lines.append("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def main():
    parts = []
    e1 = load("E1_chunking.json")
    if e1:
        rows = []
        for r in sorted(e1["runs"], key=lambda r: (r["summary"]["strategy"], r["summary"]["size"], r["summary"]["overlap"])):
            s = r["summary"]
            rows.append({"策略": s["strategy"], "size": s["size"], "overlap": s["overlap"],
                         "chunks": s["n_chunks"], "Recall@5": round(s["recall@5"], 3),
                         "MRR": round(s["mrr"], 3), "nDCG@5": round(s["ndcg@5"], 3)})
        parts.append("## E1 切分策略与参数\n\n" + md_table(rows, ["策略", "size", "overlap", "chunks", "Recall@5", "MRR", "nDCG@5"]))
    e2 = load("E2_embedding.json")
    if e2:
        rows = []
        for r in e2["runs"]:
            s = r["summary"]
            rows.append({"模型": r["config"], "维度": s.get("embed_dim"), "嵌入耗时(s)": round(s.get("embed_sec", 0), 1),
                         "Recall@5": round(s["recall@5"], 3), "MRR": round(s["mrr"], 3), "nDCG@5": round(s["ndcg@5"], 3)})
        parts.append("## E2 Embedding 选型\n\n" + md_table(rows, ["模型", "维度", "嵌入耗时(s)", "Recall@5", "MRR", "nDCG@5"]))
    for f, title in [("E3_retrieval_final.json", "E3 检索策略（gte-base）"), ("E4_rerank_final.json", "E4 重排（gte-base）")]:
        d = load(f)
        if d:
            rows = []
            for r in d["runs"]:
                s = r["summary"]
                rows.append({"配置": r["config"], "Recall@1": round(s["recall@1"], 3), "Recall@5": round(s["recall@5"], 3),
                             "Recall@10": round(s["recall@10"], 3), "MRR": round(s["mrr"], 3),
                             "nDCG@5": round(s["ndcg@5"], 3), "时延(s)": round(s["avg_latency_sec"], 3)})
            parts.append(f"## {title}\n\n" + md_table(rows, ["配置", "Recall@1", "Recall@5", "Recall@10", "MRR", "nDCG@5", "时延(s)"]))
    e5 = load("E5_topk_final.json")
    if e5:
        rows = []
        for r in e5["runs"]:
            s = r["summary"]
            rows.append({"配置": r["config"], "Recall@5": round(s["recall@5"], 3), "MRR": round(s["mrr"], 3),
                         "nDCG@5": round(s["ndcg@5"], 3), "时延(s)": round(s["avg_latency_sec"], 3)})
        parts.append("## E5 top-k\n\n" + md_table(rows, ["配置", "Recall@5", "MRR", "nDCG@5", "时延(s)"]))
    e7 = load("E7_e2e_full.json")
    if e7:
        s = e7["summary"]
        rows = [{"指标": k, "值": v} for k, v in s.items() if not isinstance(v, dict)]
        parts.append("## E7 端到端生成评估（70 题）\n\n" + md_table(rows, ["指标", "值"]))
    sup = load("E7_citation_support.json")
    if sup:
        parts.append("## 引用支撑率\n\n" + md_table([{"指标": "citation_evidence_support_rate", "值": sup["citation_evidence_support_rate"],
                                                      "支持题数": sup["n_supported"], "可答题数": sup["n_answerable"]}],
                                                     ["指标", "值", "支持题数", "可答题数"]))
    (REP / "results_tables.md").write_text("\n\n".join(parts), encoding="utf-8")
    print("written", REP / "results_tables.md")


if __name__ == "__main__":
    main()
