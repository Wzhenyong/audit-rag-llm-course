"""Generate result tables & figures (charts + architecture diagram) for the report.

Reads results/*.json and writes:
  results/*.csv          summary tables
  report/figures/*.png   bar/line charts
  report/figures/architecture.png (hand-drawn layered RAG architecture)

Run: python scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "report" / "figures"

# Chinese font fallback
for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]:
    try:
        matplotlib.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        pass
matplotlib.rcParams["axes.unicode_minus"] = False


def save_csv(name: str, rows: list[dict], cols: list[str]):
    import csv
    if not rows:
        return
    p = RES / f"{name}.csv"
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_any(*names):
    for n in names:
        d = load(n)
        if d:
            return d
    return None


def fig_e3_e4():
    e3 = load_any("E3_retrieval_final.json", "E3_retrieval.json")
    e4 = load_any("E4_rerank_final.json", "E4_rerank.json")
    if not e3:
        return
    rows = [(r["config"], r["summary"]) for r in e3["runs"]]
    if e4:
        for r in e4["runs"]:
            if r["config"] in ("dense_rerank=True", "hybrid_rerank=True"):
                rows.append((r["config"], r["summary"]))
    labels = [r[0] for r in rows]
    r5 = [r[1].get("recall@5", 0) for r in rows]
    mrr = [r[1].get("mrr", 0) for r in rows]
    ndcg = [r[1].get("ndcg@5", 0) for r in rows]
    x = np.arange(len(labels))
    w = 0.25
    plt.figure(figsize=(9, 4.2))
    plt.bar(x - w, r5, w, label="Recall@5")
    plt.bar(x, mrr, w, label="MRR")
    plt.bar(x + w, ndcg, w, label="nDCG@5")
    plt.xticks(x, labels, rotation=20)
    plt.ylim(0, 1)
    plt.ylabel("指标值")
    plt.title("检索策略与重排对比（E3/E4，最终配置）")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "e3_e4_retrieval.png", dpi=150)
    plt.close()


def fig_e1():
    d = load("E1_chunking.json")
    if not d:
        return
    rows = d["runs"]
    # structure vs fixed vs recursive at size 512, overlap 64 plus size trends
    for strat in ["structure", "fixed", "recursive"]:
        sel = [r["summary"] for r in rows if r["summary"].get("strategy") == strat and r["summary"].get("overlap") == 64]
        if not sel:
            continue
        sel.sort(key=lambda s: s["size"])
        plt.plot([s["size"] for s in sel], [s.get("recall@5", 0) for s in sel], marker="o", label=f"{strat} R@5")
    plt.title("切分策略与 chunk_size 的 Recall@5（overlap=64）")
    plt.xlabel("chunk_size (字符)")
    plt.ylabel("Recall@5")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "e1_chunk_strategy.png", dpi=150)
    plt.close()

    sel = [r["summary"] for r in rows if r["summary"].get("strategy") == "structure" and r["summary"].get("size") == 512]
    sel.sort(key=lambda s: s["overlap"])
    vals = [s.get("recall@5", 0) for s in sel]
    bars = plt.bar([str(s["overlap"]) for s in sel], vals, color="#4C78A8")
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    plt.title("结构感知切分的 overlap 影响（chunk_size=512）")
    plt.xlabel("chunk_overlap")
    plt.ylabel("Recall@5")
    plt.ylim(0.5, 0.65)
    plt.tight_layout()
    plt.savefig(FIG / "e1_overlap.png", dpi=150)
    plt.close()


def fig_e2():
    d = load("E2_embedding.json")
    if not d:
        return
    rows = d["runs"]
    names = [r["config"] for r in rows]
    r5 = [r["summary"].get("recall@5", 0) for r in rows]
    mrr = [r["summary"]["mrr"] for r in rows]
    dims = [r["summary"].get("embed_dim", 0) for r in rows]
    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - w / 2, r5, w, label="Recall@5")
    ax.bar(x + w / 2, mrr, w, label="MRR")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.set_ylim(0, 1)
    ax.set_title("Embedding 模型选型对比（E2）")
    ax.set_ylabel("指标值")
    ax.legend()
    for i, dg in enumerate(dims):
        ax.text(i, max(r5[i], mrr[i]) + 0.02, f"{dg}d", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "e2_embedding.png", dpi=150)
    plt.close(fig)


def fig_e5():
    d = load_any("E5_topk_final.json", "E5_topk.json")
    if not d:
        return
    rows = d["runs"]
    styles = {
        "dense_rerank=False": ("dense（无重排）", "#4C78A8", "--"),
        "dense_rerank=True": ("dense + rerank", "#4C78A8", "-"),
        "hybrid_rerank=False": ("hybrid（无重排）", "#F58518", "--"),
        "hybrid_rerank=True": ("hybrid + rerank", "#F58518", "-"),
    }
    ks = None
    for key, (label, color, ls) in styles.items():
        sel = [r for r in rows if r["config"].startswith(key + "_top")]
        if not sel:
            continue
        sel.sort(key=lambda r: int(r["config"].split("top")[1]))
        xs = [int(r["config"].split("top")[1]) for r in sel]
        ys = [r["summary"].get("recall@5", 0) for r in sel]
        if ks is None:
            ks = xs
        xs_pos = [xs.index(k) if k in xs else i for i, k in enumerate(ks)]
        plt.plot(xs_pos, ys, marker="o", linestyle=ls, color=color, label=label)
    plt.xticks(range(len(ks)), [str(k) for k in ks])
    plt.title("top-k 对检索指标的影响（E5，gte-base）")
    plt.xlabel("top-k（离散取值）")
    plt.ylabel("Recall@5")
    plt.ylim(0, 1)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "e5_topk.png", dpi=150)
    plt.close()


def fig_architecture():
    """Layered RAG architecture diagram (matches fig.2 of the rubric)."""
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#FFFFFF", ec="#24527a", fs=9.5, bold=False):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=1.4, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", zorder=3, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#6b7280", lw=1.4))

    # Offline layer
    ax.add_patch(plt.Rectangle((0.2, 4.95), 12.6, 1.85, facecolor="#e8f0f8", edgecolor="#3a6f9f", lw=1.2, zorder=1))
    ax.text(0.4, 6.55, "离线索引（Offline Indexing）", fontsize=11, fontweight="bold", color="#24527a", zorder=3)
    # offline layer boxes
    box(0.5, 5.2, 2.0, 0.85, "文档加载解析\nPDF/Word/MD/OCR/表格", fc="#fff")
    box(3.0, 5.2, 2.0, 0.85, "切分 Chunking\n结构感知/递归/固定", fc="#fff")
    box(5.5, 5.2, 2.0, 0.85, "向量化 Embedding\nGTE-base-zh 768维", fc="#fff")
    box(8.0, 5.2, 2.0, 0.85, "向量库索引\nFAISS + BM25", fc="#fff")
    box(10.6, 5.2, 2.0, 0.85, "元数据（JSON）\nchunk/页码/章节", fc="#fff")
    for a, b in [(2.5, 3.0), (5.0, 5.5), (7.5, 8.0)]:
        arrow(a, 5.62, b, 5.62)
    arrow(10.0, 5.62, 10.6, 5.62)
    ax.text(0.5, 4.5, "语料：中国注册会计师审计准则与指南 59 篇（1101-1633） + 4 类格式样例；3,381 chunks；解析质量与清洗记录见 data/processed/parse_quality.json",
            fontsize=8.5, color="#374151")

    # Online layer
    ax.add_patch(plt.Rectangle((0.2, 2.55), 12.6, 1.7, facecolor="#e4f3f0", edgecolor="#1f7a6d", lw=1.2, zorder=1))
    ax.text(0.4, 3.95, "在线问答（Online Query → Answer）", fontsize=11, fontweight="bold", color="#1f7a6d", zorder=3)
    box(0.5, 2.75, 1.7, 0.8, "用户 Query\n+ 查询规范化", fc="#fff", ec="#1f7a6d")
    box(2.6, 2.75, 2.1, 0.8, "多路召回\n稠密 / BM25 / RRF", fc="#fff", ec="#1f7a6d")
    box(5.1, 2.75, 1.8, 0.8, "重排 Rerank\nbge-reranker-base", fc="#fff", ec="#1f7a6d")
    box(7.3, 2.75, 2.2, 0.8, "Prompt 组装\n+ LLM 生成(4bit)", fc="#fff", ec="#1f7a6d")
    box(9.9, 2.75, 2.0, 0.8, "带引用作答\n[S1] 溯源", fc="#fff", ec="#1f7a6d")
    for a, b in [(2.2, 2.6), (4.7, 5.1), (6.9, 7.3), (9.5, 9.9)]:
        arrow(a, 3.15, b, 3.15)
    arrow(11.0, 2.55, 11.0, 2.3)
    ax.text(0.5, 2.63, "拒答策略：检索为空或最高分低于阈值时明确说明无法回答；引用校验：检查 [S#] 是否来自给定 context",
            fontsize=8.5, color="#374151")

    # Evaluation layer
    ax.add_patch(plt.Rectangle((0.2, 0.35), 12.6, 1.75, facecolor="#fdf3e3", edgecolor="#b0721a", lw=1.2, zorder=1))
    ax.text(0.4, 1.95, "评估与优化（Evaluation & Optimization）", fontsize=11, fontweight="bold", color="#b0721a", zorder=3)
    box(0.5, 0.6, 3.0, 1.0, "检索评估\nRecall@k / Hit@k / MRR / nDCG@k", fc="#fff", ec="#b0721a", fs=8.5)
    box(3.8, 0.6, 3.4, 1.0, "生成评估（LLM-as-Judge）\n正确率 / Faithfulness\nRelevancy / Context Relevance", fc="#fff", ec="#b0721a", fs=8.5)
    box(7.5, 0.6, 2.3, 1.0, "引用与拒答\n引用正确率 / 拒答正确率", fc="#fff", ec="#b0721a", fs=8.5)
    box(10.1, 0.6, 2.4, 1.0, "消融实验\nE1切分 E2向量 E3检索\nE4重排 E5 top-k", fc="#fff", ec="#b0721a", fs=8.5)
    arrow(6.0, 2.55, 6.0, 2.15)
    arrow(11.0, 2.55, 11.0, 2.15)

    ax.text(6.5, 0.05, "审计领域 RAG 系统 · 分层架构图（离线索引 / 在线问答 / 评估优化）", ha="center", fontsize=9, color="#6b7280")
    fig.tight_layout()
    fig.savefig(FIG / "architecture.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_architecture()
    fig_e1()
    fig_e2()
    fig_e3_e4()
    fig_e5()

    # csv tables
    e1 = load("E1_chunking.json")
    if e1:
        rows = []
        for r in e1["runs"]:
            s = r["summary"]
            rows.append({"config": r["config"], "strategy": s.get("strategy"), "size": s.get("size"),
                         "overlap": s.get("overlap"), "n_chunks": s.get("n_chunks"),
                         "recall@1": s.get("recall@1"), "recall@3": s.get("recall@3"),
                         "recall@5": s.get("recall@5"), "mrr": s.get("mrr"), "ndcg@5": s.get("ndcg@5")})
        save_csv("E1_chunking", rows, ["config", "strategy", "size", "overlap", "n_chunks", "recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"])
    for name, fn in [("E3_retrieval_final.json", "E3_retrieval"), ("E4_rerank_final.json", "E4_rerank"),
                     ("E5_topk_final.json", "E5_topk"), ("E2_embedding.json", "E2_embedding")]:
        d = load(name)
        if not d:
            continue
        rows = []
        for r in d["runs"]:
            s = r["summary"]
            row = {"config": r["config"]}
            row.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if isinstance(v, (int, float))})
            rows.append(row)
        cols = list(dict.fromkeys([k for row in rows for k in row.keys()]))
        save_csv(fn, rows, cols)
    print("figures + csv written to", FIG)


if __name__ == "__main__":
    main()
