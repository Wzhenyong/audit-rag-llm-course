"""Streamlit demo UI for the audit-domain RAG system.

Tabs:
  1. 问答（检索 + 重排 + 生成 + 引用溯源）
  2. 示例回答回放（读取 E7 逐题明细，无需模型离线查看）
  3. 检索调试（dense / sparse / hybrid 对比）
  4. 评估看板（读取 results/*.json）
  5. 系统信息（索引规模、模型、资源就绪状态）

Run: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

st.set_page_config(page_title="审计领域 RAG 系统", page_icon="📚", layout="wide")


INDEX_DIR = ROOT / "data" / "processed" / "index_gte"


def resource_gaps() -> list[str]:
    """Return human-readable descriptions of missing retrieval resources."""
    gaps = []
    if not (INDEX_DIR / "index.faiss").exists() or not (INDEX_DIR / "bm25.pkl").exists():
        gaps.append(f"最终配置索引 `{INDEX_DIR}`（缺少 index.faiss 或 bm25.pkl）")
    if not (ROOT / "models" / "gte-base-zh" / "config.json").exists():
        gaps.append("向量模型 `models/gte-base-zh`")
    if not (ROOT / "models" / "bge-reranker-base" / "config.json").exists():
        gaps.append("重排模型 `models/bge-reranker-base`")
    return gaps


def require_resources() -> bool:
    """Show a friendly hint instead of crashing when index/models are absent."""
    gaps = resource_gaps()
    if not gaps:
        return True
    st.warning("检索所需资源尚未就绪：")
    for g in gaps:
        st.markdown(f"- 缺少 {g}")
    st.markdown("可按 README 执行以下命令补齐后刷新页面（`git clone` 用户尤其需要这一步）：")
    st.code(
        "python scripts/download_models.py --all\n"
        "python scripts/build_index.py data/processed/chunks_index.jsonl "
        "models/gte-base-zh data/processed/index_gte",
        language="bash",
    )
    st.info("提示：「示例回答回放」与「评估看板」页无需模型和索引，可立即离线查看已保存的真实实验结果。")
    return False


@st.cache_resource
def load_system():
    from src.index import Embedder, Reranker, VectorStore
    from src.retrieval import Retriever
    from src.generate import Generator
    from src.llm import LLMClient

    store = VectorStore(INDEX_DIR).load()
    if store.faiss is None or store.bm25 is None:
        raise RuntimeError("索引文件不完整（缺少 index.faiss 或 bm25.pkl），请先用 scripts/build_index.py 构建索引。")
    emb = Embedder(str(ROOT / "models" / "gte-base-zh"))
    rr = Reranker(str(ROOT / "models" / "bge-reranker-base"))
    ret = Retriever(store, emb, rr, top_k=5, recall_k=20)
    llm_dir = ROOT / "models" / "Qwen2.5-7B-Instruct"
    if (llm_dir / "config.json").exists():
        llm = LLMClient(backend="local_hf", model=str(llm_dir), temperature=0, max_tokens=400)
    else:
        llm = LLMClient(backend="none")
    gen = Generator(ret, llm, top_k=5)
    return store, emb, rr, ret, gen


def page_examples():
    """Offline replay of real answers recorded in results/E7_details_full.jsonl.

    Works without the generation model: shows the stored question/answer,
    citation metadata and judge scores from the 70-question evaluation.
    """
    st.header("示例回答回放（无需生成模型）")
    p = ROOT / "results" / "E7_details_full.jsonl"
    if not p.exists():
        st.info("尚未找到 results/E7_details_full.jsonl；请先运行 scripts/run_e2e.py")
        return
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    st.caption(f"共 {len(rows)} 条评测记录；以下回放来自 70 题评测集主配置（hybrid+rerank，top-5）。")
    labels = [f"{r['qid']} · {r['type']} · {r['question'][:40]}" for r in rows]
    idx = st.selectbox("选择一条记录", range(len(rows)), format_func=lambda i: labels[i])
    r = rows[idx]
    st.markdown(f"### 问题：{r['question']}")
    st.markdown(f"**类型**：{r['type']} ｜ **是否拒答**：{'是' if r.get('refused') else '否'}"
                f" ｜ **生成耗时**：{r.get('latency_sec', 0)} s")
    if r.get("answer"):
        st.markdown("### 回答")
        st.write(r["answer"])
    st.caption(f"引用校验：{r.get('citation_check', {}).get('n_valid', 0)}/"
               f"{r.get('citation_check', {}).get('n_citations', 0)} 条有效引用")
    if r.get("citations"):
        st.markdown("### 引用来源")
        for c in r["citations"]:
            st.markdown(f"**[{c['label']}]** 《{c['title']}》 · {c.get('section_path') or '—'}"
                        f" · 第 {c.get('page')} 页 · chunk `{c['chunk_id']}`")
    if r.get("judge"):
        st.markdown("### LLM 判分")
        st.json(r["judge"])
    st.caption("该回放直接读取 results/E7_details_full.jsonl，不会调用模型。")


def page_qa():
    st.header("审计准则问答（带引用溯源）")
    st.caption("系统仅依据已入库的中国注册会计师审计准则及指南回答；资料不足时明确拒答。")
    if not require_resources():
        return
    store, emb, rr, ret, gen = load_system()
    q = st.text_input("请输入问题", value="审计准则对分析程序的定义是什么？")
    col1, col2 = st.columns([1, 1])
    mode = col1.selectbox("检索方式", ["hybrid", "dense", "sparse"], index=0)
    use_rr = col2.checkbox("启用重排 Rerank", value=True)
    if not (ROOT / "models" / "Qwen2.5-7B-Instruct" / "config.json").exists():
        st.info("未检测到生成模型 Qwen2.5-7B-Instruct：请先运行 python scripts/download_models.py（约 14 GB 磁盘、8 GB 显存），或到“检索调试”页验证检索侧。")
    if st.button("提交问题", type="primary"):
        with st.spinner("检索与生成中……首次生成需要加载 7B 模型，约 15 秒"):
            ans = gen.answer(q, mode=mode, use_rerank=use_rr, top_k=5)
        if ans.raw_error:
            st.error(f"生成失败：{ans.raw_error}")
        if ans.refused:
            st.warning(f"系统拒答：{ans.answer}")
        else:
            st.markdown("### 回答")
            st.write(ans.answer)
        cc = ans.citation_check
        st.caption(f"引用校验：{cc.get('n_valid',0)}/{cc.get('n_citations',0)} 条有效引用 · 生成耗时 {ans.latency_sec:.1f}s")
        st.markdown("### 引用来源")
        for c in ans.citations:
            st.markdown(f"**[{c.label}]** 《{c.title}》 · {c.section_path or '—'} · 第 {c.page} 页 · chunk `{c.chunk_id}`")
            with st.expander("查看原文片段"):
                st.write(c.text)
        st.markdown("### 检索候选明细")
        for i, h in enumerate(ans.hits, 1):
            st.markdown(f"- `S{i}` {h.title[:50]} · {h.section_path[:30]} · p{h.page} · score={h.score:.3f}")


def page_debug():
    st.header("检索调试")
    if not require_resources():
        return
    store, emb, rr, ret, gen = load_system()
    q = st.text_input("查询", value="函证程序的要求", key="dbg_q")
    k = st.slider("top-k", 1, 20, 5)
    if st.button("检索"):
        for mode in ["dense", "sparse", "hybrid"]:
            st.subheader(f"{mode}（rerank 关闭）")
            hits = ret.retrieve(q, mode=mode, use_rerank=False, top_k=k)
            for h in hits:
                st.markdown(f"- {h.score:.3f} | {h.title[:45]} | {h.text[:70].replace(chr(10),' ')}")
        st.subheader("hybrid + rerank")
        for h in ret.retrieve(q, mode="hybrid", use_rerank=True, top_k=k):
            st.markdown(f"- {h.score:.3f} | {h.title[:45]} | {h.section_path[:25]} | {h.text[:70].replace(chr(10),' ')}")


def page_board():
    st.header("评估看板")
    res_dir = ROOT / "results"
    files = sorted(res_dir.glob("*.json"))
    if not files:
        st.info("尚无结果文件，请先运行 scripts/run_ablation.py 与 scripts/run_e2e.py")
        return
    for f in files:
        st.subheader(f.name)
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            st.warning(str(e))
            continue
        if "runs" in d:
            rows = []
            for run in d["runs"]:
                s = run["summary"]
                row = {"config": run["config"]}
                for k in ["embed_dim", "embed_sec", "n_chunks", "recall@1", "recall@3", "recall@5", "recall@10",
                          "mrr", "ndcg@5", "avg_latency_sec"]:
                    if k in s:
                        row[k] = round(s[k], 4) if isinstance(s[k], float) else s[k]
                rows.append(row)
            st.dataframe(rows, width="stretch")
        elif "summary" in d:
            st.json(d["summary"])


def page_info():
    st.header("系统信息")
    meta_path = INDEX_DIR / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        st.markdown(f"- 索引元数据：embedding 模型 `{meta.get('embed_model')}`，维度 {meta.get('embed_dim')}")
    gaps = resource_gaps()
    st.markdown("- 检索资源就绪状态：" + ("全部就绪" if not gaps else "缺少 " + "、".join(gaps)))
    if not require_resources():
        return
    store, emb, rr, ret, gen = load_system()
    st.markdown(f"- 索引：{store.n_chunks} chunks，{store.meta.get('n_docs')} 篇文档，embedding 模型 `{store.meta.get('embed_model')}`，维度 {store.meta.get('embed_dim')}")
    st.markdown(f"- FAISS 索引类型：{store.meta.get('index_type')}；向量库目录 `{ROOT / 'data' / 'processed' / 'index_gte'}`")
    st.markdown(f"- 重排模型：`{rr.model_name}`")
    st.markdown(f"- 生成模型：`{gen.llm.model}`（本地 4-bit 量化）")
    st.markdown("- 流程：离线索引（解析→切分→向量化→FAISS/BM25）→ 在线问答（检索→RRF→重排→Prompt→LLM→引用校验）→ 评估")


def main():
    st.title("📚 审计领域 RAG 系统")
    st.caption("选题二：面向领域应用的 RAG 系统 · 离线索引 / 在线问答 / 评估优化")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["问答", "示例回答回放", "检索调试", "评估看板", "系统信息"])
    with tab1:
        page_qa()
    with tab2:
        page_examples()
    with tab3:
        page_debug()
    with tab4:
        page_board()
    with tab5:
        page_info()


if __name__ == "__main__":
    main()
