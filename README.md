# 审计领域 RAG 系统（选题二）

面向审计领域的检索增强生成系统：离线索引（解析→切分→向量化→索引）+ 在线问答（检索→重排→生成→引用溯源）+ 评估优化（检索指标 + 生成指标 + 消融实验）。

## 目录结构

```
.
├── app/
│   └── streamlit_app.py          # 演示界面（问答 / 示例回答回放 / 检索调试 / 评估看板 / 系统信息，共 5 个页签）
├── 交付说明.md                     # 交付包内容说明（对应评分标准要求）
├── 启动.cmd                        # 一键启动演示界面（Windows，CRLF）
├── SHA256.json                     # 全包文件 SHA-256 清单（配合 scripts/verify_sha256.py 校验）
├── docs/                           # 补充材料（人工复核模板、RAGAS 口径与数据划分说明）
├── data/
│   ├── raw/                       # 原始语料（CICPA 审计准则与指南 PDF、五类格式样例、manifest.json）
│   └── processed/
│       ├── parsed/                # 解析后的文档块（每文档一个 JSON）
│       ├── chunks_index.jsonl     # 索引语料切分结果（3,381 chunks）
│       ├── parse_quality.json     # 解析质量统计
│       ├── index_gte/             # 最终配置 FAISS 索引 + 向量 + BM25 + meta（本地随包，Git 已排除）
│       └── base_index_bge_small/  # E1/E2 基线索引（bge-small-zh-v1.5，本地随包，Git 已排除）
├── eval/
│   └── testset.jsonl              # 70 题评测集（单跳/多跳/表格/拒答，带原文引文证据）
├── models/                        # 本地模型：随包 gte-base-zh、bge-reranker-base；Qwen2.5-7B/3B 需下载（scripts/download_models.py）
├── results/                       # 实验 JSON / CSV 结果与逐题明细
├── logs/                          # 端到端、判分、消融与引用约束消融运行日志
├── report/                        # 实验报告与评估报告、架构图、图表
├── config/                        # experiment_config.json（冻结参数与随机种子 42）
├── tests/                         # 12 项单元测试（python -m unittest discover -s tests -v）
├── scripts/                       # 下载、建库、消融、重放、哈希校验、端到端评估、作图
└── src/                           # 核心代码：parse / chunk / index / retrieval / generate / llm / local_llm / evaluate / config / utils
```

## 环境

- Python 3.12（`.venv`）
- PyTorch 2.11 + CUDA 12.8（RTX 4060 Laptop 8GB）
- transformers 4.49.0 + bitsandbytes 0.51.0（4-bit NF4 量化）
- sentence-transformers 3.4.1、faiss-cpu、rank-bm25、PyMuPDF、python-docx、RapidOCR、streamlit

## 代码仓库与获取方式

- 代码仓库主页：https://github.com/Wzhenyong/audit-rag-llm-course
- 克隆命令：`git clone https://github.com/Wzhenyong/audit-rag-llm-course.git`

说明：GitHub 仓库未包含模型权重（`models/`）、可重建的向量索引文件（`*.faiss`、`vectors.npy`）以及 59 篇官方原始 PDF（`data/raw/pdf/`），这些路径在 `.gitignore` 中被排除。全新 `git clone` 后需按以下步骤在本地重建模型、语料与索引：

1. 安装依赖：按下方“快速开始”步骤 0 安装 PyTorch 与 `requirements.txt`。
2. 下载并解析语料：运行 `python scripts/download_corpus.py` 和 `python scripts/build_corpus.py`（下载脚本会自动合并网页同名附件链接、取完整标题并解压压缩包内的 23 项准则，共还原 59 篇官方 PDF；每篇来源 URL 与 SHA-256 记录在 `data/raw/manifest.json` 可供核对）。
3. 下载模型（注意：全新 clone 后 `models/` 目录为空，而默认 `python scripts/download_models.py` 只下载 Qwen2.5-7B 生成模型，**不包含**向量模型 `gte-base-zh` 与重排模型 `bge-reranker-base`）：
   - 完整复现（推荐）：`python scripts/download_models.py --all`（一次下载 Qwen2.5-7B、判分模型 Qwen2.5-3B、`gte-base-zh`、`bge-reranker-base` 以及 E1/E2 消融用的 `bge-small`/`bge-base`/`m3e`，均来自 ModelScope）。
   - 仅跑主流程：运行 `python scripts/download_models.py` 下载 7B 生成模型，另从 ModelScope 下载 `AI-ModelScope/gte-base-zh` 至 `models/gte-base-zh`、`Xorbits/bge-reranker-base` 至 `models/bge-reranker-base`；复现 E1/E2 消融需再执行 `python scripts/download_models.py --ablations` 下载 `bge-small-zh-v1.5` 等三个消融向量模型，并用 `scripts/build_index.py` 构建 `data/processed/base_index_bge_small` 索引后运行 E1。
4. 构建最终索引：仓库已随附索引语料切分文件 `data/processed/chunks_index.jsonl`，无需重新解析与切分，安装向量模型后直接执行：
   `python scripts/build_index.py data/processed/chunks_index.jsonl models/gte-base-zh data/processed/index_gte`
5. 自检与完整性校验：
   - 单元测试：`python -m unittest discover -s tests -v`（12 项纯函数测试，无需 GPU/模型，全部通过）。
   - 哈希校验：`python scripts/verify_sha256.py --git-only`（仅校验 Git 已跟踪文件）；本地完整交付目录可直接运行 `python scripts/verify_sha256.py` 校验全部清单文件。
   - 演示界面：资源未就绪时「问答/检索调试/系统信息」会给出友好提示而不会崩溃，「示例回答回放」和「评估看板」无需任何模型即可直接查看。

## 快速开始

```powershell
# 0) 安装依赖（Python 3.12）
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
pip install -r requirements.txt
# 0b) 下载生成模型（交付包未包含 Qwen2.5-7B，约 14 GB；不下载则只能用检索侧功能）
python scripts/download_models.py
# 1) 运行环境（如已在项目中创建 .venv 可直接激活）

# 2) 若模型/索引尚未准备：
python scripts/download_corpus.py         # 下载中注协准则 PDF（官方公开附件）
python scripts/build_corpus.py            # 生成五类格式样例 + 解析全部文档
python scripts/build_index_corpus.py      # 生成索引语料 chunks
python scripts/build_index.py data/processed/chunks_index.jsonl models/gte-base-zh data/processed/index_gte  # 构建 FAISS + BM25 索引

# 2b) 单元测试（12 项纯函数测试，无需 GPU/模型）
python -m unittest discover -s tests -v
# 2c) 交付包哈希完整性校验（git clone 用户加 --git-only）
python scripts/verify_sha256.py

# 3) 检索消融实验（E1-E5）
python scripts/run_ablation.py            # 全部；或用 --only=E3,E4 指定

# 4) 端到端生成评估（70 题 + LLM-as-judge）
python scripts/run_e2e.py                 # 需要 GPU 与本地 Qwen2.5 模型

# 5) 图表与结果表
python scripts/make_figures.py

# 6) 演示界面
streamlit run app/streamlit_app.py
```

## 关键设计

| 环节 | 实现 |
|---|---|
| 解析 | PDF(PyMuPDF)/Word(python-docx)/Markdown/OCR(RapidOCR)/表格(CSV→MD) 五类；按文件内容哈希去重 |
| 切分 | 结构感知（按章节）+ 递归回退；固定/递归/语义作对照；保留标题层级与 page/section metadata |
| 向量化 | gte-base-zh（768 维，最终配置）；候选 bge-small/bge-base/m3e；embedding 输入前拼接文档标题与章节路径 |
| 索引 | FAISS IndexFlatIP + BM25（jieba 分词），独立持久化 |
| 检索 | dense / sparse / hybrid（RRF 融合，k=60；查询规范化为轻量去空格，本次评测集中未触发第三路） |
| 重排 | bge-reranker-base 交叉编码器，对 top-20 候选重排取 top-5 |
| 生成 | Qwen2.5-7B-Instruct 4-bit 量化；Prompt 限定仅依据资料、逐条 [S#] 引用、资料不足拒答、temperature=0 |
| 引用溯源 | `[S#]` → chunk_id / 文档 / 章节 / 页码；程序校验引用标签合法性，统计引用正确率与覆盖率 |
| 评估 | Recall@k / Hit@k / MRR / nDCG@k（引文匹配，切分方式无关）；生成侧 LLM-as-judge：正确率 / Faithfulness / Relevancy / Context Relevance；拒答正确率 |

## 评测集

`eval/testset.jsonl` 共 70 题：48 单跳、10 多跳、4 表格、8 拒答。每题包含 `gold_answer` 与 `gold_evidence`（原文引文 + 来源 chunk）。检索评估对拒答题跳过，避免 gold 为空污染指标。

## 说明

- 语料来自中国注册会计师协会官网通知附件（审计准则 23 项 + 应用指南 34 项 + 1211/1321 修订），均为公开文件；格式样例（Word、Markdown、CSV、扫描件）由课程项目自行构造，用于覆盖五类解析流程。
- 所有结果均为本机实际运行产出，原始日志与 JSON 保存在 `results/`。
