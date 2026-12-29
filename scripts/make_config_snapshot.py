"""Generate frozen experiment config snapshot config/experiment_config.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

cfg = {
    "seed": C.SEED,
    "seed_env": "RAG_SEED",
    "embedding": {
        "final_model": "models/gte-base-zh",
        "final_dim": 768,
        "title_prefix_for_embedding": True,
        "bge_query_prefix": "为这个句子生成表示以用于检索相关文章：",
        "candidates_E2": ["bge-small-zh-v1.5", "bge-base-zh-v1.5", "m3e-base", "gte-base-zh"],
    },
    "chunking": {
        "final_strategy": "structure",
        "final_size": 512,
        "final_overlap": 64,
        "E1_grid": {
            "strategies": ["structure", "fixed", "recursive"],
            "sizes": [256, 512, 1024],
            "overlaps": [0, 64, 128],
        },
    },
    "index": {
        "dense": "FAISS IndexFlatIP",
        "sparse": "BM25Okapi (k1=1.5, b=0.75, jieba)",
    },
    "retrieval": {
        "recall_k": C.RECALL_K,
        "top_k": C.TOP_K,
        "rrf_k": C.RRF_K,
        "modes": ["dense", "sparse", "hybrid"],
        "rerank_model": "models/bge-reranker-base",
    },
    "generation": {
        "model": "models/Qwen2.5-7B-Instruct",
        "quantization": "4-bit NF4 (bitsandbytes, double quant)",
        "temperature": 0,
        "do_sample": False,
        "max_new_tokens": 400,
        "max_context_chars": 6000,
        "refusal_phrase": "根据现有资料无法回答",
        "top_k": 5,
    },
    "evaluation": {
        "judge_model": "models/Qwen2.5-3B-Instruct",
        "judge_quantization": "4-bit NF4",
        "judge_temperature": 0,
        "judge_implementation": "self-implemented LLM-as-judge following RAGAS metric definitions (not the ragas library)",
        "retrieval_metrics": ["recall@1", "recall@3", "recall@5", "recall@10", "hit@k", "ndcg@k", "mrr"],
        "ks": [1, 3, 5, 10],
        "refusal_questions_excluded_from_retrieval": True,
    },
    "data": {
        "official_pdf_docs": 59,
        "sample_docs_in_index": 4,
        "total_index_docs": 63,
        "chunks": 3381,
        "testset": "eval/testset.jsonl",
        "testset_items": 70,
        "testset_split": {"single_hop": 48, "multi_hop": 10, "table": 4, "refusal": 8},
        "train_dev_test_split": "none (all 70 items are held-out test questions; no model fine-tuning)",
    },
}

out = ROOT / "config" / "experiment_config.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", out)
