## E1 切分策略与参数

| 策略 | size | overlap | chunks | Recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 256 | 0 | 2409 | 0.315 | 0.201 | 0.233 |
| fixed | 256 | 64 | 3201 | 0.347 | 0.209 | 0.278 |
| fixed | 256 | 128 | 4782 | 0.363 | 0.254 | 0.336 |
| fixed | 512 | 0 | 1219 | 0.444 | 0.263 | 0.330 |
| fixed | 512 | 64 | 1389 | 0.395 | 0.256 | 0.321 |
| fixed | 512 | 128 | 1613 | 0.347 | 0.238 | 0.301 |
| fixed | 1024 | 0 | 626 | 0.427 | 0.284 | 0.374 |
| fixed | 1024 | 64 | 668 | 0.444 | 0.281 | 0.354 |
| fixed | 1024 | 128 | 710 | 0.556 | 0.341 | 0.472 |
| recursive | 256 | 0 | 4648 | 0.306 | 0.263 | 0.283 |
| recursive | 256 | 64 | 4648 | 0.315 | 0.235 | 0.264 |
| recursive | 256 | 128 | 4649 | 0.290 | 0.247 | 0.292 |
| recursive | 512 | 0 | 3702 | 0.274 | 0.229 | 0.257 |
| recursive | 512 | 64 | 3702 | 0.274 | 0.229 | 0.257 |
| recursive | 512 | 128 | 3702 | 0.290 | 0.234 | 0.265 |
| recursive | 1024 | 0 | 3474 | 0.274 | 0.229 | 0.257 |
| recursive | 1024 | 64 | 3474 | 0.274 | 0.229 | 0.257 |
| recursive | 1024 | 128 | 3474 | 0.274 | 0.229 | 0.257 |
| structure | 256 | 0 | 4723 | 0.581 | 0.404 | 0.466 |
| structure | 256 | 64 | 4723 | 0.589 | 0.369 | 0.440 |
| structure | 256 | 128 | 4724 | 0.565 | 0.394 | 0.474 |
| structure | 512 | 0 | 3381 | 0.581 | 0.426 | 0.483 |
| structure | 512 | 64 | 3381 | 0.581 | 0.427 | 0.490 |
| structure | 512 | 128 | 3381 | 0.597 | 0.433 | 0.499 |
| structure | 1024 | 0 | 3010 | 0.565 | 0.413 | 0.479 |
| structure | 1024 | 64 | 3010 | 0.565 | 0.413 | 0.479 |
| structure | 1024 | 128 | 3010 | 0.565 | 0.413 | 0.477 |

## E2 Embedding 选型

| 模型 | 维度 | 嵌入耗时(s) | Recall@5 | MRR | nDCG@5 |
| --- | --- | --- | --- | --- | --- |
| bge-small-zh-v1.5 | 512 | 5.600 | 0.581 | 0.427 | 0.490 |
| bge-base-zh-v1.5 | 768 | 28.900 | 0.621 | 0.421 | 0.495 |
| m3e-base | 768 | 29.500 | 0.371 | 0.252 | 0.292 |
| gte-base-zh | 768 | 28.900 | 0.677 | 0.532 | 0.598 |

## E3 检索策略（gte-base）

| 配置 | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@5 | 时延(s) |
| --- | --- | --- | --- | --- | --- | --- |
| dense | 0.435 | 0.677 | 0.758 | 0.544 | 0.598 | 0.086 |
| sparse | 0.323 | 0.500 | 0.548 | 0.391 | 0.438 | 0.009 |
| hybrid | 0.371 | 0.710 | 0.750 | 0.497 | 0.580 | 0.029 |

## E4 重排（gte-base）

| 配置 | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@5 | 时延(s) |
| --- | --- | --- | --- | --- | --- | --- |
| dense_rerank=False | 0.435 | 0.677 | 0.758 | 0.544 | 0.598 | 0.009 |
| dense_rerank=True | 0.355 | 0.750 | 0.798 | 0.500 | 0.584 | 0.231 |
| hybrid_rerank=False | 0.371 | 0.710 | 0.750 | 0.497 | 0.580 | 0.030 |
| hybrid_rerank=True | 0.323 | 0.742 | 0.815 | 0.472 | 0.548 | 0.215 |

## E5 top-k

| 配置 | Recall@5 | MRR | nDCG@5 | 时延(s) |
| --- | --- | --- | --- | --- |
| dense_rerank=False_top1 | 0.435 | 0.435 | 0.435 | 0.008 |
| dense_rerank=False_top3 | 0.629 | 0.522 | 0.565 | 0.009 |
| dense_rerank=False_top5 | 0.677 | 0.532 | 0.598 | 0.009 |
| dense_rerank=False_top10 | 0.677 | 0.544 | 0.598 | 0.009 |
| dense_rerank=False_top20 | 0.677 | 0.549 | 0.598 | 0.009 |
| dense_rerank=True_top1 | 0.355 | 0.355 | 0.355 | 0.197 |
| dense_rerank=True_top3 | 0.613 | 0.462 | 0.507 | 0.198 |
| dense_rerank=True_top5 | 0.750 | 0.494 | 0.584 | 0.199 |
| dense_rerank=True_top10 | 0.750 | 0.500 | 0.584 | 0.199 |
| dense_rerank=True_top20 | 0.750 | 0.502 | 0.584 | 0.200 |
| hybrid_rerank=False_top1 | 0.371 | 0.371 | 0.371 | 0.029 |
| hybrid_rerank=False_top3 | 0.597 | 0.465 | 0.514 | 0.030 |
| hybrid_rerank=False_top5 | 0.710 | 0.490 | 0.580 | 0.029 |
| hybrid_rerank=False_top10 | 0.710 | 0.497 | 0.580 | 0.030 |
| hybrid_rerank=False_top20 | 0.710 | 0.506 | 0.580 | 0.029 |
| hybrid_rerank=True_top1 | 0.323 | 0.323 | 0.316 | 0.216 |
| hybrid_rerank=True_top3 | 0.548 | 0.417 | 0.462 | 0.216 |
| hybrid_rerank=True_top5 | 0.742 | 0.461 | 0.548 | 0.216 |
| hybrid_rerank=True_top10 | 0.742 | 0.472 | 0.548 | 0.218 |
| hybrid_rerank=True_top20 | 0.742 | 0.476 | 0.548 | 0.218 |

## E7 端到端生成评估（70 题）

| 指标 | 值 |
| --- | --- |
| n | 70 |
| errors | 0 |
| refusal_accuracy | 1.000 |
| refusal_correct | 8 |
| refusal_total | 8 |
| false_refusal_rate | 0.161 |
| citation_precision | 1.000 |
| citation_coverage | 1.000 |
| citation_valid_total | 143 |
| citation_all_total | 143 |
| judge_correctness | 0.846 |
| n_judged | 52 |
| faithfulness | 0.681 |
| answer_relevancy | 0.869 |
| context_relevance | 0.922 |
| avg_latency_answer_sec | 3.143 |
| avg_latency_judge_sec | 1.661 |

## 引用支撑率

| 指标 | 值 | 支持题数 | 可答题数 |
| --- | --- | --- | --- |
| citation_evidence_support_rate | 0.742 | 46 | 62 |