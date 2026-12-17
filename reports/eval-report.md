# Enterprise RAG Workbench 评测报告

生成时间：2026-12-17T16:06:24+08:00

## 数据集

| 指标 | 数值 |
|---|---:|
| 总问题 | 50 |
| 可回答题 | 40 |
| 无答案题 | 10 |
| 语料文档 | 8 |
| 语料切块 | 14 |

## 检索结果

| 方法 | k | Hit rate | Recall | MRR |
|---|---:|---:|---:|---:|
| BM25 | 1 | 0.8750 | 0.8250 | 0.8750 |
| BM25 | 3 | 1.0000 | 0.9875 | 0.9292 |
| BM25 | 5 | 1.0000 | 1.0000 | 0.9292 |
| Vector | 1 | 0.7000 | 0.6500 | 0.7000 |
| Vector | 3 | 0.9000 | 0.8750 | 0.7917 |
| Vector | 5 | 0.9250 | 0.9000 | 0.7979 |
| Hybrid_RRF | 1 | 0.8750 | 0.8250 | 0.8750 |
| Hybrid_RRF | 3 | 1.0000 | 0.9875 | 0.9292 |
| Hybrid_RRF | 5 | 1.0000 | 1.0000 | 0.9292 |

## 无答案题说明

10 unanswerable cases are reserved for generation-level refusal evaluation. Retrieval metrics below are computed only on answerable cases.

## 分类结果（k=5）

| 类型 | 方法 | 数量 | Hit rate | Recall | MRR |
|---|---|---:|---:|---:|---:|
| direct | BM25 | 29 | 1.0000 | 1.0000 | 0.9195 |
| direct | Vector | 29 | 0.8966 | 0.8966 | 0.8046 |
| direct | Hybrid_RRF | 29 | 1.0000 | 1.0000 | 0.9195 |
| paraphrase | BM25 | 11 | 1.0000 | 1.0000 | 0.9545 |
| paraphrase | Vector | 11 | 1.0000 | 0.9091 | 0.7803 |
| paraphrase | Hybrid_RRF | 11 | 1.0000 | 1.0000 | 0.9545 |

## 结果解读

- 当前 40 道可回答题中有较多直接术语题，BM25 的关键词匹配非常强。
- 当前默认 Hybrid_RRF 使用验证集选出的 vector=0.1、lexical=1.0，与 BM25 基线持平，尚未体现语义增益。
- 向量检索在直接术语题上不如 BM25；后续应在同义改写题和更语义化的问题上单独比较。
- 权重选择已通过 scripts/tune_hybrid.py 在验证集完成，并用 19 题留出集做过最终评估。

## 口径

- Hit rate：top-k 中至少出现一个相关块的比例。
- Recall：相关块被召回的比例。
- MRR：第一个相关块排名倒数的平均值。
