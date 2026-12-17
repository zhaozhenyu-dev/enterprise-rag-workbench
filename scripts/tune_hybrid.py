from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

from rag_workbench.embeddings import FastEmbedder
from rag_workbench.evaluation import EvalCase, evaluate_retrieval
from rag_workbench.knowledge_base import KnowledgeBase
from rag_workbench.lexical import BM25Index
from rag_workbench.models import Document, RetrievedChunk


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(ROOT / "data/eval/corpus"))
    parser.add_argument("--questions", default=str(ROOT / "data/eval/questions.jsonl"))
    parser.add_argument("--data-dir", default=str(ROOT / "data/eval/runtime"))
    parser.add_argument("--out-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()

    cache_dir = os.getenv("FASTEMBED_CACHE") or None
    embedder = FastEmbedder(cache_dir=cache_dir, local_files_only=bool(cache_dir))
    kb = KnowledgeBase(Path(args.data_dir), embedder)
    for path in sorted(Path(args.corpus).glob("*.md")):
        kb.ingest(
            Document(
                id=path.stem,
                title=path.stem.replace("_", " "),
                text=path.read_text(encoding="utf-8"),
                source=path.name,
            )
        )

    specs = [
        json.loads(line)
        for line in Path(args.questions)
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    answerable: list[EvalCase] = []
    categories: dict[str, str] = {}
    for spec in specs:
        if spec.get("should_refuse"):
            continue
        phrases = spec["expected_phrases"]
        expected_document = spec["expected_document"]
        relevant = {
            chunk.id
            for chunk in kb.chunks
            if chunk.document_id == expected_document
            and any(phrase in chunk.text for phrase in phrases)
        }
        if not relevant:
            raise ValueError(f"No matching chunk for {spec['id']}")
        case = EvalCase(
            id=spec["id"],
            question=spec["question"],
            relevant_chunk_ids=frozenset(relevant),
        )
        answerable.append(case)
        categories[case.id] = spec.get("category", "unknown")

    # Deterministic stratified split; test cases are never used to choose weights.
    grouped: dict[str, list[EvalCase]] = defaultdict(list)
    for case in sorted(answerable, key=lambda item: item.id):
        grouped[categories[case.id]].append(case)
    dev_cases: list[EvalCase] = []
    test_cases: list[EvalCase] = []
    for category in sorted(grouped):
        for index, case in enumerate(grouped[category]):
            (dev_cases if index % 2 == 0 else test_cases).append(case)

    candidates = [
        (0.1, 1.0),
        (0.25, 1.0),
        (0.5, 1.0),
        (0.75, 1.0),
        (1.0, 1.0),
        (1.5, 1.0),
        (2.0, 1.0),
        (1.0, 1.5),
        (1.0, 2.0),
    ]

    tuning_results: list[dict] = []
    for vector_weight, lexical_weight in candidates:
        aggregate = evaluate_retrieval(
            dev_cases,
            lambda question, top_k, vw=vector_weight, lw=lexical_weight: kb.retrieve(
                question,
                top_k=top_k,
                vector_weight=vw,
                lexical_weight=lw,
            ),
            top_k=5,
        )["aggregate"]
        tuning_results.append(
            {
                "vector_weight": vector_weight,
                "lexical_weight": lexical_weight,
                "dev": aggregate,
            }
        )
    tuning_results.sort(
        key=lambda item: (
            item["dev"]["mrr"],
            item["dev"]["recall"],
            item["dev"]["hit_rate"],
            -item["vector_weight"],
        ),
        reverse=True,
    )
    best = tuning_results[0]
    chosen_vw = best["vector_weight"]
    chosen_lw = best["lexical_weight"]

    holdout = {}
    for k in (1, 3, 5):
        holdout[f"k={k}"] = evaluate_retrieval(
            test_cases,
            lambda question, top_k, vw=chosen_vw, lw=chosen_lw: kb.retrieve(
                question,
                top_k=top_k,
                vector_weight=vw,
                lexical_weight=lw,
            ),
            top_k=k,
        )["aggregate"]

    chunks_by_id = {chunk.id: chunk for chunk in kb.chunks}
    lexical = BM25Index(kb.chunks)

    def bm25_retrieve(question: str, top_k: int) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk=chunks_by_id[chunk_id],
                fused_score=score,
                lexical_score=score,
            )
            for chunk_id, score in lexical.search(question, top_k=top_k)
        ]

    bm25_holdout = {}
    for k in (1, 3, 5):
        bm25_holdout[f"k={k}"] = evaluate_retrieval(
            test_cases,
            bm25_retrieve,
            top_k=k,
        )["aggregate"]

    report = {
        "split": {"dev": len(dev_cases), "test": len(test_cases)},
        "selected_weights": {
            "vector_weight": chosen_vw,
            "lexical_weight": chosen_lw,
        },
        "dev_results": tuning_results,
        "holdout_hybrid": holdout,
        "holdout_bm25": bm25_holdout,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tuning-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Hybrid RRF 调参报告",
        "",
        f"- Dev 集：{len(dev_cases)} 题",
        f"- Test 集：{len(test_cases)} 题（只用于最终评估，不参与选权重）",
        f"- 选中权重：vector={chosen_vw}, lexical={chosen_lw}",
        "",
        "## 验证集调参结果（k=5）",
        "",
        "| vector_weight | lexical_weight | Hit@5 | Recall@5 | MRR@5 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for item in tuning_results:
        metrics = item["dev"]
        lines.append(
            f"| {item['vector_weight']} | {item['lexical_weight']} | "
            f"{metrics['hit_rate']:.4f} | {metrics['recall']:.4f} | "
            f"{metrics['mrr']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 测试集最终结果",
            "",
            "| 方法 | k | Hit rate | Recall | MRR |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, metrics in holdout.items():
        k = label.split("=")[1]
        lines.append(
            f"| Hybrid(selected) | {k} | {metrics['hit_rate']:.4f} | "
            f"{metrics['recall']:.4f} | {metrics['mrr']:.4f} |"
        )
    for label, metrics in bm25_holdout.items():
        k = label.split("=")[1]
        lines.append(
            f"| BM25 baseline | {k} | {metrics['hit_rate']:.4f} | "
            f"{metrics['recall']:.4f} | {metrics['mrr']:.4f} |"
        )
    (out_dir / "tuning-report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["selected_weights"], ensure_ascii=False))
    print("holdout_hybrid", json.dumps(holdout, ensure_ascii=False))
    print("holdout_bm25", json.dumps(bm25_holdout, ensure_ascii=False))


if __name__ == "__main__":
    main()
