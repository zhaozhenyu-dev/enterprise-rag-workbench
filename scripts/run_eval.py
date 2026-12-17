from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from rag_workbench.embeddings import FastEmbedder
from rag_workbench.evaluation import EvalCase, evaluate_retrieval
from rag_workbench.knowledge_base import KnowledgeBase
from rag_workbench.lexical import BM25Index
from rag_workbench.models import Document, RetrievedChunk


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def resolve_relevant_chunks(kb: KnowledgeBase, spec: dict) -> set[str]:
    if spec.get("should_refuse"):
        return set()
    expected_document = spec.get("expected_document")
    phrases = spec.get("expected_phrases") or []
    if not expected_document or not phrases:
        raise ValueError(f"{spec['id']} needs expected_document and expected_phrases")

    matches = set()
    for chunk in kb.chunks:
        if chunk.document_id != expected_document:
            continue
        if any(phrase in chunk.text for phrase in phrases):
            matches.add(chunk.id)
    if not matches:
        raise ValueError(
            f"{spec['id']} anchor not found in document {expected_document}: {phrases}"
        )
    return matches


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        default=str(ROOT / "data" / "eval" / "corpus"),
    )
    parser.add_argument(
        "--questions",
        default=str(ROOT / "data" / "eval" / "questions.jsonl"),
    )
    parser.add_argument(
        "--data-dir",
        default=str(ROOT / "data" / "eval" / "runtime"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "reports"),
    )
    args = parser.parse_args()

    corpus_dir = Path(args.corpus)
    question_path = Path(args.questions)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = os.getenv("FASTEMBED_CACHE") or None
    embedder = FastEmbedder(cache_dir=cache_dir, local_files_only=bool(cache_dir))
    kb = KnowledgeBase(data_dir, embedder)

    for path in sorted(corpus_dir.glob("*.md")):
        kb.ingest(
            Document(
                id=path.stem,
                title=path.stem.replace("_", " "),
                text=path.read_text(encoding="utf-8"),
                source=path.name,
            )
        )
    print(f"corpus documents={len(kb.documents)} chunks={len(kb.chunks)}")

    specs = load_jsonl(question_path)
    resolved_cases: list[EvalCase] = []
    unanswerable: list[dict] = []
    category_by_id: dict[str, str] = {}
    for spec in specs:
        relevant_ids = resolve_relevant_chunks(kb, spec)
        category_by_id[spec["id"]] = spec.get("category", "unknown")
        if spec.get("should_refuse"):
            unanswerable.append(spec)
        resolved_cases.append(
            EvalCase(
                id=spec["id"],
                question=spec["question"],
                relevant_chunk_ids=frozenset(relevant_ids),
                should_refuse=bool(spec.get("should_refuse")),
            )
        )

    answerable_cases = [case for case in resolved_cases if not case.should_refuse]
    chunks_by_id = {chunk.id: chunk for chunk in kb.chunks}
    lexical = BM25Index(kb.chunks)

    def lexical_retrieve(question: str, top_k: int) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk=chunks_by_id[chunk_id],
                fused_score=score,
                lexical_score=score,
            )
            for chunk_id, score in lexical.search(question, top_k=top_k)
        ]

    def vector_retrieve(question: str, top_k: int) -> list[RetrievedChunk]:
        query_vector = embedder.embed_texts([question])[0]
        return [
            RetrievedChunk(
                chunk=chunk,
                fused_score=score,
                vector_score=score,
            )
            for chunk, score in kb._vector_store.search(query_vector, top_k=top_k)
        ]

    methods = {
        "BM25": lexical_retrieve,
        "Vector": vector_retrieve,
        "Hybrid_RRF": lambda question, top_k: kb.retrieve(question, top_k=top_k),
    }
    results = {}
    for method_name, retrieve in methods.items():
        results[method_name] = {}
        for k in (1, 3, 5):
            results[method_name][f"k={k}"] = evaluate_retrieval(
                answerable_cases,
                retrieve,
                top_k=k,
            )["aggregate"]

    report = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": {
            "total_questions": len(specs),
            "answerable_questions": len(answerable_cases),
            "unanswerable_questions": len(unanswerable),
            "corpus_documents": len(kb.documents),
            "corpus_chunks": len(kb.chunks),
        },
        "metrics": results,
        "by_category_k5": {},
        "unanswerable_note": (
            "10 unanswerable cases are reserved for generation-level refusal evaluation. "
            "Retrieval metrics below are computed only on answerable cases."
        ),
    }
    for category in sorted(set(category_by_id.values())):
        if category == "unanswerable":
            continue
        category_cases = [
            case for case in answerable_cases if category_by_id[case.id] == category
        ]
        report["by_category_k5"][category] = {}
        for method_name, retrieve in methods.items():
            report["by_category_k5"][category][method_name] = evaluate_retrieval(
                category_cases,
                retrieve,
                top_k=5,
            )["aggregate"]
    (out_dir / "eval-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Enterprise RAG Workbench 评测报告",
        "",
        f"生成时间：{report['created_at']}",
        "",
        "## 数据集",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 总问题 | {len(specs)} |",
        f"| 可回答题 | {len(answerable_cases)} |",
        f"| 无答案题 | {len(unanswerable)} |",
        f"| 语料文档 | {len(kb.documents)} |",
        f"| 语料切块 | {len(kb.chunks)} |",
        "",
        "## 检索结果",
        "",
        "| 方法 | k | Hit rate | Recall | MRR |",
        "|---|---:|---:|---:|---:|",
    ]
    for method_name, method_results in results.items():
        for label, metrics in method_results.items():
            k_value = label.split("=")[1]
            lines.append(
                f"| {method_name} | {k_value} | "
                f"{metrics['hit_rate']:.4f} | "
                f"{metrics['recall']:.4f} | "
                f"{metrics['mrr']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## 无答案题说明",
            "",
            report["unanswerable_note"],
            "",
            "## 分类结果（k=5）",
            "",
            "| 类型 | 方法 | 数量 | Hit rate | Recall | MRR |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for category, category_results in report["by_category_k5"].items():
        for method_name, metrics in category_results.items():
            lines.append(
                f"| {category} | {method_name} | {metrics['count']} | "
                f"{metrics['hit_rate']:.4f} | {metrics['recall']:.4f} | "
                f"{metrics['mrr']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## 结果解读",
            "",
            "- 当前 40 道可回答题中有较多直接术语题，BM25 的关键词匹配非常强。",
            "- 当前默认 Hybrid_RRF 使用验证集选出的 vector=0.1、lexical=1.0，与 BM25 基线持平，尚未体现语义增益。",
            "- 向量检索在直接术语题上不如 BM25；后续应在同义改写题和更语义化的问题上单独比较。",
            "- 权重选择已通过 scripts/tune_hybrid.py 在验证集完成，并用 19 题留出集做过最终评估。",
            "",
            "## 口径",
            "",
            "- Hit rate：top-k 中至少出现一个相关块的比例。",
            "- Recall：相关块被召回的比例。",
            "- MRR：第一个相关块排名倒数的平均值。",
        ]
    )
    (out_dir / "eval-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
