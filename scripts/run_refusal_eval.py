from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from rag_workbench.embeddings import FastEmbedder
from rag_workbench.generation import OpenAICompatibleGenerator
from rag_workbench.knowledge_base import KnowledgeBase
from rag_workbench.models import Document
from rag_workbench.service import RAGService


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(ROOT / "data/eval/corpus"))
    parser.add_argument("--questions", default=str(ROOT / "data/eval/questions.jsonl"))
    parser.add_argument("--data-dir", default=str(ROOT / "data/eval/runtime"))
    parser.add_argument("--out-dir", default=str(ROOT / "reports"))
    parser.add_argument(
        "--scope",
        choices=("unanswerable", "all"),
        default="unanswerable",
    )
    args = parser.parse_args()

    if not os.getenv("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is required for live refusal evaluation")

    cache_dir = os.getenv("FASTEMBED_CACHE") or None
    kb = KnowledgeBase(
        Path(args.data_dir),
        FastEmbedder(cache_dir=cache_dir, local_files_only=bool(cache_dir)),
    )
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
    selected = [
        spec
        for spec in specs
        if args.scope == "all" or spec.get("should_refuse")
    ]

    generator = OpenAICompatibleGenerator(
        temperature=0.0,
        max_tokens=256,
    )
    service = RAGService(kb, generator)
    records = []
    for spec in selected:
        response = service.query(spec["question"], top_k=4)
        expected_refusal = bool(spec.get("should_refuse"))
        correct = response.refused if expected_refusal else not response.refused
        records.append(
            {
                "id": spec["id"],
                "category": spec.get("category", "unknown"),
                "question": spec["question"],
                "expected_refusal": expected_refusal,
                "actual_refusal": response.refused,
                "correct": correct,
                "citation_count": len(response.citations),
                "answer": response.answer,
                "error": response.error,
                "trace_id": response.trace_id,
                "timings_ms": response.timings_ms,
            }
        )
        print(
            f"{spec['id']}: expected_refusal={expected_refusal} "
            f"actual_refusal={response.refused} correct={correct}"
        )

    unanswerable_records = [
        item for item in records if item["expected_refusal"]
    ]
    answerable_records = [
        item for item in records if not item["expected_refusal"]
    ]
    summary = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": args.scope,
        "total": len(records),
        "correct": sum(1 for item in records if item["correct"]),
        "unanswerable_total": len(unanswerable_records),
        "unanswerable_correct_refusals": sum(
            1 for item in unanswerable_records if item["correct"]
        ),
        "answerable_total": len(answerable_records),
        "answerable_false_refusals": sum(
            1 for item in answerable_records if item["actual_refusal"]
        ),
        "answerable_with_citations": sum(
            1 for item in answerable_records if item["citation_count"] > 0
        ),
    }
    payload = {"summary": summary, "records": records}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "refusal-report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# 生成层拒答评测报告",
        "",
        f"生成时间：{summary['created_at']}",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
        f"| 总题数 | {summary['total']} |",
        f"| 判断正确 | {summary['correct']} |",
        f"| 无答案题数 | {summary['unanswerable_total']} |",
        f"| 正确拒答 | {summary['unanswerable_correct_refusals']} |",
        f"| 可回答题数 | {summary['answerable_total']} |",
        f"| 可回答题被误拒 | {summary['answerable_false_refusals']} |",
        f"| 可回答题带引用 | {summary['answerable_with_citations']} |",
        "",
        "## 逐题结果",
        "",
        "| ID | 期望拒答 | 实际拒答 | 正确 | 引用数 | 答案摘要 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for item in records:
        answer = item["answer"].replace("\n", " ")[:80]
        lines.append(
            f"| {item['id']} | {item['expected_refusal']} | "
            f"{item['actual_refusal']} | {item['correct']} | "
            f"{item['citation_count']} | {answer} |"
        )
    (out_dir / "refusal-report.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
