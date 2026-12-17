from __future__ import annotations

import argparse
import os
from pathlib import Path

from rag_workbench.embeddings import FastEmbedder
from rag_workbench.knowledge_base import KnowledgeBase
from rag_workbench.models import Document


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest sample docs and run hybrid retrieval")
    parser.add_argument(
        "--data-dir",
        default=str(Path(__file__).resolve().parents[1] / "data" / "runtime"),
    )
    parser.add_argument(
        "--question",
        default="怎样验证 overlap 是否真的生效",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    cache_dir = os.getenv("FASTEMBED_CACHE")
    embedder = FastEmbedder(
        cache_dir=cache_dir,
        local_files_only=bool(cache_dir),
    )
    kb = KnowledgeBase(args.data_dir, embedder)
    source = Path(__file__).resolve().parents[1] / "data" / "docs" / "rag_notes.md"
    document = Document(
        id="rag-notes",
        title="RAG 知识库项目说明",
        text=source.read_text(encoding="utf-8"),
        source=str(source.name),
    )
    stats = kb.ingest(document)
    print(f"ingested: {stats}")

    results = kb.retrieve(args.question, top_k=args.top_k)
    print(f"question: {args.question}")
    for rank, item in enumerate(results, start=1):
        print(
            f"{rank}. fused={item.fused_score:.4f} "
            f"vector={item.vector_score} lexical={item.lexical_score} "
            f"chunk={item.chunk.id}"
        )
        print(f"   {item.chunk.text[:100]}...")


if __name__ == "__main__":
    main()
