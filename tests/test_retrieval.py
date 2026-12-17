from pathlib import Path

from rag_workbench.embeddings import HashingEmbedder
from rag_workbench.knowledge_base import KnowledgeBase
from rag_workbench.lexical import BM25Index
from rag_workbench.models import Document
from rag_workbench.models import Chunk
from rag_workbench.retrieval import reciprocal_rank_fusion


def test_bm25_ranks_keyword_match_first():
    kb = KnowledgeBase(Path("/tmp/rag-workbench-test-bm25"), HashingEmbedder(64))
    kb.ingest(
        Document(
            id="rag",
            title="RAG 指南",
            text="RAG 是检索增强生成，会先检索资料再生成答案。",
        )
    )
    kb.ingest(
        Document(
            id="git",
            title="Git 指南",
            text="Git 使用分支管理代码，再通过 Pull Request 合并。",
        )
    )
    index = BM25Index(kb.chunks)
    hits = index.search("为什么 RAG 能缓解幻觉", top_k=2)
    assert hits
    assert hits[0][0].startswith("rag:")


def test_knowledge_base_persists_and_reloads(tmp_path):
    embedder = HashingEmbedder(64)
    kb = KnowledgeBase(tmp_path, embedder)
    stats = kb.ingest(
        Document(
            id="rag",
            title="RAG 指南",
            text="RAG 会检索资料并标注引用来源。混合检索结合向量和关键词。",
        )
    )
    assert stats == {"documents": 1, "chunks": 1}

    reloaded = KnowledgeBase(tmp_path, embedder)
    results = reloaded.retrieve("RAG 如何标注引用来源", top_k=1)
    assert len(results) == 1
    assert results[0].chunk.document_id == "rag"
    assert results[0].vector_score is not None
    assert results[0].lexical_score is not None


def test_rrf_weights_change_ranking():
    a = Chunk("a", "doc", "A", "x", "aaa", 0, 3)
    b = Chunk("b", "doc", "B", "x", "bbb", 0, 3)
    chunks = {"a": a, "b": b}
    vector_results = [("a", 0.9), ("b", 0.7)]
    lexical_results = [("b", 5.0), ("a", 2.0)]

    vector_heavy = reciprocal_rank_fusion(
        vector_results,
        lexical_results,
        chunks,
        vector_weight=2.0,
        lexical_weight=1.0,
    )
    lexical_heavy = reciprocal_rank_fusion(
        vector_results,
        lexical_results,
        chunks,
        vector_weight=1.0,
        lexical_weight=2.0,
    )
    assert vector_heavy[0].chunk.id == "a"
    assert lexical_heavy[0].chunk.id == "b"
