import math

from rag_workbench.embeddings import HashingEmbedder


def test_hashing_embedder_is_deterministic_and_normalized():
    embedder = HashingEmbedder(dimension=64)
    first = embedder.embed_texts(["向量检索", "RAG 检索"])[0]
    second = embedder.embed_texts(["向量检索"])[0]
    assert first == second
    assert len(first) == 64
    assert math.isclose(sum(value * value for value in first), 1.0, rel_tol=1e-6)
