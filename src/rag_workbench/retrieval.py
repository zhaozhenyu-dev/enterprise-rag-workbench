from __future__ import annotations

from dataclasses import dataclass

from .embeddings import Embedder
from .lexical import BM25Index
from .models import Chunk, RetrievedChunk
from .vector_store import FaissVectorStore


DEFAULT_VECTOR_WEIGHT = 0.1
DEFAULT_LEXICAL_WEIGHT = 1.0


@dataclass
class _Candidate:
    chunk: Chunk
    fused_score: float = 0.0
    vector_score: float | None = None
    lexical_score: float | None = None
    vector_rank: int | None = None
    lexical_rank: int | None = None


def reciprocal_rank_fusion(
    vector_results: list[tuple[str, float]],
    lexical_results: list[tuple[str, float]],
    chunks_by_id: dict[str, Chunk],
    *,
    rrf_k: int = 60,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
) -> list[RetrievedChunk]:
    if vector_weight < 0 or lexical_weight < 0:
        raise ValueError("RRF weights must be non-negative")
    candidates: dict[str, _Candidate] = {}

    for rank, (chunk_id, score) in enumerate(vector_results, start=1):
        chunk = chunks_by_id.get(chunk_id)
        if chunk is None:
            continue
        candidate = candidates.setdefault(chunk_id, _Candidate(chunk=chunk))
        candidate.vector_score = score
        candidate.vector_rank = rank
        candidate.fused_score += vector_weight / (rrf_k + rank)

    for rank, (chunk_id, score) in enumerate(lexical_results, start=1):
        chunk = chunks_by_id.get(chunk_id)
        if chunk is None:
            continue
        candidate = candidates.setdefault(chunk_id, _Candidate(chunk=chunk))
        candidate.lexical_score = score
        candidate.lexical_rank = rank
        candidate.fused_score += lexical_weight / (rrf_k + rank)

    ordered = sorted(
        candidates.values(),
        key=lambda item: (
            -item.fused_score,
            item.vector_rank if item.vector_rank is not None else 10**9,
            item.lexical_rank if item.lexical_rank is not None else 10**9,
            item.chunk.id,
        ),
    )
    return [
        RetrievedChunk(
            chunk=item.chunk,
            fused_score=item.fused_score,
            vector_score=item.vector_score,
            lexical_score=item.lexical_score,
            vector_rank=item.vector_rank,
            lexical_rank=item.lexical_rank,
        )
        for item in ordered
    ]


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: FaissVectorStore,
        lexical_index: BM25Index,
        *,
        vector_weight: float = DEFAULT_VECTOR_WEIGHT,
        lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.lexical_index = lexical_index
        self.vector_weight = vector_weight
        self.lexical_weight = lexical_weight
        self._chunks_by_id = {chunk.id: chunk for chunk in vector_store.chunks}

    def search(
        self,
        question: str,
        *,
        top_k: int = 5,
        vector_k: int = 12,
        lexical_k: int = 12,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        vector_results: list[tuple[str, float]] = []
        try:
            query_vector = self.embedder.embed_texts([question])[0]
            vector_results = [
                (chunk.id, score)
                for chunk, score in self.vector_store.search(
                    query_vector, top_k=vector_k
                )
            ]
        except Exception:
            vector_results = []

        lexical_results = self.lexical_index.search(question, top_k=lexical_k)
        fused = reciprocal_rank_fusion(
            vector_results,
            lexical_results,
            self._chunks_by_id,
            rrf_k=rrf_k,
            vector_weight=self.vector_weight,
            lexical_weight=self.lexical_weight,
        )
        return fused[:top_k]
