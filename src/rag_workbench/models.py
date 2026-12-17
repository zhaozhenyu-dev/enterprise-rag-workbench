from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    source: str = "upload"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            text=str(data["text"]),
            source=str(data.get("source", "upload")),
        )


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    title: str
    source: str
    text: str
    start_char: int
    end_char: int

    @property
    def char_count(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["char_count"] = self.char_count
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            id=str(data["id"]),
            document_id=str(data["document_id"]),
            title=str(data["title"]),
            source=str(data["source"]),
            text=str(data["text"]),
            start_char=int(data["start_char"]),
            end_char=int(data["end_char"]),
        )


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    fused_score: float
    vector_score: float | None = None
    lexical_score: float | None = None
    vector_rank: int | None = None
    lexical_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "fused_score": self.fused_score,
            "vector_score": self.vector_score,
            "lexical_score": self.lexical_score,
            "vector_rank": self.vector_rank,
            "lexical_rank": self.lexical_rank,
        }


@dataclass(frozen=True)
class Citation:
    index: int
    chunk_id: str
    document_id: str
    title: str
    source: str
    quote_excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RAGResponse:
    question: str
    answer: str
    citations: list[Citation]
    contexts: list[RetrievedChunk]
    retrieval_method: str = "hybrid_rrf"
    refused: bool = False
    error: str | None = None
    trace_id: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [item.to_dict() for item in self.citations],
            "contexts": [item.to_dict() for item in self.contexts],
            "retrieval_method": self.retrieval_method,
            "refused": self.refused,
            "error": self.error,
            "trace_id": self.trace_id,
            "timings_ms": self.timings_ms,
            "usage": self.usage,
        }
