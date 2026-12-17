from __future__ import annotations

import re
from typing import Sequence

from .models import Citation, RetrievedChunk


_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


def cited_indexes(answer: str) -> list[int]:
    indexes: list[int] = []
    for match in _CITATION_PATTERN.finditer(answer):
        index = int(match.group(1))
        if index not in indexes:
            indexes.append(index)
    return indexes


def build_citations(
    answer: str,
    contexts: Sequence[RetrievedChunk],
    *,
    excerpt_limit: int = 120,
) -> list[Citation]:
    citations: list[Citation] = []
    for index in cited_indexes(answer):
        if not 1 <= index <= len(contexts):
            continue
        chunk = contexts[index - 1].chunk
        readable = re.sub(r"(?m)^\s*#{1,6}\s*", "", chunk.text)
        readable = re.sub(r"\s+", " ", readable).strip()
        excerpt = readable[:excerpt_limit]
        if len(readable) > excerpt_limit:
            excerpt += "..."
        citations.append(
            Citation(
                index=index,
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                title=chunk.title,
                source=chunk.source,
                quote_excerpt=excerpt,
            )
        )
    return citations
