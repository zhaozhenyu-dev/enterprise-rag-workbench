from __future__ import annotations

import hashlib
import re

from .models import Chunk, Document


_SENTENCE_ENDINGS = set("。！？!?；;\n")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _choose_boundary_end(text: str, start: int, chunk_size: int) -> int:
    hard_end = min(start + chunk_size, len(text))
    if hard_end >= len(text):
        return hard_end

    minimum_good_end = start + max(1, chunk_size // 2)
    for index in range(hard_end - 1, minimum_good_end - 1, -1):
        if text[index] in _SENTENCE_ENDINGS:
            return index + 1
    return hard_end


def _choose_next_start(text: str, end: int, overlap: int) -> int:
    """Start overlap at a natural boundary when one exists inside the window."""
    earliest = max(end - overlap, 0)
    if overlap == 0:
        return end
    for index in range(earliest, end):
        if text[index] in _SENTENCE_ENDINGS or text[index].isspace():
            candidate = index + 1
            if candidate < end:
                return candidate
    for index in range(earliest - 1, -1, -1):
        if text[index] in _SENTENCE_ENDINGS or text[index].isspace():
            return index + 1
    return earliest


def chunk_text(
    text: str,
    *,
    chunk_size: int = 300,
    overlap: int = 60,
) -> list[tuple[str, int, int]]:
    """Split text near sentence boundaries while retaining real overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    normalized = normalize_text(text)
    if not normalized:
        return []

    chunks: list[tuple[str, int, int]] = []
    start = 0
    length = len(normalized)

    while start < length:
        end = _choose_boundary_end(normalized, start, chunk_size)
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append((chunk, start, end))
        if end >= length:
            break
        next_start = max(_choose_next_start(text, end, overlap), start + 1)
        if next_start >= length:
            break
        start = next_start

    return chunks


def actual_overlap(left: str, right: str) -> int:
    """Return the longest shared suffix-prefix length between two chunks."""
    max_len = min(len(left), len(right))
    for size in range(max_len, 0, -1):
        if left[-size:] == right[:size]:
            return size
    return 0


def chunk_document(
    document: Document,
    *,
    chunk_size: int = 300,
    overlap: int = 60,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for start, (text, start_char, end_char) in enumerate(
        chunk_text(document.text, chunk_size=chunk_size, overlap=overlap)
    ):
        digest = hashlib.sha1(
            f"{document.id}:{start_char}:{end_char}:{text}".encode("utf-8")
        ).hexdigest()[:12]
        chunks.append(
            Chunk(
                id=f"{document.id}:{start}:{digest}",
                document_id=document.id,
                title=document.title,
                source=document.source,
                text=text,
                start_char=start_char,
                end_char=end_char,
            )
        )
    return chunks
