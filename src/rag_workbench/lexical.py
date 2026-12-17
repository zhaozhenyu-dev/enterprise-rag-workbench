from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

from .models import Chunk


def tokenize(text: str) -> list[str]:
    """Tokenize English words and Chinese character bigrams."""
    normalized = text.lower()
    tokens: list[str] = []
    for segment in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", normalized):
        if re.fullmatch(r"[\u4e00-\u9fff]+", segment):
            if len(segment) == 1:
                tokens.append(segment)
            else:
                tokens.extend(
                    segment[index : index + 2]
                    for index in range(len(segment) - 1)
                )
        else:
            tokens.append(segment)
    return tokens


class BM25Index:
    def __init__(
        self,
        chunks: Iterable[Chunk] = (),
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self._chunks: dict[str, Chunk] = {}
        self._tokens: dict[str, list[str]] = {}
        self._frequencies: dict[str, Counter[str]] = {}
        self._doc_frequency: Counter[str] = Counter()
        self._average_length = 0.0
        self._chunk_ids: list[str] = []
        for chunk in chunks:
            self.add(chunk)
        self._finalize()

    def add(self, chunk: Chunk) -> None:
        if chunk.id in self._chunks:
            return
        tokens = tokenize(chunk.text)
        self._chunks[chunk.id] = chunk
        self._chunk_ids.append(chunk.id)
        self._tokens[chunk.id] = tokens
        frequency = Counter(tokens)
        self._frequencies[chunk.id] = frequency
        for token in frequency:
            self._doc_frequency[token] += 1

    def _finalize(self) -> None:
        if self._chunk_ids:
            self._average_length = sum(
                len(self._tokens[chunk_id]) for chunk_id in self._chunk_ids
            ) / len(self._chunk_ids)
        else:
            self._average_length = 0.0

    def search(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        query_tokens = tokenize(query)
        if not query_tokens or not self._chunk_ids or top_k <= 0:
            return []

        total_docs = len(self._chunk_ids)
        scored: list[tuple[str, float]] = []
        for chunk_id in self._chunk_ids:
            frequencies = self._frequencies[chunk_id]
            doc_length = len(self._tokens[chunk_id])
            score = 0.0
            for token in query_tokens:
                tf = frequencies.get(token, 0)
                if tf == 0:
                    continue
                df = self._doc_frequency[token]
                idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
                denominator = tf + self.k1 * (
                    1 - self.b + self.b * doc_length / max(self._average_length, 1.0)
                )
                score += idf * (tf * (self.k1 + 1) / denominator)
            if score > 0:
                scored.append((chunk_id, score))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
