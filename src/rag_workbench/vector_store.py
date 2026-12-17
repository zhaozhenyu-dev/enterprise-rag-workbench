from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np

from .models import Chunk


class FaissVectorStore:
    """Small persistent cosine index backed by FAISS and JSON metadata."""

    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("dimension must be greater than 0")
        self.dimension = dimension
        self._index = faiss.IndexFlatIP(dimension)
        self.chunks: list[Chunk] = []
        self._positions: dict[str, int] = {}

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self.dimension:
            raise ValueError(
                f"expected vectors with dimension {self.dimension}, got {matrix.shape}"
            )
        faiss.normalize_L2(matrix)
        self._index.add(matrix)
        for chunk in chunks:
            self._positions[chunk.id] = len(self.chunks)
            self.chunks.append(chunk)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
    ) -> list[tuple[Chunk, float]]:
        if not self.chunks or top_k <= 0:
            return []
        query = np.asarray([query_vector], dtype=np.float32)
        if query.shape[1] != self.dimension:
            raise ValueError(
                f"expected query dimension {self.dimension}, got {query.shape}"
            )
        faiss.normalize_L2(query)
        scores, indices = self._index.search(query, min(top_k, len(self.chunks)))
        results: list[tuple[Chunk, float]] = []
        for score, index in zip(scores[0], indices[0]):
            if index >= 0:
                results.append((self.chunks[int(index)], float(score)))
        return results

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        metadata = {
            "dimension": self.dimension,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        (path / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> "FaissVectorStore":
        path = Path(directory)
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        store = cls(dimension=int(metadata["dimension"]))
        store.chunks = [
            Chunk.from_dict(item) for item in metadata.get("chunks", [])
        ]
        store._positions = {chunk.id: index for index, chunk in enumerate(store.chunks)}
        store._index = faiss.read_index(str(path / "index.faiss"))
        return store
