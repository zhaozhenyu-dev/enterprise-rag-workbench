from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Protocol, Sequence


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


class FastEmbedder:
    """Local embedding model wrapper with optional explicit cache directory."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        dimension: int = 512,
    ):
        self.model_name = model_name
        self.cache_dir = str(cache_dir) if cache_dir else None
        self.local_files_only = local_files_only
        self._dimension = dimension
        self._model = None

    @property
    def dimension(self) -> int:
        return self._dimension

    def _load_model(self):
        if self._model is None:
            from fastembed import TextEmbedding

            kwargs = {
                "model_name": self.model_name,
                "local_files_only": self.local_files_only,
            }
            if self.cache_dir:
                kwargs["cache_dir"] = self.cache_dir
            self._model = TextEmbedding(**kwargs)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vector.tolist() for vector in self._load_model().embed(list(texts))]


class HashingEmbedder:
    """Deterministic lightweight embedder for tests and offline fallback."""

    def __init__(self, dimension: int = 128):
        if dimension <= 0:
            raise ValueError("dimension must be greater than 0")
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    @staticmethod
    def _features(text: str) -> list[str]:
        normalized = re.sub(r"\s+", " ", text.lower()).strip()
        features: list[str] = []
        for segment in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", normalized):
            if re.fullmatch(r"[\u4e00-\u9fff]+", segment):
                if len(segment) == 1:
                    features.append(segment)
                else:
                    features.extend(
                        segment[index : index + 2]
                        for index in range(len(segment) - 1)
                    )
            else:
                features.append(segment)
        return features

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self._dimension
            for feature in self._features(text):
                digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
                value = int.from_bytes(digest, "big")
                index = value % self._dimension
                sign = 1.0 if (value >> 1) & 1 else -1.0
                vector[index] += sign
            norm = math.sqrt(sum(item * item for item in vector))
            if norm:
                vector = [item / norm for item in vector]
            vectors.append(vector)
        return vectors
