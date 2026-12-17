from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .chunking import chunk_document
from .embeddings import Embedder
from .lexical import BM25Index
from .models import Chunk, Document, RetrievedChunk
from .retrieval import HybridRetriever
from .vector_store import FaissVectorStore


class KnowledgeBase:
    """Document store plus persistent dense index and in-memory BM25 index."""

    def __init__(
        self,
        data_dir: str | Path,
        embedder: Embedder,
        *,
        chunk_size: int = 300,
        overlap: int = 60,
    ):
        self.data_dir = Path(data_dir)
        self.documents_dir = self.data_dir / "documents"
        self.index_dir = self.data_dir / "index"
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._documents: dict[str, Document] = {}
        self._chunks: list[Chunk] = []
        self._vector_store: FaissVectorStore | None = None
        self._lexical_index = BM25Index([])
        self._retriever: HybridRetriever | None = None
        self._load_documents()
        self._load_index()

    @staticmethod
    def _filename(document_id: str) -> str:
        digest = hashlib.sha1(document_id.encode("utf-8")).hexdigest()[:16]
        return f"{digest}.json"

    def _load_documents(self) -> None:
        self._documents = {}
        for path in sorted(self.documents_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                document = Document.from_dict(data)
            except Exception:
                continue
            self._documents[document.id] = document

    def _load_index(self) -> None:
        metadata_path = self.index_dir / "metadata.json"
        if not metadata_path.exists():
            return
        try:
            store = FaissVectorStore.load(self.index_dir)
        except Exception:
            return
        self._chunks = list(store.chunks)
        self._vector_store = store
        self._lexical_index = BM25Index(self._chunks)
        self._retriever = HybridRetriever(
            self.embedder,
            self._vector_store,
            self._lexical_index,
        )

    @property
    def documents(self) -> list[Document]:
        return [self._documents[key] for key in sorted(self._documents)]

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def ingest(self, document: Document) -> dict[str, int]:
        target = self.documents_dir / self._filename(document.id)
        target.write_text(
            json.dumps(document.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._documents[document.id] = document
        return self.rebuild_index()

    def rebuild_index(self) -> dict[str, int]:
        chunks: list[Chunk] = []
        for document in self.documents:
            chunks.extend(
                chunk_document(
                    document,
                    chunk_size=self.chunk_size,
                    overlap=self.overlap,
                )
            )
        self._chunks = chunks

        store = FaissVectorStore(dimension=self.embedder.dimension)
        if chunks:
            vectors = self.embedder.embed_texts([chunk.text for chunk in chunks])
            store.add(chunks, vectors)
        store.save(self.index_dir)
        self._vector_store = store
        self._lexical_index = BM25Index(chunks)
        self._retriever = HybridRetriever(
            self.embedder,
            store,
            self._lexical_index,
        )
        return {
            "documents": len(self._documents),
            "chunks": len(chunks),
        }

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        vector_weight: float | None = None,
        lexical_weight: float | None = None,
    ) -> list[RetrievedChunk]:
        if self._retriever is None:
            return []
        if vector_weight is not None or lexical_weight is not None:
            retriever = HybridRetriever(
                self.embedder,
                self._vector_store,
                self._lexical_index,
                vector_weight=self._retriever.vector_weight
                if vector_weight is None
                else vector_weight,
                lexical_weight=self._retriever.lexical_weight
                if lexical_weight is None
                else lexical_weight,
            )
            return retriever.search(query, top_k=top_k)
        return self._retriever.search(query, top_k=top_k)
