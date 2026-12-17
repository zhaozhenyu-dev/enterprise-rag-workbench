from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .generation import Generator
from .knowledge_base import KnowledgeBase
from .models import Document
from .service import RAGService


class DocumentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=120)
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)
    source: str = Field(default="upload", max_length=300)


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=20)


def create_app(
    knowledge_base: KnowledgeBase,
    generator: Generator,
) -> FastAPI:
    app = FastAPI(
        title="Enterprise RAG Workbench",
        version="0.1.0",
        description="Hybrid RAG with persistent indexing and citation tracing.",
    )
    service = RAGService(knowledge_base, generator)
    app.state.knowledge_base = knowledge_base
    app.state.rag_service = service

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "documents": len(knowledge_base.documents),
            "chunks": len(knowledge_base.chunks),
        }

    @app.get("/documents")
    def list_documents() -> list[dict[str, Any]]:
        return [
            {
                "id": document.id,
                "title": document.title,
                "source": document.source,
                "chars": len(document.text),
            }
            for document in knowledge_base.documents
        ]

    @app.post("/documents", status_code=201)
    def ingest_document(payload: DocumentCreate) -> dict[str, Any]:
        document = Document(
            id=payload.id,
            title=payload.title,
            text=payload.text,
            source=payload.source,
        )
        stats = knowledge_base.ingest(document)
        return {"status": "ingested", **stats}

    @app.post("/query")
    def query(payload: QueryRequest) -> dict[str, Any]:
        if not knowledge_base.chunks:
            raise HTTPException(status_code=409, detail="No documents have been ingested")
        response = service.query(payload.question, top_k=payload.top_k)
        return response.to_dict()

    return app
