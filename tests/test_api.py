from fastapi.testclient import TestClient

from rag_workbench.api import create_app
from rag_workbench.embeddings import HashingEmbedder
from rag_workbench.generation import GenerationResult
from rag_workbench.knowledge_base import KnowledgeBase


class FakeGenerator:
    def generate(self, question, contexts):
        return GenerationResult(text="资料说明 RAG 会标注引用。[1]")


def test_ingest_and_query_api(tmp_path):
    kb = KnowledgeBase(tmp_path, HashingEmbedder(64))
    app = create_app(kb, FakeGenerator())
    client = TestClient(app)

    response = client.post(
        "/documents",
        json={
            "id": "rag",
            "title": "RAG 指南",
            "text": "RAG 会先检索资料再生成回答，并标注引用来源。",
            "source": "guide.md",
        },
    )
    assert response.status_code == 201
    assert response.json()["chunks"] == 1

    response = client.post("/query", json={"question": "RAG 如何标注引用", "top_k": 2})
    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"].endswith("[1]")
    assert payload["citations"][0]["document_id"] == "rag"
