from rag_workbench.generation import GenerationResult
from rag_workbench.citations import build_citations
from rag_workbench.models import Document
from rag_workbench.service import RAGService, is_refusal
from rag_workbench.embeddings import HashingEmbedder
from rag_workbench.knowledge_base import KnowledgeBase


class FakeGenerator:
    def __init__(self, text):
        self.text = text

    def generate(self, question, contexts):
        return GenerationResult(text=self.text, usage={"prompt_tokens": 10})


def test_service_returns_citations(tmp_path):
    kb = KnowledgeBase(tmp_path, HashingEmbedder(64))
    kb.ingest(
        Document(
            id="rag",
            title="RAG 指南",
            text="RAG 会先检索资料再生成答案，并标注引用来源。",
        )
    )
    service = RAGService(kb, FakeGenerator("RAG 先检索资料再回答。[1]"))
    response = service.query("RAG 怎么回答")
    assert response.answer.endswith("[1]")
    assert response.refused is False
    assert len(response.citations) == 1
    assert response.citations[0].document_id == "rag"


def test_service_refuses_when_no_index(tmp_path):
    kb = KnowledgeBase(tmp_path, HashingEmbedder(64))
    service = RAGService(kb, FakeGenerator("不应被调用"))
    response = service.query("知识库里没有任何内容时怎么办")
    assert response.refused is True
    assert response.answer == "资料中未提及。"
    assert response.contexts == []


def test_citation_excerpt_removes_markdown_heading_markers(tmp_path):
    kb = KnowledgeBase(tmp_path, HashingEmbedder(64))
    kb.ingest(
        Document(
            id="md",
            title="Markdown 文档",
            text="# 一级标题\n\n## 二级标题\n\n正文内容。",
        )
    )
    contexts = kb.retrieve("正文内容", top_k=1)
    citations = build_citations("答案。[1]", contexts)
    assert citations
    assert citations[0].quote_excerpt.startswith("一级标题 二级标题 正文内容")
    assert "#" not in citations[0].quote_excerpt


def test_refusal_detector_does_not_misclassify_answer_about_phrase():
    assert is_refusal("资料中未提及。") is True
    assert is_refusal(
        "资料没有答案时，系统应回答“资料中未提及”，而不是使用模型常识补写 [2]。"
    ) is False


def test_generator_context_contains_clear_markers(tmp_path):
    from rag_workbench.generation import build_context, build_messages

    class FakeGenerator:
        def generate(self, question, contexts):
            context = build_context(contexts)
            assert question == "文档里有什么"
            assert "<<<资料 [1]" in context
            assert "<<<资料 [1] 结束>>>" in context
            messages = build_messages(question, contexts)
            assert messages[0]["role"] == "system"
            assert "只要资料中包含答案" in messages[0]["content"]
            assert question in messages[1]["content"]
            return GenerationResult("回答。[1]")

    kb = KnowledgeBase(tmp_path, HashingEmbedder(64))
    kb.ingest(
        Document(
            id="doc",
            title="测试文档",
            text="文档中必须包含答案。",
        )
    )
    service = RAGService(kb, FakeGenerator())
    response = service.query("文档里有什么")
    assert response.answer == "回答。[1]"
