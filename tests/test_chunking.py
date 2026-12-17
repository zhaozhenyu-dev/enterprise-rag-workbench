import pytest

from rag_workbench.chunking import actual_overlap, chunk_document, chunk_text
from rag_workbench.models import Document


def test_chunk_text_creates_real_overlap():
    text = (
        "第一句话讲文档切分。"
        "第二句话讲向量检索。"
        "第三句话讲引用来源。"
        "第四句话讲混合排序。"
    )
    chunks = chunk_text(text, chunk_size=20, overlap=7)
    assert len(chunks) >= 2
    assert all(len(chunk) <= 20 for chunk, _, _ in chunks)
    assert actual_overlap(chunks[0][0], chunks[1][0]) >= 1


def test_chunk_text_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0, overlap=0)


def test_chunk_document_preserves_source_metadata():
    document = Document(id="doc-1", title="RAG 指南", text="第一段。第二段。", source="guide.md")
    chunks = chunk_document(document, chunk_size=10, overlap=3)
    assert chunks
    assert all(chunk.document_id == "doc-1" for chunk in chunks)
    assert all(chunk.title == "RAG 指南" for chunk in chunks)
    assert all(chunk.source == "guide.md" for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == len(chunks)


def test_overlap_begins_on_a_natural_boundary():
    text = "第一句完整内容。第二句完整内容。第三句完整内容。第四句完整内容。"
    chunks = chunk_text(text, chunk_size=18, overlap=6)
    assert len(chunks) >= 2
    assert chunks[1][0].startswith(("第", "。", " "))
