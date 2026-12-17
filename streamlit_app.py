from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rag_workbench.embeddings import FastEmbedder
from rag_workbench.generation import OpenAICompatibleGenerator
from rag_workbench.knowledge_base import KnowledgeBase
from rag_workbench.models import Document
from rag_workbench.service import RAGService


st.set_page_config(
    page_title="Enterprise RAG Workbench",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def get_knowledge_base() -> KnowledgeBase:
    data_dir = Path(os.getenv("RAG_DATA_DIR", str(ROOT / "data" / "runtime")))
    cache_dir = os.getenv("FASTEMBED_CACHE") or None
    embedder = FastEmbedder(
        cache_dir=cache_dir,
        local_files_only=bool(cache_dir),
    )
    return KnowledgeBase(data_dir, embedder)


def get_secret(name: str) -> str:
    try:
        value = st.secrets.get(name)
        if value:
            return str(value)
    except Exception:
        pass
    return os.getenv(name, "")


def get_service() -> RAGService:
    generator = OpenAICompatibleGenerator(
        api_key=get_secret("DEEPSEEK_API_KEY") or None,
        base_url=os.getenv(
            "LLM_BASE_URL",
            "https://api.deepseek.com/v1/chat/completions",
        ),
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
    )
    return RAGService(get_knowledge_base(), generator)


def ingest_sample(kb: KnowledgeBase) -> dict[str, int]:
    source = ROOT / "data" / "docs" / "rag_notes.md"
    document = Document(
        id="rag-notes",
        title="RAG 知识库项目说明",
        text=source.read_text(encoding="utf-8"),
        source="data/docs/rag_notes.md",
    )
    return kb.ingest(document)


def show_contexts(response) -> None:
    for index, item in enumerate(response.contexts, start=1):
        with st.expander(
            f"[{index}] {item.chunk.title}｜融合分 {item.fused_score:.4f}"
        ):
            st.caption(
                f"来源：{item.chunk.source}｜"
                f"向量分：{item.vector_score}｜BM25：{item.lexical_score}"
            )
            st.text(item.chunk.text)


kb = get_knowledge_base()

with st.sidebar:
    st.header("知识库")
    st.caption("上传 Markdown 或 TXT 文档，切分并建立持久化混合索引。")

    uploaded_files = st.file_uploader(
        "上传文档",
        type=["md", "txt"],
        accept_multiple_files=True,
    )
    if st.button("上传并入库", width="stretch"):
        if not uploaded_files:
            st.warning("请先选择文档。")
        else:
            for uploaded in uploaded_files:
                try:
                    text = uploaded.getvalue().decode("utf-8")
                except UnicodeDecodeError:
                    st.error(f"{uploaded.name} 不是有效 UTF-8 文本。")
                    continue
                stats = kb.ingest(
                    Document(
                        id=f"upload:{uploaded.name}",
                        title=uploaded.name,
                        text=text,
                        source=uploaded.name,
                    )
                )
                st.success(f"{uploaded.name} 已入库：{stats}")

    if st.button("加载示例文档", width="stretch"):
        stats = ingest_sample(kb)
        st.success(f"示例已入库：{stats}")

    st.metric("文档数", len(kb.documents))
    st.metric("切块数", len(kb.chunks))
    if kb.documents:
        st.subheader("当前文档")
        for document in kb.documents:
            st.write(f"- {document.title}")

st.title("📚 Enterprise RAG Workbench")
st.caption("混合检索 · 持久化索引 · 引用溯源 · 可评测的 RAG 工作台")

question = st.text_input(
    "问一个知识库问题",
    placeholder="例如：怎样验证 overlap 是否真的生效？",
)
top_k = st.slider("检索资料块数量", min_value=1, max_value=8, value=4)

if st.button("提问", type="primary"):
    if not question.strip():
        st.warning("请先输入问题。")
    elif not kb.chunks:
        st.warning("知识库还是空的，请先上传文档或加载示例。")
    else:
        with st.spinner("检索资料并生成答案…"):
            response = get_service().query(question, top_k=top_k)
        if response.error:
            st.error(response.error)
        if response.refused:
            st.warning("资料中没有足够信息，系统选择拒答。")
        else:
            st.success(f"检索方式：{response.retrieval_method}")
        st.subheader("答案")
        st.write(response.answer)
        if response.citations:
            st.subheader("引用来源")
            for citation in response.citations:
                st.write(
                    f"[{citation.index}] {citation.title}｜{citation.source}"
                )
                st.caption(citation.quote_excerpt)
        if response.contexts:
            st.subheader("检索到的资料块")
            show_contexts(response)
        st.caption(
            f"trace_id={response.trace_id}｜"
            f"retrieval={response.timings_ms.get('retrieval_ms', 0)} ms｜"
            f"generation={response.timings_ms.get('generation_ms', 0)} ms"
        )

with st.expander("项目说明"):
    st.write(
        "这是 Enterprise RAG Workbench 的演示页面。"
        "它使用向量检索与 BM25 进行混合召回，保存 FAISS 索引到本地，"
        "并校验答案里的 [编号] 引用。"
    )
