from __future__ import annotations

import os
from pathlib import Path

from .api import create_app
from .embeddings import FastEmbedder
from .generation import OpenAICompatibleGenerator
from .knowledge_base import KnowledgeBase


def build_app():
    data_dir = Path(os.getenv("RAG_DATA_DIR", "data/runtime"))
    cache_dir = os.getenv("FASTEMBED_CACHE") or None
    embedder = FastEmbedder(
        cache_dir=cache_dir,
        local_files_only=bool(cache_dir),
    )
    knowledge_base = KnowledgeBase(data_dir, embedder)
    generator = OpenAICompatibleGenerator(
        base_url=os.getenv(
            "LLM_BASE_URL",
            "https://api.deepseek.com/v1/chat/completions",
        ),
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
    )
    return create_app(knowledge_base, generator)


app = build_app()
