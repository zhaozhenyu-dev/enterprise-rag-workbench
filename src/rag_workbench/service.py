from __future__ import annotations

import time
import uuid
import re
from typing import Sequence

from .citations import build_citations
from .generation import Generator
from .models import RAGResponse


def is_refusal(answer: str) -> bool:
    """Distinguish a real refusal from an answer that discusses the refusal phrase."""
    text = (answer or "").strip()
    if not text or re.search(r"\[\d+\]", text):
        return False
    compact = re.sub(r"\s+", "", text).strip("。.!！")
    return "资料中未提及" in compact and len(compact) <= 30


class RAGService:
    def __init__(self, knowledge_base, generator: Generator):
        self.knowledge_base = knowledge_base
        self.generator = generator

    def query(self, question: str, *, top_k: int = 4) -> RAGResponse:
        question = question.strip()
        trace_id = uuid.uuid4().hex[:12]
        timings: dict[str, float] = {}

        if not question:
            return RAGResponse(
                question=question,
                answer="请先输入问题。",
                citations=[],
                contexts=[],
                refused=True,
                error="empty_question",
                trace_id=trace_id,
            )

        started = time.perf_counter()
        contexts = self.knowledge_base.retrieve(question, top_k=top_k)
        timings["retrieval_ms"] = round((time.perf_counter() - started) * 1000, 2)

        if not contexts:
            return RAGResponse(
                question=question,
                answer="资料中未提及。",
                citations=[],
                contexts=[],
                refused=True,
                trace_id=trace_id,
                timings_ms=timings,
            )

        started = time.perf_counter()
        try:
            generated = self.generator.generate(question, contexts)
        except Exception as exc:
            timings["generation_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return RAGResponse(
                question=question,
                answer="答案生成失败，请稍后重试。",
                citations=[],
                contexts=contexts,
                refused=False,
                error=str(exc),
                trace_id=trace_id,
                timings_ms=timings,
            )
        timings["generation_ms"] = round((time.perf_counter() - started) * 1000, 2)

        answer = generated.text.strip()
        citations = build_citations(answer, contexts)
        refused = is_refusal(answer)
        return RAGResponse(
            question=question,
            answer=answer,
            citations=citations,
            contexts=contexts,
            refused=refused,
            trace_id=trace_id,
            timings_ms=timings,
            usage=generated.usage,
        )
