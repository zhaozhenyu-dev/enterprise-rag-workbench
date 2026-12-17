from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import requests

from .models import RetrievedChunk


SYSTEM_PROMPT = """你是一个严谨的企业知识库助手。
你的首要任务是利用【资料】中已有信息回答问题。
只要资料中包含答案，或可以根据资料直接得出结论，就必须作答，不能误判为资料中未提及。
只有所有资料都与问题无关或资料确实缺少必要信息时，才回答：资料中未提及。
不得使用资料之外的知识编造人名、数字、时间、链接或结论。
回答必须使用 [编号] 标注所依据的资料块。
请先定位与问题最相关的原句，再用简洁中文作答。
"""


@dataclass(frozen=True)
class GenerationResult:
    text: str
    usage: dict[str, Any] = field(default_factory=dict)


class Generator(Protocol):
    def generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
    ) -> GenerationResult: ...


def build_context(contexts: Sequence[RetrievedChunk]) -> str:
    return "\n".join(
        f"<<<资料 [{index}] 标题：{item.chunk.title}>>>\n"
        f"{item.chunk.text}\n"
        f"<<<资料 [{index}] 结束>>>"
        for index, item in enumerate(contexts, start=1)
    )


def build_messages(
    question: str,
    contexts: Sequence[RetrievedChunk],
) -> list[dict[str, str]]:
    context = build_context(contexts)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"【用户问题】\n{question}\n\n"
                f"【资料】\n{context}\n\n"
                "请检查资料中是否包含回答该问题的信息。"
                "如果包含，请直接回答并标注 [编号]；"
                "只有确实不包含时才回答“资料中未提及”。\n\n"
                "【回答】"
            ),
        },
    ]


class OpenAICompatibleGenerator:
    def __init__(
        self,
        *,
        base_url: str = "https://api.deepseek.com/v1/chat/completions",
        model: str = "deepseek-chat",
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 45.0,
    ):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def generate(
        self,
        question: str,
        contexts: Sequence[RetrievedChunk],
    ) -> GenerationResult:
        key = self.api_key or os.getenv("DEEPSEEK_API_KEY", "")
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY is not configured")

        payload = {
            "model": self.model,
            "messages": build_messages(question, contexts),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        response = requests.post(
            self.base_url,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        text = data["choices"][0]["message"].get("content", "")
        return GenerationResult(text=text, usage=data.get("usage") or {})
