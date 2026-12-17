from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .models import RetrievedChunk


@dataclass(frozen=True)
class EvalCase:
    id: str
    question: str
    relevant_chunk_ids: frozenset[str]
    should_refuse: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "EvalCase":
        return cls(
            id=str(data["id"]),
            question=str(data["question"]),
            relevant_chunk_ids=frozenset(str(item) for item in data["relevant_chunk_ids"]),
            should_refuse=bool(data.get("should_refuse", False)),
        )


def load_eval_cases(path: str | Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                cases.append(EvalCase.from_dict(json.loads(line)))
    return cases


def score_case(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
) -> dict[str, float]:
    relevant = set(relevant_ids)
    if not relevant:
        return {"hit": 0.0, "recall": 0.0, "reciprocal_rank": 0.0}
    retrieved = list(retrieved_ids)
    found = len(relevant.intersection(retrieved))
    first_relevant_rank = next(
        (index for index, chunk_id in enumerate(retrieved, start=1) if chunk_id in relevant),
        0,
    )
    return {
        "hit": 1.0 if first_relevant_rank else 0.0,
        "recall": found / len(relevant),
        "reciprocal_rank": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
    }


def evaluate_retrieval(
    cases: Sequence[EvalCase],
    retrieve: Callable[[str, int], Sequence[RetrievedChunk]],
    *,
    top_k: int = 5,
) -> dict:
    details: list[dict] = []
    for case in cases:
        results = retrieve(case.question, top_k)
        retrieved_ids = [item.chunk.id for item in results]
        scores = score_case(retrieved_ids, case.relevant_chunk_ids)
        details.append(
            {
                "id": case.id,
                "question": case.question,
                "retrieved_ids": retrieved_ids,
                "relevant_chunk_ids": sorted(case.relevant_chunk_ids),
                **scores,
            }
        )

    count = len(details)
    aggregate = {
        "count": count,
        "hit_rate": round(sum(item["hit"] for item in details) / count, 4) if count else 0.0,
        "recall": round(sum(item["recall"] for item in details) / count, 4) if count else 0.0,
        "mrr": round(
            sum(item["reciprocal_rank"] for item in details) / count, 4
        ) if count else 0.0,
    }
    return {"aggregate": aggregate, "details": details}


def citation_validity(answer: str, valid_citation_count: int) -> dict[str, int | float]:
    from .citations import cited_indexes

    indexes = cited_indexes(answer)
    invalid = [index for index in indexes if not 1 <= index <= valid_citation_count]
    return {
        "cited": len(indexes),
        "valid": len(indexes) - len(invalid),
        "invalid": len(invalid),
        "validity": round((len(indexes) - len(invalid)) / len(indexes), 4)
        if indexes
        else 0.0,
    }
