from rag_workbench.evaluation import EvalCase, citation_validity, evaluate_retrieval, score_case
from rag_workbench.models import Chunk, RetrievedChunk


def make_hit(chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            id=chunk_id,
            document_id="d1",
            title="doc",
            source="test",
            text="text",
            start_char=0,
            end_char=4,
        ),
        fused_score=1.0,
    )


def test_score_case_computes_hit_recall_and_mrr():
    score = score_case(["x", "rag:a", "rag:b"], ["rag:a", "rag:b"])
    assert score == {"hit": 1.0, "recall": 1.0, "reciprocal_rank": 0.5}

    miss = score_case(["x", "y"], ["rag:a"])
    assert miss == {"hit": 0.0, "recall": 0.0, "reciprocal_rank": 0.0}


def test_evaluate_retrieval_aggregates_cases():
    cases = [
        EvalCase("q1", "第一题", frozenset({"rag:a"})),
        EvalCase("q2", "第二题", frozenset({"rag:b"})),
    ]
    responses = {
        "第一题": [make_hit("rag:a"), make_hit("x")],
        "第二题": [make_hit("x"), make_hit("rag:b")],
    }
    result = evaluate_retrieval(
        cases,
        lambda question, top_k: responses[question][:top_k],
        top_k=2,
    )
    assert result["aggregate"] == {
        "count": 2,
        "hit_rate": 1.0,
        "recall": 1.0,
        "mrr": 0.75,
    }


def test_citation_validity_detects_invalid_index():
    assert citation_validity("RAG 有依据[1][2]", 2) == {
        "cited": 2,
        "valid": 2,
        "invalid": 0,
        "validity": 1.0,
    }
    assert citation_validity("错误引用[1][9]", 2)["invalid"] == 1
