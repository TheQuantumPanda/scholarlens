"""V1 selection regressions adapted to the async scoped retrieval port."""

import asyncio
from dataclasses import replace
from unittest.mock import patch

import pytest

from scholarlens.core.cross_paper import (
    CrossPaperConfig, CrossPaperPool, PaperCandidates, build_cross_paper_messages,
    cross_paper_response_schema, estimate_cross_paper_tokens, retrieve_cross_paper_evidence,
)
from scholarlens.core.generation import GenerationError, assign_evidence_ids
from test_cross_paper_workflow import FakeEmbedder, FakeRetriever, hit


def select(records, papers=("a", "b"), budget=None, question="Compare methods"):
    retriever, embedder = FakeRetriever(records), FakeEmbedder()
    pool = asyncio.run(retrieve_cross_paper_evidence(
        "workspace", question, papers, retriever, embedder, model="test",
        budget=budget or CrossPaperConfig(safe_prompt_tokens=10000),
    ))
    return pool, retriever, embedder


def three_each():
    return {paper: [replace(hit(paper, rank, distance=rank / 10),
                            chunk_id=f"chunk-{rank}") for rank in range(1, 4)]
            for paper in "abc"}


def test_top_three_selected_scope_order_and_stable_ids():
    pool, retriever, embedder = select(three_each(), ("c", "a"))
    assert pool.selected_paper_ids == ("c", "a")
    assert [(call[0], call[1], call[3]) for call in retriever.calls] == [
        ("workspace", "c", 3), ("workspace", "a", 3),
    ]
    assert embedder.calls == ["Compare methods"]
    assert [r.paper_id for r in pool.evidence] == ["c"] * 3 + ["a"] * 3
    ids = assign_evidence_ids(pool.evidence)
    assert list(ids) == [f"E{i}" for i in range(1, 7)]
    assert ids["E1"].chunk_id == ids["E4"].chunk_id
    assert ids["E1"].paper_id != ids["E4"].paper_id


def test_overreturned_candidates_are_capped_and_duplicate_retains_original():
    records = three_each()
    original = hit("a")
    records["a"] = [hit("a", rank) for rank in range(6, 0, -1)]
    pool, _, _ = select(records)
    assert [r.rank for r in pool.papers[0].results] == [1, 2, 3]
    records["a"] = [original, original, hit("a", 2)]
    pool, _, _ = select(records)
    assert pool.evidence.count(original) == 1
    assert pool.evidence[0] is original


def test_bounded_selection_balances_papers_and_does_not_threshold_distance():
    records = three_each()
    records["a"] = [hit("a", rank, distance=0.001 * rank) for rank in range(1, 4)]
    records["b"] = [hit("b", rank, distance=0.9 + rank / 100) for rank in range(1, 4)]
    pool, _, _ = select(records, budget=CrossPaperConfig(4, 10000))
    assert [(r.paper_id, r.rank) for r in pool.evidence] == [
        ("a", 1), ("a", 2), ("b", 1), ("b", 2),
    ]
    pool, _, _ = select({"a": [hit("a", distance=1.8)],
                         "b": [hit("b", distance=1.9)]})
    assert len(pool.evidence) == 2

    records = three_each()
    records["c"] = [hit("c", rank, distance=0.8) for rank in range(1, 4)]
    pool, _, _ = select(records, ("c", "b", "a"), CrossPaperConfig(2, 10000))
    assert [result.paper_id for result in pool.evidence] == ["b", "a"]


def test_equal_distance_ties_use_selected_paper_order():
    pool, _, _ = select(three_each(), ("c", "b", "a"), CrossPaperConfig(2, 10000))
    assert [result.paper_id for result in pool.evidence] == ["c", "b"]


def test_large_chunk_skipped_intact_and_pair_fallback_prevents_starvation():
    records = three_each()
    records["a"][0] = hit("a", text="long passage " * 10000)
    pool, _, _ = select(records)
    assert records["a"][0] not in pool.evidence
    assert records["a"][1] in pool.evidence
    assert records["b"][0] in pool.evidence
    assert all(any(result is original for original in records[result.paper_id])
               for result in pool.evidence)

    records = {"a": [hit("a", text="Large passage. " * 100, distance=0.01)],
               "b": [hit("b", distance=0.2)], "c": [hit("c", distance=0.3)]}
    papers = tuple(PaperCandidates(p, tuple(records[p])) for p in "abc")
    singleton = CrossPaperPool("Compare methods", papers, tuple(records["a"]))
    limit = estimate_cross_paper_tokens(build_cross_paper_messages(singleton), "test",
        response_schema=cross_paper_response_schema(singleton))
    pool, _, _ = select(records, tuple("abc"), CrossPaperConfig(6, limit))
    assert {r.paper_id for r in pool.evidence} == {"b", "c"}
    assert estimate_cross_paper_tokens(build_cross_paper_messages(pool), "test",
        response_schema=cross_paper_response_schema(pool)) <= limit


def test_final_ids_and_budget_use_unmodified_source_passages():
    records = three_each()
    wide, _, _ = select(records)
    target = replace(wide, evidence=(wide.evidence[0], wide.evidence[3]))
    limit = estimate_cross_paper_tokens(build_cross_paper_messages(target), "test",
        response_schema=cross_paper_response_schema(target))
    pool, _, _ = select(records, budget=CrossPaperConfig(6, limit))
    assert pool.evidence == target.evidence
    assert all(result in records[result.paper_id] for result in pool.evidence)


def test_oversized_question_rejected_before_retrieval_or_embedding():
    retriever, embedder = FakeRetriever(three_each()), FakeEmbedder()
    with pytest.raises(GenerationError, match="question and instructions"):
        asyncio.run(retrieve_cross_paper_evidence(
            "workspace", "long " * 10000, ("a", "b"), retriever, embedder, model="test",
        ))
    assert retriever.calls == [] and embedder.calls == []


def test_foreign_or_nonfinite_results_fail_only_their_paper():
    records = three_each()
    records["b"] = [hit("foreign")]
    records["a"] = [hit("a", distance=float("nan"))]
    pool, _, _ = select(records, tuple("abc"))
    assert [paper.retrieval_failed for paper in pool.papers] == [True, True, False]
    assert {r.paper_id for r in pool.evidence} == {"c"}


def test_selected_paper_question_and_budget_validation_before_retrieval():
    for selected in ((), ("a",), ("a", "a"), ("a", ""), tuple("abcdef")):
        retriever, embedder = FakeRetriever(three_each()), FakeEmbedder()
        with pytest.raises(ValueError):
            asyncio.run(retrieve_cross_paper_evidence(
                "workspace", "Compare", selected, retriever, embedder, model="test",
            ))
        assert retriever.calls == [] and embedder.calls == []
    with pytest.raises(ValueError):
        select(three_each(), question="  ")
    for kwargs in ({"safe_prompt_tokens": 0}, {"max_evidence_chunks": 0}):
        with pytest.raises(ValueError):
            CrossPaperConfig(**kwargs)
    with patch.dict("os.environ", {"SCHOLARLENS_CROSS_PAPER_MAX_EVIDENCE": "4",
                                "SCHOLARLENS_CROSS_PAPER_PROMPT_BUDGET": "1500"}):
        assert CrossPaperConfig.from_env() == CrossPaperConfig(4, 1500)


def test_all_oversized_chunks_yield_empty_pool():
    pool, _, _ = select({"a": [hit("a", text="large " * 10000)],
                         "b": [hit("b", text="large " * 10000)]})
    assert pool.evidence == ()


def test_one_backend_failure_keeps_other_papers_without_secret_details():
    class FailingRetriever(FakeRetriever):
        async def query_paper(self, workspace_id, paper_id, query_text, top_k=5,
                              *, query_embedding=None):
            if paper_id == "b":
                raise RuntimeError("PRIVATE TOKEN AND PROMPT")
            return await super().query_paper(
                workspace_id, paper_id, query_text, top_k,
                query_embedding=query_embedding,
            )

    retriever, embedder = FailingRetriever(three_each()), FakeEmbedder()
    pool = asyncio.run(retrieve_cross_paper_evidence(
        "workspace", "Compare methods", ("a", "b", "c"), retriever, embedder,
        model="test", budget=CrossPaperConfig(safe_prompt_tokens=10000),
    ))
    assert pool.papers[1].retrieval_failed
    assert {result.paper_id for result in pool.evidence} == {"a", "c"}
    assert "PRIVATE" not in str(pool)
