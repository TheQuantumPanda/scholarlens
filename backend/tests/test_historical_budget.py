"""Keep cross-paper selection within the current scoped-schema payload budget."""

import asyncio
import itertools
import json
from dataclasses import replace
from pathlib import Path

from scholarlens.core.cross_paper import (
    build_cross_paper_messages, cross_paper_response_schema, estimate_cross_paper_tokens,
    retrieve_cross_paper_evidence,
)
from scholarlens.core.models import RetrievalResult


FIXTURE = Path(__file__).resolve().parents[2] / "evaluation/fixtures/cross_paper_rag_sizes.json"


class EmbedderFake:
    model_id = "fixture-embedding"

    async def embed_query(self, text):
        return [1.0]


class RetrieverFake:
    embedding_model_id = "fixture-embedding"

    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    async def query_paper(self, workspace_id, paper_id, question, top_k=3, *, query_embedding=None):
        self.calls.append((workspace_id, paper_id, top_k, query_embedding))
        return [row for row in self.rows if row.paper_id == paper_id]


def test_v1_size_fixture_selection_and_scoped_schema_budget():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    model = "fixture-model-id"
    # Exact current-contract measurements for this frozen size fixture. The
    # prompt-local paper/evidence enums are included in all scoped totals.
    expected = (
        (2220, 1960, (0, 1, 1), 2342),
        (2107, 1959, (2, 1, 0), 2092),
    )
    for query, (previous_tokens, selected_tokens, selected_counts, minimum_triple) in zip(
            fixture["queries"], expected, strict=True):
        rows = []
        for candidate in query["candidates"]:
            data = dict(candidate)
            data["text"] = "x" * data.pop("serialized_text_bytes")
            rows.append(RetrievalResult(**data))
        retriever = RetrieverFake(rows)
        pool = asyncio.run(retrieve_cross_paper_evidence(
            "fixture-workspace", query["question"], fixture["paper_ids"],
            retriever, EmbedderFake(), model=model,
        ))
        assert [call[1] for call in retriever.calls] == fixture["paper_ids"]
        assert all(call[0] == "fixture-workspace" and call[2:] == (3, [1.0])
                   for call in retriever.calls)
        previous_pool = replace(pool, evidence=tuple(
            next(row for row in rows if row.chunk_id == chunk_id)
            for chunk_id in query["previous_chunks"]
        ))
        estimate = lambda p: estimate_cross_paper_tokens(build_cross_paper_messages(p), model,
            response_schema=cross_paper_response_schema(p))
        unscoped_estimate = lambda p: estimate_cross_paper_tokens(build_cross_paper_messages(p), model)
        assert estimate(previous_pool) == previous_tokens
        assert estimate(pool) == selected_tokens
        assert [sum(row.paper_id == paper for row in pool.evidence)
                for paper in fixture["paper_ids"]] == list(selected_counts)
        assert estimate(pool) >= unscoped_estimate(pool)
        assert len(pool.evidence) <= 6
        assert len({row.paper_id for row in pool.evidence}) >= 2
        assert all(row in rows for row in pool.evidence)
        triples = [estimate(replace(pool, evidence=tuple(combo)))
                   for combo in itertools.product(*(paper.results for paper in pool.papers))]
        assert min(triples) == minimum_triple
        assert estimate(pool) <= 2000
