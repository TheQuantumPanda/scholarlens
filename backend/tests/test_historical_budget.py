"""Restore the V1 Q1/Q2 size-fixture check without changing its reference labels."""

import asyncio
import itertools
import json
from dataclasses import replace
from pathlib import Path

from scholarlens.core.cross_paper import (
    build_cross_paper_messages, estimate_cross_paper_tokens,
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


def test_v1_size_fixture_selection_and_explained_prompt_delta():
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    # These are the original V1 test expectations, kept separately from V2 observations.
    historical = [(2011, 1848, [0, 1, 1], 2132), (1897, 1897, [1, 1, 1], 1882)]
    # The Phase 3C.2a cross-paper instruction adds 371 UTF-8 bytes. The
    # unchanged V1 envelope estimator rounds that to 100–101 extra tokens;
    # historical labels and selected-paper counts remain untouched.
    prompt_deltas = [(100, 100, 101), (101, 101, 100)]
    # Same 16-byte model identifier framing as V1, without binding core to that model.
    model = "fixture-model-id"
    for query, (old_tokens, selected_tokens, counts, minimum_triple), (old_delta, selected_delta, triple_delta) in zip(
        fixture["queries"], historical, prompt_deltas, strict=True,
    ):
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
        estimate = lambda p: estimate_cross_paper_tokens(build_cross_paper_messages(p), model)
        # V2 omits V1's model-specific /no_think directive; exact historical
        # numeric parity is therefore impossible without changing that prompt.
        assert estimate(previous_pool) == old_tokens - 3 + old_delta
        assert estimate(pool) == selected_tokens - 3 + selected_delta
        assert [sum(row.paper_id == paper for row in pool.evidence)
                for paper in fixture["paper_ids"]] == counts
        triples = [estimate(replace(pool, evidence=tuple(combo)))
                   for combo in itertools.product(*(paper.results for paper in pool.papers))]
        assert min(triples) == minimum_triple - 3 + triple_delta
        assert estimate(pool) <= 2000
