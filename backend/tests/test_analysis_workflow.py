"""Offline workflow checks; these fakes do not test a real provider or database."""

import asyncio
import json
from dataclasses import replace

import pytest

from scholarlens.core.analysis import (
    FIELD_DEFINITIONS, GROUP_RESEARCH_FRAMING, AnalysisCapacityError, AnalysisConfig,
    AnalysisError, analyze_paper, extract_group, extract_grouped, prepare_query_vectors,
)
from scholarlens.core.comparison import (
    analyze_papers_with_providers, build_comparison_matrix,
)
from scholarlens.core.models import AnalysisStatus, RetrievalResult


class FakeEmbedder:
    model_id = "query-model"

    def __init__(self) -> None:
        self.batch_calls: list[tuple[str, ...]] = []

    async def embed_queries(self, texts):
        self.batch_calls.append(tuple(texts))
        return [[float(index), 1.0] for index, _ in enumerate(texts)]


class FakeRetriever:
    embedding_model_id = "query-model"

    def __init__(self) -> None:
        self.calls = []
        self.empty = False
        self.foreign = False
        self.failed_paper = None

    async def query_paper(self, workspace_id, paper_id, query_text, top_k=5,
                          *, query_embedding=None):
        self.calls.append((workspace_id, paper_id, query_text, top_k, tuple(query_embedding)))
        if paper_id == self.failed_paper:
            raise RuntimeError("synthetic failure")
        if self.empty:
            return []
        index = [definition.query for definition in FIELD_DEFINITIONS].index(query_text)
        return [RetrievalResult(
            1, "foreign" if self.foreign else paper_id, f"{paper_id}.pdf", index + 1,
            f"{paper_id}:chunk-{index + 1:04d}", f"Original passage {index + 1} for {paper_id}.", 0.1,
        )]


class FakeLLM:
    provider_id = "fake-provider"
    model_id = "fake-model"

    def __init__(self) -> None:
        self.calls = []
        self.invalid = False

    async def generate(self, messages, *, response_schema=None):
        self.calls.append((messages, response_schema))
        if self.invalid:
            return '{"research_problem": {"status":"supported","value":"invented","evidence_ids":["E999"]}}'
        fields = json.loads(messages[1]["content"])["fields"]
        return json.dumps({field["name"]: {
            "status": "supported", "value": f"Supported {field['name']}", "evidence_ids": ["E1"]
        } for field in fields})


def test_batch_query_vectors_reused_across_papers_with_scope_and_field_order() -> None:
    async def run():
        embedder, retriever, client = FakeEmbedder(), FakeRetriever(), FakeLLM()
        vectors = await prepare_query_vectors(embedder)
        first = await analyze_paper("workspace-a", "paper-a", retriever, embedder, client,
                                    query_vectors=vectors)
        second = await analyze_paper("workspace-a", "paper-b", retriever, embedder, client,
                                     query_vectors=vectors)
        assert len(embedder.batch_calls) == 1
        assert embedder.batch_calls[0] == tuple(d.query for d in FIELD_DEFINITIONS)
        assert len(retriever.calls) == 22
        for index, (workspace, paper, query, top_k, vector) in enumerate(retriever.calls):
            field_index = index % 11
            assert (workspace, paper, query, top_k, vector) == (
                "workspace-a", "paper-a" if index < 11 else "paper-b",
                FIELD_DEFINITIONS[field_index].query, 5, (float(field_index), 1.0),
            )
        assert len(client.calls) == 6
        assert all(schema is not None for _, schema in client.calls)
        assert first.research_problem.evidence[0].result.paper_id == "paper-a"
        assert second.research_problem.evidence[0].result.paper_id == "paper-b"
        assert first.research_problem.evidence[0].result.text == "Original passage 1 for paper-a."
        before = len(client.calls)
        matrix = build_comparison_matrix([first, second],
                                         {"paper-a": "paper-a.pdf", "paper-b": "paper-b.pdf"})
        assert len(matrix.cells) == 22
        assert len(client.calls) == before
        return first, second

    asyncio.run(run())


def test_empty_retrieval_skips_generation_and_reports_insufficient() -> None:
    async def run():
        embedder, retriever, client = FakeEmbedder(), FakeRetriever(), FakeLLM()
        retriever.empty = True
        result = await analyze_paper("workspace", "paper", retriever, embedder, client)
        assert len(client.calls) == 0
        assert len(retriever.calls) == 11
        assert all(getattr(result, d.name).status is AnalysisStatus.INSUFFICIENT_EVIDENCE
                   for d in FIELD_DEFINITIONS)
        assert result.model is None and result.provider is None
    asyncio.run(run())


def test_invalid_response_and_foreign_paper_fail_closed() -> None:
    async def run():
        embedder, retriever, client = FakeEmbedder(), FakeRetriever(), FakeLLM()
        client.invalid = True
        with pytest.raises(AnalysisError, match="Invalid grouped analysis"):
            await analyze_paper("workspace", "paper", retriever, embedder, client)
        retriever.foreign = True
        client.calls.clear()
        with pytest.raises(AnalysisError, match="another paper"):
            await analyze_paper("workspace", "paper", retriever, embedder, client)
        assert client.calls == []
    asyncio.run(run())


def test_query_vector_count_order_model_and_shape_rejected_before_retrieval() -> None:
    async def run():
        embedder, retriever, client = FakeEmbedder(), FakeRetriever(), FakeLLM()
        vectors = await prepare_query_vectors(embedder)
        bad = (
            replace(vectors, model_id="other"),
            replace(vectors, queries=tuple(reversed(vectors.queries))),
            replace(vectors, vectors=vectors.vectors[:-1]),
            replace(vectors, vectors=(*vectors.vectors[:-1], (float("nan"), 1.0))),
        )
        for item in bad:
            with pytest.raises(AnalysisError):
                await analyze_paper("workspace", "paper", retriever, embedder, client,
                                    query_vectors=item)
        retriever.embedding_model_id = "other"
        with pytest.raises(AnalysisError, match="models do not match"):
            await analyze_paper("workspace", "paper", retriever, embedder, client,
                                query_vectors=vectors)
        assert retriever.calls == [] and client.calls == []
    asyncio.run(run())


def test_invalid_batch_count_fails_before_retrieval() -> None:
    async def run():
        embedder = FakeEmbedder()

        async def short_batch(texts):
            return [[1.0, 0.0]]

        embedder.embed_queries = short_batch
        retriever, client = FakeRetriever(), FakeLLM()
        with pytest.raises(AnalysisError, match="field-vector count"):
            await analyze_paper("workspace", "paper", retriever, embedder, client)
        assert retriever.calls == [] and client.calls == []
    asyncio.run(run())


def test_compatibility_wrapper_and_capacity_failure_before_generation() -> None:
    async def run():
        client = FakeLLM()
        short = RetrievalResult(1, "paper", "paper.pdf", 1, "chunk", "Short evidence.", 0.1)
        fields = {definition.name: [short] for definition in GROUP_RESEARCH_FRAMING.fields}
        extracted, timing = await extract_grouped(
            "paper", fields, client, analysis_config=AnalysisConfig(), preparation_started=0.0,
        )
        assert set(extracted) == {d.name for d in GROUP_RESEARCH_FRAMING.fields}
        assert len(timing.group_timings) == 1
        assert len(client.calls) == 1

        client.calls.clear()
        long = replace(short, text=" ".join(["methodology", "data", "result"] * 100))
        too_large = {definition.name: [replace(long, chunk_id=definition.name)]
                     for definition in GROUP_RESEARCH_FRAMING.fields}
        with pytest.raises(AnalysisCapacityError):
            await extract_group(
                "paper", too_large, client, GROUP_RESEARCH_FRAMING,
                analysis_config=AnalysisConfig(), preparation_started=0.0,
            )
        assert client.calls == []
    asyncio.run(run())


def test_comparison_reuses_cache_and_preserves_partial_success_and_progress() -> None:
    async def run():
        embedder, retriever, client = FakeEmbedder(), FakeRetriever(), FakeLLM()
        retriever.failed_paper = "b"
        paper_ids = ("a", "b", "c")
        signatures = {paper: ((f"{paper}.pdf", "content-hash"), 250, 30) for paper in paper_ids}
        cache = {}
        progress = []
        result = await analyze_papers_with_providers(
            "workspace", paper_ids, signatures, cache, retriever, embedder, client,
            analysis_config=AnalysisConfig(),
            on_progress=lambda i, total, paper: progress.append((i, total, paper)),
        )
        assert result.analyzed_paper_ids == ("a", "c")
        assert [failure.paper_id for failure in result.failures] == ["b"]
        assert progress == [(1, 3, "a"), (2, 3, "b"), (3, 3, "c")]
        assert len(client.calls) == 6
        assert len(embedder.batch_calls) == 1
        matrix = build_comparison_matrix(result.analyses, {"a": "a.pdf", "c": "c.pdf"})
        assert len(matrix.cells) == 22
        assert len(client.calls) == 6
        again = await analyze_papers_with_providers(
            "workspace", ("a", "c"), signatures, cache, retriever, embedder, client,
            analysis_config=AnalysisConfig(),
        )
        assert again.reused_paper_ids == ("a", "c")
        assert len(client.calls) == 6
        assert len(embedder.batch_calls) == 1
    asyncio.run(run())
