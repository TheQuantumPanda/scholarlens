"""Concrete Jina adapter with mocked HTTP; retriever and LLM remain fakes."""

import asyncio
import json

import httpx
import pytest

from scholarlens.adapters.jina import JinaEmbedder, JinaEmbeddingConfig
from scholarlens.core.analysis import AnalysisConfig, AnalysisError, FIELD_DEFINITIONS, analyze_paper
from scholarlens.core.comparison import analyze_papers_with_providers, build_comparison_matrix
from test_analysis_workflow import FakeLLM, FakeRetriever


@pytest.mark.parametrize("model,dimensions,other_dimensions", [
    ("jina-embeddings-v3", 2, 3),
    ("jina-embeddings-v5-text-small", 512, 256),
])
def test_jina_query_batch_reused_across_two_papers_without_changing_analysis(model, dimensions, other_dimensions):
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        data = [{"index": index, "embedding": [float(index + 1), 1.0] + [0.0] * (dimensions - 2)}
                for index in range(len(body["input"]))]
        return httpx.Response(200, json={"model": body["model"], "data": list(reversed(data))})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            embedder = JinaEmbedder(JinaEmbeddingConfig(api_key="fixture-key", model=model, dimensions=dimensions), client=http)
            retriever, llm = FakeRetriever(), FakeLLM()
            retriever.embedding_model_id = embedder.model_id
            signatures = {paper: ((f"{paper}.pdf", "fixture-hash"), 250, 30)
                          for paper in ("paper-a", "paper-b")}
            result = await analyze_papers_with_providers(
                "workspace-a", ("paper-a", "paper-b"), signatures, {},
                retriever, embedder, llm, analysis_config=AnalysisConfig(),
            )
            assert result.analyzed_paper_ids == ("paper-a", "paper-b")
            assert len(retriever.calls) == 22 and len(llm.calls) == 6
            assert all(call[0] == "workspace-a" for call in retriever.calls)
            assert [call[4] for call in retriever.calls[:11]] == [
                (float(index + 1), 1.0, *([0.0] * (dimensions - 2))) for index in range(11)
            ]
            assert [call[4] for call in retriever.calls[11:]] == [
                (float(index + 1), 1.0, *([0.0] * (dimensions - 2))) for index in range(11)
            ]
            assert result.analyses[0].research_problem.evidence[0].result.text == "Original passage 1 for paper-a."
            matrix = build_comparison_matrix(result.analyses, {paper: f"{paper}.pdf" for paper in signatures})
            assert len(matrix.cells) == 22 and len(llm.calls) == 6

            changed_dimensions = JinaEmbedder(JinaEmbeddingConfig(api_key="fixture-key", model=model, dimensions=other_dimensions), client=http)
            with pytest.raises(AnalysisError, match="models do not match"):
                await analyze_paper("workspace-a", "paper-a", retriever, changed_dimensions, llm)
            assert len(retriever.calls) == 22 and len(llm.calls) == 6
    asyncio.run(run())
    assert len(requests) == 1
    assert requests[0]["task"] == "retrieval.query"
    assert requests[0]["input"] == [definition.query for definition in FIELD_DEFINITIONS]
