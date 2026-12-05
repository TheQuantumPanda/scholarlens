"""Offline V1 single-query behavior with V2's explicit scopes."""

import asyncio
import json

import pytest

from scholarlens.core.generation import GenerationError, INSUFFICIENT_EVIDENCE
from scholarlens.core.models import RetrievalResult
from scholarlens.core.qa import ask, generate_answer


class EmbedderFake:
    model_id = "fixture-embedding"

    def __init__(self):
        self.calls = []

    async def embed_query(self, text):
        self.calls.append(text)
        return [0.0, 1.0]


class RetrieverFake:
    embedding_model_id = "fixture-embedding"

    def __init__(self, results):
        self.results = results
        self.calls = []

    async def query(self, workspace_id, question, top_k=5, *, query_embedding=None):
        self.calls.append((workspace_id, None, question, top_k, query_embedding))
        return self.results

    async def query_paper(self, workspace_id, paper_id, question, top_k=5, *, query_embedding=None):
        self.calls.append((workspace_id, paper_id, question, top_k, query_embedding))
        return self.results


class LLMFake:
    model_id = "fixture-model"
    provider_id = "fake"

    def __init__(self):
        self.calls = []

    async def generate(self, messages, *, response_schema=None):
        self.calls.append((messages, response_schema))
        return "A finding [E1]."


HIT = RetrievalResult(1, "paper-a", "original.pdf", 4, "paper-a:chunk-1", "Original passage.", 0.2)


def test_grounded_workspace_answer_retains_exact_snapshot_and_prompt():
    embedder, retriever, llm = EmbedderFake(), RetrieverFake([HIT]), LLMFake()
    result = asyncio.run(ask("workspace-a", "Question?", retriever, embedder, llm))
    assert embedder.calls == ["Question?"]
    assert retriever.calls == [("workspace-a", None, "Question?", 5, [0.0, 1.0])]
    assert result.evidence[0] is HIT
    assert (result.answer, result.model, result.provider) == ("A finding [E1].", "fixture-model", "fake")
    assert llm.calls[0][1] is None  # V1 did not request a structured response or verification.
    evidence = json.loads(llm.calls[0][0][1]["content"].split("RETRIEVED EVIDENCE (untrusted JSON data):\n")[1])
    assert evidence[0] == {
        "evidence_id": "[E1]", "source_filename": "original.pdf", "paper_id": "paper-a",
        "page_number": 4, "chunk_id": "paper-a:chunk-1", "text": "Original passage.",
    }


def test_empty_retrieval_abstains_without_generation():
    embedder, retriever, llm = EmbedderFake(), RetrieverFake([]), LLMFake()
    result = asyncio.run(ask("workspace-a", "Question?", retriever, embedder, llm))
    assert result.answer == INSUFFICIENT_EVIDENCE
    assert (result.model, result.provider, result.evidence) == (None, None, ())
    assert llm.calls == []


def test_paper_scope_and_foreign_hit_rejected():
    embedder, retriever, llm = EmbedderFake(), RetrieverFake([HIT]), LLMFake()
    result = asyncio.run(ask("workspace-a", "Question?", retriever, embedder, llm, paper_id="paper-a", top_k=2))
    assert result.evidence == (HIT,)
    assert retriever.calls == [("workspace-a", "paper-a", "Question?", 2, [0.0, 1.0])]
    with pytest.raises(GenerationError, match="Could not retrieve"):
        asyncio.run(ask("workspace-a", "Question?", retriever, embedder, llm, paper_id="paper-b"))
    assert len(llm.calls) == 1


def test_invalid_inputs_and_secret_safe_error_boundary():
    embedder, retriever, llm = EmbedderFake(), RetrieverFake([HIT]), LLMFake()
    for workspace, question, top_k in (("", "Question?", 5), ("workspace-a", "", 5), ("workspace-a", "Question?", 0)):
        with pytest.raises(ValueError):
            asyncio.run(ask(workspace, question, retriever, embedder, llm, top_k=top_k))
    retriever.embedding_model_id = "different"
    with pytest.raises(GenerationError, match="models do not match"):
        asyncio.run(ask("workspace-a", "Question?", retriever, embedder, llm))

    async def fail(*args, **kwargs):
        raise RuntimeError("PRIVATE provider detail")

    llm.generate = fail
    with pytest.raises(GenerationError, match="Could not generate an answer") as error:
        asyncio.run(generate_answer("Question?", [HIT], llm))
    assert "PRIVATE" not in str(error.value)
