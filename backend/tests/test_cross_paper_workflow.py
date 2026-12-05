"""Offline end-to-end core checks with deterministic, non-network fakes."""

import asyncio
import json

import pytest

from scholarlens.core.cross_paper import (
    CrossPaperConfig, INSUFFICIENT_COMPARISON, generate_cross_paper_answer,
    retrieve_cross_paper_evidence, validate_cross_paper_response,
)
from scholarlens.core.evidence_view import prepare_cross_paper_claims, prepare_synthesis_claims
from scholarlens.core.generation import GenerationError
from scholarlens.core.models import RetrievalResult
from scholarlens.core.synthesis import Classification, synthesize
from scholarlens.core.verification import VerificationError, VerificationStatus


def hit(paper, rank=1, text=None, distance=0.1):
    return RetrievalResult(rank, paper, f"{paper}.pdf", rank + 1,
                           f"{paper}:chunk-{rank}", text or f"Passage {paper} {rank}.", distance)


class FakeEmbedder:
    model_id = "fake-embeddings"

    def __init__(self):
        self.calls = []

    async def embed_query(self, text):
        self.calls.append(text)
        return [0.0, 1.0]


class FakeRetriever:
    embedding_model_id = "fake-embeddings"

    def __init__(self, records):
        self.records = records
        self.calls = []

    async def query_paper(self, workspace_id, paper_id, query_text, top_k=5,
                          *, query_embedding=None):
        self.calls.append((workspace_id, paper_id, query_text, top_k, tuple(query_embedding)))
        return self.records.get(paper_id, [])


class FakeLLM:
    provider_id = "fake"
    model_id = "fake-model"

    def __init__(self):
        self.calls = []
        self.verification_statuses = ("SUPPORTED", "SUPPORTED")
        self.verifier_failure = False
        self.invalid_cross = False
        self.abstain = False
        self.synthesis_class = "CONSENSUS"
        self.contexts = []
        self.provider_error = False

    async def generate(self, messages, *, response_schema=None):
        properties = response_schema["properties"]
        self.calls.append((messages, response_schema))
        if self.provider_error:
            raise RuntimeError("PRIVATE PROVIDER TOKEN")
        if "aspects" in properties:
            if self.invalid_cross:
                return '{"aspects":[{"aspect":"Methods","sides":[{"paper_id":"P1","claim":"A claim","evidence":[{"evidence_id":"E2","anchor":null}]},{"paper_id":"P2","claim":"B claim","evidence":[{"evidence_id":"E1","anchor":null}]}]}]}'
            if self.abstain:
                return '{"aspects":[]}'
            return json.dumps({"aspects": [{"aspect": "Methods", "sides": [
                {"paper_id": "P1", "claim": "Passage a 1.", "evidence": [{"evidence_id": "E1", "anchor": None}]},
                {"paper_id": "P2", "claim": "Passage b 1.", "evidence": [{"evidence_id": "E2", "anchor": None}]},
            ]}]})
        if "results" in properties:
            if self.verifier_failure:
                return '{"results":[]}'
            payload = json.loads(messages[1]["content"].split("VERIFY (untrusted JSON): ", 1)[1])
            keys = [claim["claim_key"] for paper in payload["papers"] for claim in paper["claims"]]
            return json.dumps({"results": [
                {"claim_key": key, "status": self.verification_statuses[index], "reason": "Reviewed"}
                for index, key in enumerate(keys)
            ]})
        if "findings" in properties:
            return json.dumps({"findings": [{
                "aspect": "Methods", "classification": self.synthesis_class,
                "context_differences": self.contexts,
                "sides": [
                    {"paper_id": "P1", "claim": "Passage a 1.",
                     "evidence": [{"evidence_id": "E1", "anchor": None}]},
                    {"paper_id": "P2", "claim": "Passage b 1.",
                     "evidence": [{"evidence_id": "E2", "anchor": None}]},
                ],
            }]})
        raise AssertionError("Unexpected schema")


BUDGET = CrossPaperConfig(safe_prompt_tokens=10000)


def pool_for(records=None):
    records = records or {"a": [hit("a")], "b": [hit("b")]}
    embedder, retriever = FakeEmbedder(), FakeRetriever(records)

    async def make():
        return await retrieve_cross_paper_evidence(
            "workspace-1", "Compare methods", ("a", "b"), retriever, embedder,
            model="fake-model", budget=BUDGET,
        )

    return asyncio.run(make()), embedder, retriever


def test_successful_answer_and_exact_provenance_resolution():
    pool, embedder, retriever = pool_for()
    client = FakeLLM()
    generated = asyncio.run(generate_cross_paper_answer(pool, client, budget=BUDGET))
    views = prepare_cross_paper_claims(generated, pool)
    assert embedder.calls == ["Compare methods"]
    assert retriever.calls == [
        ("workspace-1", "a", "Compare methods", 3, (0.0, 1.0)),
        ("workspace-1", "b", "Compare methods", 3, (0.0, 1.0)),
    ]
    assert len(client.calls) == 2  # one answer and one batched verification
    assert [view.status for view in views] == ["SUPPORTED", "SUPPORTED"]
    assert [(v.paper_id, v.evidence[0].result.source_filename,
             v.evidence[0].result.page_number, v.evidence[0].result.chunk_id,
             v.evidence[0].result.text) for v in views] == [
        ("a", "a.pdf", 2, "a:chunk-1", "Passage a 1."),
        ("b", "b.pdf", 2, "b:chunk-1", "Passage b 1."),
    ]
    assert generated.answer != INSUFFICIENT_COMPARISON


def test_deferred_candidate_filter_integration_preserves_objects():
    junk = hit("a", 1, "Figure 4: RAG trends")
    prose = hit("a", 2, "A useful normal passage.")
    other = hit("b", 1, "Another useful passage.")
    pool, _, _ = pool_for({"a": [junk, prose], "b": [other]})
    assert pool.papers[0].results[0] is junk
    assert pool.papers[0].filtered_candidate_count == 1
    assert (junk.text, junk.page_number, junk.chunk_id, junk.rank) == (
        "Figure 4: RAG trends", 2, "a:chunk-1", 1,
    )
    assert junk not in pool.evidence and prose in pool.evidence and other in pool.evidence
    assert prose.rank == 2


def test_insufficient_pool_and_generated_abstention_skip_provider_calls():
    pool, _, _ = pool_for({"a": [hit("a")], "b": []})
    client = FakeLLM()
    generated = asyncio.run(generate_cross_paper_answer(pool, client, budget=BUDGET))
    assert generated.answer == INSUFFICIENT_COMPARISON and client.calls == []

    full, _, _ = pool_for()
    client.abstain = True
    generated = asyncio.run(generate_cross_paper_answer(full, client, budget=BUDGET))
    assert generated.answer == INSUFFICIENT_COMPARISON
    assert len(client.calls) == 1  # generation, no verification


def test_unsupported_claim_withheld_but_inspectable():
    pool, _, _ = pool_for()
    client = FakeLLM()
    client.verification_statuses = ("UNSUPPORTED", "SUPPORTED")
    generated = asyncio.run(generate_cross_paper_answer(pool, client, budget=BUDGET))
    assert generated.answer == INSUFFICIENT_COMPARISON
    views = prepare_cross_paper_claims(generated, pool)
    assert views[0].status == "UNSUPPORTED"
    assert views[0].claim == "Passage a 1."
    assert views[0].evidence[0].result is pool.evidence[0]


def test_verifier_failure_is_fail_closed():
    pool, _, _ = pool_for()
    client = FakeLLM()
    client.verifier_failure = True
    with pytest.raises(VerificationError, match="Could not verify this answer"):
        asyncio.run(generate_cross_paper_answer(pool, client, budget=BUDGET))
    assert len(client.calls) == 2


def test_generation_errors_do_not_expose_adapter_details():
    pool, _, _ = pool_for()
    client = FakeLLM()
    client.provider_error = True
    with pytest.raises(GenerationError, match="Could not generate the cross-paper answer") as caught:
        asyncio.run(generate_cross_paper_answer(pool, client, budget=BUDGET))
    assert "PRIVATE" not in str(caught.value)
    with pytest.raises(GenerationError, match="Could not generate the consensus finding") as caught:
        asyncio.run(synthesize(pool, client, budget=BUDGET))
    assert "PRIVATE" not in str(caught.value)


def test_consensus_and_contextual_disagreement_with_source_resolution():
    pool, _, _ = pool_for()
    client = FakeLLM()
    result = asyncio.run(synthesize(pool, client, budget=BUDGET))
    assert result.findings[0].classification is Classification.CONSENSUS
    views = prepare_synthesis_claims(result.findings[0], result)
    assert views[0].evidence[0].result is pool.evidence[0]
    assert len(client.calls) == 2

    client = FakeLLM()
    client.synthesis_class = "POTENTIAL_DISAGREEMENT"
    client.contexts = ["dataset"]
    result = asyncio.run(synthesize(pool, client, budget=BUDGET))
    assert result.findings[0].classification is Classification.POTENTIAL_DISAGREEMENT
    assert "dataset" in result.findings[0].context_note
    assert "contradiction" not in result.findings[0].summary


def test_synthesis_downgrades_unverified_or_contextually_incompatible_findings():
    pool, _, _ = pool_for()
    client = FakeLLM()
    client.verification_statuses = ("UNSUPPORTED", "SUPPORTED")
    result = asyncio.run(synthesize(pool, client, budget=BUDGET))
    finding = result.findings[0]
    assert finding.classification is Classification.INSUFFICIENT_EVIDENCE
    assert finding.positions[0].claim is None
    assert finding.positions[0].status is VerificationStatus.UNSUPPORTED

    client = FakeLLM()
    client.contexts = ["dataset"]
    result = asyncio.run(synthesize(pool, client, budget=BUDGET))
    assert result.findings[0].classification is Classification.INSUFFICIENT_EVIDENCE


def test_synthesis_insufficient_pool_skips_generation():
    pool, _, _ = pool_for({"a": [hit("a")], "b": []})
    client = FakeLLM()
    result = asyncio.run(synthesize(pool, client, budget=BUDGET))
    assert result.findings[0].classification is Classification.INSUFFICIENT_EVIDENCE
    assert client.calls == []


def test_wrong_paper_reference_rejected_without_verification():
    pool, _, _ = pool_for()
    client = FakeLLM()
    client.invalid_cross = True
    with pytest.raises(GenerationError, match="structured-response validation error"):
        asyncio.run(generate_cross_paper_answer(pool, client, budget=BUDGET))
    assert len(client.calls) == 1
    with pytest.raises(GenerationError):
        validate_cross_paper_response('{"aspects":[{"aspect":"x","sides":[{"paper_id":"P9","claim":"x","evidence":[{"evidence_id":"E1","anchor":null}]},{"paper_id":"P2","claim":null,"evidence":[]}]}]}', pool)
