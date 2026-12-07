"""Actual core workflows through Groq HTTP mocks; no model or database calls."""

import asyncio
import json

import httpx
import pytest

from scholarlens.adapters.groq import GroqClient, GroqConfig
from scholarlens.core.analysis import (
    AnalysisConfig, AnalysisError, EXTRACTION_GROUPS, FIELD_DEFINITIONS,
    analyze_paper, get_group_response_model,
)
from scholarlens.core.cross_paper import (
    CrossPaperConfig, INSUFFICIENT_COMPARISON, generate_cross_paper_answer,
)
from scholarlens.core.evidence_view import prepare_cross_paper_claims, prepare_synthesis_claims
from scholarlens.core.generation import INSUFFICIENT_EVIDENCE
from scholarlens.core.qa import generate_answer
from scholarlens.core.synthesis import Classification, synthesize
from scholarlens.core.verification import VerificationError
from test_analysis_workflow import FakeEmbedder, FakeRetriever
from test_cross_paper_workflow import pool_for


def response(request, content):
    body = json.loads(request.content)
    return httpx.Response(200, json={"model": body["model"], "choices": [{"index": 0,
        "finish_reason": "stop", "message": {"role": "assistant", "content": content}}]})


def test_structured_paper_analysis_uses_default_strict_adaptation():
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        fields = json.loads(body["messages"][1]["content"])["fields"]
        content = json.dumps({field["name"]: {
            "status": "supported", "value": f"Supported {field['name']}", "evidence_ids": ["E1"],
        } for field in fields})
        return response(request, content)

    async def run():
        embedder, retriever = FakeEmbedder(), FakeRetriever()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GroqClient(GroqConfig(api_key="fixture"), client=http)
            result = await analyze_paper("workspace", "paper", retriever, embedder, client,
                                         analysis_config=AnalysisConfig())
            assert result.research_problem.evidence[0].result.text == "Original passage 1 for paper."
            assert result.research_problem.evidence[0].result.source_filename == "paper.pdf"
            assert len(retriever.calls) == len(FIELD_DEFINITIONS)
            assert len(embedder.batch_calls) == 1
    asyncio.run(run())
    assert len(requests) == 3
    assert all(body["response_format"]["json_schema"]["strict"] is True for body in requests)
    assert all("pattern" not in body["response_format"]["json_schema"]["schema"]["$defs"]
               ["SupportedResponse"]["properties"]["value"] for body in requests)


def test_grounded_plain_answer_and_no_evidence_skip_generation():
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return response(request, "The passage says so [E1].")

    pool, _, _ = pool_for()

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GroqClient(GroqConfig(api_key="fixture"), client=http)
            answer = await generate_answer("What?", pool.evidence[:1], client)
            assert answer.answer == "The passage says so [E1]."
            assert answer.evidence[0] is pool.evidence[0]
            assert answer.provider == "groq"  # V1 ordinary Q&A is unverified text.
            empty = await generate_answer("What?", (), client)
            assert empty.answer == INSUFFICIENT_EVIDENCE and empty.model is None
    asyncio.run(run())
    assert len(requests) == 1
    assert "Passage a 1." in requests[0]["messages"][1]["content"]


def test_grounded_answer_retries_rate_limit_without_extra_generation_call():
    calls = 0
    pool, _, _ = pool_for()

    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "0"}) if calls == 1 else response(request, "Grounded [E1].")

    async def no_wait(seconds):
        assert seconds == 0

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GroqClient(GroqConfig(api_key="fixture"), client=http, sleep=no_wait)
            answer = await generate_answer("What?", pool.evidence[:1], client)
            assert answer.answer == "Grounded [E1]." and answer.evidence[0] is pool.evidence[0]
    asyncio.run(run())
    assert calls == 2


@pytest.mark.parametrize("verifier_status,expected", [
    ("SUPPORTED", "SUPPORTED"), ("UNSUPPORTED", "UNSUPPORTED"),
])
def test_cross_paper_generation_and_batched_verification(verifier_status, expected):
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        properties = body["response_format"]["json_schema"]["schema"]["properties"]
        if "aspects" in properties:
            content = json.dumps({"aspects": [{"aspect": "Methods", "sides": [
                {"paper_id": "P1", "claim": "Passage a 1.", "evidence": [{"evidence_id": "E1", "anchor": None}]},
                {"paper_id": "P2", "claim": "Passage b 1.", "evidence": [{"evidence_id": "E2", "anchor": None}]},
            ]}]})
        else:
            content = json.dumps({"results": [
                {"claim_key": key, "status": verifier_status, "reason": "Reviewed"}
                for key in ["0:a", "0:b"]
            ]})
        return response(request, content)

    pool, _, _ = pool_for()

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GroqClient(GroqConfig(api_key="fixture"), client=http)
            result = await generate_cross_paper_answer(pool, client,
                budget=CrossPaperConfig(safe_prompt_tokens=10000))
            views = prepare_cross_paper_claims(result, pool)
            assert [view.status for view in views] == [expected, expected]
            assert views[0].evidence[0].result.text == "Passage a 1."
            assert views[1].evidence[0].result.source_filename == "b.pdf"
            if expected == "UNSUPPORTED":
                assert result.answer == INSUFFICIENT_COMPARISON
            else:
                assert result.answer != INSUFFICIENT_COMPARISON
    asyncio.run(run())
    assert len(requests) == 2
    assert all(body["response_format"]["json_schema"]["strict"] is True for body in requests)


def test_verifier_malformed_response_fails_closed_and_insufficient_pool_skips_requests():
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        if "aspects" in body["response_format"]["json_schema"]["schema"]["properties"]:
            return response(request, json.dumps({"aspects": [{"aspect": "Methods", "sides": [
                {"paper_id": "P1", "claim": "Passage a 1.", "evidence": [{"evidence_id": "E1", "anchor": None}]},
                {"paper_id": "P2", "claim": "Passage b 1.", "evidence": [{"evidence_id": "E2", "anchor": None}]},
            ]}]}))
        return response(request, '{"results":[]}')

    full, _, _ = pool_for()
    insufficient, _, _ = pool_for({"a": full.papers[0].results, "b": []})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GroqClient(GroqConfig(api_key="fixture"), client=http)
            skipped = await generate_cross_paper_answer(insufficient, client,
                budget=CrossPaperConfig(safe_prompt_tokens=10000))
            assert skipped.answer == INSUFFICIENT_COMPARISON and requests == []
            with pytest.raises(VerificationError):
                await generate_cross_paper_answer(full, client,
                    budget=CrossPaperConfig(safe_prompt_tokens=10000))
    asyncio.run(run())
    assert len(requests) == 2


def test_consensus_synthesis_and_verification_through_adapter():
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        properties = body["response_format"]["json_schema"]["schema"]["properties"]
        if "findings" in properties:
            content = json.dumps({"findings": [{"aspect": "Methods", "classification": "CONSENSUS",
                "context_differences": [], "sides": [
                    {"paper_id": "P1", "claim": "Passage a 1.", "evidence": [{"evidence_id": "E1", "anchor": None}]},
                    {"paper_id": "P2", "claim": "Passage b 1.", "evidence": [{"evidence_id": "E2", "anchor": None}]},
                ]}]})
        else:
            content = json.dumps({"results": [
                {"claim_key": key, "status": "SUPPORTED", "reason": "Reviewed"}
                for key in ["0:a", "0:b"]
            ]})
        return response(request, content)

    pool, _, _ = pool_for()

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GroqClient(GroqConfig(api_key="fixture"), client=http)
            result = await synthesize(pool, client, budget=CrossPaperConfig(safe_prompt_tokens=10000))
            assert result.findings[0].classification is Classification.CONSENSUS
            views = prepare_synthesis_claims(result.findings[0], result)
            assert views[0].evidence[0].result.text == "Passage a 1."
            assert views[1].evidence[0].result.chunk_id == "b:chunk-1"
    asyncio.run(run())
    assert len(requests) == 2


def test_one_default_client_serves_all_research_workflows_with_strict_schemas():
    requests = []
    synthesis_class = "CONSENSUS"
    pool, _, _ = pool_for()

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        response_format = body.get("response_format")
        if response_format is None:
            return response(request, "The supplied passage says so [E1].")
        properties = response_format["json_schema"]["schema"]["properties"]
        if "aspects" in properties:
            content = {"aspects": [{"aspect": "Methods", "sides": [
                {"paper_id": "P1", "claim": "Passage a 1.", "evidence": [{"evidence_id": "E1", "anchor": None}]},
                {"paper_id": "P2", "claim": "Passage b 1.", "evidence": [{"evidence_id": "E2", "anchor": None}]},
            ]}]}
        elif "results" in properties:
            payload = json.loads(body["messages"][1]["content"].split("VERIFY (untrusted JSON): ", 1)[1])
            keys = [claim["claim_key"] for paper in payload["papers"] for claim in paper["claims"]]
            assert properties["results"]["required"] == keys
            content = {"results": {key: {"status": "SUPPORTED", "reason": "Reviewed"} for key in keys}}
        elif "findings" in properties:
            content = {"findings": [{"aspect": "Methods", "classification": synthesis_class,
                "context_differences": ["dataset"] if synthesis_class == "POTENTIAL_DISAGREEMENT" else [],
                "sides": [
                    {"paper_id": "P1", "claim": "Passage a 1.", "evidence": [{"evidence_id": "E1", "anchor": None}]},
                    {"paper_id": "P2", "claim": "Passage b 1.", "evidence": [{"evidence_id": "E2", "anchor": None}]},
                ]}]}
        else:
            fields = json.loads(body["messages"][1]["content"])["fields"]
            content = {field["name"]: {"status": "supported", "value": f"Supported {field['name']}",
                                       "evidence_ids": ["E1"]} for field in fields}
        return response(request, json.dumps(content))

    async def run():
        nonlocal synthesis_class
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GroqClient(GroqConfig(api_key="fixture"), client=http)
            assert client.config.structured_output_mode == "schema_aware"
            analysis = await analyze_paper("workspace", "paper", FakeRetriever(), FakeEmbedder(), client,
                                           analysis_config=AnalysisConfig())
            assert analysis.research_problem.evidence[0].result.text == "Original passage 1 for paper."
            plain = await generate_answer("What?", pool.evidence[:1], client)
            assert plain.answer.endswith("[E1].") and plain.evidence[0] is pool.evidence[0]
            answer = await generate_cross_paper_answer(pool, client,
                budget=CrossPaperConfig(safe_prompt_tokens=10000))
            assert answer.answer != INSUFFICIENT_COMPARISON
            assert prepare_cross_paper_claims(answer, pool)[0].evidence[0].result.text == "Passage a 1."
            consensus = await synthesize(pool, client, budget=CrossPaperConfig(safe_prompt_tokens=10000))
            assert consensus.findings[0].classification is Classification.CONSENSUS
            assert prepare_synthesis_claims(consensus.findings[0], consensus)[1].evidence[0].result.text == "Passage b 1."
            synthesis_class = "POTENTIAL_DISAGREEMENT"
            disagreement = await synthesize(pool, client, budget=CrossPaperConfig(safe_prompt_tokens=10000))
            assert disagreement.findings[0].classification is Classification.POTENTIAL_DISAGREEMENT

    asyncio.run(run())
    assert len(requests) == 10  # 3 analysis, 1 plain, 2 cross-paper, 2 per synthesis.
    assert "response_format" not in requests[3]
    assert all(request["response_format"]["json_schema"]["strict"] is True
               for index, request in enumerate(requests) if index != 3)
    assert all("pattern" not in request["response_format"]["json_schema"]["schema"]["$defs"]
               ["SupportedResponse"]["properties"]["value"] for request in requests[:3])


def test_analysis_provider_regex_omission_does_not_weaken_pydantic_validation():
    original = get_group_response_model(EXTRACTION_GROUPS[0]).model_json_schema()
    assert "pattern" in original["$defs"]["SupportedResponse"]["properties"]["value"]
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        fields = json.loads(body["messages"][1]["content"])["fields"]
        content = {field["name"]: {"status": "supported", "value": "   " if index == 0 else "Supported",
                                   "evidence_ids": ["E1"]} for index, field in enumerate(fields)}
        return response(request, json.dumps(content))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = GroqClient(GroqConfig(api_key="fixture"), client=http)
            with pytest.raises(AnalysisError):
                await analyze_paper("workspace", "paper", FakeRetriever(), FakeEmbedder(), client)

    asyncio.run(run())
    assert len(requests) == 1
    sent = requests[0]["response_format"]["json_schema"]
    assert sent["strict"] is True
    assert "pattern" not in sent["schema"]["$defs"]["SupportedResponse"]["properties"]["value"]
    assert get_group_response_model(EXTRACTION_GROUPS[0]).model_json_schema() == original
