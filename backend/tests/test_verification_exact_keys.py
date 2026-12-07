"""Request-specific verifier schema and fail-closed response reconciliation."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from scholarlens.adapters.groq import GroqClient, GroqConfig, _adapt_schema
from scholarlens.core.verification import (
    ClaimVerification, VerificationError, VerificationEvidence, VerificationStatus,
    build_verification_response_schema, verify_claims,
)


KEYS = ("0:paper-a", "0:paper-b", "1:paper-a", "1:paper-b")
INCOMPLETE = Path(__file__).parent / "fixtures" / "phase3c2b_incomplete_verification.json"


def claims():
    return tuple(ClaimVerification(key, key.split(":")[1], f"Finding for {key}.",
                                   ("E1",), (VerificationEvidence("E1", f"Source for {key.split(':')[1]}."),))
                 for key in KEYS)


class FakeClient:
    provider_id = "fake"
    model_id = "fake"

    def __init__(self, raw):
        self.raw = raw
        self.calls = []

    async def generate(self, messages, *, response_schema=None):
        self.calls.append((messages, response_schema))
        return self.raw


def complete_response(statuses=None):
    statuses = statuses or ("SUPPORTED", "UNSUPPORTED", "INSUFFICIENT_EVIDENCE", "SUPPORTED")
    return json.dumps({"results": {key: {"status": status, "reason": "Evidence reviewed."}
                                   for key, status in zip(KEYS, statuses)}})


def test_schema_requires_every_application_key_and_closes_all_objects():
    schema = build_verification_response_schema(KEYS)
    assert schema["required"] == ["results"] and schema["additionalProperties"] is False
    results = schema["properties"]["results"]
    assert results["required"] == list(KEYS)
    assert set(results["properties"]) == set(KEYS)
    assert results["additionalProperties"] is False
    for decision in results["properties"].values():
        assert decision["required"] == ["status", "reason"]
        assert decision["additionalProperties"] is False
        assert decision["properties"]["status"]["enum"] == [item.value for item in VerificationStatus]
    assert _adapt_schema(schema, strict=True) == schema
    with pytest.raises(VerificationError):
        build_verification_response_schema(("same", "same"))


def test_complete_valid_unique_key_control_response_preserves_statuses_and_canonical_evidence_groups():
    client = FakeClient(complete_response())
    decisions = asyncio.run(verify_claims(claims(), client))
    assert list(decisions) == list(KEYS)
    assert [item.status.value for item in decisions.values()] == [
        "SUPPORTED", "UNSUPPORTED", "INSUFFICIENT_EVIDENCE", "SUPPORTED"]
    messages, schema = client.calls[0]
    payload = json.loads(messages[1]["content"].split("VERIFY (untrusted JSON): ", 1)[1])
    assert [claim["claim_key"] for paper in payload["papers"] for claim in paper["claims"]] == [
        "0:paper-a", "1:paper-a", "0:paper-b", "1:paper-b"]
    assert [paper["paper_id"] for paper in payload["papers"]] == ["paper-a", "paper-b"]
    assert schema["properties"]["results"]["required"] == list(KEYS)


def test_complete_keyed_response_with_duplicate_claim_property_fails_closed():
    decision = '{"status":"SUPPORTED","reason":"Evidence reviewed."}'
    properties = [f"{json.dumps(key)}:{decision}" for key in KEYS]
    properties.append(f"{json.dumps(KEYS[0])}:{decision}")
    raw = '{"results":{' + ",".join(properties) + "}}"
    with pytest.raises(VerificationError, match="Could not verify this answer"):
        asyncio.run(verify_claims(claims(), FakeClient(raw)))


def test_complete_keyed_response_with_duplicate_decision_property_fails_closed():
    decision = '{"status":"SUPPORTED","reason":"Evidence reviewed.","status":"UNSUPPORTED"}'
    ordinary = '{"status":"SUPPORTED","reason":"Evidence reviewed."}'
    properties = [f"{json.dumps(key)}:{decision if key == KEYS[0] else ordinary}" for key in KEYS]
    raw = '{"results":{' + ",".join(properties) + "}}"
    with pytest.raises(VerificationError, match="Could not verify this answer"):
        asyncio.run(verify_claims(claims(), FakeClient(raw)))


def test_complete_legacy_list_with_duplicate_claim_decision_fails_closed():
    results = [{"claim_key": key, "status": "SUPPORTED", "reason": "Evidence reviewed."}
               for key in KEYS]
    results.append({"claim_key": KEYS[0], "status": "UNSUPPORTED", "reason": "Conflicting duplicate."})
    raw = json.dumps({"results": results})
    with pytest.raises(VerificationError, match="Could not verify this answer"):
        asyncio.run(verify_claims(claims(), FakeClient(raw)))


@pytest.mark.parametrize("raw", [
    json.dumps({"results": {KEYS[0]: {"status": "SUPPORTED", "reason": "ok"}}}),
    json.dumps({"results": {**json.loads(complete_response())["results"],
                            "other": {"status": "SUPPORTED", "reason": "ok"}}}),
    complete_response().replace('"SUPPORTED"', '"UNKNOWN"', 1),
    '{"results":{"0:paper-a":{"status":"SUPPORTED","reason":"ok"},'
    '"0:paper-a":{"status":"SUPPORTED","reason":"ok"}}}',
    '{"results":[{"claim_key":"0:paper-a","status":"SUPPORTED","reason":"ok"},'
    '{"claim_key":"0:paper-a","status":"SUPPORTED","reason":"ok"}]}',
])
def test_missing_unexpected_invalid_and_duplicate_decisions_fail_closed(raw):
    with pytest.raises(VerificationError, match="Could not verify this answer"):
        asyncio.run(verify_claims(claims(), FakeClient(raw)))


def test_exact_incomplete_qwen_response_is_still_rejected():
    raw = INCOMPLETE.read_text(encoding="utf-8")
    assert raw == '{"results": [{"claim_key": "0:synthetic-cedar-a", "reason": "Evidence E1 directly states 8 mm to 5 mm decrease in 20 indoor trials.", "status": "SUPPORTED"}]}'
    canonical = tuple(ClaimVerification(key, key.split(":")[1], "Synthetic finding.",
                                        ("E1",), (VerificationEvidence("E1", "Synthetic source."),))
                      for key in ("0:synthetic-cedar-a", "0:synthetic-cedar-b",
                                  "1:synthetic-cedar-a", "1:synthetic-cedar-b"))
    with pytest.raises(VerificationError):
        asyncio.run(verify_claims(canonical, FakeClient(raw)))


@pytest.mark.parametrize("model,effort", [
    ("openai/gpt-oss-120b", "low"), ("qwen/qwen3.8-27b", "none"),
])
def test_both_groq_model_families_receive_closed_exact_key_schema(model, effort):
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(200, json={"model": model, "choices": [{"index": 0,
            "finish_reason": "stop", "message": {"role": "assistant", "content": complete_response()}}]})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            adapter = GroqClient(GroqConfig(api_key="synthetic-key", model=model,
                                            reasoning_effort=effort), client=http)
            result = await verify_claims(claims(), adapter)
            assert set(result) == set(KEYS)

    asyncio.run(run())
    assert len(requests) == 1
    schema = requests[0]["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"]["properties"]["results"]["required"] == list(KEYS)
