import asyncio
import json

import pytest

from scholarlens.core.verification import (
    ClaimVerification, VerificationDecision, VerificationError, VerificationEvidence,
    VerificationResponse, VerificationStatus, build_verification_messages, verify_claims,
)


def claim(key, paper, statement, *evidence):
    return ClaimVerification(key, paper, statement,
                             tuple(item[0] for item in evidence),
                             tuple(VerificationEvidence(*item) for item in evidence))


class FakeVerifier:
    model_id = "fake-model"
    provider_id = "fake"

    def __init__(self, raw=None, error=None):
        self.raw = raw
        self.error = error
        self.calls = []

    async def generate(self, messages, *, response_schema=None):
        self.calls.append((messages, response_schema))
        if self.error is not None:
            raise self.error
        if self.raw is not None:
            return self.raw
        data = json.loads(messages[1]["content"].split("VERIFY (untrusted JSON): ", 1)[1])
        return json.dumps({"results": [
            {"claim_key": item["claim_key"], "status": "SUPPORTED", "reason": "Reviewed"}
            for paper in data["papers"] for item in paper["claims"]
        ]})


def test_batched_request_deduplicates_same_paper_evidence():
    claims = (
        claim("0:a", "a", "First claim.", ("E1", "A passage.")),
        claim("0:b", "b", "Second claim.", ("E2", "B passage.")),
        claim("1:a", "a", "Another A claim.", ("E1", "A passage."),
              ("E3", "Another A passage.")),
    )
    client = FakeVerifier()
    decisions = asyncio.run(verify_claims(claims, client))
    assert len(client.calls) == 1
    data = json.loads(client.calls[0][0][1]["content"].split("VERIFY (untrusted JSON): ", 1)[1])
    assert [paper["paper_id"] for paper in data["papers"]] == ["a", "b"]
    assert [item["evidence_id"] for item in data["papers"][0]["evidence"]] == ["E1", "E3"]
    assert "B passage." not in json.dumps(data["papers"][0])
    assert set(decisions) == {"0:a", "0:b", "1:a"}


def test_local_qualification_and_benchmark_specific_rag_scope_checks():
    cases = (
        ("The method may improve latency.", "The method improves latency."),
        ("The proposed retrieval system supports passage lookup.",
         "The implemented retrieval system supports passage lookup."),
        ("Future work could improve retrieval quality.",
         "The system improves retrieval quality."),
        ("Retrieval quality is associated with model accuracy.",
         "Retrieval quality causes model accuracy."),
        ("Naive RAG suffers repetitive responses.",
         "RAG suffers repetitive responses."),
        ("Our RAG models obtain state of the art results on open-domain QA.",
         "RAG models generally obtain state of the art results on open-domain QA."),
    )
    client = FakeVerifier(error=AssertionError("local rejection must not call provider"))
    for source, statement in cases:
        decision = asyncio.run(verify_claims(
            (claim("0:a", "a", statement, ("E1", source)),), client,
        ))["0:a"]
        assert decision.status is VerificationStatus.UNSUPPORTED
    assert client.calls == []


def test_qualified_claim_and_multiple_passages_reach_semantic_verifier():
    claims = (
        claim("0:a", "a", "The method may improve latency.",
              ("E1", "The method may improve latency.")),
        claim("0:b", "b", "Recall improved and latency fell.",
              ("E2", "Recall improved."), ("E3", "Latency fell.")),
    )
    client = FakeVerifier()
    result = asyncio.run(verify_claims(claims, client))
    assert [decision.status for decision in result.values()] == [
        VerificationStatus.SUPPORTED, VerificationStatus.SUPPORTED,
    ]
    assert len(client.calls) == 1


def test_missing_evidence_is_insufficient_without_provider_call():
    client = FakeVerifier(error=AssertionError("provider should not be called"))
    result = asyncio.run(verify_claims((claim("0:a", "a", "Uncited claim."),), client))
    assert result["0:a"].status is VerificationStatus.INSUFFICIENT_EVIDENCE
    assert client.calls == []


@pytest.mark.parametrize("raw", [
    '{"results":[]}',
    '{"results":[{"claim_key":"0:a","status":"SUPPORTED","reason":"ok"}]}',
    '{"results":[{"claim_key":"0:a","status":"SUPPORTED","reason":"ok"},'
    '{"results":[{"claim_key":"0:a","status":"UNKNOWN","reason":"ok"},'
    '{"results":[{"claim_key":"0:a","status":"SUPPORTED","reason":"ok","claim":"replacement"},'
])
def test_malformed_or_incomplete_response_fails_closed(raw):
    client = FakeVerifier(raw=raw)
    claims = (claim("0:a", "a", "A claim.", ("E1", "A passage.")),
              claim("0:b", "b", "B claim.", ("E2", "B passage.")))
    with pytest.raises(VerificationError, match="Could not verify this answer"):
        asyncio.run(verify_claims(claims, client))


def test_provider_error_is_secret_safe_and_mismatched_input_rejected():
    item = claim("0:a", "a", "A claim.", ("E1", "A passage."))
    with pytest.raises(VerificationError, match=r"^Could not verify this answer\.$") as caught:
        asyncio.run(verify_claims((item,), FakeVerifier(error=RuntimeError("PRIVATE TOKEN"))))
    assert "PRIVATE TOKEN" not in str(caught.value)
    with pytest.raises(VerificationError):
        build_verification_messages((ClaimVerification("0:a", "a", "Claim", ("E1",), ()),))


def test_response_schema_reason_limit_and_unknown_fields():
    valid = VerificationResponse.model_validate({"results": [
        {"claim_key": "0:a", "status": VerificationStatus.SUPPORTED, "reason": "x" * 160},
    ]})
    assert len(valid.results[0].reason) == 160
    with pytest.raises(Exception):
        VerificationResponse.model_validate({"results": [
            {"claim_key": "0:a", "status": "SUPPORTED", "reason": "ok", "claim": "replacement"},
        ]})
    assert "no more than 120 characters" in build_verification_messages((
        claim("0:a", "a", "A claim.", ("E1", "A passage.")),
    ))[0]["content"]
