"""Offline controls for targeted saved-response verification; no live provider calls."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import validate_phase3c2c_verification as probe
from scholarlens.core.generation import GenerationError


CROSS = Path(__file__).parent / "fixtures" / "phase3c2b_cross_response.json"


def artifact(tmp_path, raw=None):
    path = tmp_path / "synthetic-qwen.json"
    path.write_text(json.dumps({"model": probe.MODEL, "requests": [{
        "schema_title": "CrossPaperResponse", "content": raw or CROSS.read_text(encoding="utf-8")
    }]}), encoding="utf-8")
    return path


def test_reconstruction_uses_application_owned_canonical_sources(tmp_path):
    canonical_pool, response, claims = probe.canonical_saved_claims(artifact(tmp_path))
    assert len(response.aspects) == 2 and len(claims) == 4
    assert [claim.claim_key for claim in claims] == [
        "0:synthetic-cedar-a", "0:synthetic-cedar-b",
        "1:synthetic-cedar-a", "1:synthetic-cedar-b"]
    assert all(item.text in {record.text for record in canonical_pool.evidence}
               for claim in claims for item in claim.cited_evidence)
    assert {record.source_filename for record in canonical_pool.evidence} == {
        "synthetic-cedar-a.pdf", "synthetic-cedar-b.pdf"}


def test_tampered_saved_reference_is_rejected_before_provider_use(tmp_path):
    changed = json.loads(CROSS.read_text(encoding="utf-8"))
    changed["aspects"][0]["sides"][0]["evidence"][0]["evidence_id"] = "E2"
    with pytest.raises(GenerationError):
        probe.canonical_saved_claims(artifact(tmp_path, json.dumps(changed)))


def test_selectable_plan_respects_four_call_and_byte_caps(tmp_path):
    saved = artifact(tmp_path)
    full = probe.plan([], saved_path=saved)
    assert tuple(full["probes"]) == probe.PROBES
    assert full["maximum_requests"] == 4 and full["max_retries"] == 0
    assert full["maximum_completion_allocation"] == 8192
    assert full["input_byte_guard"] == 12000 and full["operating_tpm"] == 6000
    assert all(item["combined_bytes"] <= 12000 for item in full["measurements"].values())
    assert probe.plan(["saved_cross_verification"], saved_path=saved)["maximum_requests"] == 1
    assert probe.plan(["abstention"], saved_path=saved)["maximum_requests"] == 0


class FakeClient:
    model_id = probe.MODEL
    provider_id = "fake"
    calls = 0

    async def generate(self, messages, *, response_schema=None):
        self.calls += 1
        keys = response_schema["properties"]["results"]["required"]
        return json.dumps({"results": {key: {"status": "SUPPORTED", "reason": "Reviewed"}
                                       for key in keys}})


def test_saved_claims_verify_without_regenerating_cross_paper(tmp_path):
    client = FakeClient()
    result = asyncio.run(probe.run_probe("saved_cross_verification", client,
                                        saved_path=artifact(tmp_path)))
    assert client.calls == 1
    assert len(result["claim_keys"]) == 4
    assert all(view["status"] == "SUPPORTED" for view in result["resolved_claims"])
    assert all(item["source_text"] for view in result["resolved_claims"] for item in view["evidence"])


def test_abstention_uses_no_provider_call(tmp_path):
    client = FakeClient()
    result = asyncio.run(probe.run_probe("abstention", client,
                                        saved_path=artifact(tmp_path)))
    assert result["zero_provider_calls"] is True and client.calls == 0


def test_explicit_fixture_preserves_supported_unsupported_and_local_insufficient(tmp_path):
    class ExplicitFake(FakeClient):
        async def generate(self, messages, *, response_schema=None):
            self.calls += 1
            keys = response_schema["properties"]["results"]["required"]
            assert keys == ["supported-indoor", "unsupported-zero-error"]
            return json.dumps({"results": {
                "supported-indoor": {"status": "SUPPORTED", "reason": "Directly stated."},
                "unsupported-zero-error": {"status": "UNSUPPORTED", "reason": "Source reports residual error."},
            }})

    client = ExplicitFake()
    result = asyncio.run(probe.run_probe("explicit_verification", client,
                                        saved_path=artifact(tmp_path)))
    assert client.calls == 1
    assert all(result["matches_expected"].values())
    assert result["decisions"]["missing-battery"]["status"] == "INSUFFICIENT_EVIDENCE"


def test_synthesis_probe_runs_generation_and_exact_key_verification(tmp_path):
    class SynthesisFake(FakeClient):
        async def generate(self, messages, *, response_schema=None):
            self.calls += 1
            props = response_schema["properties"]
            if "findings" in props:
                return json.dumps({"findings": [
                    {"aspect": "Indoor Cedar calibration", "classification": "CONSENSUS",
                     "context_differences": [], "sides": [
                        {"paper_id": "P1", "claim": "Indoor error fell from 8 mm to 5 mm.",
                         "evidence": [{"evidence_id": "E2", "anchor": None}]},
                        {"paper_id": "P2", "claim": "Indoor error fell from 8 mm to 5 mm.",
                         "evidence": [{"evidence_id": "E4", "anchor": None}]}]},
                    {"aspect": "Outdoor Dune settings", "classification": "POTENTIAL_DISAGREEMENT",
                     "context_differences": ["experimental setting"], "sides": [
                        {"paper_id": "P1", "claim": "Outdoor shade error after calibration was 7 mm.",
                         "evidence": [{"evidence_id": "E2", "anchor": None}]},
                        {"paper_id": "P2", "claim": "Outdoor direct-sunlight error after calibration was 11 mm.",
                         "evidence": [{"evidence_id": "E4", "anchor": None}]}]},
                ]})
            keys = props["results"]["required"]
            return json.dumps({"results": {key: {"status": "SUPPORTED", "reason": "Reviewed"}
                                           for key in keys}})

    client = SynthesisFake()
    result = asyncio.run(probe.run_probe("synthesis", client,
                                        saved_path=artifact(tmp_path)))
    assert client.calls == 2
    assert result["classifications"] == ["CONSENSUS", "POTENTIAL_DISAGREEMENT"]
    assert all(view["status"] == "SUPPORTED" for finding in result["resolved_claims"] for view in finding)
