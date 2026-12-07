"""Offline persistence regression for fresh synthesis and failed verification."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.diagnose_phase3c2d_synthesis import PersistingClient, replay_claims
from scripts.phase3c2_fixture import pool
from scholarlens.adapters.groq import GroqGenerationError
from scholarlens.core.synthesis import synthesize
from scholarlens.core.verification import VerificationError


SYNTHESIS = json.dumps({"findings": [
    {"aspect": "indoor calibration", "classification": "CONSENSUS", "context_differences": [],
     "sides": [
         {"paper_id": "P1", "claim": "Calibration reduced indoor mean error from 8 mm to 5 mm in Cedar trials.",
          "evidence": [{"evidence_id": "E2", "anchor": "mean position error was 8 mm before calibration and 5 mm after calibration"}]},
         {"paper_id": "P2", "claim": "Calibration reduced indoor mean error from 8 mm to 5 mm in Cedar trials.",
          "evidence": [{"evidence_id": "E4", "anchor": "mean position error was 8 mm before calibration and 5 mm after calibration"}]},
     ]},
    {"aspect": "outdoor calibration", "classification": "POTENTIAL_DISAGREEMENT",
     "context_differences": ["experimental setting"],
     "sides": [
         {"paper_id": "P1", "claim": "After calibration, outdoor Dune trials in shade had 7 mm mean error.",
          "evidence": [{"evidence_id": "E2", "anchor": "outdoor Dune trials conducted in shade, mean position error after calibration was 7 mm"}]},
         {"paper_id": "P2", "claim": "After calibration, outdoor Dune trials in direct sunlight had 11 mm mean error.",
          "evidence": [{"evidence_id": "E4", "anchor": "outdoor Dune trials conducted in direct sunlight, mean position error after calibration was 11 mm"}]},
     ]},
]})


class FakeProvider:
    provider_id = "groq"
    model_id = "qwen/qwen3.8-27b"

    def __init__(self, target):
        self.records = []
        self.calls = 0
        self.target = target
        self.persisted_before_verification = False

    async def generate(self, messages, *, response_schema=None):
        self.calls += 1
        if self.calls == 1:
            self.records.append({"request": 1, "status": "completed",
                                 "schema_title": response_schema.get("title"), "content": SYNTHESIS})
            return SYNTHESIS
        saved = json.loads(self.target.read_text(encoding="utf-8"))
        self.persisted_before_verification = (
            saved["synthesis_generation"]["response"] == SYNTHESIS
            and saved["synthesis_generation"]["status"] == "application_valid_unverified"
        )
        error = GroqGenerationError("request_rejected", diagnostics={
            "http_status": 400, "provider_code": "schema_rejected", "provider_type": "invalid_request_error",
            "request_id": "synthetic-request-id"})
        self.records.append({"request": 2, "status": "failed", "error_category": error.category,
                             "provider_diagnostics": error.diagnostics})
        raise error


def test_fresh_generation_persists_complete_response_before_verification_failure(tmp_path):
    target = tmp_path / "fresh-run.json"
    report = {"synthesis_generation": {"status": "pending"}, "requests": []}
    provider = FakeProvider(target)
    client = PersistingClient(provider, report, target)

    with pytest.raises(VerificationError):
        asyncio.run(synthesize(pool(all_evidence=True), client))

    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved["synthesis_generation"]["response"] == SYNTHESIS
    assert saved["synthesis_generation"]["status"] == "application_valid_unverified"
    assert saved["last_failure"]["category"] == "request_rejected"
    assert saved["last_failure"]["diagnostics"] == {
        "http_status": 400, "provider_code": "schema_rejected",
        "provider_type": "invalid_request_error", "request_id": "synthetic-request-id"}
    assert len(saved["requests"]) == 2
    assert provider.persisted_before_verification is True
    assert "raw provider body" not in target.read_text(encoding="utf-8")
    assert len(replay_claims(target)) == 4


def test_replay_requires_existing_application_valid_synthesis(tmp_path):
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        replay_claims(missing)
    malformed = tmp_path / "malformed.json"
    malformed.write_text(json.dumps({"synthesis_generation": {"response": "{}"}}), encoding="utf-8")
    with pytest.raises(Exception):
        replay_claims(malformed)
