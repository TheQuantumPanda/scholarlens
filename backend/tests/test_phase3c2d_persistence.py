"""Offline persistence regression for fresh synthesis and failed verification."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import diagnose_phase3c2d_synthesis as probe
from scripts.diagnose_phase3c2d_synthesis import PersistingClient, replay_claims
from scripts.phase3c2_fixture import pool
from scripts import validate_phase3c2_schemas as original_probe
from scholarlens.adapters.groq import GroqGenerationError
from scholarlens.core.generation import GenerationError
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
    with pytest.raises((ValueError, GenerationError)):
        replay_claims(malformed)


def _saved_source(path):
    path.write_text(json.dumps({"synthesis_generation": {"response": SYNTHESIS}}), encoding="utf-8")
    return path


def test_fresh_generation_refuses_existing_destination_without_provider_use(tmp_path, monkeypatch):
    destination = tmp_path / "fresh.json"
    original = b"historical fresh artifact bytes\x00"
    destination.write_bytes(original)

    def forbidden(*args, **kwargs):
        pytest.fail("provider setup must not occur for an existing output")

    monkeypatch.setattr(probe, "GroqClient", forbidden)
    with pytest.raises(RuntimeError, match="already exists"):
        asyncio.run(probe.run_fresh(destination))
    assert destination.read_bytes() == original


def test_replay_refuses_existing_destination_without_provider_use(tmp_path, monkeypatch):
    source = _saved_source(tmp_path / "source.json")
    destination = tmp_path / "replay.json"
    original = b"historical replay artifact bytes\x00"
    destination.write_bytes(original)

    def forbidden(*args, **kwargs):
        pytest.fail("provider setup must not occur for an existing output")

    monkeypatch.setattr(probe, "GroqClient", forbidden)
    with pytest.raises(RuntimeError, match="already exists"):
        asyncio.run(probe.run_replay(source, destination))
    assert destination.read_bytes() == original


def test_replay_refuses_resolved_source_destination_alias(tmp_path, monkeypatch):
    source = _saved_source(tmp_path / "source.json")
    original = source.read_bytes()
    alias = tmp_path / "nested" / ".." / "source.json"

    def forbidden(*args, **kwargs):
        pytest.fail("provider setup must not occur for a replay source/destination collision")

    monkeypatch.setattr(probe, "GroqClient", forbidden)
    with pytest.raises(RuntimeError, match="source and destination"):
        asyncio.run(probe.run_replay(source, alias))
    assert source.read_bytes() == original


def test_original_phase3c2_probe_refuses_existing_report_before_configuration(tmp_path, monkeypatch):
    report = tmp_path / "phase3c2-live.json"
    original = b"historical phase3c2 report\x00"
    report.write_bytes(original)
    monkeypatch.setattr(original_probe, "REPORT_PATH", report)
    monkeypatch.setattr(original_probe, "GroqConfig", SimpleNamespace(
        from_env=lambda: pytest.fail("configuration must not be read for an existing report")))

    with pytest.raises(RuntimeError, match="report already exists"):
        asyncio.run(original_probe.run_live())
    assert report.read_bytes() == original
