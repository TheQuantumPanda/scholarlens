"""Offline safeguards for the opt-in synthetic Phase 3C.2 probe."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.phase3c2_fixture import EXPECTED, PAPER_A, PAPER_B, corpus, pool
from scripts.validate_phase3c2_schemas import (
    COMPLETION_CEILING, MAX_CALLS, MAX_INPUT_BYTES, CountedClient, plan,
)
from scripts import validate_phase3c2_schemas as probe
from scholarlens.core.cross_paper import CrossPaperPool, PaperCandidates, generate_cross_paper_answer
from scholarlens.core.generation import assign_evidence_ids
from scholarlens.core.synthesis import synthesize


def test_fixture_has_explicit_distinct_papers_and_canonical_provenance():
    records = corpus()
    assert len(records) == 4
    assert [record.paper_id for record in records] == [PAPER_A, PAPER_A, PAPER_B, PAPER_B]
    assert [record.page_number for record in records] == [1, 2, 1, 2]
    assert len({record.chunk_id for record in records}) == 4
    assert all(record.source_filename == f"{record.paper_id}.pdf" and record.text
               for record in records)
    assert "8 mm before calibration and 5 mm after calibration" in records[1].text
    assert "8 mm before calibration and 5 mm after calibration" in records[3].text
    assert "shade" in records[1].text and "direct sunlight" in records[3].text
    assert list(assign_evidence_ids(pool(all_evidence=True).evidence)) == ["E1", "E2", "E3", "E4"]
    assert EXPECTED["indoor"][PAPER_A] == EXPECTED["indoor"][PAPER_B] == (8, 5)
    assert EXPECTED["outdoor"][PAPER_A] != EXPECTED["outdoor"][PAPER_B]


def test_plan_bounds_all_calls_without_credentials_or_network():
    proposal = plan()
    assert proposal["maximum_requests"] == MAX_CALLS == 8
    assert proposal["max_retries"] == 0
    assert proposal["completion_ceiling_per_request"] == COMPLETION_CEILING == 2048
    assert proposal["maximum_completion_allocation"] == 16384
    assert all(sum(row.values()) < MAX_INPUT_BYTES
               for row in proposal["input_measurements"].values())
    assert len(proposal["input_measurements"]) == 8


class FakeAdapter:
    provider_id = "fixture"
    model_id = "fixture-model"
    last_usage = None

    def __init__(self):
        self.calls = 0

    async def generate(self, messages, *, response_schema=None):
        self.calls += 1
        return "{}"


def test_request_and_input_guards_prevent_extra_adapter_calls():
    async def run():
        adapter = FakeAdapter()
        client = CountedClient(adapter)
        for _ in range(MAX_CALLS):
            await client.generate([{"role": "user", "content": "synthetic"}])
        with pytest.raises(RuntimeError, match="request cap"):
            await client.generate([{"role": "user", "content": "synthetic"}])
        assert adapter.calls == MAX_CALLS

        other = CountedClient(FakeAdapter())
        with pytest.raises(RuntimeError, match="input byte cap"):
            await other.generate([{"role": "user", "content": "x" * (MAX_INPUT_BYTES + 1)}])
        assert other.calls == other.adapter.calls == 0
    asyncio.run(run())


def test_insufficient_evidence_core_paths_make_zero_generation_calls():
    async def run():
        records = corpus()
        insufficient = CrossPaperPool(EXPECTED["unanswerable_question"],
            (PaperCandidates(PAPER_A, records[:2]), PaperCandidates(PAPER_B, records[2:])),
            (records[0],))
        adapter = FakeAdapter()
        client = CountedClient(adapter)
        cross = await generate_cross_paper_answer(insufficient, client)
        synthesis = await synthesize(insufficient, client)
        assert "does not support" in cross.answer
        assert synthesis.findings[0].classification.value == "INSUFFICIENT_EVIDENCE"
        assert client.calls == adapter.calls == 0
    asyncio.run(run())


def test_complete_probe_orchestration_with_offline_provider(monkeypatch, capsys, tmp_path):
    """Exercise the actual research functions with fixture content, never HTTP."""
    monkeypatch.setenv("GROQ_API_KEY", "fixture-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_TEMPERATURE", "0.2")
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "low")
    monkeypatch.setattr(probe, "REPORT_PATH", tmp_path / "synthetic-report.json")

    class OfflineClient:
        provider_id = "groq"
        model_id = "openai/gpt-oss-120b"
        last_usage = None

        def __init__(self, config):
            assert config.max_retries == 0 and config.max_completion_tokens == 2048

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def generate(self, messages, *, response_schema=None):
            props = response_schema["properties"]
            if "research_problem" in props or "methodology" in props or "key_results" in props:
                content = {}
                for name in props:
                    if name in {"research_gap", "future_work"}:
                        content[name] = {"status": "insufficient_evidence", "value": None, "evidence_ids": []}
                    else:
                        content[name] = {"status": "supported", "value": "Synthetic marker calibration finding.",
                                         "evidence_ids": ["E1"]}
                return json.dumps(content)
            if "aspects" in props:
                return json.dumps({"aspects": [{"aspect": "Indoor Cedar calibration", "sides": [
                    {"paper_id": alias, "claim": "Indoor mean error changed from 8 mm to 5 mm after calibration.",
                     "evidence": [{"evidence_id": eid, "anchor": None}]}
                    for alias, eid in (("P1", "E1"), ("P2", "E2"))]}]})
            if "results" in props:
                parsed = json.loads(messages[1]["content"].split("VERIFY (untrusted JSON): ", 1)[1])
                keys = [claim["claim_key"] for paper in parsed["papers"] for claim in paper["claims"]]
                return json.dumps({"results": [{"claim_key": key,
                    "status": "UNSUPPORTED" if key == "unsupported-zero-error" else "SUPPORTED",
                    "reason": "Compared with synthetic passage."} for key in keys]})
            if "findings" in props:
                findings = []
                for aspect, classification, contexts, claims in (
                    ("Indoor Cedar", "CONSENSUS", [], ["Indoor mean error was 5 mm after calibration."] * 2),
                    ("Outdoor Dune", "POTENTIAL_DISAGREEMENT", ["experimental setting"],
                     ["Outdoor shaded mean error was 7 mm.", "Outdoor direct-sunlight mean error was 11 mm."]),
                ):
                    findings.append({"aspect": aspect, "classification": classification,
                        "context_differences": contexts,
                        "sides": [{"paper_id": alias, "claim": claim,
                                   "evidence": [{"evidence_id": eid, "anchor": None}]}
                                  for alias, eid, claim in zip(("P1", "P2"), ("E2", "E4"), claims)]})
                return json.dumps({"findings": findings})
            raise AssertionError("Unexpected schema")

    monkeypatch.setattr(probe, "GroqClient", OfflineClient)
    asyncio.run(probe.run_live())
    summary = json.loads(capsys.readouterr().out)
    assert summary["request_count"] == 8
    report = json.loads(probe.REPORT_PATH.read_text())
    assert report["request_count"] == 8
    assert report["abstention"]["zero_extra_provider_calls"] is True
    assert report["machine_checks"]["analysis_missing_fields"] is True
    assert report["machine_checks"]["analysis_provenance"] is True
    assert report["machine_checks"]["explicit_verification"] is True
