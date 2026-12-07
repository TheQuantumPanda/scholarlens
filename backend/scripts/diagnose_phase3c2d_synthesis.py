"""Opt-in fresh or replayed synthetic synthesis verification probe."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path

import httpx

from scholarlens.adapters.groq import GroqClient, GroqConfig
from scholarlens.core.cross_paper import CrossPaperConfig, paper_aliases
from scholarlens.core.evidence_view import prepare_synthesis_claims
from scholarlens.core.generation import assign_evidence_ids
from scholarlens.core.synthesis import SynthesisResponse, _validate, _messages, synthesize
from scholarlens.core.verification import (
    ClaimVerification, VerificationError, VerificationEvidence, verify_claims,
)

from scripts.compare_qwen_phase3c2b import MODEL, QwenProbeClient
from scripts.phase3c2_fixture import pool
from scripts.phase3c2a_pacing import TokenPacer
from scripts.validate_phase3c2_schemas import COMPLETION_CEILING, MAX_INPUT_BYTES
from scripts.validate_phase3c2c_verification import ARTIFACTS


FRESH_OUTPUT = ARTIFACTS / "phase3c2d-qwen-fresh-synthesis-verification.json"
REPLAY_OUTPUT = ARTIFACTS / "phase3c2d-qwen-replay-verification.json"
MAX_REQUESTS = 2


def persist(report: dict, path: Path = FRESH_OUTPUT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _destination_exists(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _paths_alias(source: Path, destination: Path) -> bool:
    if source.resolve() == destination.resolve():
        return True
    try:
        return source.exists() and destination.exists() and source.samefile(destination)
    except OSError:
        return False


def _canonical_provenance(response: SynthesisResponse, evidence_pool) -> list[dict]:
    aliases = paper_aliases(evidence_pool)
    indexed = assign_evidence_ids(evidence_pool.evidence)
    result = []
    for finding in response.findings:
        for side in finding.sides:
            identity = aliases[side.paper_id]
            for ref in side.evidence:
                source = indexed[ref.evidence_id]
                result.append({
                    "aspect": finding.aspect, "claim": side.claim,
                    "paper_id": identity.paper_id, "source_filename": source.source_filename,
                    "page_number": source.page_number, "chunk_id": source.chunk_id,
                    "evidence_id": ref.evidence_id, "anchor": ref.anchor,
                    "source_text": source.text,
                })
    return result


def _claims(response: SynthesisResponse, evidence_pool) -> tuple[ClaimVerification, ...]:
    aliases = paper_aliases(evidence_pool)
    indexed = assign_evidence_ids(evidence_pool.evidence)
    claims = []
    for index, finding in enumerate(response.findings):
        for side in finding.sides:
            if side.claim is None:
                continue
            paper_id = aliases[side.paper_id].paper_id
            claims.append(ClaimVerification(
                f"{index}:{paper_id}", paper_id, side.claim,
                tuple(ref.evidence_id for ref in side.evidence),
                tuple(VerificationEvidence(ref.evidence_id, indexed[ref.evidence_id].text)
                      for ref in side.evidence),
            ))
    return tuple(claims)


class PersistingClient:
    """Persist each raw successful response before core validation or next call."""

    def __init__(self, delegate, report: dict, path: Path):
        self.delegate, self.report, self.path = delegate, report, path
        self.provider_id, self.model_id = delegate.provider_id, delegate.model_id

    async def generate(self, messages, *, response_schema=None):
        title = response_schema.get("title") if isinstance(response_schema, dict) else None
        if title != "SynthesisResponse" and self.report.get("synthesis_generation", {}).get("status") == "provider_succeeded_pending_application_validation":
            # synthesize() reaches the second call only after _validate succeeds.
            self.report["synthesis_generation"]["status"] = "application_valid_unverified"
            persist(self.report, self.path)
        try:
            content = await self.delegate.generate(messages, response_schema=response_schema)
        except Exception as exc:
            self.report["requests"] = self.delegate.records
            self.report["last_failure"] = {
                "category": getattr(exc, "category", type(exc).__name__),
                "diagnostics": getattr(exc, "diagnostics", {}),
            }
            persist(self.report, self.path)
            raise
        record = self.delegate.records[-1]
        if title == "SynthesisResponse":
            self.report["synthesis_generation"] = {
                "status": "provider_succeeded_pending_application_validation",
                "response": content,
                "request": record,
            }
            self.report["requests"] = self.delegate.records
            persist(self.report, self.path)
        else:
            self.report["requests"] = self.delegate.records
            persist(self.report, self.path)
        return content


def _base_report() -> dict:
    return {
        "mode": "fresh_generation",
        "model": MODEL,
        "config": {"temperature": 0.2, "reasoning_effort": "none",
                    "structured_output_mode": "schema_aware", "max_retries": 0,
                    "completion_ceiling_per_request": COMPLETION_CEILING,
                    "aggregate_completion_allocation": MAX_REQUESTS * COMPLETION_CEILING,
                    "input_byte_guard": MAX_INPUT_BYTES},
        "synthesis_generation": {"status": "pending"},
        "verification": {"status": "not_started"},
        "requests": [], "pacing_wait_seconds": [],
    }


async def run_fresh(path: Path = FRESH_OUTPUT) -> Path:
    if _destination_exists(path):
        raise RuntimeError("Fresh-run artifact already exists; preserving prior results")
    report = _base_report()
    persist(report, path)
    evidence_pool = pool(all_evidence=True)
    config = replace(GroqConfig.from_env(), model=MODEL, reasoning_effort="none",
                     temperature=0.2, max_completion_tokens=COMPLETION_CEILING,
                     max_retries=0, structured_output_mode="schema_aware")
    pacer = TokenPacer()
    try:
        async with httpx.AsyncClient(event_hooks={"response": [pacer.observe_headers]}) as http:
            async with GroqClient(config, client=http) as adapter:
                counted = QwenProbeClient(adapter, pacer, MAX_REQUESTS)
                client = PersistingClient(counted, report, path)
                try:
                    result = await synthesize(evidence_pool, client, budget=CrossPaperConfig())
                except VerificationError as exc:
                    report["verification"] = {"status": "failed_closed",
                                               "error_category": type(exc).__name__}
                    report["synthesis_generation"]["status"] = "application_valid_unverified"
                    raw = report["synthesis_generation"].get("response")
                    if isinstance(raw, str):
                        validated = _validate(raw, evidence_pool)
                        report["synthesis_generation"]["validated_response"] = validated.model_dump(mode="json")
                        report["synthesis_generation"]["resolved_provenance"] = _canonical_provenance(validated, evidence_pool)
                        report["synthesis_generation"]["expected_claim_keys"] = [x.claim_key for x in _claims(validated, evidence_pool)]
                except Exception as exc:
                    report["workflow_error"] = getattr(exc, "category", type(exc).__name__)
                else:
                    validated = _validate(report["synthesis_generation"]["response"], evidence_pool)
                    report["synthesis_generation"] = {
                        **report["synthesis_generation"], "status": "application_valid",
                        "validated_response": validated.model_dump(mode="json"),
                        "resolved_provenance": _canonical_provenance(validated, evidence_pool),
                        "expected_claim_keys": [x.claim_key for x in _claims(validated, evidence_pool)],
                    }
                    # Keep structured synthesis outcomes, including verification status.
                    report["synthesis_result"] = [{
                        "aspect": finding.aspect, "classification": finding.classification.value,
                        "context_note": finding.context_note,
                        "positions": [{"paper_id": pos.paper_id, "claim": pos.claim,
                                       "status": pos.status.value,
                                       "evidence_ids": list(pos.cited_evidence_ids)}
                                      for pos in finding.positions],
                    } for finding in result.findings]
                    report["verification"] = {"status": "completed",
                                               "verified_positions": sum(len(f.positions) for f in result.findings)}
                report["requests"] = counted.records
                report["request_count"] = counted.calls
                report["pacing_wait_seconds"] = pacer.waits
                report["rate_limit_headers"] = pacer.headers
    except Exception as exc:
        report.setdefault("workflow_error", getattr(exc, "category", type(exc).__name__))
        report["pacing_wait_seconds"] = pacer.waits
    finally:
        report["requests"] = locals().get("counted", type("Empty", (), {"records": []})()).records
        report["request_count"] = len(report["requests"])
        report["pacing_wait_seconds"] = pacer.waits
        report["rate_limit_headers"] = pacer.headers
        persist(report, path)
    return path


def replay_claims(path: Path, evidence_pool=None) -> tuple[ClaimVerification, ...]:
    """Validate a saved synthesis response against the canonical corpus before replay."""
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("synthesis_generation", {}).get("response")
    if not isinstance(raw, str):
        raise ValueError("Replay requires a saved raw synthesis response")
    evidence_pool = evidence_pool or pool(all_evidence=True)
    return _claims(_validate(raw, evidence_pool), evidence_pool)


async def run_replay(source: Path, path: Path = REPLAY_OUTPUT) -> Path:
    if _paths_alias(source, path):
        raise RuntimeError("Replay source and destination must be different files")
    if _destination_exists(path):
        raise RuntimeError("Replay artifact already exists; preserving prior results")
    evidence_pool = pool(all_evidence=True)
    claims = replay_claims(source, evidence_pool)
    report = _base_report()
    report["mode"] = "replay"
    report["source_artifact"] = source.name
    report["synthesis_generation"] = {"status": "replayed_valid_saved_response"}
    persist(report, path)
    config = replace(GroqConfig.from_env(), model=MODEL, reasoning_effort="none",
                     temperature=0.2, max_completion_tokens=COMPLETION_CEILING,
                     max_retries=0, structured_output_mode="schema_aware")
    pacer = TokenPacer()
    async with httpx.AsyncClient(event_hooks={"response": [pacer.observe_headers]}) as http:
        async with GroqClient(config, client=http) as adapter:
            counted = QwenProbeClient(adapter, pacer, 1)
            try:
                decisions = await verify_claims(claims, counted)
            except Exception as exc:
                report["verification"] = {"status": "failed_closed",
                    "error_category": getattr(exc, "category", type(exc).__name__)}
            else:
                report["verification"] = {"status": "application_valid",
                    "decisions": {key: value.model_dump(mode="json") for key, value in decisions.items()}}
            report["requests"] = counted.records
            report["request_count"] = counted.calls
            report["pacing_wait_seconds"] = pacer.waits
            persist(report, path)
    return path


def cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--fresh", action="store_true", help="Generate a fresh synthesis, then verify if valid")
    modes.add_argument("--replay", type=Path, help="Verify an existing valid synthesis artifact")
    parser.add_argument("--live", action="store_true", help="Execute the selected mode against Groq")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps({"fresh_mode": "generates from canonical synthetic corpus",
                          "replay_mode": "requires an existing valid saved synthesis response",
                          "maximum_requests": MAX_REQUESTS, "max_retries": 0,
                          "completion_ceiling": COMPLETION_CEILING,
                          "aggregate_completion_allocation": 4096,
                          "fresh_output_artifact": str(FRESH_OUTPUT),
                          "replay_output_artifact": str(REPLAY_OUTPUT)}, indent=2))
        return
    if not args.live:
        parser.error("--fresh and --replay require --live")
    if args.fresh:
        path = asyncio.run(run_fresh())
    else:
        path = asyncio.run(run_replay(args.replay))
    print(json.dumps({"artifact": str(path)}))


if __name__ == "__main__":
    cli()
