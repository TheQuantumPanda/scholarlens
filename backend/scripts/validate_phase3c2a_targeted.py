"""Opt-in targeted synthetic revalidation after the Phase 3C.2 evidence rejection."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import httpx

from scholarlens.adapters.groq import GroqClient, GroqConfig
from scholarlens.core.analysis import (
    AnalysisConfig, EXTRACTION_GROUPS, extract_group,
)
from scholarlens.core.cross_paper import CrossPaperConfig, CrossPaperPool, PaperCandidates, generate_cross_paper_answer
from scholarlens.core.evidence_view import prepare_cross_paper_claims, prepare_synthesis_claims
from scholarlens.core.synthesis import synthesize
from scholarlens.core.verification import verify_claims

from scripts.phase3c2_fixture import EXPECTED, PAPER_A, PAPER_B, corpus, pool
from scripts.phase3c2a_pacing import OPERATING_TPM, TokenPacer, estimated_input_tokens
from scripts.validate_phase3c2_schemas import (
    COMPLETION_CEILING, MAX_INPUT_BYTES, CountedClient, _resolved_view,
    analysis_inputs, plan as original_plan, verification_claims,
)


MAX_REQUESTS = 7
REPORT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "phase3c2a-revalidation.json"
TARGET_GROUPS = tuple(group for group in EXTRACTION_GROUPS if group.name != "research_framing")


def plan() -> dict:
    original = original_plan()["input_measurements"]
    selected = {name: original[name] for name in (
        "technical_approach", "evaluation_outcomes", "cross_paper",
        "cross_paper_verification", "explicit_verification", "synthesis", "synthesis_verification")}
    estimates = {name: (sum(row.values()) + 2) // 3 + 256 for name, row in selected.items()}
    reservations = {name: value + COMPLETION_CEILING for name, value in estimates.items()}
    return {"max_requests": MAX_REQUESTS, "max_retries": 0,
            "completion_ceiling_per_request": COMPLETION_CEILING,
            "maximum_completion_allocation": MAX_REQUESTS * COMPLETION_CEILING,
            "operating_tpm": OPERATING_TPM,
            "input_byte_guard": MAX_INPUT_BYTES,
            "measured_message_plus_original_schema_bytes": {name: sum(row.values()) for name, row in selected.items()},
            "estimated_input_tokens": estimates,
            "conservative_reserved_tokens": reservations,
            "note": "Verification follow-ups use synthetic proxy claims; actual generated claims may differ. Bytes and estimates are not provider tokenization. Every actual request is checked before dispatch."}


class PacedClient(CountedClient):
    def __init__(self, adapter: GroqClient, pacer: TokenPacer):
        super().__init__(adapter)
        self.pacer = pacer

    async def generate(self, messages, *, response_schema=None):
        if self.calls >= MAX_REQUESTS:
            raise RuntimeError("Targeted live request cap reached")
        reservation = await self.pacer.reserve(messages, response_schema, COMPLETION_CEILING)
        previous_records = len(self.records)
        try:
            return await super().generate(messages, response_schema=response_schema)
        finally:
            if len(self.records) > previous_records:
                self.records[-1]["rate_headers"] = self.pacer.headers.copy()
                self.records[-1]["reserved_tokens"] = reservation


def _save(report: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"report_path": str(REPORT_PATH), "request_count": report["request_count"],
                      "stage": report.get("stage")}, default=str))


async def run_live() -> None:
    if REPORT_PATH.exists():
        raise RuntimeError("Targeted report already exists; preserve it before any separately authorized rerun")
    config = replace(GroqConfig.from_env(), max_retries=0,
                     max_completion_tokens=COMPLETION_CEILING,
                     structured_output_mode="schema_aware")
    if config.model != "openai/gpt-oss-120b" or config.temperature != 0.2 or config.reasoning_effort != "low":
        raise RuntimeError("Expected GPT-OSS 120B, temperature 0.2 and low reasoning effort")
    pacer = TokenPacer()
    async with httpx.AsyncClient(event_hooks={"response": [pacer.observe_headers]}) as http:
        async with GroqClient(config, client=http) as adapter:
            client = PacedClient(adapter, pacer)
            partial: dict = {"fixture_expected": EXPECTED, "stage": "starting", "request_count": 0,
                             "workflow_request_counts": {}, "completed": {}}
            try:
                for group in TARGET_GROUPS:
                    partial["stage"] = group.name
                    started = perf_counter()
                    before = client.calls
                    fields, _ = await extract_group(PAPER_A, analysis_inputs(group), client, group,
                                                    analysis_config=AnalysisConfig(),
                                                    preparation_started=started)
                    if client.calls - before != 1:
                        raise RuntimeError("Unexpected analysis call count")
                    partial["workflow_request_counts"][group.name] = 1
                    partial["completed"][group.name] = {
                        "latency_including_pacing_seconds": round(perf_counter() - started, 3),
                        "fields": {name: {"status": field.status.value, "value": field.value,
                            "evidence": [{"id": item.evidence_id, "paper_id": item.result.paper_id,
                                          "filename": item.result.source_filename,
                                          "page": item.result.page_number, "chunk_id": item.result.chunk_id,
                                          "source_text": item.result.text} for item in field.evidence]}
                            for name, field in fields.items()}}

                partial["stage"] = "cross_paper_with_verification"
                started = perf_counter()
                before = client.calls
                cross_pool = pool(all_evidence=False)
                cross = await generate_cross_paper_answer(cross_pool, client, budget=CrossPaperConfig())
                if client.calls - before > 2:
                    raise RuntimeError("Unexpected cross-paper call count")
                partial["workflow_request_counts"]["cross_paper_with_verification"] = client.calls - before
                partial["completed"]["cross_paper"] = {
                    "latency_including_pacing_seconds": round(perf_counter() - started, 3),
                    "answer": cross.answer,
                    "response": None if cross.response is None else cross.response.model_dump(),
                    "decisions": [item.model_dump() for item in cross.decisions],
                    "resolved_claims": [_resolved_view(item) for item in prepare_cross_paper_claims(cross, cross_pool)],
                }

                partial["stage"] = "explicit_verification"
                started = perf_counter()
                before = client.calls
                decisions = await verify_claims(verification_claims(), client)
                if client.calls - before != 1:
                    raise RuntimeError("Unexpected verification call count")
                partial["workflow_request_counts"]["explicit_verification"] = 1
                partial["completed"]["explicit_verification"] = {
                    "latency_including_pacing_seconds": round(perf_counter() - started, 3),
                    "decisions": {key: value.model_dump() for key, value in decisions.items()},
                    "matches_expected": {key: decisions[key].status.value == expected
                                         for key, expected in EXPECTED["verification_statuses"].items()},
                }

                partial["stage"] = "synthesis_with_verification"
                started = perf_counter()
                before = client.calls
                synthesis_pool = pool(all_evidence=True)
                synthesis = await synthesize(synthesis_pool, client, budget=CrossPaperConfig())
                if client.calls - before > 2:
                    raise RuntimeError("Unexpected synthesis call count")
                partial["workflow_request_counts"]["synthesis_with_verification"] = client.calls - before
                partial["completed"]["synthesis"] = {
                    "latency_including_pacing_seconds": round(perf_counter() - started, 3),
                    "classifications": [item.classification.value for item in synthesis.findings],
                    "findings": [str(item) for item in synthesis.findings],
                    "resolved_claims": [[_resolved_view(view) for view in prepare_synthesis_claims(finding, synthesis)]
                                        for finding in synthesis.findings],
                }

                partial["stage"] = "pre_generation_abstention"
                before = client.calls
                one_paper = CrossPaperPool(EXPECTED["unanswerable_question"],
                    (PaperCandidates(PAPER_A, corpus()[:2]), PaperCandidates(PAPER_B, corpus()[2:])),
                    (corpus()[0],))
                cross_empty = await generate_cross_paper_answer(one_paper, client)
                synth_empty = await synthesize(one_paper, client)
                empty_fields, _ = await extract_group(PAPER_A,
                    {field.name: () for field in EXTRACTION_GROUPS[0].fields}, client,
                    EXTRACTION_GROUPS[0], analysis_config=AnalysisConfig(),
                    preparation_started=perf_counter())
                if client.calls != before:
                    raise RuntimeError("Abstention unexpectedly called provider")
                partial["completed"]["abstention"] = {
                    "zero_provider_calls": True, "cross_answer": cross_empty.answer,
                    "synthesis_classification": synth_empty.findings[0].classification.value,
                    "analysis_statuses": {name: field.status.value for name, field in empty_fields.items()},
                }
                partial["stage"] = "completed"
            except Exception as exc:
                partial["error_category"] = getattr(exc, "category", type(exc).__name__)
                raise
            finally:
                partial["request_count"] = client.calls
                partial["requests"] = client.records
                partial["pacing_wait_seconds"] = pacer.waits
                _save(partial)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--plan", action="store_true", help="Offline payload and token-reservation plan")
    options.add_argument("--live", action="store_true", help="Separately authorized live probe, at most seven requests")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(plan(), indent=2))
    else:
        asyncio.run(run_live())


if __name__ == "__main__":
    main()
