"""Opt-in Qwen comparison using the unchanged Phase 3C synthetic corpus."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import httpx

from scholarlens.adapters.groq import GroqClient, GroqConfig
from scholarlens.core.analysis import (AnalysisConfig, EXTRACTION_GROUPS, _grouped_messages,
                                       extract_group, get_group_response_model, select_grouped_evidence)
from scholarlens.core.cross_paper import (CrossPaperConfig, CrossPaperResponse,
                                          build_cross_paper_messages, generate_cross_paper_answer)
from scholarlens.core.evidence_view import prepare_cross_paper_claims
from scholarlens.core.generation import GenerationError

from scripts.phase3c2_fixture import EXPECTED, PAPER_A, corpus, pool
from scripts.phase3c2a_pacing import OPERATING_TPM, TokenPacer, estimated_input_tokens
from scripts.validate_phase3c2_schemas import (COMPLETION_CEILING, MAX_INPUT_BYTES,
                                                CountedClient, _resolved_view, analysis_inputs)


MODEL = "qwen/qwen3.8-27b"
WORKFLOWS = ("cross_paper", "technical_approach", "evaluation_outcomes")
MAX_REQUESTS = 4  # Cross-paper generation plus verification, then two analysis groups.
ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"


def _selected(names: list[str]) -> tuple[str, ...]:
    if not names:
        return WORKFLOWS
    return tuple(name for name in WORKFLOWS if name in names)


def _input_for(name: str) -> tuple[list[dict[str, str]], dict]:
    if name == "cross_paper":
        return build_cross_paper_messages(pool(all_evidence=False)), CrossPaperResponse.model_json_schema()
    group = next(group for group in EXTRACTION_GROUPS if group.name == name)
    schema = get_group_response_model(group).model_json_schema()
    selected = select_grouped_evidence(analysis_inputs(group), PAPER_A, schema, MODEL,
                                       AnalysisConfig(), group=group)
    return _grouped_messages(selected, group), schema


def plan(names: list[str]) -> dict:
    selected = _selected(names)
    measurements = {}
    for name in selected:
        messages, schema = _input_for(name)
        message_bytes = sum(len(item["content"].encode("utf-8")) for item in messages)
        schema_bytes = len(json.dumps(schema).encode("utf-8"))
        estimate = estimated_input_tokens(messages, schema)
        measurements[name] = {"message_bytes": message_bytes, "original_schema_bytes": schema_bytes,
                              "estimated_input_tokens": estimate,
                              "reserved_tokens_per_initial_request": estimate + COMPLETION_CEILING}
    max_requests = sum(2 if name == "cross_paper" else 1 for name in selected)
    return {"model": MODEL, "reasoning_effort": "none", "temperature": 0.2,
            "structured_output_mode": "schema_aware", "workflows": selected,
            "max_requests": max_requests, "max_retries": 0,
            "completion_ceiling_per_request": COMPLETION_CEILING,
            "maximum_completion_allocation": max_requests * COMPLETION_CEILING,
            "input_byte_guard": MAX_INPUT_BYTES, "operating_tpm": OPERATING_TPM,
            "measurements": measurements,
            "note": "Bytes are measured locally. Input tokens are heuristic, not provider counts. "
                    "Generated follow-up verification is measured and guarded before dispatch."}


class QwenProbeClient(CountedClient):
    def __init__(self, adapter: GroqClient, pacer: TokenPacer, max_requests: int):
        super().__init__(adapter)
        self.pacer = pacer
        self.max_requests = max_requests

    async def generate(self, messages, *, response_schema=None):
        if self.calls >= self.max_requests:
            raise RuntimeError("Qwen probe request cap reached")
        input_bytes = sum(len(item["content"].encode("utf-8")) for item in messages)
        input_bytes += len(json.dumps(response_schema).encode("utf-8")) if response_schema else 0
        if input_bytes > MAX_INPUT_BYTES:
            raise RuntimeError("Qwen probe input byte cap reached")
        estimate = estimated_input_tokens(messages, response_schema)
        reserved = await self.pacer.reserve(messages, response_schema, COMPLETION_CEILING)
        try:
            return await super().generate(messages, response_schema=response_schema)
        finally:
            if self.records:
                record = self.records[-1]
                if record.get("request") == self.calls:
                    record["rate_headers"] = self.pacer.headers.copy()
                    record["reserved_tokens"] = reserved
                    if record["status"] == "completed":
                        usage = record.get("usage") or {}
                        self.pacer.reconcile_last(reported_total=usage.get("total_tokens"),
                                                  estimated_input=estimate)
                        record["reconciled_tokens"] = self.pacer.reservations[-1][1]


async def _run_workflow(name: str, client: QwenProbeClient) -> dict:
    if name == "cross_paper":
        evidence_pool = pool(all_evidence=False)
        result = await generate_cross_paper_answer(evidence_pool, client, budget=CrossPaperConfig())
        return {"answer": result.answer,
                "response": None if result.response is None else result.response.model_dump(),
                "decisions": [item.model_dump() for item in result.decisions],
                "resolved_claims": [_resolved_view(item) for item in prepare_cross_paper_claims(result, evidence_pool)]}
    group = next(group for group in EXTRACTION_GROUPS if group.name == name)
    fields, _ = await extract_group(PAPER_A, analysis_inputs(group), client, group,
                                    analysis_config=AnalysisConfig(), preparation_started=perf_counter())
    return {"fields": {field_name: {"status": field.status.value, "value": field.value,
                                    "evidence": [{"id": item.evidence_id,
                                                  "paper_id": item.result.paper_id,
                                                  "filename": item.result.source_filename,
                                                  "page": item.result.page_number,
                                                  "chunk_id": item.result.chunk_id,
                                                  "source_text": item.result.text}
                                                 for item in field.evidence]}
                       for field_name, field in fields.items()}}


async def run_live(names: list[str]) -> Path:
    selected = _selected(names)
    suffix = "-".join(selected)
    path = ARTIFACTS / f"phase3c2b-qwen-{suffix}.json"
    if path.exists():
        raise RuntimeError("Qwen comparison artifact already exists; preserving prior results")
    config = replace(GroqConfig.from_env(), model=MODEL, reasoning_effort="none",
                     max_completion_tokens=COMPLETION_CEILING, max_retries=0,
                     structured_output_mode="schema_aware")
    if config.temperature != 0.2:
        raise RuntimeError("Qwen probe requires the established 0.2 temperature")
    pacer = TokenPacer()
    report = {"model": MODEL, "config": {"temperature": config.temperature,
              "reasoning_effort": config.reasoning_effort, "completion_ceiling": COMPLETION_CEILING,
              "structured_output_mode": config.structured_output_mode},
              "fixture_expected": EXPECTED, "workflows": {}, "requests": [],
              "comparison_artifacts": ["phase3c2-live.json", "phase3c2a-revalidation.json"]}
    maximum = plan(names)["max_requests"]
    try:
        async with httpx.AsyncClient(event_hooks={"response": [pacer.observe_headers]}) as http:
            async with GroqClient(config, client=http) as adapter:
                client = QwenProbeClient(adapter, pacer, maximum)
                for name in selected:
                    before = client.calls
                    started = perf_counter()
                    try:
                        outcome = await _run_workflow(name, client)
                    except GenerationError as exc:
                        # Core validation failures are comparable observations;
                        # unrelated selected workflows may still be evaluated.
                        report["workflows"][name] = {"status": "application_rejected",
                                                    "error_category": type(exc).__name__}
                        if client.records and client.records[-1]["status"] == "failed":
                            break  # Transport/provider failures stop all requests.
                    except Exception as exc:
                        report["workflows"][name] = {"status": "failed",
                                                    "error_category": getattr(exc, "category", type(exc).__name__)}
                        break
                    else:
                        report["workflows"][name] = {"status": "application_valid", "result": outcome}
                    report["workflows"][name]["request_count"] = client.calls - before
                    report["workflows"][name]["latency_including_pacing_seconds"] = round(perf_counter() - started, 3)
                report["requests"] = client.records
                report["request_count"] = client.calls
    finally:
        report["pacing_wait_seconds"] = pacer.waits
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="Offline measurements only")
    mode.add_argument("--live", action="store_true", help="Separately authorized live Qwen probe")
    parser.add_argument("--workflow", action="append", choices=WORKFLOWS,
                        help="Select one or more; default is all in priority order")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(plan(args.workflow or []), indent=2))
    else:
        print(json.dumps({"artifact": str(asyncio.run(run_live(args.workflow or []))) }))


if __name__ == "__main__":
    main()
