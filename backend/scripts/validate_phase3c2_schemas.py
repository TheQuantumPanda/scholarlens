"""Opt-in live schema and synthetic-evidence check. No private papers or PDFs."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from scholarlens.adapters.groq import GroqClient, GroqConfig
from scholarlens.core.analysis import (
    AnalysisConfig, EXTRACTION_GROUPS, _grouped_messages, extract_group,
    get_group_response_model, select_grouped_evidence,
)
from scholarlens.core.cross_paper import (
    CrossPaperConfig, CrossPaperPool, PaperCandidates, CrossPaperResponse,
    build_cross_paper_messages, generate_cross_paper_answer,
)
from scholarlens.core.evidence_view import prepare_cross_paper_claims, prepare_synthesis_claims
from scholarlens.core.generation import assign_evidence_ids
from scholarlens.core.synthesis import SynthesisResponse, _messages as synthesis_messages, synthesize
from scholarlens.core.verification import (
    ClaimVerification, VerificationEvidence, VerificationResponse,
    build_verification_messages, verify_claims,
)

from scripts.phase3c2_fixture import EXPECTED, PAPER_A, PAPER_B, corpus, pool


MAX_CALLS = 8
COMPLETION_CEILING = 2048  # smoke-only; production default remains 4096
MAX_INPUT_BYTES = 12000  # message content plus original schema JSON, before HTTP
REPORT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "phase3c2-live.json"


def analysis_inputs(group):
    records = corpus()
    selected = records[:1] if group.name != "evaluation_outcomes" else records[:2]
    return {field.name: selected for field in group.fields}


def verification_claims() -> tuple[ClaimVerification, ...]:
    a = corpus()[1]
    return (
        ClaimVerification("supported-indoor", PAPER_A,
                          "In Paper A's indoor Cedar trials, calibration reduced mean position error from 8 mm to 5 mm.",
                          ("E1",), (VerificationEvidence("E1", a.text),)),
        ClaimVerification("unsupported-zero-error", PAPER_A,
                          EXPECTED["unsupported_claim"],
                          ("E1",), (VerificationEvidence("E1", a.text),)),
        ClaimVerification("missing-battery", PAPER_A,
                          "The tracker battery lasted ten hours.", (), ()),
    )


def comparison_verification_claims(*, all_evidence: bool) -> tuple[ClaimVerification, ...]:
    records = corpus()
    selected = records if all_evidence else (records[1], records[3])
    return tuple(ClaimVerification(
        f"proxy-{index}", record.paper_id,
        f"The synthetic paper reports: {record.text.split('.')[-2].strip()[:120]}.",
        (f"E{index}",), (VerificationEvidence(f"E{index}", record.text),),
    ) for index, record in enumerate(selected, 1))


def _size(messages, schema) -> dict[str, int]:
    return {
        "message_utf8_bytes": sum(len(item["content"].encode("utf-8")) for item in messages),
        "original_schema_json_bytes": len(json.dumps(schema).encode("utf-8")),
    }


def _resolved_view(view) -> dict:
    return {
        "claim": view.claim, "status": view.status, "paper_id": view.paper_id,
        "aspect": view.aspect,
        "evidence": [{"id": item.evidence_id, "paper_id": item.result.paper_id,
                      "filename": item.result.source_filename, "page": item.result.page_number,
                      "chunk_id": item.result.chunk_id, "source_text": item.result.text}
                     if item.result is not None else {"id": item.evidence_id, "invalid_reference": True}
                     for item in view.evidence],
    }


def _write_report(data: dict) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"report_path": str(REPORT_PATH), "request_count": data["request_count"],
                      "machine_checks": data.get("machine_checks")}, default=str))


def plan() -> dict:
    """Measure local text/schema bytes only; these are not provider tokens."""
    a = AnalysisConfig()
    groups = {}
    for group in EXTRACTION_GROUPS:
        schema = get_group_response_model(group).model_json_schema()
        selected = select_grouped_evidence(analysis_inputs(group), PAPER_A, schema,
                                           "openai/gpt-oss-120b", a, group=group)
        groups[group.name] = _size(_grouped_messages(selected, group), schema)
    cross = pool(all_evidence=False)
    synth = pool(all_evidence=True)
    sizes = {
        **groups,
        "cross_paper": _size(build_cross_paper_messages(cross), CrossPaperResponse.model_json_schema()),
        "cross_paper_verification": _size(build_verification_messages(comparison_verification_claims(all_evidence=False)),
                                          VerificationResponse.model_json_schema()),
        "explicit_verification": _size(build_verification_messages(verification_claims()[:2]),
                                       VerificationResponse.model_json_schema()),
        "synthesis": _size(synthesis_messages(synth), SynthesisResponse.model_json_schema()),
        "synthesis_verification": _size(build_verification_messages(comparison_verification_claims(all_evidence=True)),
                                        VerificationResponse.model_json_schema()),
    }
    return {"maximum_requests": MAX_CALLS, "max_retries": 0,
            "completion_ceiling_per_request": COMPLETION_CEILING,
            "maximum_completion_allocation": MAX_CALLS * COMPLETION_CEILING,
            "maximum_message_plus_schema_bytes_per_request": MAX_INPUT_BYTES,
            "input_measurements": sizes,
            "input_measurement_note": "Initial prompt measurements and follow-up verification proxies. UTF-8 message and original schema bytes; not wire bytes or token counts. Generated follow-up claims vary; the 12000-byte guard applies before every call."}


class CountedClient:
    """Small smoke-only guard around the real Groq adapter."""

    def __init__(self, adapter: GroqClient):
        self.adapter = adapter
        self.provider_id = adapter.provider_id
        self.model_id = adapter.model_id
        self.calls = 0
        self.records: list[dict] = []

    async def generate(self, messages, *, response_schema=None):
        if self.calls >= MAX_CALLS:
            raise RuntimeError("Phase 3C.2 live request cap reached")
        if sum(len(item["content"].encode("utf-8")) for item in messages) + (len(json.dumps(response_schema).encode("utf-8")) if response_schema else 0) > MAX_INPUT_BYTES:
            raise RuntimeError("Phase 3C.2 input byte cap reached")
        self.calls += 1  # count an attempted HTTP call even if it fails
        started = perf_counter()
        try:
            content = await self.adapter.generate(messages, response_schema=response_schema)
        except Exception as exc:
            record = {"request": self.calls, "status": "failed",
                      "error_category": getattr(exc, "category", type(exc).__name__)}
            diagnostics = getattr(exc, "diagnostics", None)
            if isinstance(diagnostics, dict) and diagnostics:
                record["provider_diagnostics"] = diagnostics
            self.records.append(record)
            raise
        usage = self.adapter.last_usage
        self.records.append({
            "request": self.calls, "status": "completed", "latency_seconds": round(perf_counter() - started, 3),
            "schema_title": response_schema.get("title") if response_schema else None,
            "usage": None if usage is None else vars(usage),
            "content": content,  # synthetic only; retained in the printed review record
        })
        return content


async def run_live() -> None:
    if REPORT_PATH.exists() or REPORT_PATH.is_symlink():
        raise RuntimeError("Phase 3C.2 report already exists; preserving prior results")
    config = replace(GroqConfig.from_env(), max_retries=0,
                     max_completion_tokens=COMPLETION_CEILING,
                     structured_output_mode="schema_aware")
    if config.model != "openai/gpt-oss-120b" or config.temperature != 0.2 or config.reasoning_effort != "low":
        raise RuntimeError("Expected GPT-OSS 120B, temperature 0.2, low reasoning effort")
    async with GroqClient(config) as adapter:
        client = CountedClient(adapter)
        try:
            analysis = {}
            workflow_counts = {}
            for group in EXTRACTION_GROUPS:
                before_group = client.calls
                fields, _ = await extract_group(
                    PAPER_A, analysis_inputs(group), client, group,
                    analysis_config=AnalysisConfig(), preparation_started=perf_counter(),
                )
                analysis.update({name: {
                    "status": field.status.value, "value": field.value,
                    "evidence": [{"id": item.evidence_id, "paper_id": item.result.paper_id,
                                  "filename": item.result.source_filename,
                                  "page": item.result.page_number,
                                  "chunk_id": item.result.chunk_id, "source_text": item.result.text}
                                 for item in field.evidence],
                } for name, field in fields.items()})
                workflow_counts[group.name] = client.calls - before_group
                if workflow_counts[group.name] != 1:
                    raise RuntimeError("Unexpected grouped-analysis request count")

            cross_pool = pool(all_evidence=False)
            before_cross = client.calls
            cross = await generate_cross_paper_answer(cross_pool, client, budget=CrossPaperConfig())
            workflow_counts["cross_paper_with_verification"] = client.calls - before_cross
            if workflow_counts["cross_paper_with_verification"] > 2:
                raise RuntimeError("Unexpected cross-paper request count")
            cross_views = prepare_cross_paper_claims(cross, cross_pool)
            before_verification = client.calls
            decisions = await verify_claims(verification_claims(), client)
            workflow_counts["explicit_verification"] = client.calls - before_verification
            if workflow_counts["explicit_verification"] != 1:
                raise RuntimeError("Unexpected explicit-verification request count")
            synthesis_pool = pool(all_evidence=True)
            before_synthesis = client.calls
            synthesis = await synthesize(synthesis_pool, client, budget=CrossPaperConfig())
            workflow_counts["synthesis_with_verification"] = client.calls - before_synthesis
            if workflow_counts["synthesis_with_verification"] > 2:
                raise RuntimeError("Unexpected synthesis request count")
            synthesis_views = [prepare_synthesis_claims(finding, synthesis) for finding in synthesis.findings]

            # Core paths that must abstain before generation.
            before = client.calls
            one_paper = CrossPaperPool(EXPECTED["unanswerable_question"],
                (PaperCandidates(PAPER_A, corpus()[:2]), PaperCandidates(PAPER_B, corpus()[2:])),
                (corpus()[0],))
            cross_abstention = await generate_cross_paper_answer(one_paper, client)
            synthesis_abstention = await synthesize(one_paper, client)
            empty_fields, _ = await extract_group(PAPER_A,
                {field.name: () for field in EXTRACTION_GROUPS[0].fields}, client,
                EXTRACTION_GROUPS[0], analysis_config=AnalysisConfig(),
                preparation_started=perf_counter())
            assert client.calls == before
            assert all(field.status.value == "insufficient_evidence" for field in empty_fields.values())

            machine_checks = {
                "analysis_missing_fields": all(analysis[name]["status"] == "insufficient_evidence"
                                               for name in EXPECTED["analysis_insufficient_fields"]),
                "analysis_provenance": all(item["paper_id"] == PAPER_A and item["filename"] == "synthetic-cedar-a.pdf"
                                           and item["source_text"] in {record.text for record in corpus()[:2]}
                                           for field in analysis.values() for item in field["evidence"]),
                "explicit_verification": all(decisions[key].status.value == expected
                                             for key, expected in EXPECTED["verification_statuses"].items()),
                "abstention_no_call": client.calls == before,
            }
            _write_report({
                "fixture_expected": EXPECTED,
                "machine_checks": machine_checks,
                "semantic_review_note": "Compare observed claims and values with fixture facts manually; valid JSON and IDs are not factual proof.",
                "analysis": analysis,
                "cross_paper": {"answer": cross.answer, "response": None if cross.response is None else cross.response.model_dump(),
                                "decisions": [item.model_dump() for item in cross.decisions],
                                "resolved_claims": [_resolved_view(item) for item in cross_views]},
                "explicit_verification": {key: item.model_dump() for key, item in decisions.items()},
                "synthesis": {"classifications": [item.classification.value for item in synthesis.findings],
                              "findings": [str(item) for item in synthesis.findings],
                              "resolved_claims": [[_resolved_view(item) for item in views] for views in synthesis_views]},
                "abstention": {"zero_extra_provider_calls": client.calls == before,
                               "cross_answer": cross_abstention.answer,
                               "synthesis_classification": synthesis_abstention.findings[0].classification.value},
                "request_count": client.calls, "requests": client.records,
                "workflow_request_counts": workflow_counts,
            })
        except Exception:
            _write_report({"request_count": client.calls, "requests": client.records,
                           "error_note": "The affected probe stopped after a failure."})
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--plan", action="store_true", help="Print offline size and request-budget plan")
    options.add_argument("--live", action="store_true", help="Make at most eight live Groq requests; separate authorization required")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(plan(), indent=2))
    else:
        asyncio.run(run_live())


if __name__ == "__main__":
    main()
