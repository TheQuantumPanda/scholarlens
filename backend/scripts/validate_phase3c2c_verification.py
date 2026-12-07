"""Opt-in Qwen verification checks using only the saved synthetic result."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import httpx

from scholarlens.adapters.groq import GroqClient, GroqConfig
from scholarlens.core.analysis import AnalysisConfig, EXTRACTION_GROUPS, extract_group
from scholarlens.core.cross_paper import (CrossPaperConfig, CrossPaperGenerationResult,
                                          CrossPaperPool, PaperCandidates,
                                          build_claim_verifications, generate_cross_paper_answer,
                                          validate_cross_paper_response)
from scholarlens.core.evidence_view import prepare_cross_paper_claims, prepare_synthesis_claims
from scholarlens.core.generation import GenerationError
from scholarlens.core.synthesis import SynthesisResponse, _messages as synthesis_messages, synthesize
from scholarlens.core.verification import (build_verification_messages,
                                            build_verification_response_schema, verify_claims)

from scripts.compare_qwen_phase3c2b import MODEL, QwenProbeClient
from scripts.phase3c2_fixture import EXPECTED, PAPER_A, PAPER_B, corpus, pool
from scripts.phase3c2a_pacing import OPERATING_TPM, TokenPacer, estimated_input_tokens
from scripts.validate_phase3c2_schemas import (COMPLETION_CEILING, MAX_INPUT_BYTES,
                                                _resolved_view, comparison_verification_claims,
                                                verification_claims)


PROBES = ("saved_cross_verification", "explicit_verification", "synthesis", "abstention")
MAX_REQUESTS = 4  # One saved-cross verifier, one explicit verifier, up to two synthesis calls.
ROOT = Path(__file__).resolve().parents[2]
SAVED_QWEN = ROOT / "artifacts" / "phase3c2b-qwen-cross_paper-technical_approach-evaluation_outcomes.json"
ARTIFACTS = ROOT / "artifacts"


def selected(names: list[str]) -> tuple[str, ...]:
    if not names:
        return PROBES
    return tuple(name for name in PROBES if name in names)


def canonical_saved_claims(path: Path | None = None):
    """Use only saved generated text; resolve every identity through the core."""
    artifact = json.loads((path or SAVED_QWEN).read_text(encoding="utf-8"))
    if artifact.get("model") != MODEL or not isinstance(artifact.get("requests"), list):
        raise ValueError("Saved Qwen artifact is unavailable or malformed")
    requests = artifact["requests"]
    if not requests or requests[0].get("schema_title") != "CrossPaperResponse":
        raise ValueError("Saved Qwen cross-paper response is unavailable")
    raw = requests[0].get("content")
    if not isinstance(raw, str):
        raise ValueError("Saved Qwen cross-paper response is malformed")
    canonical_pool = pool(all_evidence=False)
    response = validate_cross_paper_response(raw, canonical_pool)
    claims = build_claim_verifications(response, canonical_pool)
    if len(claims) != 4:
        raise ValueError("Saved Qwen comparison does not have four valid claims")
    return canonical_pool, response, claims


def _size(messages, schema) -> dict[str, int]:
    message_bytes = sum(len(item["content"].encode("utf-8")) for item in messages)
    schema_bytes = len(json.dumps(schema).encode("utf-8"))
    return {"message_bytes": message_bytes, "original_schema_bytes": schema_bytes,
            "combined_bytes": message_bytes + schema_bytes,
            "estimated_input_tokens": estimated_input_tokens(messages, schema),
            "reserved_with_completion_ceiling": estimated_input_tokens(messages, schema) + COMPLETION_CEILING}


def plan(names: list[str], *, saved_path: Path | None = None) -> dict:
    chosen = selected(names)
    sizes = {}
    if "saved_cross_verification" in chosen:
        _, _, claims = canonical_saved_claims(saved_path)
        sizes["saved_cross_verification"] = _size(
            build_verification_messages(claims),
            build_verification_response_schema([claim.claim_key for claim in claims]),
        )
    if "explicit_verification" in chosen:
        cited = verification_claims()[:2]  # Third fixture claim has no evidence and is decided locally.
        sizes["explicit_verification"] = _size(
            build_verification_messages(cited),
            build_verification_response_schema([claim.claim_key for claim in cited]),
        )
    if "synthesis" in chosen:
        synthesis_pool = pool(all_evidence=True)
        sizes["synthesis"] = _size(synthesis_messages(synthesis_pool), SynthesisResponse.model_json_schema())
        proxy = comparison_verification_claims(all_evidence=True)
        sizes["synthesis_verification_proxy"] = _size(
            build_verification_messages(proxy),
            build_verification_response_schema([claim.claim_key for claim in proxy]),
        )
    maximum = sum({"saved_cross_verification": 1, "explicit_verification": 1,
                   "synthesis": 2, "abstention": 0}[name] for name in chosen)
    return {"model": MODEL, "reasoning_effort": "none", "temperature": 0.2,
            "probes": chosen, "maximum_requests": maximum, "max_retries": 0,
            "completion_ceiling_per_request": COMPLETION_CEILING,
            "maximum_completion_allocation": maximum * COMPLETION_CEILING,
            "input_byte_guard": MAX_INPUT_BYTES, "operating_tpm": OPERATING_TPM,
            "measurements": sizes,
            "note": "Bytes are measured locally; input tokens use the existing conservative heuristic. "
                    "Synthesis follow-up uses proxy claims here; actual claims are measured before dispatch."}


async def run_probe(name: str, client: QwenProbeClient, *, saved_path: Path) -> dict:
    if name == "saved_cross_verification":
        canonical_pool, response, claims = canonical_saved_claims(saved_path)
        decisions = await verify_claims(claims, client)
        generated = CrossPaperGenerationResult(canonical_pool.question, "", MODEL, "groq",
                                               canonical_pool.evidence, response, tuple(decisions.values()))
        views = prepare_cross_paper_claims(generated, canonical_pool)
        return {"claim_keys": [claim.claim_key for claim in claims],
                "decisions": {key: item.model_dump() for key, item in decisions.items()},
                "resolved_claims": [_resolved_view(view) for view in views]}
    if name == "explicit_verification":
        decisions = await verify_claims(verification_claims(), client)
        return {"decisions": {key: item.model_dump() for key, item in decisions.items()},
                "matches_expected": {key: decisions[key].status.value == expected
                                     for key, expected in EXPECTED["verification_statuses"].items()}}
    if name == "synthesis":
        result = await synthesize(pool(all_evidence=True), client, budget=CrossPaperConfig())
        return {"classifications": [item.classification.value for item in result.findings],
                "findings": [str(item) for item in result.findings],
                "resolved_claims": [[_resolved_view(view) for view in prepare_synthesis_claims(finding, result)]
                                    for finding in result.findings]}
    if name == "abstention":
        before = client.calls
        one_paper = CrossPaperPool(EXPECTED["unanswerable_question"],
            (PaperCandidates(PAPER_A, corpus()[:2]), PaperCandidates(PAPER_B, corpus()[2:])),
            (corpus()[0],))
        cross = await generate_cross_paper_answer(one_paper, client)
        synthesis = await synthesize(one_paper, client)
        empty, _ = await extract_group(PAPER_A,
            {field.name: () for field in EXTRACTION_GROUPS[0].fields}, client,
            EXTRACTION_GROUPS[0], analysis_config=AnalysisConfig(), preparation_started=perf_counter())
        if client.calls != before:
            raise RuntimeError("Pre-generation abstention unexpectedly called Groq")
        return {"zero_provider_calls": True, "cross_answer": cross.answer,
                "synthesis_classification": synthesis.findings[0].classification.value,
                "analysis_statuses": {key: field.status.value for key, field in empty.items()}}
    raise ValueError("Unknown probe")


async def run_live(names: list[str]) -> Path:
    chosen = selected(names)
    path = ARTIFACTS / f"phase3c2c-qwen-{'-'.join(chosen)}.json"
    if path.exists():
        raise RuntimeError("Targeted verification artifact already exists")
    proposal = plan(names)
    if proposal["maximum_requests"] > MAX_REQUESTS:
        raise RuntimeError("Targeted verification request cap exceeded")
    config = replace(GroqConfig.from_env(), model=MODEL, reasoning_effort="none",
                     max_completion_tokens=COMPLETION_CEILING, max_retries=0,
                     structured_output_mode="schema_aware")
    if config.temperature != 0.2:
        raise RuntimeError("Targeted Qwen probe requires temperature 0.2")
    pacer = TokenPacer()
    report = {"model": MODEL, "fixture_expected": EXPECTED,
              "saved_cross_artifact": SAVED_QWEN.name, "probes": {}, "requests": []}
    try:
        async with httpx.AsyncClient(event_hooks={"response": [pacer.observe_headers]}) as http:
            async with GroqClient(config, client=http) as adapter:
                client = QwenProbeClient(adapter, pacer, proposal["maximum_requests"])
                for name in chosen:
                    before = client.calls
                    started = perf_counter()
                    if name == "abstention":
                        result = await run_probe(name, client, saved_path=SAVED_QWEN)
                        report["probes"][name] = {"status": "application_valid", "result": result,
                            "request_count": client.calls - before,
                            "latency_including_pacing_seconds": round(perf_counter()-started, 3)}
                        continue
                    try:
                        result = await run_probe(name, client, saved_path=SAVED_QWEN)
                    except GenerationError as exc:
                        entry = {"status": "application_rejected", "error_category": type(exc).__name__}
                        if hasattr(exc, "diagnostics"):
                            entry["provider_diagnostics"] = exc.diagnostics
                        report["probes"][name] = entry
                        if client.records and client.records[-1]["status"] == "failed":
                            break  # Provider and transport errors stop all requests.
                    except Exception as exc:
                        entry = {"status": "failed",
                                 "error_category": getattr(exc, "category", type(exc).__name__)}
                        if hasattr(exc, "diagnostics"):
                            entry["provider_diagnostics"] = exc.diagnostics
                        report["probes"][name] = entry
                        break
                    else:
                        report["probes"][name] = {"status": "application_valid", "result": result}
                    report["probes"][name]["request_count"] = client.calls - before
                    report["probes"][name]["latency_including_pacing_seconds"] = round(perf_counter()-started, 3)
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
    mode.add_argument("--plan", action="store_true", help="Offline size and request plan")
    mode.add_argument("--live", action="store_true", help="Separately authorized Qwen requests")
    parser.add_argument("--probe", action="append", choices=PROBES,
                        help="Select one or more; default is all in priority order")
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(plan(args.probe or []), indent=2))
    else:
        print(json.dumps({"artifact": str(asyncio.run(run_live(args.probe or [])))}))


if __name__ == "__main__":
    main()
