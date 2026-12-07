"""Prompt obligations and application-owned evidence rules after the live rejection."""

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scholarlens.core.analysis import (
    EXTRACTION_GROUPS, AnalysisConfig, _build_group_instructions,
    _grouped_messages, estimate_grouped_request_tokens, get_group_response_model,
    parse_grouped_response, select_grouped_evidence,
)
from scholarlens.core.cross_paper import (
    CROSS_PAPER_INSTRUCTIONS, CrossPaperConfig, CrossPaperResponse,
    build_cross_paper_messages, estimate_cross_paper_tokens, validate_cross_paper_response,
)
from scholarlens.core.generation import GenerationError
from scholarlens.core.synthesis import (
    INSTRUCTIONS as SYNTHESIS_INSTRUCTIONS, _messages as synthesis_messages,
    _tokens as synthesis_tokens, _validate as validate_synthesis,
)
from scripts.phase3c2_fixture import PAPER_A, pool
from scripts.validate_phase3c2_schemas import analysis_inputs


OBSERVED_INVALID = Path(__file__).parent / "fixtures" / "phase3c2_invalid_cross_response.json"


def test_cross_paper_prompt_states_uniqueness_scope_atomicity_and_context():
    text = " ".join(CROSS_PAPER_INSTRUCTIONS.split())
    assert "Within each paper side, cite an E ID at most once" in text
    assert "reused across distinct aspects" in text
    assert "one independently verifiable finding" in text
    assert "separate aspects" in text
    assert "support that side's claim" in text
    assert "material settings, populations, units, applicability limits" in text
    assert "Do not invent references" in text


def test_analysis_groups_preserve_material_conditions_and_insufficiency():
    definitions = {field.name: field for group in EXTRACTION_GROUPS for field in group.fields}
    assert "experimental conditions" in definitions["methodology"].instruction
    assert "experimental conditions" in definitions["dataset"].instruction
    assert "applicability limits" in definitions["key_results"].instruction
    assert "restricted applicability" in definitions["limitations"].instruction
    for group in EXTRACTION_GROUPS:
        text = _build_group_instructions(group)
        if group.name in {"technical_approach", "evaluation_outcomes"}:
            assert "materially limit" in text
            assert "do not infer absent conditions" in text
        assert "INSUFFICIENT_EVIDENCE" in text
    response = {name: {"status": "insufficient_evidence", "value": None, "evidence_ids": []}
                for name in (field.name for field in EXTRACTION_GROUPS[0].fields)}
    result = parse_grouped_response(json.dumps(response), (), EXTRACTION_GROUPS[0])
    assert all(field.status.value == "insufficient_evidence" and not field.evidence
               for field in result.values())


def test_exact_live_invalid_response_still_fails_core_validation():
    raw = OBSERVED_INVALID.read_text(encoding="utf-8")
    assert CrossPaperResponse.model_validate_json(raw).aspects
    with pytest.raises(GenerationError, match="structured-response validation error"):
        validate_cross_paper_response(raw, pool(all_evidence=False))


def valid_split_response():
    aspects = []
    for aspect, claims, anchors in (
        ("Indoor Cedar result",
         ("Indoor mean error decreased from 8 mm to 5 mm.",) * 2,
         ("mean position error was 8 mm before calibration and 5 mm after calibration",) * 2),
        ("Outdoor Dune setting",
         ("In shade, outdoor mean error after calibration was 7 mm.",
          "In direct sunlight, outdoor mean error after calibration was 11 mm."),
         ("mean position error after calibration was 7 mm",
          "mean position error after calibration was 11 mm")),
    ):
        aspects.append({"aspect": aspect, "sides": [
            {"paper_id": alias, "claim": claim,
             "evidence": [{"evidence_id": eid, "anchor": anchor}]}
            for alias, eid, claim, anchor in zip(("P1", "P2"), ("E1", "E2"), claims, anchors)
        ]})
    return {"aspects": aspects}


def test_separate_aspects_accept_evidence_reuse_with_exact_provenance():
    response = validate_cross_paper_response(json.dumps(valid_split_response()), pool(all_evidence=False))
    assert len(response.aspects) == 2
    assert [[side.evidence[0].evidence_id for side in aspect.sides] for aspect in response.aspects] == [
        ["E1", "E2"], ["E1", "E2"]]
    assert [result.chunk_id for result in pool(all_evidence=False).evidence] == ["a:p2:c1", "b:p2:c1"]


@pytest.mark.parametrize("change", ["unknown", "wrong_paper", "invalid_anchor", "duplicate_within_side"])
def test_split_response_still_rejects_invalid_references(change):
    response = copy.deepcopy(valid_split_response())
    ref = response["aspects"][0]["sides"][0]["evidence"][0]
    if change == "unknown":
        ref["evidence_id"] = "E99"
    elif change == "wrong_paper":
        ref["evidence_id"] = "E2"
    elif change == "invalid_anchor":
        ref["anchor"] = "invented source words"
    else:
        response["aspects"][0]["sides"][0]["evidence"].append(copy.deepcopy(ref))
    with pytest.raises(GenerationError, match="structured-response validation error"):
        validate_cross_paper_response(json.dumps(response), pool(all_evidence=False))


def test_synthesis_prompt_matches_its_existing_per_side_contract():
    text = SYNTHESIS_INSTRUCTIONS
    assert "at most once within one paper side" in text
    assert "different finding in another aspect" in text
    assert "independently verifiable" in text
    assert "Never claim a proven contradiction" in text
    assert "setting" in text
    invalid = {"findings": [{"aspect": "Synthetic result", "classification": "CONSENSUS",
        "context_differences": [], "sides": [
            {"paper_id": alias, "claim": "The paper reports an indoor result.",
             "evidence": [{"evidence_id": eid, "anchor": None}] * (2 if alias == "P1" else 1)}
            for alias, eid in (("P1", "E1"), ("P2", "E3"))]}]}
    with pytest.raises(GenerationError, match="structured-response validation error"):
        validate_synthesis(json.dumps(invalid), pool(all_evidence=True))


def test_revised_synthetic_prompts_still_fit_existing_core_budgets():
    model = "openai/gpt-oss-120b"
    analysis_budget = AnalysisConfig()
    for group in EXTRACTION_GROUPS:
        schema = get_group_response_model(group).model_json_schema()
        evidence = select_grouped_evidence(analysis_inputs(group), PAPER_A, schema, model,
                                           analysis_budget, group=group)
        assert evidence
        assert estimate_grouped_request_tokens(_grouped_messages(evidence, group), schema,
                                               model, analysis_budget) <= analysis_budget.safe_prompt_tokens
    cross_budget = CrossPaperConfig()
    assert estimate_cross_paper_tokens(build_cross_paper_messages(pool(all_evidence=False)),
                                       model) <= cross_budget.safe_prompt_tokens
    assert synthesis_tokens(synthesis_messages(pool(all_evidence=True)), model) <= cross_budget.safe_prompt_tokens
