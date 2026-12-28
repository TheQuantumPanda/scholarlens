import pytest

from scholarlens.phase6c5_scoring import (_assessment_projection, _claim_texts, _digest, _review_answer,
    _units, calculate_metrics, validate_scores)

_OUT_A = "out-" + _digest((7, "synthetic-eval", "TXT-01", "B", "res-a", "d-a"))[:20]
_OUT_B = "out-" + _digest((7, "synthetic-eval", "UNA-01", "A", "res-b", "d-b"))[:20]


def _packet_mapping():
    packet = {"benchmark_fingerprints": {"cases": "f"}, "outputs": [
        {"blinded_output_id": _OUT_A, "output_digest": "d-a", "answer": {"answer": {
            "findings": [{"finding": "Claim one.", "scientific_conditions": [], "relevant_limitations": []},
                         {"finding": "Claim one.", "scientific_conditions": [], "relevant_limitations": []}] }},
            "reference": {"required_findings": [{"finding_id": "F-1"}],
                "visual_dependent_finding_ids": [], "relationships": None}},
        {"blinded_output_id": _OUT_B, "output_digest": "d-b", "answer": {
            "findings": [], "conditions": [], "limitations": [], "relationship_propositions": [], "abstain": True},
            "reference": {"required_findings": [{"finding_id": "F-1"}],
                "visual_dependent_finding_ids": [], "relationships": None}},
    ]}
    mapping = {"seed": 7, "experiment_id": "synthetic-eval", "benchmark_fingerprints": {"cases": "f"}, "benchmark_case_ids": ["TXT-01", "UNA-01"], "outputs": [
        {"blinded_output_id": _OUT_A, "result_identity": "res-a", "result_digest": "d-a", "case_id": "TXT-01", "configuration": "B", "category": "text_qa"},
        {"blinded_output_id": _OUT_B, "result_identity": "res-b", "result_digest": "d-b", "case_id": "UNA-01", "configuration": "A", "category": "unanswerable"},
    ]}
    for item in packet["outputs"]:
        item["answer_digest"] = _digest(item["answer"])
    for item in mapping["outputs"]:
        item["review_answer_digest"] = packet["outputs"][0 if item["blinded_output_id"] == _OUT_A else 1]["answer_digest"]
    return packet, mapping


def _rows():
    packet, _ = _packet_mapping()
    rows = [
        {"blinded_output_id": _OUT_A, "case_id": "TXT-01", "assessment_unit_id": "required:F-1",
         "dimension": "finding_correctness", "applicability": "applicable", "score": "1", "rationale": "", "reviewer": "R"},
        {"blinded_output_id": _OUT_A, "case_id": "TXT-01", "assessment_unit_id": "case:completeness",
         "dimension": "completeness", "applicability": "applicable", "score": "0.5", "rationale": "", "reviewer": "R"},
        {"blinded_output_id": _OUT_A, "case_id": "TXT-01", "assessment_unit_id": "grounding:" + _digest("Claim one.")[:16],
         "dimension": "evidence_grounding", "assessment_unit_text": "Claim one.", "applicability": "applicable", "score": "1", "rationale": "", "reviewer": "R"},
        {"blinded_output_id": _OUT_A, "case_id": "TXT-01", "assessment_unit_id": "citation:" + _digest("Claim one.")[:16],
         "dimension": "citation_accuracy", "assessment_unit_text": "Claim one.", "applicability": "applicable", "score": "1", "rationale": "", "reviewer": "R"},
        {"blinded_output_id": _OUT_A, "case_id": "TXT-01", "assessment_unit_id": "claim:" + _digest("Claim one.")[:16],
         "dimension": "unsupported_claim", "assessment_unit_text": "Claim one.",
         "applicability": "applicable", "score": "0", "rationale": "", "reviewer": "R"},
        {"blinded_output_id": _OUT_B, "case_id": "UNA-01", "assessment_unit_id": "required:F-1",
         "dimension": "finding_correctness", "applicability": "applicable", "score": "0", "rationale": "", "reviewer": "R"},
        {"blinded_output_id": _OUT_B, "case_id": "UNA-01", "assessment_unit_id": "case:completeness",
         "dimension": "completeness", "applicability": "applicable", "score": "0", "rationale": "", "reviewer": "R"},
        {"blinded_output_id": _OUT_B, "case_id": "UNA-01", "assessment_unit_id": "case:evidence_grounding",
         "dimension": "evidence_grounding", "applicability": "not_applicable", "score": "", "rationale": "", "reviewer": "R"},
        {"blinded_output_id": _OUT_B, "case_id": "UNA-01", "assessment_unit_id": "case:citation_accuracy",
         "dimension": "citation_accuracy", "applicability": "not_applicable", "score": "", "rationale": "", "reviewer": "R"},
        {"blinded_output_id": _OUT_B, "case_id": "UNA-01", "assessment_unit_id": "claim:zero-denominator",
         "dimension": "unsupported_claim", "applicability": "not_applicable", "score": "", "rationale": "", "reviewer": "R"},
        {"blinded_output_id": _OUT_B, "case_id": "UNA-01", "assessment_unit_id": "case:abstention",
         "dimension": "abstention_accuracy", "applicability": "applicable", "score": "1", "rationale": "", "reviewer": "R"},
    ]
    for row in rows:
        if row["score"]:
            row["rationale"] = "Synthetic human rationale."
    return rows


def assert_response_roundtrip(response, *, case_id: str, category: str, configuration: str):
    """Exercise the same canonical projection through packet, validation and metrics."""
    raw = response.model_dump(mode="json") if hasattr(response, "model_dump") else response
    projected = _review_answer(raw)
    assert _assessment_projection(raw)["assessment_claims"] == projected["assessment_claims"]
    fingerprints = {"synthetic": "fixture-v1"}
    result_id = f"result-{case_id}-{configuration}"
    result_digest = _digest({"result_identity": result_id, "response": raw})
    seed, experiment_id = 17, "typed-response-roundtrip"
    blinded = "out-" + _digest((seed, experiment_id, case_id, configuration, result_id, result_digest))[:20]
    relationships = {"relationships": [{"relationship_id": "rel-1"}]} if category in {
        "cross_paper_qa", "research_synthesis"} else None
    case = {"case_id": case_id, "category": category, "atomic_required_findings": [],
        "visual_dependent_finding_ids": [], "scientific_relationship_annotations": relationships}
    packet = {"benchmark_fingerprints": fingerprints, "outputs": [{"blinded_output_id": blinded,
        "answer_digest": _digest(projected), "answer": projected, "reference": {
            "required_findings": [], "visual_dependent_finding_ids": [],
            "relationships": relationships.get("relationships") if relationships else None}}]}
    mapping = {"seed": seed, "experiment_id": experiment_id, "benchmark_fingerprints": fingerprints,
        "benchmark_case_ids": [case_id], "outputs": [{"blinded_output_id": blinded, "case_id": case_id,
            "configuration": configuration, "category": category, "result_identity": result_id,
            "result_digest": result_digest, "review_answer_digest": _digest(projected)}]}
    rows = _units(case, raw, blinded, configuration)
    for row in rows:
        if row["applicability"] == "applicable":
            row.update(score="1", rationale="Synthetic manual assessment.", reviewer="R")
    progress = validate_scores(rows, packet, mapping, require_complete=True)
    assert progress["complete"]
    metrics = calculate_metrics(rows, packet, mapping, [{"case_id": case_id, "configuration": configuration,
        "state": "completed", "accounting": {"events": []}}])
    assert metrics["metrics"]
    if configuration == "A":
        assert all(row["applicability"] == "not_applicable" for row in rows
            if row["dimension"] in {"evidence_grounding", "citation_accuracy"})
    return projected, metrics


def test_score_validation_deduplicates_claim_units_and_keeps_n_a_and_missing_distinct():
    packet, mapping = _packet_mapping()
    rows = _rows()
    # Each output must carry its own grounded/citation fields and explicit zero-claim unit.
    progress = validate_scores(rows, packet, mapping)
    assert progress["complete"]
    assert progress["missing_units"] == 0
    assert progress["scored_units"] == 8
    rows.append(rows[0].copy())
    with pytest.raises(ValueError, match="duplicate assessment"):
        validate_scores(rows, packet, mapping)


def test_score_validation_rejects_wrong_result_digest_and_a_grounding_applicability():
    packet, mapping = _packet_mapping()
    mapping["outputs"][0]["result_digest"] = "changed"
    with pytest.raises(ValueError, match="result binding"):
        validate_scores(_rows(), packet, mapping)
    packet, mapping = _packet_mapping()
    rows = _rows()
    rows[7]["applicability"] = "applicable"
    with pytest.raises(ValueError, match="invalid applicability assignment"):
        validate_scores(rows, packet, mapping)
    packet, mapping = _packet_mapping()
    packet["outputs"][0]["answer"]["answer"]["findings"][0]["finding"] = "Changed after mapping."
    with pytest.raises(ValueError, match="answer digest"):
        validate_scores(_rows(), packet, mapping)


def test_score_validation_reports_incomplete_without_zero_filling():
    packet, mapping = _packet_mapping()
    rows = _rows()[:-1]
    progress = validate_scores(rows, packet, mapping)
    assert not progress["complete"]
    assert progress["missing_units"] == 1
    with pytest.raises(ValueError, match="assessment units are missing"):
        validate_scores(rows, packet, mapping, require_complete=True)


def test_metric_arithmetic_uses_unweighted_units_and_keeps_operational_failure_visible():
    packet, mapping = _packet_mapping()
    metrics = calculate_metrics(_rows(), packet, mapping, [
        {"state": "completed"}, {"state": "unknown"}])
    by_key = {(m["aggregation"], m["group"], m["dimension"]): m for m in metrics["metrics"]}
    assert by_key[("experiment", "all", "finding_correctness")]["numerator"] == 1
    assert by_key[("experiment", "all", "finding_correctness")]["denominator"] == 2
    assert by_key[("experiment", "all", "finding_correctness")]["mean"] == 0.5
    assert by_key[("experiment", "all", "unsupported_claim")]["mean"] == 0
    assert metrics["operational"]["outcome_counts"] == {"completed": 1, "unknown": 1}


def test_additional_substantive_claim_can_be_added_as_its_own_scoring_unit():
    packet, mapping = _packet_mapping()
    packet_out = packet["outputs"][0]
    packet_out["answer"]["answer"]["findings"].append({"finding": "A separate additional assertion.",
        "scientific_conditions": [], "relevant_limitations": []})
    digest = _digest(packet_out["answer"])
    packet_out["answer_digest"] = digest
    mapping["outputs"][0]["review_answer_digest"] = digest
    row = {"blinded_output_id": _OUT_A, "case_id": "TXT-01",
        "assessment_unit_id": "claim:" + _digest("A separate additional assertion.")[:16],
        "dimension": "unsupported_claim", "assessment_unit_text": "A separate additional assertion.",
        "applicability": "applicable", "score": "1", "rationale": "Unsupported by the scoped corpus.",
        "reviewer": "R"}
    progress = validate_scores([row], packet, mapping)
    assert progress["received_units"] == 1
    metrics = calculate_metrics([row], packet, mapping, [])
    metric = next(item for item in metrics["metrics"]
        if item["aggregation"] == "experiment" and item["dimension"] == "unsupported_claim")
    assert metric["numerator"] == 1 and metric["denominator"] == 1


def test_review_projection_keeps_scientific_citations_but_hides_internal_and_verdict_fields():
    projected = _review_answer({"status": "answered", "answer": {"contract_version": "grounded-qa-v2",
        "question": "What happened?", "paper_ids": ["P1"], "task_kind": "single_paper",
        "completeness": "complete", "covered_paper_ids": ["P1"], "findings": [{"finding_id": "f1",
            "paper_id": "P1", "text": "A result.", "citations": [{"alias": "E1", "evidence_id": "ev-1",
                "evidence": {"original_text": "Source passage."}}], "scientific_conditions": [],
            "relevant_limitations": []}], "relationships": []}, "workflow_identity": "private", "usage": {"total_tokens": 4}})
    assert projected["answer"]["findings"][0]["citations"][0]["evidence_id"] == "ev-1"
    assert _claim_texts(projected) == ("A result. [scientific context: P1]",)
    assert "workflow_identity" not in str(projected) and "eligible_for_conclusion" not in str(projected)


def test_schema_projection_ignores_cited_table_cells_and_keeps_a_relationships_and_positions():
    grounded = {"answer": {"findings": [{"finding": "Accuracy improved.", "scientific_conditions": [],
        "relevant_limitations": []}]}, "citations": [{"evidence": {"cells": [
            {"header": "Metric", "text": "91.2%"}]}}]}
    assert _claim_texts(grounded) == ("Accuracy improved.",)
    no_evidence = {"findings": ["A finding."], "conditions": ["Only cohort A"],
        "limitations": ["Small sample"], "relationship_propositions": ["Paper X differs from Paper Y"],
        "abstain": False}
    claims = _claim_texts(no_evidence)
    assert any("Paper X differs" in item for item in claims)
    assert all("Only cohort A" in item and "Small sample" in item for item in claims)
    synthesis = {"research_problem_contributions": {"synthesis": None, "per_paper_positions": [
        {"paper_id": "P1", "position": "1 mM response", "conditions": [], "limitations": []}]},
        **{key: {"synthesis": None, "per_paper_positions": []} for key in (
            "methodology", "evaluation_results", "limitations", "research_gaps_future_directions")}}
    assert any("P1" in item and "1 mM" in item for item in _claim_texts(synthesis))


def test_scientific_context_and_case_sensitive_units_remain_distinct_scoring_units():
    case = {"case_id": "SYN", "category": "research_synthesis", "atomic_required_findings": []}
    response = {"findings": [
        {"finding": "Response was 1 mM.", "paper_id": "P1", "scientific_conditions": ["treated"], "relevant_limitations": []},
        {"finding": "Response was 1 mM.", "paper_id": "P2", "scientific_conditions": ["treated"], "relevant_limitations": []},
        {"finding": "Response was 1 MM.", "paper_id": "P1", "scientific_conditions": ["treated"], "relevant_limitations": []},
        {"finding": "Response was 1 mM.", "paper_id": "P1", "scientific_conditions": ["control"], "relevant_limitations": []}],
        "relationships": [{"text": "P1 agrees with P2", "kind": "agreement"}]}
    units = _units(case, {"candidate": response}, "out-test", "C")
    claims = [unit for unit in units if unit["assessment_unit_id"].startswith("claim:")]
    assert len(claims) == 5  # four distinct scientific findings plus the relationship proposition


def test_finalized_projection_scores_answer_claims_and_excludes_verification_judgments():
    snapshot = {"semantic_identity": "a" * 64, "workflow_type": "research_synthesis", "findings": [{"candidate": {
        "candidate_id": "c" * 64,
        "original_text": "Improvement was observed.", "paper_id": "P1",
        "scientific_conditions": ["under condition X"], "relevant_limitations": ["small cohort"],
        "cited_evidence": [{"evidence": {"cells": [{"text": "source-only cell"}]}}]},
        "scientific_outcome": "supported", "eligible_for_conclusion": True}],
        "relationships": [{"proposition_ids": ["p" * 64], "candidate": {"candidate_id": "d" * 64, "relationship_id": "rel-1",
            "proposition": {"text": "P1 agrees with P2",
            "scientific_scope": "matching tasks"}}}],
        "synthesis": {"positions": [], "conclusions": [
            {"source_id": "p" * 64, "aspect_id": "evaluation_results", "finding_ids": [],
                "paper_ids": ["P1", "P2"], "classification": "consensus",
                "scientific_scope": "P1 agrees with P2", "relationship_kind": "agreement"},
            {"source_id": "independent-conclusion", "aspect_id": "evaluation_results", "finding_ids": [],
                "paper_ids": ["P1", "P2"], "classification": "potential_disagreement",
                "scientific_scope": "A distinct cross-paper conclusion.", "relationship_kind": "contextual_difference"}]},
        "semantic_status": "supported", "withheld": False}
    projected = _review_answer(snapshot)
    claims = _claim_texts(projected)
    assert len(projected["assessment_claims"]) == 3
    assert any("Improvement was observed." in item and "small cohort" in item and "P1" in item for item in claims)
    assert any("P1 agrees with P2" in item for item in claims)
    assert any("A distinct cross-paper conclusion." in item for item in claims)
    assert "source-only cell" not in claims
    assert "scientific_outcome" not in str(projected) and "eligible_for_conclusion" not in str(projected)


def test_manual_a_claim_unit_uses_whitespace_normalization_without_grounding_or_citation(tmp_path):
    packet, mapping = _packet_mapping()
    mapping["outputs"][1]["configuration"] = "A"
    answer = {"findings": ["Expanded   statement."], "conditions": [], "limitations": [],
        "relationship_propositions": [], "abstain": False, "abstention_reason": None}
    packet["outputs"][1]["answer"] = answer
    digest = _digest(answer)
    packet["outputs"][1]["answer_digest"] = digest
    mapping["outputs"][1]["review_answer_digest"] = digest
    claim_text = "Expanded statement."
    row = {"blinded_output_id": _OUT_B, "case_id": "UNA-01",
        "assessment_unit_id": "claim:" + _digest(claim_text)[:16], "dimension": "unsupported_claim",
        "assessment_unit_text": claim_text, "applicability": "applicable", "score": "",
        "rationale": "", "reviewer": ""}
    progress = validate_scores([row], packet, mapping)
    assert progress["received_units"] == 1


def test_manual_claim_validation_uses_generated_answer_only_and_keeps_case_sensitive_metric_units():
    packet, mapping = _packet_mapping()
    packet_output = packet["outputs"][0]
    packet_output["answer"]["assessment_claims"] = [{"claim_id": _digest("Temperature was 40 °C.")[:16],
        "text": "Temperature was 40 °C.", "display_text": "Temperature was 40 °C.", "context": [],
        "citation": {"evidence": {"cells": [{"text": "SOURCE-ONLY TABLE CELL"}]}},
        "source_identity": None}]
    packet_output["answer_digest"] = _digest(packet_output["answer"])
    mapping["outputs"][0]["review_answer_digest"] = packet_output["answer_digest"]
    source_only = {"blinded_output_id": _OUT_A, "case_id": "TXT-01",
        "assessment_unit_id": "claim:" + _digest("SOURCE-ONLY TABLE CELL")[:16],
        "dimension": "unsupported_claim", "assessment_unit_text": "SOURCE-ONLY TABLE CELL",
        "applicability": "applicable", "score": "1", "rationale": "Source only.", "reviewer": "R"}
    with pytest.raises(ValueError, match="unknown assessment unit"):
        validate_scores([source_only], packet, mapping)

    manual = {"blinded_output_id": _OUT_A, "case_id": "TXT-01",
        "assessment_unit_id": "claim:" + _digest("40 °C")[:16], "dimension": "unsupported_claim",
        "assessment_unit_text": "40 °C", "applicability": "applicable", "score": "1",
        "rationale": "The generated answer asserts this quantity.", "reviewer": "R"}
    progress = validate_scores([manual], packet, mapping)
    assert progress["received_units"] == 1
    metrics = calculate_metrics([manual], packet, mapping, [])
    item = next(row for row in metrics["metrics"] if row["aggregation"] == "experiment"
        and row["dimension"] == "unsupported_claim")
    assert item["numerator"] == 1 and item["denominator"] == 1


def test_evaluation_analysis_projection_preserves_all_eleven_fields():
    from scholarlens.core.evaluation_inference import EvaluationAnalysisResponse
    groups = {
        "research_framing": {name: {"value": f"{name} result", "status": "supported",
            "conditions": ("same metric",), "limitations": ("small cohort",)}
            for name in ("research_problem", "research_question", "research_gap", "contributions")},
        "technical_approach": {name: {"value": f"{name} result", "status": "supported",
            "conditions": (), "limitations": ()} for name in ("methodology", "dataset", "proposed_method")},
        "evaluation_outcomes": {name: {"value": f"{name} result", "status": "supported",
            "conditions": (), "limitations": ()} for name in ("evaluation_metrics", "key_results", "limitations", "future_work")}}
    response = EvaluationAnalysisResponse.model_validate(groups)
    projected, _ = assert_response_roundtrip(response, case_id="ANA-01", category="structured_analysis",
        configuration="A")
    assert set(projected["answer"]) == set(groups)
    assert sum(len(fields) for fields in projected["answer"].values()) == 11
    scopes = [claim["context"] for claim in projected["assessment_claims"]]
    assert any("same metric" in context for context in scopes)
