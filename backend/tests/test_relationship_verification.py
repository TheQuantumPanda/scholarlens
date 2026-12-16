import asyncio
import base64
import hashlib
import json
from datetime import datetime, timezone

import httpx
import pytest
from pydantic import ValidationError

from scholarlens.adapters.groq import groq_configuration_identity
from scholarlens.core.claim_verification import (VerificationSupplementaryPlan, candidates_from_persisted_result,
    plan_verification_batches, validate_verification_response)
from scholarlens.core.evidence import AssetReference
from scholarlens.core.models import EvidenceRetrievalHit, ResolvedEvidenceHit
from scholarlens.core.relationship_verification import (PlannedRelationshipOutcome, RelationshipCandidateInput,
    RelationshipPlan, RelationshipProposition, _digest, plan_relationship_batches, relationship_response_schema,
    revalidate_relationship_batch, revalidate_relationship_plan, validate_relationship_response)
from scholarlens.core.relationship_workflow import (RELATIONSHIP_PERSISTENCE_FORMAT_VERSION,
    RELATIONSHIP_RESULT_CONTRACT_VERSION, RelationshipConsentGrant, RelationshipVerificationWorkflow,
    open_saved_relationship_assessment, open_saved_relationship_batch, open_supported_relationship_assessment,
    relationship_stage_id)
from scholarlens.core.research_evidence import CapacityLimits, ResearchScope
from scholarlens.core.research_scheduler import ConsentConfirmation, ProviderRateLimit, ResearchInferenceScheduler
from scholarlens.storage.research import (PersistenceValidationError, ResearchPersistence, ResearchResultContract,
    ResearchResultDependency, ResearchResultProvenance)
from scholarlens.core.verification_workflow import open_supported_verification_premise_context
from test_claim_verification import _add_paper_with_multimodal_evidence, _run_qa_on_repo
from test_verification_workflow import (_VerificationConsent, _build_scheduler_and_workflow,
    _VerificationSearchDouble, _mock_groq_registration, _new_repo, _run_simple_analysis, _default_limits)


def _supported_two_paper_fixture(tmp_path, selections=(("p1", "text"), ("p2", "text")), verdicts=None,
                                 include_unrelated_on_first=False):
    repo, persistence = _new_repo(tmp_path, "relationship_e2e")
    papers = tuple(dict.fromkeys(paper_id for paper_id, _modality in selections))
    analyses = [_run_simple_analysis(repo, paper_id) for paper_id in papers]
    selected = []
    analysis_by_paper = {paper_id: item[0] for paper_id, item in zip(papers, analyses, strict=True)}
    for paper_id, modality in selections:
        analysis = analysis_by_paper[paper_id]
        available = tuple(candidate for group in analysis.groups for candidate in
            candidates_from_persisted_result(persistence, "w", group.result_id, "structured_analysis"))
        chosen = next(candidate for candidate in available if any(
            reference.evidence.modality == modality for reference in candidate.cited_evidence))
        selected.append(chosen)
        if include_unrelated_on_first and paper_id == selections[0][0]:
            cited_ids = {reference.evidence_id for reference in chosen.cited_evidence}
            unrelated = next(candidate for candidate in available if candidate.candidate_id != chosen.candidate_id and
                {reference.evidence_id for reference in candidate.cited_evidence}.isdisjoint(cited_ids))
            selected.append(unrelated)
    source_candidates = tuple(selected)
    plan_box = {}
    claim_calls = []
    selected_verdicts = verdicts or tuple("supported" for _ in source_candidates)

    def claim_handler(request):
        claim_calls.append(request)
        plan = plan_box["plan"]
        batch = plan.batches[0]
        decisions = []
        for alias, permission, verdict in zip(batch.claim_aliases, batch.claim_permissions, selected_verdicts, strict=True):
            evidence_alias = next(iter(permission.evidence_aliases))
            decisions.append({"claim_alias": alias, "verdict": verdict,
                "justification": "The original source supports this finding.", "evidence_aliases": [evidence_alias]})
        return _json_response({"decisions": decisions})

    registration = _mock_groq_registration(claim_handler, name="relationship")
    claim_plan = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=papers),
        source_candidates, registration=registration, limits=_default_limits(), aggregate_token_budget=200_000)
    plan_box["plan"] = claim_plan
    consent = _VerificationConsent()
    scheduler, workflow = _build_scheduler_and_workflow(repo, consent, (registration,))
    executed = asyncio.run(workflow.execute(claim_plan, authorization_expires_at=500.0))
    assert executed.status == "completed"
    result_ids = tuple(item.result_id for item in executed.candidate_results)
    assert len(result_ids) == len(source_candidates)
    scheduler.release_executor()
    return repo, persistence, scheduler, registration, result_ids, claim_calls


def _json_response(payload):
    import httpx
    return httpx.Response(200, json={"id": "local", "model": "qwen/qwen3.8-27b", "choices": [{
        "index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(payload)}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}})


def _relationship_input(result_ids):
    return RelationshipCandidateInput(premise_result_ids=result_ids,
        proposition=RelationshipProposition(kind="agreement", text="Both papers report the scoped outcome.",
            scientific_scope="The reported primary outcome in the two selected papers.",
            material_dimensions=("scope",)))


def _valid_decision(alias, evidence_aliases):
    context = []
    for dimension in ("task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"):
        established = dimension == "scope"
        context.append({"dimension": dimension, "status": "comparable" if established else "unknown",
            "reasoning": "Both premises address the stated scoped outcome." if established else
                "The available records do not show whether these settings differ.",
            "evidence_aliases": evidence_aliases if established else []})
    return {"relationship_alias": alias, "verdict": "supported",
        "justification": "The two findings agree within their stated scope.",
        "evidence_aliases": evidence_aliases, "context": context}


def test_sqlite_supported_premises_prepare_groq_request_and_validate_canonical_response(tmp_path):
    repo, persistence, scheduler, _registration, result_ids, claim_calls = _supported_two_paper_fixture(tmp_path,
        selections=(("p1", "table"), ("p2", "text")))
    relationship_calls = []
    relationship_registration = _mock_groq_registration(lambda request: relationship_calls.append(request), name="relationship-prep")
    # The registered callback is the real Groq payload builder. No relationship request is dispatched.
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=_VerificationConsent(),
        registrations=(relationship_registration,), rate_limits={"groq": ProviderRateLimit(max_requests=20,
            window_seconds=60, max_reserved_tokens=500_000)}, dispatch_enabled=False, clock=lambda: 100.0,
        sleep=lambda _delay: asyncio.sleep(0))
    ineligible = RelationshipCandidateInput(premise_result_ids=("f" * 64, result_ids[1]),
        proposition=RelationshipProposition(kind="agreement", text="A fabricated premise relationship.",
            scientific_scope="The reported outcome.", material_dimensions=("scope",)))
    inputs = (_relationship_input(result_ids), ineligible)
    plan = plan_relationship_batches(persistence=persistence, workspace_id="w", candidates=inputs,
        configuration_identity=relationship_registration.configuration_identity,
        scheduler=scheduler, limits=_default_limits(), aggregate_token_budget=100_000)
    assert [outcome.status for outcome in plan.outcomes] == ["prepared", "preparation_failed"]
    batch = plan.batches[0]
    assert batch.request.request_identity == batch.accounting.request_identity
    assert batch.payload.payload_identity == batch.accounting.payload_identity
    assert batch.accounting.serialized_body == batch.payload.body
    assert json.loads(batch.payload.body)["response_format"]["type"] == "json_schema"
    assert {item.modality for item in batch.manifest.representations} >= {"table_cells", "image", "text"}
    assert batch.request.paper_attributions[0].paper_id == "p1"
    assert batch.request.paper_attributions[1].paper_id == "p2"
    assert len(claim_calls) == 1
    assert relationship_calls == []
    assert revalidate_relationship_batch(persistence=persistence, batch=batch, scheduler=scheduler) == batch

    aliases = tuple(sorted({alias for permission in batch.permissions for alias in permission.original_aliases}))
    body = {"decisions": [_valid_decision("R1", aliases)]}
    validated = validate_relationship_response(json.dumps(body), batch)
    assessment = validated.assessments[0]
    assert assessment.verdict == "supported" and assessment.eligible_supported
    assert len(assessment.evidence) == 2
    assert {ref.evidence.ownership.paper_id for ref in assessment.evidence} == {"p1", "p2"}
    assert assessment.context[-1].dimension == "scope"
    assert len(assessment.context[-1].evidence) == 2
    assert relationship_calls == []


def test_relationship_json_strictness_tuple_conversion_and_duplicate_keys(tmp_path):
    repo, persistence, scheduler, registration, result_ids, _calls = _supported_two_paper_fixture(tmp_path)
    plan = plan_relationship_batches(persistence=persistence, workspace_id="w", candidates=(_relationship_input(result_ids),),
        configuration_identity=registration.configuration_identity, scheduler=scheduler,
        limits=_default_limits(), aggregate_token_budget=100_000)
    batch = plan.batches[0]
    aliases = tuple(sorted({alias for permission in batch.permissions for alias in permission.original_aliases}))
    accepted = validate_relationship_response(json.dumps({"decisions": [_valid_decision("R1", aliases)]}), batch)
    assert accepted.assessments[0].context[0].evidence == ()
    broken = json.dumps({"decisions": [_valid_decision("R1", aliases)]})[:-1] + ',"x":1}'
    with pytest.raises(ValueError):
        validate_relationship_response(broken, batch)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        validate_relationship_response('{"decisions":[],"decisions":[]}', batch)
    with pytest.raises(ValidationError):
        validate_relationship_response('{"decisions":[{"relationship_alias":"R1","verdict":"supported"}]}', batch)
    valid = _valid_decision("R1", aliases)
    invalid_bodies = []
    missing_dimension = json.loads(json.dumps(valid))
    missing_dimension["context"].pop()
    invalid_bodies.append({"decisions": [missing_dimension]})
    duplicate_dimension = json.loads(json.dumps(valid))
    duplicate_dimension["context"][-1]["dimension"] = duplicate_dimension["context"][0]["dimension"]
    invalid_bodies.append({"decisions": [duplicate_dimension]})
    unexpected_dimension = json.loads(json.dumps(valid))
    unexpected_dimension["context"][0]["unexpected"] = True
    invalid_bodies.append({"decisions": [unexpected_dimension]})
    blank_justification = json.loads(json.dumps(valid))
    blank_justification["justification"] = "   "
    invalid_bodies.append({"decisions": [blank_justification]})
    duplicate_alias = json.loads(json.dumps(valid))
    duplicate_alias["evidence_aliases"].append(duplicate_alias["evidence_aliases"][0])
    invalid_bodies.append({"decisions": [duplicate_alias]})
    invented_alias = json.loads(json.dumps(valid))
    invented_alias["evidence_aliases"][0] = "e999"
    invalid_bodies.append({"decisions": [invented_alias]})
    insufficient_with_evidence = json.loads(json.dumps(valid))
    insufficient_with_evidence["verdict"] = "insufficient_evidence"
    invalid_bodies.append({"decisions": [insufficient_with_evidence]})
    unknown_baseline_asserted_different = json.loads(json.dumps(valid))
    baseline = next(item for item in unknown_baseline_asserted_different["context"] if item["dimension"] == "baseline")
    baseline.update(status="different", reasoning="The records do not describe a baseline.", evidence_aliases=[])
    invalid_bodies.append({"decisions": [unknown_baseline_asserted_different]})
    unjustified_not_applicable = json.loads(json.dumps(valid))
    task = next(item for item in unjustified_not_applicable["context"] if item["dimension"] == "task")
    task.update(status="not_applicable", reasoning="")
    invalid_bodies.append({"decisions": [unjustified_not_applicable]})
    for invalid_body in invalid_bodies:
        with pytest.raises((ValueError, ValidationError)):
            validate_relationship_response(json.dumps(invalid_body), batch)


def test_forged_relationship_batch_identity_and_cross_relationship_alias_are_rejected(tmp_path):
    repo, persistence, scheduler, registration, result_ids, _calls = _supported_two_paper_fixture(tmp_path,
        selections=(("p1", "text"), ("p2", "text"), ("p3", "text")))
    first = _relationship_input(result_ids[:2])
    second = RelationshipCandidateInput(premise_result_ids=(result_ids[0], result_ids[2]),
        proposition=RelationshipProposition(kind="contextual_difference", text="A difference in dataset.",
            scientific_scope="The named evaluation dataset.", material_dimensions=("dataset",), target_dimensions=("dataset",)))
    third = RelationshipCandidateInput(premise_result_ids=result_ids[:2],
        proposition=RelationshipProposition(kind="superiority", text="Paper one is superior on the scoped outcome.",
            scientific_scope="The reported primary outcome.", material_dimensions=("dataset", "metric", "experimental_conditions", "scope")))
    fourth = RelationshipCandidateInput(premise_result_ids=result_ids[:2],
        proposition=RelationshipProposition(kind="contradiction", text="The findings directly contradict.",
            scientific_scope="The reported primary outcome.", material_dimensions=("task", "dataset", "metric", "experimental_conditions", "scope")))
    plan = plan_relationship_batches(persistence=persistence, workspace_id="w", candidates=(first, second, third, fourth),
        configuration_identity=registration.configuration_identity, scheduler=scheduler,
        limits=_default_limits(), aggregate_token_budget=150_000)
    assert len(plan.batches) == 1 and len(plan.batches[0].candidates) == 4
    batch = plan.batches[0]
    with pytest.raises(ValidationError, match="identity"):
        type(batch).model_validate(batch.model_dump(mode="python") | {"batch_identity": "f" * 64})
    aliases_by_relationship = {alias: tuple(sorted({e for permission in batch.permissions
        if permission.relationship_alias == alias for e in permission.permitted_aliases}))
        for alias in batch.relationship_aliases}
    first_aliases = set(aliases_by_relationship["R1"])
    second_only_alias = next(iter(set(aliases_by_relationship["R2"]) - first_aliases))
    bad = {"decisions": [_valid_decision("R1", tuple(sorted(first_aliases | {second_only_alias}))),
        _valid_decision("R2", aliases_by_relationship["R2"]), _valid_decision("R3", aliases_by_relationship["R3"]),
        _valid_decision("R4", aliases_by_relationship["R4"])]}
    with pytest.raises(ValueError, match="cross-relationship"):
        validate_relationship_response(json.dumps(bad), batch)
    assert len({item.evidence.evidence_id for item in batch.manifest.sources}) == len(batch.manifest.sources)
    good = [_valid_decision("R1", aliases_by_relationship["R1"]),
        _valid_decision("R2", aliases_by_relationship["R2"]),
        _valid_decision("R3", aliases_by_relationship["R3"]),
        _valid_decision("R4", aliases_by_relationship["R4"])]
    dataset_difference = next(item for item in good[1]["context"] if item["dimension"] == "dataset")
    dataset_difference.update(status="different", reasoning="The papers used distinct named datasets.", evidence_aliases=aliases_by_relationship["R2"])
    incompatible_superiority = next(item for item in good[2]["context"] if item["dimension"] == "dataset")
    incompatible_superiority.update(status="different", reasoning="The evaluation datasets differ.", evidence_aliases=aliases_by_relationship["R3"])
    eligible_comparison = json.loads(json.dumps(good[2]))
    for dimension in ("task", "dataset", "metric", "experimental_conditions", "scope"):
        assessment = next(item for item in eligible_comparison["context"] if item["dimension"] == dimension)
        assessment.update(status="comparable", reasoning=f"The evidence establishes comparable {dimension} context.",
            evidence_aliases=aliases_by_relationship["R3"])
    method = next(item for item in eligible_comparison["context"] if item["dimension"] == "method")
    method.update(status="different", reasoning="The papers use different methods.", evidence_aliases=aliases_by_relationship["R3"])
    baseline = next(item for item in eligible_comparison["context"] if item["dimension"] == "baseline")
    baseline.update(status="unknown", reasoning="No baseline is specified.", evidence_aliases=[])
    eligible_result = validate_relationship_response(json.dumps({"decisions": [eligible_comparison,
        _valid_decision("R1", aliases_by_relationship["R1"]), _valid_decision("R2", aliases_by_relationship["R2"]),
        _valid_decision("R4", aliases_by_relationship["R4"])]}), batch)
    assert eligible_result.assessments[2].eligible_supported
    validated = validate_relationship_response(json.dumps({"decisions": good}), batch)
    assert validated.assessments[0].eligible_supported
    assert validated.assessments[1].eligible_supported
    assert validated.assessments[2].withheld and not validated.assessments[2].eligible_supported
    assert "comparability" in validated.assessments[2].withholding_reason
    assert validated.assessments[3].withheld
    contradictory = json.loads(json.dumps(good))
    exp_context = next(item for item in contradictory[3]["context"] if item["dimension"] == "experimental_conditions")
    exp_context.update(status="different", reasoning="The protocols used materially different conditions.",
        evidence_aliases=aliases_by_relationship["R4"])
    validated_difference = validate_relationship_response(json.dumps({"decisions": contradictory}), batch)
    assert validated_difference.assessments[3].withheld
    with pytest.raises(ValidationError, match="identity"):
        type(validated.assessments[0]).model_validate(validated.assessments[0].model_dump(mode="python") |
            {"justification": "Altered after validation."})
    forged_permissions = list(batch.permissions)
    forged_permissions[0] = forged_permissions[0].model_copy(update={"original_aliases": ("e999",),
        "permitted_aliases": ("e999",)})
    with pytest.raises(ValidationError):
        type(batch).model_validate(batch.model_dump(mode="python") | {"permissions": forged_permissions})


def test_relationship_schema_has_exact_seven_context_dimensions_and_alias_enums():
    schema = relationship_response_schema(("e1", "e2"), ("R1", "R2"))
    decisions = schema["properties"]["decisions"]
    assert decisions["minItems"] == decisions["maxItems"] == 2
    item = decisions["items"]["properties"]
    assert item["relationship_alias"]["enum"] == ["R1", "R2"]
    assert item["context"]["minItems"] == item["context"]["maxItems"] == 7
    assert "oneOf" not in str(schema)


def test_separate_supplementary_operations_keep_exact_per_premise_provenance(tmp_path):
    repo, persistence = _new_repo(tmp_path, "relationship_supplementary")
    result_ids = []
    search_calls = []
    for paper_id in ("p1", "p2"):
        analysis, items, binding, _candidates = _run_simple_analysis(repo, paper_id)
        # The shared test helper owns a scheduler internally, so release its completed local lease.
        with repo.database.connection() as connection:
            lease = connection.execute("SELECT owner_id FROM research_executor_lease WHERE singleton=1").fetchone()
        if lease is not None:
            persistence.release_executor(lease["owner_id"])
        figure = items[4]
        candidate = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id,
            "structured_analysis")[0]
        search = _VerificationSearchDouble({binding.index_id: (ResolvedEvidenceHit(
            EvidenceRetrievalHit(figure.evidence_id, 1, 0.92), figure),)}, repository=repo)
        search_calls.append(search)
        supplementary = VerificationSupplementaryPlan(workspace_id="w", paper_id=paper_id,
            target_candidate_id=candidate.candidate_id, parent_result_id=candidate.parent_result_id,
            workflow=candidate.workflow, finding_location=candidate.finding_location,
            justification="Add the paper's Figure 1 context.", index_binding=binding)
        plan_ref = {}
        registration = _mock_groq_registration(lambda _request: _json_response({"decisions": [{
            "claim_alias": "C1", "verdict": "supported", "justification": "Supported by the stated evidence.",
            "evidence_aliases": [next(iter(plan_ref["plan"].batches[0].claim_permissions[0].evidence_aliases))]}]}),
            name=f"supp-{paper_id}")
        plan = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=(paper_id,)),
            (candidate,), registration=registration, limits=_default_limits(), aggregate_token_budget=100_000,
            supplementary_plan=supplementary, search=search, allow_citation_only_fallback=False)
        plan_ref["plan"] = plan
        consent = _VerificationConsent()
        _scheduler, workflow = _build_scheduler_and_workflow(repo, consent, (registration,))
        executed = asyncio.run(workflow.execute(plan, authorization_expires_at=500.0))
        _scheduler.release_executor()
        assert executed.status == "completed"
        assert executed.candidate_results[0].decision.evidence_basis == "expanded_with_supplementary"
        result_ids.append(executed.candidate_results[0].result_id)

    total_searches = tuple((len(item.embed_calls), len(item.query_calls)) for item in search_calls)
    relation_registration = _mock_groq_registration(lambda _req: pytest.fail("relationship request dispatched"), name="relationship-supp-test")
    scheduler, _ = _build_scheduler_and_workflow(repo, _VerificationConsent(), (relation_registration,), dispatch_enabled=False)
    relationship_plan = plan_relationship_batches(persistence=persistence, workspace_id="w",
        candidates=(_relationship_input(tuple(result_ids)),), configuration_identity=relation_registration.configuration_identity,
        scheduler=scheduler, limits=_default_limits(), aggregate_token_budget=100_000)
    assert relationship_plan.outcomes[0].status == "prepared"
    prepared = relationship_plan.batches[0]
    assert all(permission.supplementary_aliases for permission in prepared.permissions)
    assert all(permission.caption_aliases for permission in prepared.permissions)
    assert {permission.paper_alias for permission in prepared.permissions} == {"P1", "P2"}
    assert tuple((len(item.embed_calls), len(item.query_calls)) for item in search_calls) == total_searches


def test_stable_packing_splits_at_fifteen_and_enforces_budget_and_request_count(tmp_path):
    repo, persistence, scheduler, registration, result_ids, _calls = _supported_two_paper_fixture(tmp_path)
    inputs = tuple(RelationshipCandidateInput(premise_result_ids=result_ids,
        proposition=RelationshipProposition(kind="agreement", text=f"Explicit proposal {index}.",
            scientific_scope="The two papers' primary reported outcomes.", material_dimensions=("scope",)))
        for index in range(16))
    plan = plan_relationship_batches(persistence=persistence, workspace_id="w", candidates=inputs,
        configuration_identity=registration.configuration_identity, scheduler=scheduler,
        limits=_default_limits(), aggregate_token_budget=500_000)
    assert [len(batch.candidates) for batch in plan.batches] == [15, 1]
    assert [outcome.batch_index for outcome in plan.outcomes] == [0] * 15 + [1]
    assert len({outcome.candidate_id for outcome in plan.outcomes}) == 16

    bounded = plan_relationship_batches(persistence=persistence, workspace_id="w", candidates=inputs,
        configuration_identity=registration.configuration_identity, scheduler=scheduler,
        limits=_default_limits(), aggregate_token_budget=500_000, max_requests=1)
    assert len(bounded.batches) == 1
    assert [outcome.status for outcome in bounded.outcomes] == ["prepared"] * 15 + ["request_limit"]
    with pytest.raises(ValidationError, match="identity"):
        type(bounded).model_validate(bounded.model_dump(mode="python") | {"plan_identity": "f" * 64})

    budgeted = plan_relationship_batches(persistence=persistence, workspace_id="w", candidates=inputs[:2],
        configuration_identity=registration.configuration_identity, scheduler=scheduler,
        limits=_default_limits(), aggregate_token_budget=1)
    assert not budgeted.batches
    assert all(outcome.status == "budget_limited" for outcome in budgeted.outcomes)


def test_capacity_limited_multimodal_relationship_does_not_block_text_relationship(tmp_path):
    repo, persistence, _claim_scheduler, _claim_registration, result_ids, _calls = _supported_two_paper_fixture(
        tmp_path, selections=(("p1", "table"), ("p1", "text"), ("p2", "text")))
    registration = _mock_groq_registration(lambda _request: pytest.fail("relationship request dispatched"),
        name="no-images", max_images=0)
    scheduler, _workflow = _build_scheduler_and_workflow(repo, _VerificationConsent(), (registration,), dispatch_enabled=False)
    multimodal = _relationship_input((result_ids[0], result_ids[2]))
    text_only = _relationship_input((result_ids[1], result_ids[2]))
    plan = plan_relationship_batches(persistence=persistence, workspace_id="w", candidates=(multimodal, text_only),
        configuration_identity=registration.configuration_identity, scheduler=scheduler,
        limits=_default_limits(), aggregate_token_budget=200_000)
    assert [outcome.status for outcome in plan.outcomes] == ["capacity_limited", "prepared"]
    assert len(plan.batches) == 1 and plan.batches[0].candidates[0].premises[0].result_id == result_ids[1]


def test_genuine_unsupported_claim_result_cannot_become_relationship_premise(tmp_path):
    repo, persistence, scheduler, registration, result_ids, _calls = _supported_two_paper_fixture(
        tmp_path, verdicts=("unsupported", "supported"))
    plan = plan_relationship_batches(persistence=persistence, workspace_id="w",
        candidates=(_relationship_input(result_ids),), configuration_identity=registration.configuration_identity,
        scheduler=scheduler, limits=_default_limits(), aggregate_token_budget=100_000)
    assert plan.batches == ()
    assert plan.outcomes[0].status == "preparation_failed"
    assert "supported premise reopening failed" in plan.outcomes[0].reason


def test_relationship_manifest_excludes_unrelated_finding_from_shared_verification_batch(tmp_path):
    repo, persistence, scheduler, registration, result_ids, _calls = _supported_two_paper_fixture(tmp_path,
        include_unrelated_on_first=True)
    assert len(result_ids) == 3
    unrelated = open_supported_verification_premise_context(persistence, "w", result_ids[1])
    unrelated_ids = set(unrelated.permission.permitted_evidence_ids)
    plan = plan_relationship_batches(persistence=persistence, workspace_id="w",
        candidates=(_relationship_input((result_ids[0], result_ids[2])),),
        configuration_identity=registration.configuration_identity, scheduler=scheduler,
        limits=_default_limits(), aggregate_token_budget=100_000)
    assert plan.outcomes[0].status == "prepared"
    manifest_ids = {item.evidence.evidence_id for item in plan.batches[0].manifest.sources}
    assert unrelated_ids.isdisjoint(manifest_ids)


def test_incompatible_verified_table_policies_are_reported_without_dropping_representations(tmp_path):
    repo, persistence = _new_repo(tmp_path, "relationship_table_policy")
    selected = []
    for paper_id, mode, crop, cells in (("p1", "cells", False, True), ("p2", "crop", True, False)):
        analysis, _items, _binding, _candidates = _run_simple_analysis(repo, paper_id, table_mode=mode,
            with_table_crop=crop, with_figure=False, with_table_cells=cells)
        with repo.database.connection() as connection:
            lease = connection.execute("SELECT owner_id FROM research_executor_lease WHERE singleton=1").fetchone()
        if lease is not None:
            persistence.release_executor(lease["owner_id"])
        available = tuple(candidate for group in analysis.groups for candidate in
            candidates_from_persisted_result(persistence, "w", group.result_id, "structured_analysis"))
        selected.append(next(candidate for candidate in available if any(
            reference.evidence.modality == "table" for reference in candidate.cited_evidence)))

    plan_box = {}
    calls = []
    def handler(request):
        calls.append(request)
        batch = plan_box["plan"].batches[len(calls) - 1]
        permission = batch.claim_permissions[0]
        alias = next(iter(permission.evidence_aliases))
        return _json_response({"decisions": [{"claim_alias": "C1", "verdict": "supported",
            "justification": "The table evidence supports this finding.", "evidence_aliases": [alias]}]})

    registration = _mock_groq_registration(handler, name="table-policy")
    claim_plan = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        tuple(selected), registration=registration, limits=_default_limits(), aggregate_token_budget=200_000)
    assert len(claim_plan.batches) == 2
    plan_box["plan"] = claim_plan
    consent = _VerificationConsent()
    scheduler, workflow = _build_scheduler_and_workflow(repo, consent, (registration,))
    execution = asyncio.run(workflow.execute(claim_plan, authorization_expires_at=500.0))
    assert execution.status == "completed"
    result_ids = tuple(item.result_id for item in execution.candidate_results)
    relationship_plan = plan_relationship_batches(persistence=persistence, workspace_id="w",
        candidates=(_relationship_input(result_ids),), configuration_identity=registration.configuration_identity,
        scheduler=scheduler, limits=_default_limits(), aggregate_token_budget=100_000)
    assert not relationship_plan.batches
    assert relationship_plan.outcomes[0].status == "incompatible_table_policies"
    assert len(calls) == 2
    scheduler.release_executor()


class _RelationshipConsent:
    """Trusted test consent boundary for relationship verification operations."""

    def __init__(self, *, allow: bool = True, corrupt_grant: dict | None = None, on_confirm=None):
        self.allow = allow
        self.corrupt_grant = corrupt_grant
        self.on_confirm = on_confirm
        self.confirm_calls: list[tuple[str, str]] = []

    async def obtain_consent(self, authorization):
        if not self.allow:
            return None
        receipt_id = "rel_receipt_" + hashlib.sha256(authorization.identity.encode("utf-8")).hexdigest()[:24]
        return ConsentConfirmation(authorization_identity=authorization.identity, receipt_id=receipt_id)

    async def confirm_exact_relationship_verification(self, plan: RelationshipPlan, authorization):
        self.confirm_calls.append((plan.plan_identity, authorization.identity))
        if self.on_confirm is not None:
            self.on_confirm(plan, authorization)
        if not self.allow:
            return None
        receipt_id = "rel_receipt_" + hashlib.sha256(authorization.identity.encode("utf-8")).hexdigest()[:24]
        payload = {
            "plan_identity": plan.plan_identity,
            "authorization_identity": authorization.identity,
            "receipt_id": receipt_id,
            "reserved_tokens": plan.planned_reservation,
            "total_requests": len(plan.batches),
        }
        if self.corrupt_grant:
            payload.update(self.corrupt_grant)
        return RelationshipConsentGrant(**payload)


def _build_relationship_scheduler_and_workflow(
    repo,
    consent: _RelationshipConsent,
    registrations: tuple,
    *,
    dispatch_enabled: bool = True,
    clock=None,
    utc_now=None,
):
    mono_box = [100.0]
    mono = clock or (lambda: mono_box[0])
    now_utc = utc_now or (lambda: datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc))

    async def _advance_sleep(seconds: float) -> None:
        if clock is None:
            mono_box[0] += max(0.0, seconds)
        await asyncio.sleep(0)

    rate_limits = {
        reg.provider_id: ProviderRateLimit(max_requests=50, window_seconds=60, max_reserved_tokens=500_000)
        for reg in registrations
    }
    scheduler = ResearchInferenceScheduler(
        repository=repo,
        consent_provider=consent,
        registrations=registrations,
        rate_limits=rate_limits,
        dispatch_enabled=dispatch_enabled,
        clock=mono,
        sleep=_advance_sleep,
        utc_now=now_utc,
    )
    workflow = RelationshipVerificationWorkflow(
        repository=repo,
        scheduler=scheduler,
        consent=consent,
        utc_now=now_utc,
        monotonic=mono,
    )
    return scheduler, workflow


def _rehash_batch(batch):
    body = batch.model_dump(mode="python", exclude={"batch_identity"})
    return type(batch)(**body, batch_identity=_digest({"contract_version": "multimodal-relationship-batch-v1", **body}))


def _rehash_plan(plan):
    body = plan.model_dump(mode="python", exclude={"plan_identity"})
    return type(plan)(**body, plan_identity=_digest({"contract_version": "multimodal-relationship-plan-v2", **body}))


def test_caption_provenance_separates_original_supplementary_and_overlapping_associations(tmp_path):
    repo, persistence = _new_repo(tmp_path, "relationship_caption_origins")
    # p1: text finding expanded with supplementary figure + figure's accepted caption (supplementary-only caption!).
    a1, items1, bind1, _cands1 = _run_simple_analysis(repo, "p1", with_table_crop=True, with_figure=True)
    with repo.database.connection() as db:
        lease = db.execute("SELECT owner_id FROM research_executor_lease WHERE singleton=1").fetchone()
    if lease is not None:
        persistence.release_executor(lease["owner_id"])
    t1_p1, t2_cap_p1, _t3_p1, _tbl_p1, fig_p1 = items1
    c_p1 = candidates_from_persisted_result(persistence, "w", a1.groups[0].result_id, "structured_analysis")[0]

    search_p1 = _VerificationSearchDouble(
        {bind1.index_id: (ResolvedEvidenceHit(EvidenceRetrievalHit(fig_p1.evidence_id, 1, 0.95), fig_p1),)},
        repository=repo,
    )
    supp_plan = VerificationSupplementaryPlan(
        workspace_id="w", paper_id="p1", target_candidate_id=c_p1.candidate_id,
        parent_result_id=c_p1.parent_result_id, workflow=c_p1.workflow,
        finding_location=c_p1.finding_location, justification="Include supplementary Figure 1.",
        index_binding=bind1,
    )
    plan_box_1 = {}
    reg_p1 = _mock_groq_registration(
        lambda _req: _json_response({"decisions": [{"claim_alias": "C1", "verdict": "supported",
            "justification": "Supported.", "evidence_aliases": [next(iter(plan_box_1["p"].batches[0].claim_permissions[0].evidence_aliases))]}]}),
        name="cap-p1",
    )
    claim_plan_1 = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c_p1,),
        registration=reg_p1, limits=_default_limits(), aggregate_token_budget=100_000,
        supplementary_plan=supp_plan, search=search_p1, allow_citation_only_fallback=False,
    )
    plan_box_1["p"] = claim_plan_1
    sched1, wf1 = _build_scheduler_and_workflow(repo, _VerificationConsent(), (reg_p1,))
    res1 = asyncio.run(wf1.execute(claim_plan_1, authorization_expires_at=500.0))
    assert res1.status == "completed"
    sched1.release_executor()

    # p2: QA finding directly citing BOTH t2_cap_p2 AND fig_p2 (overlapping original_citation + accepted_caption!).
    _d2, _s2, items2, bind2, cands2 = _add_paper_with_multimodal_evidence(repo, "p2")
    t1_p2, t2_cap_p2, _t3_p2, _tbl_p2, fig_p2 = items2
    qa_p2, _qa_calls = _run_qa_on_repo(
        repo, paper_ids=("p2",), bindings=(bind2,), all_items=(t2_cap_p2, fig_p2),
        candidates_map=cands2, cite_evidence_ids={"p2": (t2_cap_p2.evidence_id, fig_p2.evidence_id)},
        task_kind="single_paper",
    )
    with repo.database.connection() as db:
        lease = db.execute("SELECT owner_id FROM research_executor_lease WHERE singleton=1").fetchone()
    if lease is not None:
        persistence.release_executor(lease["owner_id"])
    c_p2 = candidates_from_persisted_result(persistence, "w", qa_p2.result_id, "grounded_qa")[0]
    plan_box_2 = {}
    reg_p2 = _mock_groq_registration(
        lambda _req: _json_response({"decisions": [{"claim_alias": "C1", "verdict": "supported",
            "justification": "Supported.", "evidence_aliases": [next(iter(plan_box_2["p"].batches[0].claim_permissions[0].evidence_aliases))]}]}),
        name="cap-p2",
    )
    claim_plan_2 = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p2",)), (c_p2,),
        registration=reg_p2, limits=_default_limits(), aggregate_token_budget=100_000,
    )
    plan_box_2["p"] = claim_plan_2
    sched2, wf2 = _build_scheduler_and_workflow(repo, _VerificationConsent(), (reg_p2,))
    res2 = asyncio.run(wf2.execute(claim_plan_2, authorization_expires_at=500.0))
    assert res2.status == "completed"
    sched2.release_executor()

    p1_rid = res1.candidate_results[0].result_id
    p2_rid = res2.candidate_results[0].result_id

    rel_reg = _mock_groq_registration(lambda _req: pytest.fail("no HTTP expected"), name="rel-cap")
    rel_sched, _rel_wf = _build_relationship_scheduler_and_workflow(repo, _RelationshipConsent(), (rel_reg,), dispatch_enabled=False)
    rel_plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
        candidates=(_relationship_input((p1_rid, p2_rid)),),
        configuration_identity=rel_reg.configuration_identity,
        scheduler=rel_sched, limits=_default_limits(), aggregate_token_budget=150_000,
    )
    batch = rel_plan.batches[0]
    alias_by_id = {a.evidence_id: a.alias for a in batch.manifest.aliases}
    cited_aliases = tuple(sorted([
        alias_by_id[t1_p1.evidence_id],
        alias_by_id[fig_p1.evidence_id],
        alias_by_id[t2_cap_p1.evidence_id],
        alias_by_id[t2_cap_p2.evidence_id],
        alias_by_id[fig_p2.evidence_id],
    ]))
    validated = validate_relationship_response(json.dumps({"decisions": [_valid_decision("R1", cited_aliases)]}), batch)
    refs = validated.assessments[0].evidence
    # p1 t1 -> original / original_citation
    assert any(r.evidence_id == t1_p1.evidence_id and r.origin == "original" and r.association == "original_citation" and r.caption_for_evidence_ids == () for r in refs)
    # p1 fig -> supplementary / supplementary_context
    assert any(r.evidence_id == fig_p1.evidence_id and r.origin == "supplementary" and r.association == "supplementary_context" and r.caption_for_evidence_ids == () for r in refs)
    # p1 caption for supplementary figure -> supplementary / accepted_caption with target fig_p1!
    assert any(r.evidence_id == t2_cap_p1.evidence_id and r.origin == "supplementary" and r.association == "accepted_caption" and r.caption_for_evidence_ids == (fig_p1.evidence_id,) for r in refs)
    assert not any(r.evidence_id == t2_cap_p1.evidence_id and r.origin == "original" for r in refs)
    # p2 caption directly cited AND accepted caption for original figure -> BOTH associations retained!
    assert any(r.evidence_id == t2_cap_p2.evidence_id and r.origin == "original" and r.association == "original_citation" and r.caption_for_evidence_ids == () for r in refs)
    assert any(r.evidence_id == t2_cap_p2.evidence_id and r.origin == "original" and r.association == "accepted_caption" and r.caption_for_evidence_ids == (fig_p2.evidence_id,) for r in refs)
    rel_sched.release_executor()


def test_whole_plan_scope_limits_revalidation_and_adversarial_rehashed_rejection(tmp_path):
    # Five papers in workspace; test <2, >5, cross-scope, and adversarial rehashed plans.
    selections = tuple((f"p{i}", "text") for i in range(1, 6))
    repo, persistence, _claim_sched, _claim_reg, result_ids, _calls = _supported_two_paper_fixture(
        tmp_path, selections=selections
    )
    rel_calls = []
    reg = _mock_groq_registration(lambda req: (rel_calls.append(req), _json_response({"decisions": []}))[1], name="scope-main")
    other_reg = _mock_groq_registration(lambda req: _json_response({"decisions": []}), name="scope-other", model_id="openai/gpt-oss-120b")
    consent = _RelationshipConsent()
    sched, wf = _build_relationship_scheduler_and_workflow(repo, consent, (reg, other_reg))

    # 1) Explicit <2 or >5 papers fails closed, and premises outside selected scope fail closed.
    with pytest.raises(ValueError, match="two to five"):
        plan_relationship_batches(
            persistence=persistence, workspace_id="w", paper_ids=("p1",),
            candidates=(_relationship_input((result_ids[0], result_ids[1])),),
            configuration_identity=reg.configuration_identity, scheduler=sched,
            limits=_default_limits(), aggregate_token_budget=150_000,
        )
    with pytest.raises(ValueError, match="two to five"):
        plan_relationship_batches(
            persistence=persistence, workspace_id="w", paper_ids=tuple(f"p{i}" for i in range(1, 7)),
            candidates=(_relationship_input((result_ids[0], result_ids[1])),),
            configuration_identity=reg.configuration_identity, scheduler=sched,
            limits=_default_limits(), aggregate_token_budget=150_000,
        )
    with pytest.raises(ValueError, match="outside selected paper scope"):
        plan_relationship_batches(
            persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
            candidates=(_relationship_input((result_ids[0], result_ids[2])),),
            configuration_identity=reg.configuration_identity, scheduler=sched,
            limits=_default_limits(), aggregate_token_budget=150_000,
        )

    # 2) Explicit 5-paper scope across 2-paper batches works cleanly under max_requests=1.
    five_paper_plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=tuple(f"p{i}" for i in range(1, 6)),
        candidates=(_relationship_input((result_ids[0], result_ids[1])), _relationship_input((result_ids[2], result_ids[3]))),
        configuration_identity=reg.configuration_identity, scheduler=sched,
        limits=_default_limits(), aggregate_token_budget=200_000, max_requests=1,
    )
    assert five_paper_plan.paper_ids == ("p1", "p2", "p3", "p4", "p5")
    with pytest.raises(ValidationError):
        _rehash_plan(five_paper_plan.model_copy(update={"paper_ids": tuple(f"p{i}" for i in range(1, 7))}))

    # 3) Explicit 3-paper scope where one input fails preparation: batch 0 only touches p2 & p3,
    #    yet operation scope remains ("p1", "p2", "p3") and executes cleanly.
    bad_req = RelationshipCandidateInput(
        premise_result_ids=("f" * 64, result_ids[1]),
        proposition=RelationshipProposition(kind="agreement", text="Bad premise.", scientific_scope="Scope.", material_dimensions=("scope",)),
    )
    good_req_a = _relationship_input((result_ids[1], result_ids[2]))
    good_req_b = RelationshipCandidateInput(
        premise_result_ids=(result_ids[0], result_ids[2]),
        proposition=RelationshipProposition(kind="agreement", text="Second valid relationship.", scientific_scope="Scope.", material_dimensions=("scope",)),
    )
    plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2", "p3"),
        candidates=(bad_req, good_req_a, good_req_b),
        configuration_identity=reg.configuration_identity, scheduler=sched,
        limits=_default_limits(), aggregate_token_budget=200_000,
    )
    assert plan.status == "partial" and plan.paper_ids == ("p1", "p2", "p3")
    assert plan.requests == (bad_req, good_req_a, good_req_b)
    assert [o.status for o in plan.outcomes] == ["preparation_failed", "prepared", "prepared"]
    assert revalidate_relationship_plan(persistence=persistence, plan=plan, scheduler=sched) == plan

    # 4) Adversarial fully rehashed plans must all be rejected before consent and HTTP.
    # 4a) Fabricated preparation outcome (marking valid good_req_b as capacity_limited and dropping from batch).
    solo_plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2", "p3"),
        candidates=(good_req_a,), configuration_identity=reg.configuration_identity,
        scheduler=sched, limits=_default_limits(), aggregate_token_budget=200_000,
    )
    solo_batch = solo_plan.batches[0]
    fab_outcomes = (
        plan.outcomes[0],
        PlannedRelationshipOutcome(
            request=good_req_a, candidate_id=plan.outcomes[1].candidate_id, candidate=plan.outcomes[1].candidate,
            status="prepared", batch_index=0, batch_identity=solo_batch.batch_identity,
            relationship_alias="R1", required_tokens=solo_batch.accounting.total_token_reservation,
        ),
        PlannedRelationshipOutcome(
            request=good_req_b, candidate_id=plan.outcomes[2].candidate_id, candidate=plan.outcomes[2].candidate,
            status="capacity_limited", reason="fabricated",
        ),
    )
    fab_plan = _rehash_plan(plan.model_copy(update={
        "outcomes": fab_outcomes,
        "batches": (solo_batch,),
        "planned_reservation": solo_batch.accounting.total_token_reservation,
    }))
    with pytest.raises(ValueError, match="whole-plan revalidation"):
        asyncio.run(wf.execute(fab_plan, authorization_expires_at=500.0))

    # 4b) Reordered candidates inside batch + outcomes (and fully rehashed!).
    rev_batch_plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2", "p3"),
        candidates=(good_req_b, good_req_a), configuration_identity=reg.configuration_identity,
        scheduler=sched, limits=_default_limits(), aggregate_token_budget=200_000,
    )
    reordered_outcomes = (
        plan.outcomes[0],
        plan.outcomes[1].model_copy(update={"relationship_alias": "R2", "batch_identity": rev_batch_plan.batches[0].batch_identity}),
        plan.outcomes[2].model_copy(update={"relationship_alias": "R1", "batch_identity": rev_batch_plan.batches[0].batch_identity}),
    )
    reordered_plan = _rehash_plan(plan.model_copy(update={
        "outcomes": reordered_outcomes,
        "batches": (rev_batch_plan.batches[0],),
    }))
    with pytest.raises(ValueError, match="whole-plan revalidation"):
        asyncio.run(wf.execute(reordered_plan, authorization_expires_at=500.0))

    # 4c) Mixed configuration across two batches -> rejected by RelationshipPlan validator itself.
    other_plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2", "p3"),
        candidates=(good_req_b,), configuration_identity=other_reg.configuration_identity,
        scheduler=sched, limits=_default_limits(), aggregate_token_budget=200_000,
    )
    batch1_other = _rehash_batch(other_plan.batches[0].model_copy(update={"batch_index": 1}))
    mixed_outcomes = (
        plan.outcomes[0],
        PlannedRelationshipOutcome(
            request=good_req_a, candidate_id=plan.outcomes[1].candidate_id, candidate=plan.outcomes[1].candidate,
            status="prepared", batch_index=0, batch_identity=solo_batch.batch_identity,
            relationship_alias="R1", required_tokens=solo_batch.accounting.total_token_reservation,
        ),
        PlannedRelationshipOutcome(
            request=good_req_b, candidate_id=plan.outcomes[2].candidate_id, candidate=plan.outcomes[2].candidate,
            status="prepared", batch_index=1, batch_identity=batch1_other.batch_identity,
            relationship_alias="R1", required_tokens=batch1_other.accounting.total_token_reservation,
        ),
    )
    with pytest.raises(ValidationError, match="mixes provider or model configurations"):
        _rehash_plan(plan.model_copy(update={
            "outcomes": mixed_outcomes,
            "batches": (solo_batch, batch1_other),
            "planned_reservation": solo_batch.accounting.total_token_reservation + batch1_other.accounting.total_token_reservation,
        }))

    assert consent.confirm_calls == []
    assert rel_calls == []
    sched.release_executor()


def test_relationship_consent_denial_expiry_mismatch_and_disabled_dispatch(tmp_path):
    repo, persistence, _claim_sched, _claim_reg, result_ids, _calls = _supported_two_paper_fixture(tmp_path)
    calls = []
    make_reg = lambda: _mock_groq_registration(lambda req: (calls.append(req), _json_response({"decisions": []}))[1], name="consent-rel")
    reg_plan = make_reg()
    sched_plan, _ = _build_relationship_scheduler_and_workflow(repo, _RelationshipConsent(), (reg_plan,), dispatch_enabled=False)
    plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
        candidates=(_relationship_input(result_ids),),
        configuration_identity=reg_plan.configuration_identity,
        scheduler=sched_plan,
        limits=_default_limits(), aggregate_token_budget=150_000,
    )

    # 1) Dispatch disabled fails cleanly with zero HTTP calls.
    sched_dis, wf_dis = _build_relationship_scheduler_and_workflow(repo, _RelationshipConsent(), (make_reg(),), dispatch_enabled=False)
    res_dis = asyncio.run(wf_dis.execute(plan, authorization_expires_at=500.0))
    assert res_dis.status == "execution_failed" and res_dis.operation_id is not None and calls == []
    sched_dis.release_executor()

    # 2) Denied consent -> cancelled, zero HTTP calls.
    deny = _RelationshipConsent(allow=False)
    sched_deny, wf_deny = _build_relationship_scheduler_and_workflow(repo, deny, (make_reg(),), dispatch_enabled=True)
    res_deny = asyncio.run(wf_deny.execute(plan, authorization_expires_at=500.0))
    assert res_deny.status == "cancelled" and res_deny.operation_id is None and len(deny.confirm_calls) == 1 and calls == []
    sched_deny.release_executor()

    # 3) Mismatched consent grant -> cancelled, zero HTTP calls.
    bad = _RelationshipConsent(corrupt_grant={"reserved_tokens": plan.planned_reservation + 1})
    sched_bad, wf_bad = _build_relationship_scheduler_and_workflow(repo, bad, (make_reg(),), dispatch_enabled=True)
    res_bad = asyncio.run(wf_bad.execute(plan, authorization_expires_at=500.0))
    assert res_bad.status == "cancelled" and res_bad.operation_id is None and calls == []
    sched_bad.release_executor()

    # 4) Expired authorization during consent -> cancelled with terminal_reason="expired", zero HTTP calls.
    t = [100.0]
    exp_consent = _RelationshipConsent(on_confirm=lambda _p, _a: t.__setitem__(0, 600.0))
    sched_exp, wf_exp = _build_relationship_scheduler_and_workflow(repo, exp_consent, (make_reg(),), dispatch_enabled=True, clock=lambda: t[0])
    res_exp = asyncio.run(wf_exp.execute(plan, authorization_expires_at=500.0))
    assert res_exp.status == "cancelled" and res_exp.terminal_reason == "expired" and res_exp.operation_id is None and calls == []
    sched_exp.release_executor()

    # 5) Preparation-failed plan -> preparation_failed, zero consent calls, zero HTTP calls.
    reg_f = make_reg()
    deny2 = _RelationshipConsent(allow=False)
    sched_f, wf_f = _build_relationship_scheduler_and_workflow(repo, deny2, (reg_f,), dispatch_enabled=True)
    failed_plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
        candidates=(_relationship_input(("f" * 64, result_ids[1])),),
        configuration_identity=reg_f.configuration_identity, scheduler=sched_f,
        limits=_default_limits(), aggregate_token_budget=150_000,
    )
    res_f = asyncio.run(wf_f.execute(failed_plan, authorization_expires_at=500.0))
    assert res_f.status == "preparation_failed" and deny2.confirm_calls == [] and calls == []
    sched_f.release_executor()

    # 6) Premise invalidated after consent and before durable authorization -> rejected before authorize_operation / HTTP.
    def _invalidate_premise(_p, _a):
        with repo.database.transaction() as db:
            db.execute(
                "DELETE FROM research_result_dependencies WHERE workspace_id='w' AND result_id=? AND dependency_kind='evidence'",
                (result_ids[0],),
            )

    reg_post = make_reg()
    post_consent = _RelationshipConsent(on_confirm=_invalidate_premise)
    sched_post, wf_post = _build_relationship_scheduler_and_workflow(repo, post_consent, (reg_post,), dispatch_enabled=True)
    with pytest.raises((ValueError, PersistenceValidationError)):
        asyncio.run(wf_post.execute(plan, authorization_expires_at=500.0))
    assert calls == []
    sched_post.release_executor()


def test_multi_relationship_execution_withholding_persistence_and_historical_reopening(tmp_path):
    repo, persistence, _claim_sched, _claim_reg, result_ids, _claim_calls = _supported_two_paper_fixture(
        tmp_path, selections=(("p1", "text"), ("p2", "text"), ("p3", "text"))
    )
    r1 = RelationshipCandidateInput(
        premise_result_ids=result_ids[:2],
        proposition=RelationshipProposition(kind="agreement", text="R1 agreement.", scientific_scope="Scope.", material_dimensions=("scope",)),
    )
    r2 = RelationshipCandidateInput(
        premise_result_ids=(result_ids[0], result_ids[2]),
        proposition=RelationshipProposition(kind="disagreement", text="R2 unsupported.", scientific_scope="Scope.", material_dimensions=("scope",)),
    )
    r3 = RelationshipCandidateInput(
        premise_result_ids=result_ids[1:],
        proposition=RelationshipProposition(kind="agreement", text="R3 insufficient.", scientific_scope="Scope.", material_dimensions=("scope",)),
    )
    r4 = RelationshipCandidateInput(
        premise_result_ids=result_ids[:2],
        proposition=RelationshipProposition(kind="superiority", text="R4 withheld superiority.", scientific_scope="Scope.", material_dimensions=("task", "dataset", "metric", "experimental_conditions", "scope")),
    )

    calls = []
    plan_box = {}

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        batch = plan_box["plan"].batches[0]
        aliases_by_rel = {
            alias: tuple(sorted({e for p in batch.permissions if p.relationship_alias == alias for e in p.permitted_aliases}))
            for alias in batch.relationship_aliases
        }
        d1 = _valid_decision("R1", aliases_by_rel["R1"])
        d2 = _valid_decision("R2", aliases_by_rel["R2"])
        d2["verdict"] = "unsupported"
        d2["justification"] = "Evidence rejects disagreement."
        d3 = _valid_decision("R3", aliases_by_rel["R3"])
        d3["verdict"] = "insufficient_evidence"
        d3["justification"] = "Insufficient evidence for agreement."
        d3["evidence_aliases"] = []
        # Provider says supported for R4 (superiority), but task is unknown -> deterministically withheld!
        d4 = _valid_decision("R4", aliases_by_rel["R4"])
        return _json_response({"decisions": [d3, d1, d4, d2]})

    reg = _mock_groq_registration(handler, name="multi-rel")
    consent = _RelationshipConsent()
    sched, wf = _build_relationship_scheduler_and_workflow(repo, consent, (reg,))
    plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2", "p3"),
        candidates=(r1, r2, r3, r4),
        configuration_identity=reg.configuration_identity, scheduler=sched,
        limits=_default_limits(), aggregate_token_budget=200_000,
    )
    plan_box["plan"] = plan
    assert len(plan.batches) == 1

    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))
    assert len(calls) == 1
    assert res.status == "completed" and res.operation_id is not None
    assert len(res.batch_results) == 1 and res.batch_results[0].status == "completed"

    c_r1, c_r2, c_r3, c_r4 = res.candidate_results
    assert (c_r1.status, c_r1.semantic_status, c_r1.verdict, c_r1.withheld, c_r1.eligible_supported) == ("supported", "supported", "supported", False, True)
    assert (c_r2.status, c_r2.semantic_status, c_r2.verdict, c_r2.withheld, c_r2.eligible_supported) == ("unsupported", "unsupported", "unsupported", False, False)
    assert (c_r3.status, c_r3.semantic_status, c_r3.verdict, c_r3.withheld, c_r3.eligible_supported) == ("insufficient_evidence", "insufficient", "insufficient_evidence", False, False)
    # Provider-supported but deterministically withheld retains raw verdict="supported" while persisted status is "unverified"!
    assert (c_r4.status, c_r4.semantic_status, c_r4.verdict, c_r4.withheld, c_r4.eligible_supported) == ("withheld", "unverified", "supported", True, False)
    assert c_r4.withholding_reason is not None and "task" in c_r4.withholding_reason
    assert len(c_r4.assessment.context) == 7

    # Exact durable counts and compact continuation descriptor check.
    op_contract = persistence.load_operation_contract("w", res.operation_id)
    auth_contract = persistence.load_authorization("w", op_contract.authorization_id)
    assert auth_contract.purpose.startswith("relationship_verification:v1:")
    assert "asset_bytes" not in auth_contract.purpose and "serialized_body" not in auth_contract.purpose
    with repo.database.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?", (res.operation_id,)).fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM research_attempt_responses WHERE workspace_id='w' AND attempt_id=?", (res.batch_results[0].attempt_id,)).fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM research_results WHERE workspace_id='w' AND operation_id=?", (res.operation_id,)).fetchone()[0] == 4
        assert db.execute("SELECT COUNT(*) FROM research_result_provenance WHERE workspace_id='w' AND operation_id=?", (res.operation_id,)).fetchone()[0] == 4
        for rid_item, cand_res in zip(res.batch_results[0].result_ids, res.candidate_results, strict=True):
            req_deps = db.execute(
                "SELECT target_result_id, dependency_identity FROM research_result_dependencies WHERE workspace_id='w' AND result_id=? AND dependency_kind='result' ORDER BY dependency_number",
                (rid_item,),
            ).fetchall()
            assert [row["target_result_id"] for row in req_deps] == list(cand_res.request.premise_result_ids)
            assert all(row["dependency_identity"].startswith("required_premise:") for row in req_deps)

    # Persisted semantic_verification and finalization eligibility boundary.
    r1_row, _ = persistence.load_result("w", c_r1.result_id)
    r4_row, _ = persistence.load_result("w", c_r4.result_id)
    assert r1_row.result["contract_version"] == RELATIONSHIP_RESULT_CONTRACT_VERSION
    assert r1_row.result["persistence_format_version"] == RELATIONSHIP_PERSISTENCE_FORMAT_VERSION
    assert r4_row.semantic_verification == "unverified"
    assert r4_row.result["verdict"] == "supported" and r4_row.result["withheld"] is True and r4_row.result["eligible_supported"] is False
    persistence.validate_prerequisite_results("w", (c_r1.result_id,), eligibility="verified_finalization")
    for non_eligible in (c_r2.result_id, c_r3.result_id, c_r4.result_id):
        with pytest.raises(PersistenceValidationError):
            persistence.validate_prerequisite_results("w", (non_eligible,), eligibility="verified_finalization")

    # Historical reopening works WITHOUT current provider registration, active retrieval indexes, or newer snapshots.
    _add_paper_with_multimodal_evidence(repo, "p1", extraction_revision="r2")
    with repo.database.transaction() as db:
        db.execute("DELETE FROM retrieval_indexes WHERE workspace_id='w'")
    reopened_r1 = open_saved_relationship_assessment(persistence, "w", c_r1.result_id)
    reopened_r4 = open_saved_relationship_assessment(persistence, "w", c_r4.result_id)
    reopened_batch = open_saved_relationship_batch(persistence, "w", res.operation_id, relationship_stage_id(0))
    assert reopened_r1.semantic_verification == "supported" and reopened_r1.assessment.eligible_supported
    assert reopened_r4.semantic_verification == "unverified" and reopened_r4.assessment.verdict == "supported" and reopened_r4.assessment.withheld
    assert len(reopened_batch.assessments) == 4
    assert open_supported_relationship_assessment(persistence, "w", c_r1.result_id).result_id == c_r1.result_id
    for non_eligible in (c_r2.result_id, c_r3.result_id, c_r4.result_id):
        with pytest.raises(ValueError, match="not an eligible supported relationship"):
            open_supported_relationship_assessment(persistence, "w", non_eligible)
    sched.release_executor()

    # Recovery with a different/empty registration set on completed operation succeeds without regenerating assessments or calling HTTP.
    other_reg = _mock_groq_registration(lambda _req: pytest.fail("must not call HTTP"), name="unrelated", context_tokens=64_000)
    sched2, wf2 = _build_relationship_scheduler_and_workflow(repo, consent, (other_reg,))
    rec = asyncio.run(wf2.recover_operation("w", res.operation_id, continue_pending=False))
    assert len(calls) == 1
    assert rec.status == "completed"
    assert [item.result_id for item in rec.candidate_results] == [item.result_id for item in res.candidate_results]
    assert wf2.open_supported_assessment("w", c_r1.result_id).result_id == c_r1.result_id
    sched2.release_executor()


def test_atomic_rollback_invalid_response_diagnostic_and_partial_batch_recovery(tmp_path):
    repo, persistence, _claim_sched, _claim_reg, result_ids, _calls = _supported_two_paper_fixture(
        tmp_path, selections=(("p1", "text"), ("p2", "text"), ("p3", "text"))
    )
    r1 = _relationship_input(result_ids[:2])
    r2 = RelationshipCandidateInput(
        premise_result_ids=(result_ids[0], result_ids[2]),
        proposition=RelationshipProposition(kind="agreement", text="Second relationship.", scientific_scope="Scope.", material_dimensions=("scope",)),
    )

    # 1) Atomic rollback on mid-batch persistence failure, followed by durable recovery without HTTP replay.
    calls_rb = []
    plan_box = {}

    def handler_rb(req: httpx.Request) -> httpx.Response:
        calls_rb.append(req)
        batch = plan_box["p"].batches[0]
        aliases_by_rel = {
            alias: tuple(sorted({e for p in batch.permissions if p.relationship_alias == alias for e in p.permitted_aliases}))
            for alias in batch.relationship_aliases
        }
        d1 = _valid_decision("R1", aliases_by_rel["R1"])
        d2 = _valid_decision("R2", aliases_by_rel["R2"])
        d2["verdict"] = "unsupported"
        d2["justification"] = "Rejected."
        return _json_response({"decisions": [d1, d2]})

    reg_rb = _mock_groq_registration(handler_rb, name="rb")
    consent_rb = _RelationshipConsent()
    sched_rb, wf_rb = _build_relationship_scheduler_and_workflow(repo, consent_rb, (reg_rb,))
    plan_rb = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2", "p3"),
        candidates=(r1, r2), configuration_identity=reg_rb.configuration_identity,
        scheduler=sched_rb, limits=_default_limits(), aggregate_token_budget=200_000,
    )
    plan_box["p"] = plan_rb
    with repo.database.transaction() as db:
        db.execute(
            "CREATE TRIGGER abort_second_rel BEFORE INSERT ON research_results "
            "WHEN NEW.stage_id = 'relationship_batch_0' AND NEW.application_validation = 'valid' AND "
            "(SELECT COUNT(*) FROM research_results WHERE workspace_id=NEW.workspace_id AND operation_id=NEW.operation_id AND stage_id=NEW.stage_id) >= 1 "
            "BEGIN SELECT RAISE(ABORT, 'simulated mid-batch rollback'); END"
        )
    res_rb = asyncio.run(wf_rb.execute(plan_rb, authorization_expires_at=500.0))
    assert len(calls_rb) == 1
    assert res_rb.status == "awaiting_persistence"
    assert persistence.result_ids_for_stage("w", res_rb.operation_id, relationship_stage_id(0)) == ()
    with repo.database.connection() as db:
        assert db.execute(
            "SELECT COUNT(*) FROM research_result_provenance WHERE workspace_id='w' AND operation_id=?",
            (res_rb.operation_id,),
        ).fetchone()[0] == 0

    with repo.database.transaction() as db:
        db.execute("DROP TRIGGER abort_second_rel")
    sched_rb.release_executor()
    reg_rb2 = _mock_groq_registration(handler_rb, name="rb")
    sched_rb2, wf_rb2 = _build_relationship_scheduler_and_workflow(repo, consent_rb, (reg_rb2,))
    rec_rb = asyncio.run(wf_rb2.recover_operation("w", res_rb.operation_id, continue_pending=False))
    assert len(calls_rb) == 1
    assert rec_rb.status == "completed"
    assert [c.status for c in rec_rb.candidate_results] == ["supported", "unsupported"]
    sched_rb2.release_executor()

    # 2) Invalid provider response persists explicit diagnostic without promotion and recovers idempotently.
    calls_inv = []
    reg_inv = _mock_groq_registration(
        lambda req: (calls_inv.append(req), _json_response({"decisions": [{"relationship_alias": "R1", "verdict": "supported",
            "justification": "Bad alias.", "evidence_aliases": ["e999"], "context": _valid_decision("R1", ["e999"])["context"]}]}) )[1],
        name="inv",
    )
    sched_inv, wf_inv = _build_relationship_scheduler_and_workflow(repo, consent_rb, (reg_inv,))
    plan_inv = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
        candidates=(r1,), configuration_identity=reg_inv.configuration_identity,
        scheduler=sched_inv, limits=_default_limits(), aggregate_token_budget=150_000,
    )
    res_inv = asyncio.run(wf_inv.execute(plan_inv, authorization_expires_at=500.0))
    assert len(calls_inv) == 1 and res_inv.status == "invalid_response"
    diag_id = res_inv.batch_results[0].diagnostic_result_id
    assert diag_id is not None and res_inv.candidate_results[0].result_id is None
    diag_row, _ = persistence.load_result("w", diag_id)
    assert diag_row.application_validation == "invalid" and diag_row.semantic_verification == "unverified"
    with pytest.raises((ValueError, PersistenceValidationError)):
        open_saved_relationship_assessment(persistence, "w", diag_id)
    sched_inv.release_executor()
    reg_inv2 = _mock_groq_registration(
        lambda req: (calls_inv.append(req), _json_response({"decisions": []}))[1],
        name="inv",
    )
    sched_inv2, wf_inv2 = _build_relationship_scheduler_and_workflow(repo, consent_rb, (reg_inv2,))
    rec_inv = asyncio.run(wf_inv2.recover_operation("w", res_inv.operation_id, continue_pending=True))
    assert len(calls_inv) == 1 and rec_inv.status == "invalid_response" and rec_inv.batch_results[0].diagnostic_result_id == diag_id
    sched_inv2.release_executor()

    # 3) Multi-batch partial failure (Batch 0 succeeds, Batch 1 hits 429) preserves Batch 0 independently.
    calls_part = []
    multi_inputs = tuple(
        RelationshipCandidateInput(
            premise_result_ids=result_ids[:2],
            proposition=RelationshipProposition(kind="agreement", text=f"Proposal {idx}.", scientific_scope="Scope.", material_dimensions=("scope",)),
        )
        for idx in range(16)
    )
    part_box = {}

    def handler_part(req: httpx.Request) -> httpx.Response:
        calls_part.append(req)
        if len(calls_part) == 1:
            b0 = part_box["p"].batches[0]
            return _json_response({"decisions": [
                _valid_decision(alias, tuple(sorted({e for p in b0.permissions if p.relationship_alias == alias for e in p.permitted_aliases})))
                for alias in b0.relationship_aliases
            ]})
        return httpx.Response(429, headers={"retry-after": "30"}, json={"error": "rate_limited"})

    reg_part = _mock_groq_registration(handler_part, name="part")
    sched_part, wf_part = _build_relationship_scheduler_and_workflow(repo, consent_rb, (reg_part,))
    plan_part = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
        candidates=multi_inputs, configuration_identity=reg_part.configuration_identity,
        scheduler=sched_part, limits=_default_limits(), aggregate_token_budget=500_000,
    )
    part_box["p"] = plan_part
    assert len(plan_part.batches) == 2
    res_part = asyncio.run(wf_part.execute(plan_part, authorization_expires_at=500.0))
    assert len(calls_part) == 2
    assert res_part.status == "partial"
    assert res_part.batch_results[0].status == "completed" and len(res_part.batch_results[0].result_ids) == 15
    assert res_part.batch_results[1].status == "rate_limited"
    assert len(open_saved_relationship_batch(persistence, "w", res_part.operation_id, relationship_stage_id(0)).assessments) == 15
    sched_part.release_executor()


def test_tampered_assessment_dependency_manifest_and_canonical_evidence_rejected(tmp_path):
    repo, persistence, _claim_sched, _claim_reg, result_ids, _calls = _supported_two_paper_fixture(
        tmp_path, selections=(("p1", "table"), ("p2", "text"))
    )
    r1 = _relationship_input(result_ids)
    plan_box = {}

    def handler(_req):
        batch = plan_box["p"].batches[0]
        aliases = tuple(sorted({e for p in batch.permissions for e in p.permitted_aliases}))
        d = _valid_decision("R1", aliases)
        d["verdict"] = "unsupported"
        d["justification"] = "Rejected by evidence."
        return _json_response({"decisions": [d]})

    reg = _mock_groq_registration(handler, name="tamper")
    consent = _RelationshipConsent()
    sched, wf = _build_relationship_scheduler_and_workflow(repo, consent, (reg,))
    plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
        candidates=(r1,), configuration_identity=reg.configuration_identity,
        scheduler=sched, limits=_default_limits(), aggregate_token_budget=200_000,
    )
    plan_box["p"] = plan
    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))
    assert res.status == "completed"
    saved_id = res.candidate_results[0].result_id
    attempt_id = res.batch_results[0].attempt_id
    sched.release_executor()

    # 1) Tampered assessment payload (unsupported -> supported) with recomputed contract digest is rejected.
    stored, prov = persistence.load_result("w", saved_id)
    bad_payload = json.loads(json.dumps(stored.result))
    bad_assessment = dict(bad_payload["assessment"])
    bad_assessment["verdict"] = "supported"
    bad_assessment["eligible_supported"] = True
    bad_assessment["decision_identity"] = _digest({k: v for k, v in bad_assessment.items() if k != "decision_identity"})
    bad_payload["verdict"] = "supported"
    bad_payload["eligible_supported"] = True
    bad_payload["assessment"] = bad_assessment
    tampered_contract = ResearchResultContract.build(
        workspace_id="w", operation_id=res.operation_id, stage_id=relationship_stage_id(0),
        manifest_id=stored.manifest_id, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="supported", result=bad_payload,
        created_at_utc=datetime(2026, 6, 1, 12, 5, tzinfo=timezone.utc),
    )
    persistence.save_result_bundle(
        tampered_contract,
        (
            ResearchResultDependency.build(workspace_id="w", result_id=tampered_contract.result_id,
                dependency_number=0, dependency_kind="result", dependency_role="required_premise", target_result_id=result_ids[0]),
            ResearchResultDependency.build(workspace_id="w", result_id=tampered_contract.result_id,
                dependency_number=1, dependency_kind="result", dependency_role="required_premise", target_result_id=result_ids[1]),
        ),
        provenance=ResearchResultProvenance.build(
            workspace_id="w", result_id=tampered_contract.result_id, operation_id=res.operation_id,
            stage_id=relationship_stage_id(0), kind="inference_attempt", attempt_id=attempt_id,
        ),
    )
    # Generic storage eligibility only verifies envelope/format/attempt/dependency metadata (not response replay),
    # so a fully rehashed forged payload sharing valid attempt provenance is accepted at the generic persistence layer,
    # whereas authoritative relationship reopening rejects it fail-closed.
    assert persistence.validate_prerequisite_results("w", (tampered_contract.result_id,), eligibility="verified_finalization")[0].result_id == tampered_contract.result_id
    with pytest.raises(ValueError, match="differs from revalidated provider response"):
        open_saved_relationship_assessment(persistence, "w", tampered_contract.result_id)
    with pytest.raises(ValueError, match="differs from revalidated provider response"):
        open_supported_relationship_assessment(persistence, "w", tampered_contract.result_id)
    # Valid non-supported saved result is also rejected by open_supported_relationship_assessment.
    with pytest.raises(ValueError, match="not an eligible supported relationship"):
        open_supported_relationship_assessment(persistence, "w", saved_id)

    # 2) Tampered required_premise dependency on the valid saved assessment is rejected.
    with repo.database.transaction() as db:
        deleted_dep = db.execute(
            "SELECT * FROM research_result_dependencies WHERE workspace_id='w' AND result_id=? AND dependency_kind='result' ORDER BY dependency_number DESC LIMIT 1",
            (saved_id,),
        ).fetchone()
        db.execute(
            "DELETE FROM research_result_dependencies WHERE workspace_id='w' AND result_id=? AND dependency_number=?",
            (saved_id, deleted_dep["dependency_number"]),
        )
    with pytest.raises(ValueError, match="dependencies disagree"):
        open_saved_relationship_assessment(persistence, "w", saved_id)
    # Restore dependency row and verify reopening succeeds again before next tamper test.
    with repo.database.transaction() as db:
        db.execute(
            "INSERT INTO research_result_dependencies VALUES (?,?,?,?,?,?,?,?,?)",
            tuple(deleted_dep[col] for col in ("workspace_id", "result_id", "dependency_number", "dependency_kind",
                "target_result_id", "manifest_id", "snapshot_id", "evidence_id", "dependency_identity")),
        )
    assert open_saved_relationship_assessment(persistence, "w", saved_id).result_id == saved_id

    # 3) Tampered manifest row in SQLite is rejected.
    with repo.database.transaction() as db:
        orig_manifest_sha = db.execute(
            "SELECT content_sha256 FROM research_manifests WHERE workspace_id='w' AND manifest_id=?",
            (stored.manifest_id,),
        ).fetchone()["content_sha256"]
        db.execute("DROP TRIGGER research_manifests_immutable_update")
        db.execute(
            "UPDATE research_manifests SET content_sha256=? WHERE workspace_id='w' AND manifest_id=?",
            ("0" * 64, stored.manifest_id),
        )
    with pytest.raises(Exception):
        open_saved_relationship_assessment(persistence, "w", saved_id)
    with repo.database.transaction() as db:
        db.execute(
            "UPDATE research_manifests SET content_sha256=? WHERE workspace_id='w' AND manifest_id=?",
            (orig_manifest_sha, stored.manifest_id),
        )
    assert open_saved_relationship_assessment(persistence, "w", saved_id).result_id == saved_id

    # 4) Missing canonical visual evidence asset on disk fails closed during reopening.
    image_rep = next(rep for rep in plan.batches[0].manifest.representations if rep.modality == "image")
    image_binding = next(b.candidate for b in plan.batches[0].manifest.candidate_bindings if b.candidate.evidence_id == image_rep.evidence_id)
    asset_path = repo.resolve_snapshot_asset(
        "w", image_binding.snapshot_id,
        AssetReference(asset_id=image_rep.asset_id, content_sha256=image_rep.content_sha256, media_type=image_rep.media_type),
    )
    asset_path.unlink()
    with pytest.raises(Exception):
        open_saved_relationship_assessment(persistence, "w", saved_id)


def test_post_inference_premise_invalidation_during_transport_blocks_persistence_and_eligibility(tmp_path):
    repo, persistence, _claim_sched, _claim_reg, result_ids, _calls = _supported_two_paper_fixture(
        tmp_path, selections=(("p1", "text"), ("p2", "text"))
    )
    r1 = _relationship_input(result_ids)
    calls = []
    plan_box = {}

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        # Invalidate participating premise result_ids[0] DURING mock transport after pre-dispatch validation passed.
        with repo.database.transaction() as db:
            db.execute(
                "DELETE FROM research_result_dependencies WHERE workspace_id='w' AND result_id=? AND dependency_kind='evidence'",
                (result_ids[0],),
            )
        batch = plan_box["p"].batches[0]
        aliases = tuple(sorted({e for p in batch.permissions for e in p.permitted_aliases}))
        return _json_response({"decisions": [_valid_decision("R1", aliases)]})

    reg = _mock_groq_registration(handler, name="mid-transport-invalidate")
    consent = _RelationshipConsent()
    sched, wf = _build_relationship_scheduler_and_workflow(repo, consent, (reg,))
    plan = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
        candidates=(r1,), configuration_identity=reg.configuration_identity,
        scheduler=sched, limits=_default_limits(), aggregate_token_budget=200_000,
    )
    plan_box["p"] = plan
    res = asyncio.run(wf.execute(plan, authorization_expires_at=500.0))

    assert len(calls) == 1
    assert res.status == "execution_failed"
    assert res.batch_results[0].status == "execution_failed"
    assert res.batch_results[0].assessments == ()
    assert res.batch_results[0].result_ids == ()
    assert "no longer authoritatively valid before persistence" in (res.batch_results[0].reason or "")
    assert res.candidate_results[0].status == "execution_failed"
    assert res.candidate_results[0].semantic_status == "unverified"
    assert res.candidate_results[0].eligible_supported is False
    assert res.candidate_results[0].assessment is None
    assert res.candidate_results[0].result_id is None
    assert persistence.result_ids_for_stage("w", res.operation_id, relationship_stage_id(0)) == ()

    # Recovery also fails closed without persisting or returning an eligible assessment, with zero HTTP calls.
    sched.release_executor()
    reg2 = _mock_groq_registration(lambda _req: pytest.fail("must not replay HTTP"), name="mid-transport-invalidate")
    sched2, wf2 = _build_relationship_scheduler_and_workflow(repo, consent, (reg2,))
    rec = asyncio.run(wf2.recover_operation("w", res.operation_id, continue_pending=False))
    assert len(calls) == 1
    assert rec.status == "execution_failed"
    assert rec.batch_results[0].assessments == ()
    assert rec.candidate_results[0].eligible_supported is False
    assert rec.candidate_results[0].semantic_status == "unverified"
    assert persistence.result_ids_for_stage("w", res.operation_id, relationship_stage_id(0)) == ()
    sched2.release_executor()


def test_relationship_recovery_unknown_outcome_cancellation_and_continuation(tmp_path):
    repo, persistence, _claim_sched, _claim_reg, result_ids, _calls = _supported_two_paper_fixture(
        tmp_path, selections=(("p1", "text"), ("p2", "text"), ("p3", "text"))
    )
    inputs_16 = tuple(
        RelationshipCandidateInput(
            premise_result_ids=result_ids[:2],
            proposition=RelationshipProposition(kind="agreement", text=f"Item {idx}.", scientific_scope="Scope.", material_dimensions=("scope",)),
        )
        for idx in range(16)
    )

    # 1) Unknown remote outcome (ReadTimeout) is never replayed and blocks pending Batch 1.
    calls_u = []
    reg_u = _mock_groq_registration(
        lambda req: (calls_u.append(req), (_ for _ in ()).throw(httpx.ReadTimeout("timeout after send", request=req)))[1],
        name="rel-unk",
    )
    consent_u = _RelationshipConsent()
    sched_u, wf_u = _build_relationship_scheduler_and_workflow(repo, consent_u, (reg_u,))
    plan_u = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
        candidates=inputs_16, configuration_identity=reg_u.configuration_identity,
        scheduler=sched_u, limits=_default_limits(), aggregate_token_budget=500_000,
    )
    res_u = asyncio.run(wf_u.execute(plan_u, authorization_expires_at=500.0))
    assert len(calls_u) == 1
    assert res_u.status == "outcome_unknown"
    assert res_u.batch_results[0].status == "outcome_unknown"
    assert res_u.batch_results[1].status == "not_attempted"
    sched_u.release_executor()

    reg_u2 = _mock_groq_registration(lambda req: calls_u.append(req), name="rel-unk")
    sched_u2, wf_u2 = _build_relationship_scheduler_and_workflow(repo, consent_u, (reg_u2,))
    rec_u = asyncio.run(wf_u2.recover_operation("w", res_u.operation_id, continue_pending=True))
    assert len(calls_u) == 1 and rec_u.status == "outcome_unknown"
    sched_u2.release_executor()

    # 2) Pre-dispatch cancellation after Batch 0 prevents Batch 1 dispatch while preserving Batch 0.
    calls_can = []
    can_box = {}

    def handler_can(req: httpx.Request) -> httpx.Response:
        calls_can.append(req)
        b0 = can_box["p"].batches[0]
        return _json_response({"decisions": [
            _valid_decision(alias, tuple(sorted({e for p in b0.permissions if p.relationship_alias == alias for e in p.permitted_aliases})))
            for alias in b0.relationship_aliases
        ]})

    reg_can = _mock_groq_registration(handler_can, name="rel-can")
    consent_can = _RelationshipConsent()
    sched_can, wf_can = _build_relationship_scheduler_and_workflow(repo, consent_can, (reg_can,))
    plan_can = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
        candidates=inputs_16, configuration_identity=reg_can.configuration_identity,
        scheduler=sched_can, limits=_default_limits(), aggregate_token_budget=500_000,
    )
    can_box["p"] = plan_can
    auth_can = wf_can._build_authorization(plan_can, authorization_expires_at=500.0)
    grant_can = asyncio.run(consent_can.confirm_exact_relationship_verification(plan_can, auth_can))
    op_can = asyncio.run(sched_can.authorize_operation(auth_can, expected_receipt_id=grant_can.receipt_id))
    for b in plan_can.batches:
        persistence.save_prepared_request(
            operation_id=op_can, stage_id=relationship_stage_id(b.batch_index),
            manifest=b.manifest, request=b.request, payload=b.payload,
            accounting=b.accounting, created_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        )
    asyncio.run(sched_can.dispatch(operation_id=op_can, stage=relationship_stage_id(0),
        manifest=plan_can.batches[0].manifest, request=plan_can.batches[0].request))
    sched_can.cancel(op_can)
    sched_can.release_executor()
    reg_can2 = _mock_groq_registration(handler_can, name="rel-can")
    sched_can2, wf_can2 = _build_relationship_scheduler_and_workflow(repo, consent_can, (reg_can2,))
    rec_can = asyncio.run(wf_can2.recover_operation("w", op_can, continue_pending=True))
    assert len(calls_can) == 1
    assert rec_can.status == "partial" and rec_can.terminal_reason == "cancelled"
    assert rec_can.batch_results[0].status == "completed" and rec_can.batch_results[1].status == "cancelled"
    sched_can2.release_executor()

    # 3) Active pending continuation requires matching registration & continue_pending=True.
    calls_cont = []
    cont_box = {}

    def handler_cont(req: httpx.Request) -> httpx.Response:
        calls_cont.append(req)
        idx = len(calls_cont) - 1
        b = cont_box["p"].batches[idx]
        return _json_response({"decisions": [
            _valid_decision(alias, tuple(sorted({e for p in b.permissions if p.relationship_alias == alias for e in p.permitted_aliases})))
            for alias in b.relationship_aliases
        ]})

    reg_cont = _mock_groq_registration(handler_cont, name="rel-cont")
    reg_stale = _mock_groq_registration(handler_cont, name="rel-stale", context_tokens=64_000)
    consent_cont = _RelationshipConsent()
    sched_cont, wf_cont = _build_relationship_scheduler_and_workflow(repo, consent_cont, (reg_cont,))
    plan_cont = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2"),
        candidates=inputs_16, configuration_identity=reg_cont.configuration_identity,
        scheduler=sched_cont, limits=_default_limits(), aggregate_token_budget=500_000,
    )
    cont_box["p"] = plan_cont
    auth_cont = wf_cont._build_authorization(plan_cont, authorization_expires_at=500.0)
    grant_cont = asyncio.run(consent_cont.confirm_exact_relationship_verification(plan_cont, auth_cont))
    op_cont = asyncio.run(sched_cont.authorize_operation(auth_cont, expected_receipt_id=grant_cont.receipt_id))
    for b in plan_cont.batches:
        persistence.save_prepared_request(
            operation_id=op_cont, stage_id=relationship_stage_id(b.batch_index),
            manifest=b.manifest, request=b.request, payload=b.payload,
            accounting=b.accounting, created_at_utc=datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc),
        )
    asyncio.run(sched_cont.dispatch(operation_id=op_cont, stage=relationship_stage_id(0),
        manifest=plan_cont.batches[0].manifest, request=plan_cont.batches[0].request))
    sched_cont.release_executor()

    # Stale registration refuses Batch 1 without HTTP while recovering Batch 0.
    sched_stale, wf_stale = _build_relationship_scheduler_and_workflow(repo, consent_cont, (reg_stale,))
    rec_stale = asyncio.run(wf_stale.recover_operation("w", op_cont, continue_pending=True))
    assert len(calls_cont) == 1
    assert rec_stale.batch_results[0].status == "completed" and rec_stale.batch_results[1].status == "execution_failed"
    sched_stale.release_executor()

    # Matching registration with continue_pending=False leaves Batch 1 not_attempted.
    reg_cont2 = _mock_groq_registration(handler_cont, name="rel-cont")
    sched_c2, wf_c2 = _build_relationship_scheduler_and_workflow(repo, consent_cont, (reg_cont2,))
    rec_passive = asyncio.run(wf_c2.recover_operation("w", op_cont, continue_pending=False))
    assert len(calls_cont) == 1 and [b.status for b in rec_passive.batch_results] == ["completed", "not_attempted"]

    # Matching registration with continue_pending=True dispatches Batch 1 once, then idempotent repeat does 0 calls.
    rec_active = asyncio.run(wf_c2.recover_operation("w", op_cont, continue_pending=True))
    assert len(calls_cont) == 2 and rec_active.execution_source == "durable_continuation" and rec_active.status == "completed"
    rec_repeat = asyncio.run(wf_c2.recover_operation("w", op_cont, continue_pending=True))
    assert len(calls_cont) == 2 and rec_repeat.status == "completed"
    sched_c2.release_executor()

    # 4) Pre-stage-1 premise invalidation during multi-batch execution blocks Stage 1 dispatch while preserving Stage 0.
    calls_pre = []
    pre_box = {}
    multi_b1_diff_premise = tuple(
        RelationshipCandidateInput(
            premise_result_ids=result_ids[:2] if idx < 15 else (result_ids[0], result_ids[2]),
            proposition=RelationshipProposition(kind="agreement", text=f"Precheck {idx}.", scientific_scope="Scope.", material_dimensions=("scope",)),
        )
        for idx in range(16)
    )

    def handler_pre(req: httpx.Request) -> httpx.Response:
        calls_pre.append(req)
        b0 = pre_box["p"].batches[0]
        # Invalidate result_ids[2] (used ONLY in Batch 1) right after Batch 0 HTTP call returns!
        with repo.database.transaction() as db:
            db.execute(
                "DELETE FROM research_result_dependencies WHERE workspace_id='w' AND result_id=? AND dependency_kind='evidence'",
                (result_ids[2],),
            )
        return _json_response({"decisions": [
            _valid_decision(alias, tuple(sorted({e for p in b0.permissions if p.relationship_alias == alias for e in p.permitted_aliases})))
            for alias in b0.relationship_aliases
        ]})

    reg_pre = _mock_groq_registration(handler_pre, name="rel-pre")
    sched_pre, wf_pre = _build_relationship_scheduler_and_workflow(repo, consent_cont, (reg_pre,))
    plan_pre = plan_relationship_batches(
        persistence=persistence, workspace_id="w", paper_ids=("p1", "p2", "p3"),
        candidates=multi_b1_diff_premise, configuration_identity=reg_pre.configuration_identity,
        scheduler=sched_pre, limits=_default_limits(), aggregate_token_budget=500_000,
    )
    pre_box["p"] = plan_pre
    res_pre = asyncio.run(wf_pre.execute(plan_pre, authorization_expires_at=500.0))
    assert len(calls_pre) == 1
    assert res_pre.status == "partial"
    assert res_pre.batch_results[0].status == "completed"
    assert res_pre.batch_results[1].status == "execution_failed"
    assert "pre-dispatch premise revalidation" in (res_pre.batch_results[1].reason or "")
    assert len(open_saved_relationship_batch(persistence, "w", res_pre.operation_id, relationship_stage_id(0)).assessments) == 15
    sched_pre.release_executor()
