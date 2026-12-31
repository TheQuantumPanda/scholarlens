"""Contract checks for the verified synthesis coordinator.

Persistence and inference integration coverage for the child boundaries remains in the
grounded synthesis, inventory, ownership, and verification workflow suites.
"""
from __future__ import annotations

import asyncio
from dataclasses import replace
import httpx

import pytest

from scholarlens.core.grounded_synthesis import SynthesisRequest
from scholarlens.core.accounting import accounting_identity
from scholarlens.core.inference import InferenceTransportMetadata, ResearchInferenceResponse
from scholarlens.core.verified_synthesis import (
    SynthesisPositionCoverage,
    VerifiedSynthesisExecution,
)
from scholarlens.core.verified_workflow import ContractVersionBinding, VerifiedWorkflowContract
from scholarlens.core.research_evidence import AssemblyRequirements
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.database import SQLiteDatabase
from scholarlens.storage.repository import LocalRepository
from test_verified_synthesis_inventory import _build_synthesis_env, _limits


def test_synthesis_request_preserves_absent_and_supplied_topic():
    absent = SynthesisRequest(workspace_id="w", paper_ids=("p1", "p2"), aspect_ids=("methodology",))
    supplied = SynthesisRequest(workspace_id="w", paper_ids=("p1", "p2"), aspect_ids=("methodology",), topic="robustness")
    assert absent.topic is None
    assert supplied.topic == "robustness"


@pytest.mark.parametrize("token_ceiling,request_ceiling", [(0, 1), (1, 0), (-1, 1), (1, -1)])
def test_execution_contract_rejects_zero_and_invalid_ceilings(token_ceiling, request_ceiling):
    with pytest.raises(ValueError):
        VerifiedWorkflowContract.build(workflow_type="research_synthesis", workspace_id="w",
        paper_ids=("p1", "p2"), original_input={"kind": "new_research_synthesis",
            "paper_ids": ["p1", "p2"], "aspect_ids": ["methodology"], "topic": None,
            "input_identity": "a" * 64, "plan_identity": "b" * 64},
        contract_versions=(ContractVersionBinding(name="grounded_synthesis", version="grounded-synthesis-v1"),
            ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1"),
            ContractVersionBinding(name="relationship_verification", version="multimodal-relationship-plan-v2")),
            token_ceiling=token_ceiling, request_ceiling=request_ceiling)


@pytest.mark.parametrize("token_ceiling,request_ceiling", [(0, 2), (2, 0), (-1, 2), (2, -1)])
def test_prepare_new_rejects_zero_and_invalid_workflow_ceilings_without_mutation(
        tmp_path, token_ceiling, request_ceiling):
    env, coordinator, _prepared, _allowed = _prepare_coordinator(tmp_path)
    env["calls"].clear()
    before = env["persistence"].workflow_results("w", _prepared.workflow.workflow_id)
    with pytest.raises(ValueError, match="workflow token and request ceilings must be positive"):
        coordinator.prepare_new(env["prep"].request_input, search=env["search"], index_bindings=env["bindings"],
            requirements=AssemblyRequirements(), limits=_limits(), registration=env["registration"],
            reservation_limit=100_000, token_ceiling=token_ceiling, request_ceiling=request_ceiling,
            authorization_expires_at=500.0)
    assert env["calls"] == []
    assert env["persistence"].workflow_results("w", _prepared.workflow.workflow_id) == before


def test_coverage_contract_keeps_empty_positions_and_unexecuted_claims_distinct():
    position = SynthesisPositionCoverage(paper_id="p1", aspect_id="methods",
                                         position_status="no_extracted_findings")
    execution = VerifiedSynthesisExecution(workflow_id="a" * 64, positions=(position,))
    assert execution.positions[0].finding_ids == ()
    assert execution.findings == ()
    assert execution.requested_operation_coverage == "unverified"


def _prepare_coordinator(tmp_path, *, denied_claim=False, token_ceiling=500_000, request_ceiling=20,
                         supplementary_evidence=False, duplicate_relationship=False,
                         aspect_ids=("evaluation_results",), topic="synthetic cross-paper topic", paper_count=2):
    env = _build_synthesis_env(tmp_path, aspect_ids=aspect_ids, with_relationships=True,
                               topic=topic, supplementary_evidence=supplementary_evidence,
                               duplicate_relationship=duplicate_relationship, paper_count=paper_count)
    env["calls"].clear()
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow

    coordinator = VerifiedSynthesisWorkflow(synthesis=env["syn_workflow"], claims=env["claim_workflow"],
                                             persistence=env["persistence"])
    prepared = coordinator.prepare_new(env["prep"].request_input, search=env["search"],
        index_bindings=env["bindings"], requirements=AssemblyRequirements(), limits=_limits(),
        registration=env["registration"], reservation_limit=100_000, token_ceiling=token_ceiling,
        request_ceiling=request_ceiling, authorization_expires_at=500.0)
    env["state"]["preparation"] = prepared.preparation
    original_execute = coordinator.claims.execute
    allowed = {"value": not denied_claim}

    async def execute(plan, **kwargs):
        env["state"]["claim_plan"] = plan
        if not allowed["value"]:
            original_confirm = coordinator.claims.consent.confirm_exact_verification

            async def deny(*_args):
                return None

            coordinator.claims.consent.confirm_exact_verification = deny
            try:
                return await original_execute(plan, **kwargs)
            finally:
                coordinator.claims.consent.confirm_exact_verification = original_confirm
        return await original_execute(plan, **kwargs)

    coordinator.claims.execute = execute
    return env, coordinator, prepared, allowed


def _track_claim_plan(env, coordinator):
    original = coordinator.claims.execute
    async def tracked(plan, **kwargs):
        env["state"]["claim_plan"] = plan
        return await original(plan, **kwargs)
    coordinator.claims.execute = tracked


def _enable_relationships(env, coordinator):
    from scholarlens.core.relationship_workflow import RelationshipVerificationWorkflow
    relationship_workflow = RelationshipVerificationWorkflow(repository=env["repo"],
        scheduler=env["scheduler"], consent=env["consent"], persistence=env["persistence"],
        monotonic=lambda: env["state"]["time"])
    dispatch = env["scheduler"].dispatch
    async def tracked_dispatch(**kwargs):
        try:
            return await dispatch(**kwargs)
        except Exception as exc:
            env["state"]["dispatch_error"] = f"{type(exc).__name__}: {exc}"
            raise
    env["scheduler"].dispatch = tracked_dispatch
    execute = relationship_workflow.execute

    async def tracked(plan, **kwargs):
        env["state"]["relationship_plan"] = plan
        env["state"]["relationship_plan_history"].append(plan)
        try:
            return await execute(plan, **kwargs)
        finally:
            env["state"]["relationship_plan"] = None

    relationship_workflow.execute = tracked
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow
    checked = VerifiedSynthesisWorkflow(synthesis=coordinator.synthesis, claims=coordinator.claims,
        relationships=relationship_workflow, persistence=coordinator.persistence)
    coordinator.relationships = checked.relationships
    return relationship_workflow


def _exact_attempt_token_charges(env, ledger):
    charges = []
    for reservation in ledger["reservations"]:
        if not reservation["operation_id"]:
            continue
        for attempt in env["scheduler"].attempts_for_operation(reservation["operation_id"]):
            charges.append(attempt.provider_reported_tokens if attempt.usage_reliable and
                attempt.provider_reported_tokens is not None else attempt.estimated_reserved_tokens)
    return sum(charges)


def test_relationship_coordinator_uses_separate_authorization_and_associates_exact_result(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    relationships = _enable_relationships(env, coordinator)
    grounded = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert grounded.parent_result_id
    assert len(grounded.relationship_coverage) == 1
    assert grounded.relationship_coverage[0].eligible
    zero = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_relationship_requests=0))
    assert zero.relationship_coverage[0].eligible and zero.relationship_coverage[0].operational_state == "capacity_limited"
    assert env["state"]["relationship_consent_calls"] == 0
    assert not env["state"]["relationship_plan_history"]
    assert not [row for row in env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["reservations"]
        if row["role"] == "relationship_verification"]
    result = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert result.parent_result_id == grounded.parent_result_id
    assert len(result.relationship_coverage) == 1
    coverage = result.relationship_coverage[0]
    assert coverage.eligible and coverage.relationship_result_id, (result.relationships.candidate_results,
        result.relationships.batch_results, env["calls"], env["state"].get("dispatch_error"))
    assert coverage.scientific_verdict == "supported"
    assert coverage.canonical_candidate_id
    assert len(env["calls"]) == 3  # one generation, one batched claims request, one relationship request
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert [row["role"] for row in ledger["reservations"]].count("relationship_verification") == 1
    assert len(env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
        role="relationship_verification")) == 1
    assert ledger["request_attempts"] == 3
    assert ledger["requests_reserved"] == 0 and ledger["tokens_reserved"] == 0
    relationship_reservation = next(row for row in ledger["reservations"]
        if row["role"] == "relationship_verification")
    relationship_stages = __import__("json").loads(relationship_reservation["stage_bindings_json"])
    relationship_tokens = sum(row["reserved_tokens"] for row in relationship_stages)
    assert relationship_tokens > 0
    assert ledger["tokens_consumed"] == _exact_attempt_token_charges(env, ledger)
    assert len(coordinator.relationships.scheduler.attempts_for_operation(relationship_reservation["operation_id"])) == 1
    assert relationships is coordinator.relationships
    repeated = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_relationship_requests=0))
    assert repeated.relationship_coverage == result.relationship_coverage
    assert len(env["calls"]) == 3
    with pytest.raises(ValueError, match="request limit must be nonnegative"):
        asyncio.run(coordinator.verify_relationships(prepared.workflow,
            relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
            authorization_expires_at=500.0, max_relationship_requests=-1))
    assert len(env["calls"]) == 3
    assert env["persistence"].workflow_record("w", prepared.workflow.workflow_id) == ledger


def test_relationship_denial_is_visible_and_later_explicit_call_executes_once(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    _enable_relationships(env, coordinator)
    grounded = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    env["state"]["relationship_denied"] = True
    denied = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert not denied.relationship_coverage[0].relationship_result_id
    assert denied.relationship_coverage[0].scientific_verdict is None
    assert denied.relationship_coverage[0].operational_state == "authorization_denied_or_unavailable"
    assert len(env["calls"]) == 2
    env["state"]["relationship_denied"] = False
    continued = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert continued.parent_result_id == grounded.parent_result_id
    assert continued.relationship_coverage[0].relationship_result_id
    assert continued.relationship_coverage[0].scientific_verdict == "supported"
    assert len(env["calls"]) == 3


def test_historical_parent_requires_explicit_claim_and_relationship_authorization(tmp_path):
    env = _build_synthesis_env(tmp_path, aspect_ids=("evaluation_results",), with_relationships=True)
    generation_call_count = len(env["calls"])
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow
    coordinator = VerifiedSynthesisWorkflow(synthesis=env["syn_workflow"], claims=env["claim_workflow"],
        persistence=env["persistence"])
    _track_claim_plan(env, coordinator)
    workflow = coordinator.start_existing("w", env["executed"].result_id,
        token_ceiling=500_000, request_ceiling=20)
    relationships = _enable_relationships(env, coordinator)
    assert len(env["calls"]) == generation_call_count
    assert not env["persistence"].workflow_results("w", workflow.workflow_id,
        role="relationship_verification")
    claims = asyncio.run(coordinator.verify_existing(workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert claims.parent_result_id == env["executed"].result_id
    assert claims.findings and all(item.result_id and item.verdict == "supported" for item in claims.findings)
    assert len(env["calls"]) == generation_call_count + 1
    assert env["state"]["relationship_consent_calls"] == 0
    result = asyncio.run(coordinator.verify_relationships(workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert result.parent_result_id == env["executed"].result_id
    assert result.relationship_coverage and result.relationship_coverage[0].relationship_result_id
    assert len(env["calls"]) == generation_call_count + 2
    assert env["state"]["relationship_consent_calls"] == 1
    association = env["persistence"].workflow_results("w", workflow.workflow_id,
        role="relationship_verification")
    assert len(association) == 1
    assert association[0]["operation_id"] == result.relationships.operation_id
    ledger = env["persistence"].workflow_record("w", workflow.workflow_id)
    assert ledger["request_attempts"] == 2
    assert ledger["tokens_consumed"] == _exact_attempt_token_charges(env, ledger)
    assert relationships is coordinator.relationships

    from scholarlens.core.grounded_synthesis import prepare_grounded_synthesis
    second_request = SynthesisRequest(workspace_id="w", paper_ids=env["executed"].candidate.paper_ids,
        topic="a separate historical parent for workflow isolation", aspect_ids=("evaluation_results",))
    second_preparation = prepare_grounded_synthesis(env["repo"], env["search"], second_request,
        index_bindings=env["bindings"], registration=env["registration"],
        requirements=AssemblyRequirements(), limits=_limits(), reservation_limit=100_000)
    env["state"]["preparation"] = second_preparation
    second_plan = env["syn_workflow"].execution_plan(second_preparation, reservation_limit=100_000,
        authorization_expires_at=500.0)
    second_parent = asyncio.run(env["syn_workflow"].execute(second_plan))
    assert second_parent.result_id and second_parent.result_id != env["executed"].result_id
    second = coordinator.start_existing("w", second_parent.result_id, token_ceiling=500_000, request_ceiling=20)
    assert not env["persistence"].workflow_results("w", second.workflow_id,
        role="relationship_verification")
    second_claims = asyncio.run(coordinator.verify_existing(second,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert second_claims.parent_result_id == second_parent.result_id
    second_result = asyncio.run(coordinator.verify_relationships(second,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert second_result.relationship_coverage[0].relationship_result_id
    assert second_result.relationship_coverage[0].relationship_result_id != result.relationship_coverage[0].relationship_result_id
    assert len(env["persistence"].workflow_results("w", second.workflow_id,
        role="relationship_verification")) == 1

    before = env["persistence"].workflow_record("w", workflow.workflow_id)
    from scholarlens.core.relationship_workflow import RelationshipVerificationWorkflow
    incompatible = RelationshipVerificationWorkflow(repository=object(), scheduler=env["scheduler"],
        consent=env["consent"], persistence=env["persistence"], monotonic=lambda: env["state"]["time"])
    with pytest.raises(ValueError, match="share repository, scheduler, and persistence"):
        VerifiedSynthesisWorkflow(synthesis=coordinator.synthesis, claims=coordinator.claims,
            relationships=incompatible, persistence=coordinator.persistence)
    assert env["persistence"].workflow_record("w", workflow.workflow_id) == before


def test_exhausted_cumulative_request_and_token_capacity_prevents_relationship_consent(tmp_path):
    env = _build_synthesis_env(tmp_path, aspect_ids=("evaluation_results",), with_relationships=True)
    from scholarlens.core.claim_verification import candidates_from_persisted_result, plan_verification_batches
    from scholarlens.core.research_evidence import ResearchScope
    candidates = candidates_from_persisted_result(env["persistence"], "w", env["executed"].result_id,
        "grounded_synthesis", synthesis_workflow=env["syn_workflow"])
    claim_plan = plan_verification_batches(env["persistence"], ResearchScope(workspace_id="w",
        paper_ids=env["executed"].candidate.paper_ids), candidates,
        registration=env["scheduler"].registered_client(env["registration"].configuration_identity),
        limits=_limits(), aggregate_token_budget=500_000, max_requests=20)
    claim_tokens = sum(batch.accounting.total_token_reservation for batch in claim_plan.batches)
    claim_requests = len(claim_plan.batches)
    assert claim_tokens > 0 and claim_requests > 0
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow
    coordinator = VerifiedSynthesisWorkflow(synthesis=env["syn_workflow"], claims=env["claim_workflow"],
        persistence=env["persistence"])
    _track_claim_plan(env, coordinator)
    workflow = coordinator.start_existing("w", env["executed"].result_id,
        token_ceiling=claim_tokens, request_ceiling=claim_requests + 1)
    env["state"]["claim_full_reservation_usage"] = True
    _enable_relationships(env, coordinator)
    claims = asyncio.run(coordinator.verify_existing(workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=20))
    assert claims.findings and all(item.result_id for item in claims.findings)
    ledger = env["persistence"].workflow_record("w", workflow.workflow_id)
    assert ledger["tokens_consumed"] == claim_tokens and ledger["tokens_reserved"] == 0
    assert ledger["request_attempts"] == claim_requests
    before = len(env["calls"])
    result = asyncio.run(coordinator.verify_relationships(workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    after = env["persistence"].workflow_record("w", workflow.workflow_id)
    assert result.relationship_coverage and all(item.eligible and not item.relationship_result_id
        and item.operational_state == "capacity_limited" for item in result.relationship_coverage)
    assert len(env["calls"]) == before
    assert env["state"]["relationship_consent_calls"] == 0
    assert after["request_attempts"] == claim_requests and after["tokens_consumed"] == claim_tokens
    assert not [row for row in after["reservations"] if row["role"] == "relationship_verification"]


def test_exhausted_cumulative_request_capacity_prevents_relationship_consent(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path, request_ceiling=2)
    _enable_relationships(env, coordinator)
    grounded = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    before = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert before["request_attempts"] == 2
    result = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    after = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert grounded.parent_result_id
    assert result.relationship_coverage and all(item.eligible and item.operational_state == "capacity_limited"
        and not item.relationship_result_id for item in result.relationship_coverage)
    assert after["request_attempts"] == before["request_attempts"]
    assert env["state"]["relationship_consent_calls"] == 0
    assert not [row for row in after["reservations"] if row["role"] == "relationship_verification"]


def test_mixed_supported_unsupported_and_insufficient_premises_preserve_complete_blocked_coverage(tmp_path):
    env = _build_synthesis_env(tmp_path, aspect_ids=("evaluation_results", "limitations"),
        with_relationships=True)
    env["calls"].clear()
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow
    coordinator = VerifiedSynthesisWorkflow(synthesis=env["syn_workflow"], claims=env["claim_workflow"],
        persistence=env["persistence"])
    _track_claim_plan(env, coordinator)
    prepared = coordinator.prepare_new(env["prep"].request_input, search=env["search"],
        index_bindings=env["bindings"], requirements=AssemblyRequirements(), limits=_limits(),
        registration=env["registration"], reservation_limit=100_000, token_ceiling=500_000,
        request_ceiling=20, authorization_expires_at=500.0)
    _enable_relationships(env, coordinator)
    generated = asyncio.run(coordinator.execute_new(prepared))
    blocked_proposition = generated.relationship_propositions[-1]
    assert len(blocked_proposition.premise_finding_ids) >= 2
    finding_candidates = {item.finding_id: item.candidate.candidate_id for item in generated.findings}
    env["state"]["claim_verdicts"] = {
        finding_candidates[blocked_proposition.premise_finding_ids[0]]: "unsupported",
        finding_candidates[blocked_proposition.premise_finding_ids[1]]: "insufficient_evidence",
    }
    claim_coverage = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    result = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    coverage = result.relationship_coverage
    assert len(coverage) == 2
    assert [item.relationship_id for item in coverage] == [item.relationship_id for item in result.relationship_propositions]
    eligible, blocked = next(item for item in coverage if item.eligible), next(item for item in coverage if not item.eligible)
    assert eligible.relationship_result_id and eligible.scientific_verdict == "supported"
    assert blocked.relationship_result_id is None and blocked.scientific_verdict is None
    assert blocked.relationship_id == blocked_proposition.relationship_id
    assert blocked.premise_finding_ids == blocked_proposition.premise_finding_ids
    assert [item.scientific_verdict for item in blocked.premises] == ["unsupported", "insufficient_evidence"]
    assert all(item.operational_state == "completed" for item in blocked.premises)
    assert all(item.scientific_reason and "Synthetic claim" in item.scientific_reason for item in blocked.premises)
    assert [item.finding_id for item in blocked.premises] == list(blocked.premise_finding_ids)
    assert [item.candidate_id for item in blocked.premises] == [finding_candidates[fid]
        for fid in blocked_proposition.premise_finding_ids]
    assert all(item.claim_result_id for item in blocked.premises)
    assert [item.claim_result_id for item in blocked.premises] == [next(item.result_id for item in claim_coverage.findings
        if item.candidate.candidate_id == candidate_id) for candidate_id in
            [finding_candidates[fid] for fid in blocked_proposition.premise_finding_ids]]
    blocked_claims = [item for item in claim_coverage.findings if item.candidate.candidate_id in
        {premise.candidate_id for premise in blocked.premises}]
    assert all(item.result_id and item.candidate.scientific_conditions and item.candidate.relevant_limitations
        for item in blocked_claims)
    assert len(env["state"]["relationship_plan_history"]) == 1
    assert len(env["state"]["relationship_plan_history"][0].requests) == 1
    assert len(env["persistence"].workflow_relationship_candidates("w", prepared.workflow.workflow_id)) == 1
    assert len(env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
        role="relationship_verification")) == 1


def test_unattempted_premises_and_empty_inventory_create_no_relationship_authorization(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    _enable_relationships(env, coordinator)
    asyncio.run(coordinator.execute_new(prepared))
    claims = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=0))
    result = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert result.relationship_coverage
    assert all(not item.eligible and item.scientific_verdict is None for item in result.relationship_coverage)
    assert all(premise.operational_state == "capacity_limited" for item in result.relationship_coverage
        for premise in item.premises)
    assert not env["state"]["relationship_plan_history"]
    assert env["state"]["relationship_consent_calls"] == 0
    assert not [row for row in env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["reservations"]
        if row["role"] == "relationship_verification"]
    assert len(env["calls"]) == 1
    assert claims.findings

    empty_env = _build_synthesis_env(tmp_path / "empty", aspect_ids=("evaluation_results",),
        empty_findings=True, with_relationships=False)
    empty_env["calls"].clear()
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow
    empty_coordinator = VerifiedSynthesisWorkflow(synthesis=empty_env["syn_workflow"],
        claims=empty_env["claim_workflow"], persistence=empty_env["persistence"])
    empty_prepared = empty_coordinator.prepare_new(empty_env["prep"].request_input, search=empty_env["search"],
        index_bindings=empty_env["bindings"], requirements=AssemblyRequirements(), limits=_limits(),
        registration=empty_env["registration"], reservation_limit=100_000, token_ceiling=500_000,
        request_ceiling=20, authorization_expires_at=500.0)
    empty_relationships = _enable_relationships(empty_env, empty_coordinator)
    asyncio.run(empty_coordinator.execute_new(empty_prepared))
    empty = asyncio.run(empty_coordinator.verify_relationships(empty_prepared.workflow,
        relationship_configuration_identity=empty_env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert empty.relationship_coverage == ()
    assert empty.relationships is None
    assert empty_env["state"]["relationship_consent_calls"] == 0
    assert not [row for row in empty_env["persistence"].workflow_record("w", empty_prepared.workflow.workflow_id)["reservations"]
        if row["role"] == "relationship_verification"]
    assert empty_relationships is empty_coordinator.relationships


@pytest.mark.parametrize("response_mode,expected_operational", [("invalid", "operational_failure"),
    ("unknown", "unknown_remote_outcome")])
def test_unresolved_claim_outcomes_block_relationship_execution_without_verdict(
        tmp_path, response_mode, expected_operational):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    _enable_relationships(env, coordinator)
    env["state"]["claim_response_mode"] = response_mode
    asyncio.run(coordinator.execute_new(prepared))
    before = len(env["calls"])
    asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    result = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert len(result.relationship_coverage) == 1
    assert not result.relationship_coverage[0].eligible
    assert result.relationship_coverage[0].scientific_verdict is None, result.relationship_coverage[0].model_dump()
    assert all(item.operational_state == expected_operational for item in result.relationship_coverage[0].premises), \
        [item.model_dump() for item in result.relationship_coverage[0].premises]
    assert len(env["calls"]) == before + 1  # claim attempt only; no relationship transport
    assert env["state"]["relationship_consent_calls"] == 0
    assert not [row for row in env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["reservations"]
        if row["role"] == "relationship_verification"]


@pytest.mark.parametrize("response_mode,expected_status", [("invalid", "operational_failure"),
    ("unknown", "unknown_remote_outcome")])
def test_invalid_and_unknown_relationship_responses_remain_operational_and_protected(
        tmp_path, response_mode, expected_status):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    _enable_relationships(env, coordinator)
    grounded = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    env["state"]["relationship_response_mode"] = response_mode
    first = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    coverage = first.relationship_coverage[0]
    assert not coverage.relationship_result_id and coverage.scientific_verdict is None
    assert coverage.operational_state == expected_status
    assert coverage.premises and all(item.scientific_verdict == "supported" for item in coverage.premises)
    if response_mode == "invalid":
        assert coverage.diagnostic_result_id
    else:
        assert coverage.diagnostic_result_id is None
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    reservation = next(row for row in ledger["reservations"] if row["role"] == "relationship_verification")
    assert reservation["operation_id"]
    assert len(coordinator.relationships.scheduler.attempts_for_operation(reservation["operation_id"])) == 1
    calls = len(env["calls"])
    attempts = coordinator.relationships.scheduler.attempts_for_operation(reservation["operation_id"])
    assert len(attempts) == 1
    repeated = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert repeated.relationship_coverage == first.relationship_coverage
    assert len(env["calls"]) == calls
    assert coordinator.relationships.scheduler.attempts_for_operation(reservation["operation_id"]) == attempts
    after = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert after["request_attempts"] == ledger["request_attempts"]
    assert after["tokens_consumed"] == ledger["tokens_consumed"]
    assert grounded.parent_result_id

    snapshot = coordinator.open_finalized("w", coordinator.persist_finalization(prepared.workflow).result_id)
    assert not snapshot.synthesis.conclusions
    assert snapshot.relationship_coverage[0].execution_state == expected_status
    assert snapshot.relationship_coverage[0].scientific_outcome == "unverified"
    assert len(env["calls"]) == calls


def test_released_zero_attempt_relationship_reservation_does_not_shadow_later_invalid_attempt(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    _enable_relationships(env, coordinator)
    asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    scheduler = coordinator.relationships.scheduler
    original_dispatch = scheduler.dispatch

    async def cancel_before_transport(**kwargs):
        scheduler.cancel(kwargs["operation_id"])
        return await original_dispatch(**kwargs)

    scheduler.dispatch = cancel_before_transport
    cancelled = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    scheduler.dispatch = original_dispatch
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    old = next(row for row in ledger["reservations"] if row["role"] == "relationship_verification")
    # Terminal stage capacity is released while the reservation row itself remains completed.
    assert old["state"] == "completed"
    assert not scheduler.attempts_for_operation(old["operation_id"])
    assert cancelled.relationship_coverage[0].scientific_verdict is None

    env["state"]["relationship_response_mode"] = "invalid"
    attempted = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    current = attempted.relationship_coverage[0]
    assert current.operational_state == "operational_failure"
    assert current.diagnostic_result_id
    assert current.scientific_verdict is None
    assert len(scheduler.attempts_for_operation(old["operation_id"])) == 0
    later = next(row for row in env["persistence"].workflow_record(
        "w", prepared.workflow.workflow_id)["reservations"]
        if row["role"] == "relationship_verification" and row["reservation_id"] != old["reservation_id"])
    assert scheduler.attempts_for_operation(later["operation_id"])
    before = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    calls = len(env["calls"])
    repeated = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert repeated.relationship_coverage == attempted.relationship_coverage
    assert len(env["calls"]) == calls
    assert env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["request_attempts"] == before["request_attempts"]


def test_equivalent_original_propositions_deduplicate_candidate_and_keep_every_mapping(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path, duplicate_relationship=True,
        aspect_ids=("evaluation_results", "limitations"))
    relationships = _enable_relationships(env, coordinator)
    grounded = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert len(grounded.relationship_propositions) == 3
    assert len({item.relationship_id for item in grounded.relationship_propositions}) == 3
    assert len(grounded.findings) == 4 and all(item.result_id and item.verdict == "supported" for item in grounded.findings)
    asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_relationship_requests=0))
    from scholarlens.core.relationship_verification import RelationshipCandidate, RelationshipCandidateInput, plan_relationship_batches
    registered_before_dispatch = env["persistence"].workflow_relationship_candidates("w", prepared.workflow.workflow_id)
    dry_inputs = tuple(RelationshipCandidateInput(premise_result_ids=tuple(item.result_id for item in candidate.premises),
        proposition=candidate.proposition) for candidate in (RelationshipCandidate.model_validate_json(
            __import__("json").dumps(raw)) for raw in registered_before_dispatch))
    dry_plan = plan_relationship_batches(persistence=env["persistence"], workspace_id="w", candidates=dry_inputs,
        configuration_identity=env["registration"].configuration_identity, scheduler=env["scheduler"],
        limits=_limits(), aggregate_token_budget=500_000, max_requests=20, paper_ids=prepared.workflow.paper_ids)
    assert len(dry_plan.batches) == 1  # Existing small evidence fixture packs both distinct candidates into one stage.
    result = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_relationship_requests=1))
    first, distinct, duplicate = result.relationship_coverage
    assert first.eligible and duplicate.eligible, [item.model_dump() for item in result.relationship_coverage]
    assert first.relationship_id != duplicate.relationship_id
    assert first.canonical_candidate_id == duplicate.canonical_candidate_id
    assert first.relationship_result_id == duplicate.relationship_result_id
    assert first.relationship_result_id
    assert duplicate.shared_with_relationship_ids == (first.relationship_id,)
    assert distinct.canonical_candidate_id != first.canonical_candidate_id
    assert distinct.relationship_result_id
    plan = env["state"]["relationship_plan_history"][0]
    assert len(plan.requests) == 2 and len(plan.batches) == 1 and len(plan.outcomes) == 2
    registered = env["persistence"].workflow_relationship_candidates("w", prepared.workflow.workflow_id)
    associated = env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
        role="relationship_verification")
    assert len(registered) == 2 and len(associated) == 2
    from scholarlens.core.relationship_workflow import open_saved_relationship_assessment
    associated_candidates = [open_saved_relationship_assessment(env["persistence"], "w", row["result_id"]).candidate.candidate_id
        for row in associated]
    assert associated_candidates.count(first.canonical_candidate_id) == 1
    assert associated_candidates.count(distinct.canonical_candidate_id) == 1
    assert env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["request_attempts"] == 3
    calls = len(env["calls"])
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    repeated = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    after = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert repeated.relationship_coverage == result.relationship_coverage
    assert len(env["calls"]) == calls
    assert after["request_attempts"] == ledger["request_attempts"]
    assert after["tokens_consumed"] == ledger["tokens_consumed"]


def test_relationship_persisted_result_association_failure_recovers_without_redispatch(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    _enable_relationships(env, coordinator)
    grounded = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    original_associate = env["persistence"].associate_verified_workflow_result
    failed = {"once": False}

    def fail_relationship_association(*args, **kwargs):
        if kwargs.get("role") == "relationship_verification" and not failed["once"]:
            failed["once"] = True
            raise RuntimeError("injected relationship association checkpoint failure")
        return original_associate(*args, **kwargs)

    env["persistence"].associate_verified_workflow_result = fail_relationship_association
    with pytest.raises(RuntimeError, match="injected relationship association checkpoint failure"):
        asyncio.run(coordinator.verify_relationships(prepared.workflow,
            relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
            authorization_expires_at=500.0))
    env["persistence"].associate_verified_workflow_result = original_associate
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    reservation = next(item for item in ledger["reservations"] if item["role"] == "relationship_verification")
    stage = __import__("json").loads(reservation["stage_bindings_json"])[0]
    persisted_ids = env["persistence"].result_ids_for_stage("w", reservation["operation_id"], stage["stage_id"])
    assert len(persisted_ids) == 1
    assert not env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
        role="relationship_verification")
    attempt_ids = {item.attempt_identity for item in coordinator.relationships.scheduler.attempts_for_operation(reservation["operation_id"])}
    assert attempt_ids
    before_competing = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    from scholarlens.core.verified_workflow import WorkflowStageBinding, reserve_workflow_operation
    from scholarlens.storage.research import ResearchPersistenceConflict
    plan = env["state"]["relationship_plan_history"][-1]
    relationship = coordinator.relationships
    authorization = relationship._build_authorization(plan, authorization_expires_at=500.0)
    binding = WorkflowStageBinding(stage_id=stage["stage_id"], request_identity=plan.batches[0].request.request_identity,
        payload_identity=plan.batches[0].payload.payload_identity,
        accounting_identity=__import__("scholarlens.core.accounting", fromlist=["accounting_identity"])
            .accounting_identity(plan.batches[0].accounting),
        reserved_tokens=plan.batches[0].accounting.total_token_reservation,
        candidate_ids=tuple(stage["candidate_ids"]))
    with pytest.raises(ResearchPersistenceConflict, match="relationship candidate already has protected ownership"):
        reserve_workflow_operation(env["persistence"], authorization, workflow_id=prepared.workflow.workflow_id,
            role="relationship_verification", reservation_id="c" * 64, stages=(binding,))
    assert env["persistence"].workflow_record("w", prepared.workflow.workflow_id) == before_competing
    pending_revision = coordinator.persist_finalization(prepared.workflow)
    pending_snapshot = coordinator.open_finalized("w", pending_revision.result_id)
    assert pending_snapshot.synthesis.pending_work[0].state == "awaiting_association"
    assert not pending_snapshot.synthesis.conclusions
    calls = len(env["calls"])
    recovered = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=reservation["operation_id"],
        role="relationship_verification"))
    repeated = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=reservation["operation_id"],
        role="relationship_verification"))
    assert recovered.operation_id == repeated.operation_id == reservation["operation_id"]
    assert len(env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
        role="relationship_verification")) == 1
    assert len(env["calls"]) == calls == 3
    after = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert after["request_attempts"] == 3
    assert after["tokens_consumed"] == before_competing["tokens_consumed"]
    assert after["tokens_consumed"] == _exact_attempt_token_charges(env, after)
    associated = env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
        role="relationship_verification")[0]
    assert associated["result_id"] == persisted_ids[0]
    assert associated["operation_id"] == reservation["operation_id"]
    assert associated["reservation_id"] == reservation["reservation_id"]
    assert associated["role"] == "relationship_verification"
    assert env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["request_attempts"] == before_competing["request_attempts"]
    recovered_coverage = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert recovered_coverage.relationship_coverage[0].relationship_result_id == persisted_ids[0]
    assert recovered_coverage.relationship_coverage[0].canonical_candidate_id == stage["candidate_ids"][0]
    assert len(env["calls"]) == calls
    assert grounded.parent_result_id

    assert coordinator.open_finalized("w", pending_revision.result_id) == pending_snapshot


def test_relationship_durable_response_persistence_failure_recovers_through_coordinator(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    _enable_relationships(env, coordinator)
    grounded = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    persistence = env["persistence"]
    original_save = persistence.save_result_bundles
    failed = {"once": False}

    def fail_relationship_bundle(entries, *args, **kwargs):
        entries = tuple(entries)
        if entries and entries[0][0].stage_id.startswith("relationship_batch_") and not failed["once"]:
            failed["once"] = True
            raise OSError("injected relationship application-result persistence failure")
        return original_save(entries, *args, **kwargs)

    persistence.save_result_bundles = fail_relationship_bundle
    pending = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    persistence.save_result_bundles = original_save
    assert pending.relationships.status == "awaiting_persistence"
    assert pending.relationship_coverage[0].relationship_result_id is None
    assert pending.relationship_coverage[0].scientific_verdict is None
    record = persistence.workflow_record("w", prepared.workflow.workflow_id)
    reservation = next(item for item in record["reservations"] if item["role"] == "relationship_verification")
    stage = __import__("json").loads(reservation["stage_bindings_json"])[0]
    operation_id = reservation["operation_id"]
    assert persistence.result_ids_for_stage("w", operation_id, stage["stage_id"]) == ()
    attempts_before = coordinator.relationships.scheduler.attempts_for_operation(operation_id)
    assert len(attempts_before) == 1 and attempts_before[0].stage == stage["stage_id"]
    response = coordinator.relationships.scheduler.completed_response(operation_id, stage["stage_id"])
    assert response is not None
    from scholarlens.core.verified_workflow import WorkflowStageBinding, reserve_workflow_operation
    from scholarlens.storage.research import ResearchPersistenceConflict
    plan = env["state"]["relationship_plan_history"][-1]
    authorization = coordinator.relationships._build_authorization(plan, authorization_expires_at=500.0)
    binding = WorkflowStageBinding(stage_id=stage["stage_id"],
        request_identity=plan.batches[0].request.request_identity,
        payload_identity=plan.batches[0].payload.payload_identity,
        accounting_identity=accounting_identity(plan.batches[0].accounting),
        reserved_tokens=plan.batches[0].accounting.total_token_reservation,
        candidate_ids=tuple(stage["candidate_ids"]))
    before_competing = persistence.workflow_record("w", prepared.workflow.workflow_id)
    with pytest.raises(ResearchPersistenceConflict, match="relationship candidate already has protected ownership"):
        reserve_workflow_operation(persistence, authorization, workflow_id=prepared.workflow.workflow_id,
            role="relationship_verification", reservation_id="d" * 64, stages=(binding,))
    assert persistence.workflow_record("w", prepared.workflow.workflow_id) == before_competing
    pending_revision = coordinator.persist_finalization(prepared.workflow)
    pending_snapshot = coordinator.open_finalized("w", pending_revision.result_id)
    assert pending_snapshot.synthesis.pending_work[0].state == "awaiting_persistence"
    assert not pending_snapshot.synthesis.conclusions
    calls = len(env["calls"])
    requests_before, tokens_before = record["request_attempts"], record["tokens_consumed"]
    recovered = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=operation_id,
        role="relationship_verification"))
    repeated = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=operation_id,
        role="relationship_verification"))
    associated = persistence.workflow_results("w", prepared.workflow.workflow_id, role="relationship_verification")
    assert recovered.operation_id == repeated.operation_id == operation_id
    assert len(associated) == 1 and associated[0]["operation_id"] == operation_id
    assert associated[0]["result_id"] == persistence.result_ids_for_stage("w", operation_id, stage["stage_id"])[0]
    assert len(env["calls"]) == calls
    after = persistence.workflow_record("w", prepared.workflow.workflow_id)
    assert after["request_attempts"] == requests_before and after["tokens_consumed"] == tokens_before
    assert after["tokens_consumed"] == _exact_attempt_token_charges(env, after)
    recovered_coverage = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert recovered_coverage.relationship_coverage[0].relationship_result_id == associated[0]["result_id"]
    assert recovered_coverage.relationship_coverage[0].canonical_candidate_id == stage["candidate_ids"][0]
    assert len(env["calls"]) == calls
    assert grounded.parent_result_id

    assert coordinator.open_finalized("w", pending_revision.result_id) == pending_snapshot


def test_relationship_default_recovery_is_non_dispatching_and_explicit_continuation_keeps_ownership(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    relationships = _enable_relationships(env, coordinator)
    grounded = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    registered = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_relationship_requests=0))
    assert registered.relationship_coverage[0].eligible
    from scholarlens.core.relationship_verification import (RelationshipCandidate, RelationshipCandidateInput,
        plan_relationship_batches)
    from scholarlens.core.relationship_workflow import relationship_stage_id
    raw = env["persistence"].workflow_relationship_candidates("w", prepared.workflow.workflow_id)[0]
    candidate = RelationshipCandidate.model_validate_json(__import__("json").dumps(raw))
    request = RelationshipCandidateInput(premise_result_ids=tuple(item.result_id for item in candidate.premises),
        proposition=candidate.proposition)
    plan = plan_relationship_batches(persistence=env["persistence"], workspace_id="w", candidates=(request,),
        configuration_identity=env["registration"].configuration_identity, scheduler=env["scheduler"],
        limits=_limits(), aggregate_token_budget=500_000, max_requests=1, paper_ids=prepared.workflow.paper_ids)
    assert len(plan.batches) == 1

    async def checkpoint_authorized_pending():
        authorization = relationships._build_authorization(plan, authorization_expires_at=500.0)
        bind = coordinator._relationship_binder(prepared.workflow)
        bound = bind(authorization, plan)
        grant = await env["consent"].confirm_exact_relationship_verification(plan, bound)
        assert grant is not None
        operation_id = await env["scheduler"].authorize_operation(bound, expected_receipt_id=grant.receipt_id)
        batch = plan.batches[0]
        env["persistence"].save_prepared_request(operation_id=operation_id,
            stage_id=relationship_stage_id(batch.batch_index), manifest=batch.manifest,
            request=batch.request, payload=batch.payload, accounting=batch.accounting,
            created_at_utc=relationships.utc_now())
        return operation_id, bind.reservation, bound.identity, relationship_stage_id(batch.batch_index)

    operation_id, reservation_id, authorization_id, stage_id = asyncio.run(checkpoint_authorized_pending())
    before = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    calls = len(env["calls"])
    default = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert len(env["calls"]) == calls
    assert default.relationship_coverage[0].operational_state == "pending"
    assert not default.relationship_coverage[0].relationship_result_id
    assert env["persistence"].workflow_record("w", prepared.workflow.workflow_id) == before
    reservation = next(row for row in before["reservations"] if row["reservation_id"] == reservation_id)
    assert reservation["operation_id"] == operation_id
    assert coordinator.relationships.scheduler.attempts_for_operation(operation_id) == ()
    assert coordinator.relationships.scheduler.operation_authorization(operation_id).identity == authorization_id

    env["state"]["relationship_plan"] = plan
    try:
        recovered = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=operation_id,
            role="relationship_verification", continue_pending=True))
    finally:
        env["state"]["relationship_plan"] = None
    assert recovered.operation_id == operation_id
    assert len(env["calls"]) == calls + 1
    reservation_after = next(row for row in env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["reservations"]
        if row["reservation_id"] == reservation_id)
    assert reservation_after["operation_id"] == operation_id
    assert len(relationships.scheduler.attempts_for_operation(operation_id)) == 1
    assert relationships.scheduler.operation_authorization(operation_id).identity == authorization_id
    assert __import__("json").loads(reservation_after["stage_bindings_json"])[0]["stage_id"] == stage_id
    assert len(env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
        role="relationship_verification")) == 1
    calls = len(env["calls"])
    requests = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["request_attempts"]
    repeat = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=operation_id,
        role="relationship_verification", continue_pending=True))
    assert repeat.operation_id == operation_id and len(env["calls"]) == calls
    after = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert after["request_attempts"] == requests
    assert after["request_attempts"] == 3 and grounded.parent_result_id


def test_end_to_end_coordinator_authorizes_and_accounts_for_generation_and_claims(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    assert env["calls"] == []  # Local coordinator preparation never reaches transport.
    result = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert result.parent_result_id
    assert len(result.positions) == 2
    assert len(result.findings) == 2
    assert all(item.result_id and item.verdict == "supported" for item in result.findings)
    assert all(item.candidate.original_text and item.candidate.scientific_conditions and
               item.candidate.relevant_limitations and item.candidate.cited_evidence for item in result.findings)
    assert len(result.relationship_propositions) == 1
    assert len(env["calls"]) == 2
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert any(item["role"] == "grounded_generation" and item["operation_id"] for item in ledger["reservations"])
    assert any(item["role"] == "claim_verification" and item["operation_id"] for item in ledger["reservations"])
    assert len(env["persistence"].workflow_results("w", prepared.workflow.workflow_id, role="grounded_parent")) == 1
    assert len(env["persistence"].workflow_results("w", prepared.workflow.workflow_id, role="claim_verification")) == 2
    ledger_state = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert ledger_state["tokens_consumed"] > 0
    assert ledger_state["request_attempts"] == 2


def test_duplicate_generation_cannot_create_a_second_coordinator_reservation(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    first = asyncio.run(coordinator.execute_new(prepared))
    calls = len(env["calls"])
    second = asyncio.run(coordinator.execute_new(prepared))
    assert second.parent_result_id == first.parent_result_id
    assert second.generation.status == "cancelled"
    assert len(env["calls"]) == calls
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    generations = [row for row in ledger["reservations"] if row["role"] == "grounded_generation"]
    assert len(generations) == 1 and generations[0]["operation_id"]
    assert len(env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
                                                    role="grounded_parent")) == 1
    assert first.parent_result_id


def test_denied_claim_authorization_keeps_parent_and_later_continues_without_regeneration(tmp_path):
    env, coordinator, prepared, allowed = _prepare_coordinator(tmp_path, denied_claim=True)
    denied = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert denied.parent_result_id
    assert not any(item.result_id for item in denied.findings)
    assert len(env["calls"]) == 1
    denied_ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert denied_ledger["tokens_reserved"] == 0
    assert denied_ledger["requests_reserved"] == 0
    allowed["value"] = True
    continued = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert continued.parent_result_id == denied.parent_result_id
    assert all(item.result_id for item in continued.findings), (continued.findings,
        env["persistence"].workflow_candidate_outcomes("w", prepared.workflow.workflow_id),
        continued.claims)
    historical_outcomes = env["persistence"].workflow_candidate_outcomes("w", prepared.workflow.workflow_id)
    assert all(item["execution_state"] == "authorization_denied_or_unavailable" for item in historical_outcomes)
    assert all(item.limitation is None for item in continued.findings)
    assert not any(item.category == "authorization" for item in continued.limitations)
    assert len(env["calls"]) == 2
    repeated = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert [(item.candidate.candidate_id, item.result_id, item.verdict, item.execution_status, item.limitation)
            for item in repeated.findings] == [
                (item.candidate.candidate_id, item.result_id, item.verdict, item.execution_status, item.limitation)
                for item in continued.findings]
    assert repeated.limitations == continued.limitations
    assert env["persistence"].workflow_candidate_outcomes("w", prepared.workflow.workflow_id) == historical_outcomes
    assert len(env["calls"]) == 2


def test_completed_unassociated_generation_and_claim_results_recover_idempotently(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    generated = asyncio.run(coordinator.execute_new(prepared))
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    generation = next(item for item in ledger["reservations"] if item["role"] == "grounded_generation")
    with env["persistence"].database.transaction() as connection:
        connection.execute("DELETE FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? AND role='grounded_parent'",
                           ("w", prepared.workflow.workflow_id))
    calls_before = len(env["calls"])
    for _ in range(2):
        recovered = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=generation["operation_id"],
                                                           role="grounded_generation"))
        assert recovered.result_id == generated.parent_result_id
    assert len(env["calls"]) == calls_before
    claim_execution = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    claim_reservation = next(item for item in env["persistence"].workflow_record(
        "w", prepared.workflow.workflow_id)["reservations"] if item["role"] == "claim_verification")
    with env["persistence"].database.transaction() as connection:
        connection.execute("DELETE FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? AND role='claim_verification'",
                           ("w", prepared.workflow.workflow_id))
    calls_before_recovery = len(env["calls"])
    for _ in range(2):
        recovered_claims = asyncio.run(coordinator.recover_child(prepared.workflow,
            operation_id=claim_reservation["operation_id"], role="claim_verification"))
        assert len([item for item in recovered_claims.candidate_results if item.result_id]) == 2
    assert len(env["calls"]) == calls_before_recovery
    assert len(env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
                                                    role="claim_verification")) == 2
    assert all(item.result_id for item in claim_execution.findings)


def test_generation_application_persistence_failure_recovers_and_associates_without_redispatch(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    persistence = env["persistence"]
    original_save = persistence.save_result_bundle
    failed = {"value": False}
    def fail_once(*args, **kwargs):
        if not failed["value"]:
            failed["value"] = True
            raise OSError("generation result save interrupted")
        return original_save(*args, **kwargs)
    persistence.save_result_bundle = fail_once
    with pytest.raises(OSError, match="generation result save interrupted"):
        asyncio.run(coordinator.execute_new(prepared))
    calls = len(env["calls"])
    ledger = persistence.workflow_record("w", prepared.workflow.workflow_id)
    generation = next(row for row in ledger["reservations"] if row["role"] == "grounded_generation")
    assert generation["operation_id"] and not persistence.workflow_results("w", prepared.workflow.workflow_id,
                                                                            role="grounded_parent")
    assert ledger["request_attempts"] == 1 and ledger["tokens_consumed"] > 0
    persistence.save_result_bundle = original_save
    recovered = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=generation["operation_id"],
                                                        role="grounded_generation"))
    repeated = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=generation["operation_id"],
                                                       role="grounded_generation"))
    assert recovered.result_id and repeated.result_id == recovered.result_id
    assert len(env["calls"]) == calls
    assert len(persistence.workflow_results("w", prepared.workflow.workflow_id, role="grounded_parent")) == 1
    after = persistence.workflow_record("w", prepared.workflow.workflow_id)
    assert after["request_attempts"] == ledger["request_attempts"]
    assert after["tokens_consumed"] == ledger["tokens_consumed"]


def test_claim_application_persistence_failure_recovers_via_reconciliation_and_recover_child(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    asyncio.run(coordinator.execute_new(prepared))
    persistence = env["persistence"]
    original_save = persistence.save_result_bundles
    failed = {"value": False}
    def fail_once(*args, **kwargs):
        if not failed["value"]:
            failed["value"] = True
            raise OSError("claim result save interrupted")
        return original_save(*args, **kwargs)
    persistence.save_result_bundles = fail_once
    pending = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert pending.claims and pending.claims.operation_id
    assert not any(item.result_id for item in pending.claims.candidate_results)
    assert all(item.result_id is None and item.verdict is None for item in pending.findings)
    calls = len(env["calls"])
    ledger = persistence.workflow_record("w", prepared.workflow.workflow_id)
    claim = next(row for row in ledger["reservations"] if row["role"] == "claim_verification")
    assert claim["operation_id"] and ledger["request_attempts"] == 2
    persistence.save_result_bundles = original_save
    reconciled = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert all(item.result_id and item.verdict == "supported" for item in reconciled.findings)
    direct = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=claim["operation_id"],
                                                    role="claim_verification"))
    again = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=claim["operation_id"],
                                                   role="claim_verification"))
    assert all(item.result_id for item in direct.candidate_results)
    assert {item.result_id for item in direct.candidate_results} == {item.result_id for item in again.candidate_results}
    assert len(env["calls"]) == calls
    after = persistence.workflow_record("w", prepared.workflow.workflow_id)
    assert after["request_attempts"] == ledger["request_attempts"]
    assert after["tokens_consumed"] == ledger["tokens_consumed"]


def test_terminal_zero_attempt_claim_operation_releases_only_unused_reservation(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    asyncio.run(coordinator.execute_new(prepared))
    original_dispatch = coordinator.claims.scheduler.dispatch

    async def cancel_before_transport(*args, **kwargs):
        coordinator.claims.scheduler.cancel(kwargs["operation_id"])
        return await original_dispatch(*args, **kwargs)

    coordinator.claims.scheduler.dispatch = cancel_before_transport
    before = len(env["calls"])
    result = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    coordinator.claims.scheduler.dispatch = original_dispatch
    assert len(env["calls"]) == before
    claim_row = next(item for item in env["persistence"].workflow_record(
        "w", prepared.workflow.workflow_id)["reservations"] if item["role"] == "claim_verification")
    assert claim_row["state"] == "completed"
    assert all(item.result_id is None and item.verdict is None for item in result.findings)
    assert all(item.execution_status in {"cancelled", "unverified"} for item in result.findings)
    state = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert state["tokens_reserved"] == 0
    assert state["requests_reserved"] == 0


def test_generation_cleanup_failure_preserves_primary_exception_and_accounting(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)

    async def fail_consent(*_args):
        raise RuntimeError("primary consent failure")

    env["syn_workflow"].consent.confirm_exact_synthesis = fail_consent
    env["persistence"].release_unattached_workflow_reservation = lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("cleanup failure"))
    with pytest.raises(RuntimeError, match="primary consent failure") as caught:
        asyncio.run(coordinator.execute_new(prepared))
    assert any("cleanup failure" in note for note in getattr(caught.value, "__notes__", ()))
    row = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert row["tokens_reserved"] > 0
    assert row["requests_reserved"] == 1


def test_historical_reuse_is_zero_cost_and_zero_finding_parent_stays_valid(tmp_path):
    env = _build_synthesis_env(tmp_path, empty_findings=True, with_relationships=False)
    env["calls"].clear()
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow

    coordinator = VerifiedSynthesisWorkflow(synthesis=env["syn_workflow"], claims=env["claim_workflow"],
                                             persistence=env["persistence"])
    workflow = coordinator.start_existing("w", env["executed"].result_id, token_ceiling=10, request_ceiling=2)
    assert env["calls"] == []
    result = asyncio.run(coordinator.verify_existing(workflow, claim_configuration_identity=None, limits=None,
                                                      authorization_expires_at=None))
    assert result.parent_result_id == env["executed"].result_id
    assert result.positions and len(result.positions) == 4
    assert result.findings == ()
    assert result.requested_operation_coverage == "abstained"
    state = env["persistence"].workflow_record("w", workflow.workflow_id)
    assert state["tokens_consumed"] == 0 and state["request_attempts"] == 0
    assert env["calls"] == []


def test_populated_historical_parent_reuses_exact_findings_then_verifies_separately(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    historical = asyncio.run(coordinator.execute_new(prepared))
    assert historical.parent_result_id
    calls_before_reuse = len(env["calls"])
    workflow = coordinator.start_existing("w", historical.parent_result_id, token_ceiling=500_000,
                                           request_ceiling=20)
    state_before = env["persistence"].workflow_record("w", workflow.workflow_id)
    assert state_before["tokens_consumed"] == state_before["request_attempts"] == 0
    result = asyncio.run(coordinator.verify_existing(workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert result.parent_result_id == historical.parent_result_id
    assert len(result.findings) == 2 and all(item.result_id and item.verdict == "supported" for item in result.findings)
    assert len(env["calls"]) == calls_before_reuse + 1
    state = env["persistence"].workflow_record("w", workflow.workflow_id)
    assert state["tokens_consumed"] > 0 and state["request_attempts"] == 1


def test_invalid_generation_diagnostic_is_not_parent_and_recovery_does_not_replay(tmp_path):
    env = _build_synthesis_env(tmp_path, malformed_response=True, with_relationships=False)
    env["calls"].clear()
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow

    coordinator = VerifiedSynthesisWorkflow(synthesis=env["syn_workflow"], claims=env["claim_workflow"],
                                             persistence=env["persistence"])
    prepared = coordinator.prepare_new(env["prep"].request_input, search=env["search"],
        index_bindings=env["bindings"], requirements=AssemblyRequirements(), limits=_limits(),
        registration=env["registration"], reservation_limit=100_000, token_ceiling=100_000,
        request_ceiling=5, authorization_expires_at=500.0)
    env["state"]["preparation"] = prepared.preparation
    failed = asyncio.run(coordinator.execute_new(prepared))
    assert failed.parent_result_id is None
    assert failed.positions == () and failed.findings == ()
    assert failed.generation.status == "invalid_response"
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    generation = next(item for item in ledger["reservations"] if item["role"] == "grounded_generation")
    calls_before_recovery = len(env["calls"])
    recovered = asyncio.run(coordinator.recover_child(prepared.workflow,
        operation_id=generation["operation_id"], role="grounded_generation"))
    assert recovered is None
    assert len(env["calls"]) == calls_before_recovery
    assert env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
                                                role="grounded_parent") == ()


def test_unknown_claim_outcome_is_charged_and_never_replayed(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    asyncio.run(coordinator.execute_new(prepared))
    scheduler = coordinator.claims.scheduler
    config_id = env["registration"].configuration_identity
    original = scheduler._registrations[config_id]
    dispatches = {"count": 0}

    async def unknown(request, payload, accounting, approval):
        dispatches["count"] += 1
        assert approval.consume(scheduler_id=approval.scheduler_id, client_id=approval.client_id,
            request_identity=request.request_identity, payload_identity=payload.payload_identity,
            accounting_digest=accounting_identity(accounting), reservation_identity=approval.reservation_identity)
        raise httpx.ReadTimeout("synthetic unknown remote outcome")

    scheduler._registrations[config_id] = replace(original, dispatch=unknown)
    first = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=config_id, limits=_limits(), authorization_expires_at=500.0,
        max_claim_requests=5))
    assert dispatches["count"] == 1
    assert all(item.result_id is None and item.verdict is None for item in first.findings)
    assert all(item.execution_status == "unknown_remote_outcome" for item in first.findings), first.findings
    assert dispatches["count"] == 1
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    claim = next(item for item in ledger["reservations"] if item["role"] == "claim_verification")
    assert claim["state"] == "unknown"
    consumed = ledger["tokens_consumed"]
    second = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=config_id, limits=_limits(), authorization_expires_at=500.0,
        max_claim_requests=5))
    assert all(item.execution_status == "unknown_remote_outcome" for item in second.findings)
    assert dispatches["count"] == 1
    final = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert final["tokens_consumed"] == consumed
    assert next(item for item in final["reservations"] if item["role"] == "claim_verification")["state"] == "unknown"


@pytest.mark.parametrize("initial_limitation", ["capacity_limited", "authorization_denied_or_unavailable"])
def test_later_invalid_claim_execution_supersedes_pre_dispatch_limitation_consistently(tmp_path, initial_limitation):
    env, coordinator, prepared, allowed = _prepare_coordinator(tmp_path,
        denied_claim=initial_limitation == "authorization_denied_or_unavailable")
    _enable_relationships(env, coordinator)
    asyncio.run(coordinator.execute_new(prepared))
    scheduler = coordinator.claims.scheduler
    config_id = env["registration"].configuration_identity
    limited = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=config_id, limits=_limits(), authorization_expires_at=500.0,
        max_claim_requests=0 if initial_limitation == "capacity_limited" else 5))
    candidate_id = limited.findings[0].candidate.candidate_id
    prior = next(row for row in env["persistence"].workflow_candidate_outcomes("w", prepared.workflow.workflow_id)
                 if row["candidate_id"] == candidate_id)
    assert prior["execution_state"] == initial_limitation
    allowed["value"] = True
    original = scheduler._registrations[config_id]
    dispatches = {"count": 0}

    async def malformed(request, payload, accounting, approval):
        dispatches["count"] += 1
        assert approval.consume(scheduler_id=approval.scheduler_id, client_id=approval.client_id,
            request_identity=request.request_identity, payload_identity=payload.payload_identity,
            accounting_digest=accounting_identity(accounting), reservation_identity=approval.reservation_identity)
        return ResearchInferenceResponse(request_identity=request.request_identity, content="{not-json",
            usage=None, transport=InferenceTransportMetadata(provider_id="groq", model_id="synthetic-model",
                                                               http_status=200))

    scheduler._registrations[config_id] = replace(original, dispatch=malformed)
    first = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=config_id, limits=_limits(), authorization_expires_at=500.0,
        max_claim_requests=5))
    assert dispatches["count"] == 1
    assert all(item.result_id is None and item.verdict is None for item in first.findings)
    assert all(item.execution_status == "operational_failure" for item in first.findings)
    diagnostic = first.findings[0].diagnostic_result_id
    assert diagnostic
    after = next(row for row in env["persistence"].workflow_candidate_outcomes("w", prepared.workflow.workflow_id)
                 if row["candidate_id"] == candidate_id)
    assert after == prior  # candidate outcomes are historical write-once evidence
    relationship = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=config_id, limits=_limits(), authorization_expires_at=500.0))
    assert relationship.findings[0].execution_status == "operational_failure"
    premise = relationship.relationship_coverage[0].premises[0]
    assert premise.candidate_id == candidate_id and premise.operational_state == "operational_failure"
    assert premise.scientific_verdict == "unverified" and premise.claim_result_id is None
    assert relationship.findings[0].diagnostic_result_id == diagnostic
    assert len(env["calls"]) == 1
    assert asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=config_id, limits=_limits(), authorization_expires_at=500.0)).relationship_coverage == \
        relationship.relationship_coverage
    assert len(env["calls"]) == 1
    assert first.claims.batch_results[0].diagnostic_result_id
    second = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=config_id, limits=_limits(), authorization_expires_at=500.0,
        max_claim_requests=5))
    assert dispatches["count"] == 1
    assert all(item.result_id is None and item.verdict is None for item in second.findings)
    assert all(item.execution_status == "operational_failure" for item in second.findings)


def test_unsupported_and_insufficient_verdicts_remain_scientific_results(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    generated = asyncio.run(coordinator.execute_new(prepared))
    from scholarlens.core.claim_verification import candidates_from_persisted_result

    candidates = candidates_from_persisted_result(env["persistence"], "w", generated.parent_result_id,
        "grounded_synthesis", synthesis_workflow=coordinator.synthesis)
    env["state"]["claim_verdicts"] = {candidates[0].candidate_id: "unsupported",
                                        candidates[1].candidate_id: "insufficient_evidence"}
    result = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert {item.verdict for item in result.findings} == {"unsupported", "insufficient_evidence"}
    assert all(item.execution_status == "completed" for item in result.findings)
    assert result.requested_operation_coverage == "complete"


@pytest.mark.parametrize("terminal_action", ["cancel", "revoke", "expire"])
def test_terminal_partial_claim_batches_release_only_unattempted_stages(tmp_path, terminal_action):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    asyncio.run(coordinator.execute_new(prepared))
    scheduler = coordinator.claims.scheduler
    config_id = env["registration"].configuration_identity
    registration = scheduler._registrations[config_id]
    original_dispatch = registration.dispatch
    stopped = {"value": False}

    async def complete_one_then_cancel(request, payload, accounting, approval):
        response = await original_dispatch(request, payload, accounting, approval)
        if not stopped["value"]:
            stopped["value"] = True
            if terminal_action == "cancel":
                scheduler.cancel(approval.operation_id)
            elif terminal_action == "revoke":
                scheduler.revoke(approval.operation_id)
            else:
                env["state"]["time"] = 501.0
        return response

    scheduler._registrations[config_id] = replace(registration, dispatch=complete_one_then_cancel)
    limits = _limits().model_copy(update={"max_evidence_objects": 1})
    result = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=config_id, limits=limits, authorization_expires_at=500.0,
        max_claim_requests=5))
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    reservation = next(item for item in ledger["reservations"] if item["role"] == "claim_verification")
    bindings = __import__("json").loads(reservation["stage_bindings_json"])
    assert len(bindings) > 1
    assert reservation["state"] == "completed"
    assert sum(item["tokens_charged"] for item in ledger["reservations"] if item["role"] == "claim_verification") > 0
    assert ledger["request_attempts"] == 2  # One grounded request and one completed claim stage.
    assert ledger["requests_reserved"] == 0 and ledger["tokens_reserved"] == 0
    assert 0 < sum(item.result_id is not None for item in result.findings) < len(result.findings)
    completed_before = {item.candidate.candidate_id: item.result_id for item in result.findings if item.result_id}
    calls_before_continuation = len(env["calls"])
    continued = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=config_id, limits=limits, authorization_expires_at=1000.0,
        max_claim_requests=5))
    assert len(env["calls"]) == calls_before_continuation + 1
    assert all(item.result_id for item in continued.findings)
    assert all(next(item for item in continued.findings if item.candidate.candidate_id == cid).result_id == rid
               for cid, rid in completed_before.items())


def test_generation_authorization_denial_releases_unattached_capacity_without_dispatch(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    original_consent = coordinator.synthesis.consent.confirm_exact_synthesis
    async def deny(*_args):
        return None
    coordinator.synthesis.consent.confirm_exact_synthesis = deny
    result = asyncio.run(coordinator.execute_new(prepared))
    assert result.parent_result_id is None and result.findings == () and result.positions == ()
    assert result.generation.status == "cancelled"
    assert env["calls"] == []
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert ledger["tokens_reserved"] == ledger["requests_reserved"] == 0
    assert ledger["tokens_consumed"] == ledger["request_attempts"] == 0
    old = next(row for row in ledger["reservations"] if row["role"] == "grounded_generation")
    assert old["state"] == "released" and old["operation_id"] is None
    coordinator.synthesis.consent.confirm_exact_synthesis = original_consent
    authorized = asyncio.run(coordinator.execute_new(prepared))
    assert authorized.parent_result_id and authorized.generation.status == "synthesized"
    assert len(env["calls"]) == 1
    later = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    old_after = next(row for row in later["reservations"] if row["reservation_id"] == old["reservation_id"])
    fresh = [row for row in later["reservations"] if row["role"] == "grounded_generation" and
             row["reservation_id"] != old["reservation_id"]]
    assert old_after == old and len(fresh) == 1 and fresh[0]["operation_id"]
    assert later["request_attempts"] == 1 and later["tokens_consumed"] > 0
    with pytest.raises(Exception, match="already has a grounded parent"):
        asyncio.run(coordinator.execute_new(prepared))
    assert len(env["calls"]) == 1


def test_repeated_generation_denial_uses_distinct_released_reservations(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    async def deny(*_args):
        return None
    coordinator.synthesis.consent.confirm_exact_synthesis = deny
    first = asyncio.run(coordinator.execute_new(prepared))
    second = asyncio.run(coordinator.execute_new(prepared))
    assert first.generation.status == second.generation.status == "cancelled"
    assert env["calls"] == []
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    rows = [row for row in ledger["reservations"] if row["role"] == "grounded_generation"]
    assert len(rows) == 2 and len({row["reservation_id"] for row in rows}) == 2
    assert all(row["state"] == "released" and row["operation_id"] is None for row in rows)
    assert ledger["tokens_reserved"] == ledger["tokens_consumed"] == 0
    assert ledger["requests_reserved"] == ledger["request_attempts"] == 0


@pytest.mark.parametrize("limited_status", ["insufficient_evidence", "representation_limited", "capacity_limited", "budget_limited"])
def test_nonprepared_generation_outcomes_remain_local_and_have_no_parent_or_inventory(tmp_path, limited_status):
    env = _build_synthesis_env(tmp_path, aspect_ids=("evaluation_results",), with_relationships=False,
                               supplementary_evidence=limited_status == "representation_limited",
                               representation_limited=limited_status == "representation_limited",
                               allow_nonprepared=limited_status == "representation_limited")
    env["calls"].clear()
    if limited_status == "insufficient_evidence":
        env["search"].empty = True
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow
    coordinator = VerifiedSynthesisWorkflow(synthesis=env["syn_workflow"], claims=env["claim_workflow"],
                                             persistence=env["persistence"])
    limits = _limits().model_copy(update={"max_evidence_objects": 1}) if limited_status == "capacity_limited" else _limits()
    reservation_limit = 1 if limited_status == "budget_limited" else 100_000
    prepared = coordinator.prepare_new(env["prep"].request_input, search=env["search"],
        index_bindings=env["bindings"], requirements=AssemblyRequirements(), limits=limits,
        registration=env["registration"], reservation_limit=reservation_limit,
        token_ceiling=500_000, request_ceiling=20, authorization_expires_at=500.0)
    assert prepared.preparation.status == limited_status
    assert prepared.synthesis_plan is None
    assert prepared.workflow.original_input["input_identity"] == prepared.preparation.input_identity
    assert env["calls"] == []
    assert env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["reservations"] == []
    result = asyncio.run(coordinator.execute_new(prepared))
    assert result.parent_result_id is None and result.positions == result.findings == ()
    assert result.preparation_status == limited_status
    assert result.requested_operation_coverage == "abstained"
    expected_category = {"insufficient_evidence": "retrieval", "representation_limited": "representation",
                         "capacity_limited": "capacity", "budget_limited": "budget"}[limited_status]
    assert any(item.category == expected_category for item in result.limitations), result.limitations
    if limited_status == "budget_limited":
        reason = next(item.reason for item in result.limitations if item.category == "budget")
        assert reason == "Grounded synthesis requires a reservation exceeding the configured token limit of 1."
        assert "None tokens" not in reason and "requires None" not in reason
    assert env["calls"] == []


def test_request_ceiling_includes_generation_and_leaves_claims_unattempted(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path, request_ceiling=1)
    result = asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert result.parent_result_id and len(result.findings) == 2
    assert all(item.result_id is None and item.verdict is None for item in result.findings)
    assert all(item.execution_status == "capacity_limited" for item in result.findings)
    assert any(item.scope == "finding" and item.category == "capacity" for item in result.limitations)
    assert len(env["calls"]) == 1
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert ledger["request_attempts"] == 1 and ledger["requests_reserved"] == 0
    assert len(env["persistence"].workflow_results("w", prepared.workflow.workflow_id,
                                                    role="grounded_parent")) == 1


def test_zero_claim_request_invocation_limit_preserves_parent_without_dispatch(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    generated = asyncio.run(coordinator.execute_new(prepared))
    calls = len(env["calls"])
    result = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=0))
    assert result.parent_result_id == generated.parent_result_id
    assert all(item.result_id is None and item.verdict is None for item in result.findings)
    assert all(item.execution_status == "capacity_limited" for item in result.findings)
    assert len(env["calls"]) == calls


def test_token_ceiling_after_generation_does_not_reverify_or_invent_verdicts(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    first = asyncio.run(coordinator.execute_new(prepared))
    consumed = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["tokens_consumed"]
    # The workflow contract is immutable; this separate workflow is prepared with a token ceiling
    # equal to the real generation reservation so generation leaves only its actual unspent margin.
    assert consumed > 0
    amount = prepared.preparation.accounting.total_token_reservation
    env2, coordinator2, prepared2, _ = _prepare_coordinator(tmp_path / "token", token_ceiling=amount)
    generated = asyncio.run(coordinator2.execute_new(prepared2))
    ledger = env2["persistence"].workflow_record("w", prepared2.workflow.workflow_id)
    before_calls = len(env2["calls"])
    result = asyncio.run(coordinator2.verify_existing(prepared2.workflow,
        claim_configuration_identity=env2["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    assert result.parent_result_id == generated.parent_result_id
    assert all(item.result_id is None and item.verdict is None for item in result.findings)
    assert all(item.execution_status == "capacity_limited" for item in result.findings)
    assert len(env2["calls"]) == before_calls
    after = env2["persistence"].workflow_record("w", prepared2.workflow.workflow_id)
    assert after["tokens_consumed"] == ledger["tokens_consumed"]
    assert after["request_attempts"] == 1


def test_claim_association_checkpoint_failure_recovers_original_result_without_dispatch(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    asyncio.run(coordinator.execute_new(prepared))
    persistence = env["persistence"]
    original_associate = persistence.associate_verified_workflow_result
    original_release = persistence.release_terminal_workflow_reservation
    failed = {"associate": False, "release": False}
    def fail_associate(*args, **kwargs):
        if kwargs.get("role") == "claim_verification" and not failed["associate"]:
            failed["associate"] = True
            coordinator.claims.scheduler.cancel(kwargs["operation_id"])
            raise OSError("claim association checkpoint failed")
        return original_associate(*args, **kwargs)
    def fail_release(*args, **kwargs):
        if not failed["release"]:
            failed["release"] = True
            raise OSError("terminal cleanup checkpoint failed")
        return original_release(*args, **kwargs)
    persistence.associate_verified_workflow_result = fail_associate
    persistence.release_terminal_workflow_reservation = fail_release
    with pytest.raises(OSError, match="claim association checkpoint failed") as caught:
        asyncio.run(coordinator.verify_existing(prepared.workflow,
            claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
            authorization_expires_at=500.0, max_claim_requests=5))
    assert any("terminal cleanup checkpoint failed" in note for note in getattr(caught.value, "__notes__", ()))
    calls_after_dispatch = len(env["calls"])
    persistence.associate_verified_workflow_result = original_associate
    recovered = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    assert len(env["calls"]) == calls_after_dispatch
    assert all(item.result_id and item.verdict == "supported" for item in recovered.findings)
    assert len(persistence.workflow_results("w", prepared.workflow.workflow_id,
                                            role="claim_verification")) == 2
    ledger = persistence.workflow_record("w", prepared.workflow.workflow_id)
    assert ledger["tokens_reserved"] == ledger["requests_reserved"] == 0


def test_coordinator_rejects_incompatible_synthesis_persistence_before_mutation(tmp_path):
    env = _build_synthesis_env(tmp_path)
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow
    other_repo = LocalRepository(SQLiteDatabase(tmp_path / "other.sqlite3"), AssetStore(tmp_path / "other-assets"))
    other_persistence = type(env["persistence"])(other_repo)
    with pytest.raises(ValueError, match="share repository, scheduler, and persistence"):
        VerifiedSynthesisWorkflow(synthesis=env["syn_workflow"], claims=env["claim_workflow"],
                                  persistence=other_persistence)


def test_supplementary_expansion_stays_in_original_claim_reservation(tmp_path):
    from scholarlens.core.claim_verification import VerificationSupplementaryPlan, candidates_from_persisted_result
    from scholarlens.core.models import EvidenceRetrievalHit, ResolvedEvidenceHit
    from test_claim_verification import _VerificationSearchDouble
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path, supplementary_evidence=True)
    generated = asyncio.run(coordinator.execute_new(prepared))
    candidate = candidates_from_persisted_result(env["persistence"], "w", generated.parent_result_id,
        "grounded_synthesis", synthesis_workflow=coordinator.synthesis)[0]
    source_by_id = {source.evidence.evidence_id: source.evidence for source in env["prep"].manifest.sources}
    cited = {item.evidence_id for item in candidate.cited_evidence}
    extra = next(source_by_id[eid] for eid in source_by_id if source_by_id[eid].ownership.paper_id == candidate.paper_id
                 and eid not in cited)
    binding = next(item for item in env["bindings"] if item.paper_id == candidate.paper_id)
    search = _VerificationSearchDouble({binding.index_id: (ResolvedEvidenceHit(
        EvidenceRetrievalHit(extra.evidence_id, 1, 0.95), extra),)}, repository=env["repo"])
    supplementary = VerificationSupplementaryPlan(workspace_id="w", paper_id=candidate.paper_id,
        target_candidate_id=candidate.candidate_id, parent_result_id=candidate.parent_result_id,
        workflow="grounded_synthesis", finding_location=candidate.finding_location,
        justification="The attributed finding needs a second same-paper evidence source.",
        index_binding=binding, max_candidates=1)
    before = len(env["persistence"].workflow_record("w", prepared.workflow.workflow_id)["reservations"])
    result = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5,
        supplementary_plan=supplementary, supplementary_search=search))
    record = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    claim_reservations = [row for row in record["reservations"] if row["role"] == "claim_verification"]
    assert len(claim_reservations) == 1 and len(record["reservations"]) == before + 1
    assert search.query_calls and search.query_calls[0][3] == (candidate.paper_id,)
    plan = env["state"]["claim_plan"]
    assert plan.supplementary_outcome.applied
    assert plan.supplementary_outcome.target_candidate_id == candidate.candidate_id
    assert any(batch.assembly.supplementary_policy == "bounded_one_pass_v1" for batch in plan.batches)
    assert all(item.result_id for item in result.findings)
    owned = {cid for stage in __import__("json").loads(claim_reservations[0]["stage_bindings_json"])
             for cid in stage["candidate_ids"]}
    assert candidate.candidate_id in owned
    calls = len(env["calls"])
    repeated = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5,
        supplementary_plan=supplementary, supplementary_search=search))
    assert len(env["calls"]) == calls and len(repeated.findings) == len(result.findings)


def test_partial_multistage_checkpoint_recovery_associates_completed_stage_then_continues(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    asyncio.run(coordinator.execute_new(prepared))
    config_id = env["registration"].configuration_identity
    persistence = env["persistence"]
    original_save = persistence.save_result_bundles
    interrupted = {"value": False}
    def interrupt_first_persistence(*args, **kwargs):
        if not interrupted["value"]:
            interrupted["value"] = True
            raise OSError("simulated application persistence interruption")
        return original_save(*args, **kwargs)
    persistence.save_result_bundles = interrupt_first_persistence
    limits = _limits().model_copy(update={"max_evidence_objects": 1})
    partial = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=config_id, limits=limits, authorization_expires_at=500.0,
        max_claim_requests=5))
    claim = next(row for row in persistence.workflow_record("w", prepared.workflow.workflow_id)["reservations"]
                 if row["role"] == "claim_verification")
    stage_bindings = __import__("json").loads(claim["stage_bindings_json"])
    assert interrupted["value"] and len(stage_bindings) > 1
    assert partial.claims and partial.claims.operation_id == claim["operation_id"]
    assert len(coordinator.claims.scheduler.attempts_for_operation(claim["operation_id"])) == 1
    assert len(env["calls"]) == 2
    persistence.save_result_bundles = original_save
    calls_before_recovery = len(env["calls"])
    recovered = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=claim["operation_id"],
                                                        role="claim_verification"))
    assert recovered.operation_id == claim["operation_id"]
    assert len({item.result_id for item in recovered.candidate_results if item.result_id}) == 1
    assert len(env["calls"]) == calls_before_recovery
    associated = persistence.workflow_results("w", prepared.workflow.workflow_id, role="claim_verification")
    assert len(associated) == 1 and all(row["operation_id"] == claim["operation_id"] for row in associated)
    state = persistence.workflow_record("w", prepared.workflow.workflow_id)
    assert state["request_attempts"] == 2 and state["tokens_consumed"] > 0
    again = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=claim["operation_id"],
                                                   role="claim_verification"))
    assert len(env["calls"]) == calls_before_recovery
    assert {item.result_id for item in again.candidate_results if item.result_id} == {
        row["result_id"] for row in associated}
    continued = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=claim["operation_id"],
        role="claim_verification", continue_pending=True))
    assert continued.operation_id == claim["operation_id"]
    assert len(env["calls"]) == calls_before_recovery + 1
    continued_results = {item.result_id for item in continued.candidate_results if item.result_id}
    assert len(continued_results) == 2
    associated_after_continuation = persistence.workflow_results(
        "w", prepared.workflow.workflow_id, role="claim_verification")
    assert len(associated_after_continuation) == 2
    assert all(row["operation_id"] == claim["operation_id"] for row in associated_after_continuation)
    final_state = persistence.workflow_record("w", prepared.workflow.workflow_id)
    assert final_state["request_attempts"] == 3
    assert final_state["tokens_consumed"] == _exact_attempt_token_charges(env, final_state)
    final_repeat = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=claim["operation_id"],
        role="claim_verification"))
    assert len(env["calls"]) == calls_before_recovery + 1
    assert {item.result_id for item in final_repeat.candidate_results if item.result_id} == continued_results


def test_claim_candidate_state_uses_its_exact_stage_when_invalid_stage_halts_later_stage(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    asyncio.run(coordinator.execute_new(prepared))
    scheduler = coordinator.claims.scheduler
    config_id = env["registration"].configuration_identity
    registration = scheduler._registrations[config_id]
    dispatches = {"count": 0}

    async def invalid_first_stage(request, payload, accounting, approval):
        dispatches["count"] += 1
        assert approval.consume(scheduler_id=approval.scheduler_id, client_id=approval.client_id,
            request_identity=request.request_identity, payload_identity=payload.payload_identity,
            accounting_digest=accounting_identity(accounting), reservation_identity=approval.reservation_identity)
        return ResearchInferenceResponse(request_identity=request.request_identity, content="{invalid",
            usage=None, transport=InferenceTransportMetadata(provider_id="groq", model_id="synthetic-model",
                                                               http_status=200))

    scheduler._registrations[config_id] = replace(registration, dispatch=invalid_first_stage)
    limits = _limits().model_copy(update={"max_evidence_objects": 1})
    result = asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=config_id, limits=limits, authorization_expires_at=500.0,
        max_claim_requests=5))
    reservation = next(row for row in env["persistence"].workflow_record(
        "w", prepared.workflow.workflow_id)["reservations"] if row["role"] == "claim_verification")
    bindings = __import__("json").loads(reservation["stage_bindings_json"])
    assert len(bindings) == 2 and dispatches["count"] == 1
    by_stage = {binding["stage_id"]: binding["candidate_ids"] for binding in bindings}
    by_candidate = {item.candidate.candidate_id: item for item in result.findings}
    invalid_candidate = by_stage[bindings[0]["stage_id"]][0]
    assert all(item.result_id is None and item.verdict is None for item in result.findings)
    assert by_candidate[invalid_candidate].execution_status == "operational_failure"
    assert by_candidate[invalid_candidate].diagnostic_result_id
    unattempted_candidate = by_stage[bindings[1]["stage_id"]][0]
    assert by_candidate[unattempted_candidate].execution_status == "pending"
    assert by_candidate[unattempted_candidate].diagnostic_result_id is None
    assert len(scheduler.attempts_for_operation(reservation["operation_id"])) == 1
    ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert ledger["request_attempts"] == 2
    assert ledger["tokens_consumed"] == _exact_attempt_token_charges(env, ledger)


def test_relationship_coverage_reopens_without_optional_execution_dependency(tmp_path):
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow

    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    _enable_relationships(env, coordinator)
    asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0, max_claim_requests=5))
    pending = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity,
        limits=_limits(), authorization_expires_at=500.0, max_relationship_requests=0))
    assert len(pending.relationship_coverage) == 1
    assert pending.relationship_coverage[0].canonical_candidate_id
    assert pending.relationship_coverage[0].operational_state == "capacity_limited"
    pending_record = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    pending_budget = (pending_record["request_attempts"], pending_record["tokens_consumed"])

    without_relationships = VerifiedSynthesisWorkflow(synthesis=coordinator.synthesis,
        claims=coordinator.claims, relationships=None, persistence=coordinator.persistence)
    reopened = asyncio.run(without_relationships.verify_existing(prepared.workflow,
        claim_configuration_identity=None, limits=None, authorization_expires_at=None))
    assert reopened.relationship_coverage == pending.relationship_coverage
    current = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert (current["request_attempts"], current["tokens_consumed"]) == pending_budget
    with pytest.raises(ValueError, match="relationship verification workflow dependency is required"):
        asyncio.run(without_relationships.verify_relationships(prepared.workflow,
            relationship_configuration_identity=env["registration"].configuration_identity,
            limits=_limits(), authorization_expires_at=500.0))

    completed = asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity,
        limits=_limits(), authorization_expires_at=500.0))
    assert completed.relationship_coverage[0].scientific_verdict == "supported"
    completed_record = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    completed_budget = (completed_record["request_attempts"], completed_record["tokens_consumed"])
    reopened_completed = asyncio.run(without_relationships.verify_existing(prepared.workflow,
        claim_configuration_identity=None, limits=None, authorization_expires_at=None))
    assert reopened_completed.relationship_coverage == completed.relationship_coverage
    current = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    assert (current["request_attempts"], current["tokens_consumed"]) == completed_budget


def test_coordinator_topic_none_prepares_executes_and_reopens_exact_identity(tmp_path):
    from scholarlens.core.grounded_synthesis import open_saved_synthesis

    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path, topic=None,
        aspect_ids=("evaluation_results", "limitations"))
    assert prepared.preparation.request_input.topic is None
    assert prepared.workflow.original_input["topic"] is None
    result = asyncio.run(coordinator.execute_new(prepared))
    assert result.generation and result.generation.status == "synthesized"
    saved = open_saved_synthesis(env["persistence"], "w", result.parent_result_id)
    assert saved.request.topic is None
    historical = coordinator.start_existing("w", result.parent_result_id, token_ceiling=100_000,
                                             request_ceiling=5)
    assert historical.original_input["topic"] is None
    reopened = asyncio.run(coordinator.verify_existing(historical,
        claim_configuration_identity=None, limits=None, authorization_expires_at=None))
    assert len(reopened.positions) == 4
    assert {(item.paper_id, item.aspect_id) for item in reopened.positions} == {
        (paper, aspect) for paper in prepared.workflow.paper_ids
        for aspect in prepared.workflow.original_input["aspect_ids"]}


def test_grounded_generation_association_failure_recovers_exact_result_without_replay(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    persistence = env["persistence"]
    original_associate = persistence.associate_verified_workflow_result
    injected = {"failed": False}

    def fail_parent_association(*args, **kwargs):
        if kwargs.get("role") == "grounded_parent" and not injected["failed"]:
            injected["failed"] = True
            raise OSError("injected generation association failure")
        return original_associate(*args, **kwargs)

    persistence.associate_verified_workflow_result = fail_parent_association
    with pytest.raises(OSError, match="injected generation association failure"):
        asyncio.run(coordinator.execute_new(prepared))
    record = persistence.workflow_record("w", prepared.workflow.workflow_id)
    reservation = next(row for row in record["reservations"] if row["role"] == "grounded_generation")
    assert not persistence.workflow_results("w", prepared.workflow.workflow_id, role="grounded_parent")
    result_ids = persistence.result_ids_for_stage("w", reservation["operation_id"], "grounded_synthesis")
    assert len(result_ids) == 1
    result_id = result_ids[0]
    from scholarlens.core.grounded_synthesis import open_saved_synthesis
    assert open_saved_synthesis(persistence, "w", result_id).request.topic == prepared.preparation.request_input.topic
    assert len(env["scheduler"].attempts_for_operation(reservation["operation_id"])) == 1
    before_budget = (record["request_attempts"], record["tokens_consumed"])
    calls_before_recovery = len(env["calls"])
    persistence.associate_verified_workflow_result = original_associate

    recovered = asyncio.run(coordinator.recover_child(prepared.workflow,
        operation_id=reservation["operation_id"], role="grounded_generation"))
    assert recovered.result_id == result_id
    repeated = asyncio.run(coordinator.recover_child(prepared.workflow,
        operation_id=reservation["operation_id"], role="grounded_generation"))
    assert repeated.result_id == result_id
    assert len(env["calls"]) == calls_before_recovery
    associated = persistence.workflow_results("w", prepared.workflow.workflow_id, role="grounded_parent")
    assert len(associated) == 1 and associated[0]["result_id"] == result_id
    repeated_execution = asyncio.run(coordinator.execute_new(prepared))
    assert repeated_execution.parent_result_id == result_id
    final_record = persistence.workflow_record("w", prepared.workflow.workflow_id)
    assert (final_record["request_attempts"], final_record["tokens_consumed"]) == before_budget
    assert len([row for row in final_record["reservations"] if row["role"] == "grounded_generation"]) == 1


# Phase 6C.4c acceptance: real authoritative persistence with mocked transport.
def test_f1_f5_scoped_consensus_and_immutable_revisions(tmp_path):
    env, coordinator, prepared, _ = _prepare_coordinator(tmp_path, topic=None, duplicate_relationship=True, paper_count=3)
    env["state"]["finalization_empty_papers"] = (prepared.workflow.paper_ids[-1],)
    _enable_relationships(env, coordinator)
    generated = asyncio.run(coordinator.execute_new(prepared))
    first = coordinator.persist_finalization(prepared.workflow)
    snapshot = coordinator.open_finalized("w", first.result_id)
    assert snapshot.synthesis.topic is None
    assert not snapshot.synthesis.conclusions
    assert len(snapshot.proposition_coverage) == len(generated.relationship_propositions)
    assert coordinator.persist_finalization(prepared.workflow).result_id == first.result_id
    asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    claims_only = coordinator.build_finalization(prepared.workflow)
    assert claims_only.findings and not claims_only.synthesis.conclusions
    asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    before_calls = len(env["calls"])
    before_ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    second = coordinator.persist_finalization(prepared.workflow)
    newer = coordinator.open_finalized("w", second.result_id)
    assert second.result_id != first.result_id
    assert coordinator.open_finalized("w", first.result_id) == snapshot
    assert all(c.classification == "consensus" for c in newer.synthesis.conclusions)
    assert {c.source_id for c in newer.synthesis.conclusions} == {p.relationship_id for p in generated.relationship_propositions}
    for conclusion in newer.synthesis.conclusions:
        original = next(p for p in generated.relationship_propositions if p.relationship_id == conclusion.source_id)
        assert conclusion.finding_ids == original.premise_finding_ids
        assert conclusion.paper_ids == prepared.workflow.paper_ids[:2]
        assert prepared.workflow.paper_ids[-1] not in conclusion.paper_ids
    assert len(env["calls"]) == before_calls
    after_ledger = env["persistence"].workflow_record("w", prepared.workflow.workflow_id)
    for key in ("tokens_consumed", "tokens_reserved", "request_attempts", "requests_reserved"):
        assert before_ledger[key] == after_ledger[key]


@pytest.mark.parametrize("kind,verdict,comparable,different,classification", [
    ("disagreement", "supported", {"task", "scope"}, {"dataset"}, "potential_disagreement"),
    ("contradiction", "supported", {"task", "dataset", "metric", "experimental_conditions", "scope"}, set(), "potential_disagreement"),
    ("contextual_difference", "supported", {"task", "scope"}, {"dataset"}, None),
    ("superiority", "supported", {"task", "dataset", "metric", "experimental_conditions", "scope"}, set(), None),
    ("agreement", "unsupported", {"task", "dataset", "scope"}, set(), None),
    ("agreement", "supported", {"task", "scope"}, set(), None),
    ("agreement", "insufficient_evidence", {"task", "scope"}, set(), "insufficient_evidence"),
])
def test_f2_f3_relationship_classification(tmp_path, kind, verdict, comparable, different, classification):
    env, coordinator, prepared, _ = _prepare_coordinator(tmp_path)
    env["state"].update(finalization_kind=kind, finalization_verdict=verdict,
        finalization_comparable=comparable, finalization_different=different)
    _enable_relationships(env, coordinator)
    asyncio.run(coordinator.execute_new(prepared, continue_verification=True,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    asyncio.run(coordinator.verify_relationships(prepared.workflow,
        relationship_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    result = coordinator.persist_finalization(prepared.workflow)
    snapshot = coordinator.open_finalized("w", result.result_id)
    assert len(snapshot.proposition_coverage) == 1
    if verdict == "insufficient_evidence":
        proposition = snapshot.proposition_coverage[0]
        assert proposition.relationship_result_id
        assert proposition.scientific_outcome == "insufficient_evidence"
        assert not proposition.eligible_for_conclusion
        from scholarlens.core.relationship_workflow import open_saved_relationship_assessment
        saved = open_saved_relationship_assessment(env["persistence"], "w", proposition.relationship_result_id)
        assert saved.assessment.verdict == "insufficient_evidence"
        assert not saved.assessment.withheld
        assert proposition.canonical_candidate_id == saved.candidate.candidate_id
        assert proposition.premise_claim_result_ids == tuple(premise.result_id for premise in saved.candidate.premises)
        assert proposition.kind == saved.candidate.proposition.kind
        assert proposition.text == saved.candidate.proposition.text
        assert proposition.scientific_scope == saved.candidate.proposition.scientific_scope
        conclusion, = snapshot.synthesis.conclusions
        expected_papers = tuple(position.paper_id for position in snapshot.synthesis.positions
            if set(position.finding_ids) & set(proposition.premise_finding_ids))
        assert conclusion.source_id == proposition.proposition_id
        assert conclusion.relationship_kind == proposition.kind == kind
        assert conclusion.finding_ids == proposition.premise_finding_ids
        assert conclusion.paper_ids == expected_papers
        assert snapshot.synthesis.aspect_ids == (conclusion.aspect_id,)
        assert conclusion.scientific_scope == proposition.scientific_scope
        assert conclusion.verification_result_id == proposition.relationship_result_id
        return
    assert snapshot.proposition_coverage[0].relationship_result_id
    assert [c.classification for c in snapshot.synthesis.conclusions] == ([] if classification is None else [classification])
    if classification:
        assert snapshot.synthesis.conclusions[0].relationship_kind == kind
    from scholarlens.core.relationship_workflow import open_saved_relationship_assessment
    assessment = open_saved_relationship_assessment(env["persistence"], "w",
        snapshot.proposition_coverage[0].relationship_result_id).assessment
    assert len(assessment.context) == 7
    assert {c.dimension for c in assessment.context if c.status == "different"} == different


@pytest.mark.parametrize("empty", [False, True])
def test_f4_grounded_only_and_empty_positions(tmp_path, empty):
    env = _build_synthesis_env(tmp_path, empty_findings=empty, with_relationships=not empty)
    from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow
    coordinator = VerifiedSynthesisWorkflow(synthesis=env["syn_workflow"], claims=env["claim_workflow"])
    workflow = coordinator.start_existing("w", env["executed"].result_id, token_ceiling=100000, request_ceiling=10)
    result = coordinator.persist_finalization(workflow)
    snapshot = coordinator.open_finalized("w", result.result_id)
    assert snapshot.synthesis.positions == env["executed"].candidate.positions
    assert snapshot.semantic_status == "unverified"
    assert not snapshot.synthesis.conclusions
    assert len(snapshot.finding_coverage) == len(env["executed"].candidate.findings)


def test_f3_claim_insufficiency_and_blocked_proposition(tmp_path):
    env, coordinator, prepared, _ = _prepare_coordinator(tmp_path)
    generated = asyncio.run(coordinator.execute_new(prepared))
    env["state"]["claim_verdicts"] = {generated.findings[0].candidate.candidate_id: "insufficient_evidence",
        generated.findings[1].candidate.candidate_id: "unsupported"}
    asyncio.run(coordinator.verify_existing(prepared.workflow,
        claim_configuration_identity=env["registration"].configuration_identity, limits=_limits(),
        authorization_expires_at=500.0))
    snapshot = coordinator.open_finalized("w", coordinator.persist_finalization(prepared.workflow).result_id)
    assert len(snapshot.synthesis.conclusions) == 1
    assert snapshot.synthesis.conclusions[0].source_id == generated.findings[0].finding_id
    assert snapshot.synthesis.conclusions[0].classification == "insufficient_evidence"
    assert snapshot.proposition_coverage[0].execution_state == "blocked_by_premise"
    assert snapshot.proposition_coverage[0].scientific_outcome == "unverified"


def test_f6_finalization_rejects_forgery_omission_and_dependency_tampering(tmp_path):
    from scholarlens.storage.research import PersistenceValidationError
    from scholarlens.core.verified_workflow import SynthesisConclusion
    env, coordinator, prepared, _ = _prepare_coordinator(tmp_path)
    generated = asyncio.run(coordinator.execute_new(prepared))
    snapshot = coordinator.build_finalization(prepared.workflow)
    forged = SynthesisConclusion(source_id="invented", aspect_id="evaluation_results", finding_ids=(),
        paper_ids=("p1", "p2"), classification="consensus", scientific_scope="invented",
        verification_result_id="a" * 64, relationship_kind="agreement")
    for changed in (snapshot.model_copy(update={"synthesis": snapshot.synthesis.model_copy(update={"conclusions": (forged,)})}),
            snapshot.model_copy(update={"synthesis": snapshot.synthesis.model_copy(update={"positions": ()})}),
            snapshot.model_copy(update={"proposition_coverage": ()})):
        with pytest.raises(PersistenceValidationError):
            coordinator.persist_finalization(prepared.workflow, changed)
    result = coordinator.persist_finalization(prepared.workflow)
    with env["persistence"].database.transaction() as connection:
        connection.execute("DELETE FROM research_result_dependencies WHERE workspace_id=? AND result_id=?", ("w", result.result_id))
    with pytest.raises(PersistenceValidationError):
        coordinator.open_finalized("w", result.result_id)
