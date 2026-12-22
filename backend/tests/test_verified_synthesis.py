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
                         supplementary_evidence=False):
    env = _build_synthesis_env(tmp_path, aspect_ids=("evaluation_results",), with_relationships=True,
                               supplementary_evidence=supplementary_evidence)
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


def test_invalid_claim_diagnostic_is_operational_and_never_replayed(tmp_path):
    env, coordinator, prepared, _allowed = _prepare_coordinator(tmp_path)
    asyncio.run(coordinator.execute_new(prepared))
    scheduler = coordinator.claims.scheduler
    config_id = env["registration"].configuration_identity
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
    scheduler = coordinator.claims.scheduler
    config_id = env["registration"].configuration_identity
    registration = scheduler._registrations[config_id]
    original_dispatch = registration.dispatch
    stopped = {"value": False}
    async def complete_one_then_cancel(request, payload, accounting, approval):
        response = await original_dispatch(request, payload, accounting, approval)
        if not stopped["value"]:
            stopped["value"] = True
            scheduler.cancel(approval.operation_id)
        return response
    scheduler._registrations[config_id] = replace(registration, dispatch=complete_one_then_cancel)
    persistence = env["persistence"]
    original_associate = persistence.associate_verified_workflow_result
    failed = {"value": False}
    def interrupt_first_association(*args, **kwargs):
        if kwargs.get("role") == "claim_verification" and not failed["value"]:
            failed["value"] = True
            raise OSError("simulated association checkpoint interruption")
        return original_associate(*args, **kwargs)
    persistence.associate_verified_workflow_result = interrupt_first_association
    limits = _limits().model_copy(update={"max_evidence_objects": 1})
    with pytest.raises(OSError, match="association checkpoint interruption"):
        asyncio.run(coordinator.verify_existing(prepared.workflow,
            claim_configuration_identity=config_id, limits=limits, authorization_expires_at=500.0,
            max_claim_requests=5))
    claim = next(row for row in persistence.workflow_record("w", prepared.workflow.workflow_id)["reservations"]
                 if row["role"] == "claim_verification")
    stage_bindings = __import__("json").loads(claim["stage_bindings_json"])
    assert len(stage_bindings) > 1 and claim["state"] == "completed"
    calls_before_recovery = len(env["calls"])
    persistence.associate_verified_workflow_result = original_associate
    recovered = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=claim["operation_id"],
                                                        role="claim_verification"))
    assert recovered.operation_id == claim["operation_id"]
    assert any(item.result_id for item in recovered.candidate_results)
    assert len(env["calls"]) == calls_before_recovery
    associated = persistence.workflow_results("w", prepared.workflow.workflow_id, role="claim_verification")
    assert associated and all(row["operation_id"] == claim["operation_id"] for row in associated)
    state = persistence.workflow_record("w", prepared.workflow.workflow_id)
    assert state["request_attempts"] == 2 and state["tokens_consumed"] > 0
    again = asyncio.run(coordinator.recover_child(prepared.workflow, operation_id=claim["operation_id"],
                                                   role="claim_verification"))
    assert len(env["calls"]) == calls_before_recovery
    assert {item.result_id for item in again.candidate_results if item.result_id} == {
        row["result_id"] for row in associated}
