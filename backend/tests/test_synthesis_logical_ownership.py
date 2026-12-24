from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from scholarlens.adapters.groq import GroqGenerationError
from scholarlens.core.accounting import accounting_identity
from scholarlens.core.relationship_verification import (
    RelationshipCandidateInput, RelationshipProposition, plan_relationship_batches,
)
from scholarlens.core.verified_workflow import (
    WorkflowStageBinding, create_verified_workflow, register_relationship_proposition,
    reserve_workflow_operation,
)
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.database import SQLiteDatabase
from scholarlens.storage.research import PersistenceValidationError, ResearchPersistence, ResearchPersistenceConflict
from scholarlens.storage.repository import LocalRepository
from test_typed_research_inference import _client, _ok, _schedule
from test_verified_synthesis_inventory import (
    _build_synthesis_env, _limits, _reserve_and_execute_claims, _start_existing_synthesis_workflow,
    _synthesis_contract, candidates_from_persisted_result,
)
from test_relationship_verification import (
    _RelationshipConsent, _build_relationship_scheduler_and_workflow, _valid_decision,
)
from test_verification_workflow import _mock_groq_registration


def _env(tmp_path, *, token_ceiling=100_000, request_ceiling=20):
    base = _build_synthesis_env(tmp_path / "base", with_relationships=False)
    saved = base["executed"]
    workflow = _synthesis_contract("w", saved.candidate.paper_ids, {
        "kind": "new_research_synthesis", "paper_ids": list(saved.candidate.paper_ids),
        "aspect_ids": list(saved.candidate.aspect_ids), "topic": saved.candidate.topic,
        "input_identity": "a" * 64, "plan_identity": "b" * 64,
    }, token_ceiling=token_ceiling, request_ceiling=request_ceiling)
    create_verified_workflow(base["persistence"], workflow)
    return base, workflow


def _binding(stage="s0", *, ids=(), token=100, suffix="1"):
    return {"stage_id": stage, "request_identity": suffix * 64,
        "payload_identity": "2" * 64, "accounting_identity": "3" * 64,
        "reserved_tokens": token, "candidate_ids": list(ids)}


def _reserve(p, wf, key, role, binding, *, purpose=None):
    return p.reserve_verified_workflow_child(workspace_id=wf.workspace_id,
        workflow_id=wf.workflow_id, reservation_id=key * 64, role=role,
        purpose=purpose or ("grounded_synthesis:v1:test" if role == "grounded_generation"
            else "relationship_verification:v1:test" if role == "relationship_verification"
            else "claim_verification:v1:test"), paper_ids=wf.paper_ids,
        stage_bindings=tuple(binding))


def _new_synthesis_workflow(base):
    prep, plan = base["prep"], base["plan"]
    workflow = _synthesis_contract("w", prep.request_input.paper_ids, {
        "kind": "new_research_synthesis", "paper_ids": list(prep.request_input.paper_ids),
        "aspect_ids": list(prep.request_input.aspect_ids), "topic": prep.request_input.topic,
        "input_identity": prep.input_identity, "plan_identity": plan.plan_identity,
    })
    create_verified_workflow(base["persistence"], workflow)
    return workflow


def _execute_new_synthesis(base, workflow, *, after_reservation=None, after_prepared=None):
    reservation_id = "d" * 64
    def transform(authorization, plan):
        prep = plan.preparation
        bound = reserve_workflow_operation(base["persistence"], authorization,
            workflow_id=workflow.workflow_id, role="grounded_generation", reservation_id=reservation_id,
            stages=(WorkflowStageBinding(stage_id="grounded_synthesis",
                request_identity=prep.inference_request.request_identity,
                payload_identity=prep.payload.payload_identity,
                accounting_identity=accounting_identity(prep.accounting),
                reserved_tokens=prep.accounting.total_token_reservation),))
        if after_reservation is not None:
            after_reservation(reservation_id)
        return bound
    scheduler = base["syn_workflow"].scheduler
    original_authorize = scheduler.authorize_operation
    async def capture_authorization_error(*args, **kwargs):
        try:
            return await original_authorize(*args, **kwargs)
        except Exception as exc:
            base["authorization_error"] = f"{type(exc).__name__}: {exc}"
            raise
    scheduler.authorize_operation = capture_authorization_error
    if after_prepared is not None:
        persistence = base["persistence"]
        original_save = persistence.save_prepared_request
        def save_then_inject(*args, **kwargs):
            value = original_save(*args, **kwargs)
            after_prepared(reservation_id)
            return value
        persistence.save_prepared_request = save_then_inject
    result = asyncio.run(base["syn_workflow"].execute(base["plan"], authorization_transform=transform))
    return result, reservation_id


def _schedule_synthesis_claim(base, workflow, reservation_id, candidates, handler, *, extra_stages=(),
                              clock=lambda: 10.0):
    base["scheduler"].release_executor()
    client = _client(handler, max_retries=0)
    prep = base["prep"]
    scheduler, operation_id, _profile, _policy = _schedule(base["repo"], prep.manifest,
        prep.inference_request, client, max_tokens=300_000, max_requests=50,
        clock=clock,
        workflow_binding=(base["persistence"], workflow, reservation_id,
            "claim_verification", tuple(candidates), tuple(extra_stages)))
    return scheduler, operation_id, client


def _relationship_env(tmp_path, *, supplementary_evidence=False):
    base = _build_synthesis_env(tmp_path, bind_new_workflow=True, with_relationships=True,
                                supplementary_evidence=supplementary_evidence)
    workflow = base["workflow_contract"]
    candidates = candidates_from_persisted_result(
        base["persistence"], "w", base["executed"].result_id, "grounded_synthesis")
    _reserve_and_execute_claims(base, workflow, candidates)
    claim_by_location = {}
    from scholarlens.core.verification_workflow import open_saved_verification_claim
    for row in base["persistence"].workflow_results("w", workflow.workflow_id, role="claim_verification"):
        claim = open_saved_verification_claim(base["persistence"], "w", row["result_id"])
        claim_by_location[claim.candidate.finding_location] = row["result_id"]

    saved = base["executed"]
    requests = []
    for proposition in saved.candidate.relationships:
        premise_ids = tuple(claim_by_location[
            f"aspects.{proposition.aspect_id}.findings_by_id.{finding_id}"]
            for finding_id in proposition.premise_finding_ids)
        requests.append(RelationshipCandidateInput(premise_result_ids=premise_ids,
            proposition=RelationshipProposition(kind=proposition.kind, text=proposition.text,
                scientific_scope=proposition.scientific_scope,
                material_dimensions=proposition.material_dimensions,
                target_dimensions=proposition.target_dimensions)))

    plan_box = {}
    calls = []
    mode = {"response": "valid"}
    def relationship_handler(request):
        calls.append(request)
        if mode["response"] == "unknown":
            from httpx import Response
            return Response(503, json={"error": "synthetic unknown remote outcome"})
        if mode["response"] == "invalid":
            return _ok(request, "{\"decisions\": []}")
        plan = plan_box["plan"]
        user_text = json.dumps(json.loads(request.content.decode("utf-8"))["messages"])
        batch = next(batch for batch in plan.batches
                     if all(alias in user_text for alias in batch.relationship_aliases))
        decisions = []
        for alias in batch.relationship_aliases:
            allowed = tuple(sorted({evidence_alias for item in batch.permissions
                if item.relationship_alias == alias for evidence_alias in item.permitted_aliases}))
            decisions.append(_valid_decision(alias, allowed))
        return _ok(request, json.dumps({"decisions": decisions}))

    registration = _mock_groq_registration(relationship_handler, name="synthesis-relationship-ownership")
    consent = _RelationshipConsent()
    scheduler, relationship_workflow = _build_relationship_scheduler_and_workflow(
        base["repo"], consent, (registration,))
    plans = []
    registered = []
    for input_item in requests:
        plan = plan_relationship_batches(persistence=base["persistence"], workspace_id="w",
            candidates=(input_item,), configuration_identity=registration.configuration_identity,
            scheduler=scheduler, limits=_limits(), aggregate_token_budget=200_000,
            paper_ids=workflow.paper_ids)
        candidate = plan.outcomes[0].candidate
        assert candidate is not None
        register_relationship_proposition(base["persistence"], workflow, candidate)
        plans.append(plan)
        registered.append(candidate)
    plan_box["plan"] = plans[0]
    base["scheduler"].release_executor()
    return {**base, "relationship_workflow": relationship_workflow,
        "relationship_scheduler": scheduler, "relationship_registration": registration,
        "relationship_consent": consent, "relationship_plans": tuple(plans),
        "relationship_candidates": tuple(registered), "relationship_calls": calls,
        "relationship_plan_box": plan_box, "relationship_mode": mode}


def _relationship_stage_binding(plan, candidate):
    from scholarlens.core.relationship_workflow import relationship_stage_id
    batch = next(batch for batch in plan.batches if candidate in batch.candidates)
    return WorkflowStageBinding(stage_id=relationship_stage_id(batch.batch_index),
        request_identity=batch.request.request_identity, payload_identity=batch.payload.payload_identity,
        accounting_identity=accounting_identity(batch.accounting),
        reserved_tokens=batch.accounting.total_token_reservation,
        candidate_ids=(candidate.candidate_id,)).model_dump(mode="json")


def _execute_relationship(env, *, after_bind=None, inject_dispatch_conflict=False,
                          mutate_dispatch_binding=None, stop_before_dispatch=False):
    from scholarlens.core.relationship_workflow import relationship_stage_id
    plan = env["relationship_plans"][0]
    candidate = env["relationship_candidates"][0]
    reservation_id = "c" * 64
    scheduler = env["relationship_scheduler"]
    original_dispatch = scheduler.dispatch
    async def dispatch(*args, **kwargs):
        try:
            if stop_before_dispatch:
                scheduler.cancel(kwargs["operation_id"])
            if inject_dispatch_conflict:
                _insert_legacy_conflict(env["persistence"], env["workflow_contract"].workflow_id,
                    "c" * 64, "d" * 64)
            if mutate_dispatch_binding is not None:
                with env["persistence"].database.transaction() as connection:
                    reservation = connection.execute(
                        "SELECT role,stage_bindings_json FROM research_workflow_reservations "
                        "WHERE workspace_id='w' AND workflow_id=? AND reservation_id=?",
                        (env["workflow_contract"].workflow_id, "c" * 64)).fetchone()
                    bindings = json.loads(reservation["stage_bindings_json"])
                    if mutate_dispatch_binding == "candidate":
                        bindings[0]["candidate_ids"] = ["f" * 64]
                    elif mutate_dispatch_binding == "role":
                        connection.execute("UPDATE research_workflow_reservations SET role='claim_verification' "
                            "WHERE workspace_id='w' AND workflow_id=? AND reservation_id=?",
                            (env["workflow_contract"].workflow_id, "c" * 64))
                    if mutate_dispatch_binding == "candidate":
                        connection.execute("UPDATE research_workflow_reservations SET stage_bindings_json=? "
                            "WHERE workspace_id='w' AND workflow_id=? AND reservation_id=?",
                            (json.dumps(bindings, sort_keys=True, separators=(",", ":")),
                             env["workflow_contract"].workflow_id, "c" * 64))
            return await original_dispatch(*args, **kwargs)
        except Exception as exc:
            env["dispatch_exception"] = f"{type(exc).__name__}: {exc}"
            raise
    scheduler.dispatch = dispatch
    for persistence in (env["relationship_workflow"].persistence,
                        env["relationship_scheduler"]._persistence):
        original_checkpoint = persistence.checkpoint_dispatch_start
        def checkpoint(*args, _original=original_checkpoint, **kwargs):
            try:
                return _original(*args, **kwargs)
            except Exception as exc:
                env["dispatch_error"] = f"{type(exc).__name__}: {exc}"
                raise
        persistence.checkpoint_dispatch_start = checkpoint

    def bind(authorization, exact_plan):
        stage_bindings = []
        for batch in exact_plan.batches:
            stage_bindings.append(WorkflowStageBinding(
                stage_id=relationship_stage_id(batch.batch_index),
                request_identity=batch.request.request_identity,
                payload_identity=batch.payload.payload_identity,
                accounting_identity=accounting_identity(batch.accounting),
                reserved_tokens=batch.accounting.total_token_reservation,
                candidate_ids=tuple(item.candidate_id for item in batch.candidates)))
        bound = reserve_workflow_operation(env["persistence"], authorization,
            workflow_id=env["workflow_contract"].workflow_id,
            role="relationship_verification", reservation_id=reservation_id,
            stages=tuple(stage_bindings))
        if after_bind is not None:
            after_bind(reservation_id)
        return bound

    result = asyncio.run(env["relationship_workflow"].execute(plan,
        authorization_expires_at=500.0, authorization_transform=bind))
    if result.operation_id:
        reservation = next(item for item in env["persistence"].workflow_record(
            "w", env["workflow_contract"].workflow_id)["reservations"]
            if item["reservation_id"] == reservation_id)
        for item in result.candidate_results:
            if item.result_id:
                env["persistence"].associate_verified_workflow_result(workspace_id="w",
                    workflow_id=env["workflow_contract"].workflow_id,
                    reservation_id=reservation["reservation_id"], result_id=item.result_id,
                    role="relationship_verification", operation_id=result.operation_id)
    return result, reservation_id


def test_generation_idempotency_and_distinct_ownership(tmp_path):
    base, wf = _env(tmp_path)
    p = base["persistence"]
    _reserve(p, wf, "1", "grounded_generation", [_binding()])
    _reserve(p, wf, "1", "grounded_generation", [_binding()])
    with pytest.raises(ResearchPersistenceConflict, match="already owned or attempted"):
        _reserve(p, wf, "2", "grounded_generation", [_binding(suffix="4")])


def test_synthesis_relationship_reservations_are_candidate_scoped_and_transactional(tmp_path):
    env = _relationship_env(tmp_path)
    p, wf = env["persistence"], env["workflow_contract"]
    first, second = env["relationship_candidates"]
    first_binding = _relationship_stage_binding(env["relationship_plans"][0], first)
    second_binding = _relationship_stage_binding(env["relationship_plans"][1], second)
    peer = ResearchPersistence(p.repository)

    _reserve(p, wf, "1", "relationship_verification", [first_binding])
    before = p.workflow_record("w", wf.workflow_id)
    # Exact same reservation content remains idempotent.
    _reserve(p, wf, "1", "relationship_verification", [first_binding])
    assert p.workflow_record("w", wf.workflow_id) == before

    with pytest.raises(ResearchPersistenceConflict, match="relationship candidate already has protected ownership"):
        _reserve(peer, wf, "2", "relationship_verification", [first_binding])
    assert p.workflow_record("w", wf.workflow_id) == before

    # Independent candidates remain available, and a claim reservation does not
    # conflict with the same canonical ID in the relationship role.
    _reserve(p, wf, "3", "relationship_verification", [second_binding])
    _reserve(p, wf, "4", "claim_verification", [_binding(ids=(first.candidate_id,))])

    # A candidate appearing in only one side of a multi-candidate reservation
    # still conflicts, proving partial overlap is rejected.
    merged = dict(first_binding)
    merged["candidate_ids"] = [first.candidate_id, second.candidate_id]
    with pytest.raises(ResearchPersistenceConflict, match="relationship candidate already has protected ownership"):
        _reserve(p, wf, "5", "relationship_verification", [merged])


def test_synthesis_relationship_candidate_must_be_registered_to_same_workflow(tmp_path):
    env = _relationship_env(tmp_path)
    p, wf = env["persistence"], env["workflow_contract"]
    candidate = env["relationship_candidates"][0]
    binding = _relationship_stage_binding(env["relationship_plans"][0], candidate)
    binding["candidate_ids"] = ["f" * 64]
    with pytest.raises(PersistenceValidationError, match="not registered to this workflow"):
        _reserve(p, wf, "a", "relationship_verification", [binding])


def test_relationship_overlap_is_rejected_while_mocked_transport_is_in_flight(tmp_path):
    from dataclasses import replace
    from scholarlens.core.relationship_workflow import relationship_stage_id

    env = _relationship_env(tmp_path)
    candidate = env["relationship_candidates"][0]
    plan = env["relationship_plans"][0]
    scheduler = env["relationship_scheduler"]
    registration = scheduler._registrations[env["relationship_registration"].configuration_identity]
    original_dispatch = registration.dispatch
    entered = asyncio.Event()
    resume = asyncio.Event()

    async def paused_dispatch(*args, **kwargs):
        entered.set()
        await asyncio.wait_for(resume.wait(), timeout=5)
        return await original_dispatch(*args, **kwargs)

    scheduler._registrations[env["relationship_registration"].configuration_identity] = replace(
        registration, dispatch=paused_dispatch)
    before = env["persistence"].workflow_record("w", env["workflow_contract"].workflow_id)

    def bind(auth, exact_plan):
        stages = tuple(WorkflowStageBinding(stage_id=relationship_stage_id(batch.batch_index),
            request_identity=batch.request.request_identity, payload_identity=batch.payload.payload_identity,
            accounting_identity=accounting_identity(batch.accounting),
            reserved_tokens=batch.accounting.total_token_reservation,
            candidate_ids=tuple(item.candidate_id for item in batch.candidates)) for batch in exact_plan.batches)
        return reserve_workflow_operation(env["persistence"], auth,
            workflow_id=env["workflow_contract"].workflow_id, role="relationship_verification",
            reservation_id="d" * 64, stages=stages)

    async def scenario():
        task = asyncio.create_task(env["relationship_workflow"].execute(plan,
            authorization_expires_at=500.0, authorization_transform=bind))
        try:
            await asyncio.wait_for(entered.wait(), timeout=5)
            competing = _relationship_stage_binding(plan, candidate)
            with pytest.raises(ResearchPersistenceConflict,
                               match="relationship candidate already has protected ownership"):
                _reserve(ResearchPersistence(env["repo"]), env["workflow_contract"], "e",
                    "relationship_verification", [competing])
            during = env["persistence"].workflow_record("w", env["workflow_contract"].workflow_id)
            assert during["request_attempts"] == before["request_attempts"]
        finally:
            resume.set()
        return await asyncio.wait_for(task, timeout=10)

    result = asyncio.run(scenario())
    assert result.status == "completed"
    assert len(env["relationship_calls"]) == 1
    attempts = scheduler.attempts_for_operation(result.operation_id)
    assert len(attempts) == 1
    record = env["persistence"].workflow_record("w", env["workflow_contract"].workflow_id)
    relationship_reservations = [item for item in record["reservations"]
        if item["role"] == "relationship_verification"]
    assert len(relationship_reservations) == 1
    assert record["request_attempts"] == before["request_attempts"] + 1
    charged = sum(item.provider_reported_tokens if item.usage_reliable and
                  item.provider_reported_tokens is not None else item.estimated_reserved_tokens for item in attempts)
    assert record["tokens_consumed"] - before["tokens_consumed"] == charged
    for item in result.candidate_results:
        if item.result_id:
            env["persistence"].associate_verified_workflow_result(workspace_id="w",
                workflow_id=env["workflow_contract"].workflow_id,
                reservation_id=relationship_reservations[0]["reservation_id"], result_id=item.result_id,
                role="relationship_verification", operation_id=result.operation_id)
    assert env["persistence"].workflow_results("w", env["workflow_contract"].workflow_id,
        role="relationship_verification")


def test_synthesis_relationship_stage_requires_nonempty_candidate_membership(tmp_path):
    env = _relationship_env(tmp_path)
    p, wf = env["persistence"], env["workflow_contract"]
    binding = dict(_relationship_stage_binding(env["relationship_plans"][0],
        env["relationship_candidates"][0]))
    binding["candidate_ids"] = []
    with pytest.raises(PersistenceValidationError, match="requires candidate membership"):
        _reserve(p, wf, "b", "relationship_verification", [binding])


def test_safely_released_unattached_relationship_candidate_can_be_reserved_again(tmp_path):
    env = _relationship_env(tmp_path)
    p, wf = env["persistence"], env["workflow_contract"]
    candidate = env["relationship_candidates"][0]
    binding = _relationship_stage_binding(env["relationship_plans"][0], candidate)
    _reserve(p, wf, "1", "relationship_verification", [binding])
    before = p.workflow_record("w", wf.workflow_id)
    p.release_unattached_workflow_reservation("w", wf.workflow_id, "1" * 64)
    after = p.workflow_record("w", wf.workflow_id)
    assert after["tokens_reserved"] == before["tokens_reserved"] - binding["reserved_tokens"]
    assert after["requests_reserved"] == before["requests_reserved"] - 1
    _reserve(ResearchPersistence(env["repo"]), wf, "2", "relationship_verification", [binding])


def test_attached_terminal_zero_attempt_relationship_stage_releases_and_can_be_reserved_again(tmp_path):
    env = _relationship_env(tmp_path)
    p, wf = env["persistence"], env["workflow_contract"]
    candidate = env["relationship_candidates"][0]
    binding = _relationship_stage_binding(env["relationship_plans"][0], candidate)
    result, reservation_id = _execute_relationship(env, stop_before_dispatch=True)
    assert result.operation_id is not None
    assert not env["relationship_calls"]
    with p.database.connection() as connection:
        before = tuple(connection.execute("SELECT tokens_reserved,tokens_consumed,requests_reserved,request_attempts "
            "FROM research_workflows WHERE workspace_id='w' AND workflow_id=?", (wf.workflow_id,)).fetchone())
        assert connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=?",
            (result.operation_id,)).fetchone()["state"] == "skipped"
        assert connection.execute("SELECT COUNT(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?",
            (result.operation_id,)).fetchone()[0] == 0
    p.release_terminal_workflow_reservation("w", wf.workflow_id, reservation_id)
    with p.database.connection() as connection:
        after = tuple(connection.execute("SELECT tokens_reserved,tokens_consumed,requests_reserved,request_attempts "
            "FROM research_workflows WHERE workspace_id='w' AND workflow_id=?", (wf.workflow_id,)).fetchone())
    assert after[0] == before[0] - binding["reserved_tokens"]
    assert after[1] == before[1] and after[2] == before[2] - 1 and after[3] == before[3]
    _reserve(ResearchPersistence(env["repo"]), wf, "3", "relationship_verification", [binding])


def test_valid_synthesis_relationship_dispatch_uses_registered_contract_and_scheduler(tmp_path):
    env = _relationship_env(tmp_path)
    result, reservation_id = _execute_relationship(env)
    assert result.status == "completed", (env.get("dispatch_error"), env.get("dispatch_exception"), result.reason,
        tuple(item.reason for item in result.candidate_results))
    assert result.operation_id is not None
    assert len(env["relationship_calls"]) == 1
    authorization = env["persistence"].load_authorization("w",
        env["persistence"].load_operation_contract("w", result.operation_id).authorization_id)
    assert authorization.workflow_role == "relationship_verification"
    assert authorization.purpose.startswith("relationship_verification:v1:")
    reservation = next(item for item in env["persistence"].workflow_record(
        "w", env["workflow_contract"].workflow_id)["reservations"]
        if item["reservation_id"] == reservation_id)
    assert reservation["state"] == "attached"
    assert env["persistence"].workflow_results("w", env["workflow_contract"].workflow_id,
        role="relationship_verification")


def test_synthesis_relationship_attachment_rejects_preexisting_conflict_atomically(tmp_path):
    env = _relationship_env(tmp_path)
    p, wf = env["persistence"], env["workflow_contract"]
    with p.database.connection() as connection:
        before_auths = connection.execute("SELECT COUNT(*) FROM research_authorizations WHERE workspace_id='w'").fetchone()[0]
        before_ops = connection.execute("SELECT COUNT(*) FROM research_operations WHERE workspace_id='w'").fetchone()[0]

    attached_baseline = {}
    def inject(reservation_id):
        attached_baseline["record"] = p.workflow_record("w", wf.workflow_id)
        _insert_legacy_conflict(p, wf.workflow_id, reservation_id, "d" * 64)

    result, reservation_id = _execute_relationship(env, after_bind=inject)
    assert result.operation_id is None
    assert not env["relationship_calls"]
    with p.database.connection() as connection:
        after_auths = connection.execute("SELECT COUNT(*) FROM research_authorizations WHERE workspace_id='w'").fetchone()[0]
        after_ops = connection.execute("SELECT COUNT(*) FROM research_operations WHERE workspace_id='w'").fetchone()[0]
    after = p.workflow_record("w", wf.workflow_id)
    assert (after_auths, after_ops) == (before_auths, before_ops)
    # The deliberately injected conflicting reservation remains; all operation,
    # authorization, counter and state-version changes from attachment rolled back.
    baseline = attached_baseline["record"]
    for key in ("tokens_reserved", "tokens_consumed", "requests_reserved", "request_attempts", "state_version"):
        assert after[key] == baseline[key]
    assert next(item for item in after["reservations"] if item["reservation_id"] == reservation_id)["state"] == "reserved"


def test_synthesis_relationship_dispatch_rechecks_conflict_before_transport(tmp_path):
    env = _relationship_env(tmp_path)
    result, reservation_id = _execute_relationship(env, inject_dispatch_conflict=True)
    assert result.status == "execution_failed"
    assert not env["relationship_calls"]
    with env["persistence"].database.connection() as connection:
        attempts = connection.execute("SELECT COUNT(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?",
            (result.operation_id,)).fetchone()[0]
        stage = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=?",
            (result.operation_id,)).fetchone()
        reservation = connection.execute("SELECT state FROM research_workflow_reservations WHERE workspace_id='w' AND reservation_id=?",
            (reservation_id,)).fetchone()
    assert attempts == 0
    assert stage["state"] == "pending"
    assert reservation["state"] == "attached"


@pytest.mark.parametrize("mutation", ["candidate", "role"])
def test_synthesis_relationship_dispatch_rejects_malformed_durable_binding(tmp_path, mutation):
    env = _relationship_env(tmp_path)
    result, _reservation_id = _execute_relationship(env, mutate_dispatch_binding=mutation)
    assert result.status == "execution_failed"
    assert not env["relationship_calls"]
    with env["persistence"].database.connection() as connection:
        attempts = connection.execute("SELECT COUNT(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?",
            (result.operation_id,)).fetchone()[0]
    assert attempts == 0


@pytest.mark.parametrize("response_mode,expected_status", [
    ("unknown", "outcome_unknown"),
    ("invalid", "invalid_response"),
    ("valid", "completed"),
])
def test_attempted_relationship_candidate_remains_owned_across_outcomes(
        tmp_path, response_mode, expected_status):
    env = _relationship_env(tmp_path)
    env["relationship_mode"]["response"] = response_mode
    result, _reservation_id = _execute_relationship(env)
    assert result.status == expected_status
    assert len(env["relationship_calls"]) == 1
    candidate = env["relationship_candidates"][0]
    binding = _relationship_stage_binding(env["relationship_plans"][0], candidate)
    with pytest.raises(ResearchPersistenceConflict, match="relationship candidate already has protected ownership"):
        _reserve(ResearchPersistence(env["repo"]), env["workflow_contract"], "e",
            "relationship_verification", [binding])


def test_completed_relationship_response_recovers_without_redispatch_and_keeps_ownership(tmp_path):
    env = _relationship_env(tmp_path)
    p, wf = env["persistence"], env["workflow_contract"]
    child_persistence = env["relationship_workflow"].persistence
    original_save = child_persistence.save_result_bundles
    first = {"fail": True}
    def fail_once(*args, **kwargs):
        if first["fail"]:
            first["fail"] = False
            raise RuntimeError("simulated application-result persistence interruption")
        return original_save(*args, **kwargs)
    child_persistence.save_result_bundles = fail_once
    result, reservation_id = _execute_relationship(env)
    assert result.status == "awaiting_persistence"
    assert len(env["relationship_calls"]) == 1
    candidate = env["relationship_candidates"][0]
    binding = _relationship_stage_binding(env["relationship_plans"][0], candidate)
    with pytest.raises(ResearchPersistenceConflict, match="relationship candidate already has protected ownership"):
        _reserve(ResearchPersistence(env["repo"]), wf, "f", "relationship_verification", [binding])

    recovered = asyncio.run(env["relationship_workflow"].recover_operation("w", result.operation_id,
        continue_pending=False))
    assert recovered.status == "completed"
    assert len(env["relationship_calls"]) == 1
    for item in recovered.candidate_results:
        if item.result_id:
            p.associate_verified_workflow_result(workspace_id="w", workflow_id=wf.workflow_id,
                reservation_id=reservation_id, result_id=item.result_id,
                role="relationship_verification", operation_id=result.operation_id)
    assert p.workflow_results("w", wf.workflow_id, role="relationship_verification")


def test_attempted_invalid_generation_diagnostic_cannot_be_replayed(tmp_path):
    base = _build_synthesis_env(tmp_path, malformed_response=True, bind_new_workflow=True,
        with_relationships=False)
    wf = base["workflow_contract"]
    assert base["executed"].status != "synthesized"
    with base["persistence"].database.transaction() as connection:
        connection.execute("UPDATE research_workflow_reservations SET state='released' WHERE workspace_id=? AND workflow_id=? AND reservation_id=?",
            ("w", wf.workflow_id, base["reservation_id"]))
    with pytest.raises(ResearchPersistenceConflict, match="already owned or attempted"):
        _reserve(base["persistence"], wf, "e", "grounded_generation", [_binding(suffix="4")])


def test_partial_attempt_protects_only_attempted_candidate_stage(tmp_path):
    base = _build_synthesis_env(tmp_path, bind_new_workflow=True, with_relationships=False)
    p, wf = base["persistence"], base["workflow_contract"]
    attempted_candidate, released_candidate = "a" * 64, "b" * 64
    with p.database.transaction() as connection:
        reservation = connection.execute(
            "SELECT reservation_id,operation_id,stage_bindings_json FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=?",
            ("w", wf.workflow_id)).fetchone()
        original = json.loads(reservation["stage_bindings_json"])
        assert len(original) == 1
        attempted_stage = original[0]["stage_id"]
        original[0]["candidate_ids"] = [attempted_candidate]
        unused = _binding("released_stage", ids=(released_candidate,), suffix="4")
        original.append(unused)
        source_stage = connection.execute(
            "SELECT stage_identity,configuration_identity,capability_profile_identity,accounting_policy_identity,stage_json,created_at_utc FROM research_stages WHERE workspace_id=? AND operation_id=? AND stage_id=?",
            ("w", reservation["operation_id"], attempted_stage)).fetchone()
        connection.execute(
            "INSERT INTO research_stages(workspace_id,operation_id,stage_id,stage_identity,contract_version,configuration_identity,capability_profile_identity,accounting_policy_identity,stage_json,created_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("w", reservation["operation_id"], "released_stage", "9" * 64, "research-stage-v1",
             source_stage["configuration_identity"], source_stage["capability_profile_identity"],
             source_stage["accounting_policy_identity"], source_stage["stage_json"], source_stage["created_at_utc"]))
        connection.execute(
            "INSERT INTO research_stage_state(workspace_id,operation_id,stage_id,state,state_version,updated_at_utc) VALUES (?,?,?,'skipped',1,?)",
            ("w", reservation["operation_id"], "released_stage", source_stage["created_at_utc"]))
        connection.execute("DELETE FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? AND reservation_id=?",
            ("w", wf.workflow_id, reservation["reservation_id"]))
        connection.execute(
            "UPDATE research_workflow_reservations SET role='claim_verification',purpose='claim_verification:v1:synthetic',stage_bindings_json=?,state='completed' WHERE workspace_id=? AND reservation_id=?",
            (json.dumps(original, separators=(",", ":")), "w", reservation["reservation_id"]))
    _reserve(p, wf, "1", "claim_verification", [_binding(ids=(released_candidate,))])
    with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
        _reserve(p, wf, "2", "claim_verification", [_binding(ids=(attempted_candidate,))])


def test_claim_overlap_independence_and_reordering(tmp_path):
    base, wf = _env(tmp_path)
    p = base["persistence"]
    a, b = "a" * 64, "b" * 64
    _reserve(p, wf, "1", "claim_verification", [_binding(ids=(a, b))])
    _reserve(p, wf, "2", "claim_verification", [_binding(ids=("c" * 64,))])
    with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
        _reserve(p, wf, "3", "claim_verification", [_binding(ids=(b, a))])


def test_safely_released_unattached_work_can_be_reserved_again(tmp_path):
    base, wf = _env(tmp_path)
    p = base["persistence"]
    _reserve(p, wf, "1", "claim_verification", [_binding(ids=("a" * 64,))])
    p.release_unattached_workflow_reservation("w", wf.workflow_id, "1" * 64)
    released = p.workflow_record("w", wf.workflow_id)
    with pytest.raises(PersistenceValidationError, match="only an unattached"):
        p.release_unattached_workflow_reservation("w", wf.workflow_id, "1" * 64)
    assert p.workflow_record("w", wf.workflow_id) == released
    _reserve(p, wf, "2", "claim_verification", [_binding(ids=("a" * 64,))])


def test_unattached_release_counter_mismatch_rolls_back_and_keeps_ownership(tmp_path):
    base, wf = _env(tmp_path)
    p = base["persistence"]
    candidate_id = "a" * 64
    _reserve(p, wf, "1", "claim_verification", [_binding(ids=(candidate_id,))])
    with p.database.transaction() as connection:
        connection.execute("UPDATE research_workflows SET tokens_reserved=0,requests_reserved=0 WHERE workspace_id='w' AND workflow_id=?",
            (wf.workflow_id,))
    before = p.workflow_record("w", wf.workflow_id)
    with pytest.raises(PersistenceValidationError, match="accounting does not permit unattached release"):
        p.release_unattached_workflow_reservation("w", wf.workflow_id, "1" * 64)
    assert p.workflow_record("w", wf.workflow_id) == before
    with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
        _reserve(p, wf, "2", "claim_verification", [_binding(ids=(candidate_id,))])


def test_released_reservation_with_consumed_accounting_fails_closed(tmp_path):
    base, wf = _env(tmp_path)
    p = base["persistence"]
    _reserve(p, wf, "1", "claim_verification", [_binding(ids=("a" * 64,))])
    p.release_unattached_workflow_reservation("w", wf.workflow_id, "1" * 64)
    with p.database.transaction() as connection:
        connection.execute("UPDATE research_workflow_reservations SET tokens_charged=1 WHERE workspace_id=? AND reservation_id=?",
            ("w", "1" * 64))
    with pytest.raises(PersistenceValidationError, match="insufficient to establish safe release"):
        _reserve(p, wf, "2", "claim_verification", [_binding(ids=("a" * 64,))])


def test_historical_parent_blocks_generation_and_workflows_are_independent(tmp_path):
    base, wf = _env(tmp_path)
    p = base["persistence"]
    historical = _start_existing_synthesis_workflow(base)
    with pytest.raises(ResearchPersistenceConflict, match="already has a grounded parent"):
        _reserve(p, historical, "1", "grounded_generation", [_binding()])
    independent = _synthesis_contract("w", wf.paper_ids, {
        "kind": "new_research_synthesis", "paper_ids": list(wf.paper_ids),
        "aspect_ids": ["evaluation_results"], "topic": "another", "input_identity": "c" * 64,
        "plan_identity": "d" * 64,
    })
    create_verified_workflow(p, independent)
    _reserve(p, independent, "2", "grounded_generation", [_binding()])


def test_rejected_reservation_rolls_back_budget_and_inventory(tmp_path):
    base, wf = _env(tmp_path)
    p = base["persistence"]
    _reserve(p, wf, "1", "claim_verification", [_binding(ids=("a" * 64,))])
    before = p.workflow_record("w", wf.workflow_id)
    with pytest.raises(ResearchPersistenceConflict):
        _reserve(p, wf, "2", "claim_verification", [_binding(ids=("a" * 64,))])
    after = p.workflow_record("w", wf.workflow_id)
    assert before == after


def test_separate_persistence_instances_serialize_overlapping_reservations(tmp_path):
    base, wf = _env(tmp_path)
    repository = base["persistence"].repository
    peer = ResearchPersistence(LocalRepository(SQLiteDatabase(repository.database.path),
        AssetStore(repository.assets.root)))
    barrier = threading.Barrier(2)
    def attempt(target, key):
        barrier.wait()
        try:
            _reserve(target, wf, key, "claim_verification", [_binding(ids=("a" * 64,))])
            return "reserved"
        except ResearchPersistenceConflict:
            return "conflict"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = tuple(pool.map(lambda args: attempt(*args), ((base["persistence"], "1"), (peer, "2"))))
    assert sorted(results) == ["conflict", "reserved"]


def test_concurrent_nonoverlap_preserves_cumulative_budget_ceiling(tmp_path):
    base, wf = _env(tmp_path, token_ceiling=100, request_ceiling=1)
    repository = base["persistence"].repository
    peer = ResearchPersistence(LocalRepository(SQLiteDatabase(repository.database.path),
        AssetStore(repository.assets.root)))
    barrier = threading.Barrier(2)
    def attempt(target, key, candidate):
        barrier.wait()
        try:
            _reserve(target, wf, key, "claim_verification", [_binding(ids=(candidate,), token=80)])
            return "reserved"
        except PersistenceValidationError:
            return "budget_rejected"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = tuple(pool.map(lambda args: attempt(*args), ((base["persistence"], "1", "a" * 64),
            (peer, "2", "b" * 64))))
    assert sorted(results) == ["budget_rejected", "reserved"]


def _insert_legacy_conflict(persistence, workflow_id, reservation_id, conflicting_id):
    with persistence.database.connection() as connection:
        row = connection.execute("SELECT * FROM research_workflow_reservations WHERE workflow_id=? AND reservation_id=?",
            (workflow_id, reservation_id)).fetchone()
    with persistence.database.transaction() as connection:
        connection.execute(
            "INSERT INTO research_workflow_reservations(workspace_id,workflow_id,reservation_id,role,association_kind,operation_id,purpose,paper_ids_json,stage_bindings_json,reserved_tokens,reserved_requests,state,created_at_utc,updated_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (row["workspace_id"], workflow_id, conflicting_id, row["role"], "new_execution", None,
             row["purpose"], row["paper_ids_json"], row["stage_bindings_json"], 0, 0, "reserved",
             row["created_at_utc"], row["updated_at_utc"]))


def test_synthesis_authorization_attachment_succeeds_for_unique_reservation(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    initial_calls = len(base["calls"])
    result, reservation_id = _execute_new_synthesis(base, wf)
    assert result.status == "synthesized"
    assert len(base["calls"]) == initial_calls + 1, base.get("authorization_error")
    with base["persistence"].database.connection() as connection:
        reservation = connection.execute("SELECT operation_id,state FROM research_workflow_reservations WHERE workflow_id=? AND reservation_id=?",
            (wf.workflow_id, reservation_id)).fetchone()
    assert reservation["operation_id"] == result.operation_id
    assert reservation["state"] in {"attached", "completed"}


def test_synthesis_attachment_rejects_operation_authorization_mismatch(tmp_path):
    from scholarlens.storage.research import ResearchOperationContract
    base = _build_synthesis_env(tmp_path, bind_new_workflow=True, with_relationships=False)
    p, wf = base["persistence"], base["workflow_contract"]
    with p.database.connection() as connection:
        reservation = connection.execute("SELECT operation_id FROM research_workflow_reservations WHERE workflow_id=? AND reservation_id=?",
            (wf.workflow_id, base["reservation_id"])).fetchone()
    operation = p.load_operation_contract("w", reservation["operation_id"])
    authorization = p.load_authorization("w", operation.authorization_id)
    mismatch = ResearchOperationContract.build(workspace_id="w", operation_id=operation.operation_id,
        authorization_id="different-authorization", manifest_id=operation.manifest_id,
        created_at_utc=operation.created_at_utc)
    with pytest.raises(PersistenceValidationError, match="differs from its durable authorization"):
        with p.database.transaction() as connection:
            p._attach_workflow_authorization(connection, authorization, mismatch)


@pytest.mark.parametrize("mutation", ["role", "stage", "workflow"])
def test_synthesis_attachment_rejects_stale_or_malformed_bindings_atomically(tmp_path, mutation):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    with base["persistence"].database.connection() as connection:
        baseline_auths = connection.execute("SELECT count(*) FROM research_authorizations WHERE workspace_id='w'").fetchone()[0]
        baseline_ops = connection.execute("SELECT count(*) FROM research_operations WHERE workspace_id='w'").fetchone()[0]
    snapshot = {}
    def mutate(reservation_id):
        with base["persistence"].database.transaction() as connection:
            if mutation == "role":
                connection.execute("UPDATE research_workflow_reservations SET role='claim_verification' WHERE workflow_id=? AND reservation_id=?",
                    (wf.workflow_id, reservation_id))
            elif mutation == "stage":
                current = connection.execute("SELECT stage_bindings_json FROM research_workflow_reservations WHERE workflow_id=? AND reservation_id=?",
                    (wf.workflow_id, reservation_id)).fetchone()
                bindings = json.loads(current["stage_bindings_json"])
                bindings[0]["request_identity"] = "f" * 64
                connection.execute("UPDATE research_workflow_reservations SET stage_bindings_json=? WHERE workflow_id=? AND reservation_id=?",
                    (json.dumps(bindings, sort_keys=True, separators=(",", ":")), wf.workflow_id, reservation_id))
            else:
                connection.execute("UPDATE research_workflows SET workflow_type='verified_qa' WHERE workflow_id=?",
                    (wf.workflow_id,))
            snapshot["workflow"] = tuple(connection.execute("SELECT tokens_reserved,requests_reserved,state_version FROM research_workflows WHERE workflow_id=?",
                (wf.workflow_id,)).fetchone())
    result, reservation_id = _execute_new_synthesis(base, wf, after_reservation=mutate)
    assert result.status == "cancelled"
    assert "authorization failed" in result.reason
    assert base["authorization_error"]
    with base["persistence"].database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_authorizations WHERE workspace_id='w'").fetchone()[0] == baseline_auths
        assert connection.execute("SELECT count(*) FROM research_operations WHERE workspace_id='w'").fetchone()[0] == baseline_ops
        reservation = connection.execute("SELECT operation_id,state FROM research_workflow_reservations WHERE workflow_id=? AND reservation_id=?",
            (wf.workflow_id, reservation_id)).fetchone()
        workflow = connection.execute("SELECT tokens_reserved,requests_reserved,state_version FROM research_workflows WHERE workflow_id=?",
            (wf.workflow_id,)).fetchone()
    assert (reservation["operation_id"], reservation["state"]) == (None, "reserved")
    assert (workflow["tokens_reserved"], workflow["requests_reserved"]) == (base["plan"].preparation.accounting.total_token_reservation, 1)
    assert tuple(workflow) == snapshot["workflow"]


def test_synthesis_attachment_detects_preexisting_legacy_conflict_and_rolls_back(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    with base["persistence"].database.connection() as connection:
        baseline_auths = connection.execute("SELECT count(*) FROM research_authorizations WHERE workspace_id='w'").fetchone()[0]
        baseline_ops = connection.execute("SELECT count(*) FROM research_operations WHERE workspace_id='w'").fetchone()[0]
    snapshot = {}
    def inject(reservation_id):
        _insert_legacy_conflict(base["persistence"], wf.workflow_id, reservation_id, "e" * 64)
        with base["persistence"].database.connection() as connection:
            snapshot["workflow"] = tuple(connection.execute("SELECT tokens_reserved,requests_reserved,state_version FROM research_workflows WHERE workflow_id=?",
                (wf.workflow_id,)).fetchone())
    initial_calls = len(base["calls"])
    result, reservation_id = _execute_new_synthesis(base, wf, after_reservation=inject)
    assert result.status == "cancelled"
    assert "authorization failed" in result.reason
    assert base["authorization_error"]
    assert len(base["calls"]) == initial_calls
    with base["persistence"].database.connection() as connection:
        ops = connection.execute("SELECT count(*) FROM research_operations WHERE workspace_id='w'").fetchone()[0]
        auths = connection.execute("SELECT count(*) FROM research_authorizations WHERE workspace_id='w'").fetchone()[0]
        rows = connection.execute("SELECT operation_id,state FROM research_workflow_reservations WHERE workflow_id=? AND reservation_id IN (?,?) ORDER BY reservation_id",
            (wf.workflow_id, reservation_id, "e" * 64)).fetchall()
        counters = connection.execute("SELECT tokens_reserved,requests_reserved,state_version FROM research_workflows WHERE workflow_id=?",
            (wf.workflow_id,)).fetchone()
    assert (ops, auths) == (baseline_ops, baseline_auths)
    assert [(row["operation_id"], row["state"]) for row in rows] == [(None, "reserved"), (None, "reserved")]
    assert (counters["tokens_reserved"], counters["requests_reserved"]) == (
        base["plan"].preparation.accounting.total_token_reservation, 1)
    assert tuple(counters) == snapshot["workflow"]


def test_synthesis_claim_dispatch_revalidates_legacy_conflict_before_attempt_or_transport(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    calls = []
    candidate_id = "a" * 64
    scheduler, operation_id, _client_obj = _schedule_synthesis_claim(base, wf, "1" * 64,
        (candidate_id,), lambda request: calls.append(request) or _ok(request))
    _insert_legacy_conflict(base["persistence"], wf.workflow_id, "1" * 64, "e" * 64)
    p = base["persistence"]
    with p.database.connection() as connection:
        op_before = tuple(connection.execute("SELECT state,request_attempts,reserved_tokens,state_version FROM research_operation_state WHERE workspace_id=? AND operation_id=?",
            ("w", operation_id)).fetchone())
        stage_before = tuple(connection.execute("SELECT state,state_version FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id='generate'",
            ("w", operation_id)).fetchone())
        workflow_before = tuple(connection.execute("SELECT tokens_reserved,tokens_consumed,requests_reserved,request_attempts,state_version FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
            ("w", wf.workflow_id)).fetchone())
        attempts_before = connection.execute("SELECT count(*) FROM research_attempts WHERE workspace_id=? AND operation_id=?",
            ("w", operation_id)).fetchone()[0]
    with pytest.raises(GroqGenerationError):
        asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
            manifest=base["prep"].manifest, request=base["prep"].inference_request))
    assert calls == []
    with p.database.connection() as connection:
        op_after = tuple(connection.execute("SELECT state,request_attempts,reserved_tokens,state_version FROM research_operation_state WHERE workspace_id=? AND operation_id=?",
            ("w", operation_id)).fetchone())
        stage_after = tuple(connection.execute("SELECT state,state_version FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id='generate'",
            ("w", operation_id)).fetchone())
        workflow_after = tuple(connection.execute("SELECT tokens_reserved,tokens_consumed,requests_reserved,request_attempts,state_version FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
            ("w", wf.workflow_id)).fetchone())
        attempts_after = connection.execute("SELECT count(*) FROM research_attempts WHERE workspace_id=? AND operation_id=?",
            ("w", operation_id)).fetchone()[0]
        workflow_attempts_after = connection.execute("SELECT count(*) FROM research_workflow_attempts WHERE workspace_id=? AND workflow_id=?",
            ("w", wf.workflow_id)).fetchone()[0]
    assert (op_after, stage_after, workflow_after, attempts_after) == (
        op_before, stage_before, workflow_before, attempts_before)
    assert workflow_attempts_after == 0
    scheduler.release_executor()


def test_synthesis_dispatch_rejects_malformed_candidate_membership_without_attempt(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    calls = []
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "5" * 64,
        ("a" * 64,), lambda request: calls.append(request) or _ok(request))
    p = base["persistence"]
    with p.database.transaction() as connection:
        row = connection.execute("SELECT stage_bindings_json FROM research_workflow_reservations WHERE workflow_id=? AND reservation_id=?",
            (wf.workflow_id, "5" * 64)).fetchone()
        bindings = json.loads(row["stage_bindings_json"])
        bindings[0]["candidate_ids"] = ["not-a-candidate-id"]
        connection.execute("UPDATE research_workflow_reservations SET stage_bindings_json=? WHERE workflow_id=? AND reservation_id=?",
            (json.dumps(bindings, sort_keys=True, separators=(",", ":")), wf.workflow_id, "5" * 64))
    try:
        with pytest.raises(GroqGenerationError):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
                manifest=base["prep"].manifest, request=base["prep"].inference_request))
        assert calls == []
        with p.database.connection() as connection:
            assert connection.execute("SELECT count(*) FROM research_attempts WHERE operation_id=?",
                (operation_id,)).fetchone()[0] == 0
    finally:
        scheduler.release_executor()


def test_synthesis_claim_dispatch_allows_independent_stages_then_blocks_same_stage_replay(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    calls = []
    scheduler, operation_id, _client_obj = _schedule_synthesis_claim(base, wf, "2" * 64,
        ("a" * 64,), lambda request: calls.append(request) or _ok(request),
        extra_stages=(("stage2", ("b" * 64,)),))
    try:
        first = asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
            manifest=base["prep"].manifest, request=base["prep"].inference_request))
        second = asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="stage2",
            manifest=base["prep"].manifest, request=base["prep"].inference_request))
        replay = asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
            manifest=base["prep"].manifest, request=base["prep"].inference_request))
        assert first.request_identity == second.request_identity == replay.request_identity
        assert len(calls) == 2
        with base["persistence"].database.connection() as connection:
            rows = connection.execute("SELECT stage_id,outcome FROM research_workflow_attempts WHERE workspace_id='w' AND workflow_id=? ORDER BY stage_id",
                (wf.workflow_id,)).fetchall()
        assert [(row["stage_id"], row["outcome"]) for row in rows] == [
            ("generate", "succeeded"), ("stage2", "succeeded")]
    finally:
        scheduler.release_executor()


def test_synthesis_generation_dispatch_rejects_new_legacy_conflict_atomically(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    baseline_calls = len(base["calls"])
    def inject(reservation_id):
        _insert_legacy_conflict(base["persistence"], wf.workflow_id, reservation_id, "f" * 64)
    result, reservation_id = _execute_new_synthesis(base, wf, after_prepared=inject)
    assert result.status == "execution_failed"
    assert len(base["calls"]) == baseline_calls
    with base["persistence"].database.connection() as connection:
        reservation = connection.execute("SELECT operation_id,state FROM research_workflow_reservations WHERE workflow_id=? AND reservation_id=?",
            (wf.workflow_id, reservation_id)).fetchone()
        assert connection.execute("SELECT count(*) FROM research_workflow_attempts WHERE workflow_id=?",
            (wf.workflow_id,)).fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM research_attempts WHERE operation_id=?",
            (result.operation_id,)).fetchone()[0] == 0
        operation_state = connection.execute("SELECT state,request_attempts,reserved_tokens FROM research_operation_state WHERE operation_id=?",
            (result.operation_id,)).fetchone()
        stage_state = connection.execute("SELECT state,state_version FROM research_stage_state WHERE operation_id=? AND stage_id='grounded_synthesis'",
            (result.operation_id,)).fetchone()
    assert reservation["operation_id"] == result.operation_id
    assert operation_state["state"] == "authorized" and operation_state["request_attempts"] == 0
    assert stage_state["state"] == "pending" and stage_state["state_version"] == 1


@pytest.mark.parametrize("outcome", ["completed", "unknown"])
def test_attempted_claim_work_blocks_distinct_reservation_dispatch(tmp_path, outcome):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    first_calls = []
    response = (lambda request: first_calls.append(request) or _ok(request)) if outcome == "completed" else (
        lambda request: first_calls.append(request) or __import__("httpx").Response(503, json={"error": "unknown"}))
    first, first_operation, _ = _schedule_synthesis_claim(base, wf, "3" * 64,
        ("a" * 64,), response)
    try:
        if outcome == "unknown":
            with pytest.raises(GroqGenerationError):
                asyncio.run(first.dispatch(operation_id=first_operation, stage="generate",
                    manifest=base["prep"].manifest, request=base["prep"].inference_request))
        else:
            asyncio.run(first.dispatch(operation_id=first_operation, stage="generate",
                manifest=base["prep"].manifest, request=base["prep"].inference_request))
    finally:
        first.release_executor()
    second_calls = []
    second, second_operation, _ = _schedule_synthesis_claim(base, wf, "4" * 64,
        ("b" * 64,), lambda request: second_calls.append(request) or _ok(request))
    try:
        p = base["persistence"]
        with p.database.transaction() as connection:
            prior = connection.execute("SELECT stage_bindings_json FROM research_workflow_reservations WHERE workflow_id=? AND reservation_id=?",
                (wf.workflow_id, "3" * 64)).fetchone()
            bindings = json.loads(prior["stage_bindings_json"])
            bindings[0]["candidate_ids"] = ["b" * 64]
            connection.execute("UPDATE research_workflow_reservations SET stage_bindings_json=? WHERE workflow_id=? AND reservation_id=?",
                (json.dumps(bindings, sort_keys=True, separators=(",", ":")), wf.workflow_id, "3" * 64))
        with p.database.connection() as connection:
            before_rejected_dispatch = tuple(connection.execute(
                "SELECT tokens_reserved,tokens_consumed,requests_reserved,request_attempts,state_version FROM research_workflows WHERE workspace_id='w' AND workflow_id=?",
                (wf.workflow_id,)).fetchone())
        if outcome == "unknown":
            assert before_rejected_dispatch[1] > 0 and before_rejected_dispatch[3] == 1
        with pytest.raises(GroqGenerationError):
            asyncio.run(second.dispatch(operation_id=second_operation, stage="generate",
                manifest=base["prep"].manifest, request=base["prep"].inference_request))
        assert len(first_calls) == 1 and second_calls == []
        with p.database.connection() as connection:
            count = connection.execute("SELECT count(*) FROM research_workflow_attempts WHERE workflow_id=? AND reservation_id=?",
                (wf.workflow_id, "4" * 64)).fetchone()[0]
            after_rejected_dispatch = tuple(connection.execute(
                "SELECT tokens_reserved,tokens_consumed,requests_reserved,request_attempts,state_version FROM research_workflows WHERE workspace_id='w' AND workflow_id=?",
                (wf.workflow_id,)).fetchone())
        assert count == 0
        assert after_rejected_dispatch == before_rejected_dispatch
    finally:
        second.release_executor()


def _mark_authorized_claim_terminal_without_dispatch(persistence, operation_id, *, stages):
    """Represent durable cancellation cleanup after an operation never dispatched."""
    with persistence.database.transaction() as connection:
        connection.execute("UPDATE research_operation_state SET state='cancelled',state_version=state_version+1 WHERE workspace_id='w' AND operation_id=?",
            (operation_id,))
        for stage_id in stages:
            connection.execute("UPDATE research_stage_state SET state='skipped',state_version=state_version+1 WHERE workspace_id='w' AND operation_id=? AND stage_id=?",
                (operation_id, stage_id))


def test_attached_terminal_zero_attempt_release_allows_fresh_reservation(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p, candidate_id = base["persistence"], "a" * 64
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "6" * 64,
        (candidate_id,), lambda request: _ok(request))
    try:
        _mark_authorized_claim_terminal_without_dispatch(p, operation_id, stages=("generate",))
        before = p.workflow_record("w", wf.workflow_id)
        p.release_terminal_workflow_reservation("w", wf.workflow_id, "6" * 64)
        after = p.workflow_record("w", wf.workflow_id)
        reservation = next(item for item in after["reservations"] if item["reservation_id"] == "6" * 64)
        assert reservation["state"] == "completed"
        assert after["tokens_reserved"] == before["tokens_reserved"] - reservation["reserved_tokens"]
        assert after["requests_reserved"] == before["requests_reserved"] - reservation["reserved_requests"]
        with pytest.raises(PersistenceValidationError, match="not attached"):
            p.release_terminal_workflow_reservation("w", wf.workflow_id, "6" * 64)
        assert p.workflow_record("w", wf.workflow_id) == after
        _reserve(p, wf, "7", "claim_verification", [_binding(ids=(candidate_id,))])
    finally:
        scheduler.release_executor()


def test_active_attached_zero_attempt_ownership_cannot_be_released_early(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p, candidate_id = base["persistence"], "a" * 64
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "5" * 64,
        (candidate_id,), lambda request: _ok(request))
    try:
        before = p.workflow_record("w", wf.workflow_id)
        with pytest.raises(PersistenceValidationError, match="does not prove terminal reservation release"):
            p.release_terminal_workflow_reservation("w", wf.workflow_id, "5" * 64)
        with pytest.raises(PersistenceValidationError, match="only an unattached"):
            p.release_unattached_workflow_reservation("w", wf.workflow_id, "5" * 64)
        assert p.workflow_record("w", wf.workflow_id) == before
        with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
            _reserve(p, wf, "6", "claim_verification", [_binding(ids=(candidate_id,))])
    finally:
        scheduler.release_executor()


def test_actual_scheduler_cancel_terminalizes_zero_attempt_stage_and_releases_once(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p, candidate_id = base["persistence"], "a" * 64
    calls = []
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "f" * 64,
        (candidate_id,), lambda request: calls.append(request) or _ok(request))
    try:
        scheduler.cancel(operation_id)
        with p.database.connection() as connection:
            after_cancel = tuple(connection.execute("SELECT state,state_version FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone())
            stage_after_cancel = tuple(connection.execute("SELECT state,state_version FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone())
        with pytest.raises(PersistenceValidationError, match="lost its guarded state transition"):
            scheduler.cancel(operation_id)
        with p.database.connection() as connection:
            operation_state = connection.execute("SELECT state FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()["state"]
            assert tuple(connection.execute("SELECT state,state_version FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()) == after_cancel
            assert tuple(connection.execute("SELECT state,state_version FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()) == stage_after_cancel
            stage_state = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()["state"]
            attempts = connection.execute("SELECT count(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()[0]
        assert operation_state == "cancelled" and stage_state == "skipped" and attempts == 0
        assert calls == []
        with pytest.raises(PermissionError, match="operation is cancelled"):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
                manifest=base["prep"].manifest, request=base["prep"].inference_request))
        assert calls == []
        before_release = p.workflow_record("w", wf.workflow_id)
        reservation = next(item for item in before_release["reservations"] if item["reservation_id"] == "f" * 64)
        p.release_terminal_workflow_reservation("w", wf.workflow_id, "f" * 64)
        after_release = p.workflow_record("w", wf.workflow_id)
        assert after_release["tokens_reserved"] == before_release["tokens_reserved"] - reservation["reserved_tokens"]
        assert after_release["requests_reserved"] == before_release["requests_reserved"] - reservation["reserved_requests"]
        assert after_release["tokens_consumed"] == before_release["tokens_consumed"]
        assert after_release["request_attempts"] == before_release["request_attempts"]
        with pytest.raises(PersistenceValidationError, match="not attached"):
            p.release_terminal_workflow_reservation("w", wf.workflow_id, "f" * 64)
        assert p.workflow_record("w", wf.workflow_id) == after_release
        _reserve(p, wf, "e", "claim_verification", [_binding(ids=(candidate_id,))])
        with p.database.connection() as connection:
            fresh = connection.execute("SELECT operation_id,state FROM research_workflow_reservations WHERE workspace_id='w' AND workflow_id=? AND reservation_id=?",
                (wf.workflow_id, "e" * 64)).fetchone()
        assert (fresh["operation_id"], fresh["state"]) == (None, "reserved")
        assert calls == []
    finally:
        scheduler.release_executor()


@pytest.mark.parametrize("terminal_action", ["revoke", "expire_refresh", "expire_recovery"])
def test_revocation_and_expiry_terminalize_unattempted_stages_for_release(tmp_path, terminal_action):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    calls = []
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "7" * 64,
        ("a" * 64,), lambda request: calls.append(request) or _ok(request))
    try:
        if terminal_action == "revoke":
            scheduler.revoke(operation_id)
            expected_state = "revoked"
        elif terminal_action == "expire_refresh":
            scheduler._clock = lambda: 100_001.0
            assert scheduler.operation_state(operation_id).state == "expired"
            expected_state = "expired"
        else:
            scheduler.release_executor()
            scheduler._clock = lambda: 100_001.0
            assert operation_id in scheduler.recover_operations("w")
            expected_state = "expired"
        with p.database.connection() as connection:
            operation_state = connection.execute("SELECT state FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()["state"]
            stage_state = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()["state"]
        assert (operation_state, stage_state) == (expected_state, "skipped")
        assert calls == []
        p.release_terminal_workflow_reservation("w", wf.workflow_id, "7" * 64)
        assert p.workflow_record("w", wf.workflow_id)["tokens_reserved"] == 0
        assert p.workflow_record("w", wf.workflow_id)["requests_reserved"] == 0
    finally:
        scheduler.release_executor()


def test_recovery_does_not_repair_historical_cancelled_pending_stage(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "8" * 64,
        ("a" * 64,), lambda request: pytest.fail("historical recovery must not dispatch"))
    with p.database.transaction() as connection:
        connection.execute("UPDATE research_operation_state SET state='cancelled' WHERE workspace_id='w' AND operation_id=?",
            (operation_id,))
    scheduler.release_executor()
    try:
        assert operation_id in scheduler.recover_operations("w")
        with p.database.connection() as connection:
            stage_state = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()["state"]
        assert stage_state == "pending"
        with pytest.raises(PersistenceValidationError, match="do not prove that unused reservation is releasable"):
            p.release_terminal_workflow_reservation("w", wf.workflow_id, "8" * 64)
    finally:
        scheduler.release_executor()


def test_terminal_release_counter_mismatch_rolls_back_and_keeps_ownership(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p, candidate_id = base["persistence"], "a" * 64
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "8" * 64,
        (candidate_id,), lambda request: _ok(request))
    try:
        _mark_authorized_claim_terminal_without_dispatch(p, operation_id, stages=("generate",))
        with p.database.transaction() as connection:
            connection.execute("UPDATE research_workflows SET tokens_reserved=0,requests_reserved=0 WHERE workspace_id='w' AND workflow_id=?",
                (wf.workflow_id,))
        before = p.workflow_record("w", wf.workflow_id)
        with pytest.raises(PersistenceValidationError, match="reservation accounting"):
            p.release_terminal_workflow_reservation("w", wf.workflow_id, "8" * 64)
        after = p.workflow_record("w", wf.workflow_id)
        assert after == before
        with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
            _reserve(p, wf, "9", "claim_verification", [_binding(ids=(candidate_id,))])
    finally:
        scheduler.release_executor()


def test_terminal_release_rejects_incomplete_stage_inventory_atomically(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    first_id, missing_id = "a" * 64, "b" * 64
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "9" * 64,
        (first_id,), lambda request: _ok(request), extra_stages=(("stage2", (missing_id,)),))
    try:
        _mark_authorized_claim_terminal_without_dispatch(p, operation_id, stages=("generate", "stage2"))
        with p.database.transaction() as connection:
            connection.execute("DELETE FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='stage2'",
                (operation_id,))
        before = p.workflow_record("w", wf.workflow_id)
        with pytest.raises(PersistenceValidationError, match="lifecycle evidence is malformed or incomplete"):
            p.release_terminal_workflow_reservation("w", wf.workflow_id, "9" * 64)
        assert p.workflow_record("w", wf.workflow_id) == before
        with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
            _reserve(p, wf, "a", "claim_verification", [_binding(ids=(missing_id,))])
    finally:
        scheduler.release_executor()


def test_partially_attempted_release_only_releases_unattempted_stage(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    first_id, second_id = "a" * 64, "b" * 64
    calls = []
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "a" * 64,
        (first_id,), lambda request: calls.append(request) or _ok(request),
        extra_stages=(("stage2", (second_id,)),))
    try:
        asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
            manifest=base["prep"].manifest, request=base["prep"].inference_request))
        before_cancel = p.workflow_record("w", wf.workflow_id)
        reservation = next(item for item in before_cancel["reservations"] if item["reservation_id"] == "a" * 64)
        stage2_binding = next(item for item in json.loads(reservation["stage_bindings_json"])
            if item["stage_id"] == "stage2")
        scheduler.cancel(operation_id)
        with p.database.connection() as connection:
            consumed_before = connection.execute("SELECT tokens_consumed,request_attempts FROM research_workflows WHERE workspace_id='w' AND workflow_id=?",
                (wf.workflow_id,)).fetchone()
            attempted_stage = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()["state"]
            skipped_stage = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='stage2'",
                (operation_id,)).fetchone()["state"]
            operation_state = connection.execute("SELECT state FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()["state"]
        assert (operation_state, attempted_stage, skipped_stage) == ("cancelled", "completed", "skipped")
        p.release_terminal_workflow_reservation("w", wf.workflow_id, "a" * 64)
        after_release = p.workflow_record("w", wf.workflow_id)
        with p.database.connection() as connection:
            consumed_after = connection.execute("SELECT tokens_consumed,request_attempts FROM research_workflows WHERE workspace_id='w' AND workflow_id=?",
                (wf.workflow_id,)).fetchone()
        assert tuple(consumed_after) == tuple(consumed_before)
        assert after_release["tokens_reserved"] == before_cancel["tokens_reserved"] - stage2_binding["reserved_tokens"]
        assert after_release["requests_reserved"] == before_cancel["requests_reserved"] - 1
        assert len(p.result_ids_for_stage("w", operation_id, "generate")) == 0
        scheduler.release_executor()
        assert operation_id in scheduler.recover_operations("w")
        assert scheduler.completed_response(operation_id, "generate") is not None
        assert len(calls) == 1
        _reserve(p, wf, "b", "claim_verification", [_binding(ids=(second_id,))])
        with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
            _reserve(p, wf, "c", "claim_verification", [_binding(ids=(first_id,))])
        assert len(calls) == 1
    finally:
        scheduler.release_executor()


def test_cancel_after_dispatch_checkpoint_preserves_inflight_attempt_and_response(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    entered_transport, finish_transport = threading.Event(), threading.Event()
    calls = []
    def handler(request):
        calls.append(request)
        entered_transport.set()
        if not finish_transport.wait(10):
            raise TimeoutError("test transport was not released")
        return _ok(request)
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "c" * 64,
        ("a" * 64,), handler)
    def dispatch():
        return asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
            manifest=base["prep"].manifest, request=base["prep"].inference_request))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(dispatch)
        try:
            assert entered_transport.wait(10)
            with p.database.connection() as connection:
                before_cancel = connection.execute("SELECT state FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                    (operation_id,)).fetchone()["state"]
                stage_before = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                    (operation_id,)).fetchone()["state"]
                attempts_before = connection.execute("SELECT count(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?",
                    (operation_id,)).fetchone()[0]
            assert (before_cancel, stage_before, attempts_before) == ("in_flight", "in_flight", 1)
            scheduler.cancel(operation_id)
            with p.database.connection() as connection:
                during_cancel = connection.execute("SELECT state FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                    (operation_id,)).fetchone()["state"]
                stage_during = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                    (operation_id,)).fetchone()["state"]
                attempts_during = connection.execute("SELECT count(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?",
                    (operation_id,)).fetchone()[0]
            assert (during_cancel, stage_during, attempts_during) == ("cancel_requested", "in_flight", 1)
        finally:
            finish_transport.set()
        response = future.result(timeout=15)
    try:
        assert response.request_identity == base["prep"].inference_request.request_identity
        with p.database.connection() as connection:
            final = connection.execute("SELECT state FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()["state"]
            stage_final = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()["state"]
            outcomes = connection.execute("SELECT outcome FROM research_attempt_outcomes WHERE workspace_id='w' AND attempt_id IN (SELECT attempt_id FROM research_attempts WHERE workspace_id='w' AND operation_id=?)",
                (operation_id,)).fetchall()
            saved_response = connection.execute("SELECT count(*) FROM research_attempt_responses WHERE workspace_id='w' AND attempt_id IN (SELECT attempt_id FROM research_attempts WHERE workspace_id='w' AND operation_id=?)",
                (operation_id,)).fetchone()[0]
        assert (final, stage_final, [row["outcome"] for row in outcomes], saved_response) == (
            "cancelled", "completed", ["succeeded"], 1)
        p.release_terminal_workflow_reservation("w", wf.workflow_id, "c" * 64)
        with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
            _reserve(p, wf, "d", "claim_verification", [_binding(ids=("a" * 64,))])
        assert len(calls) == 1
    finally:
        scheduler.release_executor()


def test_completed_generation_response_recovers_without_redispatch_and_associates_exactly(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    initial_calls = len(base["calls"])
    original_save = p.save_result_bundle
    def fail_once(*args, **kwargs):
        p.save_result_bundle = original_save
        raise RuntimeError("simulated interruption after durable response")
    p.save_result_bundle = fail_once
    with pytest.raises(RuntimeError, match="simulated interruption"):
        _execute_new_synthesis(base, wf)
    assert len(base["calls"]) == initial_calls + 1
    with p.database.connection() as connection:
        reservation = connection.execute("SELECT reservation_id,operation_id FROM research_workflow_reservations WHERE workspace_id='w' AND workflow_id=? AND role='grounded_generation'",
            (wf.workflow_id,)).fetchone()
    with pytest.raises(ResearchPersistenceConflict, match="already owned or attempted"):
        _reserve(p, wf, "e", "grounded_generation", [_binding(suffix="4")])
    base["scheduler"].release_executor()
    recovered = base["syn_workflow"].recover_operation("w", reservation["operation_id"])
    assert recovered.status == "synthesized" and recovered.result_id is not None
    assert len(base["calls"]) == initial_calls + 1
    p.associate_verified_workflow_result(workspace_id="w", workflow_id=wf.workflow_id,
        reservation_id=reservation["reservation_id"], result_id=recovered.result_id,
        role="grounded_parent", operation_id=reservation["operation_id"])
    repeated = base["syn_workflow"].recover_operation("w", reservation["operation_id"])
    assert repeated.result_id == recovered.result_id
    p.associate_verified_workflow_result(workspace_id="w", workflow_id=wf.workflow_id,
        reservation_id=reservation["reservation_id"], result_id=recovered.result_id,
        role="grounded_parent", operation_id=reservation["operation_id"])
    assert len(p.workflow_results("w", wf.workflow_id, role="grounded_parent")) == 1
    assert len(base["calls"]) == initial_calls + 1


def test_completed_claim_response_recovers_persisted_result_without_redispatch(tmp_path, monkeypatch):
    base = _build_synthesis_env(tmp_path, bind_new_workflow=True, with_relationships=False)
    wf, p = base["workflow_contract"], base["persistence"]
    saved = base["executed"]
    candidates = candidates_from_persisted_result(p, "w", saved.result_id, "grounded_synthesis")
    original_save = p.save_result_bundles
    def fail_once(*args, **kwargs):
        monkeypatch.setattr(p, "save_result_bundles", original_save)
        raise RuntimeError("simulated interruption before claim result persistence")
    monkeypatch.setattr(p, "save_result_bundles", fail_once)
    before_calls = len(base["calls"])
    plan, first = _reserve_and_execute_claims(base, wf, candidates)
    assert first.status == "awaiting_persistence"
    assert len(base["calls"]) == before_calls + len(plan.batches)
    with p.database.connection() as connection:
        reservation = connection.execute("SELECT reservation_id FROM research_workflow_reservations WHERE workspace_id='w' AND workflow_id=? AND operation_id=?",
            (wf.workflow_id, first.operation_id)).fetchone()
    with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
        _reserve(p, wf, "e", "claim_verification", [_binding(ids=(candidates[0].candidate_id,))])
    base["scheduler"].release_executor()
    recovered = asyncio.run(base["claim_workflow"].recover_operation("w", first.operation_id,
        continue_pending=False))
    assert recovered.status == "completed"
    assert len(recovered.candidate_results) == len(candidates)
    assert len(base["calls"]) == before_calls + len(plan.batches)
    for item in recovered.candidate_results:
        p.associate_verified_workflow_result(workspace_id="w", workflow_id=wf.workflow_id,
            reservation_id=reservation["reservation_id"], result_id=item.result_id,
            role="claim_verification", operation_id=first.operation_id)
    repeated = asyncio.run(base["claim_workflow"].recover_operation("w", first.operation_id,
        continue_pending=False))
    assert repeated.status == "completed"
    assert {item.result_id for item in repeated.candidate_results} == {
        item.result_id for item in recovered.candidate_results}
    assert len(base["calls"]) == before_calls + len(plan.batches)


def _workflow_accounting_rows(persistence, workflow_id, reservation_ids):
    with persistence.database.connection() as connection:
        workflow = connection.execute(
            "SELECT tokens_reserved,tokens_consumed,requests_reserved,request_attempts,state_version "
            "FROM research_workflows WHERE workspace_id='w' AND workflow_id=?", (workflow_id,)).fetchone()
        reservations = {}
        for reservation_id in reservation_ids:
            row = connection.execute(
                "SELECT state,operation_id,reserved_tokens,reserved_requests,tokens_charged,requests_charged "
                "FROM research_workflow_reservations WHERE workspace_id='w' AND reservation_id=?",
                (reservation_id,)).fetchone()
            reservations[reservation_id] = tuple(row)
    return tuple(workflow), reservations


def test_workflow_single_stage_expiry_abort_restores_capacity_for_terminal_release(tmp_path, monkeypatch):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    candidate_id, reservation_id = "a" * 64, "9" * 64
    calls, clock = [], [10.0]
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, reservation_id,
        (candidate_id,), lambda request: calls.append(request) or _ok(request),
        clock=lambda: clock[0])
    try:
        before, before_reservations = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        binding = json.loads(next(item["stage_bindings_json"] for item in p.workflow_record(
            "w", wf.workflow_id)["reservations"] if item["reservation_id"] == reservation_id))[0]
        checkpoint = scheduler._persistence.checkpoint_dispatch_start
        def expire_after_start(**kwargs):
            result = checkpoint(**kwargs)
            clock[0] = 100_000.0
            return result
        monkeypatch.setattr(scheduler._persistence, "checkpoint_dispatch_start", expire_after_start)
        with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
                manifest=base["prep"].manifest, request=base["prep"].inference_request))
        after_abort, aborted_reservations = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        assert after_abort[:4] == before[:4]
        assert after_abort[4] == before[4] + 2
        assert aborted_reservations[reservation_id][4:] == (0, 0)
        with p.database.connection() as connection:
            assert connection.execute("SELECT count(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()[0] == 0
            assert connection.execute("SELECT state FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()["state"] == "expired"
            assert connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()["state"] == "skipped"
        assert calls == []

        p.release_terminal_workflow_reservation("w", wf.workflow_id, reservation_id)
        after_release, released_reservations = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        assert after_release[:4] == (0, before[1], 0, before[3])
        assert released_reservations[reservation_id] == (
            "completed", operation_id, binding["reserved_tokens"], 1, 0, 0)
        with pytest.raises(PersistenceValidationError, match="not attached"):
            p.release_terminal_workflow_reservation("w", wf.workflow_id, reservation_id)
        assert _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,)) == (
            after_release, released_reservations)
        _reserve(p, wf, "a", "claim_verification", [_binding(ids=(candidate_id,))])
        assert len(calls) == 0 and before_reservations[reservation_id][4:] == (0, 0)
    finally:
        scheduler.release_executor()


@pytest.mark.parametrize("stop_action,expected_state", [("cancel", "cancelled"), ("revoke", "revoked")])
def test_workflow_stop_after_start_abort_restores_capacity_for_release(
        tmp_path, monkeypatch, stop_action, expected_state):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    candidate_id, reservation_id = "a" * 64, "8" * 64
    calls = []
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, reservation_id,
        (candidate_id,), lambda request: calls.append(request) or _ok(request))
    try:
        before, before_reservations = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        checkpoint = scheduler._persistence.checkpoint_dispatch_start
        def stop_after_start(**kwargs):
            versions = checkpoint(**kwargs)
            operation = scheduler._operations[operation_id]
            operation.durable_state_version, operation.durable_stage_versions["generate"] = versions
            getattr(scheduler, stop_action)(operation_id)
            return operation.durable_state_version, operation.durable_stage_versions["generate"]
        monkeypatch.setattr(scheduler._persistence, "checkpoint_dispatch_start", stop_after_start)
        with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
                manifest=base["prep"].manifest, request=base["prep"].inference_request))
        after_abort, after_reservations = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        assert after_abort[:4] == before[:4]
        assert after_abort[4] == before[4] + 2
        assert after_reservations[reservation_id][4:] == (0, 0)
        with p.database.connection() as connection:
            assert connection.execute("SELECT state FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()["state"] == expected_state
            assert connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()["state"] == "skipped"
            assert connection.execute("SELECT count(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()[0] == 0
        assert calls == []
        p.release_terminal_workflow_reservation("w", wf.workflow_id, reservation_id)
        after_release, released_reservations = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        assert after_release[:4] == (0, before[1], 0, before[3])
        assert released_reservations[reservation_id][4:] == (0, 0)
        with pytest.raises(PersistenceValidationError, match="not attached"):
            p.release_terminal_workflow_reservation("w", wf.workflow_id, reservation_id)
        assert _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,)) == (
            after_release, released_reservations)
        _reserve(p, wf, "9", "claim_verification", [_binding(ids=(candidate_id,))])
        assert calls == [] and before_reservations[reservation_id][4:] == (0, 0)
    finally:
        scheduler.release_executor()


def test_authorized_workflow_abort_restores_stage_for_same_authorization_continuation(
        tmp_path, monkeypatch):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    candidate_id, reservation_id = "a" * 64, "5" * 64
    calls = []
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, reservation_id,
        (candidate_id,), lambda request: calls.append(request) or _ok(request))
    try:
        before, before_reservations = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        checkpoint = scheduler._persistence.checkpoint_dispatch_start
        def abort_without_consuming_approval(**kwargs):
            started_versions = checkpoint(**kwargs)
            operation = scheduler._operations[operation_id]
            refunded_versions = scheduler._persistence.abort_unattempted_dispatch(
                workspace_id="w", operation_id=operation_id, stage_id="generate",
                attempt_id=kwargs["attempt"].attempt_id,
                expected_operation_version=started_versions[0], expected_stage_version=started_versions[1],
                now_utc=kwargs["now_utc"], terminal_state="authorized")
            operation.durable_state_version = refunded_versions[0]
            operation.durable_stage_versions["generate"] = refunded_versions[1]
            raise RuntimeError("test stops after safe authorized refund")
        monkeypatch.setattr(scheduler._persistence, "checkpoint_dispatch_start", abort_without_consuming_approval)
        with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
                manifest=base["prep"].manifest, request=base["prep"].inference_request))
        after_abort, abort_reservations = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        assert after_abort[:4] == before[:4]
        assert after_abort[4] == before[4] + 2
        assert abort_reservations[reservation_id][4:] == (0, 0)
        with p.database.connection() as connection:
            assert connection.execute("SELECT state FROM research_operation_state WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()["state"] == "authorized"
            assert connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()["state"] == "pending"
            assert connection.execute("SELECT count(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()[0] == 0
        assert calls == []

        monkeypatch.undo()
        response = asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
            manifest=base["prep"].manifest, request=base["prep"].inference_request))
        assert response.request_identity == base["prep"].inference_request.request_identity
        assert len(calls) == 1
        after_dispatch, charged_reservations = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        assert after_dispatch[:4] == (0, charged_reservations[reservation_id][4], 0, 1)
        assert after_dispatch[4] == before[4] + 4
        assert charged_reservations[reservation_id][5] == 1
        assert before_reservations[reservation_id][5] == 0
    finally:
        scheduler.release_executor()


def test_workflow_expiry_abort_restores_accounting_releases_once_and_preserves_other_reservation(
        tmp_path, monkeypatch):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    attempted_candidate, aborted_candidate, other_candidate = ("a" * 64, "b" * 64, "c" * 64)
    calls = []
    reservation_id, other_reservation_id = "1" * 64, "2" * 64
    clock = [10.0]
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, reservation_id,
        (attempted_candidate,), lambda request: calls.append(request) or _ok(request),
        extra_stages=(("stage2", (aborted_candidate,)),), clock=lambda: clock[0])
    _reserve(p, wf, "2", "claim_verification", [_binding("other", ids=(other_candidate,), token=137)])
    try:
        initial_workflow, initial_reservations = _workflow_accounting_rows(
            p, wf.workflow_id, (reservation_id, other_reservation_id))
        initial_bindings = next(item for item in p.workflow_record("w", wf.workflow_id)["reservations"]
            if item["reservation_id"] == reservation_id)["stage_bindings_json"]
        bindings = json.loads(initial_bindings)
        first_tokens = next(item["reserved_tokens"] for item in bindings if item["stage_id"] == "generate")
        second_tokens = next(item["reserved_tokens"] for item in bindings if item["stage_id"] == "stage2")

        asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
            manifest=base["prep"].manifest, request=base["prep"].inference_request))
        after_first, first_reservations = _workflow_accounting_rows(
            p, wf.workflow_id, (reservation_id, other_reservation_id))
        assert after_first[0] == initial_workflow[0] - first_tokens
        assert after_first[1] > 0
        assert after_first[2:4] == (initial_workflow[2] - 1, initial_workflow[3] + 1)
        assert after_first[4] == initial_workflow[4] + 2
        first_charge = first_reservations[reservation_id][4]
        assert first_charge > 0 and first_reservations[reservation_id][5] == 1
        assert first_reservations[other_reservation_id] == initial_reservations[other_reservation_id]

        checkpoint = scheduler._persistence.checkpoint_dispatch_start
        after_start = {}
        def expire_after_start(**kwargs):
            result = checkpoint(**kwargs)
            after_start["rows"] = _workflow_accounting_rows(
                p, wf.workflow_id, (reservation_id, other_reservation_id))
            clock[0] = 100_000.0
            return result
        monkeypatch.setattr(scheduler._persistence, "checkpoint_dispatch_start", expire_after_start)
        with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="stage2",
                manifest=base["prep"].manifest, request=base["prep"].inference_request))
        assert len(calls) == 1
        before_abort, charged_reservations = after_start["rows"]
        after_abort, aborted_reservations = _workflow_accounting_rows(
            p, wf.workflow_id, (reservation_id, other_reservation_id))
        assert before_abort[:4] == (after_first[0] - second_tokens,
            after_first[1] + second_tokens, after_first[2] - 1, after_first[3] + 1)
        assert after_abort[:4] == after_first[:4]
        assert before_abort[4] == after_first[4] + 1 and after_abort[4] == before_abort[4] + 1
        assert charged_reservations[reservation_id][4:] == (first_charge + second_tokens, 2)
        assert aborted_reservations[reservation_id][4:] == (first_charge, 1)
        assert aborted_reservations[other_reservation_id] == initial_reservations[other_reservation_id]
        with p.database.connection() as connection:
            stages = dict(connection.execute(
                "SELECT stage_id,state FROM research_stage_state WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchall())
            attempts = {row["stage_id"] for row in connection.execute(
                "SELECT stage_id FROM research_workflow_attempts WHERE workspace_id='w' AND reservation_id=?",
                (reservation_id,)).fetchall()}
        assert stages == {"generate": "completed", "stage2": "skipped"}
        assert attempts == {"generate"}

        p.release_terminal_workflow_reservation("w", wf.workflow_id, reservation_id)
        after_release, released_reservations = _workflow_accounting_rows(
            p, wf.workflow_id, (reservation_id, other_reservation_id))
        assert after_release[:4] == (after_first[0] - second_tokens,
            after_first[1], after_first[2] - 1, after_first[3])
        assert released_reservations[reservation_id] == (
            "completed", operation_id, first_tokens + second_tokens, 2, first_charge, 1)
        assert released_reservations[other_reservation_id] == initial_reservations[other_reservation_id]
        with pytest.raises(PersistenceValidationError, match="not attached"):
            p.release_terminal_workflow_reservation("w", wf.workflow_id, reservation_id)
        assert _workflow_accounting_rows(p, wf.workflow_id,
            (reservation_id, other_reservation_id)) == (after_release, released_reservations)

        _reserve(p, wf, "3", "claim_verification", [_binding(ids=(aborted_candidate,))])
        with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
            _reserve(p, wf, "4", "claim_verification", [_binding(ids=(attempted_candidate,))])
        with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
            _reserve(p, wf, "5", "claim_verification", [_binding(ids=(other_candidate,))])
        assert len(calls) == 1
    finally:
        scheduler.release_executor()


@pytest.mark.parametrize("failed_update", ["workflow", "reservation"])
def test_failed_workflow_abort_accounting_update_rolls_back_complete_abort(
        tmp_path, monkeypatch, failed_update):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p = base["persistence"]
    reservation_id = "6" * 64
    calls = []
    clock = [10.0]
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, reservation_id,
        ("a" * 64,), lambda request: calls.append(request) or _ok(request),
        clock=lambda: clock[0])
    try:
        before = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        with p.database.transaction() as connection:
            if failed_update == "workflow":
                connection.execute("CREATE TRIGGER fail_abort_workflow BEFORE UPDATE OF tokens_reserved "
                    "ON research_workflows WHEN NEW.tokens_reserved>OLD.tokens_reserved "
                    "BEGIN SELECT RAISE(ABORT,'fail workflow refund'); END")
            else:
                connection.execute("CREATE TRIGGER fail_abort_reservation BEFORE UPDATE OF requests_charged "
                    "ON research_workflow_reservations WHEN NEW.requests_charged<OLD.requests_charged "
                    "BEGIN SELECT RAISE(ABORT,'fail reservation refund'); END")
        checkpoint = scheduler._persistence.checkpoint_dispatch_start
        after_start = {}
        def expire_after_start(**kwargs):
            result = checkpoint(**kwargs)
            after_start["ledger"] = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
            clock[0] = 100_000.0
            return result
        monkeypatch.setattr(scheduler._persistence, "checkpoint_dispatch_start", expire_after_start)
        with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
                manifest=base["prep"].manifest, request=base["prep"].inference_request))
        after = _workflow_accounting_rows(p, wf.workflow_id, (reservation_id,))
        assert after == after_start["ledger"]
        assert after[0][:4] == (before[0][0] - before[1][reservation_id][2],
            before[0][1] + before[1][reservation_id][2],
            before[0][2] - 1, before[0][3] + 1)
        assert after[1][reservation_id][4:] == (before[1][reservation_id][2], 1)
        with p.database.connection() as connection:
            assert connection.execute("SELECT count(*) FROM research_attempts WHERE workspace_id='w' AND operation_id=?",
                (operation_id,)).fetchone()[0] == 1
            assert connection.execute("SELECT count(*) FROM research_workflow_attempts WHERE workspace_id='w' AND reservation_id=?",
                (reservation_id,)).fetchone()[0] == 1
            assert connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()["state"] == "in_flight"
        assert calls == []
    finally:
        scheduler.release_executor()


def test_released_claim_reservation_with_pending_attached_stage_still_owns_candidates(tmp_path):
    base = _build_synthesis_env(tmp_path, with_relationships=False)
    wf = _new_synthesis_workflow(base)
    p, candidate_id = base["persistence"], "a" * 64
    scheduler, operation_id, _ = _schedule_synthesis_claim(base, wf, "7" * 64,
        (candidate_id,), lambda request: _ok(request))
    try:
        with p.database.transaction() as connection:
            connection.execute("UPDATE research_workflow_reservations SET state='released' "
                "WHERE workspace_id='w' AND workflow_id=? AND reservation_id=?",
                (wf.workflow_id, "7" * 64))
        before = _workflow_accounting_rows(p, wf.workflow_id, ("7" * 64,))
        with p.database.connection() as connection:
            stage_before = tuple(connection.execute(
                "SELECT state,state_version FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone())
            inventory_before = connection.execute(
                "SELECT count(*) FROM research_workflow_reservations WHERE workspace_id='w' AND workflow_id=?",
                (wf.workflow_id,)).fetchone()[0]
        with pytest.raises(ResearchPersistenceConflict, match="candidate already has protected"):
            _reserve(p, wf, "8", "claim_verification", [_binding(ids=(candidate_id,))])
        assert _workflow_accounting_rows(p, wf.workflow_id, ("7" * 64,)) == before
        with p.database.connection() as connection:
            assert tuple(connection.execute(
                "SELECT state,state_version FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
                (operation_id,)).fetchone()) == stage_before
            assert connection.execute(
                "SELECT count(*) FROM research_workflow_reservations WHERE workspace_id='w' AND workflow_id=?",
                (wf.workflow_id,)).fetchone()[0] == inventory_before
        assert scheduler.operation_state(operation_id).state == "authorized"
    finally:
        scheduler.release_executor()


def test_multistage_relationship_terminal_release_preserves_attempt_and_reuses_unattempted(tmp_path):
    from dataclasses import replace
    from scholarlens.core.relationship_verification import plan_relationship_batches
    from scholarlens.core.relationship_workflow import relationship_stage_id

    env = _relationship_env(tmp_path, supplementary_evidence=True)
    inputs = tuple(item.outcomes[0].request for item in env["relationship_plans"])
    scheduler = env["relationship_scheduler"]
    registration_id = env["relationship_registration"].configuration_identity
    plan = plan_relationship_batches(persistence=env["persistence"], workspace_id="w", candidates=inputs,
        configuration_identity=registration_id, scheduler=scheduler,
        limits=_limits().model_copy(update={"max_evidence_objects": 3}), aggregate_token_budget=200_000,
        max_requests=10, paper_ids=env["workflow_contract"].paper_ids)
    assert len(plan.batches) >= 2, tuple((item.status, item.reason) for item in plan.outcomes)
    expected_candidates = {item.candidate_id for batch in plan.batches for item in batch.candidates}
    assert len(expected_candidates) >= 2
    assert len(expected_candidates) == 2
    env["relationship_plan_box"]["plan"] = plan
    original_registration = scheduler._registrations[registration_id]
    original_dispatch = original_registration.dispatch
    cancelled = {"value": False}

    async def complete_first_then_cancel(request, payload, accounting, approval):
        response = await original_dispatch(request, payload, accounting, approval)
        if not cancelled["value"]:
            cancelled["value"] = True
            scheduler.cancel(approval.operation_id)
        return response

    scheduler._registrations[registration_id] = replace(original_registration, dispatch=complete_first_then_cancel)
    reservation_id = "f" * 64

    def bind(auth, exact_plan):
        bindings = tuple(WorkflowStageBinding(stage_id=relationship_stage_id(batch.batch_index),
            request_identity=batch.request.request_identity, payload_identity=batch.payload.payload_identity,
            accounting_identity=accounting_identity(batch.accounting),
            reserved_tokens=batch.accounting.total_token_reservation,
            candidate_ids=tuple(item.candidate_id for item in batch.candidates)) for batch in exact_plan.batches)
        return reserve_workflow_operation(env["persistence"], auth,
            workflow_id=env["workflow_contract"].workflow_id, role="relationship_verification",
            reservation_id=reservation_id, stages=bindings)

    result = asyncio.run(env["relationship_workflow"].execute(plan,
        authorization_expires_at=500.0, authorization_transform=bind))
    assert cancelled["value"] and result.operation_id
    reservation = next(item for item in env["persistence"].workflow_record("w",
        env["workflow_contract"].workflow_id)["reservations"] if item["reservation_id"] == reservation_id)
    stage_bindings = __import__("json").loads(reservation["stage_bindings_json"])
    assert len(stage_bindings) >= 2
    attempted = [item for item in result.candidate_results if item.result_id]
    assert len(attempted) == len(stage_bindings[0]["candidate_ids"])
    attempted_ids = {item.candidate_id for item in attempted}
    unattempted = expected_candidates - attempted_ids
    assert len(unattempted) >= 1
    assert all(item.result_id is None and item.status in {"cancelled", "not_attempted"}
        for item in result.candidate_results if item.candidate_id in unattempted)
    for item in attempted:
        env["persistence"].associate_verified_workflow_result(workspace_id="w",
            workflow_id=env["workflow_contract"].workflow_id, reservation_id=reservation_id,
            result_id=item.result_id, role="relationship_verification", operation_id=result.operation_id)
    before = env["persistence"].workflow_record("w", env["workflow_contract"].workflow_id)
    assert len(scheduler.attempts_for_operation(result.operation_id)) == 1
    attempted_binding = stage_bindings[0]
    unattempted_binding = next(binding for binding in stage_bindings
        if set(binding["candidate_ids"]).intersection(unattempted))
    with pytest.raises(ResearchPersistenceConflict, match="relationship candidate already has protected ownership"):
        _reserve(ResearchPersistence(env["repo"]), env["workflow_contract"], "9",
            "relationship_verification", [attempted_binding])

    env["persistence"].release_terminal_workflow_reservation("w", env["workflow_contract"].workflow_id,
        reservation_id)
    released = env["persistence"].workflow_record("w", env["workflow_contract"].workflow_id)
    assert released["tokens_consumed"] == before["tokens_consumed"]
    assert released["tokens_reserved"] == before["tokens_reserved"] - unattempted_binding["reserved_tokens"]
    assert released["requests_reserved"] == before["requests_reserved"] - 1
    with pytest.raises(PersistenceValidationError, match="workflow reservation is not attached"):
        env["persistence"].release_terminal_workflow_reservation("w", env["workflow_contract"].workflow_id,
            reservation_id)
    assert env["persistence"].workflow_record("w", env["workflow_contract"].workflow_id) == released
    assert len(env["persistence"].workflow_results("w", env["workflow_contract"].workflow_id,
        role="relationship_verification")) == len(attempted)
    _reserve(ResearchPersistence(env["repo"]), env["workflow_contract"], "8",
        "relationship_verification", [unattempted_binding])
