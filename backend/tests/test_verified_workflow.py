from __future__ import annotations

import asyncio
import json
import pytest
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from scholarlens.core.verified_workflow import (
    ContractVersionBinding, VerifiedWorkflowContract, create_verified_workflow, load_verified_workflow,
    open_finalized_workflow_result,
)
from scholarlens.storage.research import (PersistenceValidationError, ResearchPersistence,
    ResearchPersistenceConflict, ResearchResultContract, ResearchResultDependency, ResearchResultProvenance)
from scholarlens.storage.repository import NotFoundError, OwnershipError
from test_typed_research_inference import _prepared
from test_typed_research_inference import _Consent, _client, _ok, _schedule
from scholarlens.adapters.groq import GroqGenerationError


def _persistence_and_papers(tmp_path):
    repository, manifest, _request = _prepared(tmp_path)
    return ResearchPersistence(repository), manifest.scope.workspace_id, manifest.scope.paper_ids


def _workflow(workspace_id, paper_ids):
    return VerifiedWorkflowContract.build(workflow_type="verified_qa", workspace_id=workspace_id,
        paper_ids=paper_ids, original_input={"question": "synthetic"},
        contract_versions=(ContractVersionBinding(name="grounded_qa", version="grounded-qa-v1"),),
        token_ceiling=1000, request_ceiling=4)


def test_workflow_contract_identity_and_durable_reopen(tmp_path):
    persistence, workspace_id, paper_ids = _persistence_and_papers(tmp_path)
    workflow = _workflow(workspace_id, paper_ids)
    created = create_verified_workflow(persistence, workflow)
    reopened = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    assert created == reopened
    assert reopened.budget.token_ceiling == 1000
    assert reopened.budget.request_ceiling == 4
    assert _workflow(workspace_id, paper_ids).workflow_id == workflow.workflow_id
    reordered = VerifiedWorkflowContract.build(workflow_type="verified_qa", workspace_id=workspace_id,
        paper_ids=tuple(reversed(paper_ids)), original_input={"question": "synthetic"},
        contract_versions=(ContractVersionBinding(name="grounded_qa", version="grounded-qa-v1"),),
        token_ceiling=1000, request_ceiling=4)
    assert reordered.workflow_id == workflow.workflow_id


def test_workflow_identity_cannot_be_reused_with_changed_budget_or_scope(tmp_path):
    persistence, workspace_id, paper_ids = _persistence_and_papers(tmp_path)
    workflow = _workflow(workspace_id, paper_ids)
    create_verified_workflow(persistence, workflow)
    changed = workflow.model_copy(update={"token_ceiling": 2000})
    with pytest.raises(ResearchPersistenceConflict):
        create_verified_workflow(persistence, changed)
    with pytest.raises(NotFoundError):
        persistence.workflow_record("foreign-workspace", workflow.workflow_id)


def _stage(request_id="a", payload_id="b", accounting_id="c", tokens=400):
    return ({"stage_id": "generate", "request_identity": request_id * 64,
        "payload_identity": payload_id * 64, "accounting_identity": accounting_id * 64,
        "reserved_tokens": tokens},)


def _reserve(persistence, workflow, reservation_id, *, tokens=400, paper_ids=None,
             role="grounded_generation", purpose="grounded_qa:v1:test", binding_char=None):
    binding = _stage(tokens=tokens)
    if binding_char is not None:
        binding = _stage(binding_char, "b", "c", tokens)
    return persistence.reserve_verified_workflow_child(workspace_id=workflow.workspace_id,
        workflow_id=workflow.workflow_id, reservation_id=reservation_id * 64, role=role, purpose=purpose,
        paper_ids=paper_ids or workflow.paper_ids, stage_bindings=binding)


def test_reservation_is_exact_idempotent_and_enforces_both_ceilings(tmp_path):
    persistence, workspace_id, papers = _persistence_and_papers(tmp_path)
    workflow = _workflow(workspace_id, papers).model_copy(update={"token_ceiling": 1000, "request_ceiling": 2})
    create_verified_workflow(persistence, workflow)
    _reserve(persistence, workflow, "1", tokens=600)
    _reserve(persistence, workflow, "1", tokens=600)
    state = load_verified_workflow(persistence, workspace_id, workflow.workflow_id)
    assert (state.budget.tokens_reserved, state.budget.requests_reserved) == (600, 1)
    with pytest.raises(PersistenceValidationError, match="budget ceiling"):
        _reserve(persistence, workflow, "2", tokens=401)
    with pytest.raises(ResearchPersistenceConflict, match="reservation identity"):
        _reserve(persistence, workflow, "1", tokens=599)
    with pytest.raises(OwnershipError, match="outside its workflow"):
        _reserve(persistence, workflow, "3", paper_ids=("foreign-paper",))
    with pytest.raises(PersistenceValidationError, match="purpose"):
        _reserve(persistence, workflow, "4", role="claim_verification")


def test_request_ceiling_and_concurrent_reservations_are_transactional(tmp_path):
    persistence, workspace_id, papers = _persistence_and_papers(tmp_path)
    workflow = _workflow(workspace_id, papers).model_copy(update={"token_ceiling": 5000, "request_ceiling": 1})
    create_verified_workflow(persistence, workflow)
    repository = persistence.repository
    from scholarlens.storage.assets import AssetStore
    from scholarlens.storage.database import SQLiteDatabase
    from scholarlens.storage.repository import LocalRepository
    peer = ResearchPersistence(LocalRepository(SQLiteDatabase(repository.database.path),
        AssetStore(repository.assets.root)))
    def reserve(target, key):
        try:
            _reserve(target, workflow, key, tokens=1000)
            return "reserved"
        except PersistenceValidationError:
            return "rejected"
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda item: reserve(*item), ((persistence, "5"), (peer, "6"))))
    assert sorted(outcomes) == ["rejected", "reserved"]
    state = load_verified_workflow(persistence, workspace_id, workflow.workflow_id)
    assert (state.budget.tokens_reserved, state.budget.requests_reserved) == (1000, 1)


def test_reservation_and_counter_update_roll_back_atomically(tmp_path):
    persistence, workspace_id, papers = _persistence_and_papers(tmp_path)
    workflow = _workflow(workspace_id, papers)
    create_verified_workflow(persistence, workflow)
    with persistence.database.transaction() as connection:
        connection.execute("CREATE TRIGGER fail_workflow_reservation_update BEFORE UPDATE OF tokens_reserved ON research_workflows BEGIN SELECT RAISE(ABORT,'synthetic rollback'); END")
    with pytest.raises(sqlite3.IntegrityError, match="synthetic rollback"):
        _reserve(persistence, workflow, "7")
    with persistence.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_workflow_reservations").fetchone()[0] == 0
    assert load_verified_workflow(persistence, workspace_id, workflow.workflow_id).budget.tokens_reserved == 0


def test_authorization_association_failure_rolls_back_child_records(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    workflow = _workflow(manifest.scope.workspace_id, manifest.scope.paper_ids).model_copy(update={"token_ceiling": 100_000})
    create_verified_workflow(persistence, workflow)
    with persistence.database.transaction() as connection:
        connection.execute("CREATE TRIGGER fail_workflow_attach BEFORE UPDATE OF operation_id ON research_workflow_reservations BEGIN SELECT RAISE(ABORT,'synthetic attach rollback'); END")
    calls = []
    client = _client(lambda req: calls.append(req) or _ok(req))
    with pytest.raises(PermissionError, match="durable authorization could not be committed"):
        _schedule(repository, manifest, request, client, workflow_binding=(persistence, workflow,
            "d" * 64, "grounded_generation"))
    with persistence.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_authorizations").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM research_operations").fetchone()[0] == 0
        reservation = connection.execute("SELECT operation_id,state FROM research_workflow_reservations WHERE reservation_id=?",
            ("d" * 64,)).fetchone()
    assert (reservation["operation_id"], reservation["state"]) == (None, "reserved")
    assert calls == []


def test_unattached_unused_reservation_is_released_from_durable_state(tmp_path):
    persistence, workspace_id, papers = _persistence_and_papers(tmp_path)
    workflow = _workflow(workspace_id, papers)
    create_verified_workflow(persistence, workflow)
    _reserve(persistence, workflow, "a", tokens=350)
    persistence.release_unattached_workflow_reservation(workspace_id, workflow.workflow_id, "a" * 64)
    state = load_verified_workflow(persistence, workspace_id, workflow.workflow_id)
    assert (state.budget.tokens_reserved, state.budget.requests_reserved) == (0, 0)
    with persistence.database.connection() as connection:
        record = connection.execute("SELECT state,operation_id FROM research_workflow_reservations WHERE reservation_id=?",
            ("a" * 64,)).fetchone()
    assert (record["state"], record["operation_id"]) == ("released", None)


def _dispatch_workflow(tmp_path, *, usage="normal", workflow_ceiling=100_000,
                       remove_reservation=False, tamper_accounting=False):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    workflow = _workflow(manifest.scope.workspace_id, manifest.scope.paper_ids).model_copy(update={
        "token_ceiling": workflow_ceiling, "request_ceiling": 2})
    create_verified_workflow(persistence, workflow)
    calls = []
    if usage == "missing":
        handler = lambda req: calls.append(req) or _ok(req, usage=False)
    elif usage == "unknown":
        import httpx
        handler = lambda req: calls.append(req) or httpx.Response(503, json={"error": "synthetic remote uncertainty"})
    elif usage == "unknown_with_usage":
        import httpx
        handler = lambda req: calls.append(req) or httpx.Response(503, json={"error": {"type": "temporary"},
            "usage": {"prompt_tokens": 180000, "completion_tokens": 20000, "total_tokens": 200000}})
    elif usage == "overrun":
        import json
        import httpx
        def handler(req):
            calls.append(req)
            body = json.loads(_ok(req).content.decode())
            body["usage"] = {"prompt_tokens": 180000, "completion_tokens": 20000, "total_tokens": 200000}
            return httpx.Response(200, json=body)
    else:
        handler = lambda req: calls.append(req) or _ok(req)
    client = _client(handler)
    scheduler, operation_id, _profile, _policy = _schedule(repository, manifest, request, client,
        max_tokens=300_000, max_requests=5,
        workflow_binding=(persistence, workflow, "8" * 64, "grounded_generation"))
    if remove_reservation:
        with persistence.database.transaction() as connection:
            connection.execute("DELETE FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=?",
                (workflow.workspace_id, workflow.workflow_id))
    if tamper_accounting:
        import json
        with persistence.database.transaction() as connection:
            row = connection.execute("SELECT stage_bindings_json FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=?",
                (workflow.workspace_id, workflow.workflow_id)).fetchone()
            bindings = json.loads(row["stage_bindings_json"])
            bindings[0]["accounting_identity"] = "f" * 64
            connection.execute("UPDATE research_workflow_reservations SET stage_bindings_json=? WHERE workspace_id=? AND workflow_id=?",
                (json.dumps(bindings, sort_keys=True, separators=(",", ":")), workflow.workspace_id, workflow.workflow_id))
    try:
        try:
            result = asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
                manifest=manifest, request=request))
        except GroqGenerationError as exc:
            if usage not in {"unknown", "unknown_with_usage"} and not (remove_reservation or tamper_accounting):
                raise
            result = exc if (remove_reservation or tamper_accounting) else None
        except PersistenceValidationError as exc:
            if not (remove_reservation or tamper_accounting):
                raise
            result = exc
    finally:
        scheduler.release_executor()
    return persistence, workflow, operation_id, calls, result


def _dispatch_workflow_child(repository, manifest, request, persistence, workflow, reservation_id,
        handler, *, client=None, role="grounded_generation", candidate_ids=()):
    client = client or _client(handler)
    scheduler, operation_id, _profile, _policy = _schedule(repository, manifest, request, client,
        max_tokens=300_000, max_requests=5, workflow_binding=(persistence, workflow,
            reservation_id, role, tuple(candidate_ids)))
    try:
        response = asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
            manifest=manifest, request=request))
        return scheduler, operation_id, response
    except BaseException:
        if scheduler._executor_claimed:
            scheduler.release_executor()
        raise


def _request_reservation_estimate(request, client):
    from scholarlens.adapters.groq import account_groq_request
    from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
    profile = ModelCapabilityProfile(profile_id="test", version="v1", model_id=client.config.model,
        supports_images=client.config.model == "qwen/qwen3.8-27b", context_tokens=100_000,
        max_completion_tokens=4096, max_payload_bytes=2_000_000, max_images=20,
        max_image_bytes=1_000_000, max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="test-estimator", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    return account_groq_request(request, client.config, profile=profile, policy=policy).total_token_reservation


def test_two_scheduler_managed_children_share_request_ceiling_and_recover_idempotently(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    workflow = _workflow(manifest.scope.workspace_id, manifest.scope.paper_ids).model_copy(update={
        "token_ceiling": 1_000_000, "request_ceiling": 2})
    create_verified_workflow(persistence, workflow)
    calls = []
    dispatched = []
    for ordinal in (1, 2):
        def handler(req):
            calls.append(req)
            return _ok(req)
        scheduler, operation_id, _response = _dispatch_workflow_child(repository, manifest, request,
            persistence, workflow, f"{ordinal:064x}", handler)
        scheduler.release_executor()
        dispatched.append((scheduler, operation_id))
    state = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    assert len(calls) == 2
    assert len(set(state.operation_ids)) == 2
    assert (state.budget.request_attempts, state.budget.tokens_consumed) == (2, 50)
    with persistence.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_workflow_attempts WHERE workflow_id=?",
            (workflow.workflow_id,)).fetchone()[0] == 2
    with pytest.raises(PersistenceValidationError, match="budget ceiling"):
        _dispatch_workflow_child(repository, manifest, request, persistence, workflow,
            "3" * 64, lambda req: calls.append(req) or _ok(req))
    assert len(calls) == 2

    # Reopening completed scheduler records and dispatching a completed stage returns
    # its exact saved response without another permit, charge, or transport call.
    scheduler, first_operation = dispatched[0]
    before = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id).budget
    assert set(scheduler.recover_operations(workflow.workspace_id)) == set(state.operation_ids)
    recovered = scheduler.completed_response(first_operation, "generate")
    assert recovered is not None
    assert asyncio.run(scheduler.dispatch(operation_id=first_operation, stage="generate",
        manifest=manifest, request=request)) == recovered
    assert load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id).budget == before
    assert len(calls) == 2
    scheduler.release_executor()


def test_completed_child_result_is_idempotently_associated_after_interruption(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    workflow = _workflow(manifest.scope.workspace_id, manifest.scope.paper_ids).model_copy(update={
        "token_ceiling": 1_000_000})
    create_verified_workflow(persistence, workflow)
    calls = []
    scheduler, operation_id, _response = _dispatch_workflow_child(repository, manifest, request,
        persistence, workflow, "4" * 64, lambda req: calls.append(req) or _ok(req))
    scheduler.release_executor()
    with persistence.database.connection() as connection:
        reservation = connection.execute("SELECT reservation_id FROM research_workflow_reservations "
            "WHERE workspace_id=? AND workflow_id=? AND operation_id=?",
            (workflow.workspace_id, workflow.workflow_id, operation_id)).fetchone()
        attempt = connection.execute("SELECT attempt_id FROM research_attempts WHERE workspace_id=? "
            "AND operation_id=? AND stage_id='generate'", (workflow.workspace_id, operation_id)).fetchone()
    assert reservation is not None
    assert persistence.workflow_results(workflow.workspace_id, workflow.workflow_id) == ()

    # Simulate an application result durably saved after the scheduler response,
    # followed by interruption before the workflow association checkpoint.
    result = ResearchResultContract.build(workspace_id=workflow.workspace_id,
        operation_id=operation_id, stage_id="generate", manifest_id=manifest.manifest_id,
        transport_outcome="succeeded", application_validation="valid",
        semantic_verification="not_requested", result={"paper_ids": workflow.paper_ids,
            "answer": {"text": "synthetic persisted answer"}},
        created_at_utc=datetime.now(timezone.utc))
    provenance = ResearchResultProvenance.build(workspace_id=workflow.workspace_id,
        result_id=result.result_id, operation_id=operation_id, stage_id="generate",
        kind="inference_attempt", attempt_id=attempt["attempt_id"])
    persistence.save_result_bundle(result, provenance=provenance)
    result_ids = persistence.result_ids_for_stage(workflow.workspace_id, operation_id, "generate")
    assert result_ids == (result.result_id,)
    for _ in range(2):
        persistence.associate_verified_workflow_result(workspace_id=workflow.workspace_id,
            workflow_id=workflow.workflow_id, reservation_id=reservation["reservation_id"],
            result_id=result.result_id, role="grounded_parent", operation_id=operation_id)
    associated = persistence.workflow_results(workflow.workspace_id, workflow.workflow_id,
        role="grounded_parent")
    assert len(associated) == 1 and associated[0]["result_id"] == result.result_id
    assert associated[0]["association_kind"] == "new_execution"
    assert len(calls) == 1


def test_token_ceiling_counts_reconciled_usage_across_distinct_child_authorizations(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    estimate = _request_reservation_estimate(request, _client(lambda req: _ok(req)))
    workflow = _workflow(manifest.scope.workspace_id, manifest.scope.paper_ids).model_copy(update={
        "token_ceiling": estimate + 24, "request_ceiling": 4})
    create_verified_workflow(persistence, workflow)
    calls = []
    def handler(req):
        calls.append(req)
        return _ok(req)
    scheduler, operation_id, _response = _dispatch_workflow_child(repository, manifest, request,
        persistence, workflow, "4" * 64, handler)
    scheduler.release_executor()
    assert load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id).budget.tokens_consumed == 25
    with pytest.raises(PersistenceValidationError, match="budget ceiling"):
        _dispatch_workflow_child(repository, manifest, request, persistence, workflow,
            "5" * 64, handler, client=_client(handler))
    assert len(calls) == 1
    state = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    assert state.budget.request_attempts == 1 and state.budget.tokens_reserved == 0
    assert state.operation_ids == (operation_id,)


def test_usage_overrun_blocks_already_reserved_pending_child_dispatch(tmp_path):
    import httpx
    import json
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    workflow = _workflow(manifest.scope.workspace_id, manifest.scope.paper_ids).model_copy(update={
        "token_ceiling": 100_000, "request_ceiling": 2})
    create_verified_workflow(persistence, workflow)
    calls = []
    def handler(req):
        calls.append(req)
        if len(calls) == 1:
            body = json.loads(_ok(req).content.decode())
            body["usage"] = {"prompt_tokens": 180_000, "completion_tokens": 20_000,
                "total_tokens": 200_000}
            return httpx.Response(200, json=body)
        return _ok(req)
    client = _client(handler)
    first_scheduler, first_operation, _profile, _policy = _schedule(repository, manifest, request, client,
        max_tokens=300_000, max_requests=5, workflow_binding=(persistence, workflow, "6" * 64,
            "grounded_generation"))
    first_scheduler.release_executor()
    second_scheduler, second_operation, _profile2, _policy2 = _schedule(repository, manifest, request,
        _client(handler),
        max_tokens=300_000, max_requests=5, workflow_binding=(persistence, workflow, "7" * 64,
            "grounded_generation"))
    second_scheduler.release_executor()
    assert first_operation != second_operation
    assert set(second_scheduler.recover_operations(workflow.workspace_id)) == {first_operation, second_operation}
    asyncio.run(second_scheduler.dispatch(operation_id=first_operation, stage="generate",
        manifest=manifest, request=request))
    with pytest.raises(GroqGenerationError):
        asyncio.run(second_scheduler.dispatch(operation_id=second_operation, stage="generate",
            manifest=manifest, request=request))
    state = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    assert len(calls) == 1 and state.budget.budget_overrun
    assert state.budget.request_attempts == 1 and state.budget.requests_reserved == 1
    with persistence.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_workflow_attempts WHERE workflow_id=?",
            (workflow.workflow_id,)).fetchone()[0] == 1
    second_scheduler.release_executor()


def test_unknown_workflow_child_recovery_retains_charge_and_never_replays(tmp_path):
    import httpx
    from scholarlens.adapters.groq import groq_research_registration
    from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
    from scholarlens.core.research_scheduler import ProviderRateLimit, ResearchInferenceScheduler
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    workflow = _workflow(manifest.scope.workspace_id, manifest.scope.paper_ids).model_copy(update={
        "token_ceiling": 100_000, "request_ceiling": 2})
    create_verified_workflow(persistence, workflow)
    calls = []
    def unknown_handler(req):
        calls.append(req)
        return httpx.Response(503, json={"error": "synthetic outcome unknown"})
    client = _client(unknown_handler)
    scheduler, operation_id, _profile, _policy = _schedule(repository, manifest, request, client,
        max_tokens=300_000, max_requests=5, workflow_binding=(persistence, workflow,
            "8" * 64, "grounded_generation"))
    with pytest.raises(GroqGenerationError):
        asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
            manifest=manifest, request=request))
    scheduler.release_executor()
    profile = ModelCapabilityProfile(profile_id="test", version="v1", model_id=client.config.model,
        supports_images=client.config.model == "qwen/qwen3.8-27b", context_tokens=100_000,
        max_completion_tokens=4096, max_payload_bytes=2_000_000, max_images=20,
        max_image_bytes=1_000_000, max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="test-estimator", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    recovered_client = _client(unknown_handler)
    registration = groq_research_registration(recovered_client, profile=profile, policy=policy)
    recovered = ResearchInferenceScheduler(repository=repository, consent_provider=_Consent(),
        registrations=(registration,), rate_limits={"groq": ProviderRateLimit(window_seconds=60,
            max_requests=5, max_reserved_tokens=300_000)}, dispatch_enabled=True,
        clock=lambda: 10.0, sleep=lambda _seconds: asyncio.sleep(0))
    assert recovered.recover_operations(workflow.workspace_id) == (operation_id,)
    state_before = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    assert state_before.budget.request_attempts == 1 and state_before.budget.tokens_reserved == 0
    assert state_before.budget.tokens_consumed > 0
    with pytest.raises(PermissionError):
        asyncio.run(recovered.dispatch(operation_id=operation_id, stage="generate",
            manifest=manifest, request=request))
    assert len(calls) == 1
    assert load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id).budget == state_before.budget
    recovered.release_executor()


def test_scheduler_refuses_workflow_dispatch_without_reservation_before_transport(tmp_path):
    persistence, workflow, _operation, calls, error = _dispatch_workflow(tmp_path, remove_reservation=True)
    assert calls == []
    assert isinstance(error, GroqGenerationError)
    with persistence.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_workflow_attempts WHERE workflow_id=?",
            (workflow.workflow_id,)).fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM research_attempts").fetchone()[0] == 0


def test_scheduler_refuses_mismatched_accounting_binding_before_transport(tmp_path):
    persistence, workflow, _operation, calls, error = _dispatch_workflow(tmp_path, tamper_accounting=True)
    assert calls == []
    assert isinstance(error, GroqGenerationError)
    assert "invalid_scheduler_approval" in str(error)
    with persistence.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_workflow_attempts WHERE workflow_id=?",
            (workflow.workflow_id,)).fetchone()[0] == 0


def test_workflow_managed_scheduler_dispatch_binds_attempt_and_reconciles(tmp_path):
    persistence, workflow, operation_id, calls, _result = _dispatch_workflow(tmp_path)
    assert len(calls) == 1
    state = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    assert state.operation_ids == (operation_id,)
    assert state.budget.request_attempts == 1
    assert state.budget.tokens_consumed == 25
    with persistence.database.connection() as connection:
        attempt = connection.execute("SELECT request_identity,payload_identity,accounting_identity,actual_tokens,usage_reliable,outcome FROM research_workflow_attempts WHERE workspace_id=? AND workflow_id=?",
            (workflow.workspace_id, workflow.workflow_id)).fetchone()
        reservation = connection.execute("SELECT state,requests_charged,tokens_charged FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=?",
            (workflow.workspace_id, workflow.workflow_id)).fetchone()
    assert len(attempt["request_identity"]) == len(attempt["payload_identity"]) == len(attempt["accounting_identity"]) == 64
    assert (attempt["actual_tokens"], attempt["usage_reliable"], attempt["outcome"]) == (25, 1, "succeeded")
    assert (reservation["requests_charged"], reservation["tokens_charged"]) == (1, 25)


def test_operation_cannot_be_owned_by_two_workflow_reservations(tmp_path):
    persistence, workflow, operation_id, _calls, _result = _dispatch_workflow(tmp_path)
    _reserve(persistence, workflow, "b", tokens=100)
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE constraint failed"):
        with persistence.database.transaction() as connection:
            connection.execute("UPDATE research_workflow_reservations SET operation_id=? WHERE workspace_id=? AND reservation_id=?",
                (operation_id, workflow.workspace_id, "b" * 64))
    with persistence.database.connection() as connection:
        owners = connection.execute("SELECT count(*) FROM research_workflow_reservations WHERE operation_id=?",
            (operation_id,)).fetchone()[0]
    assert owners == 1


def test_historical_result_reuse_has_no_current_workflow_consumption(tmp_path):
    persistence, old_workflow, operation_id, _calls, _result = _dispatch_workflow(tmp_path)
    with persistence.database.connection() as connection:
        binding = connection.execute("SELECT a.attempt_id,p.manifest_id FROM research_attempts a JOIN research_prepared_requests p USING(workspace_id,operation_id,stage_id) WHERE a.operation_id=?",
            (operation_id,)).fetchone()
    result = ResearchResultContract.build(workspace_id=old_workflow.workspace_id,
        operation_id=operation_id, stage_id="generate", manifest_id=binding["manifest_id"],
        transport_outcome="succeeded", application_validation="valid", semantic_verification="not_requested",
        result={"paper_ids": old_workflow.paper_ids, "answer": {"text": "synthetic"}},
        created_at_utc=datetime.now(timezone.utc))
    provenance = ResearchResultProvenance.build(workspace_id=result.workspace_id, result_id=result.result_id,
        operation_id=operation_id, stage_id="generate", kind="inference_attempt", attempt_id=binding["attempt_id"])
    persistence.save_result_bundle(result, provenance=provenance)
    new_workflow = VerifiedWorkflowContract.build(workflow_type="verified_qa", workspace_id=old_workflow.workspace_id,
        paper_ids=old_workflow.paper_ids, original_input={"question": "reuse"},
        contract_versions=(ContractVersionBinding(name="grounded_qa", version="grounded-qa-v1"),),
        token_ceiling=100_000, request_ceiling=2)
    create_verified_workflow(persistence, new_workflow)
    persistence.bind_historical_workflow_result(workspace_id=new_workflow.workspace_id,
        workflow_id=new_workflow.workflow_id, reservation_id="c" * 64, result_id=result.result_id,
        role="grounded_parent", paper_ids=new_workflow.paper_ids)
    persistence.bind_historical_workflow_result(workspace_id=new_workflow.workspace_id,
        workflow_id=new_workflow.workflow_id, reservation_id="c" * 64, result_id=result.result_id,
        role="grounded_parent", paper_ids=new_workflow.paper_ids)
    state = load_verified_workflow(persistence, new_workflow.workspace_id, new_workflow.workflow_id)
    assert (state.budget.tokens_reserved, state.budget.tokens_consumed,
        state.budget.requests_reserved, state.budget.request_attempts) == (0, 0, 0, 0)
    assert state.parent_result_ids == (result.result_id,)


def _authoritative_analysis_fixture(tmp_path, *, selected_count=None, verdicts=None):
    from test_analysis_workflow import _setup as setup_analysis
    from test_verification_workflow import (_build_scheduler_and_workflow, _default_limits,
        _groq_json_response, _mock_groq_registration, _VerificationConsent)
    from scholarlens.core.claim_verification import candidates_from_persisted_result, plan_verification_batches
    from scholarlens.core.research_evidence import ResearchScope

    repo, _retrieval, _client, _consent, analysis_scheduler, analysis_workflow, plan, _analysis_calls = setup_analysis(
        tmp_path / "analysis", findings=True)
    analysis_result = asyncio.run(analysis_workflow.execute(plan))
    analysis_scheduler.release_executor()
    persistence = ResearchPersistence(repo)
    parent_ids = tuple(item.result_id for item in analysis_result.groups if item.result_id)
    candidates = tuple(candidate for parent_id in parent_ids for candidate in
        candidates_from_persisted_result(persistence, "w", parent_id, "structured_analysis"))
    workflow = VerifiedWorkflowContract.build(workflow_type="verified_analysis", workspace_id="w",
        paper_ids=("p1",), original_input={"paper_ids": ("p1",), "group_names":
            ("research_framing", "technical_approach", "evaluation_outcomes")},
        contract_versions=(ContractVersionBinding(name="structured_analysis", version="structured-paper-analysis-v1"),
            ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1")),
        token_ceiling=500_000, request_ceiling=20)
    create_verified_workflow(persistence, workflow)
    for index, parent_id in enumerate(parent_ids):
        persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
            reservation_id=f"{index + 1:064x}", result_id=parent_id, role="analysis_group", paper_ids=("p1",))
    selected = candidates if selected_count is None else candidates[:selected_count]
    calls = []
    result_ids = []

    def verify_one(candidate, verdict, ordinal):
        context = {}
        def handler(request):
            calls.append(request)
            batch = context["plan"].batches[0]
            decisions = []
            for alias, permission in zip(batch.claim_aliases, batch.claim_permissions, strict=True):
                cited = [next(iter(permission.evidence_aliases))] if verdict != "insufficient_evidence" else []
                decisions.append({"claim_alias": alias, "verdict": verdict,
                    "justification": "Synthetic decision against the prepared evidence.",
                    "evidence_aliases": cited})
            return _groq_json_response({"decisions": decisions})
        registration = _mock_groq_registration(handler, name=f"r2-finalization-{ordinal}")
        claim_plan = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)),
            (candidate,), registration=registration, limits=_default_limits(), aggregate_token_budget=400_000)
        context["plan"] = claim_plan
        scheduler, verifier = _build_scheduler_and_workflow(repo, _VerificationConsent(), (registration,))
        executed = asyncio.run(verifier.execute(claim_plan, authorization_expires_at=500.0))
        scheduler.release_executor()
        for result in executed.candidate_results:
            if result.result_id:
                result_ids.append(result.result_id)
                persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
                    reservation_id=f"{100 + ordinal:064x}", result_id=result.result_id,
                    role="claim_verification", paper_ids=(candidate.paper_id,))

    selected_verdicts = verdicts or tuple("supported" for _ in selected)
    for ordinal, (candidate, verdict) in enumerate(zip(selected, selected_verdicts, strict=True)):
        verify_one(candidate, verdict, ordinal)
    return persistence, workflow, parent_ids, candidates, selected, calls, tuple(result_ids), verify_one


def test_authoritative_finalization_preserves_inventory_and_partial_coverage(tmp_path):
    from scholarlens.core.verified_workflow import build_verified_finalization, persist_verified_finalization
    persistence, workflow, parent_ids, candidates, selected, calls, _claim_ids, _verify_one = _authoritative_analysis_fixture(
        tmp_path, selected_count=1, verdicts=("supported",))
    snapshot = build_verified_finalization(persistence, workflow)
    assert len(calls) == 1
    assert snapshot.parent_result_ids == parent_ids
    assert tuple(item.candidate for item in snapshot.finding_coverage) == candidates
    assert len(snapshot.findings) == 1
    assert snapshot.status == "partial"
    supported = snapshot.findings[0].candidate
    assert supported.original_text == candidates[0].original_text
    assert supported.scientific_conditions == candidates[0].scientific_conditions
    assert supported.relevant_limitations == candidates[0].relevant_limitations
    assert supported.cited_evidence == candidates[0].cited_evidence
    result = persist_verified_finalization(persistence, workflow, snapshot)
    reopened = open_finalized_workflow_result(persistence, "w", result.result_id)
    assert reopened == snapshot
    assert len(calls) == 1


def test_fully_supported_authoritative_inventory_is_complete(tmp_path):
    from scholarlens.core.verified_workflow import build_verified_finalization
    persistence, workflow, _parents, candidates, selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path))
    snapshot = build_verified_finalization(persistence, workflow)
    assert len(selected) == len(candidates) == len(snapshot.findings)
    assert all(item.eligible_for_conclusion for item in snapshot.finding_coverage)
    assert snapshot.status == "complete"
    assert snapshot.verification_scope == "available_candidates_only"
    assert snapshot.requested_operation_coverage == "not_assessed"


def test_authoritative_finalization_rejects_caller_omissions_and_is_idempotent(tmp_path):
    from scholarlens.core.verified_workflow import build_verified_finalization, persist_verified_finalization
    persistence, workflow, _parents, _candidates, _selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=1))
    snapshot = build_verified_finalization(persistence, workflow)
    omitted = snapshot.model_copy(update={"finding_coverage": snapshot.finding_coverage[1:]})
    with pytest.raises(PersistenceValidationError, match="authoritative inventory and eligibility"):
        persist_verified_finalization(persistence, workflow, omitted)
    first = persist_verified_finalization(persistence, workflow, snapshot)
    second = persist_verified_finalization(persistence, workflow, snapshot)
    assert first.result_id == second.result_id
    assert open_finalized_workflow_result(persistence, "w", first.result_id) == snapshot
    with persistence.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_workflow_finalizations WHERE workflow_id=?",
            (workflow.workflow_id,)).fetchone()[0] == 1


def test_authoritative_finalization_rejects_duplicate_invented_and_substituted_candidates(tmp_path):
    from scholarlens.core.verified_workflow import build_verified_finalization, persist_verified_finalization
    persistence, workflow, _parents, _candidates, _selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=1))
    snapshot = build_verified_finalization(persistence, workflow)
    first = snapshot.candidates[0]
    duplicate = snapshot.model_copy(update={"candidates": snapshot.candidates + (first,),
        "finding_coverage": snapshot.finding_coverage + (snapshot.finding_coverage[0],)})
    invented_candidate = first.model_copy(update={"original_text": "Invented scientific conclusion."})
    invented = snapshot.model_copy(update={"candidates": (invented_candidate,) + snapshot.candidates[1:],
        "finding_coverage": (snapshot.finding_coverage[0].model_copy(update={"candidate": invented_candidate}),)
            + snapshot.finding_coverage[1:]})
    substituted = snapshot.model_copy(update={"parent_result_ids": tuple(reversed(snapshot.parent_result_ids))})
    for forged in (duplicate, invented, substituted):
        with pytest.raises(PersistenceValidationError, match="authoritative inventory and eligibility"):
            persist_verified_finalization(persistence, workflow, forged)


def test_partial_finalization_revision_survives_additional_verification(tmp_path):
    from scholarlens.core.verified_workflow import (build_verified_finalization,
        persist_verified_finalization, record_candidate_execution_outcome)
    persistence, workflow, _parents, candidates, _selected, calls, _claims, verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=1))
    initial = build_verified_finalization(persistence, workflow)
    first = persist_verified_finalization(persistence, workflow, initial)
    assert initial.finding_coverage[1].execution_evidence.source == "none"
    record_candidate_execution_outcome(persistence, workflow, candidates[1].candidate_id,
        "capacity_limited", reason="recorded before later legitimate verification")
    verify_one(candidates[1], "supported", 10)
    later = build_verified_finalization(persistence, workflow)
    second = persist_verified_finalization(persistence, workflow, later)
    assert first.result_id != second.result_id
    assert first.result["snapshot"] == initial.model_dump(mode="json")
    assert len(initial.findings) == 1 and len(later.findings) == 2
    assert open_finalized_workflow_result(persistence, "w", first.result_id) == initial
    assert open_finalized_workflow_result(persistence, "w", second.result_id) == later
    assert len(calls) == 2


def test_finalization_keeps_scientific_verdicts_separate_from_unverified_coverage(tmp_path):
    from scholarlens.core.verified_workflow import build_verified_finalization
    persistence, workflow, _parents, _candidates, _selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=3,
            verdicts=("supported", "unsupported", "insufficient_evidence")))
    snapshot = build_verified_finalization(persistence, workflow)
    outcomes = {item.scientific_outcome for item in snapshot.finding_coverage}
    assert {"supported", "unsupported", "insufficient_evidence", "unverified"}.issubset(outcomes)
    assert len(snapshot.findings) == 1
    assert snapshot.status == "partial"


def test_finalization_abstains_when_all_verified_candidates_are_ineligible(tmp_path):
    from scholarlens.core.verified_workflow import build_verified_finalization
    persistence, workflow, _parents, _candidates, _selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=2,
            verdicts=("unsupported", "insufficient_evidence")))
    snapshot = build_verified_finalization(persistence, workflow)
    assert not snapshot.findings and not snapshot.relationships
    assert snapshot.status == "abstained"
    assert snapshot.semantic_status == "insufficient"


def test_finalization_rejects_fully_rehashed_forged_supported_claim(tmp_path):
    import hashlib
    import json
    from scholarlens.core.verified_workflow import build_verified_finalization
    persistence, workflow, _parents, candidates, _selected, _calls, claim_ids, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=2,
            verdicts=("supported", "unsupported")))
    forged_id = claim_ids[1]
    stored, provenance = persistence.load_result("w", forged_id)
    forged_payload = dict(stored.result)
    forged_decision = dict(forged_payload["decision"])
    forged_decision["verdict"] = "supported"
    forged_decision["decision_id"] = hashlib.sha256(json.dumps(
        {key: value for key, value in forged_decision.items() if key != "decision_id"},
        sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    forged_payload["verdict"] = "supported"
    forged_payload["decision"] = forged_decision
    forged = ResearchResultContract.build(workspace_id="w", operation_id=stored.operation_id,
        stage_id=stored.stage_id, manifest_id=stored.manifest_id, transport_outcome="succeeded",
        application_validation="valid", semantic_verification="supported", result=forged_payload,
        created_at_utc=stored.created_at_utc)
    persistence.save_result_bundle(forged, (ResearchResultDependency.build(workspace_id="w",
        result_id=forged.result_id, dependency_number=0, dependency_kind="result",
        dependency_role="candidate_input", target_result_id=candidates[1].parent_result_id),),
        provenance=ResearchResultProvenance.build(workspace_id="w", result_id=forged.result_id,
            operation_id=stored.operation_id, stage_id=stored.stage_id, kind="inference_attempt",
            attempt_id=provenance.attempt_id))
    with persistence.database.transaction() as connection:
        connection.execute("DELETE FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? AND result_id=?",
            ("w", workflow.workflow_id, forged_id))
    persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
        reservation_id="f" * 64, result_id=forged.result_id, role="claim_verification",
        paper_ids=(candidates[1].paper_id,))
    with pytest.raises(ValueError, match="differs from revalidated provider response"):
        build_verified_finalization(persistence, workflow)


def test_workflow_mutation_after_snapshot_construction_rejects_stale_snapshot(tmp_path):
    from scholarlens.core.verified_workflow import (build_verified_finalization,
        persist_verified_finalization, record_candidate_execution_outcome)
    persistence, workflow, _parents, candidates, _selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=1))
    snapshot = build_verified_finalization(persistence, workflow)
    record_candidate_execution_outcome(persistence, workflow, candidates[1].candidate_id,
        "capacity_limited", reason="synthetic capacity boundary")
    with pytest.raises(PersistenceValidationError, match="authoritative inventory and eligibility"):
        persist_verified_finalization(persistence, workflow, snapshot)


def test_candidate_execution_outcome_is_bound_to_exact_reserved_stage_and_candidate(tmp_path):
    import httpx
    from scholarlens.core.research_scheduler import ResearchInferenceScheduler
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    workflow = VerifiedWorkflowContract.build(workflow_type="verified_qa",
        workspace_id=manifest.scope.workspace_id, paper_ids=manifest.scope.paper_ids,
        original_input={"question": "synthetic"}, contract_versions=(
            ContractVersionBinding(name="grounded_qa", version="grounded-qa-v1"),
            ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1")),
        token_ceiling=1_000_000, request_ceiling=5)
    create_verified_workflow(persistence, workflow)
    candidate_a, candidate_b = "a" * 64, "b" * 64
    reservation_id = "c" * 64
    def unknown_response(_request):
        return httpx.Response(503, json={"error": "synthetic uncertain outcome"})
    scheduler, operation_id, _profile, _policy = _schedule(repository, manifest, request,
        _client(unknown_response), workflow_binding=(persistence, workflow, reservation_id,
            "claim_verification", (candidate_a,)))
    try:
        with pytest.raises(GroqGenerationError):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
                manifest=manifest, request=request))
    finally:
        scheduler.release_executor()
    persistence.record_workflow_candidate_outcome(workspace_id=workflow.workspace_id,
        workflow_id=workflow.workflow_id, candidate_id=candidate_a,
        execution_state="unknown_remote_outcome", operation_id=operation_id, stage_id="generate")
    with persistence.database.connection() as connection:
        version_before_invalid_candidate_writes = connection.execute(
            "SELECT state_version FROM research_workflows WHERE workflow_id=?", (workflow.workflow_id,)).fetchone()[0]
    with pytest.raises(PersistenceValidationError, match="exact reserved stage inventory"):
        persistence.record_workflow_candidate_outcome(workspace_id=workflow.workspace_id,
            workflow_id=workflow.workflow_id, candidate_id=candidate_b,
            execution_state="unknown_remote_outcome", operation_id=operation_id, stage_id="generate")
    with pytest.raises(PersistenceValidationError, match="absent from its durable reservation"):
        persistence.record_workflow_candidate_outcome(workspace_id=workflow.workspace_id,
            workflow_id=workflow.workflow_id, candidate_id=candidate_a,
            execution_state="unknown_remote_outcome", operation_id=operation_id, stage_id="missing")
    with pytest.raises(PersistenceValidationError, match="requires durable operation and stage"):
        persistence.record_workflow_candidate_outcome(workspace_id=workflow.workspace_id,
            workflow_id=workflow.workflow_id, candidate_id=candidate_b,
            execution_state="cancelled")
    with persistence.database.connection() as connection:
        version_after_invalid_candidate_writes = connection.execute(
            "SELECT state_version FROM research_workflows WHERE workflow_id=?", (workflow.workflow_id,)).fetchone()[0]
    role_scheduler, role_operation, _profile, _policy = _schedule(repository, manifest, request,
        _client(lambda _request: pytest.fail("pre-dispatch role check must not call transport")),
        workflow_binding=(persistence, workflow, "d" * 64, "grounded_generation", (candidate_b,)))
    try:
        with persistence.database.connection() as connection:
            version_before_role_rejections = connection.execute(
                "SELECT state_version FROM research_workflows WHERE workflow_id=?", (workflow.workflow_id,)).fetchone()[0]
        with pytest.raises(PersistenceValidationError, match="role is incompatible"):
            persistence.record_workflow_candidate_outcome(workspace_id=workflow.workspace_id,
                workflow_id=workflow.workflow_id, candidate_id=candidate_b,
                execution_state="capacity_limited", operation_id=role_operation, stage_id="generate")
        with pytest.raises(PersistenceValidationError, match="both operation and stage"):
            persistence.record_workflow_candidate_outcome(workspace_id=workflow.workspace_id,
                workflow_id=workflow.workflow_id, candidate_id=candidate_b,
                execution_state="capacity_limited", operation_id=role_operation)
    finally:
        role_scheduler.release_executor()
    with persistence.database.connection() as connection:
        version_after_role_rejections = connection.execute(
            "SELECT state_version FROM research_workflows WHERE workflow_id=?", (workflow.workflow_id,)).fetchone()[0]
    assert version_after_role_rejections == version_before_role_rejections
    pending_scheduler, pending_operation, _profile, _policy = _schedule(repository, manifest, request,
        _client(lambda _request: pytest.fail("durable-attempt validation must not call transport")),
        workflow_binding=(persistence, workflow, "e" * 64, "claim_verification", (candidate_b,)))
    try:
        with persistence.database.connection() as connection:
            version_before_pending_rejection = connection.execute(
                "SELECT state_version FROM research_workflows WHERE workflow_id=?", (workflow.workflow_id,)).fetchone()[0]
        with pytest.raises(PersistenceValidationError, match="lacks matching durable dispatched-attempt evidence"):
            persistence.record_workflow_candidate_outcome(workspace_id=workflow.workspace_id,
                workflow_id=workflow.workflow_id, candidate_id=candidate_b,
                execution_state="unknown_remote_outcome", operation_id=pending_operation,
                stage_id="generate")
    finally:
        pending_scheduler.release_executor()
    with persistence.database.connection() as connection:
        rows = connection.execute("SELECT candidate_id,execution_state FROM research_workflow_candidate_outcomes WHERE workflow_id=?",
            (workflow.workflow_id,)).fetchall()
        state_version = connection.execute("SELECT state_version FROM research_workflows WHERE workflow_id=?",
            (workflow.workflow_id,)).fetchone()[0]
    assert [tuple(row) for row in rows] == [(candidate_a, "unknown_remote_outcome")]
    assert state_version == version_before_pending_rejection
    assert version_after_invalid_candidate_writes == version_before_invalid_candidate_writes


def test_candidate_outcome_role_and_durable_attempt_state_are_required(tmp_path):
    from scholarlens.core.verified_workflow import record_candidate_execution_outcome
    persistence, workflow, _parents, candidates, _selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=0))
    candidate = candidates[0]
    record_candidate_execution_outcome(persistence, workflow, candidate.candidate_id,
        "capacity_limited", reason="synthetic pre-dispatch limit")
    from scholarlens.core.verified_workflow import (build_verified_finalization,
        open_finalized_workflow_result, persist_verified_finalization)
    snapshot = build_verified_finalization(persistence, workflow)
    coverage = next(item for item in snapshot.finding_coverage if item.candidate == candidate)
    assert coverage.execution_state == "capacity_limited" and not coverage.eligible_for_conclusion
    finalized = persist_verified_finalization(persistence, workflow, snapshot)
    assert open_finalized_workflow_result(persistence, workflow.workspace_id, finalized.result_id) == snapshot
    with persistence.database.transaction() as connection:
        connection.execute("UPDATE research_workflow_candidate_outcomes SET execution_state='not_attempted' "
            "WHERE workflow_id=? AND candidate_id=?", (workflow.workflow_id, candidate.candidate_id))
    with pytest.raises(PersistenceValidationError, match="immutable explicit outcome"):
        open_finalized_workflow_result(persistence, workflow.workspace_id, finalized.result_id)
    with pytest.raises(PersistenceValidationError, match="requires durable operation and stage"):
        persistence.record_workflow_candidate_outcome(workspace_id=workflow.workspace_id,
            workflow_id=workflow.workflow_id, candidate_id=candidate.candidate_id,
            execution_state="unknown_remote_outcome")


def test_earlier_revision_reopens_after_later_candidate_execution_progress(tmp_path):
    from scholarlens.core.verified_workflow import (build_verified_finalization,
        open_finalized_workflow_result, persist_verified_finalization, record_candidate_execution_outcome)
    persistence, workflow, _parents, candidates, _selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=0))
    earlier_snapshot = build_verified_finalization(persistence, workflow)
    earlier_result = persist_verified_finalization(persistence, workflow, earlier_snapshot)
    candidate = candidates[0]
    record_candidate_execution_outcome(persistence, workflow, candidate.candidate_id,
        "capacity_limited", reason="synthetic later capacity boundary")
    updated_snapshot = build_verified_finalization(persistence, workflow)
    updated_result = persist_verified_finalization(persistence, workflow, updated_snapshot)
    assert updated_result.result_id != earlier_result.result_id
    assert earlier_snapshot.finding_coverage[0].execution_evidence.source == "none"
    assert updated_snapshot.finding_coverage[0].execution_evidence.source == "explicit_outcome"
    assert open_finalized_workflow_result(persistence, workflow.workspace_id,
        earlier_result.result_id) == earlier_snapshot
    assert open_finalized_workflow_result(persistence, workflow.workspace_id,
        updated_result.result_id) == updated_snapshot


def test_revision_execution_evidence_is_immutable_across_later_explicit_outcome(tmp_path):
    from scholarlens.core.verified_workflow import (build_verified_finalization,
        open_finalized_workflow_result, persist_verified_finalization)
    persistence, workflow, _parents, _candidates, _selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=0))
    snapshot = build_verified_finalization(persistence, workflow)
    finalized = persist_verified_finalization(persistence, workflow, snapshot)
    original_evidence = {item.candidate.candidate_id: item.execution_evidence
        for item in snapshot.finding_coverage}
    # Later explicit outcomes are independent workflow progress. The old revision
    # remains bound to its original unreserved evidence and does not compare against
    # the mutable current outcome table.
    for index, candidate in enumerate(snapshot.candidates[:2]):
        persistence.record_workflow_candidate_outcome(workspace_id=workflow.workspace_id,
            workflow_id=workflow.workflow_id, candidate_id=candidate.candidate_id,
            execution_state="capacity_limited", reason=f"later independent outcome {index}")
    assert open_finalized_workflow_result(persistence, workflow.workspace_id,
        finalized.result_id) == snapshot
    updated = build_verified_finalization(persistence, workflow)
    assert [item.execution_state for item in updated.finding_coverage[:2]] == [
        "capacity_limited", "capacity_limited"]
    assert {item.candidate.candidate_id: item.execution_evidence
        for item in snapshot.finding_coverage[:2]} == {
            candidate_id: original_evidence[candidate_id]
            for candidate_id in (item.candidate.candidate_id for item in snapshot.finding_coverage[:2])}


@pytest.mark.parametrize("failure_mode,expected_b", [
    ("unknown", "unknown_remote_outcome"),
    ("failed", "operational_failure"),
])
def test_historical_revision_survives_later_unrelated_stage_outcome(tmp_path, failure_mode, expected_b):
    import httpx
    from scholarlens.core.verified_workflow import (build_verified_finalization,
        open_finalized_workflow_result, persist_verified_finalization)
    from test_analysis_workflow import _setup as setup_analysis
    from test_typed_research_inference import _client, _schedule
    from scholarlens.adapters.groq import GroqGenerationError
    from scholarlens.core.claim_verification import candidates_from_persisted_result

    repository, _retrieval, _client0, _consent0, analysis_scheduler, analysis, plan, analysis_calls = (
        setup_analysis(tmp_path / "analysis", findings=True))
    parent_result = asyncio.run(analysis.execute(plan))
    analysis_scheduler.release_executor()
    persistence = ResearchPersistence(repository)
    parents = tuple(item.result_id for item in parent_result.groups if item.result_id)
    candidates = tuple(candidate for parent_id in parents for candidate in
        candidates_from_persisted_result(persistence, "w", parent_id, "structured_analysis"))
    workflow = VerifiedWorkflowContract.build(workflow_type="verified_analysis", workspace_id="w",
        paper_ids=("p1",), original_input={"paper_ids": ("p1",), "group_names":
            ("research_framing", "technical_approach", "evaluation_outcomes")},
        contract_versions=(ContractVersionBinding(name="structured_analysis", version="structured-paper-analysis-v1"),
            ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1")),
        token_ceiling=1_000_000, request_ceiling=20)
    create_verified_workflow(persistence, workflow)
    for index, result_id in enumerate(parents):
        persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
            reservation_id=f"{index + 1:064x}", result_id=result_id, role="analysis_group", paper_ids=("p1",))
    from test_verification_workflow import (_build_scheduler_and_workflow, _default_limits,
        _groq_json_response, _mock_groq_registration, _VerificationConsent)
    from scholarlens.core.claim_verification import plan_verification_batches
    from scholarlens.core.research_evidence import ResearchScope
    claim_context = {}
    claim_calls = []
    def supported_handler(request):
        claim_calls.append(request)
        batch = claim_context["plan"].batches[0]
        decisions = [{"claim_alias": alias, "verdict": "supported",
            "justification": "Synthetic evidence supports this finding.",
            "evidence_aliases": [next(iter(permission.evidence_aliases))]}
            for alias, permission in zip(batch.claim_aliases, batch.claim_permissions, strict=True)]
        return _groq_json_response({"decisions": decisions})
    claim_registration = _mock_groq_registration(supported_handler, name="history-seed-claim")
    claim_plan = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)),
        (candidates[0],), registration=claim_registration, limits=_default_limits(),
        aggregate_token_budget=400_000)
    claim_context["plan"] = claim_plan
    claim_scheduler, verifier = _build_scheduler_and_workflow(repository, _VerificationConsent(),
        (claim_registration,))
    claim_results = asyncio.run(verifier.execute(claim_plan, authorization_expires_at=500.0))
    claim_scheduler.release_executor()
    for claim_result in claim_results.candidate_results:
        if claim_result.result_id:
            persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
                reservation_id="9" * 64, result_id=claim_result.result_id, role="claim_verification",
                paper_ids=("p1",))
    earlier_snapshot = build_verified_finalization(persistence, workflow)
    earlier_result = persist_verified_finalization(persistence, workflow, earlier_snapshot)
    assert len(candidates) >= 2
    first = candidates[1]
    second = candidates[2]
    group = next(group for paper in plan.papers for group in paper.groups
        if group.manifest is not None and group.request is not None)
    transport_calls = []
    if failure_mode == "unknown":
        handler = lambda request: transport_calls.append(request) or httpx.Response(503,
            json={"error": "synthetic remote uncertainty"})
    else:
        handler = lambda request: transport_calls.append(request) or httpx.Response(400,
            json={"error": "synthetic provider rejection"})
    scheduler, operation_id, _profile, _policy = _schedule(repository, group.manifest, group.request,
        _client(handler), workflow_binding=(persistence, workflow, "c" * 64,
            "claim_verification", (first.candidate_id,), (("stage_b", (second.candidate_id,)),)))
    try:
        with pytest.raises(GroqGenerationError):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="stage_b",
                manifest=group.manifest, request=group.request))
    finally:
        scheduler.release_executor()
    from scholarlens.core.verified_workflow import _resolve_candidate_execution
    assert _resolve_candidate_execution(persistence, workflow.workflow_id, "w",
        first.candidate_id, "claim_verification").execution_state == "not_attempted"
    assert _resolve_candidate_execution(persistence, workflow.workflow_id, "w",
        second.candidate_id, "claim_verification").execution_state == expected_b
    with persistence.database.connection() as connection:
        durable = connection.execute("SELECT stage_id,state FROM research_stage_state WHERE operation_id=? ORDER BY stage_id",
            (operation_id,)).fetchall()
    assert [tuple(item) for item in durable] == [("generate", "pending"),
        ("stage_b", "outcome_unknown" if failure_mode == "unknown" else "failed")]
    before_finalization_calls = len(transport_calls) + len(analysis_calls) + len(claim_calls)
    later_snapshot = build_verified_finalization(persistence, workflow)
    later_result = persist_verified_finalization(persistence, workflow, later_snapshot)
    assert later_result.result_id != earlier_result.result_id
    assert next(item for item in later_snapshot.finding_coverage
        if item.candidate.candidate_id == first.candidate_id).execution_state == "not_attempted"
    assert next(item for item in later_snapshot.finding_coverage
        if item.candidate.candidate_id == second.candidate_id).execution_state == expected_b
    assert open_finalized_workflow_result(persistence, "w", earlier_result.result_id) == earlier_snapshot
    assert open_finalized_workflow_result(persistence, "w", later_result.result_id) == later_snapshot
    assert len(transport_calls) + len(analysis_calls) + len(claim_calls) == before_finalization_calls


def test_tampered_revision_execution_evidence_fails_closed_without_inference(tmp_path):
    import hashlib
    import json
    from pydantic import ValidationError
    from scholarlens.core.verified_workflow import (build_verified_finalization,
        open_finalized_workflow_result, persist_verified_finalization)
    from scholarlens.storage.research import binary_safe_dumps
    persistence, workflow, _parents, _candidates, _selected, calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=0))
    snapshot = build_verified_finalization(persistence, workflow)
    finalized = persist_verified_finalization(persistence, workflow, snapshot)
    result, _provenance = persistence.load_result(workflow.workspace_id, finalized.result_id)
    forged = json.loads(json.dumps(result.result))
    forged["snapshot"]["finding_coverage"][0]["execution_evidence"]["candidate_id"] = "f" * 64
    raw = binary_safe_dumps(forged)
    with persistence.database.transaction() as connection:
        connection.execute("DROP TRIGGER research_results_immutable_update")
        connection.execute("UPDATE research_results SET result_json=?,result_sha256=? WHERE workspace_id=? AND result_id=?",
            (raw, hashlib.sha256(raw.encode("utf-8")).hexdigest(), workflow.workspace_id, finalized.result_id))
    with pytest.raises(ValidationError, match="research result identity mismatch"):
        open_finalized_workflow_result(persistence, workflow.workspace_id, finalized.result_id)
    assert calls == []


@pytest.mark.parametrize("role,outcome,expected", [
    ("claim_verification", "unknown", "unknown_remote_outcome"),
    ("claim_verification", "failure", "operational_failure"),
    ("relationship_verification", "unknown", "unknown_remote_outcome"),
    ("relationship_verification", "failure", "operational_failure"),
])
def test_multistage_fallback_uses_candidate_bound_stage_not_operation_state(tmp_path, role, outcome, expected):
    import httpx
    from scholarlens.core.verified_workflow import _resolve_candidate_execution
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    versions = [ContractVersionBinding(name="structured_analysis", version="structured-paper-analysis-v1")]
    if role == "claim_verification":
        versions.append(ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1"))
    else:
        versions.append(ContractVersionBinding(name="relationship_verification", version="multimodal-relationship-plan-v2"))
    workflow = VerifiedWorkflowContract.build(workflow_type="verified_analysis",
        workspace_id=manifest.scope.workspace_id, paper_ids=manifest.scope.paper_ids,
        original_input={"paper_ids": manifest.scope.paper_ids, "group_names": ("research_framing",)},
        contract_versions=tuple(versions), token_ceiling=1_000_000, request_ceiling=5)
    create_verified_workflow(persistence, workflow)
    candidate_a, candidate_b = "a" * 64, "b" * 64
    if outcome == "unknown":
        handler = lambda _request: httpx.Response(503, json={"error": "synthetic unknown"})
    else:
        handler = lambda _request: httpx.Response(400, json={"error": "synthetic rejected"})
    scheduler, operation_id, _profile, _policy = _schedule(repository, manifest, request,
        _client(handler), workflow_binding=(persistence, workflow, "c" * 64, role,
            (candidate_a,), (("stage_b", (candidate_b,)),)))
    try:
        with pytest.raises(GroqGenerationError):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="stage_b",
                manifest=manifest, request=request))
    finally:
        scheduler.release_executor()
    assert _resolve_candidate_execution(persistence, workflow.workflow_id, workflow.workspace_id,
        candidate_a, role).execution_state == "not_attempted"
    evidence = _resolve_candidate_execution(persistence, workflow.workflow_id, workflow.workspace_id,
        candidate_b, role)
    assert evidence.execution_state == expected
    if outcome == "unknown":
        from types import SimpleNamespace
        from scholarlens.core.verified_workflow import _validate_revision_execution_evidence
        _validate_revision_execution_evidence(persistence, workflow.workflow_id, workflow.workspace_id,
            SimpleNamespace(candidate_id=candidate_b), expected, evidence, role)
        forged_attempt = evidence.attempts[0].model_copy(update={"outcome": "succeeded"})
        forged = evidence.model_copy(update={"attempts": (forged_attempt,)})
        with pytest.raises(PersistenceValidationError, match="attempt outcome is internally inconsistent"):
            _validate_revision_execution_evidence(persistence, workflow.workflow_id, workflow.workspace_id,
                SimpleNamespace(candidate_id=candidate_b), expected, forged, role)
    with persistence.database.connection() as connection:
        stage_a = connection.execute("SELECT state FROM research_stage_state WHERE operation_id=? AND stage_id='generate'",
            (operation_id,)).fetchone()[0]
        stage_b = connection.execute("SELECT state FROM research_stage_state WHERE operation_id=? AND stage_id='stage_b'",
            (operation_id,)).fetchone()[0]
    assert stage_a == "pending"
    assert stage_b == ("outcome_unknown" if outcome == "unknown" else "failed")


@pytest.mark.parametrize("role", ["claim_verification", "relationship_verification"])
def test_shared_stage_failure_applies_only_to_its_exact_candidate_inventory(tmp_path, role):
    import httpx
    from scholarlens.core.verified_workflow import _resolve_candidate_execution
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    versions = [ContractVersionBinding(name="structured_analysis", version="structured-paper-analysis-v1"),
        ContractVersionBinding(name=role, version=("multimodal-claim-verification-v1" if role == "claim_verification"
            else "multimodal-relationship-plan-v2"))]
    workflow = VerifiedWorkflowContract.build(workflow_type="verified_analysis",
        workspace_id=manifest.scope.workspace_id, paper_ids=manifest.scope.paper_ids,
        original_input={"paper_ids": manifest.scope.paper_ids, "group_names": ("research_framing",)},
        contract_versions=tuple(versions), token_ceiling=1_000_000, request_ceiling=3)
    create_verified_workflow(persistence, workflow)
    candidate_ids = ("d" * 64, "e" * 64)
    scheduler, operation_id, _profile, _policy = _schedule(repository, manifest, request,
        _client(lambda _request: httpx.Response(503, json={"error": "synthetic unknown"})),
        workflow_binding=(persistence, workflow, "f" * 64, role, candidate_ids))
    try:
        with pytest.raises(GroqGenerationError):
            asyncio.run(scheduler.dispatch(operation_id=operation_id, stage="generate",
                manifest=manifest, request=request))
    finally:
        scheduler.release_executor()
    states = [_resolve_candidate_execution(persistence, workflow.workflow_id, workflow.workspace_id,
        candidate_id, role).execution_state for candidate_id in candidate_ids]
    assert states == ["unknown_remote_outcome", "unknown_remote_outcome"]


def test_legacy_cross_paper_qa_v1_supported_claim_stays_out_of_conclusions(tmp_path):
    from test_grounded_qa import _qa_system
    from test_verification_workflow import (_build_scheduler_and_workflow, _default_limits,
        _groq_json_response, _mock_groq_registration, _VerificationConsent)
    from scholarlens.core.claim_verification import candidates_from_persisted_result, plan_verification_batches
    from scholarlens.core.research_evidence import ResearchScope
    from scholarlens.core.verified_workflow import build_verified_finalization
    repo, _search, _consent, qa_scheduler, qa, qa_plan, _qa_calls = _qa_system(tmp_path,
        task_kind="cross_paper", paper_count=2)
    qa_result = asyncio.run(qa.execute(qa_plan))
    qa_scheduler.release_executor()
    persistence = ResearchPersistence(repo)
    candidates = candidates_from_persisted_result(persistence, "w", qa_result.result_id, "grounded_qa")
    workflow = VerifiedWorkflowContract.build(workflow_type="verified_qa", workspace_id="w",
        paper_ids=qa_plan.paper_ids, original_input={"question": qa_plan.question, "task_kind": qa_plan.task_kind},
        contract_versions=(ContractVersionBinding(name="grounded_qa", version="grounded-qa-v1"),
            ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1")),
        token_ceiling=300_000, request_ceiling=5)
    create_verified_workflow(persistence, workflow)
    persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
        reservation_id="1" * 64, result_id=qa_result.result_id, role="grounded_parent",
        paper_ids=workflow.paper_ids)
    selected = candidates[:1]
    context = {}
    def handler(request):
        batch = context["plan"].batches[0]
        decisions = [{"claim_alias": alias, "verdict": "supported",
            "justification": "Synthetic evidence-bound support.",
            "evidence_aliases": [next(iter(permission.evidence_aliases))]}
            for alias, permission in zip(batch.claim_aliases, batch.claim_permissions, strict=True)]
        return _groq_json_response({"decisions": decisions})
    registration = _mock_groq_registration(handler, name="legacy-cross-paper-finalization")
    plan = plan_verification_batches(persistence,
        ResearchScope(workspace_id="w", paper_ids=(selected[0].paper_id,)), selected,
        registration=registration, limits=_default_limits(), aggregate_token_budget=200_000)
    context["plan"] = plan
    scheduler, verifier = _build_scheduler_and_workflow(repo, _VerificationConsent(), (registration,))
    verified = asyncio.run(verifier.execute(plan, authorization_expires_at=500.0))
    scheduler.release_executor()
    claim_result = next(item.result_id for item in verified.candidate_results if item.result_id)
    persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
        reservation_id="2" * 64, result_id=claim_result, role="claim_verification",
        paper_ids=(selected[0].paper_id,))
    snapshot = build_verified_finalization(persistence, workflow)
    coverage = next(item for item in snapshot.finding_coverage if item.claim_result_id == claim_result)
    assert coverage.scientific_outcome == "supported" and not coverage.eligible_for_conclusion
    assert not snapshot.findings and snapshot.status == "abstained"


def test_supported_premises_do_not_promote_unassessed_explicit_relationship(tmp_path):
    from test_relationship_verification import (_relationship_input, _supported_two_paper_fixture,
        _default_limits, _mock_groq_registration, _VerificationConsent)
    from scholarlens.core.analysis_workflow import open_saved_analysis_group
    from scholarlens.core.relationship_verification import plan_relationship_batches
    from scholarlens.core.research_scheduler import ProviderRateLimit, ResearchInferenceScheduler
    from scholarlens.core.verified_workflow import (build_verified_finalization,
        register_relationship_proposition)
    repo, persistence, _scheduler, _claim_registration, claim_ids, _claim_calls = (
        _supported_two_paper_fixture(tmp_path))
    from scholarlens.core.verification_workflow import open_saved_verification_claim
    saved_claims = [open_saved_verification_claim(persistence, "w", result_id) for result_id in claim_ids]
    candidates = {item.candidate.candidate_id: item.candidate for item in saved_claims}
    parent_ids = tuple(dict.fromkeys(item.candidate.parent_result_id for item in saved_claims))
    saved_parents = [open_saved_analysis_group(persistence, "w", result_id) for result_id in parent_ids]
    group_names = tuple(dict.fromkeys(item.group_name for item in saved_parents))
    workflow = VerifiedWorkflowContract.build(workflow_type="verified_analysis", workspace_id="w",
        paper_ids=("p1", "p2"), original_input={"paper_ids": ("p1", "p2"), "group_names": group_names},
        contract_versions=(ContractVersionBinding(name="structured_analysis", version="structured-paper-analysis-v1"),
            ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1"),
            ContractVersionBinding(name="relationship_verification", version="multimodal-relationship-plan-v2")),
        token_ceiling=500_000, request_ceiling=10)
    create_verified_workflow(persistence, workflow)
    for ordinal, parent in enumerate(saved_parents):
        persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
            reservation_id=f"{20 + ordinal:064x}", result_id=parent.result_id, role="analysis_group",
            paper_ids=(parent.paper_id,))
    for ordinal, saved in enumerate(saved_claims):
        persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
            reservation_id=f"{30 + ordinal:064x}", result_id=saved.result_id,
            role="claim_verification", paper_ids=(saved.candidate.paper_id,))
    proposition_input = _relationship_input(tuple(claim_ids))
    relationship_registration = _mock_groq_registration(lambda _request: None, name="finalization-no-assessment")
    relationship_scheduler = ResearchInferenceScheduler(repository=repo,
        consent_provider=_VerificationConsent(), registrations=(relationship_registration,),
        rate_limits={"groq": ProviderRateLimit(max_requests=20, window_seconds=60,
            max_reserved_tokens=500_000)}, dispatch_enabled=False, clock=lambda: 100.0,
        sleep=lambda _delay: asyncio.sleep(0))
    plan = plan_relationship_batches(persistence=persistence, workspace_id="w",
        candidates=(proposition_input,), configuration_identity=relationship_registration.configuration_identity,
        scheduler=relationship_scheduler, limits=_default_limits(), aggregate_token_budget=100_000)
    proposition = plan.outcomes[0].candidate
    register_relationship_proposition(persistence, workflow, proposition)
    snapshot = build_verified_finalization(persistence, workflow)
    assert len(snapshot.findings) == 2
    assert snapshot.relationships == ()
    assert snapshot.relationship_coverage[0].scientific_outcome == "unverified"
    assert not snapshot.relationship_coverage[0].eligible_for_conclusion
    assert snapshot.status == "partial"


def test_finalization_reopens_supported_withheld_unsupported_and_insufficient_relationships(tmp_path):
    from test_relationship_verification import (_supported_two_paper_fixture, _mock_groq_registration,
        _default_limits, _RelationshipConsent, _build_relationship_scheduler_and_workflow,
        _json_response, _valid_decision)
    from scholarlens.core.analysis_workflow import open_saved_analysis_group
    from scholarlens.core.relationship_verification import (RelationshipCandidateInput,
        RelationshipProposition, plan_relationship_batches)
    from scholarlens.core.verification_workflow import open_saved_verification_claim
    from scholarlens.core.verified_workflow import (build_verified_finalization,
        persist_verified_finalization, register_relationship_proposition)
    repo, persistence, _claim_scheduler, _claim_reg, claim_ids, claim_calls = (
        _supported_two_paper_fixture(tmp_path))
    saved_claims = [open_saved_verification_claim(persistence, "w", result_id) for result_id in claim_ids]
    parent_ids = tuple(dict.fromkeys(item.candidate.parent_result_id for item in saved_claims))
    saved_parents = [open_saved_analysis_group(persistence, "w", result_id) for result_id in parent_ids]
    group_names = tuple(dict.fromkeys(item.group_name for item in saved_parents))
    workflow = VerifiedWorkflowContract.build(workflow_type="verified_analysis", workspace_id="w",
        paper_ids=("p1", "p2"), original_input={"paper_ids": ("p1", "p2"), "group_names": group_names},
        contract_versions=(ContractVersionBinding(name="structured_analysis", version="structured-paper-analysis-v1"),
            ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1"),
            ContractVersionBinding(name="relationship_verification", version="multimodal-relationship-plan-v2")),
        token_ceiling=700_000, request_ceiling=10)
    create_verified_workflow(persistence, workflow)
    for ordinal, parent in enumerate(saved_parents):
        persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
            reservation_id=f"{40 + ordinal:064x}", result_id=parent.result_id, role="analysis_group",
            paper_ids=(parent.paper_id,))
    for ordinal, saved in enumerate(saved_claims):
        persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
            reservation_id=f"{50 + ordinal:064x}", result_id=saved.result_id,
            role="claim_verification", paper_ids=(saved.candidate.paper_id,))
    requests = (
        RelationshipCandidateInput(premise_result_ids=claim_ids[:2], proposition=RelationshipProposition(
            kind="agreement", text="Both papers support the scoped outcome.", scientific_scope="Primary outcome.",
            material_dimensions=("scope",))),
        RelationshipCandidateInput(premise_result_ids=(claim_ids[0], claim_ids[1]), proposition=RelationshipProposition(
            kind="disagreement", text="The papers disagree on the outcome.", scientific_scope="Primary outcome.",
            material_dimensions=("scope",))),
        RelationshipCandidateInput(premise_result_ids=claim_ids[:2], proposition=RelationshipProposition(
            kind="agreement", text="The evidence establishes a complete agreement.", scientific_scope="Primary outcome.",
            material_dimensions=("scope",))),
        RelationshipCandidateInput(premise_result_ids=claim_ids[:2], proposition=RelationshipProposition(
            kind="superiority", text="One method is superior.", scientific_scope="Primary outcome.",
            material_dimensions=("task", "dataset", "metric", "experimental_conditions", "scope"))),
    )
    calls, plan_box = [], {}
    def handler(request):
        calls.append(request)
        batch = plan_box["plan"].batches[0]
        aliases = {alias: tuple(sorted({evidence for permission in batch.permissions
            if permission.relationship_alias == alias for evidence in permission.permitted_aliases}))
            for alias in batch.relationship_aliases}
        supported = _valid_decision(batch.relationship_aliases[0], aliases[batch.relationship_aliases[0]])
        unsupported = _valid_decision(batch.relationship_aliases[1], aliases[batch.relationship_aliases[1]])
        unsupported.update(verdict="unsupported", justification="The evidence rejects this proposition.")
        insufficient = _valid_decision(batch.relationship_aliases[2], aliases[batch.relationship_aliases[2]])
        insufficient.update(verdict="insufficient_evidence", justification="Evidence is insufficient.", evidence_aliases=[])
        withheld = _valid_decision(batch.relationship_aliases[3], aliases[batch.relationship_aliases[3]])
        return _json_response({"decisions": [supported, unsupported, insufficient, withheld]})
    registration = _mock_groq_registration(handler, name="verified-finalization-relations")
    scheduler, relationship_workflow = _build_relationship_scheduler_and_workflow(
        repo, _RelationshipConsent(), (registration,), dispatch_enabled=True)
    plan = plan_relationship_batches(persistence=persistence, workspace_id="w", candidates=requests,
        configuration_identity=registration.configuration_identity, scheduler=scheduler,
        limits=_default_limits(), aggregate_token_budget=300_000, paper_ids=("p1", "p2"))
    plan_box["plan"] = plan
    for item in plan.outcomes:
        register_relationship_proposition(persistence, workflow, item.candidate)
    verified = asyncio.run(relationship_workflow.execute(plan, authorization_expires_at=500.0))
    assert verified.status == "completed" and len(calls) == 1
    for ordinal, result in enumerate(verified.candidate_results):
        assert result.result_id is not None
        persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
            reservation_id=f"{60 + ordinal:064x}", result_id=result.result_id,
            role="relationship_verification", paper_ids=result.candidate.paper_ids)
    scheduler.release_executor()
    consumed_calls = len(calls) + len(claim_calls)
    snapshot = build_verified_finalization(persistence, workflow)
    assert len(snapshot.relationships) == 1
    outcomes = {item.candidate.proposition.text: (item.scientific_outcome, item.eligible_for_conclusion)
        for item in snapshot.relationship_coverage}
    assert outcomes == {
        "Both papers support the scoped outcome.": ("supported", True),
        "The papers disagree on the outcome.": ("unsupported", False),
        "The evidence establishes a complete agreement.": ("insufficient_evidence", False),
        "One method is superior.": ("withheld", False),
    }
    finalized = persist_verified_finalization(persistence, workflow, snapshot)
    assert open_finalized_workflow_result(persistence, "w", finalized.result_id) == snapshot
    assert len(calls) + len(claim_calls) == consumed_calls

    # A completely rehashed supported assessment with authentic attempt provenance
    # is rejected by the finalizer's authoritative relationship reopener.
    from test_relationship_verification import _digest
    unsupported_item = next(item for item in verified.candidate_results if item.verdict == "unsupported")
    original_id = unsupported_item.result_id
    stored, provenance = persistence.load_result("w", original_id)
    forged_payload = json.loads(json.dumps(stored.result))
    forged_assessment = dict(forged_payload["assessment"])
    forged_assessment["verdict"] = "supported"
    forged_assessment["eligible_supported"] = True
    forged_assessment["decision_identity"] = _digest({key: value for key, value in forged_assessment.items()
        if key != "decision_identity"})
    forged_payload["verdict"] = "supported"
    forged_payload["eligible_supported"] = True
    forged_payload["assessment"] = forged_assessment
    forged = ResearchResultContract.build(workspace_id="w", operation_id=stored.operation_id,
        stage_id=stored.stage_id, manifest_id=stored.manifest_id, transport_outcome="succeeded",
        application_validation="valid", semantic_verification="supported", result=forged_payload,
        created_at_utc=stored.created_at_utc)
    forged_dependencies = tuple(ResearchResultDependency.build(workspace_id="w", result_id=forged.result_id,
        dependency_number=index, dependency_kind="result", dependency_role="required_premise",
        target_result_id=premise.result_id) for index, premise in enumerate(unsupported_item.candidate.premises))
    persistence.save_result_bundle(forged, forged_dependencies,
        provenance=ResearchResultProvenance.build(workspace_id="w", result_id=forged.result_id,
            operation_id=stored.operation_id, stage_id=stored.stage_id, kind="inference_attempt",
            attempt_id=provenance.attempt_id))
    with persistence.database.transaction() as connection:
        connection.execute("DELETE FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? AND role=? AND result_id=?",
            ("w", workflow.workflow_id, "relationship_verification", original_id))
    persistence.bind_historical_workflow_result(workspace_id="w", workflow_id=workflow.workflow_id,
        reservation_id="7" * 64, result_id=forged.result_id, role="relationship_verification",
        paper_ids=unsupported_item.candidate.paper_ids)
    with pytest.raises(ValueError, match="differs from revalidated provider response"):
        build_verified_finalization(persistence, workflow)
    assert open_finalized_workflow_result(persistence, "w", finalized.result_id) == snapshot
    assert len(calls) + len(claim_calls) == consumed_calls


def test_finalization_persistence_rolls_back_all_records_on_revision_failure(tmp_path):
    from scholarlens.core.verified_workflow import build_verified_finalization, persist_verified_finalization
    persistence, workflow, _parents, _candidates, _selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=1))
    snapshot = build_verified_finalization(persistence, workflow)
    with persistence.database.connection() as connection:
        before_results = connection.execute("SELECT count(*) FROM research_results").fetchone()[0]
        before_dependencies = connection.execute("SELECT count(*) FROM research_result_dependencies").fetchone()[0]
    with persistence.database.transaction() as connection:
        connection.execute("CREATE TRIGGER fail_finalization BEFORE INSERT ON research_workflow_finalizations "
            "BEGIN SELECT RAISE(ABORT, 'synthetic finalization abort'); END")
    with pytest.raises(sqlite3.IntegrityError, match="synthetic finalization abort"):
        persist_verified_finalization(persistence, workflow, snapshot)
    with persistence.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_workflow_finalizations WHERE workflow_id=?",
            (workflow.workflow_id,)).fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM research_results").fetchone()[0] == before_results
        assert connection.execute("SELECT count(*) FROM research_result_dependencies").fetchone()[0] == before_dependencies
    with persistence.database.transaction() as connection:
        connection.execute("DROP TRIGGER fail_finalization")


def test_historical_revision_dependency_tampering_fails_closed_without_inference(tmp_path):
    from scholarlens.core.verified_workflow import build_verified_finalization, persist_verified_finalization
    persistence, workflow, _parents, _candidates, _selected, calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=1))
    snapshot = build_verified_finalization(persistence, workflow)
    result = persist_verified_finalization(persistence, workflow, snapshot)
    before = len(calls)
    with persistence.database.transaction() as connection:
        connection.execute("DELETE FROM research_result_dependencies WHERE workspace_id=? AND result_id=? "
            "AND dependency_number=0", ("w", result.result_id))
    with pytest.raises(PersistenceValidationError, match="dependencies"):
        open_finalized_workflow_result(persistence, "w", result.result_id)
    assert len(calls) == before


def test_historical_revision_fails_when_supported_claim_dependency_is_missing(tmp_path):
    from scholarlens.core.verified_workflow import build_verified_finalization, persist_verified_finalization
    persistence, workflow, _parents, _candidates, _selected, calls, claim_ids, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=1))
    snapshot = build_verified_finalization(persistence, workflow)
    result = persist_verified_finalization(persistence, workflow, snapshot)
    with persistence.database.transaction() as connection:
        connection.execute("DELETE FROM research_result_dependencies WHERE workspace_id=? AND result_id=?",
            ("w", claim_ids[0]))
    before = len(calls)
    with pytest.raises((ValueError, PersistenceValidationError)):
        open_finalized_workflow_result(persistence, "w", result.result_id)
    assert len(calls) == before


def test_finalization_revalidates_dependency_changes_not_reflected_in_workflow_version(tmp_path, monkeypatch):
    from scholarlens.core.verified_workflow import build_verified_finalization, persist_verified_finalization
    persistence, workflow, _parents, _candidates, _selected, _calls, claim_ids, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=1))
    snapshot = build_verified_finalization(persistence, workflow)
    version_before = persistence.workflow_record("w", workflow.workflow_id)["state_version"]
    original_save = persistence.save_verified_finalization
    def delete_claim_dependency_then_save(**kwargs):
        with persistence.database.transaction() as connection:
            connection.execute("DELETE FROM research_result_dependencies WHERE workspace_id=? AND result_id=?",
                ("w", claim_ids[0]))
        return original_save(**kwargs)
    monkeypatch.setattr(persistence, "save_verified_finalization", delete_claim_dependency_then_save)
    with pytest.raises((ValueError, PersistenceValidationError)):
        persist_verified_finalization(persistence, workflow, snapshot)
    assert persistence.workflow_record("w", workflow.workflow_id)["state_version"] == version_before
    with persistence.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_workflow_finalizations WHERE workflow_id=?",
            (workflow.workflow_id,)).fetchone()[0] == 0


def test_concurrent_identical_finalization_attempts_converge_on_one_revision(tmp_path):
    from scholarlens.storage.assets import AssetStore
    from scholarlens.storage.database import SQLiteDatabase
    from scholarlens.storage.repository import LocalRepository
    from scholarlens.core.verified_workflow import build_verified_finalization, persist_verified_finalization
    persistence, workflow, _parents, _candidates, _selected, _calls, _claims, _verify_one = (
        _authoritative_analysis_fixture(tmp_path, selected_count=1))
    snapshot = build_verified_finalization(persistence, workflow)
    peer = ResearchPersistence(LocalRepository(SQLiteDatabase(persistence.repository.database.path),
        AssetStore(persistence.repository.assets.root)))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = tuple(pool.map(lambda target: persist_verified_finalization(target, workflow, snapshot),
            (persistence, peer)))
    assert results[0].result_id == results[1].result_id
    with persistence.database.connection() as connection:
        rows = connection.execute("SELECT result_id,revision FROM research_workflow_finalizations WHERE workflow_id=?",
            (workflow.workflow_id,)).fetchall()
    assert [(row["result_id"], row["revision"]) for row in rows] == [(results[0].result_id, 1)]


def test_missing_usage_keeps_estimate_and_provider_overrun_blocks_workflow(tmp_path):
    persistence, workflow, _operation_id, calls, _result = _dispatch_workflow(tmp_path, usage="missing")
    assert len(calls) == 1
    state = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    with persistence.database.connection() as connection:
        attempt = connection.execute("SELECT estimated_tokens,actual_tokens,usage_reliable FROM research_workflow_attempts WHERE workspace_id=? AND workflow_id=?",
            (workflow.workspace_id, workflow.workflow_id)).fetchone()
    assert state.budget.tokens_consumed == attempt["estimated_tokens"]
    assert (attempt["actual_tokens"], attempt["usage_reliable"]) == (None, 0)

    persistence2, workflow2, _operation2, calls2, _result2 = _dispatch_workflow(tmp_path / "overrun",
        usage="overrun", workflow_ceiling=100_000)
    assert len(calls2) == 1
    state2 = load_verified_workflow(persistence2, workflow2.workspace_id, workflow2.workflow_id)
    assert state2.budget.budget_overrun is True
    assert state2.budget.tokens_consumed == 200_000
    with pytest.raises(PersistenceValidationError, match="budget ceiling"):
        _reserve(persistence2, workflow2, "9", tokens=1)


def test_unknown_remote_outcome_keeps_request_and_token_charge(tmp_path):
    persistence, workflow, _operation_id, calls, _result = _dispatch_workflow(tmp_path, usage="unknown")
    assert len(calls) == 1
    state = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    with persistence.database.connection() as connection:
        attempt = connection.execute("SELECT estimated_tokens,actual_tokens,usage_reliable,outcome FROM research_workflow_attempts WHERE workspace_id=? AND workflow_id=?",
            (workflow.workspace_id, workflow.workflow_id)).fetchone()
        reservation = connection.execute("SELECT state,requests_charged,tokens_charged FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=?",
            (workflow.workspace_id, workflow.workflow_id)).fetchone()
    assert (attempt["actual_tokens"], attempt["usage_reliable"], attempt["outcome"]) == (None, 0, "outcome_unknown")
    assert state.budget.tokens_consumed == attempt["estimated_tokens"]
    assert state.budget.request_attempts == 1
    assert (reservation["state"], reservation["requests_charged"], reservation["tokens_charged"]) == (
        "unknown", 1, attempt["estimated_tokens"])


def test_unknown_remote_outcome_uses_reported_usage_as_conservative_minimum(tmp_path):
    persistence, workflow, _operation_id, calls, _result = _dispatch_workflow(tmp_path,
        usage="unknown_with_usage", workflow_ceiling=100_000)
    assert len(calls) == 1
    state = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    with persistence.database.connection() as connection:
        attempt = connection.execute("SELECT estimated_tokens,actual_tokens,usage_reliable,outcome FROM research_workflow_attempts WHERE workspace_id=? AND workflow_id=?",
            (workflow.workspace_id, workflow.workflow_id)).fetchone()
    assert (attempt["actual_tokens"], attempt["usage_reliable"], attempt["outcome"]) == (
        200_000, 1, "outcome_unknown")
    assert state.budget.tokens_consumed == max(attempt["estimated_tokens"], 200_000)
    assert state.budget.budget_overrun


def test_workflow_completion_reconciliation_is_idempotent(tmp_path):
    persistence, workflow, operation_id, _calls, _result = _dispatch_workflow(tmp_path)
    with persistence.database.connection() as connection:
        row = connection.execute("SELECT attempt_id FROM research_workflow_attempts WHERE workspace_id=? AND workflow_id=?",
            (workflow.workspace_id, workflow.workflow_id)).fetchone()
    outcome = persistence.load_attempt_outcome(workflow.workspace_id, row["attempt_id"])
    response = persistence.load_attempt_response(workflow.workspace_id, row["attempt_id"])
    before = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    result = persistence.checkpoint_dispatch_completion(outcome=outcome, response=response,
        operation_id=operation_id, stage_id="generate", expected_operation_version=0,
        expected_stage_version=0, operation_state="completed", now_utc=outcome.completed_at_utc)
    after = load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)
    assert after.budget == before.budget
    assert result[2] >= 0


def test_f7_existing_snapshot_serialization_excludes_synthesis_payload(tmp_path):
    from scholarlens.core.verified_workflow import build_verified_finalization, VerifiedFinalizationSnapshot, _snapshot_semantic_identity
    persistence, workflow, *_ = _authoritative_analysis_fixture(tmp_path, selected_count=1)
    snapshot = build_verified_finalization(persistence, workflow)
    assert "synthesis" not in snapshot.model_dump(mode="json")
    assert "synthesis" not in snapshot.model_dump(mode="python")
    reopened = VerifiedFinalizationSnapshot.model_validate_json(snapshot.model_dump_json())
    assert reopened == snapshot
    assert _snapshot_semantic_identity(reopened) == snapshot.semantic_identity
