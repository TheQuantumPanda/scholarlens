import asyncio
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from dataclasses import replace

import httpx
import pytest

from scholarlens.adapters.groq import (GroqClient, GroqConfig, GroqGenerationError,
    groq_configuration_identity, groq_research_registration, prepare_groq_payload)
from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile, PreparedOutboundPayload
from scholarlens.core.inference import EvidenceText, InferenceSettings, PreparedInferenceRequest, serialize_manifest_request
from scholarlens.core.research_scheduler import (CapacityError, ConsentConfirmation, OperationAuthorization,
    DispatchApproval, ProviderRateLimit, QuotaError, ResearchInferenceScheduler, StagePermission,
    StageRequestInputs, TrustedStageRequestBuilder, manifest_permissions, representation_permission)
from scholarlens.storage.repository import PersistenceValidationError
from test_typed_research_inference import SCHEMA, _Consent, _ok, _prepared
from test_typed_research_inference import _client as client_factory


def _profile(client, *, context=100_000):
    return ModelCapabilityProfile(profile_id="scheduler-test", version="v1", model_id=client.config.model,
        supports_images=client.config.model == "qwen/qwen3.8-27b", context_tokens=context,
        max_completion_tokens=4096, max_payload_bytes=2_000_000, max_images=10,
        max_image_bytes=1_000_000, max_encoded_image_bytes=2_000_000)


def _policy():
    return AccountingPolicy(policy_id="scheduler-test", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)


def _authorization(manifest, request, client, profile, policy, *, budget=100_000, expires=10_000,
                   stages=("generate",)):
    evidence, representations, links = manifest_permissions(manifest, request.selected_aliases)
    payload_identity = prepare_groq_payload(request, client.config).payload_identity
    return OperationAuthorization(purpose="synthetic authorized operation", workspace_id=manifest.scope.workspace_id,
        paper_ids=manifest.scope.paper_ids, permitted_evidence_ids=evidence,
        permitted_representations=representations, permitted_caption_relationships=links,
        stages=tuple(StagePermission(stage=stage, provider_id="groq",
            model_configuration_identity=groq_configuration_identity(client.config),
            capability_profile_identity=profile.identity, accounting_policy_identity=policy.identity,
            initial_request_identity=request.request_identity, initial_payload_identity=payload_identity)
            for stage in stages),
        max_request_attempts=5, max_reserved_tokens=budget, expires_at=expires)


def _scheduler(repo, client, profile, policy, *, consent=None, clock=lambda: 1.0, sleep=None,
               request_limit=10, token_limit=100_000, window=60, enabled=True, registration=None):
    reg = registration or groq_research_registration(client, profile=profile, policy=policy)
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent or _Consent(),
        registrations=(reg,), rate_limits={"groq": ProviderRateLimit(window_seconds=window,
            max_requests=request_limit, max_reserved_tokens=token_limit)}, dispatch_enabled=enabled,
        clock=clock, sleep=sleep or _nothing_to_wait)
    return scheduler, reg


async def _nothing_to_wait(_seconds):
    raise AssertionError("unexpected quota wait")


def _manifest_and_request(tmp_path):
    return _prepared(tmp_path)


def test_unauthorized_and_default_disabled_dispatch_make_zero_transport_calls(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()

    class Deny:
        async def obtain_consent(self, _authorization):
            return None

    scheduler, _ = _scheduler(repo, client, profile, policy, consent=Deny())
    auth = _authorization(manifest, request, client, profile, policy)
    with pytest.raises(PermissionError, match="not authorized"):
        asyncio.run(scheduler.authorize_operation(auth))
    disabled_client = client_factory(lambda req: calls.append(req) or _ok(req))
    disabled, _ = _scheduler(repo, disabled_client, _profile(disabled_client), policy, enabled=False)
    disabled_auth = _authorization(manifest, request, disabled_client, _profile(disabled_client), policy)
    operation = asyncio.run(disabled.authorize_operation(disabled_auth))
    with pytest.raises(PermissionError, match="disabled"):
        asyncio.run(disabled.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert calls == []


def test_consent_receipt_cannot_be_replayed_for_a_second_operation(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    receipt = ConsentConfirmation(authorization_identity="0" * 64, receipt_id="one-time-receipt-0001")

    class ReplayingConsent:
        async def obtain_consent(self, authorization):
            return receipt.model_copy(update={"authorization_identity": authorization.identity})

    scheduler, _ = _scheduler(repo, client, profile, policy, consent=ReplayingConsent())
    authorization = _authorization(manifest, request, client, profile, policy)
    asyncio.run(scheduler.authorize_operation(authorization))
    with pytest.raises(PermissionError, match="already been used"):
        asyncio.run(scheduler.authorize_operation(authorization))
    restarted_client = client_factory(lambda req: calls.append(req) or _ok(req))
    restarted = ResearchInferenceScheduler(repository=repo, consent_provider=ReplayingConsent(),
        registrations=(groq_research_registration(restarted_client, profile=_profile(restarted_client), policy=policy),),
        rate_limits={"groq": ProviderRateLimit(
            window_seconds=60, max_requests=10, max_reserved_tokens=100_000)}, dispatch_enabled=True,
        clock=lambda: 1.0, sleep=_nothing_to_wait)
    with pytest.raises(PermissionError, match="durable authorization"):
        asyncio.run(restarted.authorize_operation(authorization))
    assert calls == []


def test_authorization_checkpoint_rollback_never_registers_or_dispatches(tmp_path, monkeypatch):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    monkeypatch.setattr(scheduler._persistence, "save_authorized_operation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("authorization transaction failed")))
    with pytest.raises(PermissionError, match="durable authorization"):
        asyncio.run(scheduler.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    assert not scheduler._operations and calls == []
    with repo.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_authorizations").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM research_operations").fetchone()[0] == 0


def test_durable_stop_uses_state_version_guard(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    client = client_factory(lambda req: _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    scheduler.cancel(operation)
    from scholarlens.storage.repository import PersistenceValidationError
    with pytest.raises(PersistenceValidationError, match="state transition"):
        scheduler._persistence.request_operation_stop("w", operation, kind="cancel",
            expected_state_version=1, now_utc=scheduler._durable_time())


def test_rejects_fabricated_manifest_and_rehashed_tampered_request(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    auth = _authorization(manifest, request, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(auth))

    _foreign_repo, altered, fake_request = _prepared(tmp_path / "foreign")
    with pytest.raises(Exception):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=altered, request=fake_request))

    parts = list(request.messages[0].content)
    text_index = next(i for i, part in enumerate(parts) if isinstance(part, EvidenceText))
    parts[text_index] = parts[text_index].model_copy(update={"text": "tampered but rehashed"})
    messages = (request.messages[0].model_copy(update={"content": tuple(parts)}),)
    from scholarlens.core.inference import compute_request_identity
    new_identity = compute_request_identity(request.manifest_id, request.selected_aliases,
        request.paper_attributions, request.settings, messages, request.response_schema_json)
    forged_request = request.model_copy(update={"messages": messages, "request_identity": new_identity})
    with pytest.raises(ValueError, match="authoritative manifest serialization"):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=forged_request))
    assert calls == []


def test_rejects_changed_payload_and_authorization_profile_substitution(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    base_registration = groq_research_registration(client, profile=profile, policy=policy)
    original_prepare = base_registration.prepare_payload

    def changed_payload(prepared):
        payload = original_prepare(prepared)
        body = payload.body.replace(b"Inspect only", b"Inspect ONLY")
        return PreparedOutboundPayload(payload_version=payload.payload_version, body=body,
                                       payload_identity=hashlib.sha256(body).hexdigest())

    registration = replace(base_registration, prepare_payload=changed_payload)
    scheduler, _ = _scheduler(repo, client, profile, policy, registration=registration)
    auth = _authorization(manifest, request, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(auth))
    with pytest.raises(PermissionError, match="payload identity"):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert calls == []
    assert scheduler.operation_state(operation).reserved_tokens == 0
    assert scheduler._events["groq"] == []

    other_profile = profile.model_copy(update={"version": "unapproved"})
    with pytest.raises(PermissionError, match="profile"):
        asyncio.run(scheduler.authorize_operation(_authorization(manifest, request, client,
            other_profile, policy)))


@pytest.mark.parametrize("changed_schema", [False, True])
def test_known_initial_request_rejects_prompt_or_schema_substitution(tmp_path, changed_schema):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy)))
    altered = serialize_manifest_request(manifest, selected_aliases=request.selected_aliases,
        prompt="Substituted verifier prompt" if not changed_schema else "Inspect only the selected evidence.",
        settings=request.settings, response_schema={"type": "object", "properties": {"changed": {"type": "boolean"}},
            "required": ["changed"], "additionalProperties": False} if changed_schema else SCHEMA)
    with pytest.raises(PermissionError, match="initial request identity"):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=altered))
    assert calls == []


def test_source_assets_are_revalidated_after_quota_wait(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls, current = [], [40.0]
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    image_source = next(item for item in manifest.sources if item.evidence.modality == "figure")
    asset_path = repo.resolve_snapshot_asset("w", image_source.binding.snapshot_id, image_source.evidence.crop)

    async def corrupt_after_wait(duration):
        current[0] += duration
        asset_path.write_bytes(b"tampered crop")

    scheduler, _ = _scheduler(repo, client, profile, policy, clock=lambda: current[0],
        request_limit=1, window=5, sleep=corrupt_after_wait)
    auth = _authorization(manifest, request, client, profile, policy)
    first, second = [asyncio.run(scheduler.authorize_operation(auth)) for _ in range(2)]
    asyncio.run(scheduler.dispatch(operation_id=first, stage="generate", manifest=manifest, request=request))
    assert len(scheduler._events["groq"]) == 1
    with pytest.raises(Exception):
        asyncio.run(scheduler.dispatch(operation_id=second, stage="generate", manifest=manifest, request=request))
    assert len(calls) == 1
    assert scheduler.operation_state(second).request_attempts == 0
    assert scheduler.operation_state(second).reserved_tokens == 0
    assert scheduler._events["groq"] == []  # first event expired; the rejected request added none


def test_cancellation_after_reservation_but_before_permit_refunds_and_cleans_pending(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    original = groq_research_registration(client, profile=profile, policy=policy)
    scheduler_box, operation_box = [], []

    async def cancel_before_permit(prepared, payload, accounting, approval):
        scheduler_box[0].cancel(operation_box[0])
        return await client.generate_typed(prepared, payload=payload, accounting=accounting, approval=approval)

    scheduler, _ = _scheduler(repo, client, profile, policy,
        registration=replace(original, dispatch=cancel_before_permit))
    scheduler_box.append(scheduler)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy)))
    operation_box.append(operation)
    with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    state = scheduler.operation_state(operation)
    assert state.state == "cancelled" and state.request_attempts == 0 and state.reserved_tokens == 0
    assert scheduler._pending_approvals == {} and scheduler._events["groq"] == []
    assert scheduler._persistence.load_stage("w", operation, "generate")[1].state == "skipped"
    assert calls == []


def test_asyncio_cancelled_error_before_permit_cleans_pending_and_refunds(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    original = groq_research_registration(client, profile=profile, policy=policy)

    async def cancelled_transport(_request, _payload, _accounting, _approval):
        raise asyncio.CancelledError

    scheduler, _ = _scheduler(repo, client, profile, policy,
        registration=replace(original, dispatch=cancelled_transport))
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy)))
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    state = scheduler.operation_state(operation)
    assert state.state == "cancelled" and state.request_attempts == 0 and state.reserved_tokens == 0
    assert scheduler._pending_approvals == {} and scheduler._events["groq"] == []
    assert calls == []


@pytest.mark.parametrize("state", ["expired", "revoked", "cancelled"])
def test_expired_revoked_and_cancelled_authorizations_never_dispatch(tmp_path, state):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    current = [10.0]
    scheduler, _ = _scheduler(repo, client, profile, policy, clock=lambda: current[0])
    auth = _authorization(manifest, request, client, profile, policy, expires=11 if state == "expired" else 100)
    operation = asyncio.run(scheduler.authorize_operation(auth))
    if state == "revoked":
        scheduler.revoke(operation)
    elif state == "cancelled":
        scheduler.cancel(operation)
    elif state == "expired":
        current[0] = 11
    with pytest.raises(PermissionError):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert scheduler.operation_state(operation).state == state
    assert scheduler._persistence.load_stage("w", operation, "generate")[1].state == "skipped"
    assert calls == []


def test_capacity_failure_and_cumulative_operation_budget_are_reserved_atomically(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    policy = _policy()
    too_small_profile = _profile(client, context=1)
    scheduler, _ = _scheduler(repo, client, too_small_profile, policy)
    op = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request, client,
        too_small_profile, policy)))
    with pytest.raises(CapacityError):
        asyncio.run(scheduler.dispatch(operation_id=op, stage="generate", manifest=manifest, request=request))
    assert scheduler.operation_state(op).request_attempts == 0
    assert scheduler.operation_state(op).reserved_tokens == 0
    scheduler.release_executor()

    budget_client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile = _profile(budget_client)
    scheduler, _ = _scheduler(repo, budget_client, profile, policy)
    accounting_reservation = account_for(budget_client, request, profile, policy)
    single = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request, budget_client,
        profile, policy, budget=accounting_reservation)))
    assert asyncio.run(scheduler.dispatch(operation_id=single, stage="generate", manifest=manifest, request=request))
    assert scheduler.operation_state(single).reserved_tokens == 25  # validated request-scoped provider usage
    cached = asyncio.run(scheduler.dispatch(operation_id=single, stage="generate", manifest=manifest, request=request))
    assert cached == scheduler.completed_response(single, "generate")
    assert len(calls) == 1


def test_authorized_attempt_limit_is_cumulative_and_never_retries_automatically(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    authorization = _authorization(manifest, request, client, profile, policy)
    authorization = authorization.model_copy(update={"max_request_attempts": 1})
    operation = asyncio.run(scheduler.authorize_operation(authorization))
    asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest,
        request=request)) == scheduler.completed_response(operation, "generate")
    assert len(calls) == 1
    assert scheduler.operation_state(operation).request_attempts == 1


def account_for(client, request, profile, policy):
    from scholarlens.adapters.groq import account_groq_request
    return account_groq_request(request, client.config, profile=profile, policy=policy).total_token_reservation


def test_approval_is_bound_and_cannot_be_replayed(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls, approvals = [], []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    original = groq_research_registration(client, profile=profile, policy=policy)

    async def capture(prepared, payload, accounting, approval):
        approvals.append((prepared, payload, accounting, approval))
        return await client.generate_typed(prepared, payload=payload, accounting=accounting, approval=approval)

    scheduler, _ = _scheduler(repo, client, profile, policy,
        registration=replace(original, dispatch=capture))
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy)))
    payload = prepare_groq_payload(request, client.config)
    from scholarlens.adapters.groq import account_groq_request
    accounting = account_groq_request(request, client.config, profile=profile, policy=policy)
    fake_approval = DispatchApproval(client._research_scheduler_id, groq_configuration_identity(client.config),
        operation, request.request_identity, payload.payload_identity, "0" * 64, "fake-reservation",
        lambda _approval: True,
        _seal=object())
    with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
        asyncio.run(client.generate_typed(request, payload=payload, accounting=accounting, approval=fake_approval))
    assert calls == []
    asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert len(calls) == 1
    prepared, payload, accounting, approval = approvals[0]
    with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
        asyncio.run(client.generate_typed(prepared, payload=payload, accounting=accounting, approval=approval))
    assert len(calls) == 1
    rogue = client_factory(lambda req: calls.append(req) or _ok(req))
    with pytest.raises(GroqGenerationError, match="scheduler_approval_required"):
        asyncio.run(rogue.generate_typed(prepared, payload=payload, accounting=accounting, approval=approval))
    assert asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest,
        request=request)) == scheduler.completed_response(operation, "generate")
    assert len(approvals) == 1
    assert len(calls) == 1


def test_stale_unconsumed_permit_is_cleaned_and_cannot_dispatch(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls, captured = [], []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    original = groq_research_registration(client, profile=profile, policy=policy)

    async def stop_before_transport(_request, _payload, _accounting, approval):
        captured.append(approval)
        raise RuntimeError("synthetic failure before permit consumption")

    scheduler, _ = _scheduler(repo, client, profile, policy,
        registration=replace(original, dispatch=stop_before_transport))
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy)))
    with pytest.raises(RuntimeError):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert scheduler.operation_state(operation).request_attempts == 0
    assert scheduler.operation_state(operation).reserved_tokens == 0
    payload = prepare_groq_payload(request, client.config)
    from scholarlens.adapters.groq import account_groq_request
    accounting = account_groq_request(request, client.config, profile=profile, policy=policy)
    with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
        asyncio.run(client.generate_typed(request, payload=payload, accounting=accounting, approval=captured[0]))
    assert calls == []


def test_rate_window_waits_to_exact_boundary_and_impossible_request_fails_fast(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls, current, waits = [], [20.0], []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy, clock=lambda: current[0], request_limit=1,
        window=5, sleep=lambda duration: _advance(current, waits, duration))
    auth = _authorization(manifest, request, client, profile, policy)
    op1 = asyncio.run(scheduler.authorize_operation(auth))
    op2 = asyncio.run(scheduler.authorize_operation(auth))
    asyncio.run(scheduler.dispatch(operation_id=op1, stage="generate", manifest=manifest, request=request))
    asyncio.run(scheduler.dispatch(operation_id=op2, stage="generate", manifest=manifest, request=request))
    assert waits == [5.0]
    assert current[0] == 25.0 and len(calls) == 2
    scheduler.release_executor()

    impossible_client = client_factory(lambda req: calls.append(req) or _ok(req))
    impossible_profile = _profile(impossible_client)
    impossible, _ = _scheduler(repo, impossible_client, impossible_profile, policy, clock=lambda: current[0],
        token_limit=1, window=5, sleep=_nothing_to_wait)
    op3 = asyncio.run(impossible.authorize_operation(_authorization(manifest, request, impossible_client,
        impossible_profile, policy)))
    with pytest.raises(QuotaError, match="exceeds_provider_token_window"):
        asyncio.run(impossible.dispatch(operation_id=op3, stage="generate", manifest=manifest, request=request))
    assert len(calls) == 2


async def _advance(current, waits, duration):
    waits.append(duration)
    current[0] += duration


@pytest.mark.parametrize("action,expected_state", [
    ("cancel", "cancelled"), ("revoke", "revoked"), ("expire", "expired")])
def test_cancellation_revocation_and_expiry_during_quota_wait_prevent_dispatch(tmp_path, action, expected_state):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls, current, scheduler_box, op2 = [], [30.0], [], [None]
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()

    async def update_authorization_during_wait(duration):
        current[0] += duration
        if action == "expire":
            current[0] = 35.0
        else:
            getattr(scheduler_box[0], action)(op2[0])

    scheduler, _ = _scheduler(repo, client, profile, policy, clock=lambda: current[0],
        request_limit=1, window=10, sleep=update_authorization_during_wait)
    scheduler_box.append(scheduler)
    auth = _authorization(manifest, request, client, profile, policy,
        expires=35 if action == "expire" else 100)
    op1 = asyncio.run(scheduler.authorize_operation(auth))
    op2[0] = asyncio.run(scheduler.authorize_operation(auth))
    asyncio.run(scheduler.dispatch(operation_id=op1, stage="generate", manifest=manifest, request=request))
    with pytest.raises(PermissionError):
        asyncio.run(scheduler.dispatch(operation_id=op2[0], stage="generate", manifest=manifest, request=request))
    assert scheduler.operation_state(op2[0]).state == expected_state
    assert scheduler.operation_state(op2[0]).request_attempts == 0
    assert scheduler.operation_state(op2[0]).reserved_tokens == 0
    assert len(calls) == 1


@pytest.mark.parametrize("action,expected_state", [("cancel", "cancelled"), ("revoke", "revoked")])
def test_cancel_or_revoke_during_active_inference_blocks_later_stages(tmp_path, action, expected_state):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy)))

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def handler(http_request):
            calls.append(http_request)
            entered.set()
            await release.wait()
            return _ok(http_request)

        await client._client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        running = asyncio.create_task(scheduler.dispatch(operation_id=operation, stage="generate",
            manifest=manifest, request=request))
        await entered.wait()
        getattr(scheduler, action)(operation)
        intermediate = scheduler.operation_state(operation)
        assert intermediate.state in {"cancel_requested", "revocation_requested"}
        assert getattr(intermediate, "cancellation_requested" if action == "cancel" else "revocation_requested")
        scheduler._persistence.claim_executor(scheduler._scheduler_id, now_utc=scheduler._durable_time())
        attempt_id = scheduler._operations[operation].last_attempt_id
        with repo.database.connection() as connection:
            assert connection.execute("SELECT count(*) FROM research_attempt_outcomes WHERE attempt_id=?",
                (attempt_id,)).fetchone()[0] == 0
        with pytest.raises(PermissionError, match="dispatch work is active"):
            scheduler.release_executor()
        with pytest.raises(PermissionError, match="recover while"):
            scheduler.recover_operations("w")
        release.set()
        await running
        assert scheduler.operation_state(operation).state == expected_state
        durable = scheduler._persistence.load_operation_state("w", operation)
        assert durable.cancellation_requested is (action == "cancel")
        assert durable.revocation_requested is (action == "revoke")
        with pytest.raises(PermissionError):
            await scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request)

    asyncio.run(scenario())
    assert len(calls) == 1
    assert scheduler.operation_state(operation).request_attempts == 1
    assert scheduler.operation_state(operation).reserved_tokens > 0
    scheduler.release_executor()
    recovered_client = client_factory(lambda req: calls.append(req) or _ok(req))
    recovered, _ = _scheduler(repo, recovered_client, _profile(recovered_client), policy)
    recovered.recover_operations("w")
    durable_after_restart = recovered.operation_state(operation)
    assert durable_after_restart.state == expected_state
    assert durable_after_restart.cancellation_requested is (action == "cancel")
    assert durable_after_restart.revocation_requested is (action == "revoke")
    recovered.release_executor()


def test_asyncio_cancellation_before_permit_refunds_unattempted_reservation(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls, current, waiting = [], [60.0], asyncio.Event()
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()

    async def cancellable_sleep(duration):
        waiting.set()
        await asyncio.Future()

    scheduler, _ = _scheduler(repo, client, profile, policy, clock=lambda: current[0],
        request_limit=1, window=10, sleep=cancellable_sleep)
    auth = _authorization(manifest, request, client, profile, policy)
    first, second = [asyncio.run(scheduler.authorize_operation(auth)) for _ in range(2)]

    async def scenario():
        await scheduler.dispatch(operation_id=first, stage="generate", manifest=manifest, request=request)
        blocked = asyncio.create_task(scheduler.dispatch(operation_id=second, stage="generate",
            manifest=manifest, request=request))
        await waiting.wait()
        blocked.cancel()
        with pytest.raises(asyncio.CancelledError):
            await blocked

    asyncio.run(scenario())
    state = scheduler.operation_state(second)
    assert state.state == "cancelled" and state.request_attempts == 0 and state.reserved_tokens == 0
    durable = scheduler._persistence.load_operation_state("w", second)
    assert durable.cancellation_requested and durable.state == "cancelled"
    assert scheduler._persistence.load_stage("w", second, "generate")[1].state == "skipped"
    assert len(calls) == 1


def test_asyncio_cancellation_after_permit_retains_unknown_attempt_reservation(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy)))

    async def scenario():
        entered = asyncio.Event()

        async def handler(http_request):
            calls.append(http_request)
            entered.set()
            await asyncio.Future()

        await client._client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        dispatch = asyncio.create_task(scheduler.dispatch(operation_id=operation, stage="generate",
            manifest=manifest, request=request))
        await entered.wait()
        dispatch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await dispatch

    asyncio.run(scenario())
    state = scheduler.operation_state(operation)
    assert state.state == "cancelled" and state.cancellation_requested
    assert state.latest_attempt_outcome == "outcome_unknown" and state.remote_outcome_unknown
    assert state.request_attempts == 1 and state.reserved_tokens > 0
    assert not scheduler._pending_approvals
    assert len(calls) == 1


def test_scheduler_serializes_concurrent_requests_across_two_registered_clients(tmp_path):
    repo, manifest, base = _manifest_and_request(tmp_path)
    text_alias = next(item.alias for item in manifest.aliases
        if any(rep.evidence_id == item.evidence_id and rep.modality == "text" for rep in manifest.representations))
    clients = [client_factory(lambda req: _ok(req), model=model) for model in
               ("qwen/qwen3.8-27b", "openai/gpt-oss-120b")]
    settings = [InferenceSettings(model_id=client.config.model, temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict") for client in clients]
    requests = [serialize_manifest_request(manifest, selected_aliases=(text_alias,), prompt=f"Question {i}",
        settings=settings[i], response_schema=SCHEMA) for i in range(2)]
    profiles, policy = [_profile(client) for client in clients], _policy()
    registrations = tuple(groq_research_registration(client, profile=profiles[i], policy=policy)
                          for i, client in enumerate(clients))
    active, max_active, started = [0], [0], asyncio.Event()

    async def blocking_dispatch(request, payload, accounting, approval):
        client = clients[0] if request.settings.model_id == clients[0].config.model else clients[1]
        active[0] += 1
        max_active[0] = max(max_active[0], active[0])
        started.set()
        await asyncio.sleep(0.02)
        result = await client.generate_typed(request, payload=payload, accounting=accounting, approval=approval)
        active[0] -= 1
        return result

    registrations = tuple(replace(reg, dispatch=blocking_dispatch) for reg in registrations)
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=_Consent(), registrations=registrations,
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=10, max_reserved_tokens=100_000)},
        dispatch_enabled=True, clock=lambda: 1.0, sleep=_nothing_to_wait)
    operations = [asyncio.run(scheduler.authorize_operation(_authorization(manifest, requests[i], clients[i],
        profiles[i], policy))) for i in range(2)]

    async def run_both():
        return await asyncio.gather(*(scheduler.dispatch(operation_id=operations[i], stage="generate",
            manifest=manifest, request=requests[i]) for i in range(2)))
    results = asyncio.run(run_both())
    assert len(results) == 2 and max_active[0] == 1


def test_one_operation_can_authorize_distinct_generation_and_verification_configs(tmp_path):
    repo, manifest, generation_request = _manifest_and_request(tmp_path)
    from scholarlens.core.research_evidence import assemble_representations, prepare_manifest, resolve_candidates
    resolved = resolve_candidates(repo, manifest.scope,
        tuple(binding.candidate for binding in manifest.candidate_bindings))
    assembled = assemble_representations(repo, resolved, manifest.assembly_requirements)
    verification_manifest = prepare_manifest(repo, manifest.scope, resolved, assembled,
        manifest.assembly_requirements, manifest.capacity_limits.model_copy(update={
            "max_content_bytes": manifest.capacity_limits.max_content_bytes + 1}))
    assert verification_manifest.manifest_id != manifest.manifest_id
    calls = {"generation": [], "verification": []}
    generation_client = client_factory(lambda req: calls["generation"].append(req) or _ok(req),
        model="qwen/qwen3.8-27b")
    verification_client = client_factory(lambda req: calls["verification"].append(req) or _ok(req),
        model="openai/gpt-oss-120b")
    alias = next(item.alias for item in verification_manifest.aliases if any(
        rep.evidence_id == item.evidence_id and rep.modality == "text" for rep in verification_manifest.representations))
    verification_request = serialize_manifest_request(verification_manifest, selected_aliases=(alias,),
        prompt="Verify this generated claim against selected text.",
        settings=InferenceSettings(model_id=verification_client.config.model, temperature=0.2,
            max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict"),
        response_schema=SCHEMA)
    gen_profile, ver_profile = _profile(generation_client), _profile(verification_client)
    gen_policy = _policy()
    ver_policy = AccountingPolicy(policy_id="verification-estimator", version="v1", text_chars_per_token=5,
        schema_chars_per_token=5, visual_tokens_per_image=600, framing_tokens_per_message=10)
    gen_registration = groq_research_registration(generation_client, profile=gen_profile, policy=gen_policy)
    ver_registration = groq_research_registration(verification_client, profile=ver_profile, policy=ver_policy)
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=_Consent(),
        registrations=(gen_registration, ver_registration), rate_limits={"groq": ProviderRateLimit(
            window_seconds=60, max_requests=10, max_reserved_tokens=100_000)}, dispatch_enabled=True,
        clock=lambda: 1.0, sleep=_nothing_to_wait)
    evidence, generation_reps, generation_links = manifest_permissions(manifest, generation_request.selected_aliases)
    ver_evidence, verification_reps, verification_links = manifest_permissions(verification_manifest, (alias,))
    stage_permissions = (
        StagePermission(stage="generation", provider_id="groq",
            model_configuration_identity=groq_configuration_identity(generation_client.config),
            capability_profile_identity=gen_profile.identity, accounting_policy_identity=gen_policy.identity,
            initial_request_identity=generation_request.request_identity,
            initial_payload_identity=prepare_groq_payload(generation_request, generation_client.config).payload_identity),
        StagePermission(stage="verification", provider_id="groq",
            model_configuration_identity=groq_configuration_identity(verification_client.config),
            capability_profile_identity=ver_profile.identity, accounting_policy_identity=ver_policy.identity,
            initial_request_identity=verification_request.request_identity,
            initial_payload_identity=prepare_groq_payload(verification_request, verification_client.config).payload_identity),
    )
    authorization = OperationAuthorization(purpose="generation and verification", workspace_id="w", paper_ids=("p",),
        permitted_evidence_ids=tuple(sorted(set(evidence) | set(ver_evidence))),
        permitted_representations=tuple(sorted(set(generation_reps) | set(verification_reps))),
        permitted_caption_relationships=tuple(sorted(set(generation_links) | set(verification_links))),
        stages=stage_permissions, max_request_attempts=4, max_reserved_tokens=100_000, expires_at=10_000)
    operation = asyncio.run(scheduler.authorize_operation(authorization))
    generation_response = asyncio.run(scheduler.dispatch(operation_id=operation, stage="generation", manifest=manifest,
        request=generation_request))
    scheduler.release_executor()
    recovered_generation = client_factory(lambda req: calls["generation"].append(req) or _ok(req),
        model="qwen/qwen3.8-27b")
    recovered_verification = client_factory(lambda req: calls["verification"].append(req) or _ok(req),
        model="openai/gpt-oss-120b")
    recovered_gen_profile, recovered_ver_profile = _profile(recovered_generation), _profile(recovered_verification)
    recovered = ResearchInferenceScheduler(repository=repo, consent_provider=_Consent(), registrations=(
        groq_research_registration(recovered_generation, profile=recovered_gen_profile, policy=gen_policy),
        groq_research_registration(recovered_verification, profile=recovered_ver_profile, policy=ver_policy)),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=10, max_reserved_tokens=100_000)},
        dispatch_enabled=True, clock=lambda: 1.0, sleep=_nothing_to_wait)
    assert recovered.recover_operations("w") == (operation,)
    assert recovered.completed_response(operation, "generation") == generation_response
    assert asyncio.run(recovered.dispatch(operation_id=operation, stage="generation", manifest=manifest,
        request=generation_request)) == generation_response
    asyncio.run(recovered.dispatch(operation_id=operation, stage="verification", manifest=verification_manifest,
        request=verification_request))
    assert len(calls["generation"]) == len(calls["verification"]) == 1
    assert recovered.operation_state(operation).request_attempts == 2
    with repo.database.connection() as connection:
        assert connection.execute("SELECT manifest_id FROM research_operations WHERE operation_id=?",
            (operation,)).fetchone()[0] is None
        stored_manifests = {row[0] for row in connection.execute(
            "SELECT manifest_id FROM research_prepared_requests WHERE operation_id=?", (operation,))}
        assert stored_manifests == {manifest.manifest_id, verification_manifest.manifest_id}
    from scholarlens.adapters.groq import account_groq_request
    expected_reserved = (account_groq_request(generation_request, generation_client.config,
        profile=gen_profile, policy=gen_policy).total_token_reservation +
        account_groq_request(verification_request, verification_client.config,
        profile=ver_profile, policy=ver_policy).total_token_reservation)
    assert recovered.operation_state(operation).reserved_tokens == 50
    recovered.release_executor()


def test_dependent_stage_prompt_and_schema_come_only_from_trusted_builder(tmp_path):
    repo, manifest, _initial_request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    builder_id = hashlib.sha256(b"trusted-verifier-builder-v1").hexdigest()
    builder_views = []

    def build_request(_operation_id, view):
        builder_views.append(view)
        text_rep = next(rep for rep in view.representations if rep.modality == "text")
        return StageRequestInputs(selected_aliases=(text_rep.alias,),
            prompt="Application-owned verification question.", response_schema=SCHEMA)

    builder = TrustedStageRequestBuilder(stage="verify", identity=builder_id, build_request=build_request)
    registration = groq_research_registration(client, profile=profile, policy=policy)
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=_Consent(), registrations=(registration,),
        dependent_stage_builders=(builder,), rate_limits={"groq": ProviderRateLimit(
            window_seconds=60, max_requests=10, max_reserved_tokens=100_000)}, dispatch_enabled=True,
        clock=lambda: 1.0, sleep=_nothing_to_wait)
    alias = next(item.alias for item in manifest.aliases if any(
        rep.evidence_id == item.evidence_id and rep.modality == "text" for rep in manifest.representations))
    ids, reps, links = manifest_permissions(manifest, (alias,))
    stage = StagePermission(stage="verify", provider_id="groq",
        model_configuration_identity=groq_configuration_identity(client.config),
        capability_profile_identity=profile.identity, accounting_policy_identity=policy.identity,
        request_builder_identity=builder_id)
    auth = OperationAuthorization(purpose="dependent verification", workspace_id="w", paper_ids=("p",),
        permitted_evidence_ids=ids, permitted_representations=reps, permitted_caption_relationships=links,
        stages=(stage,), max_request_attempts=2, max_reserved_tokens=100_000, expires_at=10_000)
    operation = asyncio.run(scheduler.authorize_operation(auth))
    result = asyncio.run(scheduler.dispatch_dependent_stage(operation_id=operation,
        stage="verify", manifest=manifest))
    assert result.request_identity
    assert {item.evidence_id for item in builder_views[0].provenance} == set(ids)
    assert {item.evidence_id for item in builder_views[0].aliases} == set(ids)
    assert all(item.evidence_id in set(ids) for item in builder_views[0].representations)
    assert not hasattr(builder_views[0], "sources")
    assert len(calls) == 1


@pytest.mark.parametrize("modality,expected_error", [
    ("table_cells", "representations outside"), ("image", "evidence outside")])
def test_dependent_builder_cannot_trigger_unauthorized_automatic_evidence(tmp_path, modality, expected_error):
    repo, manifest, _request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    target = next(rep for rep in manifest.representations if rep.modality == modality and
        (modality == "table_cells" or any(link.target_evidence_id == rep.evidence_id
         for link in manifest.caption_links)))
    alias = next(item.alias for item in manifest.aliases if item.evidence_id == target.evidence_id)
    builder_id = hashlib.sha256(f"builder-{modality}".encode()).hexdigest()
    builder = TrustedStageRequestBuilder(stage="dependent", identity=builder_id,
        build_request=lambda _operation, _view: StageRequestInputs(selected_aliases=(alias,),
            prompt="Inspect the explicitly selected evidence.", response_schema=SCHEMA))
    registration = groq_research_registration(client, profile=profile, policy=policy)
    stage = StagePermission(stage="dependent", provider_id="groq",
        model_configuration_identity=groq_configuration_identity(client.config),
        capability_profile_identity=profile.identity, accounting_policy_identity=policy.identity,
        request_builder_identity=builder_id)
    authorization = OperationAuthorization(purpose="restricted builder", workspace_id=manifest.scope.workspace_id,
        paper_ids=manifest.scope.paper_ids, permitted_evidence_ids=(target.evidence_id,),
        permitted_representations=(representation_permission(target.evidence_id, target.modality,
            target.content_sha256),), stages=(stage,), max_request_attempts=2,
        max_reserved_tokens=100_000, expires_at=10_000)
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=_Consent(), registrations=(registration,),
        dependent_stage_builders=(builder,), rate_limits={"groq": ProviderRateLimit(
            window_seconds=60, max_requests=10, max_reserved_tokens=100_000)}, dispatch_enabled=True,
        clock=lambda: 1.0, sleep=_nothing_to_wait)
    operation = asyncio.run(scheduler.authorize_operation(authorization))
    with pytest.raises(PermissionError, match=expected_error):
        asyncio.run(scheduler.dispatch_dependent_stage(operation_id=operation, stage="dependent", manifest=manifest))
    state = scheduler.operation_state(operation)
    assert state.request_attempts == 0 and state.reserved_tokens == 0 and calls == []


def test_successful_response_is_retained_by_operation_stage(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    client = client_factory(lambda req: _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy)))
    response = asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate",
        manifest=manifest, request=request))
    assert scheduler.completed_response(operation, "generate") == response
    attempt_id = scheduler._operations[operation].last_attempt_id
    assert scheduler._persistence.load_attempt_response("w", attempt_id) == response
    durable_state = scheduler._persistence.load_operation_state("w", operation)
    assert durable_state.state == "authorized" and durable_state.request_attempts == 1
    persisted_attempt = scheduler._persistence.load_attempt("w", attempt_id)
    assert persisted_attempt.estimated_reserved_tokens > 0
    with repo.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_provider_window_events WHERE attempt_id=?",
            (attempt_id,)).fetchone()[0] == 1
    assert asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate",
        manifest=manifest, request=request)) == response
    assert scheduler._persistence.load_operation_state("w", operation).request_attempts == 1


def test_prerequisite_eligibility_distinguishes_verification_candidates_from_supported_findings(tmp_path):
    from scholarlens.storage.research import (ResearchResultContract, ResearchResultDependency,
        ResearchResultProvenance)

    repo, manifest, request = _manifest_and_request(tmp_path)
    client = client_factory(lambda req: _ok(req))
    profile, policy = _profile(client), _policy()
    settings = request.settings
    verify_request = serialize_manifest_request(manifest, selected_aliases=request.selected_aliases,
        prompt="Synthetic verification decision for the selected candidate.", settings=settings,
        response_schema=SCHEMA)
    finalize_request = serialize_manifest_request(manifest, selected_aliases=request.selected_aliases,
        prompt="Finalize only supported findings and retain candidate provenance.", settings=settings,
        response_schema=SCHEMA)
    registration = groq_research_registration(client, profile=profile, policy=policy)
    stages = tuple(StagePermission(stage=stage, provider_id="groq",
        model_configuration_identity=registration.configuration_identity,
        capability_profile_identity=profile.identity, accounting_policy_identity=policy.identity,
        initial_request_identity=stage_request.request_identity,
        initial_payload_identity=prepare_groq_payload(stage_request, client.config).payload_identity)
        for stage, stage_request in (("generate", request), ("verify", verify_request), ("finalize", finalize_request)))
    initial = _authorization(manifest, request, client, profile, policy)
    authorization = OperationAuthorization(purpose="synthetic candidate verification chain",
        workspace_id=initial.workspace_id, paper_ids=initial.paper_ids,
        permitted_evidence_ids=initial.permitted_evidence_ids,
        permitted_representations=initial.permitted_representations,
        permitted_caption_relationships=initial.permitted_caption_relationships,
        stages=stages, max_request_attempts=8, max_reserved_tokens=initial.max_reserved_tokens,
        expires_at=initial.expires_at)
    scheduler, _ = _scheduler(repo, client, profile, policy, registration=registration)
    operation = asyncio.run(scheduler.authorize_operation(authorization))
    asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    generation_attempt = scheduler._operations[operation].last_attempt_id
    candidate = ResearchResultContract.build(workspace_id="w", operation_id=operation, stage_id="generate",
        manifest_id=manifest.manifest_id, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="unverified", result={"candidate": True}, created_at_utc=scheduler._durable_time())
    candidate_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=candidate.result_id,
        operation_id=operation, stage_id="generate", kind="inference_attempt", attempt_id=generation_attempt)
    scheduler._persistence.save_result_bundle(candidate, provenance=candidate_provenance)
    assert scheduler.validate_stage_prerequisites(operation, "verify", (candidate.result_id,),
        eligibility="verification_candidate") == (candidate,)
    with pytest.raises(PersistenceValidationError, match="supported"):
        scheduler.validate_stage_prerequisites(operation, "verify", (candidate.result_id,),
            eligibility="verified_finalization")
    with pytest.raises(PersistenceValidationError, match="unknown"):
        scheduler._persistence.validate_prerequisite_results("w", (candidate.result_id,), eligibility="surprise")

    asyncio.run(scheduler.dispatch(operation_id=operation, stage="verify", manifest=manifest, request=verify_request))
    verification_attempt = scheduler._operations[operation].last_attempt_id
    decision = ResearchResultContract.build(workspace_id="w", operation_id=operation, stage_id="verify",
        manifest_id=manifest.manifest_id, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="supported", result={"decision": "supported"}, created_at_utc=scheduler._durable_time())
    decision_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=decision.result_id,
        operation_id=operation, stage_id="verify", kind="inference_attempt", attempt_id=verification_attempt)
    candidate_edge = ResearchResultDependency.build(workspace_id="w", result_id=decision.result_id,
        dependency_number=0, dependency_kind="result", dependency_role="candidate_input",
        target_result_id=candidate.result_id)
    scheduler._persistence.save_result_bundle(decision, (candidate_edge,), provenance=decision_provenance)

    asyncio.run(scheduler.dispatch(operation_id=operation, stage="finalize", manifest=manifest, request=finalize_request))
    finalization_attempt = scheduler._operations[operation].last_attempt_id
    final = ResearchResultContract.build(workspace_id="w", operation_id=operation, stage_id="finalize",
        manifest_id=manifest.manifest_id, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="supported", result={"final": "supported finding"}, created_at_utc=scheduler._durable_time())
    final_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=final.result_id,
        operation_id=operation, stage_id="finalize", kind="inference_attempt", attempt_id=finalization_attempt)
    premise_edge = ResearchResultDependency.build(workspace_id="w", result_id=final.result_id,
        dependency_number=0, dependency_kind="result", dependency_role="required_premise",
        target_result_id=decision.result_id)
    historical_candidate_edge = ResearchResultDependency.build(workspace_id="w", result_id=final.result_id,
        dependency_number=1, dependency_kind="result", dependency_role="candidate_input",
        target_result_id=candidate.result_id)
    scheduler._persistence.save_result_bundle(final, (premise_edge, historical_candidate_edge),
        provenance=final_provenance)
    assert scheduler._persistence.eligible_reusable_result("w", final.result_id,
        eligibility="verified_finalization") == final

    unsupported = ResearchResultContract.build(workspace_id="w", operation_id=operation, stage_id="verify",
        manifest_id=manifest.manifest_id, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="unsupported", result={"decision": "unsupported"}, created_at_utc=scheduler._durable_time())
    unsupported_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=unsupported.result_id,
        operation_id=operation, stage_id="verify", kind="inference_attempt", attempt_id=verification_attempt)
    scheduler._persistence.save_result_bundle(unsupported, provenance=unsupported_provenance)
    bad_premise = ResearchResultDependency.build(workspace_id="w", result_id=final.result_id,
        dependency_number=2, dependency_kind="result", dependency_role="required_premise",
        target_result_id=unsupported.result_id)
    with pytest.raises(PersistenceValidationError, match="ineligible"):
        scheduler._persistence.save_result_bundle(final, (bad_premise,), provenance=final_provenance)

    invalid_input = ResearchResultContract.build(workspace_id="w", operation_id=operation, stage_id="generate",
        manifest_id=manifest.manifest_id, transport_outcome="succeeded", application_validation="invalid",
        semantic_verification="unverified", result={"candidate": "invalid"}, created_at_utc=scheduler._durable_time())
    invalid_input_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=invalid_input.result_id,
        operation_id=operation, stage_id="generate", kind="inference_attempt", attempt_id=generation_attempt)
    scheduler._persistence.save_result_bundle(invalid_input, provenance=invalid_input_provenance)
    invalid_parent = ResearchResultContract.build(workspace_id="w", operation_id=operation, stage_id="verify",
        manifest_id=manifest.manifest_id, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="supported", result={"decision": "invalid input"}, created_at_utc=scheduler._durable_time())
    invalid_parent_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=invalid_parent.result_id,
        operation_id=operation, stage_id="verify", kind="inference_attempt", attempt_id=verification_attempt)
    invalid_edge = ResearchResultDependency.build(workspace_id="w", result_id=invalid_parent.result_id,
        dependency_number=0, dependency_kind="result", dependency_role="required_premise",
        target_result_id=invalid_input.result_id)
    with pytest.raises(PersistenceValidationError, match="ineligible"):
        scheduler._persistence.save_result_bundle(invalid_parent, (invalid_edge,), provenance=invalid_parent_provenance)
    assert scheduler._persistence.load_result("w", candidate.result_id) == (candidate, candidate_provenance)
    scheduler.release_executor()


def test_restart_recovery_is_idempotent_and_preserves_completed_stage_response(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    first, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(first.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    original_response = asyncio.run(first.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    second_client = client_factory(lambda req: calls.append(req) or _ok(req))
    second, _ = _scheduler(repo, second_client, _profile(second_client), policy)
    from scholarlens.storage.research import ResearchPersistenceConflict
    with pytest.raises(ResearchPersistenceConflict, match="live local scheduler"):
        second.recover_operations("w")
    first.release_executor()
    assert second.recover_operations("w") == (operation,)
    assert second.completed_response(operation, "generate") == original_response
    assert len(second.attempts_for_operation(operation)) == 1
    assert asyncio.run(second.dispatch(operation_id=operation, stage="generate", manifest=manifest,
        request=request)) == original_response
    assert len(calls) == 1
    second.release_executor()


def test_restart_marks_interrupted_attempt_unknown_and_keeps_reservation(tmp_path, monkeypatch):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    first, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(first.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    monkeypatch.setattr(first._persistence, "checkpoint_dispatch_completion",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("completion interrupted")))
    with pytest.raises(RuntimeError, match="response withheld"):
        asyncio.run(first.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    charged = first.operation_state(operation).reserved_tokens
    first.release_executor()
    recovered_client = client_factory(lambda req: calls.append(req) or _ok(req))
    recovered, _ = _scheduler(repo, recovered_client, _profile(recovered_client), policy)
    assert recovered.recover_operations("w") == (operation,)
    state = recovered.operation_state(operation)
    assert state.state == "outcome_unknown" and state.remote_outcome_unknown
    assert state.reserved_tokens == charged
    assert recovered.attempts_for_operation(operation)[0].outcome == "outcome_unknown"
    with pytest.raises(PermissionError):
        asyncio.run(recovered.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert len(calls) == 1
    recovered.release_executor()


def test_subprocess_crash_after_start_checkpoint_recovers_as_unknown(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    client = client_factory(lambda req: _ok(req))
    profile, policy = _profile(client), _policy()
    parent, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(parent.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    config_path = tmp_path / "subprocess-recovery-input.json"
    manifest_path, request_path = tmp_path / "manifest.json", tmp_path / "request.json"
    from scholarlens.storage.research import binary_safe_dumps
    manifest_path.write_text(binary_safe_dumps(manifest), encoding="utf-8")
    request_path.write_text(binary_safe_dumps(request), encoding="utf-8")
    transport_marker = tmp_path / "transport-called"
    config_path.write_text(json.dumps({"database": str(repo.database.path), "assets": str(repo.assets.root),
        "manifest": str(manifest_path), "request": str(request_path), "operation": operation,
        "transport_marker": str(transport_marker)}), encoding="utf-8")
    script = '''
import asyncio, json, os, pathlib, sys
sys.path.insert(0, sys.argv[2])
from scholarlens.storage.database import SQLiteDatabase
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.repository import LocalRepository
from scholarlens.core.research_evidence import PreparedEvidenceManifest
from scholarlens.core.inference import PreparedInferenceRequest
from scholarlens.storage.research import deserialize_binary_record
from test_research_scheduler import _ok, _policy, _profile, _scheduler
from test_typed_research_inference import _client
values = json.loads(pathlib.Path(sys.argv[1]).read_text())
repo = LocalRepository(SQLiteDatabase(values["database"]), AssetStore(values["assets"]))
repo.initialize()
manifest = deserialize_binary_record(pathlib.Path(values["manifest"]).read_text(), PreparedEvidenceManifest)
request = deserialize_binary_record(pathlib.Path(values["request"]).read_text(), PreparedInferenceRequest)
marker = pathlib.Path(values["transport_marker"])
client = _client(lambda req: (marker.write_text("called") and _ok(req)))
scheduler, _ = _scheduler(repo, client, _profile(client), _policy(), clock=lambda: 1.0)
scheduler.recover_operations("w")
checkpoint = scheduler._persistence.checkpoint_dispatch_start
def commit_then_crash(**kwargs):
    checkpoint(**kwargs)
    os._exit(37)
scheduler._persistence.checkpoint_dispatch_start = commit_then_crash
asyncio.run(scheduler.dispatch(operation_id=values["operation"], stage="generate", manifest=manifest, request=request))
'''
    completed = subprocess.run([sys.executable, "-c", script, str(config_path),
        str(Path(__file__).parent.resolve())],
        cwd=str(Path(__file__).parents[1].resolve()),
        capture_output=True, text=True, timeout=30, check=False)
    assert completed.returncode == 37, completed.stderr
    assert not transport_marker.exists()

    recovered_client = client_factory(lambda req: _ok(req))
    recovered, _ = _scheduler(repo, recovered_client, _profile(recovered_client), policy)
    assert recovered.recover_operations("w") == (operation,)
    state = recovered.operation_state(operation)
    assert state.state == "outcome_unknown" and state.request_attempts == 1 and state.reserved_tokens > 0
    with pytest.raises(PermissionError):
        asyncio.run(recovered.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    recovered.release_executor()


def test_restart_restores_provider_window_events_and_does_not_reset_quota(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    current, waits, calls = [100.0], [], []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()

    async def advance(seconds):
        waits.append(seconds)
        current[0] += seconds

    first, _ = _scheduler(repo, client, profile, policy, clock=lambda: current[0],
        request_limit=1, window=10, sleep=advance)
    op1 = asyncio.run(first.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    asyncio.run(first.dispatch(operation_id=op1, stage="generate", manifest=manifest, request=request))
    first.release_executor()

    second_client = client_factory(lambda req: calls.append(req) or _ok(req))
    second, _ = _scheduler(repo, second_client, _profile(second_client), policy, clock=lambda: current[0],
        request_limit=1, window=10, sleep=advance)
    op2 = asyncio.run(second.authorize_operation(_authorization(manifest, request, second_client,
        _profile(second_client), policy)))
    asyncio.run(second.dispatch(operation_id=op2, stage="generate", manifest=manifest, request=request))
    assert len(waits) == 1 and 9.0 < waits[0] <= 10.0
    assert len(calls) == 2
    second.release_executor()


def test_v7_to_v8_migration_preserves_provider_events_and_foreign_keys(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    client = client_factory(lambda req: _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    scheduler.release_executor()
    with repo.database.transaction() as connection:
        for table in ("research_workflow_finalizations", "research_workflow_results",
                "research_workflow_attempts", "research_workflow_relationship_candidates",
                "research_workflow_candidate_outcomes", "research_workflow_reservations", "research_workflows"):
            connection.execute(f"DROP TABLE {table}")
        connection.execute("DROP TABLE research_executor_lease")
        connection.execute("DROP TABLE research_provider_cooldowns")
        for table in ("evaluation_paired_stores", "evaluation_sidecar_checkpoints", "evaluation_attempt_ownership"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        connection.execute("DROP TABLE research_operation_source_status")
        connection.execute("DROP TABLE research_deletion_queue")
        connection.execute("DROP TABLE research_provider_quota_events")
        connection.execute("PRAGMA user_version=7")
    repo.initialize()
    persistence = scheduler._persistence
    assert len(persistence.list_provider_events("groq")) == 1
    with repo.database.connection() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 10
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_recovery_marks_missing_visual_source_and_preserves_completed_response(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    first, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(first.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    response = asyncio.run(first.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    first.release_executor()
    visual = next(rep for rep in manifest.representations if rep.asset_id is not None)
    with repo.database.connection() as connection:
        asset = connection.execute("SELECT relative_path FROM assets WHERE workspace_id='w' AND asset_id=?",
            (visual.asset_id,)).fetchone()
    repo.assets.resolve_relative(asset["relative_path"]).unlink()
    recovered_client = client_factory(lambda req: calls.append(req) or _ok(req))
    recovered, _ = _scheduler(repo, recovered_client, _profile(recovered_client), policy)
    recovered.recover_operations("w")
    assert recovered.completed_response(operation, "generate") == response
    assert recovered._persistence.operation_source_status("w", operation) == "missing"
    with pytest.raises(PermissionError, match="sources"):
        asyncio.run(recovered.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert len(calls) == 1
    recovered.release_executor()


def test_predispatch_checkpoint_failure_makes_zero_transport_calls(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    with repo.database.transaction() as connection:
        connection.execute("CREATE TRIGGER fail_attempt_checkpoint BEFORE INSERT ON research_attempts "
            "BEGIN SELECT RAISE(ABORT,'synthetic transaction failure'); END")
    with pytest.raises(GroqGenerationError):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert calls == []
    durable_state = scheduler._persistence.load_operation_state("w", operation)
    assert durable_state.request_attempts == 0 and durable_state.reserved_tokens == 0
    with repo.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_prepared_requests WHERE operation_id=?", (operation,)).fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM research_attempts WHERE operation_id=?", (operation,)).fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM research_provider_window_events WHERE attempt_id=?",
            (scheduler._operations[operation].last_attempt_id or "",)).fetchone()[0] == 0


def test_expiry_immediately_after_start_commit_refunds_before_transport(tmp_path, monkeypatch):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls, clock = [], [1.0]
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy, clock=lambda: clock[0])
    authorization = _authorization(manifest, request, client, profile, policy, expires=5.0)
    operation = asyncio.run(scheduler.authorize_operation(authorization))
    checkpoint = scheduler._persistence.checkpoint_dispatch_start
    def expire_after_commit(**kwargs):
        result = checkpoint(**kwargs)
        clock[0] = 5.0
        return result
    monkeypatch.setattr(scheduler._persistence, "checkpoint_dispatch_start", expire_after_commit)
    with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert calls == []
    durable = scheduler._persistence.load_operation_state("w", operation)
    assert durable.state == "expired" and durable.request_attempts == durable.reserved_tokens == 0
    with repo.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_attempts WHERE operation_id=?", (operation,)).fetchone()[0] == 0
        assert connection.execute("SELECT state FROM research_stage_state WHERE workspace_id='w' AND operation_id=? AND stage_id='generate'",
            (operation,)).fetchone()["state"] == "skipped"
        assert connection.execute("SELECT count(*) FROM research_provider_quota_events").fetchone()[0] == 0


def test_completion_checkpoint_failure_withholds_response_and_blocks_redispatch(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    with repo.database.transaction() as connection:
        connection.execute("CREATE TRIGGER fail_completion_checkpoint BEFORE INSERT ON research_attempt_outcomes "
            "BEGIN SELECT RAISE(ABORT,'synthetic completion transaction failure'); END")
    with pytest.raises(RuntimeError, match="response withheld"):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert len(calls) == 1
    assert scheduler.completed_response(operation, "generate") is None
    assert scheduler.operation_state(operation).state == "outcome_unknown"
    with pytest.raises(PermissionError):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert len(calls) == 1
    assert scheduler._persistence.load_operation_state("w", operation).state == "in_flight"


def test_failed_post_commit_abort_keeps_operation_blocked_and_reservation(tmp_path, monkeypatch):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls, clock = [], [1.0]
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy, clock=lambda: clock[0])
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy, expires=5.0)))
    checkpoint = scheduler._persistence.checkpoint_dispatch_start

    def expire_after_commit(**kwargs):
        result = checkpoint(**kwargs)
        clock[0] = 5.0
        return result

    monkeypatch.setattr(scheduler._persistence, "checkpoint_dispatch_start", expire_after_commit)
    monkeypatch.setattr(scheduler._persistence, "abort_unattempted_dispatch",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("refund storage failure")))
    with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    state = scheduler.operation_state(operation)
    assert state.state == "outcome_unknown"
    assert state.request_attempts == 1 and state.reserved_tokens > 0
    assert calls == []
    with pytest.raises(PermissionError):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))


def test_workspace_deletion_restart_drains_files_and_preserves_other_data_and_quota(tmp_path, monkeypatch):
    repo, manifest, request = _manifest_and_request(tmp_path)
    client = client_factory(lambda req: _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request, client, profile, policy)))
    asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    with pytest.raises(PersistenceValidationError, match="executor to be released"):
        repo.delete_workspace("w")
    scheduler.release_executor()
    repo.create_workspace("other")
    other_doc = repo.register_pdf("other", paper_id="other-paper", source_filename="other.pdf",
        pdf_bytes=b"%PDF-1.4\nother workspace")
    with repo.database.connection() as connection:
        relative_path = connection.execute("SELECT a.relative_path FROM assets a JOIN documents d ON d.workspace_id=a.workspace_id AND d.source_asset_id=a.asset_id WHERE d.workspace_id='w'").fetchone()["relative_path"]
    source_path = repo.assets.resolve_relative(relative_path)
    monkeypatch.setattr(repo, "_drain_deletion_queue",
        lambda: (_ for _ in ()).throw(RuntimeError("simulated process interruption during cleanup")))
    with pytest.raises(RuntimeError, match="process interruption"):
        repo.delete_workspace("w")
    assert source_path.exists()
    restarted_repo = repo.__class__(repo.database, repo.assets)
    restarted_repo.initialize()
    assert not source_path.exists()
    with repo.database.connection() as connection:
        for table in ("research_operations", "research_authorizations", "research_payload_blobs",
                      "research_attempt_responses", "research_manifests", "research_results"):
            assert connection.execute(f"SELECT count(*) FROM {table} WHERE workspace_id='w'").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM research_provider_quota_events WHERE provider_id='groq'").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM research_deletion_queue").fetchone()[0] == 0
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    assert restarted_repo.get_document("other", other_doc.document_id) == other_doc


def test_final_permit_revalidates_snapshot_after_transport_lock_wait(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    calls = []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy)
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy)))

    async def scenario():
        await client._operation_lock.acquire()
        dispatch = asyncio.create_task(scheduler.dispatch(operation_id=operation, stage="generate",
            manifest=manifest, request=request))
        while scheduler.operation_state(operation).request_attempts == 0:
            await asyncio.sleep(0)
        snapshot_id = manifest.candidate_bindings[0].candidate.snapshot_id
        with repo.database.transaction() as connection:
            connection.execute("UPDATE snapshots SET status='failed', failure_reason='synthetic invalidation', completed_at=NULL WHERE workspace_id=? AND snapshot_id=?",
                (manifest.scope.workspace_id, snapshot_id))
        client._operation_lock.release()
        with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
            await dispatch

    asyncio.run(scenario())
    state = scheduler.operation_state(operation)
    assert calls == []
    assert state.request_attempts == 0 and state.reserved_tokens == 0


def test_expiry_during_final_source_revalidation_refunds_unattempted_permit(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    now, calls = [1.0], []
    client = client_factory(lambda req: calls.append(req) or _ok(req))
    profile, policy = _profile(client), _policy()
    scheduler, _ = _scheduler(repo, client, profile, policy, clock=lambda: now[0])
    operation = asyncio.run(scheduler.authorize_operation(_authorization(manifest, request,
        client, profile, policy, expires=5.0)))

    async def scenario():
        await client._operation_lock.acquire()
        dispatch = asyncio.create_task(scheduler.dispatch(operation_id=operation, stage="generate",
            manifest=manifest, request=request))
        while scheduler.operation_state(operation).request_attempts == 0:
            await asyncio.sleep(0)
        now[0] = 4.0
        original_lookup = repo.completed_snapshot

        def expire_during_lookup(workspace_id, snapshot_id):
            result = original_lookup(workspace_id, snapshot_id)
            now[0] = 5.0
            return result

        repo.completed_snapshot = expire_during_lookup
        client._operation_lock.release()
        with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
            await dispatch

    asyncio.run(scenario())
    state = scheduler.operation_state(operation)
    assert state.state == "expired"
    assert state.request_attempts == 0 and state.reserved_tokens == 0
    assert scheduler.attempts_for_operation(operation) == () and calls == []
    scheduler.release_executor()
    recovered_client = client_factory(lambda req: calls.append(req) or _ok(req))
    recovered, _ = _scheduler(repo, recovered_client, _profile(recovered_client), policy)
    recovered.recover_operations("w")
    assert recovered.operation_state(operation).state == "expired"
    recovered.release_executor()


def test_stage_permission_cannot_bind_initial_request_and_dependent_builder(tmp_path):
    repo, manifest, request = _manifest_and_request(tmp_path)
    client = client_factory(lambda req: _ok(req))
    profile, policy = _profile(client), _policy()
    initial = _authorization(manifest, request, client, profile, policy).stages[0]
    builder_id = hashlib.sha256(b"builder").hexdigest()
    dependent = StagePermission(stage="verify", provider_id="groq",
        model_configuration_identity=initial.model_configuration_identity,
        capability_profile_identity=initial.capability_profile_identity,
        accounting_policy_identity=initial.accounting_policy_identity,
        request_builder_identity=builder_id)
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="exact initial request/payload or a trusted dependent-stage builder"):
        StagePermission.model_validate({**dependent.model_dump(mode="python"),
            "initial_request_identity": initial.initial_request_identity,
            "initial_payload_identity": initial.initial_payload_identity})
