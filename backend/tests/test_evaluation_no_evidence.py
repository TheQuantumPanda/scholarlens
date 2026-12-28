import asyncio
import json
from datetime import datetime, timezone, timedelta

import pytest

from scholarlens.adapters.groq import (groq_configuration_identity, groq_research_registration,
    prepare_groq_payload, GroqGenerationError)
from scholarlens.core.accounting import (AccountingPolicy, ModelCapabilityProfile, account_payload,
    accounting_identity)
from scholarlens.core.evaluation_inference import (EvaluationNoEvidenceAuthorization, EvaluationTaskContract,
    evaluation_response_schema, make_evaluation_request)
from scholarlens.core.inference import InferenceSettings
from scholarlens.core.research_scheduler import (ConsentConfirmation, ProviderRateLimit,
    QuotaError, ResearchInferenceScheduler)
from scholarlens.storage.evaluation_inference import EvaluationInferenceStore
from test_research_scheduler import _nothing_to_wait, _ok
from test_typed_research_inference import _client, _manifest_fixture


def _setup(tmp_path, *, handler=None, request_limit=5):
    client = _client(handler or _ok, model="openai/gpt-oss-120b")
    profile = ModelCapabilityProfile(profile_id="eval", version="v1", model_id=client.config.model,
        supports_images=False, context_tokens=100_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=0, max_image_bytes=0, max_encoded_image_bytes=0)
    policy = AccountingPolicy(policy_id="eval", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=0, framing_tokens_per_message=8)
    task = EvaluationTaskContract(kind="qa", task="Compare the stated outcomes.",
        paper_scope=("Paper Alpha", "Paper Beta"), task_scope="cross-paper relationship question")
    settings = InferenceSettings(model_id=client.config.model, temperature=client.config.temperature,
        max_completion_tokens=client.config.max_completion_tokens,
        reasoning_effort=client.config.reasoning_effort,
        structured_output_mode=client.config.structured_output_mode)
    request = make_evaluation_request(task, settings, evaluation_response_schema("qa"))
    prepared_payload = prepare_groq_payload(request, client.config)
    accounting = account_payload(request_identity=request.request_identity, payload=prepared_payload,
        profile=profile, policy=policy)
    authorization = EvaluationNoEvidenceAuthorization(workspace_id="synthetic", operation_id="eval-op-1",
        task_contract_identity=request.task_contract_identity, request_identity=request.request_identity,
        payload_identity=request.payload_identity, provider_id="groq", model_id=client.config.model,
        client_configuration_identity=groq_configuration_identity(client.config),
        accounting_policy_identity=policy.identity, capability_profile_identity=profile.identity,
        accounting_identity=accounting_identity(accounting),
        max_request_attempts=1, max_reserved_tokens=100_000,
        expires_at=(datetime.now(timezone.utc) + timedelta(hours=1)).timestamp())
    class Consent:
        async def obtain_consent(self, auth):
            return ConsentConfirmation(authorization_identity=auth.identity, receipt_id="evaluation-receipt-0001")
    repo, *_ = _manifest_fixture(tmp_path)
    store = EvaluationInferenceStore(tmp_path / "evaluation.sqlite3")
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=Consent(),
        registrations=(groq_research_registration(client, profile=profile, policy=policy),),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=request_limit,
            max_reserved_tokens=100_000)}, dispatch_enabled=True, clock=lambda: 1.0,
        sleep=_nothing_to_wait, evaluation_store=store)
    return scheduler, store, request, authorization, client


def test_evaluation_request_is_allowlisted_and_binds_exact_payload():
    task = EvaluationTaskContract(kind="qa", task="Answer only from the task.",
        paper_scope=("Paper A",), task_scope="text QA")
    settings = InferenceSettings(model_id="model-x", temperature=0, max_completion_tokens=50,
        reasoning_effort="low")
    request = make_evaluation_request(task, settings)
    body = json.loads(__import__("scholarlens.core.evaluation_inference", fromlist=["evaluation_model_payload"])
        .evaluation_model_payload(task, settings, request.response_schema_json))
    assert "evidence" not in json.dumps(request.model_dump(mode="json")).lower()
    assert "reference answer" not in json.dumps(body).lower()
    with pytest.raises(ValueError):
        type(request).model_validate({**request.model_dump(mode="python"), "payload_identity": "0" * 64})
    with pytest.raises(ValueError):
        EvaluationTaskContract.model_validate({**task.model_dump(), "evaluator_annotation": "leak"})
    with pytest.raises(ValueError, match="fixed by the task contract"):
        make_evaluation_request(task, settings, {"type": "object", "description": "hidden annotation"})


def test_explicit_evaluation_authorization_dispatches_once_and_recovers_completed(tmp_path):
    calls = []
    scheduler, store, request, authorization, client = _setup(tmp_path,
        handler=lambda req: calls.append(req) or _ok(req, content=json.dumps({"findings": ["synthetic"],
            "conditions": [], "limitations": [], "relationship_propositions": [], "abstain": False,
            "abstention_reason": None})))
    assert asyncio.run(scheduler.authorize_no_evidence(authorization=authorization, request=request)) == "eval-op-1"
    response = asyncio.run(scheduler.dispatch_no_evidence(operation_id="eval-op-1", request=request))
    assert response.request_identity == request.request_identity
    assert len(calls) == 1
    quota_events = scheduler._persistence.list_provider_events("groq")
    assert len(quota_events) == 1
    assert quota_events[0][2].startswith("evaluation:")
    row = store.get_operation("eval-op-1")
    assert row["operation_state"] == "completed"
    reopened = asyncio.run(scheduler.dispatch_no_evidence(operation_id="eval-op-1", request=request))
    assert reopened == response
    assert len(calls) == 1
    scheduler.release_executor()
    restarted_client = _client(_ok, model="openai/gpt-oss-120b")
    restarted_profile = ModelCapabilityProfile(profile_id="eval", version="v1", model_id=restarted_client.config.model,
        supports_images=False, context_tokens=100_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=0, max_image_bytes=0, max_encoded_image_bytes=0)
    restarted_policy = AccountingPolicy(policy_id="eval", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=0, framing_tokens_per_message=8)
    restarted = ResearchInferenceScheduler(repository=scheduler._repository, consent_provider=object(),
        registrations=(groq_research_registration(restarted_client, profile=restarted_profile,
            policy=restarted_policy),), rate_limits={"groq": ProviderRateLimit(window_seconds=60,
            max_requests=5, max_reserved_tokens=100_000)}, dispatch_enabled=True, clock=lambda: 1.0,
        sleep=_nothing_to_wait, evaluation_store=store)
    restarted.recover_operations("synthetic")
    assert len(restarted._events["groq"]) == 1
    restarted.release_executor()
    asyncio.run(client.aclose())
    asyncio.run(restarted_client.aclose())


def test_expired_evaluation_authorization_is_rejected_before_consent(tmp_path):
    scheduler, store, request, authorization, client = _setup(tmp_path)
    expired = authorization.model_copy(update={"expires_at": datetime.now(timezone.utc).timestamp() - 1})
    with pytest.raises(PermissionError, match="expired before consent"):
        asyncio.run(scheduler.authorize_no_evidence(authorization=expired, request=request))
    assert store.get_operation(expired.operation_id) is None
    scheduler.release_executor()
    asyncio.run(client.aclose())


def test_evaluation_authorization_expiring_during_cooldown_never_reaches_transport(tmp_path, monkeypatch):
    calls = []
    scheduler, store, request, authorization, client = _setup(tmp_path,
        handler=lambda req: calls.append(req) or _ok(req))
    now = datetime.now(timezone.utc)
    current = [now]
    monkeypatch.setattr(scheduler, "_durable_time", lambda: current[0])
    async def expire_during_wait(_seconds):
        current[0] = now + timedelta(seconds=2)
    monkeypatch.setattr(scheduler, "_sleep", expire_during_wait)
    expiring = authorization.model_copy(update={"expires_at": (now + timedelta(seconds=1)).timestamp()})
    asyncio.run(scheduler.authorize_no_evidence(authorization=expiring, request=request))
    scheduler._cooldown_until[authorization.provider_id] = scheduler._now() + 0.01
    with pytest.raises(PermissionError, match="expired while waiting"):
        asyncio.run(scheduler.dispatch_no_evidence(operation_id=expiring.operation_id, request=request))
    assert calls == []
    assert store.get_operation(expiring.operation_id)["operation_state"] == "authorized"
    scheduler.release_executor()
    asyncio.run(client.aclose())


def test_interrupted_evaluation_attempt_becomes_unknown_and_is_not_retried(tmp_path):
    scheduler, store, request, authorization, client = _setup(tmp_path)
    asyncio.run(scheduler.authorize_no_evidence(authorization=authorization, request=request))
    from scholarlens.core.accounting import RequestAccounting
    stored = store.get_operation("eval-op-1")
    accounting = RequestAccounting.model_validate_json(stored["accounting_json"])
    store.begin_attempt(operation_id="eval-op-1", attempt_identity="attempt-1", provider_id="groq",
        accounting_identity=accounting_identity(accounting), reserved_tokens=accounting.total_token_reservation,
        now_utc=scheduler._durable_time())
    assert store.recover_unknown() == ("attempt-1",)
    with pytest.raises(PermissionError, match="eligible"):
        asyncio.run(scheduler.dispatch_no_evidence(operation_id="eval-op-1", request=request))
    scheduler.release_executor()
    asyncio.run(client.aclose())


def test_quota_mirror_persistence_failure_prevents_provider_dispatch(tmp_path, monkeypatch):
    calls = []
    scheduler, store, request, authorization, client = _setup(tmp_path,
        handler=lambda req: calls.append(req) or _ok(req))
    asyncio.run(scheduler.authorize_no_evidence(authorization=authorization, request=request))
    def fail_mirror(**_kwargs):
        raise OSError("synthetic persistence failure")
    monkeypatch.setattr(scheduler._persistence, "record_external_provider_event", fail_mirror)
    with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
        asyncio.run(scheduler.dispatch_no_evidence(operation_id="eval-op-1", request=request))
    assert calls == []
    assert store.get_operation("eval-op-1")["operation_state"] == "in_flight"
    assert len(store.list_provider_events("groq")) == 1
    scheduler.release_executor()
    asyncio.run(client.aclose())


def test_failure_after_quota_mirror_but_before_transport_is_unknown_and_not_replayed(tmp_path, monkeypatch):
    calls = []
    scheduler, store, request, authorization, client = _setup(tmp_path,
        handler=lambda req: calls.append(req) or _ok(req))
    asyncio.run(scheduler.authorize_no_evidence(authorization=authorization, request=request))
    record = scheduler._persistence.record_external_provider_event
    def mirror_then_interrupt(**kwargs):
        record(**kwargs)
        raise OSError("synthetic interruption after durable quota mirror")
    monkeypatch.setattr(scheduler._persistence, "record_external_provider_event", mirror_then_interrupt)
    with pytest.raises(GroqGenerationError, match="invalid_scheduler_approval"):
        asyncio.run(scheduler.dispatch_no_evidence(operation_id=authorization.operation_id, request=request))
    assert calls == []
    assert store.get_operation(authorization.operation_id)["operation_state"] == "in_flight"
    assert any(item[2] == "evaluation:attempt" or item[2].startswith("evaluation:")
               for item in scheduler._persistence.list_provider_events(authorization.provider_id))
    scheduler.release_executor()
    asyncio.run(client.aclose())


def test_conflicting_duplicate_evaluation_quota_events_fail_closed_on_restore(tmp_path, monkeypatch):
    scheduler, store, _request, authorization, client = _setup(tmp_path)
    dispatched = datetime.now(timezone.utc)
    scheduler._persistence.record_external_provider_event(provider_id="groq",
        attempt_identity="evaluation:conflict", dispatched_at_utc=dispatched, reserved_tokens=5)
    monkeypatch.setattr(store, "list_provider_events", lambda _provider: (
        (dispatched, 6, "evaluation:conflict"),))
    with pytest.raises(PermissionError, match="conflicting durable provider quota event"):
        scheduler._restore_provider_limits()
    scheduler.release_executor()
    asyncio.run(client.aclose())


def test_consent_denial_and_changed_task_never_reach_transport(tmp_path):
    calls = []
    scheduler, store, request, authorization, client = _setup(tmp_path,
        handler=lambda req: calls.append(req) or _ok(req))
    class Deny:
        async def obtain_consent(self, _authorization):
            return None
    scheduler._consent_provider = Deny()
    with pytest.raises(PermissionError, match="not confirmed"):
        asyncio.run(scheduler.authorize_no_evidence(authorization=authorization, request=request))
    assert store.get_operation("eval-op-1") is None
    scheduler._consent_provider = type("Consent", (), {"obtain_consent":
        lambda _self, auth: asyncio.sleep(0, result=ConsentConfirmation(
            authorization_identity=auth.identity, receipt_id="retry-after-denial-0001"))})()
    asyncio.run(scheduler.authorize_no_evidence(authorization=authorization, request=request))
    changed_task = EvaluationTaskContract(kind="qa", task="Changed after consent.",
        paper_scope=request.task.paper_scope, task_scope=request.task.task_scope)
    changed = make_evaluation_request(changed_task, request.settings)
    with pytest.raises(PermissionError, match="changed after authorization"):
        asyncio.run(scheduler.dispatch_no_evidence(operation_id="eval-op-1", request=changed))
    assert calls == []
    scheduler.release_executor()
    asyncio.run(client.aclose())


def test_production_quota_event_restricts_no_evidence_admission(tmp_path):
    calls = []
    scheduler, store, request, authorization, client = _setup(tmp_path,
        handler=lambda req: calls.append(req) or _ok(req), request_limit=1)
    asyncio.run(scheduler.authorize_no_evidence(authorization=authorization, request=request))
    scheduler._persistence.record_external_provider_event(provider_id="groq", attempt_identity="production:prior",
        dispatched_at_utc=scheduler._durable_time(), reserved_tokens=4)
    with pytest.raises(QuotaError, match="provider_quota_unavailable_for_evaluation"):
        asyncio.run(scheduler.dispatch_no_evidence(operation_id="eval-op-1", request=request))
    assert calls == []
    assert store.get_operation("eval-op-1")["operation_state"] == "authorized"
    scheduler.release_executor()
    asyncio.run(client.aclose())
