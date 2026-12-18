import asyncio
import base64
import json
import secrets
from datetime import timedelta
from pathlib import Path

import httpx
import pytest

from scholarlens.adapters.groq import GroqClient, GroqConfig, GroqGenerationError
from scholarlens.adapters.groq import (account_groq_request, prepare_groq_payload,
    verify_groq_request_accounting)
from scholarlens.core.accounting import (AccountingPolicy, ModelCapabilityProfile, PreparedOutboundPayload,
    RequestAccounting, accounting_identity)
import hashlib
from scholarlens.core.inference import (
    CaptionContext,
    EvidenceImage,
    EvidenceTable,
    EvidenceText,
    InferenceSettings,
    PreparedInferenceRequest,
    PromptText,
    serialize_manifest_request,
)
from scholarlens.core.research_evidence import (AssemblyRequirements, CapacityLimits, ResearchScope,
    assemble_representations, prepare_manifest, resolve_candidates)
from scholarlens.core.research_scheduler import (ConsentConfirmation, OperationAuthorization,
    ProviderRateLimit, QuotaError, ResearchInferenceScheduler, StagePermission, manifest_permissions)
from scholarlens.adapters.groq import groq_configuration_identity, groq_research_registration
from test_research_evidence_sources import _assembly_fixture, _image_fixture, _manifest_fixture, _source


KEY = "synthetic-only-key"
LIMITS = CapacityLimits(max_evidence_objects=10, max_representations=20, max_content_bytes=1_000_000)
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}},
          "required": ["ok"], "additionalProperties": False}


def _prepared(tmp_path, media_type="image/png", *, max_evidence=10):
    repo, scope, resolved, requirements, assembly = _manifest_fixture(tmp_path, media_type)
    manifest = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=max_evidence, max_representations=20, max_content_bytes=1_000_000))
    settings = InferenceSettings(model_id="qwen/qwen3.8-27b", temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict")
    aliases = tuple(item.alias for item in manifest.aliases)
    request = serialize_manifest_request(manifest, selected_aliases=aliases,
        prompt="Inspect only the selected evidence.", settings=settings, response_schema=SCHEMA)
    return repo, manifest, request


def _client(handler, *, model="qwen/qwen3.8-27b", max_retries=2, sleeps=None):
    transport = httpx.MockTransport(handler)
    http = httpx.AsyncClient(transport=transport)
    config = GroqConfig(api_key=KEY, model=model, temperature=0.2, max_completion_tokens=256,
        reasoning_effort="low", structured_output_mode="strict", max_retries=max_retries)
    return GroqClient(config, client=http, sleep=(sleeps.append if sleeps is not None else _no_sleep),
                      enable_typed_research_transport=True)


async def _no_sleep(_seconds):
    raise AssertionError("typed research request must not retry")


class _Consent:
    async def obtain_consent(self, authorization):
        return ConsentConfirmation(authorization_identity=authorization.identity,
            receipt_id="synthetic-consent-" + secrets.token_hex(8))


def _schedule(repo, manifest, request, client, *, clock=lambda: 10.0, sleep=None,
              enabled=True, max_tokens=100_000, max_requests=10, window_seconds=60.0,
              workflow_binding=None):
    profile = ModelCapabilityProfile(profile_id="test", version="v1", model_id=client.config.model,
        supports_images=client.config.model == "qwen/qwen3.8-27b", context_tokens=100_000,
        max_completion_tokens=4096, max_payload_bytes=2_000_000, max_images=20,
        max_image_bytes=1_000_000, max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="test-estimator", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    registration = groq_research_registration(client, profile=profile, policy=policy)
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=_Consent(), registrations=(registration,),
        rate_limits={"groq": ProviderRateLimit(window_seconds=window_seconds,
            max_requests=max_requests, max_reserved_tokens=max_tokens)}, dispatch_enabled=enabled,
        clock=clock, sleep=sleep or _no_sleep)
    ids, reps, links = manifest_permissions(manifest, request.selected_aliases)
    payload_identity = prepare_groq_payload(request, client.config).payload_identity
    purpose = ("claim_verification:v1:synthetic" if workflow_binding and workflow_binding[3] == "claim_verification"
        else "relationship_verification:v1:synthetic" if workflow_binding and workflow_binding[3] == "relationship_verification"
        else "grounded_qa:v1:synthetic" if workflow_binding else "synthetic test")
    stage_candidates = [("generate", workflow_binding[4] if workflow_binding and len(workflow_binding) > 4 else ())]
    if workflow_binding and len(workflow_binding) > 5:
        stage_candidates.extend(workflow_binding[5])
    authorization = OperationAuthorization(purpose=purpose, workspace_id=manifest.scope.workspace_id,
        paper_ids=manifest.scope.paper_ids, permitted_evidence_ids=ids, permitted_representations=reps,
        permitted_caption_relationships=links, stages=tuple(StagePermission(stage=stage_id, provider_id="groq",
            model_configuration_identity=groq_configuration_identity(client.config),
            capability_profile_identity=profile.identity, accounting_policy_identity=policy.identity,
            initial_request_identity=request.request_identity, initial_payload_identity=payload_identity)
            for stage_id, _candidate_ids in stage_candidates),
        max_request_attempts=len(stage_candidates) if workflow_binding else 10,
        max_reserved_tokens=max_tokens, expires_at=100_000)
    if workflow_binding:
        from scholarlens.core.verified_workflow import WorkflowStageBinding, reserve_workflow_operation
        persistence, workflow, reservation_id, role = workflow_binding[:4]
        accounting = account_groq_request(request, client.config, profile=profile, policy=policy)
        authorization = reserve_workflow_operation(persistence, authorization, workflow_id=workflow.workflow_id,
            role=role, reservation_id=reservation_id, stages=tuple(WorkflowStageBinding(stage_id=stage_id,
                request_identity=request.request_identity, payload_identity=payload_identity,
                accounting_identity=accounting_identity(accounting),
                reserved_tokens=accounting.total_token_reservation, candidate_ids=candidate_ids)
                for stage_id, candidate_ids in stage_candidates))
    operation = asyncio.run(scheduler.authorize_operation(authorization))
    return scheduler, operation, profile, policy


def _dispatch(repo, manifest, request, client, **kwargs):
    scheduler, operation, _profile, _policy = _schedule(repo, manifest, request, client, **kwargs)
    try:
        return asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    finally:
        if scheduler._executor_claimed:
            scheduler.release_executor()


def _ok(request, content='{"ok":true}', *, headers=None, usage=True):
    payload = json.loads(request.content)
    body = {"model": payload["model"], "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": content}}]}
    if usage:
        body["usage"] = {"prompt_tokens": 21, "completion_tokens": 4, "total_tokens": 25}
    return httpx.Response(200, json=body, headers=headers or {})


@pytest.mark.parametrize("media_type", ["image/png", "image/jpeg"])
def test_genuine_png_jpeg_are_serialized_with_exact_original_bytes(tmp_path, media_type):
    repo, manifest, request = _prepared(tmp_path, media_type)
    image_parts = [part for message in request.messages for part in message.content if isinstance(part, EvidenceImage)]
    assert image_parts
    assert all(part.data == _image_fixture(media_type) for part in image_parts)
    seen = []

    def handler(http_request):
        body = json.loads(http_request.content)
        image_url = next(part["image_url"]["url"] for part in body["messages"][0]["content"]
                         if part["type"] == "image_url")
        assert image_url.startswith(f"data:{media_type};base64,")
        assert base64.b64decode(image_url.split(",", 1)[1]) == _image_fixture(media_type)
        seen.append(body)
        return _ok(http_request, headers={"x-request-id": "synthetic-request-7",
                                          "x-ratelimit-remaining-tokens": "900"})

    client = _client(handler)
    response = _dispatch(repo, manifest, request, client)
    assert response.request_identity == request.request_identity
    assert response.usage.total_tokens == 25
    assert response.transport.request_id == "synthetic-request-7"
    assert response.transport.rate_limit_headers == (("x-ratelimit-remaining-tokens", "900"),)
    assert client.last_usage is None  # typed result carries operation-scoped usage
    assert len(seen) == 1


def test_text_table_and_caption_content_preserve_selected_evidence_and_aliases(tmp_path):
    _, manifest, request = _prepared(tmp_path)
    parts = [part for message in request.messages for part in message.content]
    table = next(part for part in parts if isinstance(part, EvidenceTable))
    caption = next(part for part in parts if isinstance(part, EvidenceText) and part.context == "accepted_caption")
    assert caption.text == "OCR exact text\n"
    assert "partial_extraction" in caption.limitations
    assert table.cells[0].row == 2 and table.cells[0].column == 3
    assert table.cells[0].row_span == 2 and table.cells[0].column_span == 1
    assert "parser_cells_unverified" in table.limitations
    assert caption.context == "accepted_caption"
    assert any(isinstance(part, CaptionContext) and part.caption_alias == caption.alias
               for part in parts)
    assert len({part.alias for part in parts if isinstance(part, (EvidenceText, EvidenceTable, EvidenceImage))}) < len(
        [part for part in parts if isinstance(part, (EvidenceText, EvidenceTable, EvidenceImage))]
    )  # one canonical object can carry multiple typed representations/context
    assert manifest.manifest_id == request.manifest_id


def test_capacity_excluded_candidates_are_never_serialized(tmp_path):
    _, manifest, request = _prepared(tmp_path, max_evidence=2)
    assert manifest.capacity_exclusions
    visible = []
    for message in request.messages:
        for part in message.content:
            if isinstance(part, EvidenceText):
                visible.extend((part.alias, part.text))
            elif isinstance(part, EvidenceTable):
                visible.extend((part.alias, *(cell.text for cell in part.cells)))
            elif isinstance(part, EvidenceImage):
                visible.append(part.alias)
            elif hasattr(part, "text"):
                visible.append(part.text)
    sent = "\n".join(visible)
    excluded_ids = {item.split(":", 1)[0] for item in manifest.capacity_exclusions}
    included_ids = {item.evidence_id for item in manifest.aliases}
    assert not (excluded_ids & included_ids)
    assert "42" not in sent


def test_text_only_model_is_compatible_and_rejects_images_before_dispatch(tmp_path):
    repo, manifest, _ = _prepared(tmp_path)
    text_alias = next(item.alias for item in manifest.aliases
                      if any(rep.evidence_id == item.evidence_id and rep.modality == "text"
                             for rep in manifest.representations))
    text_request = serialize_manifest_request(manifest, selected_aliases=(text_alias,),
        prompt="Summarize this text.", settings=InferenceSettings(model_id="openai/gpt-oss-120b",
            temperature=0.2, max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict"),
        response_schema=SCHEMA)
    bodies = []

    def handler(http_request):
        bodies.append(json.loads(http_request.content))
        return _ok(http_request)

    client = _client(handler, model="openai/gpt-oss-120b")
    _dispatch(repo, manifest, text_request, client)
    assert bodies[0]["include_reasoning"] is False
    assert all(part["type"] == "text" for part in bodies[0]["messages"][0]["content"])

    calls = []
    figure_alias = next(item.alias for item in manifest.aliases
                        if any(rep.evidence_id == item.evidence_id and rep.modality == "image"
                               for rep in manifest.representations))
    image_request = serialize_manifest_request(manifest, selected_aliases=(figure_alias,),
        prompt="Inspect this figure.", settings=InferenceSettings(model_id="openai/gpt-oss-120b",
            temperature=0.2, max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict"))
    blocked = _client(lambda req: calls.append(req) or _ok(req), model="openai/gpt-oss-120b")
    with pytest.raises(GroqGenerationError, match="unsupported_model_modality"):
        _dispatch(repo, manifest, image_request, blocked)
    assert calls == []


def test_request_identity_binds_payload_settings_schema_and_rejects_tampering(tmp_path):
    _, manifest, request = _prepared(tmp_path)
    changed_prompt = serialize_manifest_request(manifest, selected_aliases=request.selected_aliases,
        prompt="A different prompt", settings=request.settings, response_schema=SCHEMA)
    changed_schema = serialize_manifest_request(manifest, selected_aliases=request.selected_aliases,
        prompt="Inspect only the selected evidence.", settings=request.settings,
        response_schema={"type": "object", "properties": {"answer": {"type": "string"}},
                         "required": ["answer"], "additionalProperties": False})
    changed_settings = serialize_manifest_request(manifest, selected_aliases=request.selected_aliases,
        prompt="Inspect only the selected evidence.",
        settings=request.settings.model_copy(update={"max_completion_tokens": 257}), response_schema=SCHEMA)
    assert len({request.request_identity, changed_prompt.request_identity,
                changed_schema.request_identity, changed_settings.request_identity}) == 4
    forged = request.model_copy(update={"messages": (request.messages[0].model_copy(update={
        "content": (PromptText(text="Changed prompt"), *request.messages[0].content[1:])
    }),)})
    with pytest.raises(ValueError, match="identity"):
        PreparedInferenceRequest.model_validate(forged.model_dump(mode="python"))


def test_request_validates_relationship_endpoints_and_actual_evidence_aliases(tmp_path):
    _, _, request = _prepared(tmp_path)
    parts = list(request.messages[0].content)
    prompt = parts[0]
    relation = next(part for part in parts if isinstance(part, CaptionContext))
    parts.remove(relation)
    parts.append(CaptionContext(caption_alias=relation.caption_alias, target_alias="missing-target"))
    messages = (request.messages[0].model_copy(update={"content": tuple(parts)}),)
    from scholarlens.core.inference import compute_request_identity
    identity = compute_request_identity(request.manifest_id, request.selected_aliases,
        request.paper_attributions, request.settings, messages, request.response_schema_json)
    with pytest.raises(ValueError, match="endpoints"):
        PreparedInferenceRequest.model_validate(request.model_copy(update={
            "messages": messages, "request_identity": identity}).model_dump(mode="python"))


def test_paper_attribution_is_deterministic_local_and_consistent(tmp_path):
    _, manifest, first = _prepared(tmp_path)
    second = serialize_manifest_request(manifest, selected_aliases=first.selected_aliases,
        prompt="Inspect only the selected evidence.", settings=first.settings, response_schema=SCHEMA)
    assert first.request_identity == second.request_identity
    assert first.paper_attributions[0].paper_ref == "P1"
    assert first.paper_attributions[0].paper_id == "p"
    parts = list(first.messages[0].content)
    evidence = [part for part in parts if isinstance(part, (EvidenceText, EvidenceTable, EvidenceImage))]
    changed = evidence[-1].model_copy(update={"paper_ref": "P2"})
    parts[parts.index(evidence[-1])] = changed
    messages = (first.messages[0].model_copy(update={"content": tuple(parts)}),)
    from scholarlens.core.inference import compute_request_identity
    identity = compute_request_identity(first.manifest_id, first.selected_aliases,
        first.paper_attributions, first.settings, messages, first.response_schema_json)
    with pytest.raises(ValueError, match="paper attribution"):
        PreparedInferenceRequest.model_validate(first.model_copy(update={
            "messages": messages, "request_identity": identity}).model_dump(mode="python"))


def test_one_caption_can_retain_relationships_to_multiple_selected_visuals(tmp_path):
    repo, _, _, candidates = _assembly_fixture(tmp_path, shared_caption=True)
    scope = ResearchScope(workspace_id="w", paper_ids=("p",))
    resolved = resolve_candidates(repo, scope, candidates)
    requirements = AssemblyRequirements(table_mode="both")
    assembly = assemble_representations(repo, resolved, requirements)
    manifest = prepare_manifest(repo, scope, resolved, assembly, requirements, LIMITS)
    settings = InferenceSettings(model_id="qwen/qwen3.8-27b", temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict")
    request = serialize_manifest_request(manifest, selected_aliases=tuple(x.alias for x in manifest.aliases),
        prompt="Inspect selected visual context.", settings=settings)
    parts = list(request.messages[0].content)
    caption = next(part for part in parts if isinstance(part, EvidenceText) and part.context == "accepted_caption")
    images = [part for part in parts if isinstance(part, EvidenceImage)]
    assert images
    contexts = [part for part in parts if isinstance(part, CaptionContext)]
    captions = [part for part in parts
                if isinstance(part, EvidenceText) and part.alias == caption.alias]
    targets = {part.target_alias for part in contexts if part.caption_alias == caption.alias}
    assert len(images) >= 2
    assert targets == {image.alias for image in images}
    assert len(captions) == 1


def test_genuine_two_paper_manifest_uses_local_outbound_refs_without_disclosing_ids(tmp_path):
    repo, _documents, _snapshots, _evidence, candidate = _source(tmp_path)
    scope = ResearchScope(workspace_id="w", paper_ids=("p1", "p2"))
    resolved = resolve_candidates(repo, scope, (candidate(0), candidate(2)))
    requirements = AssemblyRequirements()
    assembly = assemble_representations(repo, resolved, requirements)
    manifest = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=5, max_representations=5, max_content_bytes=100_000))
    settings = InferenceSettings(model_id="qwen/qwen3.8-27b", temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict")
    request = serialize_manifest_request(manifest, selected_aliases=tuple(x.alias for x in manifest.aliases),
        prompt="Compare selected sources.", settings=settings)
    assert [(item.paper_ref, item.paper_id) for item in request.paper_attributions] == [("P1", "p1"), ("P2", "p2")]
    refs = {part.paper_ref for message in request.messages for part in message.content
            if isinstance(part, EvidenceText)}
    assert refs == {"P1", "P2"}
    wire = prepare_groq_payload(request, GroqConfig(api_key=KEY, model=settings.model_id, temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict")).body
    outer = json.loads(wire)
    content = "\n".join(item.get("text", "") for item in outer["messages"][0]["content"])
    assert '"paper_ref":"P1"' in content and '"paper_ref":"P2"' in content
    assert '"paper_id"' not in content and '"p1"' not in content and '"p2"' not in content


def test_accounting_payload_is_exact_body_transmitted_and_excludes_credentials(tmp_path):
    repo, manifest, base = _prepared(tmp_path)
    request = serialize_manifest_request(manifest, selected_aliases=base.selected_aliases,
        prompt="Δοκιμή — exact café", settings=base.settings, response_schema=SCHEMA)
    client = _client(lambda _req: _ok(_req))
    prepared = prepare_groq_payload(request, client.config)
    profile = ModelCapabilityProfile(profile_id="synthetic-qwen", version="test-v1",
        model_id=request.settings.model_id, supports_images=True, context_tokens=100_000,
        max_completion_tokens=512, max_payload_bytes=2_000_000, max_images=10, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="offline-estimator", version="test-v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=768, framing_tokens_per_message=7)
    accounting = account_groq_request(request, client.config, profile=profile, policy=policy)
    assert accounting.serialized_body == prepared.body
    assert accounting.payload_bytes == len(prepared.body)
    assert accounting.payload_identity == prepared.payload_identity
    assert b"synthetic-only-key" not in accounting.serialized_body
    assert accounting.image_count >= 1
    assert accounting.original_image_bytes[0] == len(_image_fixture("image/png"))
    assert accounting.encoded_image_bytes[0] == len(base64.b64encode(_image_fixture("image/png")))
    assert accounting.estimated_visual_tokens == accounting.image_count * 768
    assert accounting.total_token_reservation == (
        accounting.estimated_text_tokens + accounting.estimated_schema_tokens +
        accounting.estimated_visual_tokens + accounting.estimated_framing_tokens + 256)
    transmitted = []
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: transmitted.append(req.content) or _ok(req)))
    sender = GroqClient(client.config, client=http, enable_typed_research_transport=True)
    _dispatch(repo, manifest, request, sender)
    assert transmitted == [accounting.serialized_body]


def test_capacity_profiles_enforce_exact_boundaries_and_policy_identity(tmp_path):
    _, manifest, request = _prepared(tmp_path)
    config = GroqConfig(api_key=KEY, model=request.settings.model_id, temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict")
    payload = prepare_groq_payload(request, config)
    policy = AccountingPolicy(policy_id="chars-four", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=9)
    ok_profile = ModelCapabilityProfile(profile_id="fixture", version="v1", model_id=config.model,
        supports_images=True, context_tokens=10_000, max_completion_tokens=256,
        max_payload_bytes=len(payload.body), max_images=2, max_image_bytes=len(_image_fixture("image/png")),
        max_encoded_image_bytes=len(base64.b64encode(_image_fixture("image/png"))))
    ok = account_groq_request(request, config, profile=ok_profile, policy=policy)
    assert not ok.capacity_exceeded  # equality at byte, image and completion boundaries is accepted
    too_small = ok_profile.model_copy(update={"context_tokens": ok.total_token_reservation - 1,
        "max_payload_bytes": len(payload.body) - 1, "max_images": ok.image_count - 1})
    limited = account_groq_request(request, config, profile=too_small, policy=policy)
    assert set(limited.capacity_exceeded) == {"context_capacity_exceeded", "payload_size_exceeded",
                                             "image_count_exceeded"}
    changed_policy = policy.model_copy(update={"visual_tokens_per_image": 501})
    changed = account_groq_request(request, config, profile=ok_profile, policy=changed_policy)
    assert changed.accounting_policy_identity != ok.accounting_policy_identity
    changed_profile = ok_profile.model_copy(update={"version": "v2"})
    changed_profile_accounting = account_groq_request(request, config, profile=changed_profile, policy=policy)
    assert changed_profile_accounting.capability_profile_identity != ok.capability_profile_identity
    completion_limited = ok_profile.model_copy(update={"max_completion_tokens": 255})
    assert "completion_limit_exceeded" in account_groq_request(
        request, config, profile=completion_limited, policy=policy).capacity_exceeded
    with pytest.raises(ValueError, match="payload identity"):
        PreparedOutboundPayload(payload_version="groq-chat-json-v1", body=payload.body,
                                payload_identity="0" * 64)


def test_accounting_rejects_incorrect_model_identity_and_invalid_copied_profiles(tmp_path):
    _, _, request = _prepared(tmp_path)
    config = GroqConfig(api_key=KEY, model=request.settings.model_id, temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict")
    policy = AccountingPolicy(policy_id="chars-four", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=9)
    profile = ModelCapabilityProfile(profile_id="right", version="v1", model_id=config.model,
        supports_images=True, context_tokens=10_000, max_completion_tokens=256,
        max_payload_bytes=2_000_000, max_images=5, max_image_bytes=1_000_000, max_encoded_image_bytes=2_000_000)
    payload = prepare_groq_payload(request, config)
    body = json.loads(payload.body)
    body["model"] = "different-model"
    changed = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    forged = PreparedOutboundPayload(payload_version=payload.payload_version, body=changed,
                                     payload_identity=hashlib.sha256(changed).hexdigest())
    from scholarlens.core.accounting import account_payload
    with pytest.raises(ValueError, match="model identity"):
        account_payload(request_identity=request.request_identity, payload=forged, profile=profile, policy=policy)
    invalid_profile = profile.model_copy(update={"context_tokens": -1})
    with pytest.raises(ValueError):
        account_groq_request(request, config, profile=invalid_profile, policy=policy)
    invalid_policy = policy.model_copy(update={"text_chars_per_token": 0})
    with pytest.raises(ValueError):
        account_groq_request(request, config, profile=profile, policy=invalid_policy)
    zero_visual = policy.model_copy(update={"visual_tokens_per_image": 0})
    with pytest.raises(ValueError, match="visual token estimate"):
        account_groq_request(request, config, profile=profile, policy=zero_visual)


def test_accounting_rejects_invalid_image_data_uri_base64(tmp_path):
    _, _, request = _prepared(tmp_path)
    config = GroqConfig(api_key=KEY, model=request.settings.model_id, temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict")
    profile = ModelCapabilityProfile(profile_id="image-test", version="v1", model_id=config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=256,
        max_payload_bytes=2_000_000, max_images=10, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="chars-four", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=9)
    payload = prepare_groq_payload(request, config)
    body = payload.body.replace(b";base64,", b";base64,*", 1)
    forged = PreparedOutboundPayload(payload_version=payload.payload_version, body=body,
                                     payload_identity=hashlib.sha256(body).hexdigest())
    from scholarlens.core.accounting import account_payload
    with pytest.raises(ValueError, match="data URI"):
        account_payload(request_identity=request.request_identity, payload=forged, profile=profile, policy=policy)


def test_authoritative_verifier_rejects_understated_tokens_and_removed_capacity_violation(tmp_path):
    _, _, request = _prepared(tmp_path)
    config = GroqConfig(api_key=KEY, model=request.settings.model_id, temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict")
    payload = prepare_groq_payload(request, config)
    policy = AccountingPolicy(policy_id="chars-four", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=9)
    profile = ModelCapabilityProfile(profile_id="limited", version="v1", model_id=config.model,
        supports_images=True, context_tokens=2, max_completion_tokens=256,
        max_payload_bytes=2_000_000, max_images=10, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    correct = account_groq_request(request, config, profile=profile, policy=policy)
    undercount = correct.model_copy(update={"estimated_text_tokens": 0,
        "total_token_reservation": correct.total_token_reservation - correct.estimated_text_tokens})
    with pytest.raises(ValueError, match="authoritative recomputation"):
        verify_groq_request_accounting(request, config, profile=profile, policy=policy, accounting=undercount)
    erased_capacity = correct.model_copy(update={"capacity_exceeded": ()})
    with pytest.raises(ValueError, match="authoritative recomputation"):
        verify_groq_request_accounting(request, config, profile=profile, policy=policy, accounting=erased_capacity)
    understated_image = correct.model_copy(update={"original_image_bytes": (1, *correct.original_image_bytes[1:]),
        "encoded_image_bytes": (1, *correct.encoded_image_bytes[1:])})
    with pytest.raises(ValueError, match="authoritative recomputation"):
        verify_groq_request_accounting(request, config, profile=profile, policy=policy, accounting=understated_image)


def test_message_count_and_image_sizes_are_derived_from_serialized_payload(tmp_path):
    repo, manifest, request = _prepared(tmp_path)
    config = GroqConfig(api_key=KEY, model=request.settings.model_id, temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict")
    prepared = prepare_groq_payload(request, config)
    body = json.loads(prepared.body)
    body["messages"].append({"role": "assistant", "content": [{"type": "text", "text": "second message"}]})
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    payload = PreparedOutboundPayload(payload_version=prepared.payload_version, body=raw,
        payload_identity=hashlib.sha256(raw).hexdigest())
    from scholarlens.core.accounting import account_payload
    profile = ModelCapabilityProfile(profile_id="derived", version="v1", model_id=config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=256,
        max_payload_bytes=2_000_000, max_images=10, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="derived", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=9)
    accounting = account_payload(request_identity=request.request_identity, payload=payload,
        profile=profile, policy=policy)
    assert accounting.estimated_framing_tokens == 18
    assert accounting.image_count == len(accounting.original_image_bytes) == len(accounting.encoded_image_bytes)


@pytest.mark.parametrize("response_body,category", [
    (b"not-json", "invalid_response"),
    (json.dumps({"model": "qwen/qwen3.8-27b", "choices": []}).encode(), "invalid_response"),
    (b'{"model":"qwen/qwen3.8-27b","model":"qwen/qwen3.8-27b","choices":[]}', "invalid_response"),
    (b'{"model":"qwen/qwen3.8-27b","choices":[],"meta":{"nested":{"v":1e309}}}', "invalid_response"),
    (b'{"model":"qwen/qwen3.8-27b","choices":[],"meta":{"nested":{"v":-1e309}}}', "invalid_response"),
])
def test_malformed_transport_responses_fail_closed(tmp_path, response_body, category):
    repo, manifest, request = _prepared(tmp_path)
    client = _client(lambda _req: httpx.Response(200, content=response_body))
    with pytest.raises(GroqGenerationError, match=category):
        _dispatch(repo, manifest, request, client)


def test_malformed_structured_content_and_zero_retries(tmp_path):
    repo, manifest, request = _prepared(tmp_path)
    malformed = _client(lambda req: _ok(req, "not-json"))
    with pytest.raises(GroqGenerationError, match="invalid_structured_response"):
        _dispatch(repo, manifest, request, malformed)

    calls = []
    sleeps = []
    retrying = _client(lambda req: calls.append(req) or httpx.Response(503), sleeps=sleeps)
    with pytest.raises(GroqGenerationError, match="server_error"):
        _dispatch(repo, manifest, request, retrying)
    assert len(calls) == 1
    assert sleeps == []


@pytest.mark.parametrize("content", ['{"ok":true,"ok":false}', '{"ok":NaN}', '{"ok":Infinity}',
    '{"ok":true,"nested":{"value":1e309}}', '{"ok":true,"nested":{"value":-1e309}}'])
def test_strict_structured_json_rejects_duplicates_and_nonfinite_values(tmp_path, content):
    repo, manifest, request = _prepared(tmp_path)
    client = _client(lambda req: _ok(req, content))
    with pytest.raises(GroqGenerationError, match="invalid_structured_response"):
        _dispatch(repo, manifest, request, client)


def test_usage_is_reconciled_when_reliable_and_reserved_when_missing_or_invalid(tmp_path):
    repo, manifest, request = _prepared(tmp_path)

    missing = _client(lambda req: _ok(req, usage=False))
    scheduler, operation, _profile, _policy = _schedule(repo, manifest, request, missing)
    estimate = scheduler._operations[operation].authorization.max_reserved_tokens
    asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert scheduler.operation_state(operation).reserved_tokens > 25
    assert scheduler.attempts_for_operation(operation)[0].usage_reliable is False
    scheduler.release_executor()

    partial_body = {"model": "qwen/qwen3.8-27b", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": '{"ok":true}'}}],
        "usage": {"prompt_tokens": 17}}
    partial = _client(lambda _req: httpx.Response(200, json=partial_body))
    scheduler_partial, operation_partial, _profile_partial, _policy_partial = _schedule(
        repo, manifest, request, partial)
    asyncio.run(scheduler_partial.dispatch(operation_id=operation_partial, stage="generate",
        manifest=manifest, request=request))
    partial_attempt = scheduler_partial.attempts_for_operation(operation_partial)[0]
    assert partial_attempt.provider_usage.prompt_tokens == 17 and not partial_attempt.usage_reliable
    assert scheduler_partial.operation_state(operation_partial).reserved_tokens == partial_attempt.estimated_reserved_tokens
    scheduler_partial.release_executor()

    for usage in ({"prompt_tokens": -1, "completion_tokens": 1, "total_tokens": 0},
                  {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 10}):
        invalid_body = {"model": "qwen/qwen3.8-27b", "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": '{"ok":true}'}}], "usage": usage}
        invalid = _client(lambda _req, body=invalid_body: httpx.Response(200, json=body))
        scheduler2, operation2, _profile2, _policy2 = _schedule(repo, manifest, request, invalid)
        with pytest.raises(GroqGenerationError, match="invalid_response"):
            asyncio.run(scheduler2.dispatch(operation_id=operation2, stage="generate", manifest=manifest, request=request))
        attempt = scheduler2.attempts_for_operation(operation2)[0]
        assert attempt.outcome == "response_unusable" and not attempt.usage_reliable
        assert scheduler2.operation_state(operation2).reserved_tokens > 0
        scheduler2.release_executor()


def test_rate_limit_cooldown_is_shared_and_never_retries_automatically(tmp_path):
    repo, manifest, request = _prepared(tmp_path)
    now, waits, calls = [100.0], [], []

    async def advance(duration):
        waits.append(duration)
        now[0] += duration

    def handler(http_request):
        calls.append(http_request)
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "8"}, json={"error": {"type": "rate_limit"},
                "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8}})
        return _ok(http_request)

    client = _client(handler)
    scheduler, operation, _profile, _policy = _schedule(repo, manifest, request, client,
        clock=lambda: now[0], sleep=advance)
    with pytest.raises(GroqGenerationError, match="rate_limited"):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert len(calls) == 1
    attempt = scheduler.attempts_for_operation(operation)[0]
    assert attempt.outcome == "rate_limited" and attempt.provider_reported_tokens == 8
    assert scheduler.operation_state(operation).reserved_tokens == attempt.estimated_reserved_tokens
    assert "groq" in scheduler._persistence.load_provider_cooldowns()
    scheduler.release_executor()
    recovered_client = _client(lambda req: calls.append(req) or _ok(req))
    recovered_profile = ModelCapabilityProfile(profile_id="test", version="v1", model_id=recovered_client.config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=4096, max_payload_bytes=2_000_000,
        max_images=20, max_image_bytes=1_000_000, max_encoded_image_bytes=2_000_000)
    recovered_policy = AccountingPolicy(policy_id="test-estimator", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    recovered = ResearchInferenceScheduler(repository=repo, consent_provider=_Consent(),
        registrations=(groq_research_registration(recovered_client, profile=recovered_profile, policy=recovered_policy),),
        rate_limits=scheduler._rate_limits, dispatch_enabled=True, clock=lambda: now[0], sleep=advance,
        utc_now=lambda: scheduler._utc_origin - timedelta(seconds=60))
    recovered.recover_operations("w")
    assert recovered._cooldown_until["groq"] >= now[0] + 68.0
    asyncio.run(recovered.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert len(waits) == 1 and 68.0 <= waits[0] < 69.0 and len(calls) == 2
    recovered.release_executor()


@pytest.mark.parametrize("status,outcome", [(400, "provider_rejected"), (503, "outcome_unknown")])
def test_failed_http_attempts_have_distinct_outcomes_and_keep_transport_metadata(tmp_path, status, outcome):
    repo, manifest, request = _prepared(tmp_path)
    calls = []
    client = _client(lambda req: calls.append(req) or httpx.Response(status,
        headers={"x-request-id": f"synthetic-{status}"}, json={"error": {"type": "synthetic"},
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}))
    scheduler, operation, _profile, _policy = _schedule(repo, manifest, request, client)
    with pytest.raises(GroqGenerationError):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    attempt = scheduler.attempts_for_operation(operation)[0]
    assert attempt.outcome == outcome and attempt.transport.http_status == status
    assert attempt.transport.request_id == f"synthetic-{status}"
    assert attempt.provider_reported_tokens == 2
    assert scheduler.operation_state(operation).reserved_tokens >= attempt.estimated_reserved_tokens
    assert len(calls) == 1


def test_provider_usage_above_authorized_budget_blocks_next_dispatch(tmp_path):
    repo, manifest, request = _prepared(tmp_path)
    calls = []
    ceiling = [0]
    def handler(http_request):
        calls.append(http_request)
        body = {"model": "qwen/qwen3.8-27b", "choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": '{"ok":true}'}}],
            "usage": {"prompt_tokens": ceiling[0] + 10, "completion_tokens": 10,
                      "total_tokens": ceiling[0] + 20}}
        return httpx.Response(200, json=body)

    client = _client(handler)
    from scholarlens.adapters.groq import account_groq_request
    profile = ModelCapabilityProfile(profile_id="test", version="v1", model_id=client.config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=20, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="test-estimator", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    estimate = account_groq_request(request, client.config, profile=profile, policy=policy).total_token_reservation
    ceiling[0] = estimate + 10
    scheduler, operation, unused_profile, unused_policy = _schedule(repo, manifest, request, client, max_tokens=ceiling[0])
    asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert scheduler.operation_state(operation).reserved_tokens == ceiling[0] + 20
    assert scheduler.operation_state(operation).reserved_tokens > scheduler._operations[operation].authorization.max_reserved_tokens
    with pytest.raises(QuotaError, match="operation_token_budget_exceeded"):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    assert len(calls) == 1


def test_failed_unknown_attempt_charges_reliable_usage_above_estimate(tmp_path):
    repo, manifest, request = _prepared(tmp_path)
    client = _client(lambda _req: httpx.Response(503, json={"error": {"type": "temporary"},
        "usage": {"prompt_tokens": 5000, "completion_tokens": 100, "total_tokens": 5100}}))
    scheduler, operation, _profile, _policy = _schedule(repo, manifest, request, client)
    with pytest.raises(GroqGenerationError, match="server_error"):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    attempt = scheduler.attempts_for_operation(operation)[0]
    assert attempt.outcome == "outcome_unknown" and attempt.usage_reliable
    assert scheduler.operation_state(operation).reserved_tokens == 5100
    assert scheduler.operation_state(operation).reserved_tokens >= attempt.estimated_reserved_tokens


@pytest.mark.parametrize("finish_reason,tool_calls,category", [
    ("length", None, "incomplete_response"), ("tool_calls", [{"id": "t1"}], "unexpected_tool_call")])
def test_incomplete_and_tool_responses_are_received_but_unusable(tmp_path, finish_reason, tool_calls, category):
    repo, manifest, request = _prepared(tmp_path)
    calls = []

    def handler(http_request):
        calls.append(http_request)
        body = json.loads(_ok(http_request).content)
        body["choices"][0]["finish_reason"] = finish_reason
        if tool_calls is not None:
            body["choices"][0]["message"]["tool_calls"] = tool_calls
        return httpx.Response(200, json=body)

    client = _client(handler)
    scheduler, operation, _profile, _policy = _schedule(repo, manifest, request, client)
    with pytest.raises(GroqGenerationError, match=category):
        asyncio.run(scheduler.dispatch(operation_id=operation, stage="generate", manifest=manifest, request=request))
    attempt = scheduler.attempts_for_operation(operation)[0]
    assert attempt.outcome == "response_unusable" and attempt.transport.http_status == 200
    assert len(calls) == 1


def test_typed_research_dispatch_is_disabled_by_default(tmp_path):
    _, _, request = _prepared(tmp_path)
    calls = []
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: calls.append(req) or _ok(req)))
    client = GroqClient(GroqConfig(api_key=KEY, model="qwen/qwen3.8-27b", temperature=0.2,
        max_completion_tokens=256, reasoning_effort="low", structured_output_mode="strict"), client=http)
    with pytest.raises(GroqGenerationError, match="typed_research_dispatch_disabled"):
        asyncio.run(client.generate_typed(request))
    assert calls == []
