import pytest
import asyncio
import httpx
from pydantic import ValidationError

from scholarlens.core.grounded_synthesis import (ASPECT_IDS, SynthesisRequest, SynthesisPositionResponse,
    _synthesis_response_schema, prepare_grounded_synthesis)
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, EvidenceCandidate, ResearchScope
from scholarlens.core.research_retrieval import ResearchRetrievalRequest
from test_grounded_qa import _Search, _qa_system
from test_analysis_workflow import _setup
from scholarlens.adapters.groq import (groq_configuration_identity, groq_research_registration)
from scholarlens.core.grounded_synthesis import (GroundedSynthesisWorkflow, SynthesisConsentGrant,
    SynthesisCoverage, _validate_coverage_inventory, digest, open_saved_synthesis,
    GroundedSynthesisCandidate)
from scholarlens.core.research_scheduler import (ConsentConfirmation, ProviderRateLimit,
    ResearchInferenceScheduler)
from scholarlens.storage.research import ResearchPersistence
from test_typed_research_inference import _client
import json
import hashlib
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from scholarlens.core.grounded_synthesis import _synthesis_result_payload
from scholarlens.core.inference import serialize_manifest_request
from scholarlens.core.accounting import PreparedOutboundPayload, account_payload
from scholarlens.core.grounded_synthesis import SynthesisResponse, SYNTHESIS_PROMPT_VERSION
from scholarlens.core.accounting import accounting_identity
from scholarlens.core.verified_workflow import (ContractVersionBinding, VerifiedWorkflowContract,
    WorkflowStageBinding, create_verified_workflow, reserve_workflow_operation)
from scholarlens.storage.repository import PersistenceValidationError


def _synthesis_harness(tmp_path):
    repo, search, _old_consent, old_scheduler, _old_workflow, old_plan, _old_calls = _qa_system(
        tmp_path / "base", task_kind="cross_paper", paper_count=2)
    bindings = tuple(search.bindings)
    candidates = tuple(search.candidates)
    request = SynthesisRequest(workspace_id="w", paper_ids=tuple(x.paper_id for x in bindings),
        topic="synthetic test topic", aspect_ids=("evaluation_results", "limitations"))
    state, calls = {"time": 10.0, "preparation": None}, []

    def handler(_http_request):
        calls.append(_http_request)
        prep = state["preparation"]
        by_paper = {}
        for source in prep.manifest.sources:
            by_paper.setdefault(source.evidence.ownership.paper_id, source.evidence.evidence_id)
        aliases = {item.evidence_id: item.alias for item in prep.manifest.aliases}
        positions = []
        for aspect in prep.request_input.aspect_ids:
            for index, paper in enumerate(prep.request_input.paper_ids, 1):
                positions.append({"aspect_id": aspect, "paper_ref": f"P{index}", "status": "findings",
                    "coverage_note": "Synthetic fixture position.", "findings": [{
                        "finding_ref": f"f-{aspect}-{index}", "text": f"Synthetic finding for {paper}.",
                        "evidence_aliases": [aliases[by_paper[paper]]],
                        "scientific_conditions": ["synthetic condition"],
                        "relevant_limitations": ["synthetic limitation"]}]})
        content = json.dumps({"positions": positions, "relationships": []})
        if state.get("malformed"):
            content = "{ malformed provider JSON"
        return httpx.Response(200, json={"model": "qwen/qwen3.8-27b", "choices": [{"index": 0,
            "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 100, "total_tokens": 600}})

    client = _client(handler, max_retries=0)
    prior_registration = next(iter(old_scheduler._registrations.values()))
    registration = groq_research_registration(client, profile=prior_registration.capability_profile,
        policy=prior_registration.accounting_policy)

    class Consent:
        def __init__(self): self.authorizations = []; self.receipts = {}; self.confirmations = {}
        async def obtain_consent(self, authorization):
            receipt = "synthesis-test-receipt-" + authorization.identity[:16]
            self.confirmations[authorization.identity] = receipt
            return ConsentConfirmation(authorization_identity=authorization.identity, receipt_id=receipt)
        async def confirm_exact_synthesis(self, plan, authorization):
            receipt = "synthesis-test-receipt-" + authorization.identity[:16]
            self.authorizations.append(authorization)
            self.receipts[authorization.identity] = receipt
            return SynthesisConsentGrant(plan_identity=plan.plan_identity,
                authorization_identity=authorization.identity, receipt_id=receipt,
                reserved_tokens=plan.preparation.accounting.total_token_reservation)

    consent = Consent()
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(registration,), rate_limits={"groq": ProviderRateLimit(window_seconds=60,
            max_requests=50, max_reserved_tokens=300_000)}, dispatch_enabled=True,
        clock=lambda: state["time"], sleep=lambda _seconds: asyncio.sleep(0))
    prep = prepare_grounded_synthesis(repo, search, request, index_bindings=bindings,
        registration=registration, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=30, max_representations=60,
            max_content_bytes=2_000_000), reservation_limit=100_000)
    state["preparation"] = prep
    workflow = GroundedSynthesisWorkflow(repository=repo, scheduler=scheduler, consent=consent,
        persistence=ResearchPersistence(repo), monotonic=lambda: state["time"])
    workflow._validate_preparation(prep, 100_000)
    return {"repo": repo, "search": search, "bindings": bindings, "candidates": tuple(candidates),
        "request": request, "registration": registration, "preparation": prep, "state": state,
        "calls": calls, "consent": consent, "scheduler": scheduler, "workflow": workflow}


def test_request_accepts_topic_focused_and_five_paper_scope():
    request = SynthesisRequest(workspace_id="w", paper_ids=("p1", "p2", "p3", "p4", "p5"),
        topic="How is calibration evaluated?", aspect_ids=("evaluation_results",))
    assert request.paper_ids[-1] == "p5"
    assert request.aspect_ids == ("evaluation_results",)
    aspects_only = SynthesisRequest(workspace_id="w", paper_ids=("p1", "p2"),
        aspect_ids=("methodology",))
    assert aspects_only.topic is None


@pytest.mark.parametrize("paper_ids", [(), ("p1",), ("p1", "p1"), ("p1", "p2", "p3", "p4", "p5", "p6")])
def test_request_rejects_invalid_paper_inventory(paper_ids):
    with pytest.raises(ValidationError):
        SynthesisRequest(workspace_id="w", paper_ids=paper_ids, topic="topic", aspect_ids=(ASPECT_IDS[0],))


@pytest.mark.parametrize("aspects", [(), ("unknown",), ("methodology", "methodology")])
def test_request_rejects_invalid_aspect_inventory(aspects):
    with pytest.raises(ValidationError):
        SynthesisRequest(workspace_id="w", paper_ids=("p1", "p2"), topic="topic", aspect_ids=aspects)


def test_empty_position_must_be_explicit():
    position = SynthesisPositionResponse(aspect_id="methodology", paper_ref="P1",
        status="no_extracted_findings", findings=(), coverage_note="Retrieval found no usable passages.")
    assert position.status == "no_extracted_findings"
    with pytest.raises(ValidationError):
        SynthesisPositionResponse(aspect_id="methodology", paper_ref="P1",
            status="findings", findings=(), coverage_note="none")


def test_synthesis_scoped_schema_prompt_payload_and_empty_alias_scope(tmp_path):
    env = _synthesis_harness(tmp_path)
    prep = env["preparation"]
    from scholarlens.core.grounded_synthesis import SynthesisResponseValidationError, validate_synthesis_response
    schema = json.loads(prep.inference_request.response_schema_json)
    assert schema["$defs"]["SynthesisPositionResponse"]["properties"]["paper_ref"]["enum"] == ["P1", "P2"]
    aliases = sorted(item.alias for item in prep.manifest.aliases)
    assert schema["$defs"]["SynthesisFindingResponse"]["properties"]["evidence_aliases"]["items"]["enum"] == aliases
    prompt = prep.inference_request.messages[0].content[0].text
    assert "Canonical paper IDs identify application scope" in prompt
    assert "exact prompt-local value in Required positions" in prompt
    payload = json.loads(prep.payload.body)
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert payload["response_format"]["json_schema"]["schema"]["$defs"]["SynthesisPositionResponse"][
        "properties"]["paper_ref"]["enum"] == ["P1", "P2"]
    assert _synthesis_response_schema(prep.manifest, ())[
        "$defs"]["SynthesisFindingResponse"]["properties"]["evidence_aliases"]["items"].get("enum") is None
    assert prep.payload.payload_identity == prep.accounting.payload_identity
    assert env["workflow"]._validate_preparation(prep, 100_000) is None
    source = next(item for item in prep.manifest.sources
        if item.evidence.ownership.paper_id == prep.request_input.paper_ids[0])
    alias = next(item.alias for item in prep.manifest.aliases if item.evidence_id == source.evidence.evidence_id)
    valid_positions = [{"aspect_id": aspect, "paper_ref": f"P{index}",
        "status": "findings" if index == 1 and aspect == prep.request_input.aspect_ids[0]
            else "no_extracted_findings",
        "findings": ([{"finding_ref": "f1", "text": "Synthetic statement.",
            "evidence_aliases": [alias], "scientific_conditions": [], "relevant_limitations": []}]
            if index == 1 and aspect == prep.request_input.aspect_ids[0] else []),
        "coverage_note": "Synthetic structural test."}
        for aspect in prep.request_input.aspect_ids for index in (1, 2)]
    valid = json.dumps({"positions": valid_positions, "relationships": []})
    candidate = validate_synthesis_response(valid, prep.request_input, prep.manifest, namespace="scope-test")
    assert candidate.findings[0].semantic_status == "unverified"
    invalid_paper = json.loads(valid)
    invalid_paper["positions"][0]["paper_ref"] = "P0"
    with pytest.raises(SynthesisResponseValidationError):
        validate_synthesis_response(json.dumps(invalid_paper), prep.request_input, prep.manifest,
            namespace="scope-test")
    wrong_owner = json.loads(valid)
    other_paper_id = prep.request_input.paper_ids[1]
    evidence_owner = {item.evidence.evidence_id: item.evidence.ownership.paper_id for item in prep.manifest.sources}
    other_alias = next(item.alias for item in prep.manifest.aliases
        if evidence_owner[item.evidence_id] == other_paper_id)
    wrong_owner["positions"][0]["findings"][0]["evidence_aliases"] = [other_alias]
    with pytest.raises(SynthesisResponseValidationError):
        validate_synthesis_response(json.dumps(wrong_owner), prep.request_input, prep.manifest,
            namespace="scope-test")


def test_coverage_inventory_rejects_altered_order_gaps_and_count_status():
    request = SynthesisRequest(workspace_id="w", paper_ids=("p1", "p2"),
        aspect_ids=("methodology", "limitations"))
    coverage = tuple(SynthesisCoverage(aspect_id=a, paper_id=p, retrieved_count=0,
        status="empty") for a in request.aspect_ids for p in request.paper_ids)
    gaps = tuple(f"{item.aspect_id}:{item.paper_id}" for item in coverage)
    assert _validate_coverage_inventory(request, coverage, retrieval_gaps=gaps) == gaps
    with pytest.raises(ValueError, match="coverage"):
        _validate_coverage_inventory(request, tuple(reversed(coverage)), retrieval_gaps=gaps)
    with pytest.raises(ValueError, match="gaps"):
        _validate_coverage_inventory(request, coverage, retrieval_gaps=())
    with pytest.raises(ValidationError, match="count"):
        SynthesisCoverage(aspect_id="methodology", paper_id="p1", retrieved_count=1, status="empty")


@pytest.mark.parametrize("paper_count", [2, 5])
def test_prepares_deterministic_scoped_multiaspect_immutable_request_without_inference(tmp_path, paper_count):
    repo, prior, client, _consent, scheduler, _workflow, _plan, calls = _setup(
        tmp_path / str(paper_count), paper_count=paper_count)
    bindings = tuple(prior.query_results[0].result.index_bindings)
    candidates = []
    for binding in bindings:
        completed = repo.completed_snapshot("w", binding.snapshot_id)
        for evidence in completed.collection.evidence:
            candidates.append(EvidenceCandidate(paper_id=binding.paper_id, document_id=binding.document_id,
                snapshot_id=binding.snapshot_id, evidence_id=evidence.evidence_id, pdf_sha256=evidence.pdf_sha256,
                extraction_revision=evidence.extraction_revision, pipeline_version=evidence.pipeline_version,
                schema_version=evidence.schema_version))
    search = _Search(repo, bindings, tuple(candidates))
    request = SynthesisRequest(workspace_id="w", paper_ids=tuple(x.paper_id for x in bindings),
        topic="calibration performance", aspect_ids=("methodology", "evaluation_results"))
    prepared = prepare_grounded_synthesis(repo, search, request, index_bindings=bindings,
        registration=scheduler.registered_client(groq_configuration_identity(client.config)),
        requirements=AssemblyRequirements(), limits=CapacityLimits(max_evidence_objects=40,
            max_representations=80, max_content_bytes=2_000_000), reservation_limit=100_000)

    assert prepared.status == "prepared"
    assert tuple(item.query_key for item in prepared.retrieval.query_results) == request.aspect_ids
    assert len(prepared.coverage) == 2 * paper_count
    assert {(item.aspect_id, item.paper_id) for item in prepared.coverage} == {
        (aspect, paper) for aspect in request.aspect_ids for paper in request.paper_ids}
    assert all(item.status == "hits" for item in prepared.coverage)
    assert prepared.manifest.scope == ResearchScope(workspace_id="w", paper_ids=request.paper_ids)
    assert prepared.inference_request.manifest_id == prepared.manifest.manifest_id
    assert prepared.payload.payload_identity == prepared.accounting.payload_identity
    assert prepared.inference_request.response_schema_json
    assert "calibration performance" in prepared.inference_request.messages[0].content[0].text
    assert len(search.calls) == len(request.aspect_ids) * paper_count
    assert calls == []
    empty = _Search(repo, bindings, ())
    insufficient = prepare_grounded_synthesis(repo, empty, request, index_bindings=bindings,
        registration=scheduler.registered_client(groq_configuration_identity(client.config)),
        requirements=AssemblyRequirements(), limits=CapacityLimits(max_evidence_objects=40,
            max_representations=80, max_content_bytes=2_000_000), reservation_limit=100_000)
    assert insufficient.status == "insufficient_evidence" and insufficient.retrieval_gaps
    capacity_limited = prepare_grounded_synthesis(repo, search, request, index_bindings=bindings,
        registration=scheduler.registered_client(groq_configuration_identity(client.config)),
        requirements=AssemblyRequirements(), limits=CapacityLimits(max_evidence_objects=1,
            max_representations=80, max_content_bytes=2_000_000), reservation_limit=100_000)
    assert capacity_limited.status == "capacity_limited" and capacity_limited.capacity_exclusions
    budget_limited = prepare_grounded_synthesis(repo, search, request, index_bindings=bindings,
        registration=scheduler.registered_client(groq_configuration_identity(client.config)),
        requirements=AssemblyRequirements(), limits=CapacityLimits(max_evidence_objects=40,
            max_representations=80, max_content_bytes=2_000_000), reservation_limit=1)
    assert budget_limited.status == "budget_limited" and budget_limited.inference_request is None
    bad_snapshot = (bindings[0].model_copy(update={"snapshot_id": "0" * 64}), *bindings[1:])
    with pytest.raises(ValueError):
        prepare_grounded_synthesis(repo, search, request, index_bindings=bad_snapshot,
            registration=scheduler.registered_client(groq_configuration_identity(client.config)),
            requirements=AssemblyRequirements(), limits=CapacityLimits(max_evidence_objects=40,
                max_representations=80, max_content_bytes=2_000_000), reservation_limit=100_000)


def test_authorized_execution_persists_and_authoritatively_reopens_unverified_candidate(tmp_path):
    repo, search, old_consent, old_scheduler, _old_workflow, old_plan, _old_calls = _qa_system(
        tmp_path / "durable", task_kind="cross_paper", paper_count=2)
    bindings = tuple(search.bindings)
    request = SynthesisRequest(workspace_id="w", paper_ids=old_plan.paper_ids,
        topic="reported evaluation", aspect_ids=("evaluation_results", "limitations"))
    context, calls = {}, []

    def handler(http_request):
        calls.append(http_request)
        active_request = context["preparation"].request_input
        manifest = context["preparation"].manifest
        by_paper = {}
        for source in manifest.sources:
            by_paper.setdefault(source.evidence.ownership.paper_id, source.evidence.evidence_id)
        aliases = {item.evidence_id: item.alias for item in manifest.aliases}
        positions = []
        for aspect in active_request.aspect_ids:
            for index, paper in enumerate(active_request.paper_ids, 1):
                positions.append({"aspect_id": aspect, "paper_ref": f"P{index}", "status": "findings",
                    "coverage_note": "Synthetic source passage selected for this paper and aspect.",
                    "findings": [{"finding_ref": f"f-{aspect}-{index}",
                        "text": f"Synthetic finding for {paper}.",
                        "evidence_aliases": ["UNKNOWN" if context.get("invalid") else aliases[by_paper[paper]]],
                        "scientific_conditions": ["synthetic condition"],
                        "relevant_limitations": ["synthetic fixture"]}]})
        relationships = [{"relationship_ref": "rel-1",
            "kind": "agreement", "text": "Both selected papers report a finding.",
            "scientific_scope": "Synthetic reported evaluation", "material_dimensions": ["task"],
            "target_dimensions": [], "premise_refs": ["f-evaluation_results-1", "f-evaluation_results-2"]}]
        if "evaluation_results" not in active_request.aspect_ids:
            relationships = []
        response = {"positions": positions, "relationships": relationships}
        return httpx.Response(200, json={"model": "qwen/qwen3.8-27b", "choices": [{"index": 0,
            "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(response)}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 100, "total_tokens": 600}})

    client = _client(handler, max_retries=0)
    # Reuse the fixture's capability and accounting profiles while binding a fresh mocked transport.
    existing = next(iter(old_scheduler._registrations.values()))
    registration = groq_research_registration(client, profile=existing.capability_profile,
        policy=existing.accounting_policy)

    class Consent:
        def __init__(self): self.confirmations = {}; self.denied = False; self.calls = []
        async def obtain_consent(self, authorization):
            receipt = "synthesis-consent-" + authorization.identity[:16]
            self.confirmations[authorization.identity] = receipt
            return ConsentConfirmation(authorization_identity=authorization.identity, receipt_id=receipt)
        async def confirm_exact_synthesis(self, plan, authorization):
            self.calls.append((plan.plan_identity, authorization.identity))
            if self.denied: return None
            receipt = "synthesis-consent-" + authorization.identity[:16]
            return SynthesisConsentGrant(plan_identity=plan.plan_identity,
                authorization_identity=authorization.identity, receipt_id=receipt,
                reserved_tokens=plan.preparation.accounting.total_token_reservation)

    consent = Consent()
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(registration,), rate_limits={"groq": ProviderRateLimit(window_seconds=60,
            max_requests=50, max_reserved_tokens=200_000)}, dispatch_enabled=True,
        clock=lambda: 10.0, sleep=lambda _seconds: asyncio.sleep(0))
    preparation = prepare_grounded_synthesis(repo, search, request, index_bindings=bindings,
        registration=registration, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=20, max_representations=40,
            max_content_bytes=2_000_000), reservation_limit=100_000)
    context["preparation"] = preparation
    workflow = GroundedSynthesisWorkflow(repository=repo, scheduler=scheduler, consent=consent,
        persistence=ResearchPersistence(repo), monotonic=lambda: 10.0)
    transforms = []
    def transform_a(authorization, _plan):
        transforms.append(("a", authorization.identity))
        return authorization
    def transform_b(authorization, _plan):
        transforms.append(("b", authorization.identity))
        return authorization
    plan = workflow.execution_plan(preparation, reservation_limit=100_000, authorization_expires_at=1000.0)
    expired = workflow.execution_plan(preparation, reservation_limit=100_000, authorization_expires_at=0.0)
    assert asyncio.run(workflow.execute(expired)).status == "cancelled"
    consent.denied = True
    assert asyncio.run(workflow.execute(plan)).status == "cancelled"
    consent.denied = False
    save_checkpoint = workflow.persistence.save_prepared_request
    def fail_checkpoint(**_kwargs):
        raise OSError("synthetic prepared-request interruption")
    workflow.persistence.save_prepared_request = fail_checkpoint
    checkpoint_plan = workflow.execution_plan(preparation, reservation_limit=100_000,
        authorization_expires_at=999.0)
    checkpoint_failure = asyncio.run(workflow.execute(checkpoint_plan))
    workflow.persistence.save_prepared_request = save_checkpoint
    assert checkpoint_failure.status == "execution_failed" and checkpoint_failure.operation_id
    assert workflow.recover_operation("w", checkpoint_failure.operation_id).status == "not_attempted"
    altered_payload = preparation.payload.model_copy(update={"payload_identity": "0" * 64})
    altered = preparation.model_copy(update={"payload": altered_payload})
    with pytest.raises(ValidationError):
        workflow.execution_plan(altered, reservation_limit=100_000, authorization_expires_at=1000.0)
    schema = SynthesisResponse.model_json_schema()
    aliases = tuple(item.alias for item in preparation.manifest.aliases)
    prompt_text = preparation.inference_request.messages[0].content[0].text + " Altered."
    variants = []
    prompt_request = serialize_manifest_request(preparation.manifest, selected_aliases=aliases,
        prompt=prompt_text, settings=registration.inference_settings, response_schema=schema)
    prompt_payload = registration.prepare_payload(prompt_request)
    prompt_accounting = account_payload(request_identity=prompt_request.request_identity, payload=prompt_payload,
        profile=registration.capability_profile, policy=registration.accounting_policy)
    variants.append(preparation.model_copy(update={"inference_request": prompt_request,
        "payload": prompt_payload, "accounting": prompt_accounting,
        "prompt_identity": digest({"version": SYNTHESIS_PROMPT_VERSION, "prompt": prompt_text})}))
    alias_request = serialize_manifest_request(preparation.manifest, selected_aliases=aliases[:-1],
        prompt=preparation.inference_request.messages[0].content[0].text,
        settings=registration.inference_settings, response_schema=schema)
    alias_payload = registration.prepare_payload(alias_request)
    alias_accounting = account_payload(request_identity=alias_request.request_identity, payload=alias_payload,
        profile=registration.capability_profile, policy=registration.accounting_policy)
    variants.append(preparation.model_copy(update={"inference_request": alias_request,
        "payload": alias_payload, "accounting": alias_accounting}))
    changed_settings = registration.inference_settings.model_copy(update={"temperature": 0.25})
    settings_request = serialize_manifest_request(preparation.manifest, selected_aliases=aliases,
        prompt=preparation.inference_request.messages[0].content[0].text,
        settings=changed_settings, response_schema=schema)
    changed_body = json.loads(preparation.payload.body)
    changed_body["temperature"] = 0.25
    changed_payload = PreparedOutboundPayload(payload_version=preparation.payload.payload_version,
        body=json.dumps(changed_body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(),
        payload_identity=__import__("hashlib").sha256(json.dumps(changed_body, sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode()).hexdigest())
    changed_accounting = account_payload(request_identity=settings_request.request_identity,
        payload=changed_payload, profile=registration.capability_profile,
        policy=registration.accounting_policy)
    changed_configuration = digest({"client": registration.configuration_identity,
        "capability": registration.capability_profile.identity,
        "accounting": registration.accounting_policy.identity, "settings": changed_settings})
    variants.append(preparation.model_copy(update={"inference_request": settings_request,
        "payload": changed_payload, "accounting": changed_accounting,
        "model_settings_identity": digest(changed_settings), "configuration_identity": changed_configuration}))
    altered_coverage = (preparation.coverage[0].model_copy(update={
        "retrieved_count": preparation.coverage[0].retrieved_count + 1}), *preparation.coverage[1:])
    variants.extend((preparation.model_copy(update={"coverage": altered_coverage}),
        preparation.model_copy(update={"retrieval_gaps": ("methodology:p1",)}),
        preparation.model_copy(update={"representation_exclusions": ("invented-exclusion",)})))
    consent_calls_before = len(consent.calls)
    for variant in variants:
        altered_plan = workflow.execution_plan(variant, reservation_limit=100_000,
            authorization_expires_at=1000.0)
        assert asyncio.run(workflow.execute(altered_plan)).status == "execution_failed"
    assert len(consent.calls) == consent_calls_before and calls == []
    assert calls == []
    persist_result = workflow._persist_result
    def fail_once(*_args, **_kwargs):
        raise OSError("synthetic result bundle interruption")
    workflow._persist_result = fail_once
    operations_before_generation = set(ResearchPersistence(repo).list_operation_ids("w"))
    with pytest.raises(OSError, match="synthetic result bundle interruption"):
        asyncio.run(workflow.execute(plan, authorization_transform=transform_a))
    operation_id = (set(ResearchPersistence(repo).list_operation_ids("w")) - operations_before_generation).pop()
    assert len(calls) == 1
    workflow._persist_result = persist_result
    result = workflow.recover_operation("w", operation_id)

    assert result.status == "synthesized", result.reason
    assert result.candidate.semantic_status == "unverified"
    assert len(result.candidate.positions) == len(request.aspect_ids) * len(request.paper_ids)
    assert len(result.candidate.relationships) == 1
    duplicate_slot = result.candidate.model_dump(mode="python")
    duplicate_slot["positions"][1]["paper_id"] = duplicate_slot["positions"][0]["paper_id"]
    duplicate_slot["candidate_id"] = digest({k: v for k, v in duplicate_slot.items() if k != "candidate_id"})
    with pytest.raises(ValidationError, match="every requested"):
        GroundedSynthesisCandidate.model_validate(duplicate_slot)
    orphan = result.candidate.model_dump(mode="python")
    orphan["positions"][0]["finding_ids"] = ()
    orphan["positions"][0]["status"] = "no_extracted_findings"
    orphan["candidate_id"] = digest({k: v for k, v in orphan.items() if k != "candidate_id"})
    with pytest.raises(ValidationError, match="exactly one position"):
        GroundedSynthesisCandidate.model_validate(orphan)
    repeated_premise = result.candidate.model_dump(mode="python")
    first_finding = repeated_premise["relationships"][0]["premise_finding_ids"][0]
    repeated_premise["relationships"][0]["premise_finding_ids"] = (first_finding, first_finding)
    repeated_premise["candidate_id"] = digest({k: v for k, v in repeated_premise.items() if k != "candidate_id"})
    with pytest.raises(ValidationError, match="duplicate"):
        GroundedSynthesisCandidate.model_validate(repeated_premise)
    # Interleave concurrent recovery persistence calls for the same attempt.
    # Both must converge on the existing immutable result bundle.
    barrier = Barrier(2)
    original_ids = workflow.persistence.result_ids_for_stage
    def interleaved_ids(*args):
        found = original_ids(*args)
        barrier.wait(timeout=5)
        return found
    workflow.persistence.result_ids_for_stage = interleaved_ids
    body = _synthesis_result_payload(preparation, result.candidate)
    with ThreadPoolExecutor(max_workers=2) as executor:
        bundles = list(executor.map(lambda _: workflow._persist_result(preparation, result.operation_id,
            result.attempt_id, body, validation="valid"), range(2)))
    workflow.persistence.result_ids_for_stage = original_ids
    assert bundles[0].result_id == bundles[1].result_id == result.result_id
    assert len(ResearchPersistence(repo).result_ids_for_stage("w", result.operation_id, "grounded_synthesis")) == 1
    invalid_request = request.model_copy(update={"topic": "different topic for invalid response"})
    invalid_preparation = prepare_grounded_synthesis(repo, search, invalid_request,
        index_bindings=bindings, registration=registration, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=20, max_representations=40,
            max_content_bytes=2_000_000), reservation_limit=100_000)
    context["preparation"], context["invalid"] = invalid_preparation, True
    invalid_plan = workflow.execution_plan(invalid_preparation, reservation_limit=100_000,
        authorization_expires_at=1000.0)
    invalid_persist = workflow._persist_result
    def fail_invalid_once(*_args, **_kwargs):
        workflow._persist_result = invalid_persist
        raise OSError("synthetic invalid diagnostic interruption")
    workflow._persist_result = fail_invalid_once
    prior_operations = set(ResearchPersistence(repo).list_operation_ids("w"))
    with pytest.raises(OSError, match="invalid diagnostic interruption"):
        asyncio.run(workflow.execute(invalid_plan, authorization_transform=transform_b))
    invalid_operation = (set(ResearchPersistence(repo).list_operation_ids("w")) - prior_operations).pop()
    invalid = workflow.recover_operation("w", invalid_operation)
    assert invalid.status == "invalid_response" and invalid.result_id
    invalid_recovered = workflow.recover_operation("w", invalid.operation_id)
    assert invalid_recovered.status == "invalid_response"
    assert invalid_recovered.result_id == invalid.result_id
    assert [item[0] for item in transforms] == ["a", "b"]
    context["invalid"] = False
    aspect_only_request = SynthesisRequest(workspace_id="w", paper_ids=request.paper_ids,
        topic=None, aspect_ids=("methodology",))
    aspect_only_preparation = prepare_grounded_synthesis(repo, search, aspect_only_request,
        index_bindings=bindings, registration=registration, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=20, max_representations=40,
            max_content_bytes=2_000_000), reservation_limit=100_000)
    context["preparation"] = aspect_only_preparation
    aspect_only_plan = workflow.execution_plan(aspect_only_preparation, reservation_limit=100_000,
        authorization_expires_at=1000.0)
    aspect_only = asyncio.run(workflow.execute(aspect_only_plan))
    assert aspect_only.status == "synthesized" and aspect_only.candidate.topic is None
    aspect_only_reopened = open_saved_synthesis(ResearchPersistence(repo), "w", aspect_only.result_id)
    assert aspect_only_reopened.candidate.topic is None
    with repo.database.transaction() as db:
        db.execute("DELETE FROM retrieval_indexes WHERE workspace_id=?", ("w",))
    reopened = open_saved_synthesis(ResearchPersistence(repo), "w", result.result_id)
    assert reopened.candidate == result.candidate
    assert len(calls) == 3
    recovered = workflow.recover_operation("w", result.operation_id)
    assert recovered.result_id == result.result_id
    assert len(calls) == 3
    attempt = ResearchPersistence(repo).load_attempt("w", result.attempt_id)
    outcome = ResearchPersistence(repo).load_attempt_outcome("w", result.attempt_id)
    assert attempt.request_identity == preparation.inference_request.request_identity
    assert outcome.outcome == "succeeded" and outcome.provider_usage.total_tokens == 600


def test_dispatch_rejects_valid_but_mismatched_retrieval_and_manifest_inventory(tmp_path):
    env = _synthesis_harness(tmp_path)
    original = env["preparation"]
    subset_inventory = (next(item for item in env["candidates"]
        if item.paper_id == original.request_input.paper_ids[0]),)
    alternate_search = _Search(env["repo"], env["bindings"], subset_inventory)
    alternate = prepare_grounded_synthesis(env["repo"], alternate_search, original.request_input,
        index_bindings=env["bindings"], registration=env["registration"],
        requirements=AssemblyRequirements(), limits=CapacityLimits(max_evidence_objects=30,
            max_representations=60, max_content_bytes=2_000_000), reservation_limit=100_000)
    # Every artifact below is independently valid and mutually bound to the alternate
    # manifest. Only the recorded retrieval inventory and manifest inventory disagree.
    mismatched = original.model_copy(update={
        "manifest": alternate.manifest, "inference_request": alternate.inference_request,
        "payload": alternate.payload, "accounting": alternate.accounting,
        "evidence_manifest_identity": alternate.evidence_manifest_identity,
        "source_snapshot_ids": alternate.source_snapshot_ids,
        "representation_exclusions": alternate.representation_exclusions,
        "capacity_exclusions": alternate.capacity_exclusions,
        "prompt_identity": alternate.prompt_identity, "schema_identity": alternate.schema_identity,
        "model_settings_identity": alternate.model_settings_identity,
        "configuration_identity": alternate.configuration_identity})
    assert mismatched.manifest.manifest_id == mismatched.inference_request.manifest_id
    assert mismatched.payload.payload_identity == mismatched.accounting.payload_identity
    assert len(mismatched.manifest.candidate_priority) == 1
    assert len(original.retrieval.query_results[0].result.candidates) == 2
    plan = env["workflow"].execution_plan(mismatched, reservation_limit=100_000,
        authorization_expires_at=1000.0)
    result = asyncio.run(env["workflow"].execute(plan))
    assert result.status == "execution_failed", result.reason
    assert env["consent"].authorizations == [] and env["calls"] == []


def _authorize_synthesis_without_dispatch(env, *, expiry=1000.0, stop=None):
    workflow = env["workflow"]
    plan = workflow.execution_plan(env["preparation"], reservation_limit=100_000,
        authorization_expires_at=expiry)
    authorization = workflow._authorization(plan)
    grant = asyncio.run(env["consent"].confirm_exact_synthesis(plan, authorization))
    operation_id = asyncio.run(env["scheduler"].authorize_operation(authorization,
        expected_receipt_id=grant.receipt_id))
    env["workflow"].persistence.save_prepared_request(operation_id=operation_id,
        stage_id="grounded_synthesis", manifest=plan.preparation.manifest,
        request=plan.preparation.inference_request, payload=plan.preparation.payload,
        accounting=plan.preparation.accounting, created_at_utc=datetime.now(timezone.utc))
    if stop == "cancel":
        env["scheduler"].cancel(operation_id)
    elif stop == "revoke":
        env["scheduler"].revoke(operation_id)
    elif stop == "expire":
        env["state"]["time"] = expiry + 1
    return operation_id


@pytest.mark.parametrize(("stop", "expected"), [
    ("cancel", "cancelled"), ("expire", "cancelled"), ("revoke", "cancelled"),
    (None, "not_attempted")])
def test_checkpointed_zero_attempt_recovery_respects_terminal_scheduler_state(tmp_path, stop, expected):
    env = _synthesis_harness(tmp_path)
    operation_id = _authorize_synthesis_without_dispatch(env, stop=stop)
    result = env["workflow"].recover_operation("w", operation_id)
    assert result.status == expected and result.operation_id == operation_id
    assert env["calls"] == []
    assert env["scheduler"].attempts_for_operation(operation_id) == ()


def test_concurrent_first_result_bundle_writes_converge_and_reopen(tmp_path, monkeypatch):
    env = _synthesis_harness(tmp_path)
    workflow, persistence = env["workflow"], env["workflow"].persistence
    original_persist = workflow._persist_result
    def interrupt_after_transport(*_args, **_kwargs):
        raise OSError("stop before first result write")
    workflow._persist_result = interrupt_after_transport
    before = set(persistence.list_operation_ids("w"))
    with pytest.raises(OSError, match="before first result write"):
        asyncio.run(workflow.execute(workflow.execution_plan(env["preparation"],
            reservation_limit=100_000, authorization_expires_at=1000.0)))
    operation_id = (set(persistence.list_operation_ids("w")) - before).pop()
    workflow._persist_result = original_persist
    attempts = workflow.scheduler.attempts_for_operation(operation_id)
    assert len(attempts) == 1 and persistence.result_ids_for_stage("w", operation_id, "grounded_synthesis") == ()
    response = persistence.load_attempt_response("w", attempts[0].attempt_identity)
    from scholarlens.core.grounded_synthesis import validate_synthesis_response
    candidate = validate_synthesis_response(response.content, env["request"], env["preparation"].manifest,
        namespace=operation_id)
    body = _synthesis_result_payload(env["preparation"], candidate)
    barrier = Barrier(2)
    original_result_ids = persistence.result_ids_for_stage
    observed = []
    def synchronize_absence(*args):
        result_ids = original_result_ids(*args)
        observed.append(result_ids)
        barrier.wait(timeout=5)
        return result_ids
    monkeypatch.setattr(persistence, "result_ids_for_stage", synchronize_absence)
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: workflow._persist_result(env["preparation"], operation_id,
            attempts[0].attempt_identity, body, validation="valid"), range(2)))
    monkeypatch.setattr(persistence, "result_ids_for_stage", original_result_ids)
    assert observed == [(), ()]
    assert results[0].result_id == results[1].result_id
    saved, provenance = persistence.load_result("w", results[0].result_id)
    assert provenance.attempt_id == attempts[0].attempt_identity
    with env["repo"].database.connection() as db:
        dependencies = db.execute("SELECT dependency_number,dependency_kind,manifest_id,evidence_id,snapshot_id FROM research_result_dependencies WHERE workspace_id=? AND result_id=? ORDER BY dependency_number",
            ("w", saved.result_id)).fetchall()
    assert provenance.operation_id == operation_id and provenance.stage_id == "grounded_synthesis"
    assert dependencies[0]["dependency_number"] == 0 and dependencies[0]["dependency_kind"] == "manifest"
    assert dependencies[0]["manifest_id"] == env["preparation"].manifest.manifest_id
    expected_sources = tuple((index, source.evidence.evidence_id,
        next(item.candidate.snapshot_id for item in env["preparation"].manifest.candidate_bindings
            if item.candidate.evidence_id == source.evidence.evidence_id))
        for index, source in enumerate(env["preparation"].manifest.sources, 1))
    assert tuple((row["dependency_number"], row["evidence_id"], row["snapshot_id"])
        for row in dependencies[1:]) == expected_sources
    assert open_saved_synthesis(persistence, "w", saved.result_id).candidate == candidate
    assert len(env["calls"]) == 1


def test_invocation_local_transform_attaches_exact_synthesis_reservation(tmp_path):
    env = _synthesis_harness(tmp_path)
    persistence, workflow = env["workflow"].persistence, env["workflow"]
    successful = []
    transformed_identities = []
    for sequence in (1, 2):
        contract = VerifiedWorkflowContract.build(workflow_type="research_synthesis", workspace_id="w",
            paper_ids=env["request"].paper_ids, original_input={"invocation": sequence},
            contract_versions=(ContractVersionBinding(name="grounded_synthesis",
                version="grounded-synthesis-v1"),), token_ceiling=100_000, request_ceiling=1)
        create_verified_workflow(persistence, contract)
        reservation_id = digest({"synthesis-reservation": sequence})
        plan = workflow.execution_plan(env["preparation"], reservation_limit=100_000,
            authorization_expires_at=1000.0 + sequence)
        original = workflow._authorization(plan)

        def make_stage_binding(authorization):
            stage = authorization.stages[0]
            return WorkflowStageBinding(stage_id=stage.stage,
                request_identity=stage.initial_request_identity, payload_identity=stage.initial_payload_identity,
                accounting_identity=accounting_identity(env["preparation"].accounting),
                reserved_tokens=env["preparation"].accounting.total_token_reservation)

        # Verify unknown purposes are rejected even under the correct workflow type.
        unknown_purpose = original.model_copy(update={"purpose": "custom_synthesis:v1:unknown"})
        with pytest.raises(PersistenceValidationError, match="purpose"):
            reserve_workflow_operation(persistence, unknown_purpose, workflow_id=contract.workflow_id,
                role="grounded_generation", reservation_id=digest({"unknown": sequence}),
                stages=(make_stage_binding(unknown_purpose),))

        # A synthesis purpose cannot be attached to a Q&A workflow contract.
        incompatible = VerifiedWorkflowContract.build(workflow_type="verified_qa", workspace_id="w",
            paper_ids=env["request"].paper_ids, original_input={"wrong-owner": sequence},
            contract_versions=(ContractVersionBinding(name="grounded_qa", version="grounded-qa-v2"),),
            token_ceiling=100_000, request_ceiling=1)
        create_verified_workflow(persistence, incompatible)
        with pytest.raises(PersistenceValidationError, match="incompatible with its workflow contract"):
            reserve_workflow_operation(persistence, original, workflow_id=incompatible.workflow_id,
                role="grounded_generation", reservation_id=digest({"wrong-owner": sequence}),
                stages=(make_stage_binding(original),))

        def bind_invocation(authorization, _plan, *, contract=contract, reservation_id=reservation_id):
            transformed = reserve_workflow_operation(persistence, authorization, workflow_id=contract.workflow_id,
                role="grounded_generation", reservation_id=reservation_id,
                stages=(make_stage_binding(authorization),))
            transformed_identities.append((authorization.identity, transformed.identity))
            return transformed

        result = asyncio.run(workflow.execute(plan, authorization_transform=bind_invocation))
        assert result.status == "synthesized", result.reason
        durable_operation = persistence.load_operation_contract("w", result.operation_id)
        durable_auth = persistence.load_authorization("w", durable_operation.authorization_id)
        assert transformed_identities[-1][0] == original.identity
        assert transformed_identities[-1][1] != original.identity
        assert (durable_auth.workflow_id, durable_auth.workflow_reservation_id,
            durable_auth.workflow_role) == (contract.workflow_id, reservation_id, "grounded_generation")
        consent_auth = env["consent"].authorizations[-1]
        assert consent_auth.identity == transformed_identities[-1][1]
        receipt = env["consent"].receipts[consent_auth.identity]
        assert env["consent"].receipts[consent_auth.identity] == \
            "synthesis-test-receipt-" + consent_auth.identity[:16]
        assert env["consent"].confirmations[consent_auth.identity] == receipt
        assert durable_auth.purpose == consent_auth.purpose
        assert durable_auth.consent_receipt_identity == hashlib.sha256(receipt.encode()).hexdigest()
        reservation = next(row for row in persistence.workflow_record("w", contract.workflow_id)["reservations"]
            if row["reservation_id"] == reservation_id)
        assert reservation["state"] == "attached" and reservation["operation_id"] == result.operation_id
        successful.append((contract.workflow_id, reservation_id, result))

    assert successful[0][0] != successful[1][0] and successful[0][1] != successful[1][1]
    assert [auth.workflow_reservation_id for auth in env["consent"].authorizations] == [
        successful[0][1], successful[1][1]]
    assert all(open_saved_synthesis(persistence, "w", item[2].result_id).candidate == item[2].candidate
        for item in successful)
    assert len(env["calls"]) == 2


def test_internal_response_validator_failure_recovers_as_valid_candidate(tmp_path, monkeypatch):
    env = _synthesis_harness(tmp_path)
    before = set(env["workflow"].persistence.list_operation_ids("w"))
    from scholarlens.core import grounded_synthesis as synthesis_module
    original_validator = synthesis_module.validate_synthesis_response
    def internal_failure(*_args, **_kwargs):
        raise RuntimeError("injected internal validator defect")
    monkeypatch.setattr(synthesis_module, "validate_synthesis_response", internal_failure)
    with pytest.raises(RuntimeError, match="internal validator defect"):
        asyncio.run(env["workflow"].execute(env["workflow"].execution_plan(env["preparation"],
            reservation_limit=100_000, authorization_expires_at=1000.0)))
    operation_id = (set(env["workflow"].persistence.list_operation_ids("w")) - before).pop()
    assert env["workflow"].persistence.result_ids_for_stage("w", operation_id, "grounded_synthesis") == ()
    attempt = env["workflow"].scheduler.attempts_for_operation(operation_id)[0]
    assert env["workflow"].persistence.load_attempt_response("w", attempt.attempt_identity)
    monkeypatch.setattr(synthesis_module, "validate_synthesis_response", original_validator)
    recovered = env["workflow"].recover_operation("w", operation_id)
    assert recovered.status == "synthesized" and recovered.candidate.semantic_status == "unverified"
    assert env["workflow"].persistence.result_ids_for_stage("w", operation_id, "grounded_synthesis") == (
        recovered.result_id,)
    assert len(env["calls"]) == 1
