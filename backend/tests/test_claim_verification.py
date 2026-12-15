import asyncio
import hashlib
import json
import types
from datetime import datetime, timezone

import httpx
import pytest
from pydantic import ValidationError

from scholarlens.adapters.groq import GroqClient, groq_configuration_identity, groq_research_registration
from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
from scholarlens.core.analysis import EXTRACTION_GROUPS, FIELD_DEFINITIONS
from scholarlens.core.analysis_workflow import StructuredAnalysisWorkflow
from scholarlens.core.evidence import (AssetReference, CaptionRelationship, EvidenceCollection,
    ExtractionState, FigureEvidence, Ownership, TableCell, TableEvidence, TextEvidence,
    canonical_evidence_id)
from scholarlens.core.claim_verification import (ClaimEvidence, ClaimEvidencePermission,
    DecisionEvidenceReference, PlannedCandidateOutcome, PreparedVerificationBatch,
    ValidatedVerificationDecision, VerificationBatchPlan, VerificationCandidate,
    VerificationCapacityError, VerificationEvidenceAssembly, VerificationParentRef,
    VerificationSupplementaryOutcome, VerificationSupplementaryPlan,
    assemble_verification_evidence, assemble_verification_evidence_from_parents,
    candidates_from_persisted_result, derive_supplementary_query,
    evaluate_table_policy_compatibility, plan_verification_batches,
    plan_verification_batches_from_parents, prepare_verification_batch,
    validate_verification_response, verification_response_schema, verify_persisted_candidate)
from scholarlens.core.grounded_qa import GroundedQAConsentGrant, GroundedQAWorkflow
from scholarlens.core.models import EvidenceRetrievalHit, ResolvedEvidenceHit
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, EvidenceCandidate, ResearchScope
from scholarlens.core.research_retrieval import (QueryCoverage, ResearchIndexBinding,
    ResearchOrchestrationResult, ResearchQueryRetrieval, ResearchRetrievalIntegrityError,
    ResearchRetrievalRequest, ResearchRetrievalResult, ResearchRetrievedCandidate)
from scholarlens.core.research_scheduler import ConsentConfirmation, ProviderRateLimit, ResearchInferenceScheduler
from scholarlens.core.retrieval import PreparedQueryVector
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.database import SQLiteDatabase
from scholarlens.storage.repository import LocalRepository
from scholarlens.storage.research import (ResearchCacheContract, ResearchPersistence,
    ResearchResultContract, ResearchResultDependency, ResearchResultProvenance, binary_safe_dumps)
from test_analysis_workflow import BatchConsent, _setup
from test_grounded_qa import _qa_system
from test_research_evidence_sources import _image_fixture
from test_typed_research_inference import _client


def _candidate(paper="p"):
    data = dict(modality="text", ownership=Ownership(workspace_id="w", paper_id=paper, document_id="d"),
        pdf_sha256="a" * 64, extraction_revision="r", schema_version="1", pipeline_version="pipe",
        page_number=1, extraction=ExtractionState(status="complete"), original_text="Result was 9 units.",
        extraction_origin="ocr")
    evidence = TextEvidence(evidence_id=canonical_evidence_id("d", "a" * 64, "r", data), **data)
    return VerificationCandidate.build(workspace_id="w", paper_id=paper, parent_result_id="b" * 64,
        parent_manifest_id="c" * 64, workflow="grounded_qa", finding_location="findings[0]",
        original_text="Result was 9 units.", scientific_conditions=("at 30 C",),
        relevant_limitations=("single site",), cited_evidence=(ClaimEvidence(evidence_id=evidence.evidence_id,
            evidence=evidence),))


def test_candidate_identity_and_context_are_stable():
    first = _candidate()
    second = _candidate()
    assert first == second
    assert first.candidate_id == second.candidate_id
    assert first.scientific_conditions == ("at 30 C",)
    assert first.relevant_limitations == ("single site",)
    with pytest.raises(ValidationError):
        VerificationCandidate.model_validate(first.model_dump() | {"original_text": "altered"})


def _groq_registration(tmp_path, *, model="qwen/qwen3.8-27b", supports_images=True,
                       context_tokens=100_000, max_payload_bytes=2_000_000, max_images=20,
                       max_image_bytes=1_000_000, max_encoded_image_bytes=2_000_000):
    client = _client(lambda _req: pytest.fail("verification preparation must never call provider"),
        model=model, max_retries=0)
    profile = ModelCapabilityProfile(profile_id="verif-test", version="v1", model_id=client.config.model,
        supports_images=supports_images, context_tokens=context_tokens,
        max_completion_tokens=client.config.max_completion_tokens,
        max_payload_bytes=max_payload_bytes, max_images=max_images,
        max_image_bytes=max_image_bytes, max_encoded_image_bytes=max_encoded_image_bytes)
    policy = AccountingPolicy(policy_id="verif-test", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    return groq_research_registration(client, profile=profile, policy=policy)


def _single_batch_fixture(tmp_path):
    repo, _ret, _cl, _con, _sch, workflow, plan, _calls = _setup(tmp_path, findings=True)
    executed = asyncio.run(workflow.execute(plan))
    persistence = ResearchPersistence(repo)
    candidates = candidates_from_persisted_result(persistence, "w", executed.groups[0].result_id,
        "structured_analysis", analysis_workflow=workflow)[:1]
    reg = _groq_registration(tmp_path)
    batch = prepare_verification_batch(persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)),
        candidates, registration=reg,
        limits=CapacityLimits(max_evidence_objects=10, max_representations=20, max_content_bytes=500_000),
        accounting_limit=50_000)
    return batch


def test_exact_decision_coverage_and_claim_evidence_permissions(tmp_path):
    batch = _single_batch_fixture(tmp_path)
    alias = next(iter(batch.claim_permissions[0].evidence_aliases))
    payload = {"decisions": [{"claim_alias": "C1", "verdict": "supported",
        "justification": "The cited result establishes the finding.", "evidence_aliases": [alias]}]}
    decisions = validate_verification_response(json.dumps(payload), batch)
    assert decisions[0].original_text == batch.candidates[0].original_text
    assert decisions[0].batch_identity == batch.batch_identity
    assert decisions[0].evidence[0].association == "direct_citation"
    payload["decisions"][0]["evidence_aliases"] = ["e999"]
    with pytest.raises(ValueError):
        validate_verification_response(json.dumps(payload), batch)


@pytest.mark.parametrize("decisions", [[], [
    {"claim_alias": "C1", "verdict": "supported", "justification": "x", "evidence_aliases": ["e1"]},
    {"claim_alias": "C1", "verdict": "supported", "justification": "x", "evidence_aliases": ["e1"]}],
    [{"claim_alias": "C2", "verdict": "supported", "justification": "x", "evidence_aliases": ["e1"]}]])
def test_missing_duplicate_and_unexpected_decisions_rejected(tmp_path, decisions):
    batch = _single_batch_fixture(tmp_path)
    with pytest.raises((ValueError, ValidationError)):
        validate_verification_response(json.dumps({"decisions": decisions}), batch)


def test_invalid_verdict_or_evidence_free_support_rejected_but_insufficient_allowed(tmp_path):
    batch = _single_batch_fixture(tmp_path)
    alias = next(iter(batch.claim_permissions[0].evidence_aliases))
    for verdict, refs in (("unknown", [alias]), ("supported", []), ("unsupported", [])):
        body = {"decisions": [{"claim_alias": "C1", "verdict": verdict,
            "justification": "Reason", "evidence_aliases": refs}]}
        with pytest.raises((ValueError, ValidationError)):
            validate_verification_response(json.dumps(body), batch)
    body = {"decisions": [{"claim_alias": "C1", "verdict": "insufficient_evidence",
        "justification": "The cited evidence does not resolve this.", "evidence_aliases": []}]}
    result = validate_verification_response(json.dumps(body), batch)
    assert result[0].verdict == "insufficient_evidence" and result[0].evidence == ()


def test_schema_requires_exact_alias_enumeration_and_omits_unique_items():
    schema = verification_response_schema(("C1", "C2"))
    assert schema["properties"]["decisions"]["maxItems"] == 2
    assert schema["properties"]["decisions"]["items"]["properties"]["claim_alias"]["enum"] == ["C1", "C2"]
    assert "uniqueItems" not in schema["properties"]["decisions"]["items"]["properties"]["evidence_aliases"]


def test_structured_analysis_reopening_and_candidate_reconstruction_from_sqlite(tmp_path):
    repo, _retrieval, client, _consent, scheduler, workflow, plan, _calls = _setup(
        tmp_path, multimodal=True, findings=True, multiple_findings=True, partial_first_field=True)
    executed = asyncio.run(workflow.execute(plan))
    assert executed.status == "completed"
    target = executed.groups[0]
    assert target.result_id is not None and target.status == "partial_evidence"

    persistence = ResearchPersistence(repo)
    reopened = workflow.open_saved_group("w", target.result_id)
    assert reopened.execution_source == "saved_history"
    assert reopened.result_id == target.result_id
    assert reopened.paper_id == "p"
    assert reopened.group_name == target.group_name
    assert reopened.result == target.result
    expected_field_order = tuple(field.name for field in EXTRACTION_GROUPS[0].fields)
    assert tuple(reopened.result.fields) == expected_field_order

    from_persistence = candidates_from_persisted_result(persistence, "w", target.result_id, "structured_analysis")
    from_workflow = candidates_from_persisted_result(persistence, "w", target.result_id,
        "structured_analysis", analysis_workflow=workflow)
    assert from_persistence == from_workflow
    assert len(from_persistence) == 8
    first = from_persistence[0]
    assert first.workspace_id == "w" and first.paper_id == "p"
    assert first.parent_result_id == target.result_id
    assert first.parent_manifest_id == reopened.manifest_id
    assert first.workflow == "structured_analysis"
    assert first.finding_location == "fields.research_problem.findings[0]"
    assert first.original_text == "Accuracy was 91.2% under five-fold validation."
    assert first.scientific_conditions == ("five-fold validation",)
    assert first.relevant_limitations == ("single synthetic cohort",)
    assert first.semantic_status == "unverified"
    assert len(first.cited_evidence) == 1 and first.cited_evidence[0].origin == "original"
    assert verify_persisted_candidate(persistence, first, analysis_workflow=workflow) == first

    # Missing or corrupted source asset on disk fails closed when reopening multimodal results.
    manifest = persistence.load_manifest("w", reopened.manifest_id)
    image_rep = next(rep for rep in manifest.representations if rep.modality == "image")
    image_binding = next(item.candidate for item in manifest.candidate_bindings
        if item.candidate.evidence_id == image_rep.evidence_id)
    asset_path = repo.resolve_snapshot_asset("w", image_binding.snapshot_id, AssetReference(
        asset_id=image_rep.asset_id, content_sha256=image_rep.content_sha256,
        media_type=image_rep.media_type))
    asset_path.unlink()
    with pytest.raises(Exception):
        workflow.open_saved_group("w", target.result_id)
    with pytest.raises(Exception):
        candidates_from_persisted_result(persistence, "w", target.result_id, "structured_analysis")


def test_grounded_qa_reuses_open_saved_answer_for_candidate_reconstruction(tmp_path, monkeypatch):
    repo, _search, _consent, _scheduler, workflow, plan, _calls = _qa_system(
        tmp_path / "cross", task_kind="cross_paper", paper_count=2)
    executed = asyncio.run(workflow.execute(plan))
    assert executed.status == "answered" and executed.result_id is not None

    calls = []
    original_open = workflow.open_saved_answer

    def counted_open(workspace_id, result_id):
        calls.append((workspace_id, result_id))
        return original_open(workspace_id, result_id)

    monkeypatch.setattr(workflow, "open_saved_answer", counted_open)
    persistence = ResearchPersistence(repo)
    via_workflow = candidates_from_persisted_result(persistence, "w", executed.result_id,
        "grounded_qa", qa_workflow=workflow)
    assert calls == [("w", executed.result_id)]
    via_persistence = candidates_from_persisted_result(persistence, "w", executed.result_id, "grounded_qa")
    assert via_workflow == via_persistence
    assert len(via_workflow) == 2
    assert tuple(item.paper_id for item in via_workflow) == ("p1", "p2")
    assert tuple(item.finding_location for item in via_workflow) == ("findings[0]", "findings[1]")
    assert all(item.scientific_conditions == ("five-fold validation",) for item in via_workflow)
    assert all(item.relevant_limitations == ("single synthetic cohort",) for item in via_workflow)
    assert all(item.cited_evidence[0].evidence.ownership.paper_id == item.paper_id for item in via_workflow)
    assert verify_persisted_candidate(persistence, via_workflow[1], qa_workflow=workflow) == via_workflow[1]

    # Empty-finding historical results remain reopenable, while candidate construction refuses empty batches.
    qa_repo, _s, _c, _sch, abstained_wf, abstained_plan, _calls = _qa_system(
        tmp_path / "abstained", response="abstained")
    abstained = asyncio.run(abstained_wf.execute(abstained_plan))
    assert abstained_wf.open_saved_answer("w", abstained.result_id).status == "abstained"
    with pytest.raises(ValueError, match="no verification candidates"):
        candidates_from_persisted_result(ResearchPersistence(qa_repo), "w", abstained.result_id,
            "grounded_qa", qa_workflow=abstained_wf)

    a_repo, _ret, _cl, _con, _asch, analysis_wf, analysis_plan, _acalls = _setup(tmp_path / "insuff")
    insufficient = asyncio.run(analysis_wf.execute(analysis_plan))
    insuff_id = insufficient.groups[0].result_id
    assert analysis_wf.open_saved_group("w", insuff_id).status == "insufficient_evidence"
    with pytest.raises(ValueError, match="no verification candidates"):
        candidates_from_persisted_result(ResearchPersistence(a_repo), "w", insuff_id,
            "structured_analysis", analysis_workflow=analysis_wf)


def test_historical_validity_is_distinct_from_current_generation_cache_eligibility(tmp_path):
    repo, retrieval, client, consent, _old_scheduler, old_workflow, old_plan, _calls = _setup(
        tmp_path, findings=True, multiple_findings=True)
    executed = asyncio.run(old_workflow.execute(old_plan))
    target = executed.groups[0]
    assert target.result_id is not None

    persistence = ResearchPersistence(repo)
    baseline = candidates_from_persisted_result(persistence, "w", target.result_id, "structured_analysis")

    # Invalidate the generation cache entry and change active scheduler configuration.
    planned_old = old_plan.papers[0].groups[0]
    cache = ResearchCacheContract.build(workspace_id="w",
        configuration_identity=planned_old.configuration_identity, input_identity=planned_old.group_identity,
        workflow_identity=planned_old.workflow_identity, prompt_identity=planned_old.prompt_identity,
        schema_identity=planned_old.schema_identity, source_snapshot_ids=planned_old.source_snapshot_ids,
        manifest_ids=(planned_old.manifest.manifest_id,), index_ids=planned_old.index_ids,
        index_bindings=planned_old.index_bindings, cache=None, created_at_utc=datetime.now(timezone.utc))
    persistence.invalidate_cache("w", cache.cache_identity)

    new_profile = ModelCapabilityProfile(profile_id="analysis-test", version="v2-changed",
        model_id=client.config.model, supports_images=True, context_tokens=98_000,
        max_completion_tokens=4096, max_payload_bytes=2_000_000, max_images=20,
        max_image_bytes=1_000_000, max_encoded_image_bytes=2_000_000)
    new_policy = AccountingPolicy(policy_id="analysis-test", version="v2-changed", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    new_client = GroqClient(client.config, client=client._client, enable_typed_research_transport=True)
    new_scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(groq_research_registration(new_client, profile=new_profile, policy=new_policy),),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=50,
            max_reserved_tokens=200_000)}, dispatch_enabled=True, clock=lambda: 10.0,
        sleep=lambda _seconds: asyncio.sleep(0))
    new_workflow = StructuredAnalysisWorkflow(repository=repo, scheduler=new_scheduler, consent=consent,
        utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 10.0)
    new_plan = new_workflow.plan(retrieval, paper_ids=("p1",),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=8, max_representations=12, max_content_bytes=200_000))
    assert new_plan.papers[0].groups[0].status == "ready"
    checked, current_eligible = new_workflow.revalidate_result_for_comparison(
        new_plan, new_plan.papers[0].groups[0], target.result_id)
    assert current_eligible is False and checked.paper_id == "p1"

    # Historical reopening and candidate reconstruction remain valid despite configuration/cache change.
    reopened = new_workflow.open_saved_group("w", target.result_id)
    assert reopened.result == checked
    assert candidates_from_persisted_result(persistence, "w", target.result_id,
        "structured_analysis", analysis_workflow=new_workflow) == baseline

    # Even after retrieval index failure, historical source/manifest/response remain reopenable.
    with repo.database.transaction() as db:
        db.execute("UPDATE retrieval_indexes SET state='failed' WHERE workspace_id=?", ("w",))
    with pytest.raises(ValueError, match="planned index binding is stale"):
        new_workflow.revalidate_result_for_comparison(new_plan, new_plan.papers[0].groups[0], target.result_id)
    assert candidates_from_persisted_result(persistence, "w", target.result_id,
        "structured_analysis", analysis_workflow=new_workflow) == baseline


def test_rejects_untrusted_validated_result_and_fabricated_findings_even_with_recomputed_hashes(tmp_path):
    a_repo, _ret, _cl, _con, _sch, a_workflow, a_plan, _acalls = _setup(tmp_path / "analysis", findings=True)
    a_exec = asyncio.run(a_workflow.execute(a_plan))
    a_result_id = a_exec.groups[0].result_id
    a_persistence = ResearchPersistence(a_repo)
    a_candidates = candidates_from_persisted_result(a_persistence, "w", a_result_id,
        "structured_analysis", analysis_workflow=a_workflow)

    q_repo, _qs, _qc, _qsch, q_workflow, q_plan, _qcalls = _qa_system(tmp_path / "qa")
    q_exec = asyncio.run(q_workflow.execute(q_plan))
    q_result_id = q_exec.result_id
    q_persistence = ResearchPersistence(q_repo)
    q_candidates = candidates_from_persisted_result(q_persistence, "w", q_result_id,
        "grounded_qa", qa_workflow=q_workflow)

    # Caller-supplied validated_result is no longer accepted.
    with pytest.raises(TypeError):
        candidates_from_persisted_result(a_persistence, "w", a_result_id, "structured_analysis",
            validated_result=a_exec.groups[0].result)

    # Fabricated candidate with a valid recomputed candidate_id SHA-256 hash is rejected.
    fabricated = VerificationCandidate.build(
        workspace_id=a_candidates[0].workspace_id,
        paper_id=a_candidates[0].paper_id,
        parent_result_id=a_candidates[0].parent_result_id,
        parent_manifest_id=a_candidates[0].parent_manifest_id,
        workflow=a_candidates[0].workflow,
        finding_location=a_candidates[0].finding_location,
        original_text="Fabricated finding claiming 99.9% accuracy.",
        scientific_conditions=a_candidates[0].scientific_conditions,
        relevant_limitations=a_candidates[0].relevant_limitations,
        cited_evidence=a_candidates[0].cited_evidence,
    )
    with pytest.raises(ValueError, match="does not match any authoritative persisted finding"):
        verify_persisted_candidate(a_persistence, fabricated, analysis_workflow=a_workflow)

    # Cross-workflow and cross-workspace isolation.
    with pytest.raises(ValueError):
        candidates_from_persisted_result(a_persistence, "w", a_result_id, "grounded_qa")
    with pytest.raises(ValueError):
        candidates_from_persisted_result(q_persistence, "w", q_result_id, "structured_analysis")
    with pytest.raises(Exception):
        candidates_from_persisted_result(a_persistence, "other-ws", a_result_id, "structured_analysis")

    # Tampered persisted SQLite result_json with recomputed result_sha256 AND recomputed result_id
    # is still rejected because the persisted provider response is revalidated.
    stored_a, a_prov = a_persistence.load_result("w", a_result_id)
    tampered_a = dict(stored_a.result)
    tampered_a["fields"] = dict(tampered_a["fields"])
    first_field = next(iter(tampered_a["fields"]))
    tampered_field = dict(tampered_a["fields"][first_field])
    tampered_finding = dict(tampered_field["findings"][0])
    tampered_finding["value"] = "Tampered persisted finding."
    tampered_field["findings"] = [tampered_finding, *tampered_field["findings"][1:]]
    tampered_a["fields"][first_field] = tampered_field
    tampered_contract = ResearchResultContract.build(workspace_id=stored_a.workspace_id,
        operation_id=stored_a.operation_id, stage_id=stored_a.stage_id, manifest_id=stored_a.manifest_id,
        transport_outcome=stored_a.transport_outcome, application_validation=stored_a.application_validation,
        semantic_verification=stored_a.semantic_verification, result=tampered_a,
        created_at_utc=stored_a.created_at_utc)
    tampered_prov = ResearchResultProvenance.build(workspace_id=stored_a.workspace_id,
        result_id=tampered_contract.result_id, operation_id=stored_a.operation_id,
        stage_id=stored_a.stage_id, kind=a_prov.kind, attempt_id=a_prov.attempt_id)
    tampered_dep = ResearchResultDependency.build(workspace_id=stored_a.workspace_id,
        result_id=tampered_contract.result_id, dependency_number=0, dependency_kind="manifest",
        manifest_id=stored_a.manifest_id)
    a_persistence.save_result_bundle(tampered_contract, (tampered_dep,), provenance=tampered_prov)
    with pytest.raises(ValueError, match="differs from its revalidated provider response"):
        candidates_from_persisted_result(a_persistence, "w", tampered_contract.result_id,
            "structured_analysis", analysis_workflow=a_workflow)

    # Tampered Q&A response_json with recomputed response_sha256 is rejected against stored answer.
    stored_q, q_prov = q_persistence.load_result("w", q_result_id)
    stored_resp = q_persistence.load_attempt_response("w", q_prov.attempt_id)
    resp_body = json.loads(stored_resp.content)
    resp_body["findings"][0]["text"] = "Fabricated provider response finding."
    tampered_resp = stored_resp.model_copy(update={"content": json.dumps(resp_body)})
    tampered_resp_json = binary_safe_dumps(tampered_resp)
    tampered_resp_sha = hashlib.sha256(tampered_resp_json.encode("utf-8")).hexdigest()
    with q_repo.database.transaction() as db:
        db.execute("UPDATE research_attempt_responses SET response_json=?,response_sha256=? WHERE workspace_id=? AND attempt_id=?",
            (tampered_resp_json, tampered_resp_sha, "w", q_prov.attempt_id))
    with pytest.raises(ValueError, match="differs from its revalidated provider response"):
        candidates_from_persisted_result(q_persistence, "w", q_result_id,
            "grounded_qa", qa_workflow=q_workflow)

    # Non-unverified semantic status or invalid application validation is rejected.
    with q_repo.database.transaction() as db:
        db.execute("DROP TRIGGER research_results_immutable_update")
        db.execute("UPDATE research_results SET semantic_verification='supported' WHERE workspace_id=? AND result_id=?",
            ("w", q_result_id))
    with pytest.raises(Exception):
        candidates_from_persisted_result(q_persistence, "w", q_result_id, "grounded_qa")

    _inv_repo, _ir, _ic, _ico, _is, inv_wf, inv_plan, _icalls = _setup(tmp_path / "invalid", fail_at=1)
    inv_exec = asyncio.run(inv_wf.execute(inv_plan))
    assert inv_exec.groups[0].status == "invalid_response" and inv_exec.groups[0].result_id is not None
    with pytest.raises(Exception):
        candidates_from_persisted_result(ResearchPersistence(_inv_repo), "w",
            inv_exec.groups[0].result_id, "structured_analysis", analysis_workflow=inv_wf)

    assert q_candidates[0].original_text == "Accuracy was 91.2% under five-fold validation."


def _add_paper_with_multimodal_evidence(repo, paper_id, *, with_table_crop=True, with_table_cells=True,
                                        with_figure=True, extraction_revision="r1"):
    pdf = f"%PDF-1.4\n{paper_id}:{extraction_revision}".encode()
    existing_doc = next((doc for doc in repo.list_documents("w") if doc.paper_id == paper_id), None)
    doc = existing_doc or repo.register_pdf("w", paper_id=paper_id, source_filename=f"{paper_id}.pdf", pdf_bytes=pdf)
    snap = repo.create_snapshot("w", doc.document_id, pdf_sha256=doc.pdf_sha256,
        extraction_revision=extraction_revision, pipeline_version="pipe", schema_version="schema")
    png_bytes = _image_fixture("image/png")
    staged = (repo.stage_snapshot_asset("w", snap.snapshot_id, png_bytes, role="visual_crop",
        media_type="image/png") if (with_table_crop or with_figure) else None)
    ownership = dict(workspace_id="w", paper_id=paper_id, document_id=doc.document_id)
    common = dict(ownership=ownership, pdf_sha256=doc.pdf_sha256, extraction_revision=extraction_revision,
        pipeline_version="pipe", schema_version="schema", page_number=None, regions=())
    t1_data = dict(modality="text", **common, extraction=ExtractionState(status="partial"),
        original_text=f"Main result for {paper_id} ({extraction_revision}): 91.2% accuracy.",
        extraction_origin="ocr")
    t1 = TextEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256,
        extraction_revision, t1_data), **t1_data)
    t2_data = dict(modality="text", **common, extraction=ExtractionState(status="partial"),
        original_text=f"Figure 1 shows ablation curve for {paper_id}.", extraction_origin="ocr")
    t2 = TextEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256,
        extraction_revision, t2_data), **t2_data)
    t3_data = dict(modality="text", **common, extraction=ExtractionState(status="partial"),
        original_text=f"Unrelated background passage for {paper_id}.", extraction_origin="ocr")
    t3 = TextEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256,
        extraction_revision, t3_data), **t3_data)
    cells = (TableCell(row=0, column=0, text="91.2%", is_header=False),) if with_table_cells else ()
    table_data = dict(modality="table", **common, extraction=ExtractionState(status="partial"),
        crop=staged.reference if with_table_crop else None, cells=cells,
        structure_state="incomplete" if with_table_cells else "missing", caption_label="Table 1")
    table = TableEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256,
        extraction_revision, table_data), **table_data)
    items = [t1, t2, t3, table]
    rels = ()
    if with_figure:
        fig_data = dict(modality="figure", **common, extraction=ExtractionState(status="partial"),
            crop=staged.reference, category="chart", caption_label="Figure 1")
        figure = FigureEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256,
            extraction_revision, fig_data), **fig_data)
        items.append(figure)
        rels = (CaptionRelationship(source_evidence_id=t2.evidence_id, target_evidence_id=figure.evidence_id,
            origin="human", validation="accepted", application_confirmed=True, caption_label="Figure 1"),)
    else:
        figure = None
    repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=tuple(items), relationships=rels),
        staged_assets=(staged,) if staged else ())
    index_id = f"idx-{paper_id}-{extraction_revision}"
    config_id = "a" * 64
    with repo.database.transaction() as db:
        db.execute("INSERT INTO retrieval_indexes(workspace_id,index_id,document_id,snapshot_id,config_id,dimension,state,created_at) "
            "VALUES (?,?,?,?,?,2,'ready',?)", ("w", index_id, doc.document_id, snap.snapshot_id, config_id,
            "2026-12-13T00:00:00+00:00"))
    binding = ResearchIndexBinding(workspace_id="w", paper_id=paper_id, document_id=doc.document_id,
        snapshot_id=snap.snapshot_id, index_id=index_id, config_id=config_id, pdf_sha256=doc.pdf_sha256,
        extraction_revision=extraction_revision, pipeline_version="pipe", schema_version="schema")
    candidates = {item.evidence_id: EvidenceCandidate(paper_id=paper_id, document_id=doc.document_id,
        snapshot_id=snap.snapshot_id, evidence_id=item.evidence_id, pdf_sha256=doc.pdf_sha256,
        extraction_revision=extraction_revision, pipeline_version="pipe", schema_version="schema")
        for item in items}
    return doc, snap, items, binding, candidates


def _run_analysis_on_repo(repo, *, paper_id, binding, hits_by_group, table_mode="both",
                          citations_by_field=None, empty_fields=False):
    scope = ResearchScope(workspace_id="w", paper_ids=(paper_id,))
    queries, coverage = [], []
    for definition in FIELD_DEFINITIONS:
        group = next(g for g in EXTRACTION_GROUPS if any(f.name == definition.name for f in g.fields))
        selected_candidates = hits_by_group[group.name]
        retrieved = tuple(ResearchRetrievedCandidate(candidate_priority=i, retrieval_rank=i,
            cosine_similarity=0.9, candidate=cand, index_binding=binding)
            for i, cand in enumerate(selected_candidates, 1))
        res = ResearchRetrievalResult(scope=scope, query_text=definition.query, status="hits",
            index_bindings=(binding,), candidates=retrieved)
        queries.append(ResearchQueryRetrieval(query_key=definition.name, query_text=definition.query, result=res))
        coverage.append(QueryCoverage(query_key=definition.name, paper_id=paper_id,
            retrieved_count=len(retrieved), status="hits"))
    orchestration = ResearchOrchestrationResult(scope=scope, task_kind="structured_analysis",
        query_results=tuple(queries), coverage=tuple(coverage), query_vector_count=11)

    calls = []
    context = {}

    def handler(http_request):
        calls.append(http_request)
        payload = json.loads(http_request.content)
        fields = payload["response_format"]["json_schema"]["schema"]["properties"]
        plan = context["plan"]
        group_name = next(g.name for g in EXTRACTION_GROUPS if g.fields[0].name in fields)
        group_plan = next(item for item in plan.papers[0].groups if item.group_name == group_name)
        alias_by_eid = {item.evidence_id: item.alias for item in group_plan.manifest.aliases}
        if empty_fields:
            body = {key: {"status": "insufficient_evidence", "findings": []} for key in fields}
        else:
            body = {}
            for key in fields:
                eids = (citations_by_field or {}).get(key)
                if eids:
                    aliases = [alias_by_eid[eid] for eid in eids]
                else:
                    aliases = [group_plan.manifest.aliases[0].alias]
                body[key] = {"status": "extracted", "findings": [{
                    "value": f"Finding for {paper_id}/{key} citing {','.join(aliases)}.",
                    "evidence_aliases": aliases,
                    "scientific_conditions": ["five-fold CV"],
                    "relevant_limitations": ["synthetic fixture"],
                }]}
        return httpx.Response(200, json={"model": payload["model"], "choices": [{"index": 0,
            "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(body)}}],
            "usage": {"prompt_tokens": 250, "completion_tokens": 40, "total_tokens": 290}})

    client = _client(handler, max_retries=0)
    profile = ModelCapabilityProfile(profile_id="asm-test", version="v1", model_id=client.config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=20, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="asm-test", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    registration = groq_research_registration(client, profile=profile, policy=policy)
    consent = BatchConsent()
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(registration,), rate_limits={"groq": ProviderRateLimit(window_seconds=60,
            max_requests=50, max_reserved_tokens=200_000)}, dispatch_enabled=True, clock=lambda: 10.0,
        sleep=lambda _s: asyncio.sleep(0))
    workflow = StructuredAnalysisWorkflow(repository=repo, scheduler=scheduler, consent=consent,
        persistence=ResearchPersistence(repo), utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 10.0)
    plan = workflow.plan(orchestration, paper_ids=(paper_id,),
        configuration_identity=groq_configuration_identity(client.config), aggregate_budget=100_000,
        authorization_expires_at=1000.0, requirements=AssemblyRequirements(table_mode=table_mode),
        limits=CapacityLimits(max_evidence_objects=10, max_representations=20, max_content_bytes=500_000))
    context["plan"] = plan
    executed = asyncio.run(workflow.execute(plan))
    scheduler.release_executor()
    assert executed.status == "completed"
    return executed, calls


def _run_qa_on_repo(repo, *, paper_ids, bindings, all_items, candidates_map, cite_evidence_ids,
                    task_kind="single_paper"):
    class _RepoSearch:
        def __init__(self):
            self.configuration_identity = bindings[0].config_id

        def validate_index_binding(self, binding):
            assert binding in bindings

        def embed_query_vector(self, query_text):
            return PreparedQueryVector(query_text=query_text, configuration_identity=self.configuration_identity,
                values=(1.0, 0.0))

        def query_with_vector(self, workspace_id, query_text, query_vector, *, top_k=5, paper_ids=None,
                              index_id=None, index_ids=None, ranking_policy=None):
            selected = set(paper_ids or tuple(b.paper_id for b in bindings))
            matching = [item for item in all_items if item.ownership.paper_id in selected]
            return tuple(ResolvedEvidenceHit(EvidenceRetrievalHit(item.evidence_id, rank, 0.9), item)
                for rank, item in enumerate(matching, 1))

    calls = []
    context = {}

    def handler(http_request):
        calls.append(http_request)
        plan = context["plan"]
        alias_by_eid = {item.evidence_id: item.alias for item in plan.manifest.aliases}
        findings = []
        for idx, pid in enumerate(paper_ids, 1):
            eids = cite_evidence_ids[pid]
            findings.append({
                "paper_ref": f"P{idx}",
                "text": f"Q&A finding for {pid} citing {len(eids)} source(s).",
                "evidence_aliases": [alias_by_eid[eid] for eid in eids],
                "scientific_conditions": ["test split"],
                "relevant_limitations": ["synthetic Q&A"],
            })
        payload = json.loads(http_request.content)
        return httpx.Response(200, json={"model": payload["model"], "choices": [{"index": 0,
            "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps({
                "completeness": "complete", "findings": findings})}}],
            "usage": {"prompt_tokens": 250, "completion_tokens": 30, "total_tokens": 280}})

    qa_client = _client(handler, max_retries=0)
    profile = ModelCapabilityProfile(profile_id="qa-asm", version="v1", model_id=qa_client.config.model,
        supports_images=True, context_tokens=100_000, max_completion_tokens=4096,
        max_payload_bytes=2_000_000, max_images=20, max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="qa-asm", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    consent = BatchConsent()

    async def confirm(self, plan, authorization):
        receipt = "qa-asm-receipt-0123456789"
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity, receipt_id=receipt)
        return GroundedQAConsentGrant(plan_identity=plan.plan_identity,
            authorization_identity=authorization.identity, receipt_id=receipt,
            reserved_tokens=plan.accounting.total_token_reservation)

    consent.confirm_exact_question = types.MethodType(confirm, consent)
    scheduler = ResearchInferenceScheduler(repository=repo, consent_provider=consent,
        registrations=(groq_research_registration(qa_client, profile=profile, policy=policy),),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=50,
            max_reserved_tokens=200_000)}, dispatch_enabled=True, clock=lambda: 10.0,
        sleep=lambda _s: asyncio.sleep(0))
    workflow = GroundedQAWorkflow(repository=repo, scheduler=scheduler, consent=consent, monotonic=lambda: 10.0)
    request = ResearchRetrievalRequest(scope=ResearchScope(workspace_id="w", paper_ids=paper_ids),
        query_text="What accuracy and visual results were observed?", index_bindings=bindings, task_kind=task_kind)
    plan = workflow.prepare(_RepoSearch(), request,
        configuration_identity=groq_configuration_identity(qa_client.config),
        requirements=AssemblyRequirements(table_mode="both"),
        limits=CapacityLimits(max_evidence_objects=10, max_representations=20, max_content_bytes=500_000),
        reservation_limit=100_000, authorization_expires_at=1000.0)
    context["plan"] = plan
    result = asyncio.run(workflow.execute(plan))
    scheduler.release_executor()
    assert result.status == "answered"
    return result, calls


def test_cross_parent_union_deduplication_and_claim_specific_permissions(tmp_path, monkeypatch):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "cross.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    _d1, snap1, items1, bind1, cands1 = _add_paper_with_multimodal_evidence(repo, "p1")
    _d2, _s2, items2, bind2, cands2 = _add_paper_with_multimodal_evidence(repo, "p2")
    t1_p1, cap_p1, unrelated_p1, table_p1, fig_p1 = items1
    t1_p2, cap_p2, _unrel_p2, table_p2, _fig_p2 = items2

    # Group 1 (research_framing) sees t1_p1 + fig_p1 (+cap_p1) + unrelated_p1;
    # Group 2 (technical_approach) sees t1_p1 + table_p1.
    a1_exec, a1_calls = _run_analysis_on_repo(repo, paper_id="p1", binding=bind1,
        hits_by_group={
            "research_framing": (cands1[t1_p1.evidence_id], cands1[fig_p1.evidence_id], cands1[unrelated_p1.evidence_id]),
            "technical_approach": (cands1[t1_p1.evidence_id], cands1[table_p1.evidence_id]),
            "evaluation_outcomes": (cands1[t1_p1.evidence_id],),
        },
        citations_by_field={
            "research_problem": (t1_p1.evidence_id,),
            "research_question": (fig_p1.evidence_id,),
            "methodology": (t1_p1.evidence_id, table_p1.evidence_id),
        })
    # Q&A over p1 and p2 citing shared t1_p1 and p2's table_p2.
    qa_res, qa_calls = _run_qa_on_repo(repo, paper_ids=("p1", "p2"), bindings=(bind1, bind2),
        all_items=(t1_p1, table_p1, t1_p2, table_p2),
        candidates_map={**cands1, **cands2},
        cite_evidence_ids={"p1": (t1_p1.evidence_id,), "p2": (table_p2.evidence_id,)},
        task_kind="cross_paper")

    # Publish a newer snapshot r2 for p1 after execution; historical assembly must retain r1, never r2.
    _add_paper_with_multimodal_evidence(repo, "p1", extraction_revision="r2")

    persistence = ResearchPersistence(repo)
    g1_id = a1_exec.groups[0].result_id  # research_framing
    g2_id = a1_exec.groups[1].result_id  # technical_approach
    g1_cands = candidates_from_persisted_result(persistence, "w", g1_id, "structured_analysis")
    g2_cands = candidates_from_persisted_result(persistence, "w", g2_id, "structured_analysis")
    qa_cands = candidates_from_persisted_result(persistence, "w", qa_res.result_id, "grounded_qa")

    # Select distinct findings across: g1 (text + figure with accepted caption), g2 (shared text + table), qa (p1 shared text + p2 table).
    selected = (g1_cands[0], g1_cands[1], g2_cands[0], qa_cands[0], qa_cands[1])

    # Count direct reopening calls to confirm each distinct parent is reopened once per preparation call.
    import scholarlens.core.analysis_workflow as aw_mod
    import scholarlens.core.grounded_qa as qa_mod
    reopen_calls = []
    orig_open_group = aw_mod.open_saved_analysis_group
    orig_open_answer = qa_mod.open_saved_answer
    monkeypatch.setattr(aw_mod, "open_saved_analysis_group",
        lambda p, w, r: (reopen_calls.append(("analysis", r)), orig_open_group(p, w, r))[1])
    monkeypatch.setattr(qa_mod, "open_saved_answer",
        lambda p, w, r: (reopen_calls.append(("qa", r)), orig_open_answer(p, w, r))[1])

    scope = ResearchScope(workspace_id="w", paper_ids=("p1", "p2"))
    limits = CapacityLimits(max_evidence_objects=20, max_representations=30, max_content_bytes=1_000_000)
    pre_provider_calls = len(a1_calls) + len(qa_calls)
    first = assemble_verification_evidence(persistence, scope, selected, limits=limits)
    assert len(reopen_calls) == 3 and len({item[1] for item in reopen_calls}) == 3
    second = assemble_verification_evidence(persistence, scope, selected, limits=limits)
    assert len(a1_calls) + len(qa_calls) == pre_provider_calls  # zero provider calls

    assert first == second and first.assembly_identity == second.assembly_identity
    assert first.status == "prepared" and first.manifest is not None
    assert first.manifest.manifest_id not in {
        g1_cands[0].parent_manifest_id, g2_cands[0].parent_manifest_id, qa_cands[0].parent_manifest_id}
    assert first.candidates == selected
    # Unrelated passage from g1 parent manifest is excluded from verification manifest.
    manifest_eids = {src.evidence.evidence_id for src in first.manifest.sources}
    assert unrelated_p1.evidence_id not in manifest_eids
    assert {t1_p1.evidence_id, fig_p1.evidence_id, cap_p1.evidence_id, table_p1.evidence_id, table_p2.evidence_id} == manifest_eids
    # Shared t1_p1 is deduplicated in source_bindings while preserving all distinct findings.
    assert [b.evidence_id for b in first.source_bindings].count(t1_p1.evidence_id) == 1
    assert all(b.snapshot_id == snap1.snapshot_id for b in first.source_bindings if b.paper_id == "p1")

    # Verify multimodal representations (text, table_cells, table image crop, figure image crop, accepted caption).
    reps_by_eid = {}
    for rep in first.manifest.representations:
        reps_by_eid.setdefault(rep.evidence_id, set()).add(rep.modality)
    assert reps_by_eid[t1_p1.evidence_id] == {"text"}
    assert reps_by_eid[cap_p1.evidence_id] == {"text"}
    assert reps_by_eid[fig_p1.evidence_id] == {"image"}
    assert reps_by_eid[table_p1.evidence_id] == {"table_cells", "image"}
    assert reps_by_eid[table_p2.evidence_id] == {"table_cells", "image"}

    # Claim-specific permissions isolate each claim and bind accepted captions only to their target claim.
    perm_fig = first.claim_permissions[1]  # g1_cands[1] cites fig_p1
    assert perm_fig.cited_evidence_ids == (fig_p1.evidence_id,)
    assert perm_fig.accepted_caption_ids == (cap_p1.evidence_id,)
    assert set(perm_fig.permitted_evidence_ids) == {fig_p1.evidence_id, cap_p1.evidence_id}
    assert table_p1.evidence_id not in perm_fig.permitted_evidence_ids
    assert table_p2.evidence_id not in perm_fig.permitted_evidence_ids
    assert len(perm_fig.caption_relationships) == 1
    assert perm_fig.caption_relationships[0].source_evidence_id == cap_p1.evidence_id
    assert perm_fig.caption_relationships[0].target_evidence_id == fig_p1.evidence_id

    perm_g2 = first.claim_permissions[2]  # g2_cands[0] cites t1_p1 + table_p1
    assert set(perm_g2.permitted_evidence_ids) == {t1_p1.evidence_id, table_p1.evidence_id}
    assert fig_p1.evidence_id not in perm_g2.permitted_evidence_ids
    assert cap_p1.evidence_id not in perm_g2.permitted_evidence_ids
    assert perm_g2.caption_relationships == ()
    assert all(origin == "original" for perm in first.claim_permissions for origin in perm.evidence_origins.values())

    # Direct parent-ref assembly across mixed analysis groups and Q&A over p1 and p2 succeeds cleanly.
    from_parents = assemble_verification_evidence_from_parents(
        persistence,
        scope,
        (
            VerificationParentRef(result_id=g1_id, workflow="structured_analysis"),
            VerificationParentRef(result_id=g2_id, workflow="structured_analysis"),
            VerificationParentRef(result_id=qa_res.result_id, workflow="grounded_qa"),
        ),
        limits=limits,
    )
    assert from_parents.status == "prepared" and from_parents.manifest is not None
    assert len(from_parents.candidates) == len(g1_cands) + len(g2_cands) + len(qa_cands)
    assert {src.evidence.ownership.paper_id for src in from_parents.manifest.sources} == {"p1", "p2"}


def test_mixed_table_policies_compatibility_unavailable_and_capacity_distinction(tmp_path):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "tables.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    _d1, _s1, items1, bind1, cands1 = _add_paper_with_multimodal_evidence(
        repo, "p1", with_table_crop=False, with_table_cells=True, with_figure=False)
    _d2, _s2, items2, bind2, cands2 = _add_paper_with_multimodal_evidence(
        repo, "p2", with_table_crop=True, with_table_cells=False, with_figure=False)
    _d3, _s3, items3, bind3, cands3 = _add_paper_with_multimodal_evidence(
        repo, "p3", with_table_crop=True, with_table_cells=True, with_figure=True)

    table_cells_only = items1[3]
    table_crop_only = items2[3]
    table_both = items3[3]
    fig_p3 = items3[4]
    cap_p3 = items3[1]

    a1, _ = _run_analysis_on_repo(repo, paper_id="p1", binding=bind1,
        hits_by_group={"research_framing": (cands1[table_cells_only.evidence_id],),
            "technical_approach": (cands1[table_cells_only.evidence_id],),
            "evaluation_outcomes": (cands1[table_cells_only.evidence_id],)},
        table_mode="cells", citations_by_field={"research_problem": (table_cells_only.evidence_id,)})
    a2, _ = _run_analysis_on_repo(repo, paper_id="p2", binding=bind2,
        hits_by_group={"research_framing": (cands2[table_crop_only.evidence_id],),
            "technical_approach": (cands2[table_crop_only.evidence_id],),
            "evaluation_outcomes": (cands2[table_crop_only.evidence_id],)},
        table_mode="crop", citations_by_field={"research_problem": (table_crop_only.evidence_id,)})
    a3, _ = _run_analysis_on_repo(repo, paper_id="p3", binding=bind3,
        hits_by_group={"research_framing": (cands3[table_both.evidence_id], cands3[fig_p3.evidence_id]),
            "technical_approach": (cands3[table_both.evidence_id],),
            "evaluation_outcomes": (cands3[table_both.evidence_id],)},
        table_mode="both", citations_by_field={
            "research_problem": (table_both.evidence_id,),
            "research_question": (fig_p3.evidence_id,)})
    # Also run a cells-mode analysis on p3 (which actually has both cells and crop on snapshot).
    a3_cells, _ = _run_analysis_on_repo(repo, paper_id="p3", binding=bind3,
        hits_by_group={"research_framing": (cands3[table_both.evidence_id],),
            "technical_approach": (cands3[table_both.evidence_id],),
            "evaluation_outcomes": (cands3[table_both.evidence_id],)},
        table_mode="cells", citations_by_field={"research_problem": (table_both.evidence_id,)})

    persistence = ResearchPersistence(repo)
    c_cells = candidates_from_persisted_result(persistence, "w", a1.groups[0].result_id, "structured_analysis")[0]
    c_crop = candidates_from_persisted_result(persistence, "w", a2.groups[0].result_id, "structured_analysis")[0]
    c_both = candidates_from_persisted_result(persistence, "w", a3.groups[0].result_id, "structured_analysis")[0]
    c_fig = candidates_from_persisted_result(persistence, "w", a3.groups[0].result_id, "structured_analysis")[1]
    c_p3_cells = candidates_from_persisted_result(persistence, "w", a3_cells.groups[0].result_id, "structured_analysis")[0]
    limits = CapacityLimits(max_evidence_objects=10, max_representations=20, max_content_bytes=500_000)

    # Single-representation tables do not unnecessarily require both cells and crop.
    res_cells = assemble_verification_evidence(persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)),
        (c_cells,), limits=limits)
    assert res_cells.status == "prepared" and res_cells.assembly_requirements.table_mode == "cells"
    assert [r.modality for r in res_cells.manifest.representations] == ["table_cells"]

    res_crop = assemble_verification_evidence(persistence, ResearchScope(workspace_id="w", paper_ids=("p2",)),
        (c_crop,), limits=limits)
    assert res_crop.status == "prepared" and res_crop.assembly_requirements.table_mode == "crop"
    assert [r.modality for r in res_crop.manifest.representations] == ["image"]

    # Compatible mixed table policies (cells-only policy on table with crop + both policy) upgrade to "both".
    res_upgraded = assemble_verification_evidence(persistence, ResearchScope(workspace_id="w", paper_ids=("p3",)),
        (c_p3_cells, c_both), limits=limits)
    assert res_upgraded.status == "prepared" and res_upgraded.assembly_requirements.table_mode == "both"

    # Incompatible table policies (cells-only table without crop + both/crop table) surface compatibility boundary.
    mixed_scope = ResearchScope(workspace_id="w", paper_ids=("p1", "p3"))
    compat = evaluate_table_policy_compatibility(persistence, mixed_scope, (c_cells, c_both))
    assert compat.compatible is False and c_both.candidate_id in compat.incompatible_candidate_ids
    res_incompat = assemble_verification_evidence(persistence, mixed_scope, (c_cells, c_both), limits=limits)
    assert res_incompat.status == "incompatible_table_policies" and res_incompat.manifest is None

    # Explicit silent downgrade is rejected.
    res_downgrade = assemble_verification_evidence(persistence, ResearchScope(workspace_id="w", paper_ids=("p3",)),
        (c_both,), limits=limits, requirements=AssemblyRequirements(table_mode="cells"))
    assert res_downgrade.status == "incompatible_table_policies" and res_downgrade.manifest is None

    # Unavailable required representation (explicitly requiring both when table has no crop) is distinct.
    res_unavail = assemble_verification_evidence(persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)),
        (c_cells,), limits=limits, requirements=AssemblyRequirements(table_mode="both"))
    assert res_unavail.status == "unavailable_representation"
    assert any("unavailable_required_representation:table_crop" in item for item in res_unavail.exclusions)
    assert res_unavail.claim_permissions == ()

    # Capacity exclusions never silently drop required figure/caption evidence.
    tight = CapacityLimits(max_evidence_objects=1, max_representations=5, max_content_bytes=500_000)
    res_cap = assemble_verification_evidence(persistence, ResearchScope(workspace_id="w", paper_ids=("p3",)),
        (c_fig,), limits=tight)
    assert res_cap.status == "capacity_limited"
    assert any(eid in item for eid in (fig_p3.evidence_id, cap_p3.evidence_id) for item in res_cap.capacity_exclusions)
    assert res_cap.claim_permissions == ()

    # Missing asset on disk fails closed rather than being disguised as unavailable representation or capacity.
    asset_path = repo.resolve_snapshot_asset("w", items3[4].ownership and _s3.snapshot_id, fig_p3.crop)
    asset_path.unlink()
    with pytest.raises(Exception):
        assemble_verification_evidence(persistence, ResearchScope(workspace_id="w", paper_ids=("p3",)),
            (c_fig,), limits=limits)


def test_assembly_rejects_fabricated_duplicate_supplementary_conflict_and_handles_empty_parents(tmp_path):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "empty.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    _d1, _s1, items1, bind1, cands1 = _add_paper_with_multimodal_evidence(repo, "p1", with_figure=False)
    _d2, _s2, items2, bind2, cands2 = _add_paper_with_multimodal_evidence(repo, "p2", with_figure=False)
    t1 = items1[0]
    t2 = items2[0]
    a_valid, _ = _run_analysis_on_repo(repo, paper_id="p1", binding=bind1,
        hits_by_group={"research_framing": (cands1[t1.evidence_id],),
            "technical_approach": (cands1[t1.evidence_id],),
            "evaluation_outcomes": (cands1[t1.evidence_id],)})
    a_empty, _ = _run_analysis_on_repo(repo, paper_id="p2", binding=bind2,
        hits_by_group={"research_framing": (cands2[t2.evidence_id],),
            "technical_approach": (cands2[t2.evidence_id],),
            "evaluation_outcomes": (cands2[t2.evidence_id],)},
        empty_fields=True)

    persistence = ResearchPersistence(repo)
    scope = ResearchScope(workspace_id="w", paper_ids=("p1", "p2"))
    limits = CapacityLimits(max_evidence_objects=10, max_representations=20, max_content_bytes=500_000)
    valid_cand = candidates_from_persisted_result(persistence, "w", a_valid.groups[0].result_id,
        "structured_analysis")[0]

    # Empty candidates and valid zero-finding parents return no_candidates explicitly.
    empty_res = assemble_verification_evidence(persistence, scope, (), limits=limits)
    assert empty_res.status == "no_candidates" and empty_res.manifest is None

    empty_parent_ref = VerificationParentRef(result_id=a_empty.groups[0].result_id, workflow="structured_analysis")
    from_empty = assemble_verification_evidence_from_parents(persistence, scope, (empty_parent_ref,), limits=limits)
    assert from_empty.status == "no_candidates" and from_empty.empty_parent_results == (empty_parent_ref,)

    # Mixing a valid zero-finding parent and a populated parent preserves empty_parent_results and prepares findings.
    valid_parent_ref = VerificationParentRef(result_id=a_valid.groups[0].result_id, workflow="structured_analysis")
    mixed_parents = assemble_verification_evidence_from_parents(
        persistence, scope, (empty_parent_ref, valid_parent_ref), limits=limits)
    assert mixed_parents.status == "prepared"
    assert mixed_parents.empty_parent_results == (empty_parent_ref,)
    assert len(mixed_parents.candidates) == 4

    # Invalid parent fails closed and is never treated as empty.
    with repo.database.transaction() as db:
        db.execute("DROP TRIGGER research_results_immutable_update")
        db.execute("UPDATE research_results SET application_validation='invalid' WHERE workspace_id=? AND result_id=?",
            ("w", a_empty.groups[0].result_id))
    with pytest.raises(Exception):
        assemble_verification_evidence_from_parents(persistence, scope, (empty_parent_ref,), limits=limits)

    # Duplicate candidate references and duplicate parent references are rejected.
    with pytest.raises(ValueError, match="duplicate"):
        assemble_verification_evidence(persistence, scope, (valid_cand, valid_cand), limits=limits)
    with pytest.raises(ValueError, match="duplicate"):
        assemble_verification_evidence_from_parents(persistence, scope, (valid_parent_ref, valid_parent_ref), limits=limits)

    # Caller-injected supplementary evidence is rejected even with a recomputed candidate_id.
    supp_cand = VerificationCandidate.build(
        workspace_id=valid_cand.workspace_id,
        paper_id=valid_cand.paper_id,
        parent_result_id=valid_cand.parent_result_id,
        parent_manifest_id=valid_cand.parent_manifest_id,
        workflow=valid_cand.workflow,
        finding_location=valid_cand.finding_location,
        original_text=valid_cand.original_text,
        scientific_conditions=valid_cand.scientific_conditions,
        relevant_limitations=valid_cand.relevant_limitations,
        cited_evidence=(ClaimEvidence(evidence_id=valid_cand.cited_evidence[0].evidence_id,
            evidence=valid_cand.cited_evidence[0].evidence, origin="supplementary"),),
    )
    with pytest.raises(ValueError, match="supplementary"):
        assemble_verification_evidence(persistence, scope, (supp_cand,), limits=limits)

    # Fabricated candidate with recomputed candidate_id is rejected.
    forged = VerificationCandidate.build(
        workspace_id=valid_cand.workspace_id,
        paper_id=valid_cand.paper_id,
        parent_result_id=valid_cand.parent_result_id,
        parent_manifest_id=valid_cand.parent_manifest_id,
        workflow=valid_cand.workflow,
        finding_location=valid_cand.finding_location,
        original_text="Fabricated finding claiming 99.9% accuracy.",
        scientific_conditions=valid_cand.scientific_conditions,
        relevant_limitations=valid_cand.relevant_limitations,
        cited_evidence=valid_cand.cited_evidence,
    )
    with pytest.raises(ValueError, match="does not match any authoritative persisted finding"):
        assemble_verification_evidence(persistence, scope, (forged,), limits=limits)

    # Wrong workspace, wrong paper scope, and mismatched parent manifest binding are rejected.
    with pytest.raises(Exception):
        assemble_verification_evidence(persistence, ResearchScope(workspace_id="other", paper_ids=("p1",)),
            (valid_cand,), limits=limits)
    with pytest.raises(ValueError, match="outside selected"):
        assemble_verification_evidence(persistence, ResearchScope(workspace_id="w", paper_ids=("p3",)),
            (valid_cand,), limits=limits)
    wrong_manifest_cand = VerificationCandidate.build(
        workspace_id=valid_cand.workspace_id,
        paper_id=valid_cand.paper_id,
        parent_result_id=valid_cand.parent_result_id,
        parent_manifest_id="f" * 64,
        workflow=valid_cand.workflow,
        finding_location=valid_cand.finding_location,
        original_text=valid_cand.original_text,
        scientific_conditions=valid_cand.scientific_conditions,
        relevant_limitations=valid_cand.relevant_limitations,
        cited_evidence=valid_cand.cited_evidence,
    )
    with pytest.raises(ValueError, match="parent manifest disagrees"):
        assemble_verification_evidence(persistence, scope, (wrong_manifest_cand,), limits=limits)


def test_forged_assembly_permissions_and_altered_batch_rejected_even_with_recomputed_identities(tmp_path):
    import scholarlens.core.claim_verification as cv_mod

    assert not hasattr(cv_mod, "prepare_verification_request")

    repo = LocalRepository(SQLiteDatabase(tmp_path / "forged.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    _d1, _s1, items1, bind1, cands1 = _add_paper_with_multimodal_evidence(repo, "p1")
    t1, _cap, _unrel, table1, _fig = items1
    executed, _ = _run_analysis_on_repo(repo, paper_id="p1", binding=bind1,
        hits_by_group={
            "research_framing": (cands1[t1.evidence_id], cands1[table1.evidence_id]),
            "technical_approach": (cands1[t1.evidence_id],),
            "evaluation_outcomes": (cands1[t1.evidence_id],),
        },
        citations_by_field={
            "research_problem": (t1.evidence_id,),
            "research_question": (table1.evidence_id,),
        })
    persistence = ResearchPersistence(repo)
    cands = candidates_from_persisted_result(persistence, "w", executed.groups[0].result_id, "structured_analysis")[:2]
    scope = ResearchScope(workspace_id="w", paper_ids=("p1",))
    limits = CapacityLimits(max_evidence_objects=10, max_representations=20, max_content_bytes=500_000)
    assembly = assemble_verification_evidence(persistence, scope, cands, limits=limits)
    assert assembly.status == "prepared"

    # Reproduce forged permission expansion: add C2's table alias/ID to C1 and recompute assembly_identity.
    perm0, perm1 = assembly.claim_permissions
    c2_alias, c2_eid = next(iter(perm1.evidence_aliases.items()))
    forged_perm0 = perm0.model_copy(update={
        "permitted_evidence_ids": perm0.permitted_evidence_ids + (c2_eid,),
        "permitted_aliases": perm0.permitted_aliases | {c2_alias: c2_eid},
    })
    forged_data = assembly.model_dump(mode="python", exclude={"assembly_identity"})
    forged_data["claim_permissions"] = (forged_perm0, perm1)
    with pytest.raises(ValidationError, match="exact expected"):
        VerificationEvidenceAssembly.build(**forged_data)

    # Altered PreparedVerificationBatch (even with recomputed batch_identity) is rejected.
    reg = _groq_registration(tmp_path)
    batch = prepare_verification_batch(persistence, scope, cands, registration=reg,
        limits=limits, accounting_limit=50_000)
    altered_batch = batch.model_dump(mode="python", exclude={"batch_identity"})
    altered_batch["prompt_identity"] = "f" * 64
    with pytest.raises(ValidationError, match="prompt identity mismatch"):
        PreparedVerificationBatch.build(**altered_batch)

    altered_payload_batch = batch.model_dump(mode="python", exclude={"batch_identity"})
    altered_payload_batch["payload"] = batch.payload.model_copy(update={"body": b'{"tampered":true}',
        "payload_identity": hashlib.sha256(b'{"tampered":true}').hexdigest()})
    with pytest.raises(ValidationError, match="payload or accounting binding"):
        PreparedVerificationBatch.build(**altered_payload_batch)

    # Tampered batch passed directly to validate_verification_response fails validation.
    forged_raw = json.dumps({"decisions": [
        {"claim_alias": "C1", "verdict": "insufficient_evidence", "justification": "x", "evidence_aliases": []},
        {"claim_alias": "C2", "verdict": "insufficient_evidence", "justification": "x", "evidence_aliases": []},
    ]})
    tampered_model = batch.model_copy(update={"prompt_identity": "0" * 64})
    with pytest.raises((ValueError, ValidationError)):
        validate_verification_response(forged_raw, tampered_model)


def test_cross_parent_multimodal_groq_batch_prompt_and_response_validation(tmp_path):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "groq_batch.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    _d1, _s1, items1, bind1, cands1 = _add_paper_with_multimodal_evidence(repo, "p1")
    _d2, _s2, items2, bind2, cands2 = _add_paper_with_multimodal_evidence(repo, "p2")
    t1_p1, cap_p1, _unrel_p1, table_p1, fig_p1 = items1
    t1_p2, _cap_p2, _unrel_p2, table_p2, _fig_p2 = items2

    a_exec, a_calls = _run_analysis_on_repo(repo, paper_id="p1", binding=bind1,
        hits_by_group={
            "research_framing": (cands1[t1_p1.evidence_id], cands1[fig_p1.evidence_id]),
            "technical_approach": (cands1[table_p1.evidence_id],),
            "evaluation_outcomes": (cands1[t1_p1.evidence_id],),
        },
        citations_by_field={
            "research_problem": (t1_p1.evidence_id,),
            "research_question": (fig_p1.evidence_id,),
            "methodology": (table_p1.evidence_id,),
        })
    qa_res, qa_calls = _run_qa_on_repo(repo, paper_ids=("p1", "p2"), bindings=(bind1, bind2),
        all_items=(t1_p1, table_p1, t1_p2, table_p2),
        candidates_map={**cands1, **cands2},
        cite_evidence_ids={"p1": (t1_p1.evidence_id,), "p2": (table_p2.evidence_id,)},
        task_kind="cross_paper")

    persistence = ResearchPersistence(repo)
    g1_cands = candidates_from_persisted_result(persistence, "w", a_exec.groups[0].result_id, "structured_analysis")
    qa_cands = candidates_from_persisted_result(persistence, "w", qa_res.result_id, "grounded_qa")
    # 3 claims: C1 -> t1_p1, C2 -> fig_p1 (with accepted caption cap_p1), C3 -> table_p2 (p2)
    selected = (g1_cands[0], g1_cands[1], qa_cands[1])

    reg = _groq_registration(tmp_path)
    scope = ResearchScope(workspace_id="w", paper_ids=("p1", "p2"))
    limits = CapacityLimits(max_evidence_objects=20, max_representations=30, max_content_bytes=1_000_000)
    pre_calls = len(a_calls) + len(qa_calls)
    batch = prepare_verification_batch(persistence, scope, selected, registration=reg,
        limits=limits, accounting_limit=50_000)
    assert len(a_calls) + len(qa_calls) == pre_calls

    # Verify Groq outbound payload serialized cleanly and prompt hides internal canonical IDs.
    outbound = json.loads(batch.payload.body)
    assert outbound["response_format"]["type"] == "json_schema"
    prompt_text = batch.request.messages[0].content[0].text
    for cand in selected:
        assert cand.candidate_id not in prompt_text
        assert cand.parent_result_id not in prompt_text
        assert cand.parent_manifest_id not in prompt_text
        for ref in cand.cited_evidence:
            assert ref.evidence_id not in prompt_text
    for binding in batch.assembly.source_bindings:
        assert binding.snapshot_id not in prompt_text
        assert binding.document_id not in prompt_text
    assert cap_p1.evidence_id not in prompt_text
    assert "permitted_evidence_aliases" in prompt_text and "accepted_caption_aliases" in prompt_text

    # Accepted caption alias resolves on C2 alongside direct figure citation; reordered decisions normalize to C1,C2,C3.
    c1_alias = next(iter(batch.claim_permissions[0].evidence_aliases))
    c2_fig_alias = next(iter(batch.claim_permissions[1].evidence_aliases))
    c2_cap_alias = next(iter(batch.claim_permissions[1].caption_aliases))
    c3_alias = next(iter(batch.claim_permissions[2].evidence_aliases))

    reordered_raw = json.dumps({"decisions": [
        {"claim_alias": "C3", "verdict": "insufficient_evidence",
            "justification": "Table lacks baseline details.", "evidence_aliases": []},
        {"claim_alias": "C1", "verdict": "supported",
            "justification": "Exact passage supports finding.", "evidence_aliases": [c1_alias]},
        {"claim_alias": "C2", "verdict": "supported",
            "justification": "Figure and accepted caption establish claim.",
            "evidence_aliases": [c2_fig_alias, c2_cap_alias]},
    ]})
    decisions = validate_verification_response(reordered_raw, batch)
    assert tuple(d.candidate_id for d in decisions) == tuple(c.candidate_id for c in selected)
    assert decisions[0].verdict == "supported" and decisions[0].evidence[0].association == "direct_citation"
    assert decisions[1].verdict == "supported"
    assert decisions[1].evidence[0].association == "direct_citation"
    assert decisions[1].evidence[1].association == "accepted_caption"
    assert decisions[1].evidence[1].caption_for_evidence_ids == (fig_p1.evidence_id,)
    assert decisions[2].verdict == "insufficient_evidence" and decisions[2].evidence == ()

    # Reject altered decision record and mismatched decision_id.
    with pytest.raises(ValidationError):
        ValidatedVerificationDecision.model_validate(decisions[0].model_dump() | {"verdict": "unsupported"})

    # Reject cross-claim evidence alias, invented alias, duplicate aliases, duplicate JSON keys, and non-finite floats.
    cross_claim_raw = json.dumps({"decisions": [
        {"claim_alias": "C1", "verdict": "supported", "justification": "Cross claim.", "evidence_aliases": [c3_alias]},
        {"claim_alias": "C2", "verdict": "insufficient_evidence", "justification": "x", "evidence_aliases": []},
        {"claim_alias": "C3", "verdict": "insufficient_evidence", "justification": "x", "evidence_aliases": []},
    ]})
    with pytest.raises(ValueError, match="unpermitted"):
        validate_verification_response(cross_claim_raw, batch)

    dup_alias_raw = json.dumps({"decisions": [
        {"claim_alias": "C1", "verdict": "supported", "justification": "Dup.", "evidence_aliases": [c1_alias, c1_alias]},
        {"claim_alias": "C2", "verdict": "insufficient_evidence", "justification": "x", "evidence_aliases": []},
        {"claim_alias": "C3", "verdict": "insufficient_evidence", "justification": "x", "evidence_aliases": []},
    ]})
    with pytest.raises((ValueError, ValidationError)):
        validate_verification_response(dup_alias_raw, batch)

    dup_key_raw = ('{"decisions":[{"claim_alias":"C1","claim_alias":"C1","verdict":"insufficient_evidence",'
                   '"justification":"x","evidence_aliases":[]}]}')
    with pytest.raises(ValueError, match="duplicate JSON key"):
        validate_verification_response(dup_key_raw, batch)

    nan_raw = ('{"decisions":[{"claim_alias":"C1","verdict":"insufficient_evidence",'
               '"justification":"x","evidence_aliases":[],"extra":NaN}]}')
    with pytest.raises(ValueError):
        validate_verification_response(nan_raw, batch)


def test_greedy_multi_batch_planning_splits_capacity_tables_and_enforces_budgets(tmp_path, monkeypatch):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "planner.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    _d1, _s1, items1, bind1, cands1 = _add_paper_with_multimodal_evidence(
        repo, "p1", with_table_crop=False, with_table_cells=True, with_figure=False)
    _d2, _s2, items2, bind2, cands2 = _add_paper_with_multimodal_evidence(
        repo, "p2", with_table_crop=True, with_table_cells=True, with_figure=True)
    _d3, _s3, items3, bind3, cands3 = _add_paper_with_multimodal_evidence(
        repo, "p3", with_table_crop=False, with_table_cells=True, with_figure=False)
    _d4, _s4, items4, bind4, cands4 = _add_paper_with_multimodal_evidence(
        repo, "p4", with_table_crop=False, with_table_cells=True, with_figure=False)
    t1_p1, _cap1, _unrel1, table_cells_only = items1
    t1_p2, _cap2, _unrel2, table_both, fig_p2 = items2
    t1_p3, _cap3, _unrel3, _table3 = items3
    t1_p4, _cap4, _unrel4, _table4 = items4

    # Build >= 16 text candidates across p1/p3 by running analysis groups with multiple findings per field.
    scope_p1 = ResearchScope(workspace_id="w", paper_ids=("p1",))
    def _multi_finding_analysis(paper_id, binding, eid, table_mode="cells"):
        queries, coverage = [], []
        s = ResearchScope(workspace_id="w", paper_ids=(paper_id,))
        for definition in FIELD_DEFINITIONS:
            cand = cands1[eid] if paper_id == "p1" else (
                cands2[eid] if paper_id == "p2" else (cands3[eid] if paper_id == "p3" else cands4[eid]))
            hit = ResearchRetrievedCandidate(candidate_priority=1, retrieval_rank=1,
                cosine_similarity=0.9, candidate=cand, index_binding=binding)
            res = ResearchRetrievalResult(scope=s, query_text=definition.query, status="hits",
                index_bindings=(binding,), candidates=(hit,))
            queries.append(ResearchQueryRetrieval(query_key=definition.name, query_text=definition.query, result=res))
            coverage.append(QueryCoverage(query_key=definition.name, paper_id=paper_id, retrieved_count=1, status="hits"))
        orch = ResearchOrchestrationResult(scope=s, task_kind="structured_analysis",
            query_results=tuple(queries), coverage=tuple(coverage), query_vector_count=11)
        ctx = {}
        def handler(http_request):
            payload = json.loads(http_request.content)
            fields = payload["response_format"]["json_schema"]["schema"]["properties"]
            p = ctx["plan"]
            gname = next(g.name for g in EXTRACTION_GROUPS if g.fields[0].name in fields)
            gp = next(item for item in p.papers[0].groups if item.group_name == gname)
            alias = gp.manifest.aliases[0].alias
            body = {key: {"status": "extracted", "findings": [
                {"value": f"Claim {paper_id}/{key} #{i}", "evidence_aliases": [alias],
                 "scientific_conditions": ["cond"], "relevant_limitations": ["lim"]}
                for i in range(3)
            ]} for key in fields}
            return httpx.Response(200, json={"model": payload["model"], "choices": [{"index": 0,
                "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(body)}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230}})
        cl = _client(handler, max_retries=0)
        prof = ModelCapabilityProfile(profile_id="plan-gen", version="v1", model_id=cl.config.model,
            supports_images=True, context_tokens=100_000, max_completion_tokens=4096,
            max_payload_bytes=2_000_000, max_images=20, max_image_bytes=1_000_000,
            max_encoded_image_bytes=2_000_000)
        pol = AccountingPolicy(policy_id="plan-gen", version="v1", text_chars_per_token=4,
            schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
        con = BatchConsent()
        sch = ResearchInferenceScheduler(repository=repo, consent_provider=con,
            registrations=(groq_research_registration(cl, profile=prof, policy=pol),),
            rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=50, max_reserved_tokens=200_000)},
            dispatch_enabled=True, clock=lambda: 10.0, sleep=lambda _s: asyncio.sleep(0))
        wf = StructuredAnalysisWorkflow(repository=repo, scheduler=sch, consent=con,
            persistence=ResearchPersistence(repo), utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 10.0)
        pl = wf.plan(orch, paper_ids=(paper_id,), configuration_identity=groq_configuration_identity(cl.config),
            aggregate_budget=100_000, authorization_expires_at=1000.0,
            requirements=AssemblyRequirements(table_mode=table_mode),
            limits=CapacityLimits(max_evidence_objects=10, max_representations=20, max_content_bytes=500_000))
        ctx["plan"] = pl
        ex = asyncio.run(wf.execute(pl))
        sch.release_executor()
        assert ex.status == "completed"
        return ex

    a1_text = _multi_finding_analysis("p1", bind1, t1_p1.evidence_id, table_mode="cells")
    a3_text = _multi_finding_analysis("p3", bind3, t1_p3.evidence_id, table_mode="cells")
    a1_table, _ = _run_analysis_on_repo(repo, paper_id="p1", binding=bind1,
        hits_by_group={"research_framing": (cands1[table_cells_only.evidence_id],),
            "technical_approach": (cands1[table_cells_only.evidence_id],),
            "evaluation_outcomes": (cands1[table_cells_only.evidence_id],)},
        table_mode="cells", citations_by_field={"research_problem": (table_cells_only.evidence_id,)})
    a2_mm, _ = _run_analysis_on_repo(repo, paper_id="p2", binding=bind2,
        hits_by_group={"research_framing": (cands2[table_both.evidence_id], cands2[fig_p2.evidence_id]),
            "technical_approach": (cands2[table_both.evidence_id],),
            "evaluation_outcomes": (cands2[table_both.evidence_id],)},
        table_mode="both", citations_by_field={
            "research_problem": (table_both.evidence_id,),
            "research_question": (fig_p2.evidence_id,)})
    a_empty, _ = _run_analysis_on_repo(repo, paper_id="p4", binding=bind4,
        hits_by_group={"research_framing": (cands4[t1_p4.evidence_id],),
            "technical_approach": (cands4[t1_p4.evidence_id],),
            "evaluation_outcomes": (cands4[t1_p4.evidence_id],)},
        table_mode="cells", empty_fields=True)

    persistence = ResearchPersistence(repo)
    reg = _groq_registration(tmp_path)
    limits = CapacityLimits(max_evidence_objects=20, max_representations=30, max_content_bytes=1_000_000)

    # 1) 18 candidates from 2 persisted parents split 15 + 3 while reopening each distinct parent once.
    g1_cands = candidates_from_persisted_result(persistence, "w", a1_text.groups[0].result_id, "structured_analysis")  # 12
    g3_cands = candidates_from_persisted_result(persistence, "w", a3_text.groups[0].result_id, "structured_analysis")  # 12
    eighteen = g1_cands + g3_cands[:6]
    import scholarlens.core.analysis_workflow as aw_mod
    reopen_calls = []
    orig_open_group = aw_mod.open_saved_analysis_group
    monkeypatch.setattr(aw_mod, "open_saved_analysis_group",
        lambda p, w, r: (reopen_calls.append(r), orig_open_group(p, w, r))[1])
    plan_18 = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p3")),
        eighteen, registration=reg, limits=limits, aggregate_token_budget=200_000)
    assert len(reopen_calls) == 2  # each distinct parent reopened once per planning call!
    plan_18_repeat = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p3")),
        eighteen, registration=reg, limits=limits, aggregate_token_budget=200_000)
    monkeypatch.undo()
    assert len(reopen_calls) == 4
    assert plan_18 == plan_18_repeat and plan_18.plan_identity == plan_18_repeat.plan_identity
    assert plan_18.status == "prepared" and plan_18.total_requests == 2
    assert tuple(len(b.candidates) for b in plan_18.batches) == (15, 3)
    assert all(o.status == "batched" for o in plan_18.candidate_outcomes)

    # 2) Incompatible table policies split into separate batches without dropping either candidate.
    c_cells = candidates_from_persisted_result(persistence, "w", a1_table.groups[0].result_id, "structured_analysis")[0]
    c_both = candidates_from_persisted_result(persistence, "w", a2_mm.groups[0].result_id, "structured_analysis")[0]
    c_fig = candidates_from_persisted_result(persistence, "w", a2_mm.groups[0].result_id, "structured_analysis")[1]
    mixed_tables = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        (c_cells, c_both), registration=reg, limits=limits, aggregate_token_budget=200_000)
    assert mixed_tables.status == "prepared" and mixed_tables.total_requests == 2
    assert mixed_tables.batches[0].assembly.assembly_requirements.table_mode == "cells"
    assert mixed_tables.batches[1].assembly.assembly_requirements.table_mode == "both"

    # 3) Model image capacity splits image-citing candidates into separate batches when max_images=1.
    reg_1_img = _groq_registration(tmp_path / "one_img", max_images=1)
    img_split = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        (c_both, c_fig), registration=reg_1_img, limits=limits, aggregate_token_budget=200_000)
    assert img_split.status == "prepared" and img_split.total_requests == 2

    # 4) Individually oversized image candidate is capacity_limited while unrelated text candidate still batches!
    reg_tiny_img = _groq_registration(tmp_path / "tiny_img", max_image_bytes=5)
    c_text = g1_cands[0]
    partial_cap = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        (c_fig, c_text), registration=reg_tiny_img, limits=limits, aggregate_token_budget=200_000)
    assert partial_cap.status == "partial" and partial_cap.total_requests == 1
    assert partial_cap.candidate_outcomes[0].status == "capacity_limited"
    assert partial_cap.candidate_outcomes[1].status == "batched"

    # 5) Explicit request table_mode="cells" causes incompatible_table_policies on c_both, while c_text still batches.
    partial_incompat = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        (c_both, c_text), registration=reg, limits=limits, aggregate_token_budget=200_000,
        requirements=AssemblyRequirements(table_mode="cells"))
    assert partial_incompat.status == "partial"
    assert partial_incompat.candidate_outcomes[0].status == "incompatible_table_policies"
    assert partial_incompat.candidate_outcomes[1].status == "batched"

    # 6) Explicit representation_limited when table lacks crop and caller requests both.
    partial_rep = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)),
        (c_cells, c_text), registration=reg, limits=limits, aggregate_token_budget=200_000,
        requirements=AssemblyRequirements(table_mode="both"))
    assert partial_rep.status == "partial"
    assert partial_rep.candidate_outcomes[0].status == "representation_limited"
    assert partial_rep.candidate_outcomes[1].status == "batched"

    # 7) Enforce max_requests and aggregate_token_budget ceilings strictly.
    capped_req = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p3")),
        eighteen, registration=reg, limits=limits, aggregate_token_budget=200_000, max_requests=1)
    assert capped_req.status == "partial" and capped_req.total_requests == 1
    assert all(o.status == "batched" for o in capped_req.candidate_outcomes[:15])
    assert all(o.status == "budget_limited" for o in capped_req.candidate_outcomes[15:])

    one_cost = prepare_verification_batch(persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)),
        (c_text,), registration=reg, limits=limits, accounting_limit=200_000).accounting.total_token_reservation
    capped_tok = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        (c_text, c_fig), registration=reg_1_img, limits=limits, aggregate_token_budget=one_cost)
    assert capped_tok.status == "partial" and capped_tok.total_reserved_tokens <= one_cost
    assert capped_tok.candidate_outcomes[0].status == "batched"
    assert capped_tok.candidate_outcomes[1].status == "budget_limited"

    # 8) Empty parent result produces explicit no_candidates plan.
    empty_plan = plan_verification_batches_from_parents(persistence,
        ResearchScope(workspace_id="w", paper_ids=("p4",)),
        (VerificationParentRef(result_id=a_empty.groups[0].result_id, workflow="structured_analysis"),),
        registration=reg, limits=limits, aggregate_token_budget=50_000)
    assert empty_plan.status == "no_candidates" and empty_plan.total_requests == 0
    assert len(empty_plan.empty_parent_results) == 1


def test_plan_rejects_duplicate_or_mismatched_assignments_even_with_recomputed_identity(tmp_path):
    """Section 1 (6C.1b): VerificationBatchPlan rejects duplicate candidates/assignments with recomputed hashes."""
    repo = LocalRepository(SQLiteDatabase(tmp_path / "forged_plan.sqlite3"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    persistence = ResearchPersistence(repo)
    reg = _groq_registration(tmp_path)
    limits = CapacityLimits(max_evidence_objects=20, max_representations=30, max_content_bytes=1_000_000)
    _d1, _s1, items1, bind1, cands1 = _add_paper_with_multimodal_evidence(repo, "p1", with_table_crop=False,
        with_figure=False)
    t1, _t2, _t3, _table = items1
    analysis, _ = _run_analysis_on_repo(repo, paper_id="p1", binding=bind1,
        hits_by_group={
            "research_framing": (cands1[t1.evidence_id],),
            "technical_approach": (cands1[t1.evidence_id],),
            "evaluation_outcomes": (cands1[t1.evidence_id],),
        },
        citations_by_field={
            "research_problem": (t1.evidence_id,),
            "research_question": (t1.evidence_id,),
        })
    c1, c2 = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id, "structured_analysis")[:2]
    valid = plan_verification_batches(persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)),
        (c1, c2), registration=reg, limits=limits, aggregate_token_budget=200_000)
    batch = valid.batches[0]
    tokens = batch.accounting.total_token_reservation

    # 1) Reproduce independent-review bug: candidates=(c1, c1), batch=(c1, c2), duplicate outcome to C1.
    forged_dup_candidate = {
        **valid.model_dump(mode="python", exclude={"plan_identity"}),
        "candidates": (c1, c1),
        "candidate_outcomes": (
            PlannedCandidateOutcome(candidate=c1, status="batched", batch_index=0,
                batch_identity=batch.batch_identity, claim_alias="C1", required_tokens=tokens),
            PlannedCandidateOutcome(candidate=c1, status="batched", batch_index=0,
                batch_identity=batch.batch_identity, claim_alias="C1", required_tokens=tokens),
        ),
    }
    with pytest.raises(ValidationError, match="unique|assignment|match"):
        VerificationBatchPlan.build(**forged_dup_candidate)

    # 2) Same candidates (c1, c2) in batch, but both outcomes assign to C1 (missing C2 assignment).
    forged_dup_alias = {
        **valid.model_dump(mode="python", exclude={"plan_identity"}),
        "candidate_outcomes": (
            PlannedCandidateOutcome(candidate=c1, status="batched", batch_index=0,
                batch_identity=batch.batch_identity, claim_alias="C1", required_tokens=tokens),
            PlannedCandidateOutcome(candidate=c2, status="batched", batch_index=0,
                batch_identity=batch.batch_identity, claim_alias="C1", required_tokens=tokens),
        ),
    }
    with pytest.raises(ValidationError):
        VerificationBatchPlan.build(**forged_dup_alias)

    # 3) Missing parent declaration even with recomputed identity.
    missing_parent = {
        **valid.model_dump(mode="python", exclude={"plan_identity"}),
        "parent_results": (),
    }
    with pytest.raises(ValidationError):
        VerificationBatchPlan.build(**missing_parent)


class _VerificationSearchDouble:
    """Offline search double recording calls and optionally enforcing historical or latest-only bindings."""

    def __init__(
        self,
        hits_by_index: dict[str, tuple[ResolvedEvidenceHit, ...]],
        *,
        repository: LocalRepository | None = None,
        config_id: str = "a" * 64,
        vector_config_id: str | None = None,
        require_latest: bool = False,
    ):
        self.hits_by_index = hits_by_index
        self.repository = repository
        self.configuration_identity = config_id
        self.vector_config_id = vector_config_id or config_id
        self.require_latest = require_latest
        self.validate_calls: list[ResearchIndexBinding] = []
        self.embed_calls: list[str] = []
        self.query_calls: list[tuple[str, str, int, tuple[str, ...], str | None]] = []

    def validate_index_binding(self, binding: ResearchIndexBinding) -> None:
        self.validate_calls.append(binding)
        if self.repository is not None:
            doc = self.repository.get_document(binding.workspace_id, binding.document_id)
            snap = self.repository.completed_snapshot(binding.workspace_id, binding.snapshot_id)
            if doc.paper_id != binding.paper_id or snap.snapshot.pdf_sha256 != binding.pdf_sha256:
                raise ValueError("foreign or mismatched snapshot index binding")
            if self.require_latest:
                latest = self.repository.latest_completed(binding.workspace_id, binding.document_id)
                if latest.snapshot.snapshot_id != binding.snapshot_id:
                    raise ValueError("historical snapshot superseded and unavailable in index")

    def embed_query_vector(self, query_text: str) -> PreparedQueryVector:
        self.embed_calls.append(query_text)
        return PreparedQueryVector(
            query_text=query_text,
            configuration_identity=self.vector_config_id,
            values=(1.0, 0.0),
        )

    def query_with_vector(
        self,
        workspace_id: str,
        query_text: str,
        query_vector: PreparedQueryVector,
        *,
        top_k: int = 5,
        paper_ids=None,
        index_id: str | None = None,
        index_ids=None,
        ranking_policy=None,
    ):
        selected_index = index_id or (index_ids or (None,))[0]
        self.query_calls.append((workspace_id, query_text, top_k, tuple(paper_ids or ()), selected_index))
        return self.hits_by_index.get(selected_index, ())[:top_k]

    def query(self, workspace_id: str, query_text: str, *, top_k: int = 5, paper_ids=None, index_id=None,
              ranking_policy=None):
        self.query_calls.append((workspace_id, query_text, top_k, tuple(paper_ids or ()), index_id))
        return self.hits_by_index.get(index_id, ())[:top_k]


def test_citation_only_default_performs_zero_supplementary_retrieval_calls(tmp_path):
    """6C.1c Section 8: citation-only default performs zero retrieval calls and preserves assessed sufficiency."""
    repo = LocalRepository(SQLiteDatabase(tmp_path / "cit_only.sqlite3"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    persistence = ResearchPersistence(repo)
    reg = _groq_registration(tmp_path)
    limits = CapacityLimits(max_evidence_objects=20, max_representations=30, max_content_bytes=1_000_000)
    _d, _s, items, bind, cands = _add_paper_with_multimodal_evidence(repo, "p1", with_table_crop=False)
    t1, _t2, _t3, _table, fig = items
    analysis, _ = _run_analysis_on_repo(
        repo, paper_id="p1", binding=bind,
        hits_by_group={
            "research_framing": (cands[t1.evidence_id],),
            "technical_approach": (cands[fig.evidence_id],),
            "evaluation_outcomes": (cands[t1.evidence_id],),
        },
        citations_by_field={"research_problem": (t1.evidence_id,)},
    )
    cand = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id, "structured_analysis")[0]
    spy = _VerificationSearchDouble({bind.index_id: (ResolvedEvidenceHit(EvidenceRetrievalHit(fig.evidence_id, 1, 0.9), fig),)}, repository=repo)

    assembly = assemble_verification_evidence(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (cand,), limits=limits, search=spy
    )
    plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (cand,), registration=reg, limits=limits,
        aggregate_token_budget=100_000, search=spy,
    )
    assert spy.validate_calls == []
    assert spy.embed_calls == []
    assert spy.query_calls == []
    assert assembly.supplementary_policy == "disabled"
    assert assembly.supplementary_provenance is None
    assert plan.supplementary_outcome is None
    batch = plan.batches[0]
    alias = next(iter(batch.claim_permissions[0].evidence_aliases))
    validated = validate_verification_response(
        json.dumps({"decisions": [{"claim_alias": "C1", "verdict": "supported",
            "justification": "Original text suffices.", "evidence_aliases": [alias]}]}),
        batch,
    )
    assert validated[0].evidence_basis == "citation_only"
    assert validated[0].original_citation_sufficiency == "assessed_via_citation_only"


def test_supplementary_retrieval_single_pass_same_paper_historical_snapshot_and_per_claim_origins(tmp_path):
    """6C.1c Section 8: bounded one-pass supplementary retrieval enforces historical snapshot, unchanged candidate, & per-claim origins."""
    repo = LocalRepository(SQLiteDatabase(tmp_path / "supp_hist.sqlite3"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    persistence = ResearchPersistence(repo)
    reg = _groq_registration(tmp_path)
    limits = CapacityLimits(max_evidence_objects=20, max_representations=30, max_content_bytes=1_000_000)

    # Snapshot r1 (historical) then publish r2 so latest_completed != r1. Also add paper p2.
    _d1_r1, snap_r1, items_r1, bind_r1, cands_r1 = _add_paper_with_multimodal_evidence(
        repo, "p1", with_table_crop=False, extraction_revision="r1"
    )
    t1, t2_cap, t3_bg, _table_r1, fig_r1 = items_r1
    _d1_r2, snap_r2, _items_r2, bind_r2, _cands_r2 = _add_paper_with_multimodal_evidence(
        repo, "p1", with_table_crop=False, extraction_revision="r2"
    )
    _d2, _snap2, _items2, bind_p2, _cands2 = _add_paper_with_multimodal_evidence(
        repo, "p2", with_table_crop=False, extraction_revision="r1"
    )
    assert snap_r1.snapshot_id != snap_r2.snapshot_id

    analysis, _ = _run_analysis_on_repo(
        repo, paper_id="p1", binding=bind_r1,
        hits_by_group={
            "research_framing": (cands_r1[t1.evidence_id], cands_r1[fig_r1.evidence_id]),
            "technical_approach": (cands_r1[t3_bg.evidence_id],),
            "evaluation_outcomes": (cands_r1[t1.evidence_id],),
        },
        citations_by_field={
            "research_problem": (t1.evidence_id,),
            "research_question": (fig_r1.evidence_id,),
        },
    )
    c1, c2 = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id, "structured_analysis")[:2]
    assert c1.finding_location == "fields.research_problem.findings[0]"
    assert c2.finding_location == "fields.research_question.findings[0]"

    supp_plan = VerificationSupplementaryPlan(
        workspace_id="w",
        paper_id="p1",
        target_candidate_id=c1.candidate_id,
        parent_result_id=c1.parent_result_id,
        workflow=c1.workflow,
        finding_location=c1.finding_location,
        justification="Claim 1 lacks visual ablation evidence present in the same snapshot.",
        index_binding=bind_r1,
        max_candidates=2,
    )

    # 1) When search insists on latest_completed (r2), historical snapshot r1 is rejected without substituting r2.
    stale_search = _VerificationSearchDouble(
        {
            bind_r1.index_id: (ResolvedEvidenceHit(EvidenceRetrievalHit(fig_r1.evidence_id, 1, 0.9), fig_r1),),
            bind_r2.index_id: (ResolvedEvidenceHit(EvidenceRetrievalHit(fig_r1.evidence_id, 1, 0.9), fig_r1),),
        },
        repository=repo,
        require_latest=True,
    )
    with pytest.raises(ResearchRetrievalIntegrityError):
        plan_verification_batches(
            persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (c1, c2),
            registration=reg, limits=limits, aggregate_token_budget=200_000,
            supplementary_plan=supp_plan, search=stale_search,
        )
    assert stale_search.query_calls == []

    # 2) Historical index available -> executes exactly 1 bounded same-paper pass for p1 on bind_r1.
    hist_search = _VerificationSearchDouble(
        {
            bind_r1.index_id: (
                ResolvedEvidenceHit(EvidenceRetrievalHit(t1.evidence_id, 1, 0.95), t1),
                ResolvedEvidenceHit(EvidenceRetrievalHit(fig_r1.evidence_id, 2, 0.85), fig_r1),
            ),
            bind_p2.index_id: (),
        },
        repository=repo,
        require_latest=False,
    )
    plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (c1, c2),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
        supplementary_plan=supp_plan, search=hist_search,
    )
    assert len(hist_search.embed_calls) == 1
    assert len(hist_search.query_calls) == 1
    q_ws, q_text, q_topk, q_papers, q_idx = hist_search.query_calls[0]
    assert (q_ws, q_text, q_topk, q_papers, q_idx) == (
        "w", derive_supplementary_query(c1), 2, ("p1",), bind_r1.index_id
    )
    assert plan.candidates[0] == c1  # original VerificationCandidate and candidate_id preserved
    assert plan.supplementary_outcome is not None
    assert plan.supplementary_outcome.applied is True
    assert plan.supplementary_outcome.status == "prepared"
    assert plan.supplementary_outcome.applied_batch_index == 0
    assert plan.supplementary_outcome.duplicate_evidence_ids == (t1.evidence_id,)
    assert tuple(b.evidence_id for b in plan.supplementary_outcome.supplementary_bindings) == (fig_r1.evidence_id,)

    batch = plan.batches[0]
    perm1, perm2 = batch.claim_permissions
    assert perm1.cited_evidence_ids == (t1.evidence_id,)
    assert perm1.supplementary_evidence_ids == (fig_r1.evidence_id,)
    assert perm1.evidence_origins[t1.evidence_id] == "original"
    assert perm1.evidence_origins[fig_r1.evidence_id] == "supplementary"
    # Accepted caption t2_cap linked to supplementary figure becomes available for c1.
    assert t2_cap.evidence_id in perm1.accepted_caption_ids
    # c2 keeps its own original ownership of fig_r1 and zero supplementary permissions (per-claim origins!).
    assert perm2.cited_evidence_ids == (fig_r1.evidence_id,)
    assert perm2.supplementary_evidence_ids == ()
    assert perm2.evidence_origins[fig_r1.evidence_id] == "original"

    # Cross-claim isolation check: if c1 only got t3_bg via supplementary, c2 cannot reference t3_bg alias.
    bg_search = _VerificationSearchDouble(
        {bind_r1.index_id: (ResolvedEvidenceHit(EvidenceRetrievalHit(t3_bg.evidence_id, 1, 0.8), t3_bg),)},
        repository=repo,
    )
    bg_plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1, c2),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
        supplementary_plan=supp_plan, search=bg_search,
    )
    bg_batch = bg_plan.batches[0]
    c1_supp_alias = next(iter(bg_batch.claim_permissions[0].supplementary_aliases))
    c1_orig_alias = next(iter(bg_batch.claim_permissions[0].evidence_aliases))
    assert c1_supp_alias not in bg_batch.claim_permissions[1].permitted_aliases
    with pytest.raises(ValueError, match="permitted"):
        validate_verification_response(
            json.dumps({
                "decisions": [
                    {"claim_alias": "C1", "verdict": "supported", "justification": "C1 ok.", "evidence_aliases": [c1_orig_alias]},
                    {"claim_alias": "C2", "verdict": "supported", "justification": "Borrowing C1 supplementary.", "evidence_aliases": [c1_supp_alias]},
                ]
            }),
            bg_batch,
        )


def test_supplementary_rejects_wrong_scope_runtime_and_forged_provenance(tmp_path):
    """6C.1c Section 8: wrong workspace/paper/index/runtime and forged supplementary provenance rejected."""
    repo = LocalRepository(SQLiteDatabase(tmp_path / "supp_forge.sqlite3"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    repo.create_workspace("w_other")
    persistence = ResearchPersistence(repo)
    reg = _groq_registration(tmp_path)
    limits = CapacityLimits(max_evidence_objects=20, max_representations=30, max_content_bytes=1_000_000)

    _d1, _s1, items1, bind1, cands1 = _add_paper_with_multimodal_evidence(repo, "p1", with_table_crop=False)
    t1, _t2, t3_bg, _table1, fig1 = items1
    _d2, _s2, _items2, bind2, _cands2 = _add_paper_with_multimodal_evidence(repo, "p2", with_table_crop=False)

    analysis, _ = _run_analysis_on_repo(
        repo, paper_id="p1", binding=bind1,
        hits_by_group={
            "research_framing": (cands1[t1.evidence_id],),
            "technical_approach": (cands1[t3_bg.evidence_id],),
            "evaluation_outcomes": (cands1[t1.evidence_id],),
        },
        citations_by_field={"research_problem": (t1.evidence_id,)},
    )
    c1 = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id, "structured_analysis")[0]

    # Wrong workspace.
    with pytest.raises(ValueError, match="workspace|scope|ownership"):
        assemble_verification_evidence(
            persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1,), limits=limits,
            supplementary_plan=VerificationSupplementaryPlan(
                workspace_id="w_other", paper_id="p1", target_candidate_id=c1.candidate_id,
                parent_result_id=c1.parent_result_id, workflow=c1.workflow, finding_location=c1.finding_location,
                justification="Check missing context.", index_binding=bind1,
            ),
        )
    # Wrong paper binding (p2 for p1 candidate).
    with pytest.raises(ValueError, match="paper|binding|snapshot|claim ownership"):
        assemble_verification_evidence(
            persistence, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")), (c1,), limits=limits,
            supplementary_plan=VerificationSupplementaryPlan(
                workspace_id="w", paper_id="p1", target_candidate_id=c1.candidate_id,
                parent_result_id=c1.parent_result_id, workflow=c1.workflow, finding_location=c1.finding_location,
                justification="Check missing context.", index_binding=bind2,
            ),
        )
    # Runtime/index config mismatch.
    bad_cfg_search = _VerificationSearchDouble({}, repository=repo, config_id="f" * 64)
    supp_plan = VerificationSupplementaryPlan(
        workspace_id="w", paper_id="p1", target_candidate_id=c1.candidate_id,
        parent_result_id=c1.parent_result_id, workflow=c1.workflow, finding_location=c1.finding_location,
        justification="Check missing context.", index_binding=bind1,
    )
    with pytest.raises(ResearchRetrievalIntegrityError):
        assemble_verification_evidence(
            persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1,), limits=limits,
            supplementary_plan=supp_plan, search=bad_cfg_search,
        )
    # Query vector runtime mismatch.
    bad_vec_search = _VerificationSearchDouble({}, repository=repo, config_id=bind1.config_id, vector_config_id="e" * 64)
    with pytest.raises(ResearchRetrievalIntegrityError):
        assemble_verification_evidence(
            persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1,), limits=limits,
            supplementary_plan=supp_plan, search=bad_vec_search,
        )

    # Forged VerificationSupplementaryOutcome / forged ClaimEvidencePermission even with recomputed identities.
    good_search = _VerificationSearchDouble(
        {bind1.index_id: (ResolvedEvidenceHit(EvidenceRetrievalHit(t3_bg.evidence_id, 1, 0.8), t3_bg),)},
        repository=repo,
    )
    plan = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1,),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
        supplementary_plan=supp_plan, search=good_search,
    )
    batch = plan.batches[0]
    forged_supp = VerificationSupplementaryOutcome.build(
        **{
            **batch.assembly.supplementary_provenance.model_dump(mode="python", exclude={"provenance_identity"}),
            "query_text": "forged query",
        }
    )
    with pytest.raises((ValidationError, ValueError)):
        forged_assembly = VerificationEvidenceAssembly.build(
            **{
                **batch.assembly.model_dump(mode="python", exclude={"assembly_identity"}),
                "supplementary_provenance": forged_supp,
            }
        )
        PreparedVerificationBatch.build(
            **{
                **batch.model_dump(mode="python", exclude={"batch_identity"}),
                "assembly": forged_assembly,
            }
        )
    # Cross-paper or mismatched supplementary justification/binding in forged batch fails closed too.
    forged_perm = ClaimEvidencePermission(
        **{
            **batch.claim_permissions[0].model_dump(mode="python"),
            "supplementary_evidence_ids": (fig1.evidence_id,),
        }
    )
    with pytest.raises((ValidationError, ValueError)):
        PreparedVerificationBatch.build(
            **{
                **batch.model_dump(mode="python", exclude={"batch_identity"}),
                "claim_permissions": (forged_perm,),
            }
        )
    # Caller-injected supplementary ClaimEvidence on VerificationCandidate rejected at trust boundary.
    caller_supp = VerificationCandidate.build(
        workspace_id=c1.workspace_id,
        paper_id=c1.paper_id,
        parent_result_id=c1.parent_result_id,
        parent_manifest_id=c1.parent_manifest_id,
        workflow=c1.workflow,
        finding_location=c1.finding_location,
        original_text=c1.original_text,
        scientific_conditions=c1.scientific_conditions,
        relevant_limitations=c1.relevant_limitations,
        cited_evidence=(ClaimEvidence(evidence_id=t1.evidence_id, evidence=t1, origin="supplementary"),),
    )
    with pytest.raises(ValueError, match="supplementary|original|differs"):
        assemble_verification_evidence(persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (caller_supp,), limits=limits)


def test_supplementary_empty_duplicate_capacity_limited_and_fallback_outcomes(tmp_path):
    """6C.1c Section 8: distinguish empty, duplicate_only, unavailable, capacity_limited, and citation-only fallback."""
    repo = LocalRepository(SQLiteDatabase(tmp_path / "supp_edges.sqlite3"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    persistence = ResearchPersistence(repo)
    reg = _groq_registration(tmp_path)
    reg_no_img = _groq_registration(tmp_path, supports_images=False)
    limits = CapacityLimits(max_evidence_objects=20, max_representations=30, max_content_bytes=1_000_000)

    _d, _s, items, bind, cands = _add_paper_with_multimodal_evidence(repo, "p1", with_table_crop=False)
    t1, _t2, t3_bg, _table, fig1 = items
    analysis, _ = _run_analysis_on_repo(
        repo, paper_id="p1", binding=bind,
        hits_by_group={
            "research_framing": (cands[t1.evidence_id],),
            "technical_approach": (cands[t3_bg.evidence_id],),
            "evaluation_outcomes": (cands[t1.evidence_id],),
        },
        citations_by_field={"research_problem": (t1.evidence_id,)},
    )
    c1, c2 = candidates_from_persisted_result(persistence, "w", analysis.groups[0].result_id, "structured_analysis")[:2]
    supp_plan = VerificationSupplementaryPlan(
        workspace_id="w", paper_id="p1", target_candidate_id=c1.candidate_id,
        parent_result_id=c1.parent_result_id, workflow=c1.workflow, finding_location=c1.finding_location,
        justification="Seek figure ablation context.", index_binding=bind,
    )

    # 1) Unavailable retrieval infrastructure (search=None) + visible citation-only fallback.
    p_unavail = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1, c2),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
        supplementary_plan=supp_plan, search=None, allow_citation_only_fallback=True,
    )
    assert p_unavail.supplementary_outcome.status == "unavailable_retrieval"
    assert p_unavail.supplementary_outcome.applied is False
    assert p_unavail.supplementary_outcome.citation_only_fallback is True
    assert p_unavail.batches[0].assembly.supplementary_policy == "disabled"

    # 2) Empty hits (no_additional_evidence).
    empty_search = _VerificationSearchDouble({bind.index_id: ()}, repository=repo)
    p_empty = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1, c2),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
        supplementary_plan=supp_plan, search=empty_search, allow_citation_only_fallback=True,
    )
    assert p_empty.supplementary_outcome.status == "no_additional_evidence"
    assert p_empty.supplementary_outcome.citation_only_fallback is True
    assert len(p_empty.batches) == 1

    # 3) Duplicate only (returns t1 which c1 already cites).
    dup_search = _VerificationSearchDouble(
        {bind.index_id: (ResolvedEvidenceHit(EvidenceRetrievalHit(t1.evidence_id, 1, 0.99), t1),)},
        repository=repo,
    )
    p_dup = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1, c2),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
        supplementary_plan=supp_plan, search=dup_search, allow_citation_only_fallback=True,
    )
    assert p_dup.supplementary_outcome.status == "duplicate_only"
    assert p_dup.supplementary_outcome.duplicate_evidence_ids == (t1.evidence_id,)
    assert p_dup.supplementary_outcome.citation_only_fallback is True

    # 4) Supplementary figure exceeds image capability -> capacity_limited (no fallback vs visible fallback).
    fig_search = _VerificationSearchDouble(
        {bind.index_id: (ResolvedEvidenceHit(EvidenceRetrievalHit(fig1.evidence_id, 1, 0.9), fig1),)},
        repository=repo,
    )
    p_cap_strict = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1, c2),
        registration=reg_no_img, limits=limits, aggregate_token_budget=200_000,
        supplementary_plan=supp_plan, search=fig_search, allow_citation_only_fallback=False,
    )
    assert p_cap_strict.supplementary_outcome.status == "capacity_limited"
    assert p_cap_strict.supplementary_outcome.applied is False
    assert p_cap_strict.candidate_outcomes[0].status == "capacity_limited"
    assert p_cap_strict.candidate_outcomes[1].status == "batched"

    p_cap_fallback = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1, c2),
        registration=reg_no_img, limits=limits, aggregate_token_budget=200_000,
        supplementary_plan=supp_plan, search=fig_search, allow_citation_only_fallback=True,
    )
    assert p_cap_fallback.supplementary_outcome.status == "capacity_limited"
    assert p_cap_fallback.supplementary_outcome.citation_only_fallback is True
    assert p_cap_fallback.candidate_outcomes[0].status == "batched"
    assert p_cap_fallback.batches[0].assembly.supplementary_policy == "disabled"
    assert p_cap_fallback.batches[0].candidates[0] == c1

    # 5) Supplementary crop-less table under table_mode="both" -> incompatible_table_policies.
    _table_item = items[3]
    table_search = _VerificationSearchDouble(
        {bind.index_id: (ResolvedEvidenceHit(EvidenceRetrievalHit(_table_item.evidence_id, 1, 0.9), _table_item),)},
        repository=repo,
    )
    p_rep_limited = plan_verification_batches(
        persistence, ResearchScope(workspace_id="w", paper_ids=("p1",)), (c1, c2),
        registration=reg, limits=limits, aggregate_token_budget=200_000,
        requirements=AssemblyRequirements(table_mode="both"),
        supplementary_plan=supp_plan, search=table_search, allow_citation_only_fallback=False,
    )
    assert p_rep_limited.supplementary_outcome.status == "incompatible_table_policies"
    assert p_rep_limited.candidate_outcomes[0].status == "incompatible_table_policies"
    assert p_rep_limited.candidate_outcomes[1].status == "batched"
