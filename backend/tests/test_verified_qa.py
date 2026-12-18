import asyncio
import hashlib
import json
import re
from datetime import datetime, timezone

import httpx
import pytest

from scholarlens.adapters.groq import groq_configuration_identity, groq_research_registration
from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
from scholarlens.core.claim_verification import VerificationBatchPlan
from scholarlens.core.evidence import (
    EvidenceCollection,
    ExtractionState,
    TextEvidence,
    canonical_evidence_id,
)
from scholarlens.core.grounded_qa import (
    GroundedQAConsentGrant,
    GroundedQAWorkflow,
    GroundedQuestionPlan,
)
from scholarlens.core.relationship_verification import RelationshipPlan
from scholarlens.core.relationship_workflow import (
    RelationshipConsentGrant,
    RelationshipVerificationWorkflow,
)
from scholarlens.core.research_evidence import (
    AssemblyRequirements,
    CapacityLimits,
    EvidenceCandidate,
    ResearchScope,
)
from scholarlens.core.research_retrieval import ResearchIndexBinding, ResearchRetrievalRequest
from scholarlens.core.research_scheduler import (
    ConsentConfirmation,
    ProviderRateLimit,
    ResearchInferenceScheduler,
)
from scholarlens.core.verification_workflow import (
    ClaimVerificationWorkflow,
    VerificationConsentGrant,
)
from scholarlens.core.verified_qa import VerifiedQAWorkflow
from scholarlens.core.verified_workflow import (
    VerifiedWorkflowContract,
    build_verified_finalization,
    load_verified_workflow,
    open_finalized_workflow_result,
    persist_verified_finalization,
)
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.database import SQLiteDatabase
from scholarlens.storage.repository import LocalRepository
from test_grounded_qa import _Search, _qa_system
from test_typed_research_inference import _client


class _UnifiedConsent:
    """Trusted test consent boundary across Q&A, claim, and relationship stages."""

    def __init__(
        self,
        *,
        allow_qa: bool = True,
        allow_claims: bool = True,
        allow_relationships: bool = True,
        on_confirm=None,
    ):
        self.allow_qa = allow_qa
        self.allow_claims = allow_claims
        self.allow_relationships = allow_relationships
        self.on_confirm = on_confirm
        self.events: list[tuple[str, object, object]] = []
        self.bound: dict[str, ConsentConfirmation] = {}

    async def obtain_consent(self, authorization):
        return self.bound.pop(authorization.identity, None)

    async def _maybe_hook(self, kind: str, plan, authorization):
        if self.on_confirm is not None:
            result = self.on_confirm(kind, plan, authorization)
            if asyncio.iscoroutine(result):
                await result

    async def confirm_exact_question(self, plan: GroundedQuestionPlan, authorization):
        self.events.append(("grounded_generation", plan, authorization))
        await self._maybe_hook("grounded_generation", plan, authorization)
        if not self.allow_qa:
            return None
        receipt = "qa-receipt-" + hashlib.sha256(authorization.identity.encode("utf-8")).hexdigest()[:24]
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt,
        )
        return GroundedQAConsentGrant(
            plan_identity=plan.plan_identity,
            authorization_identity=authorization.identity,
            receipt_id=receipt,
            reserved_tokens=plan.accounting.total_token_reservation,
        )

    async def confirm_exact_verification(self, plan: VerificationBatchPlan, authorization):
        self.events.append(("claim_verification", plan, authorization))
        await self._maybe_hook("claim_verification", plan, authorization)
        if not self.allow_claims:
            return None
        receipt = "clm-receipt-" + hashlib.sha256(authorization.identity.encode("utf-8")).hexdigest()[:24]
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt,
        )
        return VerificationConsentGrant(
            plan_identity=plan.plan_identity,
            authorization_identity=authorization.identity,
            receipt_id=receipt,
            reserved_tokens=plan.total_reserved_tokens,
            total_requests=plan.total_requests,
        )

    async def confirm_exact_relationship_verification(self, plan: RelationshipPlan, authorization):
        self.events.append(("relationship_verification", plan, authorization))
        await self._maybe_hook("relationship_verification", plan, authorization)
        if not self.allow_relationships:
            return None
        receipt = "rel-receipt-" + hashlib.sha256(authorization.identity.encode("utf-8")).hexdigest()[:24]
        self.bound[authorization.identity] = ConsentConfirmation(
            authorization_identity=authorization.identity,
            receipt_id=receipt,
        )
        return RelationshipConsentGrant(
            plan_identity=plan.plan_identity,
            authorization_identity=authorization.identity,
            receipt_id=receipt,
            reserved_tokens=plan.planned_reservation,
            total_requests=len(plan.batches),
        )


def _setup_two_paper_repo(tmp_path, *, items_per_paper: int = 1):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "state.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    bindings = []
    candidates = []
    for paper in ("p1", "p2"):
        pdf = b"%PDF-1.4\n" + paper.encode()
        doc = repo.register_pdf("w", paper_id=paper, source_filename=f"{paper}.pdf", pdf_bytes=pdf)
        snap = repo.create_snapshot(
            "w",
            doc.document_id,
            pdf_sha256=doc.pdf_sha256,
            extraction_revision="r1",
            pipeline_version="pipe",
            schema_version="schema",
        )
        evidences = []
        for idx in range(items_per_paper):
            values = dict(
                modality="text",
                ownership=dict(workspace_id="w", paper_id=paper, document_id=doc.document_id),
                pdf_sha256=doc.pdf_sha256,
                extraction_revision="r1",
                pipeline_version="pipe",
                schema_version="schema",
                page_number=idx + 1,
                regions=(),
                extraction=ExtractionState(status="complete"),
                original_text=f"{paper} evidence passage {idx + 1} reports 91.{idx + 2}% accuracy.",
                extraction_origin="synthetic",
            )
            ev = TextEvidence(
                evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "r1", values),
                **values,
            )
            evidences.append(ev)
        repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=tuple(evidences)))
        binding = ResearchIndexBinding(
            workspace_id="w",
            paper_id=paper,
            document_id=doc.document_id,
            snapshot_id=snap.snapshot_id,
            index_id=f"index-{paper}",
            config_id="a" * 64,
            pdf_sha256=doc.pdf_sha256,
            extraction_revision="r1",
            pipeline_version="pipe",
            schema_version="schema",
        )
        bindings.append(binding)
        for ev in evidences:
            candidates.append(
                EvidenceCandidate(
                    paper_id=paper,
                    document_id=doc.document_id,
                    snapshot_id=snap.snapshot_id,
                    evidence_id=ev.evidence_id,
                    pdf_sha256=doc.pdf_sha256,
                    extraction_revision="r1",
                    pipeline_version="pipe",
                    schema_version="schema",
                )
            )
        with repo.database.transaction() as db:
            db.execute(
                "INSERT INTO retrieval_indexes(workspace_id,index_id,document_id,snapshot_id,config_id,dimension,state,created_at) "
                "VALUES (?,?,?,?,?,2,'ready',?)",
                ("w", binding.index_id, doc.document_id, snap.snapshot_id, binding.config_id, "2026-12-13T00:00:00+00:00"),
            )
    return repo, _Search(repo, tuple(bindings), tuple(candidates)), tuple(bindings)


def _harness(
    tmp_path,
    *,
    items_per_paper: int = 1,
    allow_qa: bool = True,
    allow_claims: bool = True,
    allow_relationships: bool = True,
    on_confirm=None,
    qa_builder=None,
    claim_verdicts=None,
    relationship_verdict="supported",
    fail_stage=None,
    fail_status: int = 503,
    context_tokens: int = 100_000,
    max_completion_tokens: int = 1024,
):
    repo, search, bindings = _setup_two_paper_repo(tmp_path, items_per_paper=items_per_paper)
    consent = _UnifiedConsent(
        allow_qa=allow_qa,
        allow_claims=allow_claims,
        allow_relationships=allow_relationships,
        on_confirm=on_confirm,
    )
    calls: list[dict] = []
    state = {"fail_stage": fail_stage, "fail_status": fail_status, "claim_verdicts": dict(claim_verdicts or {})}

    def handler(http_request):
        payload = json.loads(http_request.content)
        prompt = payload["messages"][0]["content"]
        if isinstance(prompt, list):
            prompt_text = "\n".join(part.get("text", "") for part in prompt if part.get("type") == "text")
        else:
            prompt_text = prompt
        schema = payload["response_format"]["json_schema"]["schema"]
        props = schema["properties"]
        if "completeness" in props:
            kind = "qa"
        elif "relationship_alias" in str(schema):
            kind = "relationships"
        else:
            kind = "claims"
        calls.append({"kind": kind, "prompt": prompt_text, "schema": schema, "payload": payload})
        if state["fail_stage"] == kind:
            if state["fail_status"] == 0:
                raise httpx.ReadTimeout("synthetic unknown remote timeout")
            return httpx.Response(state["fail_status"], json={"error": "synthetic failure"})

        if kind == "qa":
            m_refs = re.search(r"PAPER REFERENCES: (\{.*?\})\n", prompt_text)
            m_aliases = re.search(r"PAPERS WITH SUPPLIED EVIDENCE ALIASES: (\{.*?\})\n", prompt_text)
            paper_refs = json.loads(m_refs.group(1))
            supplied = json.loads(m_aliases.group(1))
            if qa_builder is not None:
                body = qa_builder(paper_refs, supplied, prompt_text, schema)
            else:
                findings = []
                for paper_id, pref in paper_refs.items():
                    findings.append(
                        {
                            "finding_ref": f"f-{paper_id}",
                            "paper_ref": pref,
                            "text": f"Paper {paper_id} achieves 91.2% accuracy under five-fold validation.",
                            "evidence_aliases": [supplied[paper_id][0]],
                            "scientific_conditions": ["five-fold validation"],
                            "relevant_limitations": ["synthetic cohort"],
                        }
                    )
                if "relationships" in props:
                    rels = []
                    if len(findings) >= 2:
                        rels.append(
                            {
                                "relationship_ref": "rel-1",
                                "kind": "agreement",
                                "text": "Both papers report 91.2% accuracy under five-fold validation.",
                                "scientific_scope": "Reported validation accuracy",
                                "material_dimensions": ["task", "metric", "scope"],
                                "target_dimensions": [],
                                "premise_refs": [findings[0]["finding_ref"], findings[1]["finding_ref"]],
                            }
                        )
                    body = {"completeness": "complete", "findings": findings, "relationships": rels}
                else:
                    for item in findings:
                        item.pop("finding_ref", None)
                    body = {"completeness": "complete", "findings": findings}
        elif kind == "claims":
            marker = "Claims and evidence alias permissions (untrusted JSON): "
            raw_json = prompt_text.split(marker, 1)[1].split("\n", 1)[0]
            claim_items = json.loads(raw_json)
            decisions = []
            for item in claim_items:
                alias = item["claim_alias"]
                text = item.get("finding", "")
                verdict = "supported"
                for key, val in state["claim_verdicts"].items():
                    if key in text or key == alias:
                        verdict = val
                        break
                ev_alias = item["permitted_evidence_aliases"][0]
                decisions.append(
                    {
                        "claim_alias": alias,
                        "verdict": verdict,
                        "justification": f"Assessment for {alias} is {verdict}.",
                        "evidence_aliases": [ev_alias],
                    }
                )
            body = {"decisions": decisions}
        else:
            marker = "do not rewrite findings.\n"
            raw_json = prompt_text.split(marker, 1)[1].split("\n", 1)[0]
            rel_items = json.loads(raw_json)
            decisions = []
            for item in rel_items:
                ev_aliases = []
                for prem in item["premises"]:
                    ev_aliases.extend(prem["permitted_evidence"]["original"][:1])
                context = []
                for dim in ("task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"):
                    established = dim in ("task", "metric", "scope")
                    context.append(
                        {
                            "dimension": dim,
                            "status": "comparable" if established else "unknown",
                            "reasoning": "Established from cited premise evidence." if established else "Not reported in supplied evidence.",
                            "evidence_aliases": ev_aliases if established else [],
                        }
                    )
                decisions.append(
                    {
                        "relationship_alias": item["relationship_alias"],
                        "verdict": relationship_verdict,
                        "justification": f"Relationship {item['relationship_alias']} evaluated.",
                        "evidence_aliases": ev_aliases,
                        "context": context,
                    }
                )
            body = {"decisions": decisions}

        return httpx.Response(
            200,
            json={
                "model": payload["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(body)}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240},
            },
        )

    client = _client(handler, max_retries=0)
    profile = ModelCapabilityProfile(
        profile_id="verified-qa-test",
        version="v1",
        model_id=client.config.model,
        supports_images=True,
        context_tokens=context_tokens,
        max_completion_tokens=max_completion_tokens,
        max_payload_bytes=2_000_000,
        max_images=20,
        max_image_bytes=1_000_000,
        max_encoded_image_bytes=2_000_000,
    )
    policy = AccountingPolicy(
        policy_id="verified-qa-test",
        version="v1",
        text_chars_per_token=4,
        schema_chars_per_token=4,
        visual_tokens_per_image=500,
        framing_tokens_per_message=8,
    )
    reg = groq_research_registration(client, profile=profile, policy=policy)
    cfg_id = groq_configuration_identity(client.config)
    mono = lambda: 100.0
    now_utc = lambda: datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    scheduler = ResearchInferenceScheduler(
        repository=repo,
        consent_provider=consent,
        registrations=(reg,),
        rate_limits={"groq": ProviderRateLimit(max_requests=50, window_seconds=60, max_reserved_tokens=500_000)},
        dispatch_enabled=True,
        clock=mono,
        sleep=lambda _s: asyncio.sleep(0),
        utc_now=now_utc,
    )
    qa = GroundedQAWorkflow(repository=repo, scheduler=scheduler, consent=consent, utc_now=now_utc, monotonic=mono)
    claims = ClaimVerificationWorkflow(repository=repo, scheduler=scheduler, consent=consent, utc_now=now_utc, monotonic=mono)
    relationships = RelationshipVerificationWorkflow(
        repository=repo, scheduler=scheduler, consent=consent, utc_now=now_utc, monotonic=mono
    )
    coordinator = VerifiedQAWorkflow(qa=qa, claims=claims, relationships=relationships)
    request = ResearchRetrievalRequest(
        scope=ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        query_text="Compare accuracy reported across both papers.",
        index_bindings=bindings,
        task_kind="cross_paper",
    )
    limits = CapacityLimits(max_evidence_objects=10, max_representations=20, max_content_bytes=1_000_000)
    return {
        "repo": repo,
        "search": search,
        "bindings": bindings,
        "consent": consent,
        "scheduler": scheduler,
        "qa": qa,
        "claims": claims,
        "relationships": relationships,
        "coordinator": coordinator,
        "cfg_id": cfg_id,
        "request": request,
        "limits": limits,
        "calls": calls,
        "state": state,
    }


def test_verified_qa_generation_is_reserved_and_associated_in_shared_ledger(tmp_path):
    _repo, search, _consent, _scheduler, qa, old_plan, calls = _qa_system(
        tmp_path, response_version="grounded-qa-v2"
    )
    claims = ClaimVerificationWorkflow(repository=qa.repository, scheduler=qa.scheduler, consent=qa.consent)
    relationships = RelationshipVerificationWorkflow(
        repository=qa.repository, scheduler=qa.scheduler, consent=qa.consent
    )
    coordinator = VerifiedQAWorkflow(qa=qa, claims=claims, relationships=relationships)
    request = ResearchRetrievalRequest(
        scope=ResearchScope(workspace_id=old_plan.workspace_id, paper_ids=old_plan.paper_ids),
        query_text=old_plan.question,
        index_bindings=old_plan.index_bindings,
        task_kind=old_plan.task_kind,
    )
    prepared = coordinator.prepare_new(
        search,
        request,
        configuration_identity=old_plan.client_configuration_identity,
        requirements=AssemblyRequirements(),
        limits=CapacityLimits(max_evidence_objects=10, max_representations=20, max_content_bytes=1_000_000),
        token_ceiling=100_000,
        request_ceiling=3,
        authorization_expires_at=1000.0,
    )
    result = asyncio.run(coordinator.execute_new(prepared, continue_verification=False))
    assert result.grounded.status == "answered" and len(calls) == 1
    rows = coordinator.persistence.workflow_results("w", prepared.workflow.workflow_id)
    assert [(row["role"], row["result_id"]) for row in rows] == [("grounded_parent", result.parent_result_id)]
    record = coordinator.persistence.workflow_record("w", prepared.workflow.workflow_id)
    reservation = next(item for item in record["reservations"] if item["role"] == "grounded_generation")
    assert reservation["operation_id"] == result.grounded.operation_id
    assert reservation["state"] == "attached"
    stage = json.loads(reservation["stage_bindings_json"])[0]
    assert stage["stage_id"] == "grounded_qa" and stage["candidate_ids"] == []
    assert stage["request_identity"] == prepared.grounded_plan.request.request_identity
    assert coordinator.proposition_inventory(prepared.workflow.workflow_id, "w") == ()


def test_existing_grounded_answer_is_reused_without_regeneration(tmp_path):
    _repo, _search, _consent, _scheduler, qa, plan, calls = _qa_system(
        tmp_path, response_version="grounded-qa-v2"
    )
    generated = asyncio.run(qa.execute(plan))
    assert generated.result_id and len(calls) == 1
    claims = ClaimVerificationWorkflow(repository=qa.repository, scheduler=qa.scheduler, consent=qa.consent)
    relationships = RelationshipVerificationWorkflow(
        repository=qa.repository, scheduler=qa.scheduler, consent=qa.consent
    )
    coordinator = VerifiedQAWorkflow(qa=qa, claims=claims, relationships=relationships)
    workflow = coordinator.start_existing("w", generated.result_id, token_ceiling=50_000, request_ceiling=2)
    result = asyncio.run(
        coordinator.verify_existing(
            workflow,
            generated.result_id,
            claim_configuration_identity=None,
            relationship_configuration_identity=None,
            limits=None,
            authorization_expires_at=None,
        )
    )
    assert result.parent_result_id == generated.result_id
    assert result.grounded.execution_source == "saved_history"
    assert result.claims is None and len(calls) == 1
    rows = coordinator.persistence.workflow_results("w", workflow.workflow_id, role="grounded_parent")
    assert len(rows) == 1 and rows[0]["association_kind"] == "historical_reuse"
    state = coordinator.persistence.workflow_record("w", workflow.workflow_id)
    assert state["tokens_reserved"] == 0 and state["request_attempts"] == 0


def test_new_v2_generation_claim_and_relationship_verification_with_progressive_authorization(tmp_path):
    env = _harness(tmp_path)
    coordinator = env["coordinator"]
    prepared = coordinator.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=5,
        authorization_expires_at=1000.0,
    )
    result = asyncio.run(
        coordinator.execute_new(
            prepared,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert result.grounded.status == "answered"
    assert result.claims is not None and result.claims.status == "completed"
    assert result.relationships is not None and result.relationships.status == "completed"
    assert result.requested_operation_coverage == "complete"
    assert [c["kind"] for c in env["calls"]] == ["qa", "claims", "relationships"]
    assert "Verified Q&A v2 defensive policy (version 1)" in env["calls"][1]["prompt"]

    # Progressive authorization: each stage authorized separately with exact workflow binding.
    assert [kind for kind, _plan, _auth in env["consent"].events] == [
        "grounded_generation",
        "claim_verification",
        "relationship_verification",
    ]
    for kind, _plan, auth in env["consent"].events:
        assert auth.workflow_id == prepared.workflow.workflow_id
        assert auth.workflow_role == kind
        assert auth.workflow_reservation_id is not None

    # Durable ledger accounting and associations.
    wf_state = load_verified_workflow(coordinator.persistence, "w", prepared.workflow.workflow_id)
    assert wf_state.parent_result_ids == (result.parent_result_id,)
    assert len(wf_state.claim_result_ids) == 2
    assert len(wf_state.relationship_result_ids) == 1
    assert wf_state.budget.tokens_consumed == 720
    assert wf_state.budget.tokens_reserved == 0
    assert wf_state.budget.request_attempts == 3
    assert wf_state.budget.requests_reserved == 0

    assert len(result.proposition_coverage) == 1
    cov = result.proposition_coverage[0]
    assert cov.status == "supported"
    assert cov.premise_statuses == ("supported", "supported")
    assert cov.relationship_result_id == wf_state.relationship_result_ids[0]
    assert coordinator.proposition_inventory(prepared.workflow.workflow_id, "w") == result.proposition_coverage


def test_denied_claim_authorization_preserves_grounded_answer_and_allows_continuation(tmp_path):
    env = _harness(tmp_path, allow_claims=False)
    coordinator = env["coordinator"]
    prepared = coordinator.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=5,
        authorization_expires_at=1000.0,
    )
    denied = asyncio.run(
        coordinator.execute_new(
            prepared,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert denied.parent_result_id is not None
    assert denied.grounded.status == "answered"
    assert denied.claims is not None and denied.claims.status == "cancelled" and denied.claims.operation_id is None
    assert denied.relationships is None
    assert denied.requested_operation_coverage == "unverified"
    assert len(env["calls"]) == 1
    assert len(denied.proposition_coverage) == 1
    assert denied.proposition_coverage[0].status == "authorization_denied"
    assert denied.proposition_coverage[0].premise_statuses == ("authorization_denied", "authorization_denied")

    record = coordinator.persistence.workflow_record("w", prepared.workflow.workflow_id)
    claim_res = next(item for item in record["reservations"] if item["role"] == "claim_verification")
    assert claim_res["state"] == "released" and claim_res["operation_id"] is None
    assert record["tokens_reserved"] == 0 and record["request_attempts"] == 1
    outcomes = coordinator.persistence.workflow_candidate_outcomes("w", prepared.workflow.workflow_id)
    assert len(outcomes) == 2
    assert all(
        o["execution_state"] == "authorization_denied_or_unavailable"
        and o["operation_id"] is None
        and o["stage_id"] is None
        for o in outcomes
    )

    # Pre-continuation finalization snapshot reflects denied predispatch outcomes without errors.
    rev1_snapshot = build_verified_finalization(coordinator.persistence, prepared.workflow)
    assert rev1_snapshot.status == "abstained"

    # Legitimate continuation reuses the grounded answer and completes verification.
    env["consent"].allow_claims = True
    continued = asyncio.run(
        coordinator.verify_existing(
            prepared.workflow,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert continued.parent_result_id == denied.parent_result_id
    assert continued.claims is not None and continued.claims.status == "completed"
    assert continued.relationships is not None and continued.relationships.status == "completed"
    assert continued.requested_operation_coverage == "complete"
    assert [c["kind"] for c in env["calls"]] == ["qa", "claims", "relationships"]

    rev2_snapshot = build_verified_finalization(coordinator.persistence, prepared.workflow)
    rev2_result = persist_verified_finalization(coordinator.persistence, prepared.workflow, rev2_snapshot)
    assert open_finalized_workflow_result(coordinator.persistence, "w", rev2_result.result_id) == rev2_snapshot


def test_denied_relationship_authorization_preserves_claims_and_allows_continuation(tmp_path):
    env = _harness(tmp_path, allow_relationships=False)
    coordinator = env["coordinator"]
    prepared = coordinator.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=5,
        authorization_expires_at=1000.0,
    )
    denied = asyncio.run(
        coordinator.execute_new(
            prepared,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert denied.claims is not None and denied.claims.status == "completed"
    assert denied.relationships is not None and denied.relationships.status == "cancelled"
    assert denied.relationships.operation_id is None
    assert [c["kind"] for c in env["calls"]] == ["qa", "claims"]
    assert denied.requested_operation_coverage == "partial"
    assert denied.proposition_coverage[0].status == "authorization_denied"
    assert denied.proposition_coverage[0].premise_statuses == ("supported", "supported")

    record = coordinator.persistence.workflow_record("w", prepared.workflow.workflow_id)
    rel_res = next(item for item in record["reservations"] if item["role"] == "relationship_verification")
    assert rel_res["state"] == "released" and rel_res["operation_id"] is None
    assert record["tokens_reserved"] == 0 and record["request_attempts"] == 2

    # Persist partial pre-continuation revision and verify it remains immutable across later continuation.
    rev1_snapshot = build_verified_finalization(coordinator.persistence, prepared.workflow)
    assert rev1_snapshot.status == "partial"
    rev1_result = persist_verified_finalization(coordinator.persistence, prepared.workflow, rev1_snapshot)

    # Continuation reuses grounded parent AND completed claims, executing only relationship verification.
    env["consent"].allow_relationships = True
    continued = asyncio.run(
        coordinator.verify_existing(
            prepared.workflow,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert continued.claims is None
    assert continued.relationships is not None and continued.relationships.status == "completed"
    assert continued.proposition_coverage[0].status == "supported"
    assert continued.requested_operation_coverage == "complete"
    assert [c["kind"] for c in env["calls"]] == ["qa", "claims", "relationships"]

    rev2_snapshot = build_verified_finalization(coordinator.persistence, prepared.workflow)
    rev2_result = persist_verified_finalization(coordinator.persistence, prepared.workflow, rev2_snapshot)
    assert open_finalized_workflow_result(coordinator.persistence, "w", rev1_result.result_id) == rev1_snapshot
    assert open_finalized_workflow_result(coordinator.persistence, "w", rev2_result.result_id) == rev2_snapshot


def test_mixed_claim_verdicts_and_blocked_propositions_preserve_premise_outcomes(tmp_path):
    def build_qa(paper_refs, supplied, _prompt, _schema):
        return {
            "completeness": "complete",
            "findings": [
                {
                    "finding_ref": "f1",
                    "paper_ref": paper_refs["p1"],
                    "text": "Claim alpha supported finding.",
                    "evidence_aliases": [supplied["p1"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f2",
                    "paper_ref": paper_refs["p1"],
                    "text": "Claim beta unsupported finding.",
                    "evidence_aliases": [supplied["p1"][1]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f3",
                    "paper_ref": paper_refs["p2"],
                    "text": "Claim gamma supported finding.",
                    "evidence_aliases": [supplied["p2"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f4",
                    "paper_ref": paper_refs["p2"],
                    "text": "Claim delta insufficient finding.",
                    "evidence_aliases": [supplied["p2"][1]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
            ],
            "relationships": [
                {
                    "relationship_ref": "rel-eligible",
                    "kind": "agreement",
                    "text": "Alpha and gamma agree.",
                    "scientific_scope": "Accuracy",
                    "material_dimensions": ["scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f3"],
                },
                {
                    "relationship_ref": "rel-unsup",
                    "kind": "agreement",
                    "text": "Beta and gamma agree.",
                    "scientific_scope": "Accuracy",
                    "material_dimensions": ["scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f2", "f3"],
                },
                {
                    "relationship_ref": "rel-mixed-block",
                    "kind": "disagreement",
                    "text": "Beta and delta disagree.",
                    "scientific_scope": "Accuracy",
                    "material_dimensions": ["scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f2", "f4"],
                },
            ],
        }

    env = _harness(
        tmp_path,
        items_per_paper=2,
        qa_builder=build_qa,
        claim_verdicts={
            "Claim beta unsupported": "unsupported",
            "Claim delta insufficient": "insufficient_evidence",
        },
    )
    coordinator = env["coordinator"]
    prepared = coordinator.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    result = asyncio.run(
        coordinator.execute_new(
            prepared,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert [c["kind"] for c in env["calls"]] == ["qa", "claims", "relationships"]
    # Only the single eligible proposition reached relationship inference.
    rel_prompt_items = json.loads(
        env["calls"][2]["prompt"].split("do not rewrite findings.\n", 1)[1].split("\n", 1)[0]
    )
    assert len(rel_prompt_items) == 1
    assert rel_prompt_items[0]["proposition"]["text"] == "Alpha and gamma agree."

    cov = result.proposition_coverage
    assert [item.status for item in cov] == ["supported", "unsupported_premise", "unsupported_premise"]
    assert cov[0].premise_statuses == ("supported", "supported")
    assert cov[0].relationship_result_id is not None
    assert cov[1].premise_statuses == ("unsupported", "supported")
    assert cov[1].relationship_result_id is None
    assert cov[2].premise_statuses == ("unsupported", "insufficient_evidence")
    assert cov[2].relationship_result_id is None
    assert result.requested_operation_coverage == "partial"
    assert coordinator.proposition_inventory(prepared.workflow.workflow_id, "w") == cov


def test_partial_batch_preparation_with_capacity_excluded_candidates(tmp_path):
    def build_qa(paper_refs, supplied, _prompt, _schema):
        return {
            "completeness": "complete",
            "findings": [
                {
                    "finding_ref": "f1",
                    "paper_ref": paper_refs["p1"],
                    "text": "Finding one.",
                    "evidence_aliases": [supplied["p1"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f2",
                    "paper_ref": paper_refs["p1"],
                    "text": "Finding two.",
                    "evidence_aliases": [supplied["p1"][1]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f3",
                    "paper_ref": paper_refs["p2"],
                    "text": "Finding three.",
                    "evidence_aliases": [supplied["p2"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
            ],
            "relationships": [
                {
                    "relationship_ref": "rel-1",
                    "kind": "agreement",
                    "text": "One and three agree.",
                    "scientific_scope": "Scope A",
                    "material_dimensions": ["scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f3"],
                },
                {
                    "relationship_ref": "rel-2",
                    "kind": "agreement",
                    "text": "Two and three agree.",
                    "scientific_scope": "Scope B",
                    "material_dimensions": ["scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f2", "f3"],
                },
            ],
        }

    # First check claim capacity exclusion: context_tokens=2400 forces 1 claim per batch so max_claim_requests=1
    # batches 1 candidate and excludes 2 others.
    env = _harness(tmp_path / "claims_cap", items_per_paper=2, qa_builder=build_qa)
    coordinator = env["coordinator"]
    prepared = coordinator.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=10,
        authorization_expires_at=1000.0,
    )
    gen = asyncio.run(coordinator.execute_new(prepared, continue_verification=False))
    assert gen.parent_result_id is not None

    # Use max_content_bytes/objects or tight token_budget so at least 1 claim is batched and others excluded.
    from scholarlens.core.claim_verification import candidates_from_persisted_result, plan_verification_batches
    candidates = candidates_from_persisted_result(coordinator.persistence, "w", gen.parent_result_id, "grounded_qa")
    single_plan = plan_verification_batches(
        coordinator.persistence,
        ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        (candidates[0],),
        registration=env["claims"].scheduler.registered_client(env["cfg_id"]),
        limits=env["limits"],
        aggregate_token_budget=100_000,
    )
    exact_one_claim_budget = single_plan.total_reserved_tokens
    # Build a fresh workflow with exact budget ceiling for gen + 1 claim batch + 100 extra tokens (not enough for 2nd).
    tight_wf = coordinator.start_existing(
        "w",
        gen.parent_result_id,
        token_ceiling=exact_one_claim_budget + 10,
        request_ceiling=5,
    )
    # Force separate batches by setting max_evidence_objects=1, max_representations=1 so each claim needs its own batch.
    tight_limits = CapacityLimits(max_evidence_objects=1, max_representations=1, max_content_bytes=1_000_000)
    partial_claims = asyncio.run(
        coordinator.verify_existing(
            tight_wf,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=tight_limits,
            authorization_expires_at=1000.0,
        )
    )
    assert partial_claims.claims is not None and partial_claims.claims.operation_id is not None
    batched_ids = {item.candidate_id for item in partial_claims.claims.candidate_results if item.result_id}
    excluded_ids = {item.candidate_id for item in partial_claims.claims.candidate_results if not item.result_id}
    assert len(batched_ids) == 1 and len(excluded_ids) == 2
    outcomes = {
        row["candidate_id"]: row
        for row in coordinator.persistence.workflow_candidate_outcomes("w", tight_wf.workflow_id)
    }
    for cid in excluded_ids:
        assert outcomes[cid]["execution_state"] == "capacity_limited"
        assert outcomes[cid]["operation_id"] is None
        assert outcomes[cid]["stage_id"] is None
    assert all(cov.status == "capacity_limited" for cov in partial_claims.proposition_coverage)

    # Now check partial relationship capacity exclusion: verify all 3 claims, then cap relationships to 1 batch.
    env2 = _harness(tmp_path / "rel_cap", items_per_paper=2, qa_builder=build_qa)
    coord2 = env2["coordinator"]
    prep2 = coord2.prepare_new(
        env2["search"],
        env2["request"],
        configuration_identity=env2["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env2["limits"],
        token_ceiling=200_000,
        request_ceiling=10,
        authorization_expires_at=1000.0,
    )
    # Run gen + claims first (no rel config yet).
    claims_only = asyncio.run(
        coord2.execute_new(
            prep2,
            continue_verification=True,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=None,
            limits=env2["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert claims_only.claims is not None and claims_only.claims.status == "completed"
    # With max_evidence_objects=2, each 2-premise relationship needs its own batch (2 evidence objects each);
    # max_relationship_requests=1 prepares rel-1 and excludes rel-2 as request_limit/capacity_limited.
    rel_limits = CapacityLimits(max_evidence_objects=2, max_representations=4, max_content_bytes=1_000_000)
    partial_rels = asyncio.run(
        coord2.verify_existing(
            prep2.workflow,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=rel_limits,
            authorization_expires_at=1000.0,
            max_relationship_requests=1,
        )
    )
    assert partial_rels.relationships is not None and partial_rels.relationships.operation_id is not None
    assert [c.status for c in partial_rels.proposition_coverage] == ["supported", "capacity_limited"]
    rel_outcomes = {
        row["candidate_id"]: row
        for row in coord2.persistence.workflow_candidate_outcomes("w", prep2.workflow.workflow_id)
    }
    excluded_rel_cid = partial_rels.proposition_coverage[1].canonical_candidate_id
    assert excluded_rel_cid is not None
    assert rel_outcomes[excluded_rel_cid]["execution_state"] == "capacity_limited"
    assert rel_outcomes[excluded_rel_cid]["operation_id"] is None
    assert rel_outcomes[excluded_rel_cid]["stage_id"] is None
    assert partial_rels.requested_operation_coverage == "partial"


def test_cumulative_token_and_request_attempt_limits_across_child_operations(tmp_path):
    # Request ceiling = 2 allows generation (1) + claims (1) = 2, blocking relationships (0 remaining).
    env = _harness(tmp_path / "req_ceiling")
    coord = env["coordinator"]
    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=2,
        authorization_expires_at=1000.0,
    )
    res = asyncio.run(
        coord.execute_new(
            prep,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert res.claims is not None and res.claims.status == "completed"
    assert res.relationships is None
    assert [c["kind"] for c in env["calls"]] == ["qa", "claims"]
    assert res.proposition_coverage[0].status == "capacity_limited"
    wf_state = load_verified_workflow(coord.persistence, "w", prep.workflow.workflow_id)
    assert wf_state.budget.request_attempts == 2
    assert wf_state.budget.requests_reserved == 0

    # Token ceiling allows generation + claims but leaves < relationship reservation tokens.
    env2 = _harness(tmp_path / "tok_ceiling")
    coord2 = env2["coordinator"]
    prep2 = coord2.prepare_new(
        env2["search"],
        env2["request"],
        configuration_identity=env2["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env2["limits"],
        token_ceiling=200_000,
        request_ceiling=5,
        authorization_expires_at=1000.0,
    )
    gen_tokens = prep2.grounded_plan.accounting.total_token_reservation
    # Actual consumed for gen + claims in _harness is 240 + 240 = 480, plus claim reservation <= 5000.
    # Start an existing workflow over the generated parent with tight token_ceiling just enough for claims.
    gen_res = asyncio.run(coord2.execute_new(prep2, continue_verification=False))
    from scholarlens.core.claim_verification import candidates_from_persisted_result, plan_verification_batches
    cands = candidates_from_persisted_result(coord2.persistence, "w", gen_res.parent_result_id, "grounded_qa")
    claim_plan = plan_verification_batches(
        coord2.persistence,
        ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        cands,
        registration=env2["claims"].scheduler.registered_client(env2["cfg_id"]),
        limits=env2["limits"],
        aggregate_token_budget=100_000,
    )
    tight_token_ceiling = claim_plan.total_reserved_tokens
    wf_tight = coord2.start_existing("w", gen_res.parent_result_id, token_ceiling=tight_token_ceiling, request_ceiling=5)
    calls_before = len(env2["calls"])
    res2 = asyncio.run(
        coord2.verify_existing(
            wf_tight,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=env2["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert res2.claims is not None and res2.claims.status == "completed"
    assert res2.relationships is not None and res2.relationships.status == "preparation_failed"
    assert res2.relationships.operation_id is None
    assert len(env2["calls"]) - calls_before == 1  # only claims ran, no relationship transport
    assert res2.proposition_coverage[0].status == "capacity_limited"
    state2 = load_verified_workflow(coord2.persistence, "w", wf_tight.workflow_id)
    assert state2.budget.tokens_consumed <= tight_token_ceiling
    assert not state2.budget.budget_overrun


def test_existing_completed_claim_and_relationship_results_reused_without_transport(tmp_path):
    env = _harness(tmp_path)
    coord = env["coordinator"]
    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    first = asyncio.run(
        coord.execute_new(
            prep,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert len(env["calls"]) == 3
    before_state = load_verified_workflow(coord.persistence, "w", prep.workflow.workflow_id)

    reused = asyncio.run(
        coord.verify_existing(
            prep.workflow,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert len(env["calls"]) == 3
    assert reused.claims is None
    assert reused.relationships is None
    assert reused.proposition_coverage == first.proposition_coverage
    assert reused.requested_operation_coverage == "complete"
    after_state = load_verified_workflow(coord.persistence, "w", prep.workflow.workflow_id)
    assert after_state.budget == before_state.budget


def test_recovery_of_completed_unassociated_child_results_and_pending_operations(tmp_path, monkeypatch):
    # Case A: unassociated grounded_generation, claim_verification, and relationship_verification results.
    env = _harness(tmp_path / "unassociated")
    coord = env["coordinator"]
    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    # Run qa.execute bound via coordinator's reservation, without calling associate_verified_workflow_result.
    bind_qa = coord._make_authorization_binder(prep.workflow, "grounded_generation")
    qa_res = asyncio.run(env["qa"].execute(prep.grounded_plan, authorization_transform=bind_qa))
    assert qa_res.result_id and qa_res.operation_id
    assert coord.persistence.workflow_results("w", prep.workflow.workflow_id, role="grounded_parent") == ()

    # Calling verify_existing recovers & associates the unassociated grounded_parent with 0 new QA transport!
    calls_before = len(env["calls"])
    recovered_flow = asyncio.run(
        coord.verify_existing(
            prep.workflow,
            claim_configuration_identity=None,
            relationship_configuration_identity=None,
            limits=None,
            authorization_expires_at=1000.0,
        )
    )
    assert recovered_flow.parent_result_id == qa_res.result_id
    assert len(env["calls"]) == calls_before

    # Now simulate unassociated claim_verification operation:
    from scholarlens.core.claim_verification import candidates_from_persisted_result, plan_verification_batches
    cands = candidates_from_persisted_result(coord.persistence, "w", qa_res.result_id, "grounded_qa")
    cplan = plan_verification_batches(
        coord.persistence,
        ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        cands,
        registration=env["claims"].scheduler.registered_client(env["cfg_id"]),
        limits=env["limits"],
        aggregate_token_budget=100_000,
    )
    bind_clm = coord._make_authorization_binder(prep.workflow, "claim_verification")
    clm_res = asyncio.run(env["claims"].execute(cplan, authorization_expires_at=1000.0, authorization_transform=bind_clm))
    assert clm_res.operation_id and all(item.result_id for item in clm_res.candidate_results)
    assert coord.persistence.workflow_results("w", prep.workflow.workflow_id, role="claim_verification") == ()
    assert [c["kind"] for c in env["calls"]] == ["qa", "claims"]

    # verify_existing recovers & associates claims without new claim transport, then runs relationships!
    after_rel = asyncio.run(
        coord.verify_existing(
            prep.workflow,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert [c["kind"] for c in env["calls"]] == ["qa", "claims", "relationships"]
    assert after_rel.proposition_coverage[0].status == "supported"
    assert len(coord.persistence.workflow_results("w", prep.workflow.workflow_id, role="claim_verification")) == 2

    # Case B: pending authorized claim operation must NOT be replaced by a new operation.
    env2 = _harness(tmp_path / "pending")
    coord2 = env2["coordinator"]
    prep2 = coord2.prepare_new(
        env2["search"],
        env2["request"],
        configuration_identity=env2["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env2["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    gen2 = asyncio.run(coord2.execute_new(prep2, continue_verification=False))
    assert gen2.parent_result_id is not None

    async def interrupt_dispatch(**_kwargs):
        raise RuntimeError("interrupted before attempt")

    orig_dispatch = env2["scheduler"].dispatch
    monkeypatch.setattr(env2["scheduler"], "dispatch", interrupt_dispatch)
    pending_exec = asyncio.run(
        coord2.verify_existing(
            prep2.workflow,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=env2["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert pending_exec.claims is not None and pending_exec.claims.operation_id is not None
    pending_op_id = pending_exec.claims.operation_id
    monkeypatch.setattr(env2["scheduler"], "dispatch", orig_dispatch)

    # Re-calling verify_existing does NOT replace the existing pending authorized operation!
    consent_before = len(env2["consent"].events)
    blocked = asyncio.run(
        coord2.verify_existing(
            prep2.workflow,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=env2["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert len(env2["consent"].events) == consent_before
    assert len(env2["calls"]) == 1
    assert blocked.proposition_coverage[0].status == "unverified_premise"

    # Explicit continuation via recover_child(..., continue_pending=True) finishes the pending operation.
    resumed_claims = asyncio.run(
        coord2.recover_child(
            prep2.workflow, operation_id=pending_op_id, role="claim_verification", continue_pending=True
        )
    )
    assert resumed_claims.status == "completed"
    assert [c["kind"] for c in env2["calls"]] == ["qa", "claims"]
    final_exec = asyncio.run(
        coord2.verify_existing(
            prep2.workflow,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=env2["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert [c["kind"] for c in env2["calls"]] == ["qa", "claims", "relationships"]
    assert final_exec.proposition_coverage[0].status == "supported"


def test_unknown_remote_outcomes_never_automatically_redispatched(tmp_path):
    env = _harness(tmp_path / "claim_unknown", fail_stage="claims", fail_status=503)
    coord = env["coordinator"]
    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    unknown_exec = asyncio.run(
        coord.execute_new(
            prep,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert unknown_exec.claims is not None and unknown_exec.claims.status == "outcome_unknown"
    assert len(env["calls"]) == 2
    assert unknown_exec.proposition_coverage[0].status == "unknown_remote_outcome"
    assert unknown_exec.proposition_coverage[0].premise_statuses == ("unknown_remote_outcome", "unknown_remote_outcome")
    assert coord.proposition_inventory(prep.workflow.workflow_id, "w")[0].status == "unknown_remote_outcome"

    # Even when transport becomes healthy, recover_child and verify_existing NEVER redispatch!
    env["state"]["fail_stage"] = None
    rec1 = asyncio.run(
        coord.recover_child(
            prep.workflow,
            operation_id=unknown_exec.claims.operation_id,
            role="claim_verification",
            continue_pending=False,
        )
    )
    rec2 = asyncio.run(
        coord.recover_child(
            prep.workflow,
            operation_id=unknown_exec.claims.operation_id,
            role="claim_verification",
            continue_pending=True,
        )
    )
    again = asyncio.run(
        coord.verify_existing(
            prep.workflow,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert rec1.status == "outcome_unknown" and rec2.status == "outcome_unknown"
    assert len(env["calls"]) == 2
    assert again.proposition_coverage[0].status == "unknown_remote_outcome"

    # Also verify unknown remote outcome at relationship verification stage.
    env2 = _harness(tmp_path / "rel_unknown", fail_stage="relationships", fail_status=0)
    coord2 = env2["coordinator"]
    prep2 = coord2.prepare_new(
        env2["search"],
        env2["request"],
        configuration_identity=env2["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env2["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    rel_unknown = asyncio.run(
        coord2.execute_new(
            prep2,
            continue_verification=True,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=env2["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert rel_unknown.relationships is not None and rel_unknown.relationships.status == "outcome_unknown"
    assert rel_unknown.proposition_coverage[0].status == "unknown_remote_outcome"
    assert coord2.proposition_inventory(prep2.workflow.workflow_id, "w")[0].status == "unknown_remote_outcome"
    assert len(env2["calls"]) == 3

    env2["state"]["fail_stage"] = None
    rel_again = asyncio.run(
        coord2.verify_existing(
            prep2.workflow,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=env2["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert len(env2["calls"]) == 3
    assert rel_again.proposition_coverage[0].status == "unknown_remote_outcome"


def test_unrelated_same_scope_grounded_parent_substitution_and_contract_mismatch_rejected(tmp_path):
    env = _harness(tmp_path)
    coord = env["coordinator"]
    # Generate two separate v2 answers in the same workspace and paper_ids with the same question.
    plan_a = env["qa"].prepare(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        reservation_limit=100_000,
        response_version="grounded-qa-v2",
        authorization_expires_at=1000.0,
    )
    ans_a = asyncio.run(env["qa"].execute(plan_a))
    other_req = ResearchRetrievalRequest(
        scope=ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        query_text="A different same-scope question.",
        index_bindings=env["bindings"],
        task_kind="cross_paper",
    )
    plan_b = env["qa"].prepare(
        env["search"],
        other_req,
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        reservation_limit=100_000,
        response_version="grounded-qa-v2",
        authorization_expires_at=1000.0,
    )
    ans_b = asyncio.run(env["qa"].execute(plan_b))
    # Also generate a second independent answer for the EXACT same question!
    plan_a_dup = env["qa"].prepare(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        reservation_limit=100_000,
        response_version="grounded-qa-v2",
        authorization_expires_at=1001.0,
    )
    ans_a_dup = asyncio.run(env["qa"].execute(plan_a_dup))
    assert ans_a_dup.result_id is not None and ans_a.result_id != ans_a_dup.result_id

    # 1) new_grounded_qa_v2 workflow before generation cannot adopt ans_a or ans_b via verify_existing.
    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    with pytest.raises(ValueError, match="no grounded parent result"):
        asyncio.run(
            coord.verify_existing(
                prep.workflow,
                ans_a.result_id,
                claim_configuration_identity=None,
                relationship_configuration_identity=None,
                limits=None,
                authorization_expires_at=None,
            )
        )

    # 2) execute_new rejects mismatched plan or tampered workflow contract.
    mismatched_prep = prep.model_copy(update={"grounded_plan": plan_b})
    with pytest.raises(ValueError, match="differs from its verified Q&A workflow identity"):
        asyncio.run(coord.execute_new(mismatched_prep, continue_verification=False))

    tampered_contract = prep.workflow.model_copy(update={"token_ceiling": 999_999})
    with pytest.raises(ValueError, match="authoritative durable contract"):
        asyncio.run(coord.execute_new(prep.model_copy(update={"workflow": tampered_contract}), continue_verification=False))

    # 3) execute_new generates its own parent, and rejects a second execute_new or parent substitution.
    executed = asyncio.run(coord.execute_new(prep, continue_verification=False))
    assert executed.parent_result_id is not None
    with pytest.raises(ValueError, match="already has an associated grounded parent"):
        asyncio.run(coord.execute_new(prep, continue_verification=False))
    with pytest.raises(ValueError, match="already bound to a different grounded parent"):
        asyncio.run(
            coord.verify_existing(
                prep.workflow,
                ans_a_dup.result_id,
                claim_configuration_identity=None,
                relationship_configuration_identity=None,
                limits=None,
                authorization_expires_at=None,
            )
        )

    # 4) existing_grounded_qa workflow bound to ans_a rejects ans_a_dup and ans_b.
    wf_existing = coord.start_existing("w", ans_a.result_id, token_ceiling=100_000, request_ceiling=4)
    for bad_id in (ans_a_dup.result_id, ans_b.result_id):
        with pytest.raises(ValueError, match="different grounded parent"):
            asyncio.run(
                coord.verify_existing(
                    wf_existing,
                    bad_id,
                    claim_configuration_identity=None,
                    relationship_configuration_identity=None,
                    limits=None,
                    authorization_expires_at=None,
                )
            )


def test_overlapping_execution_contexts_do_not_interfere_with_authorization_or_reservations(tmp_path):
    async def yield_during_confirm(_kind, _plan, _auth):
        await asyncio.sleep(0)

    env = _harness(tmp_path, on_confirm=yield_during_confirm)
    coord = env["coordinator"]
    req_one = env["request"]
    req_two = ResearchRetrievalRequest(
        scope=ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        query_text="Second concurrent verified Q&A question.",
        index_bindings=env["bindings"],
        task_kind="cross_paper",
    )
    prep_one = coord.prepare_new(
        env["search"],
        req_one,
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    prep_two = coord.prepare_new(
        env["search"],
        req_two,
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    standalone_plan = env["qa"].prepare(
        env["search"],
        ResearchRetrievalRequest(
            scope=ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
            query_text="Standalone unattached Q&A question.",
            index_bindings=env["bindings"],
            task_kind="cross_paper",
        ),
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        reservation_limit=100_000,
        response_version="grounded-qa-v2",
        authorization_expires_at=1000.0,
    )

    async def run_all():
        return await asyncio.gather(
            coord.execute_new(
                prep_one,
                continue_verification=True,
                claim_configuration_identity=env["cfg_id"],
                relationship_configuration_identity=env["cfg_id"],
                limits=env["limits"],
                authorization_expires_at=1000.0,
            ),
            env["qa"].execute(standalone_plan),
            coord.execute_new(
                prep_two,
                continue_verification=True,
                claim_configuration_identity=env["cfg_id"],
                relationship_configuration_identity=env["cfg_id"],
                limits=env["limits"],
                authorization_expires_at=1000.0,
            ),
        )

    res_one, standalone_res, res_two = asyncio.run(run_all())
    assert res_one.requested_operation_coverage == "complete"
    assert res_two.requested_operation_coverage == "complete"
    assert standalone_res.status == "answered" and standalone_res.operation_id is not None

    # Standalone operation has NO workflow binding in persisted authorization!
    standalone_op = coord.persistence.load_operation_contract("w", standalone_res.operation_id)
    standalone_auth = coord.persistence.load_authorization("w", standalone_op.authorization_id)
    assert standalone_auth.workflow_id is None
    assert standalone_auth.workflow_reservation_id is None
    assert standalone_auth.workflow_role is None

    # Both workflows kept strictly separate operations and reservations.
    wf_one_state = load_verified_workflow(coord.persistence, "w", prep_one.workflow.workflow_id)
    wf_two_state = load_verified_workflow(coord.persistence, "w", prep_two.workflow.workflow_id)
    assert set(wf_one_state.operation_ids).isdisjoint(wf_two_state.operation_ids)
    assert standalone_res.operation_id not in wf_one_state.operation_ids
    assert standalone_res.operation_id not in wf_two_state.operation_ids
    for wf_id, wf_state in (
        (prep_one.workflow.workflow_id, wf_one_state),
        (prep_two.workflow.workflow_id, wf_two_state),
    ):
        for op_id in wf_state.operation_ids:
            op = coord.persistence.load_operation_contract("w", op_id)
            auth = coord.persistence.load_authorization("w", op.authorization_id)
            assert auth.workflow_id == wf_id


def test_identical_propositions_share_verification_and_distinct_propositions_remain_separate(tmp_path):
    def build_qa(paper_refs, supplied, _prompt, _schema):
        return {
            "completeness": "complete",
            "findings": [
                {
                    "finding_ref": "f1",
                    "paper_ref": paper_refs["p1"],
                    "text": "Paper p1 reports 91.2% accuracy.",
                    "evidence_aliases": [supplied["p1"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
                {
                    "finding_ref": "f2",
                    "paper_ref": paper_refs["p2"],
                    "text": "Paper p2 reports 91.2% accuracy.",
                    "evidence_aliases": [supplied["p2"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                },
            ],
            "relationships": [
                {
                    "relationship_ref": "rel-dup-1",
                    "kind": "agreement",
                    "text": "Both papers report 91.2% accuracy.",
                    "scientific_scope": "Reported accuracy",
                    "material_dimensions": ["metric", "scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f2"],
                },
                {
                    "relationship_ref": "rel-dup-2",
                    "kind": "agreement",
                    "text": "Both papers report 91.2% accuracy.",
                    "scientific_scope": "Reported accuracy",
                    "material_dimensions": ["metric", "scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f2"],
                },
                {
                    "relationship_ref": "rel-distinct-kind",
                    "kind": "superiority",
                    "text": "Both papers report 91.2% accuracy.",
                    "scientific_scope": "Reported accuracy",
                    "material_dimensions": ["metric", "scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f2"],
                },
                {
                    "relationship_ref": "rel-distinct-text",
                    "kind": "agreement",
                    "text": "Paper p1 and paper p2 both report 91.2% accuracy.",
                    "scientific_scope": "Reported accuracy",
                    "material_dimensions": ["metric", "scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f1", "f2"],
                },
                {
                    "relationship_ref": "rel-distinct-order",
                    "kind": "agreement",
                    "text": "Both papers report 91.2% accuracy.",
                    "scientific_scope": "Reported accuracy",
                    "material_dimensions": ["metric", "scope"],
                    "target_dimensions": [],
                    "premise_refs": ["f2", "f1"],
                },
            ],
        }

    env = _harness(tmp_path, qa_builder=build_qa)
    coord = env["coordinator"]
    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    res = asyncio.run(
        coord.execute_new(
            prep,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    # 5 original propositions deduplicated into 4 unique canonical inputs.
    rel_items = json.loads(
        env["calls"][2]["prompt"].split("do not rewrite findings.\n", 1)[1].split("\n", 1)[0]
    )
    assert len(rel_items) == 4
    assert len(res.proposition_coverage) == 5
    assert len(res.proposition_input_mappings) == 4

    dup1, dup2, d_kind, d_text, d_order = res.proposition_coverage
    assert dup1.relationship_id != dup2.relationship_id
    assert dup1.relationship_result_id == dup2.relationship_result_id is not None
    assert dup1.canonical_candidate_id == dup2.canonical_candidate_id is not None
    assert dup1.shared_with_relationship_ids == (dup2.relationship_id,)
    assert dup2.shared_with_relationship_ids == (dup1.relationship_id,)

    # Distinct propositions stay separate with distinct result IDs and empty shared_with_relationship_ids.
    distinct_rids = {d_kind.relationship_result_id, d_text.relationship_result_id, d_order.relationship_result_id}
    assert len(distinct_rids) == 3
    assert dup1.relationship_result_id not in distinct_rids
    for item in (d_kind, d_text, d_order):
        assert item.shared_with_relationship_ids == ()
    assert coord.proposition_inventory(prep.workflow.workflow_id, "w") == res.proposition_coverage


def test_historical_v1_compatibility_and_defensive_v2_behavior(tmp_path):
    # Single-paper v1 answer: verified finding IS eligible for finalization conclusion.
    _repo1, _search1, consent1, scheduler1, qa1, plan1, calls1 = _qa_system(
        tmp_path / "v1_single", task_kind="single_paper", paper_count=1, response_version="grounded-qa-v1"
    )
    v1_single = asyncio.run(qa1.execute(plan1))
    claims1 = ClaimVerificationWorkflow(repository=qa1.repository, scheduler=scheduler1, consent=consent1)
    rels1 = RelationshipVerificationWorkflow(repository=qa1.repository, scheduler=scheduler1, consent=consent1)
    coord1 = VerifiedQAWorkflow(qa=qa1, claims=claims1, relationships=rels1)
    wf1 = coord1.start_existing("w", v1_single.result_id, token_ceiling=100_000, request_ceiling=4)

    # Note: _qa_system's handler handles QA only; let's verify claims via _harness or a claim handler.
    assert v1_single.answer.contract_version == "grounded-qa-v1"

    # Full v1 single-paper + cross-paper verification using _harness handler:
    env_v1 = _harness(tmp_path / "v1_cross")
    v1_cross_plan = env_v1["qa"].prepare(
        env_v1["search"],
        env_v1["request"],
        configuration_identity=env_v1["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_v1["limits"],
        reservation_limit=100_000,
        response_version="grounded-qa-v1",
        authorization_expires_at=1000.0,
    )
    v1_cross = asyncio.run(env_v1["qa"].execute(v1_cross_plan))
    wf_cross = env_v1["coordinator"].start_existing(
        "w", v1_cross.result_id, token_ceiling=100_000, request_ceiling=4
    )
    exec_cross = asyncio.run(
        env_v1["coordinator"].verify_existing(
            wf_cross,
            claim_configuration_identity=env_v1["cfg_id"],
            relationship_configuration_identity=env_v1["cfg_id"],
            limits=env_v1["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert exec_cross.claims is not None and exec_cross.claims.status == "completed"
    assert exec_cross.relationships is None
    assert exec_cross.proposition_coverage == ()
    assert [c.finding_location for c in exec_cross.claims.candidate_results] == ["findings[0]", "findings[1]"]
    assert "Verified Q&A v2 defensive policy" not in env_v1["calls"][1]["prompt"]
    snap_cross = build_verified_finalization(env_v1["coordinator"].persistence, wf_cross)
    assert all(not item.eligible_for_conclusion for item in snap_cross.finding_coverage)

    # Single-paper v1 answer via same repo:
    single_req = ResearchRetrievalRequest(
        scope=ResearchScope(workspace_id="w", paper_ids=("p1",)),
        query_text="What does p1 report?",
        index_bindings=(env_v1["bindings"][0],),
        task_kind="single_paper",
    )
    v1_single_plan = env_v1["qa"].prepare(
        env_v1["search"],
        single_req,
        configuration_identity=env_v1["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_v1["limits"],
        reservation_limit=100_000,
        response_version="grounded-qa-v1",
        authorization_expires_at=1000.0,
    )
    v1_single_res = asyncio.run(env_v1["qa"].execute(v1_single_plan))
    wf_single = env_v1["coordinator"].start_existing(
        "w", v1_single_res.result_id, token_ceiling=100_000, request_ceiling=4
    )
    exec_single = asyncio.run(
        env_v1["coordinator"].verify_existing(
            wf_single,
            claim_configuration_identity=env_v1["cfg_id"],
            relationship_configuration_identity=env_v1["cfg_id"],
            limits=env_v1["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert exec_single.requested_operation_coverage == "complete"
    snap_single = build_verified_finalization(env_v1["coordinator"].persistence, wf_single)
    assert all(item.eligible_for_conclusion for item in snap_single.finding_coverage)


def test_partial_grounded_answer_and_status_distinctions(tmp_path, monkeypatch):
    # 1) Partial grounded answer cannot report complete requested_operation_coverage even when all
    #    available candidates are verified.
    def partial_qa(paper_refs, supplied, _prompt, _schema):
        return {
            "completeness": "partial",
            "findings": [
                {
                    "finding_ref": "f1",
                    "paper_ref": paper_refs["p1"],
                    "text": "Only p1 has reported results.",
                    "evidence_aliases": [supplied["p1"][0]],
                    "scientific_conditions": [],
                    "relevant_limitations": [],
                }
            ],
            "relationships": [],
        }

    env = _harness(tmp_path / "partial_cov", qa_builder=partial_qa)
    coord = env["coordinator"]
    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    partial_exec = asyncio.run(
        coord.execute_new(
            prep,
            continue_verification=True,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert partial_exec.claims is not None and partial_exec.claims.status == "completed"
    assert partial_exec.requested_operation_coverage == "partial"

    # 2) Unavailable configuration vs post-authorization cancellation vs awaiting_persistence.
    env2 = _harness(tmp_path / "statuses")
    coord2 = env2["coordinator"]
    prep2 = coord2.prepare_new(
        env2["search"],
        env2["request"],
        configuration_identity=env2["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env2["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    gen2 = asyncio.run(coord2.execute_new(prep2, continue_verification=False))
    unavail = asyncio.run(
        coord2.verify_existing(
            prep2.workflow,
            claim_configuration_identity=None,
            relationship_configuration_identity=None,
            limits=env2["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert unavail.proposition_coverage[0].status == "configuration_unavailable"
    assert coord2.proposition_inventory(prep2.workflow.workflow_id, "w")[0].status == "configuration_unavailable"

    # Inject awaiting_persistence on claims persistence -> pending_persistence.
    orig_persist = env2["claims"]._persist_batch_decisions
    monkeypatch.setattr(
        env2["claims"],
        "_persist_batch_decisions",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("injected claim persistence failure")),
    )
    awaiting = asyncio.run(
        coord2.verify_existing(
            prep2.workflow,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=env2["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert awaiting.claims is not None and awaiting.claims.status == "awaiting_persistence"
    assert awaiting.proposition_coverage[0].status == "pending_persistence"

    # Restore persistence -> next verify_existing recovers completed response with 0 new claim transport!
    monkeypatch.setattr(env2["claims"], "_persist_batch_decisions", orig_persist)
    calls_before = len(env2["calls"])
    recovered = asyncio.run(
        coord2.verify_existing(
            prep2.workflow,
            claim_configuration_identity=env2["cfg_id"],
            relationship_configuration_identity=env2["cfg_id"],
            limits=env2["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert [c["kind"] for c in env2["calls"][calls_before:]] == ["relationships"]
    assert recovered.proposition_coverage[0].status == "supported"

    # Post-authorization cancellation on relationships -> cancelled (distinct from authorization_denied).
    env3 = _harness(tmp_path / "cancelled")
    coord3 = env3["coordinator"]
    prep3 = coord3.prepare_new(
        env3["search"],
        env3["request"],
        configuration_identity=env3["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env3["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    orig_dispatch = env3["scheduler"].dispatch

    async def cancel_on_rel(*, operation_id, stage, manifest, request):
        if stage.startswith("relationship_"):
            env3["scheduler"].cancel(operation_id)
        return await orig_dispatch(operation_id=operation_id, stage=stage, manifest=manifest, request=request)

    monkeypatch.setattr(env3["scheduler"], "dispatch", cancel_on_rel)
    cancelled_exec = asyncio.run(
        coord3.execute_new(
            prep3,
            continue_verification=True,
            claim_configuration_identity=env3["cfg_id"],
            relationship_configuration_identity=env3["cfg_id"],
            limits=env3["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert cancelled_exec.relationships is not None and cancelled_exec.relationships.status == "cancelled"
    assert cancelled_exec.relationships.operation_id is not None
    assert cancelled_exec.proposition_coverage[0].status == "cancelled"
    assert coord3.proposition_inventory(prep3.workflow.workflow_id, "w")[0].status == "cancelled"



def test_verified_qa_expiry_zero_release_observability_and_exact_unknown_attempt_ownership(
    tmp_path, monkeypatch, caplog
):
    from scholarlens.core.claim_verification import candidates_from_persisted_result, plan_verification_batches

    # 1) Explicit reservation_limit=0 fails closed; explicit authorization_expires_at=0.0 is rejected before claim consent/dispatch.
    env = _harness(tmp_path / "r1_qa")
    coord = env["coordinator"]
    with pytest.raises(ValueError):
        coord.prepare_new(
            env["search"],
            env["request"],
            configuration_identity=env["cfg_id"],
            requirements=AssemblyRequirements(),
            limits=env["limits"],
            token_ceiling=100_000,
            request_ceiling=6,
            authorization_expires_at=1000.0,
            reservation_limit=0,
        )

    prep = coord.prepare_new(
        env["search"],
        env["request"],
        configuration_identity=env["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env["limits"],
        token_ceiling=100_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    with pytest.raises(ValueError, match="future"):
        asyncio.run(
            coord.execute_new(
                prep,
                continue_verification=True,
                claim_configuration_identity=env["cfg_id"],
                relationship_configuration_identity=env["cfg_id"],
                limits=env["limits"],
                authorization_expires_at=0.0,
            )
        )
    assert [c["kind"] for c in env["calls"]] == ["qa"]
    assert [e[0] for e in env["consent"].events] == ["grounded_generation"]

    # 2) Post-denial cleanup surfaces injected persistence errors and unwinding preserves primary exception + note/warning.
    env["consent"].allow_claims = False
    orig_release = coord.persistence.release_unattached_workflow_reservation
    monkeypatch.setattr(
        coord.persistence,
        "release_unattached_workflow_reservation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("injected qa release failure")),
    )
    with pytest.raises(RuntimeError, match="injected qa release failure"):
        asyncio.run(
            coord.verify_existing(
                prep.workflow,
                claim_configuration_identity=env["cfg_id"],
                relationship_configuration_identity=env["cfg_id"],
                limits=env["limits"],
                authorization_expires_at=1000.0,
            )
        )
    monkeypatch.setattr(coord.persistence, "release_unattached_workflow_reservation", orig_release)
    for item in coord.persistence.workflow_record("w", prep.workflow.workflow_id)["reservations"]:
        if item["role"] == "claim_verification" and item["state"] == "reserved" and item["operation_id"] is None:
            orig_release("w", prep.workflow.workflow_id, item["reservation_id"])

    # Normal cleanup releases cleanly after restoration.
    denied_res = asyncio.run(
        coord.verify_existing(
            prep.workflow,
            claim_configuration_identity=env["cfg_id"],
            relationship_configuration_identity=env["cfg_id"],
            limits=env["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert denied_res.claims is not None and denied_res.claims.status == "cancelled"

    # Unwinding preserves primary error and attaches note + warning.
    monkeypatch.setattr(
        coord.persistence,
        "release_unattached_workflow_reservation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("unwinding db error")),
    )

    async def boom_qa_claims(plan, *, authorization_expires_at, authorization_transform=None):
        auth = env["claims"]._build_authorization(plan, authorization_expires_at=authorization_expires_at)
        authorization_transform(auth, plan)
        raise RuntimeError("primary qa claim crash")

    monkeypatch.setattr(env["claims"], "execute", boom_qa_claims)
    with caplog.at_level("WARNING"):
        with pytest.raises(RuntimeError, match="primary qa claim crash") as exc_info:
            asyncio.run(
                coord.verify_existing(
                    prep.workflow,
                    claim_configuration_identity=env["cfg_id"],
                    relationship_configuration_identity=env["cfg_id"],
                    limits=env["limits"],
                    authorization_expires_at=1000.0,
                )
            )
    assert any("Failed to release unattached reservation" in note for note in getattr(exc_info.value, "__notes__", []))
    assert any("Failed to release unattached workflow reservation" in rec.message for rec in caplog.records)

    # 3) _can_record_dispatched_outcome isolates unknown_remote_outcome by exact workflow/reservation/operation.
    env_t = _harness(tmp_path / "r4_qa_real", fail_stage="claims", fail_status=0)
    coord_t = env_t["coordinator"]
    prep_ta = coord_t.prepare_new(
        env_t["search"],
        env_t["request"],
        configuration_identity=env_t["cfg_id"],
        requirements=AssemblyRequirements(),
        limits=env_t["limits"],
        token_ceiling=200_000,
        request_ceiling=6,
        authorization_expires_at=1000.0,
    )
    exec_ta = asyncio.run(
        coord_t.execute_new(
            prep_ta,
            continue_verification=True,
            claim_configuration_identity=env_t["cfg_id"],
            relationship_configuration_identity=env_t["cfg_id"],
            limits=env_t["limits"],
            authorization_expires_at=1000.0,
        )
    )
    assert exec_ta.claims is not None and exec_ta.claims.operation_id is not None
    op_ta = exec_ta.claims.operation_id
    assert coord_t._can_record_dispatched_outcome(
        "w", prep_ta.workflow.workflow_id, op_ta, "verification_batch_0", "unknown_remote_outcome"
    )

    wf_tb = coord_t.start_existing("w", exec_ta.parent_result_id, token_ceiling=100_000, request_ceiling=5)
    cands_tb = candidates_from_persisted_result(coord_t.persistence, "w", exec_ta.parent_result_id, "grounded_qa")
    plan_tb = plan_verification_batches(
        coord_t.persistence,
        ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
        cands_tb,
        registration=env_t["scheduler"].registered_client(env_t["cfg_id"]),
        limits=env_t["limits"],
        aggregate_token_budget=100_000,
    )
    bind_tb = coord_t._make_authorization_binder(wf_tb, "claim_verification")
    auth_tb = bind_tb(env_t["claims"]._build_authorization(plan_tb, authorization_expires_at=1000.0), plan_tb)
    grant_tb = asyncio.run(env_t["consent"].confirm_exact_verification(plan_tb, auth_tb))
    op_tb = asyncio.run(env_t["scheduler"].authorize_operation(auth_tb, expected_receipt_id=grant_tb.receipt_id))
    with env_t["repo"].database.transaction() as db:
        db.execute(
            "UPDATE research_stage_state SET state='outcome_unknown' WHERE workspace_id=? AND operation_id=? AND stage_id=?",
            ("w", op_tb, "verification_batch_0"),
        )
    assert not coord_t._can_record_dispatched_outcome(
        "w", wf_tb.workflow_id, op_tb, "verification_batch_0", "unknown_remote_outcome"
    )
    assert not coord_t._can_record_dispatched_outcome(
        "w", wf_tb.workflow_id, op_ta, "verification_batch_0", "unknown_remote_outcome"
    )
