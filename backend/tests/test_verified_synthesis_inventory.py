import asyncio
import json
from datetime import datetime, timezone

import httpx
import pytest

from scholarlens.adapters.groq import groq_research_registration
from scholarlens.core.accounting import account_payload
from scholarlens.core.claim_verification import (
    VerificationCandidate,
    VerificationParentRef,
    VerificationSupplementaryPlan,
    _build_verification_prompt,
    _reopen_parent,
    assemble_verification_evidence_from_parents,
    candidates_from_persisted_result,
    plan_verification_batches,
    plan_verification_batches_from_parents,
    verify_persisted_candidate,
)
from scholarlens.core.grounded_synthesis import (
    GroundedSynthesisWorkflow,
    SynthesisConsentGrant,
    SynthesisRequest,
    digest as synthesis_digest,
    open_saved_synthesis,
    prepare_grounded_synthesis,
)
from scholarlens.core.relationship_verification import (
    RelationshipCandidate,
    RelationshipCandidateInput,
    RelationshipPremise,
    RelationshipProposition,
    plan_relationship_batches,
)
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, ResearchScope
from scholarlens.core.research_scheduler import (
    ConsentConfirmation,
    ProviderRateLimit,
    ResearchInferenceScheduler,
)
from scholarlens.core.verification_workflow import (
    ClaimVerificationWorkflow,
    VerificationConsentGrant,
    open_saved_verification_batch,
    open_saved_verification_claim,
    open_supported_verification_premise,
    open_supported_verification_premise_context,
    verification_stage_id,
)
from scholarlens.core.verified_workflow import (
    ContractVersionBinding,
    VerifiedWorkflowContract,
    WorkflowParentRef,
    WorkflowStageBinding,
    _authoritative_inventory,
    _authoritative_proposition_request_ids,
    _digest,
    build_verified_finalization,
    create_verified_workflow,
    open_finalized_workflow_result,
    persist_verified_finalization,
    record_candidate_execution_outcome,
    register_relationship_proposition,
    reserve_workflow_operation,
    reuse_historical_result,
)
from scholarlens.storage.repository import OwnershipError
from scholarlens.storage.research import (
    PersistenceValidationError,
    ResearchPersistence,
    ResearchPersistenceConflict,
    ResearchResultContract,
    ResearchResultProvenance,
    binary_safe_dumps,
)
from test_analysis_workflow import _setup as _setup_analysis
from test_grounded_qa import _qa_system
from test_typed_research_inference import _client


def _limits() -> CapacityLimits:
    return CapacityLimits(max_evidence_objects=30, max_representations=60, max_content_bytes=2_000_000)


def _synthesis_contract(
    workspace_id: str,
    paper_ids: tuple[str, ...],
    original_input: dict,
    *,
    grounded_version: str = "grounded-synthesis-v1",
    claim_version: str = "multimodal-claim-verification-v1",
    rel_version: str = "multimodal-relationship-plan-v2",
    token_ceiling: int = 500_000,
    request_ceiling: int = 20,
) -> VerifiedWorkflowContract:
    return VerifiedWorkflowContract.build(
        workflow_type="research_synthesis",
        workspace_id=workspace_id,
        paper_ids=paper_ids,
        original_input=original_input,
        contract_versions=(
            ContractVersionBinding(name="grounded_synthesis", version=grounded_version),
            ContractVersionBinding(name="claim_verification", version=claim_version),
            ContractVersionBinding(name="relationship_verification", version=rel_version),
        ),
        token_ceiling=token_ceiling,
        request_ceiling=request_ceiling,
    )


def _build_synthesis_env(
    tmp_path,
    *,
    topic: str | None = "synthetic cross-paper topic",
    aspect_ids: tuple[str, ...] = ("evaluation_results", "limitations"),
    empty_findings: bool = False,
    with_relationships: bool = True,
    malformed_response: bool = False,
    bind_new_workflow: bool = False,
    supplementary_evidence: bool = False,
    representation_limited: bool = False,
    allow_nonprepared: bool = False,
    duplicate_relationship: bool = False,
    paper_count: int = 2,
):
    repo, search, _old_consent, old_scheduler, _old_qa, _old_plan, _old_calls = _qa_system(
        tmp_path / "base", task_kind="cross_paper", paper_count=2
    )
    if paper_count == 3:
        from test_claim_verification import _add_paper_with_multimodal_evidence
        _, _, _, third_binding, third_candidates = _add_paper_with_multimodal_evidence(repo, "p3", with_table_crop=False, with_figure=False)
        search.bindings = (*search.bindings, third_binding)
        search.candidates = (*search.candidates, *third_candidates.values())
    bindings = tuple(search.bindings)
    paper_ids = tuple(item.paper_id for item in bindings)
    if supplementary_evidence:
        from test_claim_verification import _add_paper_with_multimodal_evidence
        replacement_bindings = []
        replacement_candidates = []
        for paper_id in paper_ids:
            _doc, _snap, _items, binding, candidates = _add_paper_with_multimodal_evidence(
                repo, paper_id, extraction_revision="supplementary",
                with_table_crop=not representation_limited, with_table_cells=not representation_limited,
                with_figure=not representation_limited)
            replacement_bindings.append(binding)
            if representation_limited:
                replacement_candidates.extend(value for value in candidates.values()
                    if next(item for item in _items if item.evidence_id == value.evidence_id).modality == "table")
            else:
                replacement_candidates.extend(candidates.values())
        bindings = tuple(replacement_bindings)
        search.bindings = bindings
        search.candidates = tuple(replacement_candidates)
    request = SynthesisRequest(
        workspace_id="w",
        paper_ids=paper_ids,
        topic=topic,
        aspect_ids=aspect_ids,
    )
    state = {"time": 20.0, "preparation": None, "claim_plan": None,
             "relationship_plan": None, "relationship_plan_history": [], "relationship_denied": False,
             "relationship_consent_calls": 0, "relationship_response_mode": "valid",
             "claim_response_mode": "valid", "claim_verdicts": {}}
    calls: list[httpx.Request] = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        calls.append(http_request)
        body = json.loads(http_request.content.decode("utf-8"))
        schema_props = body["response_format"]["json_schema"]["schema"]["properties"]
        usage_total = 570
        if "decisions" in schema_props:
            if state.get("relationship_plan") is not None:
                if state["relationship_response_mode"] == "unknown":
                    raise RuntimeError("injected unknown relationship transport outcome")
                plan = state["relationship_plan"]
                user_text = json.dumps(body["messages"])
                batch = next(batch for batch in plan.batches if all(alias in user_text for alias in batch.relationship_aliases))
                decisions = []
                for alias in batch.relationship_aliases:
                    permissions = [item for item in batch.permissions if item.relationship_alias == alias]
                    evidence_aliases = sorted({value for permission in permissions
                        for value in permission.permitted_aliases})
                    verdict = state.get("finalization_verdict", "supported")
                    decision_evidence_aliases = [] if verdict == "insufficient_evidence" else evidence_aliases
                    context = []
                    for dimension in ("task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"):
                        comparable = dimension in state.get("finalization_comparable", {"task", "dataset", "scope"})
                        different = dimension in state.get("finalization_different", set())
                        context_status = "unknown" if verdict == "insufficient_evidence" else (
                            "different" if different else "comparable" if comparable else "unknown")
                        context.append({"dimension": dimension, "status": context_status,
                            "reasoning": ("The fixture does not establish this context dimension." if verdict == "insufficient_evidence" else
                                "The fixture evidence establishes a difference in this dimension." if different else
                                "The persisted premises address the stated proposition scope." if comparable else
                                "The premise records do not establish this context dimension."),
                            "evidence_aliases": evidence_aliases if verdict != "insufficient_evidence" and (comparable or different) else []})
                    decisions.append({"relationship_alias": alias, "verdict": verdict,
                        "justification": "Both supported premises align within the stated scope.",
                        "evidence_aliases": decision_evidence_aliases, "context": context})
                content = json.dumps({"decisions": []}) if state["relationship_response_mode"] == "invalid" else json.dumps({"decisions": decisions})
                return httpx.Response(200, json={"model": "qwen/qwen3.8-27b", "choices": [{"index": 0,
                    "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                    "usage": {"prompt_tokens": 450, "completion_tokens": 120, "total_tokens": 570}})
            plan = state["claim_plan"]
            assert plan is not None
            if state["claim_response_mode"] == "unknown":
                raise RuntimeError("injected unknown claim transport outcome")
            user_text = json.dumps(body["messages"])
            matched_batch = next(
                batch for batch in plan.batches if all(alias in user_text for alias in batch.claim_aliases)
            )
            decisions = []
            for alias, cand, perm in zip(
                matched_batch.claim_aliases, matched_batch.candidates, matched_batch.claim_permissions, strict=True
            ):
                verdict = state["claim_verdicts"].get(cand.candidate_id, "supported")
                ev_alias = next(iter(perm.evidence_aliases))
                decisions.append(
                    {
                        "claim_alias": alias,
                        "verdict": verdict,
                        "justification": f"Synthetic claim {verdict} decision against attributed paper evidence.",
                        "evidence_aliases": [] if verdict == "insufficient_evidence" else [ev_alias],
                    }
                )
            content = json.dumps({"unexpected": []}) if state["claim_response_mode"] == "invalid" else json.dumps({"decisions": decisions})
            usage_total = (matched_batch.accounting.total_token_reservation
                if state.get("claim_full_reservation_usage") else 570)
        else:
            prep = state["preparation"]
            assert prep is not None
            by_paper = {}
            for source in prep.manifest.sources:
                by_paper.setdefault(source.evidence.ownership.paper_id, []).append(source.evidence.evidence_id)
            aliases = {item.evidence_id: item.alias for item in prep.manifest.aliases}
            positions = []
            for aspect_index, aspect in enumerate(prep.request_input.aspect_ids):
                for idx, paper in enumerate(prep.request_input.paper_ids, start=1):
                    if empty_findings or paper in state.get("finalization_empty_papers", ()):
                        positions.append(
                            {
                                "aspect_id": aspect,
                                "paper_ref": f"P{idx}",
                                "status": "no_extracted_findings",
                                "coverage_note": "No extracted findings for synthetic position.",
                                "findings": [],
                            }
                        )
                    else:
                        positions.append(
                            {
                                "aspect_id": aspect,
                                "paper_ref": f"P{idx}",
                                "status": "findings",
                                "coverage_note": f"Synthetic findings for {aspect} {paper}.",
                                "findings": [
                                    {
                                        "finding_ref": f"f-{aspect}-{idx}",
                                        "text": f"Synthetic {aspect} finding for {paper}.",
                                        "evidence_aliases": [aliases[by_paper[paper][min(aspect_index,
                                            len(by_paper[paper]) - 1)]]],
                                        "scientific_conditions": [f"condition-{aspect}-{idx}"],
                                        "relevant_limitations": [f"limitation-{aspect}-{idx}"],
                                    }
                                ],
                            }
                        )
            relationships = []
            if with_relationships and not empty_findings:
                first_aspect = prep.request_input.aspect_ids[0]
                relationships.append(
                    {
                        "relationship_ref": "rel-1",
                        "kind": state.get("finalization_kind", "agreement"),
                        "text": f"Both papers report consistent {first_aspect} observations.",
                        "scientific_scope": f"Scope for {first_aspect}",
                        "material_dimensions": ["task", "dataset"],
                        "target_dimensions": ["dataset"] if state.get("finalization_kind") == "contextual_difference" else [],
                        "premise_refs": [f"f-{first_aspect}-1", f"f-{first_aspect}-2"],
                    }
                )
                if len(prep.request_input.aspect_ids) > 1:
                    second_aspect = prep.request_input.aspect_ids[1]
                    relationships.append(
                        {
                            "relationship_ref": "rel-2",
                            "kind": "contextual_difference",
                            "text": f"Papers differ in experimental conditions for {second_aspect}.",
                            "scientific_scope": f"Scope for {second_aspect}",
                            "material_dimensions": ["experimental_conditions"],
                            "target_dimensions": ["experimental_conditions"],
                            "premise_refs": [f"f-{second_aspect}-1", f"f-{second_aspect}-2"],
                        }
                    )
                if duplicate_relationship:
                    duplicate = dict(relationships[0])
                    duplicate["relationship_ref"] = "rel-1-duplicate-original"
                    relationships.append(duplicate)
            content = json.dumps({"positions": [], "relationships": []}) if malformed_response else json.dumps(
                {"positions": positions, "relationships": relationships}
            )
        return httpx.Response(
            200,
            json={
                "model": "qwen/qwen3.8-27b",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": usage_total, "completion_tokens": 0, "total_tokens": usage_total},
            },
        )

    client = _client(handler, max_retries=0)
    prior_reg = next(iter(old_scheduler._registrations.values()))
    registration = groq_research_registration(
        client,
        profile=prior_reg.capability_profile,
        policy=prior_reg.accounting_policy,
    )

    class UnifiedConsent:
        async def obtain_consent(self, authorization):
            return ConsentConfirmation(
                authorization_identity=authorization.identity,
                receipt_id="test-receipt-" + authorization.identity[:20],
            )

        async def confirm_exact_synthesis(self, plan, authorization):
            return SynthesisConsentGrant(
                plan_identity=plan.plan_identity,
                authorization_identity=authorization.identity,
                receipt_id="test-receipt-" + authorization.identity[:20],
                reserved_tokens=plan.preparation.accounting.total_token_reservation,
            )

        async def confirm_exact_verification(self, plan, authorization):
            return VerificationConsentGrant(
                plan_identity=plan.plan_identity,
                authorization_identity=authorization.identity,
                receipt_id="test-receipt-" + authorization.identity[:20],
                reserved_tokens=plan.total_reserved_tokens,
                total_requests=plan.total_requests,
            )

        async def confirm_exact_relationship_verification(self, plan, authorization):
            state["relationship_consent_calls"] += 1
            if state["relationship_denied"]:
                return None
            from scholarlens.core.relationship_workflow import RelationshipConsentGrant
            return RelationshipConsentGrant(plan_identity=plan.plan_identity,
                authorization_identity=authorization.identity,
                receipt_id="test-receipt-" + authorization.identity[:20],
                reserved_tokens=plan.planned_reservation, total_requests=len(plan.batches))

    consent = UnifiedConsent()
    scheduler = ResearchInferenceScheduler(
        repository=repo,
        consent_provider=consent,
        registrations=(registration,),
        rate_limits={"groq": ProviderRateLimit(window_seconds=60, max_requests=50, max_reserved_tokens=400_000)},
        dispatch_enabled=True,
        clock=lambda: state["time"],
        sleep=lambda _s: asyncio.sleep(0),
    )
    persistence = ResearchPersistence(repo)
    prep = prepare_grounded_synthesis(
        repo,
        search,
        request,
        index_bindings=bindings,
        registration=registration,
        requirements=AssemblyRequirements(),
        limits=_limits(),
        reservation_limit=100_000,
    )
    assert prep.status == "prepared" or allow_nonprepared
    state["preparation"] = prep
    syn_workflow = GroundedSynthesisWorkflow(
        repository=repo,
        scheduler=scheduler,
        consent=consent,
        persistence=persistence,
        monotonic=lambda: state["time"],
    )
    claim_workflow = ClaimVerificationWorkflow(
        repository=repo,
        scheduler=scheduler,
        consent=consent,
        persistence=persistence,
        monotonic=lambda: state["time"],
    )
    plan = (syn_workflow.execution_plan(prep, reservation_limit=100_000, authorization_expires_at=500.0)
            if prep.status == "prepared" else None)

    workflow_contract = None
    reservation_id = None
    if bind_new_workflow:
        workflow_contract = _synthesis_contract(
            "w",
            paper_ids,
            {
                "kind": "new_research_synthesis",
                "paper_ids": list(paper_ids),
                "aspect_ids": list(aspect_ids),
                "topic": topic,
                "input_identity": prep.input_identity,
                "plan_identity": plan.plan_identity,
            },
        )
        create_verified_workflow(persistence, workflow_contract)
        reservation_id = _digest({"workflow": workflow_contract.workflow_id, "role": "grounded_generation"})

        def transform(authorization, exec_plan):
            return reserve_workflow_operation(
                persistence,
                authorization,
                workflow_id=workflow_contract.workflow_id,
                role="grounded_generation",
                reservation_id=reservation_id,
                stages=(
                    WorkflowStageBinding(
                        stage_id="grounded_synthesis",
                        request_identity=exec_plan.preparation.inference_request.request_identity,
                        payload_identity=exec_plan.preparation.payload.payload_identity,
                        accounting_identity=account_payload(
                            request_identity=exec_plan.preparation.inference_request.request_identity,
                            payload=exec_plan.preparation.payload,
                            profile=registration.capability_profile,
                            policy=registration.accounting_policy,
                        ).accounting_identity
                        if False
                        else synthesis_digest(
                            exec_plan.preparation.accounting.model_dump(mode="python")
                        )
                        if False
                        else __import__(
                            "scholarlens.core.accounting", fromlist=["accounting_identity"]
                        ).accounting_identity(exec_plan.preparation.accounting),
                        reserved_tokens=exec_plan.preparation.accounting.total_token_reservation,
                        candidate_ids=(),
                    ),
                ),
            )

        executed = asyncio.run(syn_workflow.execute(plan, authorization_transform=transform))
        if executed.status == "synthesized" and executed.result_id and executed.operation_id:
            persistence.associate_verified_workflow_result(
                workspace_id="w",
                workflow_id=workflow_contract.workflow_id,
                reservation_id=reservation_id,
                result_id=executed.result_id,
                role="grounded_parent",
                operation_id=executed.operation_id,
            )
    elif plan is not None:
        executed = asyncio.run(syn_workflow.execute(plan))
    else:
        executed = None

    return {
        "repo": repo,
        "search": search,
        "bindings": bindings,
        "persistence": persistence,
        "registration": registration,
        "scheduler": scheduler,
        "syn_workflow": syn_workflow,
        "claim_workflow": claim_workflow,
        "prep": prep,
        "plan": plan,
        "executed": executed,
        "workflow_contract": workflow_contract,
        "reservation_id": reservation_id,
        "state": state,
        "calls": calls,
        "consent": consent,
    }


def _reserve_and_execute_claims(env, workflow: VerifiedWorkflowContract, candidates: tuple[VerificationCandidate, ...]):
    claim_plan = plan_verification_batches(
        env["persistence"],
        ResearchScope(workspace_id="w", paper_ids=workflow.paper_ids),
        candidates,
        registration=env["registration"],
        limits=_limits(),
        aggregate_token_budget=200_000,
    )
    env["state"]["claim_plan"] = claim_plan
    res_id = _digest({"workflow": workflow.workflow_id, "role": "claim_verification", "plan": claim_plan.plan_identity})
    candidate_by_batch: dict[int, list[str]] = {}
    for outcome in claim_plan.candidate_outcomes:
        if outcome.status == "batched":
            candidate_by_batch.setdefault(outcome.batch_index, []).append(outcome.candidate.candidate_id)

    from scholarlens.core.accounting import accounting_identity

    def transform(authorization, plan):
        stages = tuple(
            WorkflowStageBinding(
                stage_id=verification_stage_id(batch.batch_index),
                request_identity=batch.request.request_identity,
                payload_identity=batch.payload.payload_identity,
                accounting_identity=accounting_identity(batch.accounting),
                reserved_tokens=batch.accounting.total_token_reservation,
                candidate_ids=tuple(candidate_by_batch.get(batch.batch_index, ())),
            )
            for batch in plan.batches
        )
        return reserve_workflow_operation(
            env["persistence"],
            authorization,
            workflow_id=workflow.workflow_id,
            role="claim_verification",
            reservation_id=res_id,
            stages=stages,
        )

    claim_res = asyncio.run(
        env["claim_workflow"].execute(claim_plan, authorization_expires_at=500.0, authorization_transform=transform)
    )
    for item in claim_res.candidate_results:
        if item.result_id:
            env["persistence"].associate_verified_workflow_result(
                workspace_id="w",
                workflow_id=workflow.workflow_id,
                reservation_id=res_id,
                result_id=item.result_id,
                role="claim_verification",
                operation_id=claim_res.operation_id,
            )
    return claim_plan, claim_res


def _start_existing_synthesis_workflow(env) -> VerifiedWorkflowContract:
    saved = env["executed"]
    assert saved.status == "synthesized" and saved.result_id is not None and saved.candidate is not None
    workflow = _synthesis_contract(
        "w",
        saved.candidate.paper_ids,
        {
            "kind": "existing_research_synthesis",
            "result_id": saved.result_id,
            "candidate_id": saved.candidate.candidate_id,
            "paper_ids": list(saved.candidate.paper_ids),
            "aspect_ids": list(saved.candidate.aspect_ids),
            "topic": saved.candidate.topic,
        },
    )
    create_verified_workflow(env["persistence"], workflow)
    reuse_historical_result(
        env["persistence"],
        workflow,
        result_id=saved.result_id,
        workflow_kind="grounded_synthesis",
        role="grounded_parent",
        reservation_id=_digest({"workflow": workflow.workflow_id, "result": saved.result_id}),
        reopen=lambda ws, rid: open_saved_synthesis(env["persistence"], ws, rid),
    )
    return workflow


def test_synthesis_claim_and_relationship_reservation_compatibility(tmp_path):
    env = _build_synthesis_env(tmp_path)
    workflow = _start_existing_synthesis_workflow(env)
    persistence = env["persistence"]
    candidates = candidates_from_persisted_result(persistence, "w", env["executed"].result_id, "grounded_synthesis")
    proposition = env["executed"].candidate.relationships[0]
    premise_locations = tuple(
        f"aspects.{proposition.aspect_id}.findings_by_id.{finding_id}"
        for finding_id in proposition.premise_finding_ids
    )
    premise_candidates = tuple(item for item in candidates if item.finding_location in premise_locations)
    _reserve_and_execute_claims(env, workflow, premise_candidates)
    claim_by_location = {}
    for row in persistence.workflow_results("w", workflow.workflow_id, role="claim_verification"):
        claim = open_saved_verification_claim(persistence, "w", row["result_id"])
        claim_by_location[claim.candidate.finding_location] = row["result_id"]
    relationship_input = RelationshipCandidateInput(
        premise_result_ids=tuple(claim_by_location[location] for location in premise_locations),
        proposition=RelationshipProposition(kind=proposition.kind, text=proposition.text,
            scientific_scope=proposition.scientific_scope,
            material_dimensions=proposition.material_dimensions,
            target_dimensions=proposition.target_dimensions),
    )
    relationship_plan = plan_relationship_batches(persistence=persistence, workspace_id="w",
        candidates=(relationship_input,), configuration_identity=env["registration"].configuration_identity,
        scheduler=env["scheduler"], limits=_limits(), aggregate_token_budget=200_000,
        paper_ids=workflow.paper_ids)
    relationship_candidate = relationship_plan.outcomes[0].candidate
    assert relationship_candidate is not None
    register_relationship_proposition(persistence, workflow, relationship_candidate)
    from scholarlens.core.accounting import accounting_identity
    from scholarlens.core.relationship_workflow import relationship_stage_id
    relation_batch = relationship_plan.batches[0]
    relation_stage = WorkflowStageBinding(
        stage_id=relationship_stage_id(relation_batch.batch_index),
        request_identity=relation_batch.request.request_identity,
        payload_identity=relation_batch.payload.payload_identity,
        accounting_identity=accounting_identity(relation_batch.accounting),
        reserved_tokens=relation_batch.accounting.total_token_reservation,
        candidate_ids=(relationship_candidate.candidate_id,),
    )
    persistence.reserve_verified_workflow_child(
        workspace_id="w",
        workflow_id=workflow.workflow_id,
        reservation_id="b" * 64,
        role="relationship_verification",
        purpose="relationship_verification:v1:synthetic-descriptor",
        paper_ids=workflow.paper_ids,
        stage_bindings=(relation_stage.model_dump(mode="json"),),
    )
    record = persistence.workflow_record("w", workflow.workflow_id)
    role_states = {r["role"]: r["state"] for r in record["reservations"]}
    assert role_states["claim_verification"] in {"attached", "completed"}
    assert role_states["relationship_verification"] == "reserved"


def test_synthesis_reservation_rejects_incompatible_workflows_roles_versions_and_purposes(tmp_path):
    env = _build_synthesis_env(tmp_path)
    persistence = env["persistence"]
    paper_ids = env["executed"].candidate.paper_ids
    base_binding = (
        {
            "stage_id": "s0",
            "request_identity": "1" * 64,
            "payload_identity": "2" * 64,
            "accounting_identity": "3" * 64,
            "reserved_tokens": 200,
            "candidate_ids": [],
        },
    )

    valid_wf = _synthesis_contract(
        "w",
        paper_ids,
        {
            "kind": "existing_research_synthesis",
            "result_id": env["executed"].result_id,
            "candidate_id": env["executed"].candidate.candidate_id,
            "paper_ids": list(paper_ids),
            "aspect_ids": list(env["executed"].candidate.aspect_ids),
            "topic": env["executed"].candidate.topic,
        },
    )
    create_verified_workflow(persistence, valid_wf)

    with pytest.raises(PersistenceValidationError, match="incompatible with its declared role"):
        persistence.reserve_verified_workflow_child(
            workspace_id="w",
            workflow_id=valid_wf.workflow_id,
            reservation_id="1" * 64,
            role="claim_verification",
            purpose="relationship_verification:v1:wrong-role",
            paper_ids=paper_ids,
            stage_bindings=base_binding,
        )
    with pytest.raises(PersistenceValidationError, match="incompatible with its declared role"):
        persistence.reserve_verified_workflow_child(
            workspace_id="w",
            workflow_id=valid_wf.workflow_id,
            reservation_id="2" * 64,
            role="relationship_verification",
            purpose="claim_verification:v1:wrong-prefix",
            paper_ids=paper_ids,
            stage_bindings=base_binding,
        )
    with pytest.raises(PersistenceValidationError, match="incompatible with its workflow contract"):
        persistence.reserve_verified_workflow_child(
            workspace_id="w",
            workflow_id=valid_wf.workflow_id,
            reservation_id="3" * 64,
            role="grounded_generation",
            purpose="grounded_qa:v1:wrong-workflow",
            paper_ids=paper_ids,
            stage_bindings=base_binding,
        )

    bad_claim_version = _synthesis_contract(
        "w",
        paper_ids,
        {"kind": "existing_research_synthesis", "result_id": "4" * 64, "candidate_id": "5" * 64},
        claim_version="multimodal-claim-verification-v99",
    )
    create_verified_workflow(persistence, bad_claim_version)
    with pytest.raises(PersistenceValidationError, match="incompatible with its workflow contract"):
        persistence.reserve_verified_workflow_child(
            workspace_id="w",
            workflow_id=bad_claim_version.workflow_id,
            reservation_id="4" * 64,
            role="claim_verification",
            purpose="claim_verification:v1:bad-version",
            paper_ids=paper_ids,
            stage_bindings=base_binding,
        )

    bad_rel_version = _synthesis_contract(
        "w",
        paper_ids,
        {"kind": "existing_research_synthesis", "result_id": "4" * 64, "candidate_id": "5" * 64},
        rel_version="multimodal-relationship-plan-v1",
    )
    create_verified_workflow(persistence, bad_rel_version)
    with pytest.raises(PersistenceValidationError, match="incompatible with its workflow contract"):
        persistence.reserve_verified_workflow_child(
            workspace_id="w",
            workflow_id=bad_rel_version.workflow_id,
            reservation_id="5" * 64,
            role="relationship_verification",
            purpose="relationship_verification:v1:bad-version",
            paper_ids=paper_ids,
            stage_bindings=base_binding,
        )


def test_historical_synthesis_scope_and_parent_ownership_validation(tmp_path):
    env = _build_synthesis_env(tmp_path)
    persistence = env["persistence"]
    saved = env["executed"]
    paper_ids = saved.candidate.paper_ids

    qa_wf = VerifiedWorkflowContract.build(
        workflow_type="verified_qa",
        workspace_id="w",
        paper_ids=paper_ids,
        original_input={"question": "q", "task_kind": "cross_paper"},
        contract_versions=(ContractVersionBinding(name="grounded_qa", version="grounded-qa-v2"),),
        token_ceiling=100_000,
        request_ceiling=4,
    )
    create_verified_workflow(persistence, qa_wf)
    with pytest.raises(PersistenceValidationError, match="only be reused by a research synthesis workflow"):
        persistence.bind_historical_workflow_result(
            workspace_id="w",
            workflow_id=qa_wf.workflow_id,
            reservation_id="a" * 64,
            result_id=saved.result_id,
            role="grounded_parent",
            paper_ids=paper_ids,
        )

    syn_wf = _synthesis_contract(
        "w",
        paper_ids,
        {
            "kind": "existing_research_synthesis",
            "result_id": saved.result_id,
            "candidate_id": saved.candidate.candidate_id,
            "paper_ids": list(paper_ids),
            "aspect_ids": list(saved.candidate.aspect_ids),
            "topic": saved.candidate.topic,
        },
    )
    create_verified_workflow(persistence, syn_wf)
    with pytest.raises(PersistenceValidationError, match="cannot reuse analysis group parents"):
        persistence.bind_historical_workflow_result(
            workspace_id="w",
            workflow_id=syn_wf.workflow_id,
            reservation_id="b" * 64,
            result_id=saved.result_id,
            role="analysis_group",
            paper_ids=paper_ids,
        )

    # Reversed paper order must fail closed even though set(paper_ids) matches.
    reversed_wf = _synthesis_contract(
        "w",
        tuple(reversed(paper_ids)),
        {
            "kind": "existing_research_synthesis",
            "result_id": saved.result_id,
            "candidate_id": saved.candidate.candidate_id,
            "paper_ids": list(reversed(paper_ids)),
            "aspect_ids": list(saved.candidate.aspect_ids),
            "topic": saved.candidate.topic,
        },
    )
    create_verified_workflow(persistence, reversed_wf)
    with pytest.raises(PersistenceValidationError, match="paper scope disagrees"):
        persistence.bind_historical_workflow_result(
            workspace_id="w",
            workflow_id=reversed_wf.workflow_id,
            reservation_id="c" * 64,
            result_id=saved.result_id,
            role="grounded_parent",
            paper_ids=tuple(reversed(paper_ids)),
        )

    # Missing candidate paper_ids in synthesis result payload must fail closed (no generic fallback).
    orig_res, orig_prov = persistence.load_result("w", saved.result_id)
    tampered_payload = dict(orig_res.result)
    tampered_candidate = dict(tampered_payload["candidate"])
    del tampered_candidate["paper_ids"]
    tampered_payload["candidate"] = tampered_candidate
    tampered = ResearchResultContract.build(
        workspace_id="w",
        operation_id=orig_res.operation_id,
        stage_id="grounded_synthesis",
        manifest_id=orig_res.manifest_id,
        transport_outcome="succeeded",
        application_validation="valid",
        semantic_verification="unverified",
        result=tampered_payload,
        created_at_utc=datetime(2026, 12, 19, 0, 0, tzinfo=timezone.utc),
    )
    tampered_prov = ResearchResultProvenance.build(
        workspace_id="w",
        result_id=tampered.result_id,
        operation_id=orig_res.operation_id,
        stage_id="grounded_synthesis",
        kind="inference_attempt",
        attempt_id=orig_prov.attempt_id,
    )
    persistence.save_result_bundle(tampered, provenance=tampered_prov)
    with pytest.raises(PersistenceValidationError, match="scope is malformed"):
        persistence.bind_historical_workflow_result(
            workspace_id="w",
            workflow_id=syn_wf.workflow_id,
            reservation_id="d" * 64,
            result_id=tampered.result_id,
            role="grounded_parent",
            paper_ids=paper_ids,
        )

    # Extra paper outside workflow scope must fail with OwnershipError.
    with pytest.raises(OwnershipError):
        persistence.bind_historical_workflow_result(
            workspace_id="w",
            workflow_id=syn_wf.workflow_id,
            reservation_id="e" * 64,
            result_id=saved.result_id,
            role="grounded_parent",
            paper_ids=(paper_ids[0],),
        )


def test_authoritative_synthesis_candidates_preserve_content_and_stable_reopening(tmp_path):
    env = _build_synthesis_env(tmp_path, topic=None, aspect_ids=("limitations", "evaluation_results"))
    saved = env["executed"]
    assert saved.status == "synthesized" and saved.candidate is not None
    # Reopen from a fresh persistence instance with no scheduler/model/index state.
    fresh_persistence = ResearchPersistence(env["repo"])
    cands_1 = candidates_from_persisted_result(fresh_persistence, "w", saved.result_id, "grounded_synthesis")
    cands_2 = candidates_from_persisted_result(fresh_persistence, "w", saved.result_id, "grounded_synthesis")
    assert cands_1 == cands_2
    assert len(cands_1) == 4  # 2 aspects x 2 papers

    expected_positions = [
        (pos.aspect_id, pos.paper_id, fid)
        for pos in saved.candidate.positions
        for fid in pos.finding_ids
    ]
    findings_by_id = {f.finding_id: f for f in saved.candidate.findings}
    assert len(cands_1) == len(expected_positions)
    for cand, (aspect_id, paper_id, fid) in zip(cands_1, expected_positions, strict=True):
        orig = findings_by_id[fid]
        assert cand.workflow == "grounded_synthesis"
        assert cand.workspace_id == "w"
        assert cand.paper_id == paper_id
        assert cand.parent_result_id == saved.result_id
        assert cand.parent_manifest_id == saved.manifest_id
        assert cand.finding_location == f"aspects.{aspect_id}.findings_by_id.{fid}"
        assert cand.original_text == orig.text
        assert cand.scientific_conditions == orig.scientific_conditions
        assert cand.relevant_limitations == orig.relevant_limitations
        assert tuple(c.evidence for c in cand.cited_evidence) == tuple(c.evidence for c in orig.citations)
        assert all(c.origin == "original" for c in cand.cited_evidence)
        assert verify_persisted_candidate(fresh_persistence, cand) == cand


def test_zero_finding_synthesis_parent_handled_without_fabricating_candidates(tmp_path):
    env = _build_synthesis_env(tmp_path, empty_findings=True, with_relationships=False, bind_new_workflow=True)
    persistence = env["persistence"]
    saved = env["executed"]
    assert saved.status == "synthesized" and saved.candidate is not None
    assert saved.candidate.findings == ()

    _manifest, papers, cands = _reopen_parent(persistence, "w", saved.result_id, "grounded_synthesis")
    assert papers == saved.candidate.paper_ids
    assert cands == ()

    parent_ref = VerificationParentRef(result_id=saved.result_id, workflow="grounded_synthesis")
    scope = ResearchScope(workspace_id="w", paper_ids=saved.candidate.paper_ids)
    assembled = assemble_verification_evidence_from_parents(
        persistence, scope, (parent_ref,), limits=_limits()
    )
    assert assembled.status == "no_candidates"
    assert assembled.empty_parent_results == (parent_ref,)

    plan = plan_verification_batches_from_parents(
        persistence,
        scope,
        (parent_ref,),
        registration=env["registration"],
        limits=_limits(),
        aggregate_token_budget=100_000,
    )
    assert plan.status == "no_candidates"
    assert plan.empty_parent_results == (parent_ref,)

    parent_ids, inv_cands, parent_data = _authoritative_inventory(persistence, env["workflow_contract"])
    assert parent_ids == (saved.result_id,)
    assert inv_cands == ()
    assert parent_data[saved.result_id] == saved.candidate

    with pytest.raises(ValueError, match="no verification candidates"):
        candidates_from_persisted_result(persistence, "w", saved.result_id, "grounded_synthesis")


def test_rejects_invalid_synthesis_diagnostic_and_fabricated_candidates(tmp_path):
    env_invalid = _build_synthesis_env(tmp_path / "inv", malformed_response=True)
    assert env_invalid["executed"].status == "invalid_response"
    assert env_invalid["executed"].result_id is not None
    with pytest.raises(PersistenceValidationError, match="application-valid"):
        candidates_from_persisted_result(
            env_invalid["persistence"], "w", env_invalid["executed"].result_id, "grounded_synthesis"
        )

    env = _build_synthesis_env(tmp_path / "valid")
    persistence = env["persistence"]
    saved = env["executed"]
    real = candidates_from_persisted_result(persistence, "w", saved.result_id, "grounded_synthesis")[0]

    fabricated_text = VerificationCandidate.build(
        workspace_id=real.workspace_id,
        paper_id=real.paper_id,
        parent_result_id=real.parent_result_id,
        parent_manifest_id=real.parent_manifest_id,
        workflow="grounded_synthesis",
        finding_location=real.finding_location,
        original_text="Fabricated unsupported assertion.",
        scientific_conditions=real.scientific_conditions,
        relevant_limitations=real.relevant_limitations,
        cited_evidence=real.cited_evidence,
    )
    with pytest.raises(ValueError, match="does not match any authoritative persisted finding"):
        verify_persisted_candidate(persistence, fabricated_text)

    wrong_workflow = VerificationCandidate.build(
        workspace_id=real.workspace_id,
        paper_id=real.paper_id,
        parent_result_id=real.parent_result_id,
        parent_manifest_id=real.parent_manifest_id,
        workflow="grounded_qa",
        finding_location=real.finding_location,
        original_text=real.original_text,
        scientific_conditions=real.scientific_conditions,
        relevant_limitations=real.relevant_limitations,
        cited_evidence=real.cited_evidence,
    )
    with pytest.raises(ValueError):
        verify_persisted_candidate(persistence, wrong_workflow)

    with pytest.raises(Exception):
        candidates_from_persisted_result(persistence, "other-ws", saved.result_id, "grounded_synthesis")


def test_authoritative_inventory_enforces_topic_aspects_scope_and_parent_identities(tmp_path):
    env = _build_synthesis_env(tmp_path, topic=None, aspect_ids=("evaluation_results", "limitations"), bind_new_workflow=True)
    persistence = env["persistence"]
    saved = env["executed"]
    wf = env["workflow_contract"]
    paper_ids = saved.candidate.paper_ids

    parent_ids, inv_cands, parent_data = _authoritative_inventory(persistence, wf)
    assert parent_ids == (saved.result_id,)
    assert len(inv_cands) == 4
    assert parent_data[saved.result_id] == saved.candidate

    # Verify mismatches on existing_research_synthesis via historical_reuse
    def _check_existing_mismatch(overrides: dict, *, match: str):
        bad_existing = {
            "kind": "existing_research_synthesis",
            "result_id": saved.result_id,
            "candidate_id": saved.candidate.candidate_id,
            "paper_ids": list(paper_ids),
            "aspect_ids": list(saved.candidate.aspect_ids),
            "topic": None,
        } | overrides
        bad_wf = _synthesis_contract("w", paper_ids, bad_existing)
        create_verified_workflow(persistence, bad_wf)
        reuse_historical_result(
            persistence,
            bad_wf,
            result_id=saved.result_id,
            workflow_kind="grounded_synthesis",
            role="grounded_parent",
            reservation_id=_digest({"wf": bad_wf.workflow_id, "overrides": overrides}),
            reopen=lambda ws, rid: open_saved_synthesis(persistence, ws, rid),
        )
        with pytest.raises(ValueError, match=match):
            _authoritative_inventory(persistence, bad_wf)

    _check_existing_mismatch({"topic": "injected topic"}, match="incompatible with the workflow input or scope")
    _check_existing_mismatch({"aspect_ids": ["limitations", "evaluation_results"]}, match="incompatible with the workflow input or scope")
    _check_existing_mismatch({"result_id": "b" * 64}, match="differs from the workflow original result identity")
    _check_existing_mismatch({"candidate_id": "a" * 64}, match="disagrees with workflow result or candidate identity")

    # Verify mismatches on new_research_synthesis with genuine new_execution reservation ownership
    base_input = dict(wf.original_input)
    for idx, (overrides, match) in enumerate(
        (
            ({"topic": "injected topic"}, "incompatible with the workflow input or scope"),
            ({"aspect_ids": ["limitations", "evaluation_results"]}, "incompatible with the workflow input or scope"),
            ({"input_identity": "f" * 64}, "disagrees with workflow input or plan identity"),
            ({"plan_identity": "e" * 64}, "disagrees with workflow input or plan identity"),
        )
    ):
        env_m = _build_synthesis_env(
            tmp_path / f"mismatch_{idx}", topic=None, aspect_ids=("evaluation_results", "limitations"), bind_new_workflow=False
        )
        m_pers = env_m["persistence"]
        m_saved = env_m["executed"]
        m_paper_ids = m_saved.candidate.paper_ids
        bad_wf = _synthesis_contract("w", m_paper_ids, dict(base_input, **overrides))
        create_verified_workflow(m_pers, bad_wf)
        m_res_id = _digest({"workflow": bad_wf.workflow_id, "role": "grounded_generation"})
        from scholarlens.core.accounting import accounting_identity

        def _m_transform(authorization, exec_plan, _wf_id=bad_wf.workflow_id, _res_id=m_res_id, _reg=env_m["registration"], _p=m_pers):
            return reserve_workflow_operation(
                _p,
                authorization,
                workflow_id=_wf_id,
                role="grounded_generation",
                reservation_id=_res_id,
                stages=(
                    WorkflowStageBinding(
                        stage_id="grounded_synthesis",
                        request_identity=exec_plan.preparation.inference_request.request_identity,
                        payload_identity=exec_plan.preparation.payload.payload_identity,
                        accounting_identity=accounting_identity(exec_plan.preparation.accounting),
                        reserved_tokens=exec_plan.preparation.accounting.total_token_reservation,
                        candidate_ids=(),
                    ),
                ),
            )

        m_exec = asyncio.run(env_m["syn_workflow"].execute(env_m["plan"], authorization_transform=_m_transform))
        assert m_exec.status == "synthesized"
        m_pers.associate_verified_workflow_result(
            workspace_id="w",
            workflow_id=bad_wf.workflow_id,
            reservation_id=m_res_id,
            result_id=m_exec.result_id,
            role="grounded_parent",
            operation_id=m_exec.operation_id,
        )
        with pytest.raises(ValueError, match=match):
            _authoritative_inventory(m_pers, bad_wf)

    # new_research_synthesis cannot use historical_reuse association
    bad_new_wf = _synthesis_contract("w", paper_ids, base_input | {"input_identity": "1" * 64})
    create_verified_workflow(persistence, bad_new_wf)
    reuse_historical_result(
        persistence,
        bad_new_wf,
        result_id=saved.result_id,
        workflow_kind="grounded_synthesis",
        role="grounded_parent",
        reservation_id=_digest({"wf": bad_new_wf.workflow_id}),
        reopen=lambda ws, rid: open_saved_synthesis(persistence, ws, rid),
    )
    with pytest.raises(ValueError, match="cannot use historical parent association"):
        _authoritative_inventory(persistence, bad_new_wf)


def test_synthesis_prompt_policy_and_identity_isolation_from_qa_and_analysis(tmp_path):
    env = _build_synthesis_env(tmp_path / "syn")
    persistence = env["persistence"]
    syn_cands = candidates_from_persisted_result(persistence, "w", env["executed"].result_id, "grounded_synthesis")
    syn_plan = plan_verification_batches(
        persistence,
        ResearchScope(workspace_id="w", paper_ids=env["executed"].candidate.paper_ids),
        syn_cands[:1],
        registration=env["registration"],
        limits=_limits(),
        aggregate_token_budget=100_000,
    )
    syn_batch = syn_plan.batches[0]
    syn_prompt = "\n".join(
        part.text
        for msg in syn_batch.request.messages
        for part in msg.content
        if part.kind == "prompt_text"
    )
    assert "Verified research synthesis defensive policy (version 1):" in syn_prompt
    assert "attributed paper's permitted evidence" in syn_prompt
    assert "conditions and limitations" in syn_prompt
    assert "Evidence from another paper cannot" in syn_prompt
    assert "agreement, disagreement, contradiction, or consensus" in syn_prompt
    assert "Verified Q&A v2 defensive policy" not in syn_prompt

    # Supplementary prompt also preserves the synthesis policy
    supp_prompt = _build_verification_prompt(
        syn_batch.candidates,
        syn_batch.claim_aliases,
        syn_batch.claim_permissions,
        supplementary_enabled=True,
    )
    assert "Verified research synthesis defensive policy (version 1):" in supp_prompt

    # Q&A v2 prompt isolation check (synthetic grounded_qa candidate with findings_by_id.)
    qa_cand = VerificationCandidate.build(
        workspace_id=syn_cands[0].workspace_id,
        paper_id=syn_cands[0].paper_id,
        parent_result_id=syn_cands[0].parent_result_id,
        parent_manifest_id=syn_cands[0].parent_manifest_id,
        workflow="grounded_qa",
        finding_location="findings_by_id." + ("a" * 64),
        original_text=syn_cands[0].original_text,
        scientific_conditions=syn_cands[0].scientific_conditions,
        relevant_limitations=syn_cands[0].relevant_limitations,
        cited_evidence=syn_cands[0].cited_evidence,
    )
    qa_v2_prompt = _build_verification_prompt(
        (qa_cand,),
        syn_batch.claim_aliases,
        syn_batch.claim_permissions,
        supplementary_enabled=False,
    )
    assert "Verified Q&A v2 defensive policy (version 1):" in qa_v2_prompt
    assert "Verified research synthesis defensive policy" not in qa_v2_prompt
    assert _digest({"version": "multimodal-claim-verification-prompt-v1", "prompt": syn_prompt}) == syn_batch.prompt_identity
    assert _digest({"version": "multimodal-claim-verification-prompt-v1", "prompt": qa_v2_prompt}) != syn_batch.prompt_identity

    # Structured analysis prompt isolation check
    a_repo, _ret, _cl, _con, a_sched, a_wf, a_plan, _calls = _setup_analysis(tmp_path / "ana", findings=True)
    a_exec = asyncio.run(a_wf.execute(a_plan))
    a_sched.release_executor()
    a_pers = ResearchPersistence(a_repo)
    a_cands = candidates_from_persisted_result(a_pers, "w", a_exec.groups[0].result_id, "structured_analysis")[:1]
    a_plan_v = plan_verification_batches(
        a_pers,
        ResearchScope(workspace_id="w", paper_ids=("p1",)),
        a_cands,
        registration=env["registration"],
        limits=_limits(),
        aggregate_token_budget=100_000,
    )
    a_prompt = "\n".join(
        part.text
        for msg in a_plan_v.batches[0].request.messages
        for part in msg.content
        if part.kind == "prompt_text"
    )
    assert "Verified research synthesis defensive policy" not in a_prompt
    assert "Verified Q&A v2 defensive policy" not in a_prompt

    # SupplementaryPlan / SupplementaryOutcome accept grounded_synthesis
    supp_plan = VerificationSupplementaryPlan(
        target_candidate_id=syn_cands[0].candidate_id,
        parent_result_id=syn_cands[0].parent_result_id,
        workflow="grounded_synthesis",
        finding_location=syn_cands[0].finding_location,
        workspace_id="w",
        paper_id=syn_cands[0].paper_id,
        index_binding=env["bindings"][0],
        justification="Need additional context from same paper.",
    )
    assert supp_plan.workflow == "grounded_synthesis"


def test_synthesis_continuation_and_historical_claim_reopening_compatibility(tmp_path):
    env = _build_synthesis_env(tmp_path, bind_new_workflow=True)
    wf = env["workflow_contract"]
    persistence = env["persistence"]
    candidates = candidates_from_persisted_result(persistence, "w", env["executed"].result_id, "grounded_synthesis")
    claim_plan, claim_res = _reserve_and_execute_claims(env, wf, candidates)
    assert claim_res.status == "completed"
    assert len(claim_res.candidate_results) == len(candidates)

    # Reopen saved claims, supported premise contexts, batch, and recover without current registrations/indexes
    env["scheduler"].release_executor()
    fresh_persistence = ResearchPersistence(env["repo"])
    for item in claim_res.candidate_results:
        assert item.result_id is not None
        saved_claim = open_saved_verification_claim(fresh_persistence, "w", item.result_id)
        assert saved_claim.candidate.workflow == "grounded_synthesis"
        supported = open_supported_verification_premise(fresh_persistence, "w", item.result_id)
        assert supported.result_id == item.result_id
        ctx = open_supported_verification_premise_context(fresh_persistence, "w", item.result_id)
        assert ctx.claim.result_id == item.result_id

    for batch in claim_plan.batches:
        saved_batch = open_saved_verification_batch(
            fresh_persistence, "w", claim_res.operation_id, verification_stage_id(batch.batch_index)
        )
        assert len(saved_batch.claims) == len(batch.candidates)

    recovered = asyncio.run(env["claim_workflow"].recover_operation("w", claim_res.operation_id, continue_pending=False))
    assert recovered.status == "completed"
    assert {item.result_id for item in recovered.candidate_results} == {
        item.result_id for item in claim_res.candidate_results
    }


def test_proposition_identity_derivation_and_outcome_validation(tmp_path):
    env = _build_synthesis_env(tmp_path, bind_new_workflow=True)
    wf = env["workflow_contract"]
    persistence = env["persistence"]
    saved = env["executed"]
    candidates = candidates_from_persisted_result(persistence, "w", saved.result_id, "grounded_synthesis")

    # Verify only the first two candidates (first aspect) -> second aspect proposition lacks supported premises
    first_aspect = saved.candidate.aspect_ids[0]
    first_aspect_cands = tuple(c for c in candidates if c.finding_location.startswith(f"aspects.{first_aspect}."))
    assert len(first_aspect_cands) == 2
    _reserve_and_execute_claims(env, wf, first_aspect_cands)

    _parents, inv_cands, parent_data = _authoritative_inventory(persistence, wf)
    valid_prop_ids = _authoritative_proposition_request_ids(persistence, wf, inv_cands, parent_data)
    # Only rel-1 (first_aspect) has both supported premises; rel-2 (second aspect) is NOT fabricated
    assert len(valid_prop_ids) == 1
    expected_req_id = next(iter(valid_prop_ids))

    # Valid pre-dispatch outcome for derived proposition request ID succeeds
    record_candidate_execution_outcome(
        persistence,
        wf,
        expected_req_id,
        "capacity_limited",
        reason="deferred relationship verification capacity limit",
    )

    # Dispatched state on unregistered proposition fails closed
    with pytest.raises(PersistenceValidationError):
        record_candidate_execution_outcome(
            persistence, wf, expected_req_id, "operational_failure", reason="not allowed pre-dispatch"
        )

    # Fabricated unregistered outcome ID fails closed
    with pytest.raises(ValueError, match="outside the authoritative workflow inventory"):
        record_candidate_execution_outcome(
            persistence, wf, "f" * 64, "capacity_limited", reason="fabricated proposition"
        )

    # Verify remaining claims so rel-2 also becomes derivable, then test register_relationship_proposition
    second_aspect_cands = tuple(c for c in candidates if c not in first_aspect_cands)
    _reserve_and_execute_claims(env, wf, second_aspect_cands)
    _parents2, inv_cands2, parent_data2 = _authoritative_inventory(persistence, wf)
    valid_prop_ids2 = _authoritative_proposition_request_ids(persistence, wf, inv_cands2, parent_data2)
    assert len(valid_prop_ids2) == 2

    claim_rows = persistence.workflow_results("w", wf.workflow_id, role="claim_verification")
    claim_by_loc = {}
    for row in claim_rows:
        c = open_saved_verification_claim(persistence, "w", row["result_id"])
        claim_by_loc[c.candidate.finding_location] = row["result_id"]

    rel2 = saved.candidate.relationships[1]
    rel2_premises = tuple(
        claim_by_loc[f"aspects.{rel2.aspect_id}.findings_by_id.{fid}"] for fid in rel2.premise_finding_ids
    )
    rel2_input = RelationshipCandidateInput(
        premise_result_ids=rel2_premises,
        proposition=RelationshipProposition(
            kind=rel2.kind,
            text=rel2.text,
            scientific_scope=rel2.scientific_scope,
            material_dimensions=rel2.material_dimensions,
            target_dimensions=rel2.target_dimensions,
        ),
    )
    rel_plan = plan_relationship_batches(
        persistence=persistence,
        workspace_id="w",
        candidates=(rel2_input,),
        configuration_identity=env["registration"].configuration_identity,
        scheduler=env["scheduler"],
        limits=_limits(),
        aggregate_token_budget=100_000,
        paper_ids=wf.paper_ids,
    )
    built_rel2 = rel_plan.outcomes[0].candidate
    assert built_rel2 is not None
    register_relationship_proposition(persistence, wf, built_rel2)

    # Altered premise order must fail closed
    swapped_input = RelationshipCandidateInput(
        premise_result_ids=tuple(reversed(rel2_premises)),
        proposition=rel2_input.proposition,
    )
    swapped_plan = plan_relationship_batches(
        persistence=persistence,
        workspace_id="w",
        candidates=(swapped_input,),
        configuration_identity=env["registration"].configuration_identity,
        scheduler=env["scheduler"],
        limits=_limits(),
        aggregate_token_budget=100_000,
        paper_ids=wf.paper_ids,
    )
    with pytest.raises(ValueError, match="authoritative synthesis proposition"):
        register_relationship_proposition(persistence, wf, swapped_plan.outcomes[0].candidate)

    # Unrelated proposition must fail closed
    unrelated_input = RelationshipCandidateInput(
        premise_result_ids=rel2_premises,
        proposition=RelationshipProposition(
            kind="agreement",
            text="Fabricated unrelated proposition.",
            scientific_scope="Unrelated scope",
            material_dimensions=("task",),
            target_dimensions=(),
        ),
    )
    unrelated_plan = plan_relationship_batches(
        persistence=persistence,
        workspace_id="w",
        candidates=(unrelated_input,),
        configuration_identity=env["registration"].configuration_identity,
        scheduler=env["scheduler"],
        limits=_limits(),
        aggregate_token_budget=100_000,
        paper_ids=wf.paper_ids,
    )
    with pytest.raises(ValueError, match="authoritative synthesis proposition"):
        register_relationship_proposition(persistence, wf, unrelated_plan.outcomes[0].candidate)


def test_synthesis_finalization_accepts_associated_parent_and_rejects_unknown_revision(tmp_path):
    env = _build_synthesis_env(tmp_path, bind_new_workflow=True)
    wf = env["workflow_contract"]
    persistence = env["persistence"]

    snapshot = build_verified_finalization(persistence, wf)
    result = persist_verified_finalization(persistence, wf, snapshot)
    assert open_finalized_workflow_result(persistence, "w", result.result_id) == snapshot
    with pytest.raises(PersistenceValidationError):
        open_finalized_workflow_result(persistence, "w", "f" * 64)
    assert isinstance(WorkflowParentRef(result_id=env["executed"].result_id, workflow="grounded_synthesis"), WorkflowParentRef)


def _snapshot_workflow_ledger(persistence: ResearchPersistence, workspace_id: str, workflow_id: str) -> dict:
    with persistence.database.connection() as conn:
        wf = dict(
            conn.execute(
                "SELECT state,checkpoint,tokens_reserved,tokens_consumed,requests_reserved,request_attempts,budget_overrun,state_version "
                "FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                (workspace_id, workflow_id),
            ).fetchone()
        )
        reservations = [
            dict(r)
            for r in conn.execute(
                "SELECT reservation_id,role,association_kind,operation_id,purpose,paper_ids_json,stage_bindings_json,reserved_tokens,reserved_requests,state "
                "FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? ORDER BY reservation_id",
                (workspace_id, workflow_id),
            ).fetchall()
        ]
        results = [
            dict(r)
            for r in conn.execute(
                "SELECT role,result_id,association_kind,operation_id,reservation_id "
                "FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? ORDER BY role,result_id",
                (workspace_id, workflow_id),
            ).fetchall()
        ]
        rel_cands = [
            dict(r)
            for r in conn.execute(
                "SELECT candidate_id,candidate_json FROM research_workflow_relationship_candidates "
                "WHERE workspace_id=? AND workflow_id=? ORDER BY candidate_id",
                (workspace_id, workflow_id),
            ).fetchall()
        ]
    return {"wf": wf, "reservations": reservations, "results": results, "rel_cands": rel_cands}


def test_r1_historical_reuse_is_atomic_and_rolls_back_on_validation_or_association_failure(tmp_path):
    import sqlite3

    env = _build_synthesis_env(tmp_path)
    persistence = env["persistence"]
    saved = env["executed"]
    assert saved.status == "synthesized" and saved.result_id is not None and saved.candidate is not None
    paper_ids = saved.candidate.paper_ids

    syn_wf = _synthesis_contract(
        "w",
        paper_ids,
        {
            "kind": "existing_research_synthesis",
            "result_id": saved.result_id,
            "candidate_id": saved.candidate.candidate_id,
            "paper_ids": list(paper_ids),
            "aspect_ids": list(saved.candidate.aspect_ids),
            "topic": saved.candidate.topic,
        },
    )
    create_verified_workflow(persistence, syn_wf)
    baseline = _snapshot_workflow_ledger(persistence, "w", syn_wf.workflow_id)
    assert baseline["reservations"] == []
    assert baseline["results"] == []

    # 1. Malformed synthesis scope rolls back completely (no orphan reservation).
    orig_res, orig_prov = persistence.load_result("w", saved.result_id)
    malformed_payload = dict(orig_res.result)
    malformed_cand = dict(malformed_payload["candidate"])
    del malformed_cand["paper_ids"]
    malformed_payload["candidate"] = malformed_cand
    malformed_res = ResearchResultContract.build(
        workspace_id="w",
        operation_id=orig_res.operation_id,
        stage_id="grounded_synthesis",
        manifest_id=orig_res.manifest_id,
        transport_outcome="succeeded",
        application_validation="valid",
        semantic_verification="unverified",
        result=malformed_payload,
        created_at_utc=datetime(2026, 12, 19, 1, 0, tzinfo=timezone.utc),
    )
    malformed_prov = ResearchResultProvenance.build(
        workspace_id="w",
        result_id=malformed_res.result_id,
        operation_id=orig_res.operation_id,
        stage_id="grounded_synthesis",
        kind="inference_attempt",
        attempt_id=orig_prov.attempt_id,
    )
    persistence.save_result_bundle(malformed_res, provenance=malformed_prov)
    bad_res_id = _digest({"attempt": "malformed"})
    with pytest.raises(PersistenceValidationError, match="scope is malformed"):
        persistence.bind_historical_workflow_result(
            workspace_id="w",
            workflow_id=syn_wf.workflow_id,
            reservation_id=bad_res_id,
            result_id=malformed_res.result_id,
            role="grounded_parent",
            paper_ids=paper_ids,
        )
    assert _snapshot_workflow_ledger(persistence, "w", syn_wf.workflow_id) == baseline

    # 2. Mismatched synthesis scope (reversed paper order) rolls back completely.
    reversed_wf = _synthesis_contract(
        "w",
        tuple(reversed(paper_ids)),
        {
            "kind": "existing_research_synthesis",
            "result_id": saved.result_id,
            "candidate_id": saved.candidate.candidate_id,
            "paper_ids": list(reversed(paper_ids)),
            "aspect_ids": list(saved.candidate.aspect_ids),
            "topic": saved.candidate.topic,
        },
    )
    create_verified_workflow(persistence, reversed_wf)
    rev_baseline = _snapshot_workflow_ledger(persistence, "w", reversed_wf.workflow_id)
    with pytest.raises(PersistenceValidationError, match="paper scope disagrees"):
        persistence.bind_historical_workflow_result(
            workspace_id="w",
            workflow_id=reversed_wf.workflow_id,
            reservation_id=_digest({"attempt": "reversed"}),
            result_id=saved.result_id,
            role="grounded_parent",
            paper_ids=tuple(reversed(paper_ids)),
        )
    assert _snapshot_workflow_ledger(persistence, "w", reversed_wf.workflow_id) == rev_baseline

    # 3. Failure during result association AFTER reservation insert inside the transaction rolls back both.
    with persistence.database.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER r1_fail_assoc_insert "
            "BEFORE INSERT ON research_workflow_results "
            "BEGIN SELECT RAISE(ABORT, 'injected association failure'); END;"
        )
    try:
        shared_res_id = _digest({"attempt": "atomic-valid"})
        with pytest.raises(sqlite3.DatabaseError, match="injected association failure"):
            persistence.bind_historical_workflow_result(
                workspace_id="w",
                workflow_id=syn_wf.workflow_id,
                reservation_id=shared_res_id,
                result_id=saved.result_id,
                role="grounded_parent",
                paper_ids=paper_ids,
            )
    finally:
        with persistence.database.transaction() as conn:
            conn.execute("DROP TRIGGER IF EXISTS r1_fail_assoc_insert")
    assert _snapshot_workflow_ledger(persistence, "w", syn_wf.workflow_id) == baseline

    # 4. Subsequent valid reuse with the exact same reservation_id succeeds without conflict.
    persistence.bind_historical_workflow_result(
        workspace_id="w",
        workflow_id=syn_wf.workflow_id,
        reservation_id=shared_res_id,
        result_id=saved.result_id,
        role="grounded_parent",
        paper_ids=paper_ids,
    )
    after_valid = _snapshot_workflow_ledger(persistence, "w", syn_wf.workflow_id)
    assert len(after_valid["reservations"]) == 1
    assert after_valid["reservations"][0]["reservation_id"] == shared_res_id
    assert after_valid["reservations"][0]["association_kind"] == "historical_reuse"
    assert after_valid["reservations"][0]["state"] == "completed"
    assert len(after_valid["results"]) == 1
    assert after_valid["results"][0]["result_id"] == saved.result_id
    assert after_valid["results"][0]["reservation_id"] == shared_res_id
    # 7. Cumulative token and request accounting remain zero.
    assert (
        after_valid["wf"]["tokens_reserved"],
        after_valid["wf"]["tokens_consumed"],
        after_valid["wf"]["requests_reserved"],
        after_valid["wf"]["request_attempts"],
    ) == (0, 0, 0, 0)

    # 5. Repeated identical valid reuse is idempotent.
    persistence.bind_historical_workflow_result(
        workspace_id="w",
        workflow_id=syn_wf.workflow_id,
        reservation_id=shared_res_id,
        result_id=saved.result_id,
        role="grounded_parent",
        paper_ids=paper_ids,
    )
    assert _snapshot_workflow_ledger(persistence, "w", syn_wf.workflow_id) == after_valid

    # 6. Conflicting reuse attempt (different reservation_id for same result) fails and leaves existing reservation & association intact.
    with pytest.raises(ResearchPersistenceConflict, match="conflicts with durable content"):
        persistence.bind_historical_workflow_result(
            workspace_id="w",
            workflow_id=syn_wf.workflow_id,
            reservation_id=_digest({"attempt": "conflicting-reservation"}),
            result_id=saved.result_id,
            role="grounded_parent",
            paper_ids=paper_ids,
        )
    assert _snapshot_workflow_ledger(persistence, "w", syn_wf.workflow_id) == after_valid


def test_r2_direct_persistence_registration_enforces_authoritative_synthesis_membership(tmp_path):
    from scholarlens.core.verified_workflow import load_verified_workflow

    env = _build_synthesis_env(tmp_path, bind_new_workflow=True)
    wf = env["workflow_contract"]
    persistence = env["persistence"]
    saved = env["executed"]
    assert saved.status == "synthesized" and saved.candidate is not None
    candidates = candidates_from_persisted_result(persistence, "w", saved.result_id, "grounded_synthesis")

    # Verify first aspect claims as supported, second aspect claims with one unsupported premise.
    first_aspect = saved.candidate.aspect_ids[0]
    second_aspect = saved.candidate.aspect_ids[1]
    first_cands = tuple(c for c in candidates if c.finding_location.startswith(f"aspects.{first_aspect}."))
    second_cands = tuple(c for c in candidates if c.finding_location.startswith(f"aspects.{second_aspect}."))
    assert len(first_cands) == 2 and len(second_cands) == 2
    env["state"]["claim_verdicts"][second_cands[1].candidate_id] = "unsupported"

    _reserve_and_execute_claims(env, wf, first_cands)
    _reserve_and_execute_claims(env, wf, second_cands)

    claim_by_loc = {}
    claim_obj_by_rid = {}
    for row in persistence.workflow_results("w", wf.workflow_id, role="claim_verification"):
        c = open_saved_verification_claim(persistence, "w", row["result_id"])
        claim_by_loc[c.candidate.finding_location] = row["result_id"]
        claim_obj_by_rid[row["result_id"]] = c

    rel1 = saved.candidate.relationships[0]
    rel1_premises = tuple(
        claim_by_loc[f"aspects.{rel1.aspect_id}.findings_by_id.{fid}"] for fid in rel1.premise_finding_ids
    )
    rel1_input = RelationshipCandidateInput(
        premise_result_ids=rel1_premises,
        proposition=RelationshipProposition(
            kind=rel1.kind,
            text=rel1.text,
            scientific_scope=rel1.scientific_scope,
            material_dimensions=rel1.material_dimensions,
            target_dimensions=rel1.target_dimensions,
        ),
    )
    rel1_plan = plan_relationship_batches(
        persistence=persistence,
        workspace_id="w",
        candidates=(rel1_input,),
        configuration_identity=env["registration"].configuration_identity,
        scheduler=env["scheduler"],
        limits=_limits(),
        aggregate_token_budget=100_000,
        paper_ids=wf.paper_ids,
    )
    valid_candidate = rel1_plan.outcomes[0].candidate
    assert valid_candidate is not None

    # 1. Direct call to ResearchPersistence.register_workflow_relationship_candidate succeeds for authoritative candidate.
    persistence.register_workflow_relationship_candidate(
        workspace_id="w", workflow_id=wf.workflow_id, candidate=valid_candidate
    )
    after_valid = _snapshot_workflow_ledger(persistence, "w", wf.workflow_id)
    assert len(after_valid["rel_cands"]) == 1
    assert after_valid["rel_cands"][0]["candidate_id"] == valid_candidate.candidate_id

    # 2. Identical direct registration is idempotent.
    persistence.register_workflow_relationship_candidate(
        workspace_id="w", workflow_id=wf.workflow_id, candidate=valid_candidate
    )
    assert _snapshot_workflow_ledger(persistence, "w", wf.workflow_id) == after_valid

    # 8. Application wrapper remains compatible and idempotent on identical valid input.
    register_relationship_proposition(persistence, wf, valid_candidate)
    assert _snapshot_workflow_ledger(persistence, "w", wf.workflow_id) == after_valid

    def _assert_direct_rejected(bad_candidate: RelationshipCandidate, *, match: str | None = None):
        if match is not None:
            with pytest.raises(PersistenceValidationError, match=match):
                persistence.register_workflow_relationship_candidate(
                    workspace_id="w", workflow_id=wf.workflow_id, candidate=bad_candidate
                )
        else:
            with pytest.raises(PersistenceValidationError):
                persistence.register_workflow_relationship_candidate(
                    workspace_id="w", workflow_id=wf.workflow_id, candidate=bad_candidate
                )
        # 7. Durable relationship candidate inventory and workflow state_version are unchanged.
        assert _snapshot_workflow_ledger(persistence, "w", wf.workflow_id) == after_valid

    # 3. Altered proposition text with recomputed internally consistent candidate_id is rejected directly.
    altered_text = RelationshipCandidate.build(
        "w",
        RelationshipProposition(
            kind=rel1.kind,
            text="Fabricated synthesis claim text not in parent.",
            scientific_scope=rel1.scientific_scope,
            material_dimensions=rel1.material_dimensions,
            target_dimensions=rel1.target_dimensions,
        ),
        valid_candidate.premises,
    )
    _assert_direct_rejected(altered_text, match="authoritative synthesis proposition")

    # 4. Altered kind, scientific_scope, and dimensions with recomputed candidate_id are rejected directly.
    for prop_override in (
        {"kind": "superiority"},
        {"scientific_scope": "Altered broader scope"},
        {"material_dimensions": ("task", "metric")},
        {"kind": "contextual_difference", "target_dimensions": ("dataset",)},
    ):
        base_prop = rel1_input.proposition.model_dump(mode="python") | prop_override
        altered_prop_cand = RelationshipCandidate.build(
            "w",
            RelationshipProposition(**base_prop),
            valid_candidate.premises,
        )
        _assert_direct_rejected(altered_prop_cand, match="authoritative synthesis proposition")

    # 5. Altered ordered premise membership (swapped premise order) is rejected directly.
    swapped_cand = RelationshipCandidate.build(
        "w",
        rel1_input.proposition,
        tuple(reversed(valid_candidate.premises)),
    )
    _assert_direct_rejected(swapped_cand, match="authoritative synthesis proposition")

    # 5b. Cross-aspect supported premises (taking P1 from aspect 0 and P2 from aspect 1 where both are supported) rejected.
    second_p1_rid = claim_by_loc[second_cands[0].finding_location]
    second_p1_ctx = open_supported_verification_premise_context(persistence, "w", second_p1_rid)
    second_p1_bindings = {
        b.candidate.evidence_id: b.candidate for b in second_p1_ctx.batch.manifest.candidate_bindings
    }
    from scholarlens.core.claim_verification import _digest as _claim_digest

    cross_aspect_p1 = RelationshipPremise(
        result_id=second_p1_rid,
        candidate_id=second_p1_ctx.claim.candidate.candidate_id,
        decision_id=second_p1_ctx.claim.decision.decision_id,
        paper_id=second_p1_ctx.claim.candidate.paper_id,
        finding=second_p1_ctx.claim.candidate.original_text,
        conditions=second_p1_ctx.claim.candidate.scientific_conditions,
        limitations=second_p1_ctx.claim.candidate.relevant_limitations,
        evidence_basis=second_p1_ctx.claim.decision.evidence_basis,
        original_citation_sufficiency=second_p1_ctx.claim.decision.original_citation_sufficiency,
        parent_batch_identity=second_p1_ctx.batch.batch_identity,
        parent_manifest_id=second_p1_ctx.batch.manifest.manifest_id,
        permission_identity=_claim_digest(second_p1_ctx.permission),
        original_bindings=tuple(
            second_p1_bindings[eid] for eid in second_p1_ctx.permission.cited_evidence_ids
        ),
        supplementary_bindings=tuple(
            second_p1_bindings[eid] for eid in second_p1_ctx.permission.supplementary_evidence_ids
        ),
        caption_bindings=tuple(
            second_p1_bindings[eid] for eid in second_p1_ctx.permission.accepted_caption_ids
        ),
        caption_relationships=second_p1_ctx.permission.caption_relationships,
    )
    cross_aspect_cand = RelationshipCandidate.build(
        "w", rel1_input.proposition, (cross_aspect_p1, valid_candidate.premises[1])
    )
    _assert_direct_rejected(cross_aspect_cand, match="authoritative synthesis proposition")

    # 6. Candidate referencing a real persisted UNSUPPORTED claim result (rel2's second premise) is rejected directly.
    rel2 = saved.candidate.relationships[1]
    rel2_p2_rid = claim_by_loc[f"aspects.{rel2.aspect_id}.findings_by_id.{rel2.premise_finding_ids[1]}"]
    unsupported_claim = claim_obj_by_rid[rel2_p2_rid]
    assert unsupported_claim.decision.verdict == "unsupported"
    rel2_p2_prem = RelationshipPremise(
        result_id=rel2_p2_rid,
        candidate_id=unsupported_claim.candidate.candidate_id,
        decision_id=unsupported_claim.decision.decision_id,
        paper_id=unsupported_claim.candidate.paper_id,
        finding=unsupported_claim.candidate.original_text,
        conditions=unsupported_claim.candidate.scientific_conditions,
        limitations=unsupported_claim.candidate.relevant_limitations,
        evidence_basis=unsupported_claim.decision.evidence_basis,
        original_citation_sufficiency=unsupported_claim.decision.original_citation_sufficiency,
        parent_batch_identity=unsupported_claim.batch_identity,
        parent_manifest_id=unsupported_claim.manifest_id,
        permission_identity="0" * 64,
        original_bindings=(),
        supplementary_bindings=(),
        caption_bindings=(),
        caption_relationships=(),
    )
    rel2_unsupported_cand = RelationshipCandidate.build(
        "w",
        RelationshipProposition(
            kind=rel2.kind,
            text=rel2.text,
            scientific_scope=rel2.scientific_scope,
            material_dimensions=rel2.material_dimensions,
            target_dimensions=rel2.target_dimensions,
        ),
        (cross_aspect_p1, rel2_p2_prem),
    )
    _assert_direct_rejected(rel2_unsupported_cand, match="not a supported premise")
    assert load_verified_workflow(persistence, "w", wf.workflow_id).state_version == after_valid["wf"]["state_version"]


def test_t1_synthesis_policy_binds_request_and_continuation_identities_and_rejects_stale_descriptors(tmp_path):
    import base64

    env = _build_synthesis_env(tmp_path / "syn", bind_new_workflow=True)
    persistence = env["persistence"]
    wf = env["workflow_contract"]
    syn_cands = candidates_from_persisted_result(persistence, "w", env["executed"].result_id, "grounded_synthesis")
    syn_plan, claim_res = _reserve_and_execute_claims(env, wf, syn_cands[:1])
    assert claim_res.status == "completed" and claim_res.operation_id is not None

    syn_batch = syn_plan.batches[0]
    syn_claim_result_id = claim_res.candidate_results[0].result_id
    assert syn_claim_result_id is not None

    # Compare prompt, request, payload, and batch identities against Q&A v2 and structured analysis batches.
    from scholarlens.core.grounded_qa import GroundedQAConsentGrant, GroundedQAWorkflow
    from scholarlens.core.verification_workflow import VerificationContinuationDescriptor

    qa_repo, qa_search, _qa_con, qa_sched, qa_wf, qa_plan, _qa_calls = _qa_system(
        tmp_path / "qa", task_kind="single_paper", paper_count=1, response_version="grounded-qa-v2"
    )
    qa_exec = asyncio.run(qa_wf.execute(qa_plan))
    qa_sched.release_executor()
    qa_pers = ResearchPersistence(qa_repo)
    qa_cands = candidates_from_persisted_result(qa_pers, "w", qa_exec.result_id, "grounded_qa")[:1]
    qa_v_plan = plan_verification_batches(
        qa_pers,
        ResearchScope(workspace_id="w", paper_ids=(qa_cands[0].paper_id,)),
        qa_cands,
        registration=env["registration"],
        limits=_limits(),
        aggregate_token_budget=100_000,
    )
    qa_batch = qa_v_plan.batches[0]

    a_repo, _ret, _cl, _con, a_sched, a_wf, a_plan, _calls = _setup_analysis(tmp_path / "ana", findings=True)
    a_exec = asyncio.run(a_wf.execute(a_plan))
    a_sched.release_executor()
    a_pers = ResearchPersistence(a_repo)
    a_cands = candidates_from_persisted_result(a_pers, "w", a_exec.groups[0].result_id, "structured_analysis")[:1]
    a_v_plan = plan_verification_batches(
        a_pers,
        ResearchScope(workspace_id="w", paper_ids=("p1",)),
        a_cands,
        registration=env["registration"],
        limits=_limits(),
        aggregate_token_budget=100_000,
    )
    a_batch = a_v_plan.batches[0]

    assert len({syn_batch.prompt_identity, qa_batch.prompt_identity, a_batch.prompt_identity}) == 3
    assert len({syn_batch.request.request_identity, qa_batch.request.request_identity, a_batch.request.request_identity}) == 3
    assert len({syn_batch.payload.payload_identity, qa_batch.payload.payload_identity, a_batch.payload.payload_identity}) == 3
    assert len({syn_batch.batch_identity, qa_batch.batch_identity, a_batch.batch_identity}) == 3

    # Verify durable continuation descriptor on the executed synthesis operation binds the exact identities.
    op = persistence.load_operation_contract("w", claim_res.operation_id)
    auth = persistence.load_authorization("w", op.authorization_id)
    token = auth.purpose.split(":", maxsplit=2)[2]
    desc_raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("utf-8")
    descriptor = VerificationContinuationDescriptor.model_validate_json(desc_raw)
    assert descriptor.plan_identity == syn_plan.plan_identity
    assert descriptor.batches[0].prompt_identity == syn_batch.prompt_identity
    assert descriptor.batches[0].request_identity == syn_batch.request.request_identity
    assert descriptor.batches[0].payload_identity == syn_batch.payload.payload_identity
    assert descriptor.batches[0].batch_identity == syn_batch.batch_identity

    # 1) Direct VerificationBatchPlan revalidation rejects a structurally valid synthesis batch
    # whose prompt_identity/request/batch_identity was built with a stale non-synthesis prompt.
    from pydantic import ValidationError
    from scholarlens.core import claim_verification as cv_mod, verification_workflow as vw_mod
    from scholarlens.core.claim_verification import PreparedVerificationBatch
    from scholarlens.core.inference import serialize_manifest_request

    stale_prompt = cv_mod._build_verification_prompt(
        (qa_cands[0],), syn_batch.claim_aliases, syn_batch.claim_permissions, supplementary_enabled=False
    )
    stale_request = serialize_manifest_request(
        syn_batch.manifest,
        selected_aliases=syn_batch.request.selected_aliases,
        prompt=stale_prompt,
        settings=syn_batch.request.settings,
        response_schema=cv_mod.verification_response_schema(syn_batch.claim_aliases),
    )
    stale_payload = env["registration"].prepare_payload(stale_request)
    stale_accounting = env["registration"].verify_request_accounting(
        stale_request,
        stale_payload,
        account_payload(
            request_identity=stale_request.request_identity,
            payload=stale_payload,
            profile=env["registration"].capability_profile,
            policy=env["registration"].accounting_policy,
        ),
    )
    with pytest.raises(ValidationError, match="prompt identity mismatch"):
        PreparedVerificationBatch.build(
            batch_index=syn_batch.batch_index,
            workspace_id=syn_batch.workspace_id,
            paper_ids=syn_batch.paper_ids,
            candidates=syn_batch.candidates,
            claim_aliases=syn_batch.claim_aliases,
            assembly=syn_batch.assembly,
            manifest=syn_batch.manifest,
            claim_permissions=syn_batch.claim_permissions,
            request=stale_request,
            payload=stale_payload,
            accounting=stale_accounting,
            workflow_identity=syn_batch.workflow_identity,
            prompt_identity=cv_mod._digest({"version": cv_mod.VERIFICATION_PROMPT_VERSION, "prompt": stale_prompt}),
            schema_identity=syn_batch.schema_identity,
            configuration_identity=syn_batch.configuration_identity,
            client_configuration_identity=syn_batch.client_configuration_identity,
            capability_profile_identity=syn_batch.capability_profile_identity,
            accounting_policy_identity=syn_batch.accounting_policy_identity,
            provider_id=syn_batch.provider_id,
            model_id=syn_batch.model_id,
        )

    # 2) Durable continuation / historical reopening fails closed when persisted request & descriptor carry
    # a stale non-synthesis prompt (even with structurally valid candidate, authorization, and provider response).
    orig_cv_builder = cv_mod._build_verification_prompt
    orig_vw_builder = vw_mod._build_verification_prompt
    try:
        def _stale_prompt_builder(candidates, claim_aliases, claim_permissions, *, supplementary_enabled=False):
            syn_only = tuple(
                c.model_copy(update={"workflow": "grounded_qa", "finding_location": "findings[0]"})
                for c in candidates
            )
            return orig_cv_builder(
                syn_only, claim_aliases, claim_permissions, supplementary_enabled=supplementary_enabled
            )

        cv_mod._build_verification_prompt = _stale_prompt_builder
        vw_mod._build_verification_prompt = _stale_prompt_builder
        stale_exec_plan = plan_verification_batches(
            persistence,
            ResearchScope(workspace_id="w", paper_ids=wf.paper_ids),
            syn_cands[1:2],
            registration=env["registration"],
            limits=_limits(),
            aggregate_token_budget=100_000,
        )
        env["state"]["claim_plan"] = stale_exec_plan
        stale_res = asyncio.run(env["claim_workflow"].execute(stale_exec_plan, authorization_expires_at=500.0))
        assert stale_res.status == "completed" and stale_res.operation_id is not None
        stale_claim_rid = stale_res.candidate_results[0].result_id
        assert stale_claim_rid is not None
    finally:
        cv_mod._build_verification_prompt = orig_cv_builder
        vw_mod._build_verification_prompt = orig_vw_builder

    with pytest.raises(ValueError, match="persisted stage contracts disagree with reconstructed verification batch"):
        open_saved_verification_claim(persistence, "w", stale_claim_rid)
    with pytest.raises(ValueError, match="persisted stage contracts disagree with reconstructed verification batch"):
        open_saved_verification_batch(persistence, "w", stale_res.operation_id, verification_stage_id(0))
    recovered_stale = asyncio.run(
        env["claim_workflow"].recover_operation("w", stale_res.operation_id, continue_pending=False)
    )
    assert recovered_stale.status != "completed"
    assert recovered_stale.candidate_results[0].result_id is None
