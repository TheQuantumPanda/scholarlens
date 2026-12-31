"""Domain orchestration for verified grounded Q&A over the shared 6C.3a ledger."""
from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import Field

from scholarlens.core.accounting import accounting_identity
from scholarlens.core.claim_verification import (
    VerificationCandidate,
    candidates_from_persisted_result,
    plan_verification_batches,
)
from scholarlens.core.evidence import StrictRecord
from scholarlens.core.grounded_qa import (
    QA_CONTRACT_VERSION,
    QA_STAGE,
    QA_V2_CONTRACT_VERSION,
    GroundedAnswerV2,
    GroundedQAResult,
    GroundedQAWorkflow,
    GroundedQuestionPlan,
    open_saved_answer,
)
from scholarlens.core.relationship_verification import (
    RelationshipCandidate,
    RelationshipCandidateInput,
    RelationshipProposition,
    plan_relationship_batches,
)
from scholarlens.core.relationship_workflow import (
    RelationshipVerificationWorkflow,
    RelationshipWorkflowResult,
    open_saved_relationship_assessment,
    open_supported_relationship_assessment,
    relationship_stage_id,
)
from scholarlens.core.research_evidence import CapacityLimits, ResearchScope
from scholarlens.core.research_scheduler import OperationAuthorization
from scholarlens.core.verification_workflow import (
    ClaimVerificationWorkflow,
    VerificationWorkflowResult,
    open_saved_verification_claim,
    open_supported_verification_premise,
    verification_stage_id,
)
from scholarlens.core.verified_workflow import (
    ContractVersionBinding,
    VerifiedFinalizationSnapshot,
    VerifiedWorkflowContract,
    WorkflowStageBinding,
    _digest,
    _resolve_candidate_execution,
    build_verified_finalization,
    create_verified_workflow,
    load_verified_workflow,
    open_finalized_workflow_result,
    persist_verified_finalization,
    record_candidate_execution_outcome,
    register_relationship_proposition,
    reserve_workflow_operation,
    reuse_historical_result,
)
from scholarlens.storage.research import ResearchPersistence, ResearchResultContract
from scholarlens.storage.repository import NotFoundError

_CHECKPOINT_ORDER = {
    name: index
    for index, name in enumerate(
        (
            "created",
            "grounded_parent_available",
            "claim_verification_prepared",
            "claim_verification_complete",
            "relationship_verification_prepared",
            "relationship_verification_complete",
            "finalization_complete",
        )
    )
}

PremiseCoverageStatus = Literal[
    "supported",
    "unsupported",
    "insufficient_evidence",
    "unverified",
    "capacity_limited",
    "configuration_unavailable",
    "authorization_denied",
    "cancelled",
    "operational_failure",
    "pending_persistence",
    "unknown_remote_outcome",
]

PropositionCoverageStatus = Literal[
    "supported",
    "unsupported",
    "insufficient",
    "withheld",
    "unverified",
    "unsupported_premise",
    "insufficient_premise",
    "unverified_premise",
    "operational_failure",
    "authorization_denied",
    "capacity_limited",
    "configuration_unavailable",
    "cancelled",
    "pending_persistence",
    "unknown_remote_outcome",
]

_logger = logging.getLogger(__name__)

_SCIENTIFIC_BLOCK_PRIORITY = {
    "unsupported_premise": 0,
    "insufficient_premise": 1,
}


class VerifiedQAPreparation(StrictRecord):
    workflow: VerifiedWorkflowContract
    grounded_plan: GroundedQuestionPlan


class RelationshipPropositionCoverage(StrictRecord):
    relationship_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: PropositionCoverageStatus
    premise_finding_ids: tuple[str, ...]
    premise_claim_result_ids: tuple[str | None, ...]
    premise_statuses: tuple[PremiseCoverageStatus, ...] = ()
    relationship_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    canonical_candidate_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    shared_with_relationship_ids: tuple[str, ...] = ()
    reason: str | None = None


class PropositionInputMapping(StrictRecord):
    request_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    canonical_candidate_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    proposition_ids: tuple[str, ...] = Field(min_length=1)
    relationship_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class VerifiedQAExecution(StrictRecord):
    workflow_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    parent_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    grounded: GroundedQAResult
    claims: VerificationWorkflowResult | None = None
    relationships: RelationshipWorkflowResult | None = None
    proposition_coverage: tuple[RelationshipPropositionCoverage, ...] = ()
    proposition_input_mappings: tuple[PropositionInputMapping, ...] = ()
    verification_scope: Literal["available_candidates_only"] = "available_candidates_only"
    requested_operation_coverage: Literal["complete", "partial", "abstained", "unverified"] = "unverified"
    finalized_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    finalization: VerifiedFinalizationSnapshot | None = None


class VerifiedQAWorkflow:
    """Coordinate existing child workflows with ordered consent and ledger reservations."""

    def __init__(
        self,
        *,
        qa: GroundedQAWorkflow,
        claims: ClaimVerificationWorkflow,
        relationships: RelationshipVerificationWorkflow,
        persistence: ResearchPersistence | None = None,
    ):
        self.qa = qa
        self.claims = claims
        self.relationships = relationships
        self.persistence = persistence or qa.persistence
        children = (qa, claims, relationships)
        if any(
            item.repository is not qa.repository
            or item.scheduler is not qa.scheduler
            or item.persistence.database is not self.persistence.database
            for item in children
        ):
            raise ValueError("verified Q&A child workflows must share repository, scheduler, and persistence")

    def prepare_new(
        self,
        search,
        retrieval_request,
        *,
        configuration_identity: str,
        requirements,
        limits: CapacityLimits,
        token_ceiling: int,
        request_ceiling: int,
        authorization_expires_at: float,
        reservation_limit: int | None = None,
    ) -> VerifiedQAPreparation:
        scope = retrieval_request.scope
        workflow = self._contract(
            scope.workspace_id,
            scope.paper_ids,
            {
                "kind": "new_grounded_qa_v2",
                "question": retrieval_request.query_text.strip(),
                "task_kind": retrieval_request.task_kind,
            },
            QA_V2_CONTRACT_VERSION,
            token_ceiling,
            request_ceiling,
        )
        plan = self.qa.prepare(
            search,
            retrieval_request,
            configuration_identity=configuration_identity,
            requirements=requirements,
            limits=limits,
            reservation_limit=min(
                token_ceiling,
                reservation_limit if reservation_limit is not None else token_ceiling,
            ),
            authorization_expires_at=authorization_expires_at,
            response_version=QA_V2_CONTRACT_VERSION,
        )
        try:
            existing = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        except NotFoundError:
            existing = None
        if existing is not None:
            durable = VerifiedWorkflowContract.model_validate_json(json.dumps(existing["workflow_json"]))
            if durable != workflow:
                raise ValueError("existing Q&A workflow identity is bound to a different contract")
            return VerifiedQAPreparation(workflow=durable, grounded_plan=plan)
        create_verified_workflow(self.persistence, workflow)
        return VerifiedQAPreparation(workflow=workflow, grounded_plan=plan)

    def start_existing(
        self,
        workspace_id: str,
        result_id: str,
        *,
        token_ceiling: int,
        request_ceiling: int,
        execution_binding: str | None = None,
    ) -> VerifiedWorkflowContract:
        saved = open_saved_answer(self.persistence, workspace_id, result_id)
        if saved.answer is None:
            raise ValueError("saved grounded answer did not reopen")
        version = saved.answer.contract_version
        workflow = self._contract(
            workspace_id,
            saved.answer.paper_ids,
            {
                "kind": "existing_grounded_qa",
                "result_id": result_id,
                "question": saved.answer.question,
                "task_kind": saved.answer.task_kind,
                **({"execution_binding": execution_binding} if execution_binding is not None else {}),
            },
            version,
            token_ceiling,
            request_ceiling,
        )
        create_verified_workflow(self.persistence, workflow)
        reuse_id = _digest({"workflow": workflow.workflow_id, "result": result_id, "role": "parent"})
        reuse_historical_result(
            self.persistence,
            workflow,
            result_id=result_id,
            workflow_kind="grounded_qa",
            role="grounded_parent",
            reservation_id=reuse_id,
            reopen=lambda ws, rid: open_saved_answer(self.persistence, ws, rid),
        )
        self._advance_checkpoint(workflow, "grounded_parent_available")
        return workflow

    async def execute_new(
        self,
        prepared: VerifiedQAPreparation,
        *,
        continue_verification: bool = True,
        claim_configuration_identity: str | None = None,
        relationship_configuration_identity: str | None = None,
        limits: CapacityLimits | None = None,
        authorization_expires_at: float | None = None,
        max_claim_requests: int | None = None,
        max_relationship_requests: int | None = None,
        finalize: bool = False,
    ) -> VerifiedQAExecution:
        workflow, record = self._validate_workflow(prepared.workflow)
        self._validate_new_plan(workflow, prepared.grounded_plan)
        existing_parents = self.persistence.workflow_results(
            workflow.workspace_id, workflow.workflow_id, role="grounded_parent"
        )
        if existing_parents:
            raise ValueError("verified Q&A workflow already has an associated grounded parent")
        active_gen = [
            item
            for item in record["reservations"]
            if item["role"] == "grounded_generation" and item["state"] != "released"
        ]
        if active_gen:
            raise ValueError("verified Q&A workflow already has a grounded generation operation or reservation")

        bind = self._make_authorization_binder(workflow, "grounded_generation")
        try:
            grounded = await self.qa.execute(prepared.grounded_plan, authorization_transform=bind)
        except BaseException as exc:
            self._release_unattached(workflow, bind.reservation, primary_exception=exc)
            raise
        if not grounded.operation_id:
            self._release_unattached(workflow, bind.reservation)
        if grounded.result_id and grounded.operation_id:
            reservation = self._require_reservation(bind.reservation)
            self.persistence.associate_verified_workflow_result(
                workspace_id=workflow.workspace_id,
                workflow_id=workflow.workflow_id,
                reservation_id=reservation,
                result_id=grounded.result_id,
                role="grounded_parent",
                operation_id=grounded.operation_id,
            )
            self._advance_checkpoint(workflow, "grounded_parent_available")
        if not grounded.result_id or not continue_verification:
            coverage_state = self._requested_coverage(
                grounded=grounded,
                candidates=(),
                claim_results={},
                proposition_coverage=(),
            )
            finalized_result_id = None
            finalization = None
            if finalize and grounded.result_id:
                persisted = self.persist_finalization(workflow)
                finalized_result_id = persisted.result_id
                finalization = VerifiedFinalizationSnapshot.model_validate_json(
                    json.dumps(persisted.result["snapshot"])
                )
            return VerifiedQAExecution(
                workflow_id=workflow.workflow_id,
                parent_result_id=grounded.result_id,
                grounded=grounded,
                requested_operation_coverage=coverage_state,
                finalized_result_id=finalized_result_id,
                finalization=finalization,
            )
        return await self.verify_existing(
            workflow,
            grounded.result_id,
            claim_configuration_identity=claim_configuration_identity,
            relationship_configuration_identity=relationship_configuration_identity,
            limits=limits,
            authorization_expires_at=authorization_expires_at,
            max_claim_requests=max_claim_requests,
            max_relationship_requests=max_relationship_requests,
            grounded_result=grounded,
            finalize=finalize,
        )

    async def verify_existing(
        self,
        workflow: VerifiedWorkflowContract | str,
        result_id: str | None = None,
        *,
        workspace_id: str | None = None,
        claim_configuration_identity: str | None,
        relationship_configuration_identity: str | None,
        limits: CapacityLimits | None,
        authorization_expires_at: float | None,
        max_claim_requests: int | None = None,
        max_relationship_requests: int | None = None,
        grounded_result: GroundedQAResult | None = None,
        finalize: bool = False,
    ) -> VerifiedQAExecution:
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required to reopen a verified Q&A workflow")
            workflow = self._load_contract(workspace_id, workflow)
        workflow, record = self._validate_workflow(workflow)
        result_id, saved = await self._resolve_and_validate_parent(workflow, record, result_id)
        if grounded_result is not None and (
            grounded_result.result_id,
            grounded_result.answer,
            grounded_result.question,
            grounded_result.paper_ids,
            grounded_result.task_kind,
        ) != (saved.result_id, saved.answer, saved.question, saved.paper_ids, saved.task_kind):
            raise ValueError("caller-supplied grounded result disagrees with authoritative persisted parent")
        grounded = grounded_result or saved

        if not saved.answer.findings:
            finalized_result_id = None
            finalization = None
            if finalize:
                persisted = self.persist_finalization(workflow)
                finalized_result_id = persisted.result_id
                finalization = VerifiedFinalizationSnapshot.model_validate_json(
                    json.dumps(persisted.result["snapshot"])
                )
            return VerifiedQAExecution(
                workflow_id=workflow.workflow_id,
                parent_result_id=result_id,
                grounded=grounded,
                requested_operation_coverage=self._requested_coverage(
                    grounded=grounded, candidates=(), claim_results={}, proposition_coverage=()
                ),
                finalized_result_id=finalized_result_id,
                finalization=finalization,
            )

        candidates = candidates_from_persisted_result(
            self.persistence, workflow.workspace_id, result_id, "grounded_qa", qa_workflow=self.qa
        )
        if not candidates:
            finalized_result_id = None
            finalization = None
            if finalize:
                persisted = self.persist_finalization(workflow)
                finalized_result_id = persisted.result_id
                finalization = VerifiedFinalizationSnapshot.model_validate_json(
                    json.dumps(persisted.result["snapshot"])
                )
            return VerifiedQAExecution(
                workflow_id=workflow.workflow_id,
                parent_result_id=result_id,
                grounded=grounded,
                requested_operation_coverage=self._requested_coverage(
                    grounded=grounded, candidates=(), claim_results={}, proposition_coverage=()
                ),
                finalized_result_id=finalized_result_id,
                finalization=finalization,
            )

        claim_results_by_candidate, blocked_claims, recovered_claim_result = await self._reconstruct_claims(
            workflow, record, candidates
        )
        remaining_candidates = tuple(
            c
            for c in candidates
            if c.candidate_id not in claim_results_by_candidate and c.candidate_id not in blocked_claims
        )
        claim_results_by_candidate.update(blocked_claims)

        existing_outcomes = {
            item["candidate_id"]: item
            for item in self.persistence.workflow_candidate_outcomes(workflow.workspace_id, workflow.workflow_id)
        }
        claim_result: VerificationWorkflowResult | None = recovered_claim_result
        if remaining_candidates:
            state = load_verified_workflow(self.persistence, workflow.workspace_id, workflow.workflow_id)
            remaining_tokens = max(
                0, state.budget.token_ceiling - state.budget.tokens_reserved - state.budget.tokens_consumed
            )
            remaining_requests = max(
                0, state.budget.request_ceiling - state.budget.requests_reserved - state.budget.request_attempts
            )
            request_cap = (
                remaining_requests
                if max_claim_requests is None
                else min(remaining_requests, max_claim_requests)
            )
            if not claim_configuration_identity or limits is None:
                for candidate in remaining_candidates:
                    claim_results_by_candidate[candidate.candidate_id] = (
                        None,
                        "configuration_unavailable",
                        None,
                        None,
                        "claim verification configuration or limits unavailable",
                    )
                    self._record_outcome_if_absent(
                        workflow,
                        existing_outcomes,
                        candidate.candidate_id,
                        "authorization_denied_or_unavailable",
                        reason="claim verification configuration or limits unavailable",
                    )
            elif not remaining_tokens or request_cap <= 0:
                for candidate in remaining_candidates:
                    claim_results_by_candidate[candidate.candidate_id] = (
                        None,
                        "capacity_limited",
                        None,
                        None,
                        "claim verification workflow budget exhausted",
                    )
                    self._record_outcome_if_absent(
                        workflow,
                        existing_outcomes,
                        candidate.candidate_id,
                        "capacity_limited",
                        reason="claim verification workflow budget exhausted",
                    )
            else:
                claim_plan = plan_verification_batches(
                    self.persistence,
                    ResearchScope(workspace_id=workflow.workspace_id, paper_ids=workflow.paper_ids),
                    remaining_candidates,
                    registration=self.claims.scheduler.registered_client(claim_configuration_identity),
                    limits=limits,
                    aggregate_token_budget=remaining_tokens,
                    max_requests=request_cap,
                )
                resolved_claim_expires_at = (
                    authorization_expires_at
                    if authorization_expires_at is not None
                    else (self.claims.monotonic() + 3600)
                )
                if not claim_plan.batches or claim_plan.status == "failed":
                    claim_result = await self.claims.execute(
                        claim_plan,
                        authorization_expires_at=resolved_claim_expires_at,
                    )
                else:
                    claim_bind = self._make_authorization_binder(workflow, "claim_verification")
                    try:
                        claim_result = await self.claims.execute(
                            claim_plan,
                            authorization_expires_at=resolved_claim_expires_at,
                            authorization_transform=claim_bind,
                        )
                    except BaseException as exc:
                        self._release_unattached(workflow, claim_bind.reservation, primary_exception=exc)
                        raise
                    if not claim_result.operation_id:
                        self._release_unattached(workflow, claim_bind.reservation)
                    else:
                        self._associate_claim_results(workflow, claim_result, claim_bind.reservation)
                for item in claim_result.candidate_results:
                    claim_results_by_candidate[item.candidate_id] = (
                        item.result_id,
                        item.status,
                        claim_result.operation_id,
                        claim_result.terminal_reason,
                        "; ".join(item.reasons) if item.reasons else None,
                    )
                self._record_claim_execution_outcomes(
                    workflow, remaining_candidates, claim_plan, claim_result, existing_outcomes
                )
                self._advance_checkpoint(workflow, "claim_verification_complete")

        proposition_coverage: list[RelationshipPropositionCoverage] = []
        proposition_mappings: tuple[PropositionInputMapping, ...] = ()
        relationship_result: RelationshipWorkflowResult | None = None
        if isinstance(saved.answer, GroundedAnswerV2) and saved.answer.relationships:
            relationship_result, proposition_coverage, proposition_mappings = await self._verify_propositions(
                workflow,
                saved.answer,
                candidates,
                claim_results_by_candidate,
                relationship_configuration_identity,
                limits,
                authorization_expires_at,
                max_relationship_requests,
            )

        finalized_result_id = None
        finalization = None
        if finalize:
            persisted = self.persist_finalization(workflow)
            finalized_result_id = persisted.result_id
            finalization = VerifiedFinalizationSnapshot.model_validate_json(
                json.dumps(persisted.result["snapshot"])
            )

        return VerifiedQAExecution(
            workflow_id=workflow.workflow_id,
            parent_result_id=result_id,
            grounded=grounded,
            claims=claim_result,
            relationships=relationship_result,
            proposition_coverage=tuple(proposition_coverage),
            proposition_input_mappings=proposition_mappings,
            requested_operation_coverage=self._requested_coverage(
                grounded=grounded,
                candidates=candidates,
                claim_results=claim_results_by_candidate,
                proposition_coverage=proposition_coverage,
            ),
            finalized_result_id=finalized_result_id,
            finalization=finalization,
        )

    def build_finalization(
        self, workflow: VerifiedWorkflowContract | str, *, workspace_id: str | None = None
    ) -> VerifiedFinalizationSnapshot:
        """Authoritatively build the deterministic verified Q&A finalization snapshot without inference."""
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required to build verified Q&A finalization")
            workflow = self._load_contract(workspace_id, workflow)
        workflow, _record = self._validate_workflow(workflow)
        return build_verified_finalization(self.persistence, workflow, qa_workflow=self.qa)

    def persist_finalization(
        self,
        workflow: VerifiedWorkflowContract | str,
        snapshot: VerifiedFinalizationSnapshot | None = None,
        *,
        workspace_id: str | None = None,
    ) -> ResearchResultContract:
        """Persist an authoritative, immutable verified Q&A finalization revision."""
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required to persist verified Q&A finalization")
            workflow = self._load_contract(workspace_id, workflow)
        workflow, _record = self._validate_workflow(workflow)
        return persist_verified_finalization(
            self.persistence, workflow, snapshot, qa_workflow=self.qa
        )

    def open_finalized(self, workspace_id: str, result_id: str) -> VerifiedFinalizationSnapshot:
        """Authoritatively reopen an immutable historical verified Q&A finalization revision."""
        return open_finalized_workflow_result(
            self.persistence, workspace_id, result_id, qa_workflow=self.qa
        )

    def proposition_inventory(
        self, workflow_id: str, workspace_id: str
    ) -> tuple[RelationshipPropositionCoverage, ...]:
        workflow = self._load_contract(workspace_id, workflow_id)
        workflow, record = self._validate_workflow(workflow)
        rows = self.persistence.workflow_results(workflow.workspace_id, workflow_id, role="grounded_parent")
        if len(rows) > 1:
            raise ValueError("verified Q&A workflow has multiple grounded parents")
        if not rows:
            return ()
        parent_row = rows[0]
        saved = open_saved_answer(self.persistence, workflow.workspace_id, parent_row["result_id"])
        self._validate_parent_answer(workflow, saved)
        candidates = candidates_from_persisted_result(
            self.persistence, workspace_id, parent_row["result_id"], "grounded_qa", qa_workflow=self.qa
        )
        candidate_by_id = {candidate.candidate_id: candidate for candidate in candidates}
        candidates_by_finding = {
            candidate.finding_location.removeprefix("findings_by_id."): candidate for candidate in candidates
        }
        saved_claims = {}
        for claim_row in self.persistence.workflow_results(workspace_id, workflow_id, role="claim_verification"):
            claim = open_saved_verification_claim(self.persistence, workspace_id, claim_row["result_id"])
            if claim.candidate.candidate_id not in candidate_by_id or claim.candidate != candidate_by_id[claim.candidate.candidate_id]:
                raise ValueError("persisted claim verification does not match parent candidate inventory")
            if claim.candidate.candidate_id in saved_claims:
                raise ValueError("duplicate persisted claim verification for candidate")
            if claim.decision.verdict == "supported":
                open_supported_verification_premise(self.persistence, workspace_id, claim_row["result_id"])
            saved_claims[claim.candidate.candidate_id] = claim

        explicit_outcomes = {
            item["candidate_id"]: item
            for item in self.persistence.workflow_candidate_outcomes(workspace_id, workflow_id)
        }
        saved_relationships_by_input: dict[str, tuple[object, str]] = {}
        for relation_row in self.persistence.workflow_results(
            workspace_id, workflow_id, role="relationship_verification"
        ):
            assessment = open_saved_relationship_assessment(
                self.persistence, workspace_id, relation_row["result_id"]
            )
            if assessment.assessment.verdict == "supported" and not assessment.assessment.withheld:
                open_supported_relationship_assessment(
                    self.persistence, workspace_id, relation_row["result_id"]
                )
            req = RelationshipCandidateInput(
                premise_result_ids=tuple(p.result_id for p in assessment.candidate.premises),
                proposition=assessment.candidate.proposition,
            )
            saved_relationships_by_input[_digest(req)] = (assessment, relation_row["result_id"])

        registered_by_input: dict[str, RelationshipCandidate] = {}
        for raw in self.persistence.workflow_relationship_candidates(workspace_id, workflow_id):
            candidate = RelationshipCandidate.model_validate_json(json.dumps(raw))
            req = RelationshipCandidateInput(
                premise_result_ids=tuple(p.result_id for p in candidate.premises),
                proposition=candidate.proposition,
            )
            registered_by_input[_digest(req)] = candidate

        if not isinstance(saved.answer, GroundedAnswerV2):
            return ()

        claim_info_by_candidate: dict[str, tuple[str | None, PremiseCoverageStatus]] = {}
        for candidate in candidates:
            cid = candidate.candidate_id
            claim = saved_claims.get(cid)
            if claim is not None:
                claim_info_by_candidate[cid] = (claim.result_id, claim.decision.verdict)
            else:
                evidence = _resolve_candidate_execution(
                    self.persistence, workflow_id, workspace_id, cid, "claim_verification"
                )
                status = self._premise_status_from_evidence(
                    evidence.execution_state, explicit_outcomes.get(cid)
                )
                claim_info_by_candidate[cid] = (None, status)

        propositions_by_input: dict[str, list[object]] = {}
        resolved_propositions = []
        for proposition in saved.answer.relationships:
            premise_candidates = [candidates_by_finding.get(fid) for fid in proposition.premise_finding_ids]
            premise_infos = [
                (None, "unverified") if c is None else claim_info_by_candidate[c.candidate_id]
                for c in premise_candidates
            ]
            premise_result_ids = tuple(item[0] for item in premise_infos)
            premise_statuses = tuple(item[1] for item in premise_infos)
            blocked = self._blocked_proposition_status(premise_statuses)
            if blocked is None and all(rid is not None for rid in premise_result_ids):
                request = RelationshipCandidateInput(
                    premise_result_ids=tuple(rid for rid in premise_result_ids if rid is not None),
                    proposition=RelationshipProposition(
                        kind=proposition.kind,
                        text=proposition.text,
                        scientific_scope=proposition.scientific_scope,
                        material_dimensions=proposition.material_dimensions,
                        target_dimensions=proposition.target_dimensions,
                    ),
                )
                key = _digest(request)
                propositions_by_input.setdefault(key, []).append(proposition)
                resolved_propositions.append((proposition, premise_result_ids, premise_statuses, None, key))
            else:
                resolved_propositions.append(
                    (proposition, premise_result_ids, premise_statuses, blocked or "unverified_premise", None)
                )

        output = []
        for proposition, premise_result_ids, premise_statuses, blocked, key in resolved_propositions:
            if blocked is not None:
                output.append(
                    RelationshipPropositionCoverage(
                        relationship_id=proposition.relationship_id,
                        status=blocked,
                        premise_finding_ids=proposition.premise_finding_ids,
                        premise_claim_result_ids=premise_result_ids,
                        premise_statuses=premise_statuses,
                        reason="one or more exact proposition premises lack an authoritatively supported claim result",
                    )
                )
                continue
            group = propositions_by_input[key]
            shared_ids = tuple(item.relationship_id for item in group if item.relationship_id != proposition.relationship_id)
            matched = registered_by_input.get(key)
            canonical_id = None if matched is None else matched.candidate_id
            saved_entry = saved_relationships_by_input.get(key)
            if saved_entry is not None:
                assessment, rel_result_id = saved_entry
                status = (
                    "withheld"
                    if assessment.assessment.withheld
                    else self._relationship_status(assessment.assessment.verdict)
                )
                output.append(
                    RelationshipPropositionCoverage(
                        relationship_id=proposition.relationship_id,
                        status=status,
                        premise_finding_ids=proposition.premise_finding_ids,
                        premise_claim_result_ids=premise_result_ids,
                        premise_statuses=premise_statuses,
                        relationship_result_id=rel_result_id,
                        canonical_candidate_id=assessment.candidate.candidate_id,
                        shared_with_relationship_ids=shared_ids,
                    )
                )
                continue
            status: PropositionCoverageStatus = "unverified"
            reason = None
            if matched is not None:
                rel_evidence = _resolve_candidate_execution(
                    self.persistence, workflow_id, workspace_id, matched.candidate_id, "relationship_verification"
                )
                status = self._proposition_status_from_execution_state(
                    rel_evidence.execution_state, explicit_outcomes.get(matched.candidate_id)
                )
                reason = rel_evidence.explicit_reason
            output.append(
                RelationshipPropositionCoverage(
                    relationship_id=proposition.relationship_id,
                    status=status,
                    premise_finding_ids=proposition.premise_finding_ids,
                    premise_claim_result_ids=premise_result_ids,
                    premise_statuses=premise_statuses,
                    canonical_candidate_id=canonical_id,
                    shared_with_relationship_ids=shared_ids,
                    reason=reason,
                )
            )
        return tuple(output)

    async def recover_child(
        self,
        workflow: VerifiedWorkflowContract | str,
        *,
        workspace_id: str | None = None,
        operation_id: str,
        role: Literal["grounded_generation", "claim_verification", "relationship_verification"],
        continue_pending: bool = False,
    ):
        """Recover only a child already owned by this workflow; child services enforce exact active authority."""
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required to recover a verified Q&A child operation")
            workflow = self._load_contract(workspace_id, workflow)
        workflow, record = self._validate_workflow(workflow)
        reservation = next(
            (
                item
                for item in record["reservations"]
                if item["operation_id"] == operation_id and item["role"] == role
            ),
            None,
        )
        if reservation is None:
            raise ValueError("operation is not owned by this verified Q&A workflow and role")
        if role == "grounded_generation":
            result = await self.qa.recover_operation(
                workflow.workspace_id, operation_id, continue_pending=continue_pending
            )
            if result.result_id:
                existing_parents = self.persistence.workflow_results(
                    workflow.workspace_id, workflow.workflow_id, role="grounded_parent"
                )
                if existing_parents and {item["result_id"] for item in existing_parents} != {result.result_id}:
                    raise ValueError("verified Q&A workflow is already bound to a different grounded parent")
                saved = open_saved_answer(self.persistence, workflow.workspace_id, result.result_id)
                self._validate_parent_answer(workflow, saved)
                self.persistence.associate_verified_workflow_result(
                    workspace_id=workflow.workspace_id,
                    workflow_id=workflow.workflow_id,
                    reservation_id=reservation["reservation_id"],
                    result_id=result.result_id,
                    role="grounded_parent",
                    operation_id=operation_id,
                )
                self._advance_checkpoint(workflow, "grounded_parent_available")
            return result
        child = self.claims if role == "claim_verification" else self.relationships
        result = await child.recover_operation(
            workflow.workspace_id, operation_id, continue_pending=continue_pending
        )
        for item in result.candidate_results:
            if item.result_id:
                self.persistence.associate_verified_workflow_result(
                    workspace_id=workflow.workspace_id,
                    workflow_id=workflow.workflow_id,
                    reservation_id=reservation["reservation_id"],
                    result_id=item.result_id,
                    role=role,
                    operation_id=operation_id,
                )
        return result

    async def _resolve_and_validate_parent(
        self, workflow: VerifiedWorkflowContract, record: dict, result_id: str | None
    ) -> tuple[str, GroundedQAResult]:
        parents = self.persistence.workflow_results(
            workflow.workspace_id, workflow.workflow_id, role="grounded_parent"
        )
        if len(parents) > 1:
            raise ValueError("verified Q&A workflow has multiple grounded parents")
        original = workflow.original_input
        if not parents and original.get("kind") == "new_grounded_qa_v2":
            attached_gen = [
                item
                for item in record["reservations"]
                if item["role"] == "grounded_generation"
                and item["association_kind"] == "new_execution"
                and item["state"] != "released"
                and item["operation_id"] is not None
            ]
            for gen_res in attached_gen:
                recovered = await self.recover_child(
                    workflow,
                    operation_id=gen_res["operation_id"],
                    role="grounded_generation",
                    continue_pending=False,
                )
                if recovered.result_id:
                    break
            parents = self.persistence.workflow_results(
                workflow.workspace_id, workflow.workflow_id, role="grounded_parent"
            )
            if not parents:
                raise ValueError("new verified Q&A workflow has no grounded parent result")

        if parents:
            parent_row = parents[0]
            if result_id is not None and result_id != parent_row["result_id"]:
                raise ValueError("verified Q&A workflow is already bound to a different grounded parent")
            result_id = parent_row["result_id"]
            self._validate_parent_association(workflow, record, parent_row)
        else:
            if original.get("kind") == "existing_grounded_qa":
                if result_id is None:
                    result_id = original.get("result_id")
                elif result_id != original.get("result_id"):
                    raise ValueError("grounded parent differs from the workflow original input")
            if result_id is None:
                raise ValueError("verified Q&A workflow has no grounded parent result")

        saved = open_saved_answer(self.persistence, workflow.workspace_id, result_id)
        self._validate_parent_answer(workflow, saved)
        if not parents:
            reuse_id = _digest({"workflow": workflow.workflow_id, "result": result_id, "role": "parent"})
            reuse_historical_result(
                self.persistence,
                workflow,
                result_id=result_id,
                workflow_kind="grounded_qa",
                role="grounded_parent",
                reservation_id=reuse_id,
                reopen=lambda ws, rid: open_saved_answer(self.persistence, ws, rid),
            )
            self._advance_checkpoint(workflow, "grounded_parent_available")
        return result_id, saved

    def _validate_parent_association(
        self, workflow: VerifiedWorkflowContract, record: dict, parent_row: dict
    ) -> None:
        reservation = next(
            (item for item in record["reservations"] if item["reservation_id"] == parent_row["reservation_id"]),
            None,
        )
        if (
            reservation is None
            or reservation["role"] != "grounded_generation"
            or reservation["association_kind"] != parent_row["association_kind"]
        ):
            raise ValueError("grounded parent association lacks its exact workflow reservation")
        loaded_result, _prov = self.persistence.load_result(workflow.workspace_id, parent_row["result_id"])
        if parent_row["association_kind"] == "new_execution":
            if (
                parent_row["operation_id"] != loaded_result.operation_id
                or reservation["operation_id"] != loaded_result.operation_id
            ):
                raise ValueError("grounded parent result is not owned by its exact child operation")
        elif parent_row["association_kind"] == "historical_reuse":
            if parent_row["operation_id"] is not None:
                raise ValueError("historical grounded parent association has an incompatible operation binding")
        else:
            raise ValueError("grounded parent association kind is unsupported")

    @staticmethod
    def _validate_parent_answer(workflow: VerifiedWorkflowContract, saved: GroundedQAResult) -> None:
        versions = {item.name: item.version for item in workflow.contract_versions}
        original = workflow.original_input
        if saved.answer is None:
            raise ValueError("grounded answer did not reopen")
        if (
            saved.answer.workspace_id != workflow.workspace_id
            or saved.answer.paper_ids != workflow.paper_ids
            or saved.answer.question != original.get("question")
            or saved.answer.task_kind != original.get("task_kind")
            or saved.answer.contract_version != versions.get("grounded_qa")
        ):
            raise ValueError("grounded parent differs from the workflow question, task, scope, or contract")
        if original.get("kind") == "existing_grounded_qa" and saved.result_id != original.get("result_id"):
            raise ValueError("grounded parent differs from the workflow original input")

    async def _reconstruct_claims(
        self,
        workflow: VerifiedWorkflowContract,
        record: dict,
        candidates: tuple[VerificationCandidate, ...],
    ) -> tuple[
        dict[str, tuple[str | None, str, str | None, str | None, str | None]],
        dict[str, tuple[str | None, str, str | None, str | None, str | None]],
        VerificationWorkflowResult | None,
    ]:
        candidate_by_id = {item.candidate_id: item for item in candidates}
        completed: dict[str, tuple[str | None, str, str | None, str | None, str | None]] = {}
        for row in self.persistence.workflow_results(
            workflow.workspace_id, workflow.workflow_id, role="claim_verification"
        ):
            claim = open_saved_verification_claim(self.persistence, workflow.workspace_id, row["result_id"])
            expected = candidate_by_id.get(claim.candidate.candidate_id)
            if expected is None or claim.candidate != expected:
                raise ValueError("persisted claim verification does not match parent candidate inventory")
            if claim.candidate.candidate_id in completed:
                raise ValueError("duplicate persisted claim verification for candidate")
            completed[claim.candidate.candidate_id] = (
                row["result_id"],
                claim.decision.verdict,
                claim.operation_id,
                None,
                None,
            )

        blocked: dict[str, tuple[str | None, str, str | None, str | None, str | None]] = {}
        last_recovered: VerificationWorkflowResult | None = None
        claim_reservations = [
            item
            for item in record["reservations"]
            if item["role"] == "claim_verification"
            and item["association_kind"] == "new_execution"
            and item["state"] != "released"
        ]
        for res in claim_reservations:
            bindings = json.loads(res["stage_bindings_json"])
            bound_cids = {cid for binding in bindings for cid in binding.get("candidate_ids", ())}
            unresolved_cids = [cid for cid in bound_cids if cid not in completed]
            if not unresolved_cids:
                continue
            if res["operation_id"] is None:
                for cid in unresolved_cids:
                    blocked[cid] = (
                        None,
                        "not_attempted",
                        None,
                        None,
                        "existing pending claim verification reservation exists",
                    )
                continue
            recovered = await self.claims.recover_operation(
                workflow.workspace_id, res["operation_id"], continue_pending=False
            )
            for item in recovered.candidate_results:
                if item.result_id:
                    self.persistence.associate_verified_workflow_result(
                        workspace_id=workflow.workspace_id,
                        workflow_id=workflow.workflow_id,
                        reservation_id=res["reservation_id"],
                        result_id=item.result_id,
                        role="claim_verification",
                        operation_id=res["operation_id"],
                    )
                    last_recovered = recovered
                    if item.candidate_id not in completed:
                        claim = open_saved_verification_claim(
                            self.persistence, workflow.workspace_id, item.result_id
                        )
                        completed[item.candidate_id] = (
                            item.result_id,
                            claim.decision.verdict,
                            claim.operation_id,
                            None,
                            None,
                        )
                elif item.batch_index is not None and item.candidate_id not in completed:
                    op_state = self.claims.scheduler.operation_state(res["operation_id"])
                    if item.status != "not_attempted" or op_state.state in {"authorized", "in_flight"}:
                        blocked[item.candidate_id] = (
                            None,
                            item.status,
                            res["operation_id"],
                            recovered.terminal_reason,
                            "; ".join(item.reasons) if item.reasons else None,
                        )

        for outcome in self.persistence.workflow_candidate_outcomes(workflow.workspace_id, workflow.workflow_id):
            cid = outcome["candidate_id"]
            if cid in completed or cid in blocked or cid not in candidate_by_id:
                continue
            state = outcome["execution_state"]
            if state in {"unknown_remote_outcome", "operational_failure", "cancelled"}:
                blocked[cid] = (
                    None,
                    "outcome_unknown" if state == "unknown_remote_outcome" else (
                        "cancelled" if state == "cancelled" else "execution_failed"
                    ),
                    outcome["operation_id"],
                    "cancelled" if state == "cancelled" else None,
                    outcome["reason"],
                )
        return completed, blocked, last_recovered

    async def _reconstruct_relationships(
        self,
        workflow: VerifiedWorkflowContract,
        record: dict,
    ) -> tuple[
        dict[str, tuple[object, str]],
        dict[str, tuple[str | None, str, str | None, str | None, str | None]],
        RelationshipWorkflowResult | None,
    ]:
        completed_by_input: dict[str, tuple[object, str]] = {}
        for row in self.persistence.workflow_results(
            workflow.workspace_id, workflow.workflow_id, role="relationship_verification"
        ):
            assessment = open_saved_relationship_assessment(
                self.persistence, workflow.workspace_id, row["result_id"]
            )
            if assessment.assessment.verdict == "supported" and not assessment.assessment.withheld:
                open_supported_relationship_assessment(
                    self.persistence, workflow.workspace_id, row["result_id"]
                )
            req = RelationshipCandidateInput(
                premise_result_ids=tuple(p.result_id for p in assessment.candidate.premises),
                proposition=assessment.candidate.proposition,
            )
            completed_by_input[_digest(req)] = (assessment, row["result_id"])

        registered_by_cid: dict[str, RelationshipCandidate] = {}
        input_digest_by_cid: dict[str, str] = {}
        for raw in self.persistence.workflow_relationship_candidates(workflow.workspace_id, workflow.workflow_id):
            cand = RelationshipCandidate.model_validate_json(json.dumps(raw))
            registered_by_cid[cand.candidate_id] = cand
            req = RelationshipCandidateInput(
                premise_result_ids=tuple(p.result_id for p in cand.premises),
                proposition=cand.proposition,
            )
            input_digest_by_cid[cand.candidate_id] = _digest(req)

        blocked_by_input: dict[str, tuple[str | None, str, str | None, str | None, str | None]] = {}
        last_recovered: RelationshipWorkflowResult | None = None
        rel_reservations = [
            item
            for item in record["reservations"]
            if item["role"] == "relationship_verification"
            and item["association_kind"] == "new_execution"
            and item["state"] != "released"
        ]
        for res in rel_reservations:
            bindings = json.loads(res["stage_bindings_json"])
            bound_cids = {cid for binding in bindings for cid in binding.get("candidate_ids", ())}
            unresolved_cids = [
                cid
                for cid in bound_cids
                if input_digest_by_cid.get(cid) not in completed_by_input
            ]
            if not unresolved_cids:
                continue
            if res["operation_id"] is None:
                for cid in unresolved_cids:
                    if key := input_digest_by_cid.get(cid):
                        blocked_by_input[key] = (
                            None,
                            "not_attempted",
                            None,
                            None,
                            "existing pending relationship verification reservation exists",
                        )
                continue
            recovered = await self.relationships.recover_operation(
                workflow.workspace_id, res["operation_id"], continue_pending=False
            )
            for item in recovered.candidate_results:
                key = _digest(item.request)
                if item.result_id:
                    self.persistence.associate_verified_workflow_result(
                        workspace_id=workflow.workspace_id,
                        workflow_id=workflow.workflow_id,
                        reservation_id=res["reservation_id"],
                        result_id=item.result_id,
                        role="relationship_verification",
                        operation_id=res["operation_id"],
                    )
                    last_recovered = recovered
                    if key not in completed_by_input:
                        assessment = open_saved_relationship_assessment(
                            self.persistence, workflow.workspace_id, item.result_id
                        )
                        if assessment.assessment.verdict == "supported" and not assessment.assessment.withheld:
                            open_supported_relationship_assessment(
                                self.persistence, workflow.workspace_id, item.result_id
                            )
                        completed_by_input[key] = (assessment, item.result_id)
                elif item.batch_index is not None and key not in completed_by_input:
                    op_state = self.relationships.scheduler.operation_state(res["operation_id"])
                    if item.status != "not_attempted" or op_state.state in {"authorized", "in_flight"}:
                        blocked_by_input[key] = (
                            None,
                            item.status,
                            res["operation_id"],
                            recovered.terminal_reason,
                            item.reason,
                        )

        for outcome in self.persistence.workflow_candidate_outcomes(workflow.workspace_id, workflow.workflow_id):
            cid = outcome["candidate_id"]
            key = input_digest_by_cid.get(cid)
            if not key or key in completed_by_input or key in blocked_by_input:
                continue
            state = outcome["execution_state"]
            if state in {"unknown_remote_outcome", "operational_failure", "cancelled"}:
                blocked_by_input[key] = (
                    None,
                    "outcome_unknown" if state == "unknown_remote_outcome" else (
                        "cancelled" if state == "cancelled" else "execution_failed"
                    ),
                    outcome["operation_id"],
                    "cancelled" if state == "cancelled" else None,
                    outcome["reason"],
                )
        return completed_by_input, blocked_by_input, last_recovered

    def _contract(self, workspace_id, paper_ids, original_input, qa_version, token_ceiling, request_ceiling):
        versions = tuple(
            ContractVersionBinding(name=name, version=version)
            for name, version in (
                ("grounded_qa", qa_version),
                ("claim_verification", "multimodal-claim-verification-v1"),
                ("relationship_verification", "multimodal-relationship-plan-v2"),
            )
        )
        return VerifiedWorkflowContract.build(
            workflow_type="verified_qa",
            workspace_id=workspace_id,
            paper_ids=tuple(paper_ids),
            original_input=original_input,
            contract_versions=versions,
            token_ceiling=token_ceiling,
            request_ceiling=request_ceiling,
        )

    def _make_authorization_binder(self, workflow: VerifiedWorkflowContract, role: str):
        context: dict[str, str | None] = {"reservation": None}

        def invoke(authorization: OperationAuthorization, prepared_plan):
            stages = self._stage_bindings(authorization, role, prepared_plan)
            existing_ids = {
                item["reservation_id"]
                for item in self.persistence.workflow_record(
                    workflow.workspace_id, workflow.workflow_id
                )["reservations"]
            }
            seq = 0
            while True:
                reservation_id = _digest(
                    {
                        "workflow_id": workflow.workflow_id,
                        "role": role,
                        "authorization": authorization.identity,
                        "attempt": seq,
                    }
                )
                if reservation_id not in existing_ids:
                    break
                seq += 1
            bound = reserve_workflow_operation(
                self.persistence,
                authorization,
                workflow_id=workflow.workflow_id,
                role=role,
                reservation_id=reservation_id,
                stages=stages,
            )
            context["reservation"] = reservation_id
            invoke.reservation = reservation_id
            return bound

        invoke.reservation = None
        return invoke

    @staticmethod
    def _stage_bindings(authorization, role, plan):
        if role == "grounded_generation":
            batch_data = [(QA_STAGE, plan.request, plan.payload, plan.accounting, ())]
        elif role == "claim_verification":
            candidate_by_batch: dict[int, list[str]] = {}
            for outcome in plan.candidate_outcomes:
                if outcome.status == "batched":
                    candidate_by_batch.setdefault(outcome.batch_index, []).append(outcome.candidate.candidate_id)
            batch_data = [
                (
                    verification_stage_id(batch.batch_index),
                    batch.request,
                    batch.payload,
                    batch.accounting,
                    tuple(candidate_by_batch.get(batch.batch_index, ())),
                )
                for batch in plan.batches
            ]
        else:
            batch_data = [
                (
                    relationship_stage_id(batch.batch_index),
                    batch.request,
                    batch.payload,
                    batch.accounting,
                    tuple(item.candidate_id for item in batch.candidates),
                )
                for batch in plan.batches
            ]
        bindings = []
        for stage_id, request, payload, accounting, candidate_ids in batch_data:
            permission = next(item for item in authorization.stages if item.stage == stage_id)
            if (permission.initial_request_identity, permission.initial_payload_identity) != (
                request.request_identity,
                payload.payload_identity,
            ):
                raise ValueError("authorization stage differs from the exact prepared child request")
            bindings.append(
                WorkflowStageBinding(
                    stage_id=stage_id,
                    request_identity=request.request_identity,
                    payload_identity=payload.payload_identity,
                    accounting_identity=accounting_identity(accounting),
                    reserved_tokens=accounting.total_token_reservation,
                    candidate_ids=tuple(candidate_ids),
                )
            )
        return tuple(bindings)

    def _associate_claim_results(self, workflow, result, reservation_id):
        if not result.operation_id:
            return
        reservation = self._require_reservation(reservation_id)
        for item in result.candidate_results:
            if item.result_id:
                self.persistence.associate_verified_workflow_result(
                    workspace_id=workflow.workspace_id,
                    workflow_id=workflow.workflow_id,
                    reservation_id=reservation,
                    result_id=item.result_id,
                    role="claim_verification",
                    operation_id=result.operation_id,
                )

    def _record_outcome_if_absent(
        self,
        workflow: VerifiedWorkflowContract,
        existing_outcomes: dict[str, dict],
        candidate_id: str,
        execution_state: str,
        *,
        operation_id: str | None = None,
        stage_id: str | None = None,
        reason: str | None = None,
    ) -> None:
        if candidate_id in existing_outcomes:
            return
        record_candidate_execution_outcome(
            self.persistence,
            workflow,
            candidate_id,
            execution_state,
            operation_id=operation_id,
            stage_id=stage_id,
            reason=reason,
        )
        existing_outcomes[candidate_id] = {
            "candidate_id": candidate_id,
            "execution_state": execution_state,
            "operation_id": operation_id,
            "stage_id": stage_id,
            "reason": reason,
        }

    def _can_record_dispatched_outcome(
        self,
        workspace_id: str,
        workflow_id: str,
        operation_id: str,
        stage_id: str,
        execution_state: str,
    ) -> bool:
        with self.persistence.database.connection() as connection:
            reservation = connection.execute(
                "SELECT reservation_id,stage_bindings_json FROM research_workflow_reservations "
                "WHERE workspace_id=? AND workflow_id=? AND operation_id=? AND association_kind='new_execution'",
                (workspace_id, workflow_id, operation_id),
            ).fetchone()
            if reservation is None:
                return False
            bindings = json.loads(reservation["stage_bindings_json"])
            if not any(item.get("stage_id") == stage_id for item in bindings):
                return False
            reservation_id = reservation["reservation_id"]
            if execution_state in {"not_attempted", "capacity_limited", "authorization_denied_or_unavailable"}:
                stage = connection.execute(
                    "SELECT state FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                    (workspace_id, operation_id, stage_id),
                ).fetchone()
                attempts = connection.execute(
                    "SELECT 1 FROM research_attempts WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                    (workspace_id, operation_id, stage_id),
                ).fetchone()
                return stage is not None and stage["state"] == "pending" and attempts is None
            if execution_state == "unknown_remote_outcome":
                stage = connection.execute(
                    "SELECT state FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                    (workspace_id, operation_id, stage_id),
                ).fetchone()
                attempt = connection.execute(
                    "SELECT 1 FROM research_workflow_attempts wa "
                    "JOIN research_attempts ra USING(workspace_id,attempt_id) "
                    "WHERE wa.workspace_id=? AND wa.workflow_id=? AND wa.reservation_id=? "
                    "AND wa.stage_id=? AND wa.outcome='outcome_unknown' "
                    "AND ra.operation_id=? AND ra.stage_id=?",
                    (workspace_id, workflow_id, reservation_id, stage_id, operation_id, stage_id),
                ).fetchone()
                return stage is not None and stage["state"] == "outcome_unknown" and attempt is not None
            if execution_state == "cancelled":
                op = connection.execute(
                    "SELECT state FROM research_operation_state WHERE workspace_id=? AND operation_id=?",
                    (workspace_id, operation_id),
                ).fetchone()
                return op is not None and op["state"] in {"cancelled", "revoked"}
            if execution_state == "operational_failure":
                stage = connection.execute(
                    "SELECT state FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                    (workspace_id, operation_id, stage_id),
                ).fetchone()
                attempt = connection.execute(
                    "SELECT 1 FROM research_attempts a JOIN research_attempt_outcomes o USING(workspace_id,attempt_id) "
                    "WHERE a.workspace_id=? AND a.operation_id=? AND a.stage_id=? AND o.outcome IN ('provider_rejected','response_unusable')",
                    (workspace_id, operation_id, stage_id),
                ).fetchone()
                return stage is not None and stage["state"] == "failed" and attempt is not None
        return False

    def _record_claim_execution_outcomes(
        self, workflow, candidates, plan, result, existing_outcomes: dict[str, dict]
    ) -> None:
        by_candidate = {item.candidate_id: item for item in result.candidate_results}
        stage_by_batch = {batch.batch_index: verification_stage_id(batch.batch_index) for batch in plan.batches}
        batch_by_candidate = {
            outcome.candidate.candidate_id: outcome.batch_index
            for outcome in plan.candidate_outcomes
            if outcome.status == "batched"
        }
        for candidate in candidates:
            item = by_candidate.get(candidate.candidate_id)
            if item and item.result_id:
                continue
            has_op = bool(result.operation_id and item and item.batch_index is not None)
            op_id = result.operation_id if has_op else None
            idx = batch_by_candidate.get(candidate.candidate_id)
            stage_id = stage_by_batch.get(idx) if has_op and idx is not None else None
            raw_status = "not_attempted" if item is None else item.status
            state = self._execution_state(
                raw_status,
                operation_id=op_id,
                terminal_reason=result.terminal_reason,
            )
            reason = None if item is None else "; ".join(item.reasons) or None
            if op_id is not None and stage_id is not None:
                if not self._can_record_dispatched_outcome(
                    workflow.workspace_id, workflow.workflow_id, op_id, stage_id, state
                ):
                    continue
            self._record_outcome_if_absent(
                workflow,
                existing_outcomes,
                candidate.candidate_id,
                state,
                operation_id=op_id,
                stage_id=stage_id,
                reason=reason,
            )

    async def _verify_propositions(
        self,
        workflow: VerifiedWorkflowContract,
        answer: GroundedAnswerV2,
        candidates: tuple[VerificationCandidate, ...],
        claim_results: dict[str, tuple[str | None, str, str | None, str | None, str | None]],
        configuration_identity: str | None,
        limits: CapacityLimits | None,
        authorization_expires_at: float | None,
        max_requests: int | None,
    ) -> tuple[
        RelationshipWorkflowResult | None,
        list[RelationshipPropositionCoverage],
        tuple[PropositionInputMapping, ...],
    ]:
        # Authoritatively reopen every supported claim premise before relationship preparation.
        for candidate_id, row in claim_results.items():
            if row[0] is not None and row[1] == "supported":
                reopened = open_supported_verification_premise(self.persistence, workflow.workspace_id, row[0])
                if reopened.candidate.candidate_id != candidate_id or reopened.decision.verdict != "supported":
                    raise ValueError("supported claim premise failed authoritative verification reopening")

        candidate_by_finding = {item.finding_location.removeprefix("findings_by_id."): item for item in candidates}
        propositions_by_input: dict[str, list] = {}
        unique_requests: dict[str, RelationshipCandidateInput] = {}
        ordered_entries = []

        for proposition in answer.relationships:
            premise_candidates = [candidate_by_finding.get(fid) for fid in proposition.premise_finding_ids]
            premise_rows = [
                None if candidate is None else claim_results.get(candidate.candidate_id)
                for candidate in premise_candidates
            ]
            premise_result_ids = tuple(None if row is None else row[0] for row in premise_rows)
            premise_statuses = tuple(self._premise_status(row) for row in premise_rows)
            blocked = self._blocked_proposition_status(premise_statuses)
            if blocked is not None or any(rid is None for rid in premise_result_ids):
                ordered_entries.append((proposition, premise_result_ids, premise_statuses, blocked or "unverified_premise", None))
                continue
            request = RelationshipCandidateInput(
                premise_result_ids=tuple(rid for rid in premise_result_ids if rid is not None),
                proposition=RelationshipProposition(
                    kind=proposition.kind,
                    text=proposition.text,
                    scientific_scope=proposition.scientific_scope,
                    material_dimensions=proposition.material_dimensions,
                    target_dimensions=proposition.target_dimensions,
                ),
            )
            key = _digest(request)
            unique_requests.setdefault(key, request)
            propositions_by_input.setdefault(key, []).append(proposition)
            ordered_entries.append((proposition, premise_result_ids, premise_statuses, None, key))

        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        reused_relationships, blocked_relationships, recovered_rel_result = await self._reconstruct_relationships(
            workflow, record
        )
        remaining_inputs = [
            req
            for key, req in unique_requests.items()
            if key not in reused_relationships and key not in blocked_relationships
        ]

        existing_outcomes = {
            item["candidate_id"]: item
            for item in self.persistence.workflow_candidate_outcomes(workflow.workspace_id, workflow.workflow_id)
        }
        registered_by_key = {}
        for raw in self.persistence.workflow_relationship_candidates(workflow.workspace_id, workflow.workflow_id):
            cand = RelationshipCandidate.model_validate_json(json.dumps(raw))
            req = RelationshipCandidateInput(
                premise_result_ids=tuple(p.result_id for p in cand.premises),
                proposition=cand.proposition,
            )
            registered_by_key[_digest(req)] = cand

        rel_result: RelationshipWorkflowResult | None = recovered_rel_result
        planned_outcome_by_key: dict[str, tuple[str | None, str, str | None, str | None, str | None, str | None]] = {}

        if remaining_inputs:
            state = load_verified_workflow(self.persistence, workflow.workspace_id, workflow.workflow_id)
            remaining_tokens = max(
                0, state.budget.token_ceiling - state.budget.tokens_reserved - state.budget.tokens_consumed
            )
            remaining_requests = max(
                0, state.budget.request_ceiling - state.budget.requests_reserved - state.budget.request_attempts
            )
            request_cap = (
                remaining_requests if max_requests is None else min(remaining_requests, max_requests)
            )
            if not configuration_identity or limits is None:
                cfg_reason = "relationship verification configuration or limits unavailable"
                for req in remaining_inputs:
                    key = _digest(req)
                    self._record_outcome_if_absent(
                        workflow,
                        existing_outcomes,
                        key,
                        "authorization_denied_or_unavailable",
                        reason=cfg_reason,
                    )
                    planned_outcome_by_key[key] = (
                        None,
                        "configuration_unavailable",
                        None,
                        None,
                        None,
                        cfg_reason,
                    )
            elif not remaining_tokens or request_cap <= 0:
                cap_reason = (
                    "relationship verification per-invocation request limit reached"
                    if (
                        remaining_tokens > 0
                        and remaining_requests > 0
                        and max_requests is not None
                        and max_requests <= 0
                    )
                    else "relationship verification workflow budget exhausted"
                )
                for req in remaining_inputs:
                    key = _digest(req)
                    self._record_outcome_if_absent(
                        workflow,
                        existing_outcomes,
                        key,
                        "capacity_limited",
                        reason=cap_reason,
                    )
                    planned_outcome_by_key[key] = (
                        None,
                        "capacity_limited",
                        None,
                        None,
                        None,
                        cap_reason,
                    )
            else:
                plan = plan_relationship_batches(
                    persistence=self.persistence,
                    workspace_id=workflow.workspace_id,
                    candidates=tuple(remaining_inputs),
                    configuration_identity=configuration_identity,
                    scheduler=self.relationships.scheduler,
                    limits=limits,
                    aggregate_token_budget=remaining_tokens,
                    max_requests=request_cap,
                    paper_ids=workflow.paper_ids,
                )
                for outcome in plan.outcomes:
                    if outcome.candidate is not None:
                        register_relationship_proposition(self.persistence, workflow, outcome.candidate)
                        registered_by_key[_digest(outcome.request)] = outcome.candidate
                self._advance_checkpoint(workflow, "relationship_verification_prepared")

                resolved_rel_expires_at = (
                    authorization_expires_at
                    if authorization_expires_at is not None
                    else (self.relationships.monotonic() + 3600)
                )
                if not plan.batches or plan.status == "failed":
                    rel_result = await self.relationships.execute(
                        plan,
                        authorization_expires_at=resolved_rel_expires_at,
                    )
                else:
                    relation_bind = self._make_authorization_binder(workflow, "relationship_verification")
                    try:
                        rel_result = await self.relationships.execute(
                            plan,
                            authorization_expires_at=resolved_rel_expires_at,
                            authorization_transform=relation_bind,
                        )
                    except BaseException as exc:
                        self._release_unattached(workflow, relation_bind.reservation, primary_exception=exc)
                        raise
                    if rel_result.operation_id:
                        reservation = self._require_reservation(relation_bind.reservation)
                        for item in rel_result.candidate_results:
                            if item.result_id:
                                self.persistence.associate_verified_workflow_result(
                                    workspace_id=workflow.workspace_id,
                                    workflow_id=workflow.workflow_id,
                                    reservation_id=reservation,
                                    result_id=item.result_id,
                                    role="relationship_verification",
                                    operation_id=rel_result.operation_id,
                                )
                    else:
                        self._release_unattached(workflow, relation_bind.reservation)

                outcome_by_id = {item.candidate_id: item for item in rel_result.candidate_results}
                for outcome in plan.outcomes:
                    key = _digest(outcome.request)
                    candidate_id = outcome.candidate_id
                    executed = outcome_by_id.get(candidate_id)
                    if outcome.candidate is not None and not (executed and executed.result_id):
                        has_op = bool(
                            rel_result.operation_id and executed and executed.batch_index is not None
                        )
                        op_id = rel_result.operation_id if has_op else None
                        stage_id = relationship_stage_id(executed.batch_index) if has_op else None
                        failed_status = (
                            outcome.status
                            if outcome.status != "prepared"
                            else ("not_attempted" if executed is None else executed.status)
                        )
                        exec_state = self._execution_state(
                            failed_status,
                            operation_id=op_id,
                            terminal_reason=rel_result.terminal_reason,
                        )
                        reason = outcome.reason or (None if executed is None else executed.reason)
                        if op_id is None or (
                            stage_id is not None
                            and self._can_record_dispatched_outcome(
                                workflow.workspace_id, workflow.workflow_id, op_id, stage_id, exec_state
                            )
                        ):
                            self._record_outcome_if_absent(
                                workflow,
                                existing_outcomes,
                                candidate_id,
                                exec_state,
                                operation_id=op_id,
                                stage_id=stage_id,
                                reason=reason,
                            )
                    elif outcome.candidate is None and outcome.status in {
                        "capacity_limited",
                        "budget_limited",
                        "request_limit",
                        "representation_limited",
                        "incompatible_table_policies",
                    }:
                        exec_state = self._execution_state(
                            outcome.status,
                            operation_id=None,
                            terminal_reason=None,
                        )
                        self._record_outcome_if_absent(
                            workflow,
                            existing_outcomes,
                            key,
                            exec_state,
                            reason=outcome.reason,
                        )
                    if outcome.status != "prepared":
                        status = self._planning_failure_status(outcome.status)
                        planned_outcome_by_key[key] = (
                            None,
                            status,
                            None if outcome.candidate is None else outcome.candidate.candidate_id,
                            None,
                            None,
                            outcome.reason,
                        )
                    elif executed is None:
                        planned_outcome_by_key[key] = (
                            None,
                            "unverified",
                            candidate_id,
                            None,
                            None,
                            outcome.reason,
                        )
                    elif executed.result_id:
                        planned_outcome_by_key[key] = (
                            executed.result_id,
                            self._relationship_status(
                                executed.status,
                                operation_id=rel_result.operation_id,
                                terminal_reason=rel_result.terminal_reason,
                            ),
                            candidate_id,
                            rel_result.operation_id,
                            rel_result.terminal_reason,
                            executed.reason,
                        )
                    else:
                        planned_outcome_by_key[key] = (
                            None,
                            self._relationship_status(
                                executed.status,
                                operation_id=rel_result.operation_id,
                                terminal_reason=rel_result.terminal_reason,
                            ),
                            candidate_id,
                            rel_result.operation_id,
                            rel_result.terminal_reason,
                            executed.reason,
                        )
                self._advance_checkpoint(workflow, "relationship_verification_complete")

        coverage: list[RelationshipPropositionCoverage] = []
        mappings_seen: dict[str, PropositionInputMapping] = {}
        for proposition, premise_result_ids, premise_statuses, blocked, key in ordered_entries:
            if blocked is not None:
                coverage.append(
                    RelationshipPropositionCoverage(
                        relationship_id=proposition.relationship_id,
                        status=blocked,
                        premise_finding_ids=proposition.premise_finding_ids,
                        premise_claim_result_ids=premise_result_ids,
                        premise_statuses=premise_statuses,
                        reason="one or more exact proposition premises lack an authoritatively supported claim result",
                    )
                )
                continue
            group = propositions_by_input[key]
            shared_ids = tuple(
                item.relationship_id for item in group if item.relationship_id != proposition.relationship_id
            )
            if key in reused_relationships:
                assessment, rel_result_id = reused_relationships[key]
                cand_id = assessment.candidate.candidate_id
                cov_status = (
                    "withheld"
                    if assessment.assessment.withheld
                    else self._relationship_status(assessment.assessment.verdict)
                )
                reason = assessment.assessment.withholding_reason
            elif key in blocked_relationships:
                _rid, raw_status, op_id, term_reason, reason = blocked_relationships[key]
                rel_result_id = None
                cand_id = registered_by_key[key].candidate_id if key in registered_by_key else None
                cov_status = self._relationship_status(
                    raw_status, operation_id=op_id, terminal_reason=term_reason
                )
            else:
                rel_result_id, cov_status, cand_id, _op, _term, reason = planned_outcome_by_key[key]
                if cand_id is None and key in registered_by_key:
                    cand_id = registered_by_key[key].candidate_id

            if key not in mappings_seen:
                mappings_seen[key] = PropositionInputMapping(
                    request_identity=key,
                    canonical_candidate_id=cand_id,
                    proposition_ids=tuple(item.relationship_id for item in group),
                    relationship_result_id=rel_result_id,
                )
            coverage.append(
                RelationshipPropositionCoverage(
                    relationship_id=proposition.relationship_id,
                    status=cov_status,
                    premise_finding_ids=proposition.premise_finding_ids,
                    premise_claim_result_ids=premise_result_ids,
                    premise_statuses=premise_statuses,
                    relationship_result_id=rel_result_id,
                    canonical_candidate_id=cand_id,
                    shared_with_relationship_ids=shared_ids,
                    reason=reason,
                )
            )
        return rel_result, coverage, tuple(mappings_seen.values())

    @staticmethod
    def _premise_status(row) -> PremiseCoverageStatus:
        if row is None:
            return "unverified"
        result_id, status, operation_id, terminal_reason, _reason = row
        if result_id is not None:
            if status in {"supported", "unsupported", "insufficient_evidence"}:
                return status
        if status in {"capacity_limited", "budget_limited", "request_limit", "representation_limited"}:
            return "capacity_limited"
        if status in {"configuration_unavailable", "incompatible_table_policies"}:
            return "configuration_unavailable"
        if status == "authorization_denied_or_unavailable":
            return "authorization_denied"
        if status == "cancelled":
            return "authorization_denied" if (operation_id is None or terminal_reason == "expired") else "cancelled"
        if status == "awaiting_persistence":
            return "pending_persistence"
        if status in {"outcome_unknown", "unknown_remote_outcome"}:
            return "unknown_remote_outcome"
        if status in {"execution_failed", "invalid_response", "rate_limited", "preparation_failed", "operational_failure"}:
            return "operational_failure"
        return "unverified"

    @staticmethod
    def _premise_status_from_evidence(
        execution_state: str, explicit_row: dict | None
    ) -> PremiseCoverageStatus:
        if execution_state == "capacity_limited":
            return "capacity_limited"
        if execution_state == "authorization_denied_or_unavailable":
            if explicit_row is not None and "configuration" in (explicit_row.get("reason") or "").lower():
                return "configuration_unavailable"
            return "authorization_denied"
        if execution_state == "cancelled":
            return "cancelled"
        if execution_state == "unknown_remote_outcome":
            return "unknown_remote_outcome"
        if execution_state == "operational_failure":
            return "operational_failure"
        return "unverified"

    @staticmethod
    def _blocked_proposition_status(
        premise_statuses: tuple[PremiseCoverageStatus, ...],
    ) -> PropositionCoverageStatus | None:
        blocks: list[PropositionCoverageStatus] = []
        for status in premise_statuses:
            if status == "supported":
                continue
            if status == "unsupported":
                blocks.append("unsupported_premise")
            elif status == "insufficient_evidence":
                blocks.append("insufficient_premise")
            elif status == "unverified":
                blocks.append("unverified_premise")
            else:
                blocks.append(status)
        if not blocks:
            return None
        return min(blocks, key=lambda item: _SCIENTIFIC_BLOCK_PRIORITY.get(item, 10))

    @staticmethod
    def _proposition_status_from_execution_state(
        execution_state: str, explicit_row: dict | None
    ) -> PropositionCoverageStatus:
        if execution_state == "capacity_limited":
            return "capacity_limited"
        if execution_state == "authorization_denied_or_unavailable":
            if explicit_row is not None and "configuration" in (explicit_row.get("reason") or "").lower():
                return "configuration_unavailable"
            return "authorization_denied"
        if execution_state == "cancelled":
            return "cancelled"
        if execution_state == "unknown_remote_outcome":
            return "unknown_remote_outcome"
        if execution_state == "operational_failure":
            return "operational_failure"
        return "unverified"

    @staticmethod
    def _planning_failure_status(status: str) -> PropositionCoverageStatus:
        if status in {"capacity_limited", "budget_limited", "request_limit", "representation_limited"}:
            return "capacity_limited"
        if status == "incompatible_table_policies":
            return "configuration_unavailable"
        return "operational_failure"

    @staticmethod
    def _execution_state(
        status: str, *, operation_id: str | None = None, terminal_reason: str | None = None
    ) -> Literal[
        "not_attempted",
        "capacity_limited",
        "authorization_denied_or_unavailable",
        "cancelled",
        "operational_failure",
        "unknown_remote_outcome",
    ]:
        if status in {"capacity_limited", "budget_limited", "request_limit", "representation_limited"}:
            return "capacity_limited"
        if status in {"configuration_unavailable", "incompatible_table_policies"}:
            return "authorization_denied_or_unavailable"
        if status == "authorization_denied_or_unavailable":
            return "authorization_denied_or_unavailable"
        if status == "cancelled":
            if operation_id is None or terminal_reason == "expired":
                return "authorization_denied_or_unavailable"
            return "cancelled"
        if status in {"outcome_unknown", "unknown_remote_outcome"}:
            return "unknown_remote_outcome"
        if status == "not_attempted":
            return "not_attempted"
        if operation_id is None:
            return "not_attempted"
        return "operational_failure"

    @staticmethod
    def _relationship_status(
        status: str, *, operation_id: str | None = None, terminal_reason: str | None = None
    ) -> PropositionCoverageStatus:
        if status == "cancelled":
            return "authorization_denied" if (operation_id is None or terminal_reason == "expired") else "cancelled"
        return {
            "insufficient_evidence": "insufficient",
            "awaiting_persistence": "pending_persistence",
            "not_attempted": "unverified",
            "outcome_unknown": "unknown_remote_outcome",
            "execution_failed": "operational_failure",
            "rate_limited": "operational_failure",
            "invalid_response": "operational_failure",
            "preparation_failed": "operational_failure",
            "configuration_unavailable": "configuration_unavailable",
            "capacity_limited": "capacity_limited",
            "budget_limited": "capacity_limited",
            "request_limit": "capacity_limited",
            "representation_limited": "capacity_limited",
            "incompatible_table_policies": "configuration_unavailable",
            "withheld": "withheld",
            "supported": "supported",
            "unsupported": "unsupported",
        }.get(status, "operational_failure")

    @staticmethod
    def _requested_coverage(
        *,
        grounded: GroundedQAResult,
        candidates: tuple[VerificationCandidate, ...],
        claim_results: dict[str, tuple[str | None, str, str | None, str | None, str | None]],
        proposition_coverage: list[RelationshipPropositionCoverage] | tuple[RelationshipPropositionCoverage, ...],
    ) -> Literal["complete", "partial", "abstained", "unverified"]:
        if grounded.status == "abstained" or (
            grounded.answer is not None and grounded.answer.completeness == "abstained"
        ):
            if grounded.representation_exclusions or grounded.capacity_exclusions:
                return "partial"
            return "abstained"
        if grounded.status not in {"answered", "partial"} or grounded.answer is None or not grounded.result_id or not candidates:
            return "unverified"
        completed_claims = sum(
            1 for candidate in candidates if (row := claim_results.get(candidate.candidate_id)) and row[0] is not None
        )
        completed_rels = sum(1 for item in proposition_coverage if item.relationship_result_id is not None)
        all_claims_done = completed_claims == len(candidates)
        all_rels_done = completed_rels == len(proposition_coverage)
        answer_complete = (
            grounded.answer.completeness == "complete"
            and not grounded.representation_exclusions
            and not grounded.capacity_exclusions
            and (
                grounded.answer.task_kind != "cross_paper"
                or grounded.answer.covered_paper_ids == grounded.answer.paper_ids
            )
        )
        if answer_complete and all_claims_done and all_rels_done:
            return "complete"
        if completed_claims > 0 or completed_rels > 0:
            return "partial"
        return "unverified"

    @staticmethod
    def _require_reservation(reservation: str | None) -> str:
        if not reservation:
            raise ValueError("child workflow completed without its exact workflow reservation")
        return reservation

    def _release_unattached(
        self,
        workflow: VerifiedWorkflowContract,
        reservation: str | None,
        *,
        primary_exception: BaseException | None = None,
    ) -> None:
        if not reservation:
            return
        if primary_exception is None:
            record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
            row = next(
                (item for item in record["reservations"] if item["reservation_id"] == reservation),
                None,
            )
            if row is None or row["operation_id"] is not None or row["state"] != "reserved":
                return
            self.persistence.release_unattached_workflow_reservation(
                workflow.workspace_id, workflow.workflow_id, reservation
            )
            return
        try:
            record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
            row = next(
                (item for item in record["reservations"] if item["reservation_id"] == reservation),
                None,
            )
            if row is None or row["operation_id"] is not None or row["state"] != "reserved":
                return
            self.persistence.release_unattached_workflow_reservation(
                workflow.workspace_id, workflow.workflow_id, reservation
            )
        except Exception as cleanup_exc:
            _logger.warning(
                "Failed to release unattached workflow reservation %s for workflow %s during unwinding",
                reservation,
                workflow.workflow_id,
                exc_info=cleanup_exc,
            )
            primary_exception.add_note(
                f"Failed to release unattached reservation {reservation}: "
                f"{type(cleanup_exc).__name__}: {cleanup_exc}"
            )

    def _advance_checkpoint(self, workflow: VerifiedWorkflowContract, checkpoint: str) -> None:
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        if _CHECKPOINT_ORDER[checkpoint] > _CHECKPOINT_ORDER[record["checkpoint"]]:
            self.persistence.advance_verified_workflow_checkpoint(
                workflow.workspace_id, workflow.workflow_id, checkpoint=checkpoint
            )

    def _validate_workflow(self, workflow: VerifiedWorkflowContract) -> tuple[VerifiedWorkflowContract, dict]:
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        durable = VerifiedWorkflowContract.model_validate_json(json.dumps(record["workflow_json"]))
        if durable != workflow or durable.workflow_type != "verified_qa":
            raise ValueError("verified Q&A workflow differs from its authoritative durable contract")
        if not isinstance(durable.original_input, dict):
            raise ValueError("verified Q&A workflow lacks structured original input")
        if not isinstance(durable.original_input.get("question"), str) or durable.original_input.get("task_kind") not in {
            "general_qa",
            "single_paper",
            "cross_paper",
        }:
            raise ValueError("verified Q&A workflow original input must bind question and task kind")
        versions = {item.name: item.version for item in durable.contract_versions}
        if (
            versions.get("grounded_qa") not in {QA_CONTRACT_VERSION, QA_V2_CONTRACT_VERSION}
            or versions.get("claim_verification") != "multimodal-claim-verification-v1"
            or versions.get("relationship_verification") != "multimodal-relationship-plan-v2"
        ):
            raise ValueError("verified Q&A workflow contract versions are incompatible")
        if durable.original_input.get("kind") == "new_grounded_qa_v2" and versions.get("grounded_qa") != QA_V2_CONTRACT_VERSION:
            raise ValueError("new verified Q&A workflow requires grounded-qa-v2 contract version")
        if durable.original_input.get("kind") == "existing_grounded_qa":
            rid = durable.original_input.get("result_id")
            if not isinstance(rid, str) or len(rid) != 64:
                raise ValueError("existing verified Q&A workflow must bind its exact parent result ID")
        return durable, record

    @staticmethod
    def _validate_new_plan(workflow: VerifiedWorkflowContract, plan: GroundedQuestionPlan) -> None:
        original = workflow.original_input
        if (
            original.get("kind") != "new_grounded_qa_v2"
            or plan.workspace_id != workflow.workspace_id
            or plan.paper_ids != workflow.paper_ids
            or plan.question != original.get("question")
            or plan.task_kind != original.get("task_kind")
            or plan.response_version != QA_V2_CONTRACT_VERSION
        ):
            raise ValueError("prepared grounded request differs from its verified Q&A workflow identity")

    def _load_contract(self, workspace_id: str, workflow_id: str) -> VerifiedWorkflowContract:
        record = self.persistence.workflow_record(workspace_id, workflow_id)
        return VerifiedWorkflowContract.model_validate_json(json.dumps(record["workflow_json"]))
