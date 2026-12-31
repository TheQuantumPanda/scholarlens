"""Durable coordination for grounded synthesis, claim, and relationship verification.

Finalization entrypoints delegate to the shared immutable revision infrastructure.
"""
from __future__ import annotations

import hashlib
import json
import logging
import base64
from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import Field

from scholarlens.core.accounting import accounting_identity
from scholarlens.core.claim_verification import (
    VerificationCandidate, VerificationSupplementaryPlan, candidates_from_persisted_result,
    plan_verification_batches,
)
from scholarlens.core.evidence import StrictRecord
from scholarlens.core.grounded_synthesis import (
    GroundedSynthesisExecutionPlan, GroundedSynthesisPreparation, GroundedSynthesisResult, GroundedSynthesisWorkflow,
    SynthesisRequest, open_saved_synthesis, prepare_grounded_synthesis,
)
from scholarlens.core.relationship_verification import (
    RelationshipCandidate,
    RelationshipCandidateInput,
    RelationshipProposition,
    plan_relationship_batches,
    _open_relationship_candidate,
)
from scholarlens.core.relationship_workflow import (
    RelationshipVerificationWorkflow,
    RelationshipWorkflowResult,
    relationship_stage_id,
)
from scholarlens.core.verified_workflow import register_relationship_proposition
from scholarlens.core.verification_workflow import open_supported_verification_premise_context
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, ResearchScope
from scholarlens.core.research_scheduler import OperationAuthorization
from scholarlens.core.grounded_synthesis import SynthesisRelationship
from scholarlens.core.verification_workflow import ClaimVerificationWorkflow, VerificationWorkflowResult, open_saved_verification_claim, verification_stage_id
from scholarlens.core.verified_workflow import (
    ContractVersionBinding, VerifiedWorkflowContract, VerifiedFinalizationSnapshot, WorkflowStageBinding,
    _resolve_candidate_execution,
    create_verified_workflow, load_verified_workflow, record_candidate_execution_outcome,
    reserve_workflow_operation, reuse_historical_result,
)
from scholarlens.storage.research import ResearchPersistence, ResearchResultContract
from scholarlens.storage.repository import NotFoundError

logger = logging.getLogger(__name__)


def _digest(value: object) -> str:
    def norm(v):
        if hasattr(v, "model_dump"):
            return norm(v.model_dump(mode="python"))
        if isinstance(v, dict):
            return {str(k): norm(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return [norm(x) for x in v]
        if isinstance(v, bytes):
            return {"$bytes_base64": base64.b64encode(v).decode("ascii")}
        if isinstance(v, Enum):
            return norm(v.value)
        if isinstance(v, (datetime, date)):
            return v.isoformat()
        return v
    return hashlib.sha256(json.dumps(norm(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class VerifiedSynthesisPreparation(StrictRecord):
    workflow: VerifiedWorkflowContract
    preparation: GroundedSynthesisPreparation
    synthesis_plan: GroundedSynthesisExecutionPlan | None = None


VerifiedSynthesisPreparation.model_rebuild(_types_namespace={
    "GroundedSynthesisPreparation": GroundedSynthesisPreparation,
    "GroundedSynthesisExecutionPlan": GroundedSynthesisExecutionPlan,
})


class SynthesisPositionCoverage(StrictRecord):
    paper_id: str
    aspect_id: str
    position_status: str
    finding_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class SynthesisClaimCoverage(StrictRecord):
    candidate: VerificationCandidate
    finding_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    aspect_id: str
    result_id: str | None = None
    diagnostic_result_id: str | None = None
    verdict: Literal["supported", "unsupported", "insufficient_evidence"] | None = None
    execution_status: Literal["completed", "not_attempted", "capacity_limited",
                              "authorization_denied_or_unavailable", "cancelled", "pending",
                              "operational_failure", "unknown_remote_outcome", "awaiting_persistence",
                              "awaiting_association", "unverified"] = "unverified"
    limitation: str | None = None


class SynthesisPremiseCoverage(StrictRecord):
    finding_id: str
    candidate_id: str | None = None
    claim_result_id: str | None = None
    scientific_verdict: Literal["supported", "unsupported", "insufficient_evidence", "unverified"] = "unverified"
    scientific_reason: str | None = None
    operational_state: str = "unverified"
    limitation: str | None = None


class SynthesisRelationshipCoverage(StrictRecord):
    relationship_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    aspect_id: str
    kind: str
    text: str
    scientific_scope: str
    material_dimensions: tuple[str, ...]
    target_dimensions: tuple[str, ...]
    premise_finding_ids: tuple[str, ...]
    premises: tuple[SynthesisPremiseCoverage, ...]
    eligible: bool
    canonical_candidate_id: str | None = None
    shared_with_relationship_ids: tuple[str, ...] = ()
    relationship_result_id: str | None = None
    diagnostic_result_id: str | None = None
    scientific_verdict: Literal["supported", "unsupported", "insufficient_evidence"] | None = None
    operational_state: str = "unverified"
    limitations: tuple[str, ...] = ()


class SynthesisCoverageLimitation(StrictRecord):
    scope: Literal["workflow", "position", "finding"]
    category: Literal["retrieval", "representation", "budget", "capacity", "authorization",
                      "cancellation", "expiry", "revocation", "rate_limit", "persistence",
                      "unknown_outcome", "operation", "preparation"]
    reason: str
    paper_id: str | None = None
    aspect_id: str | None = None
    candidate_id: str | None = None


class VerifiedSynthesisExecution(StrictRecord):
    workflow_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    parent_result_id: str | None = None
    generation: GroundedSynthesisResult | None = None
    claims: VerificationWorkflowResult | None = None
    positions: tuple[SynthesisPositionCoverage, ...] = ()
    findings: tuple[SynthesisClaimCoverage, ...] = ()
    relationship_propositions: tuple[SynthesisRelationship, ...] = ()
    relationships: RelationshipWorkflowResult | None = None
    relationship_coverage: tuple[SynthesisRelationshipCoverage, ...] = ()
    limitations: tuple[SynthesisCoverageLimitation, ...] = ()
    preparation_status: str | None = None
    operational_status: str = "unverified"
    requested_operation_coverage: Literal["unverified", "complete", "partial", "abstained"] = "unverified"


class VerifiedSynthesisWorkflow:
    """Coordinates one immutable synthesis input and its individual finding work."""

    def __init__(self, *, synthesis: GroundedSynthesisWorkflow, claims: ClaimVerificationWorkflow,
                 relationships: RelationshipVerificationWorkflow | None = None,
                 persistence: ResearchPersistence | None = None):
        self.synthesis, self.claims, self.relationships = synthesis, claims, relationships
        self.persistence = persistence or synthesis.persistence
        if (claims.repository is not synthesis.repository or claims.scheduler is not synthesis.scheduler or
                synthesis.persistence.database is not self.persistence.database or
                claims.persistence.database is not self.persistence.database or
                synthesis.repository.database is not self.persistence.database or
                (relationships is not None and (relationships.repository is not synthesis.repository or
                 relationships.scheduler is not synthesis.scheduler or
                 relationships.persistence.database is not self.persistence.database))):
            raise ValueError("verified synthesis children must share repository, scheduler, and persistence")

    def prepare_new(self, request: SynthesisRequest, *, search, index_bindings, requirements: AssemblyRequirements,
                    limits: CapacityLimits, registration, reservation_limit: int, token_ceiling: int,
                    request_ceiling: int, authorization_expires_at: float,
                    top_k_per_paper: int = 5) -> VerifiedSynthesisPreparation:
        if token_ceiling <= 0 or request_ceiling <= 0:
            raise ValueError("workflow token and request ceilings must be positive")
        preparation = prepare_grounded_synthesis(self.synthesis.repository, search, request,
            index_bindings=tuple(index_bindings), registration=registration, requirements=requirements,
            limits=limits, reservation_limit=reservation_limit, top_k_per_paper=top_k_per_paper)
        plan = (self.synthesis.execution_plan(preparation, reservation_limit=reservation_limit,
                                              authorization_expires_at=authorization_expires_at)
                if preparation.status == "prepared" else None)
        plan_identity = plan.plan_identity if plan is not None else _digest({"preparation": preparation})
        original = {"kind": "new_research_synthesis", "paper_ids": list(request.paper_ids),
                    "aspect_ids": list(request.aspect_ids), "topic": request.topic,
                    "input_identity": preparation.input_identity, "plan_identity": plan_identity,
                    "preparation_status": preparation.status,
                    "retrieval_gaps": list(preparation.retrieval_gaps),
                    "representation_exclusions": list(preparation.representation_exclusions),
                    "capacity_exclusions": list(preparation.capacity_exclusions),
                    "capacity_reasons": list(preparation.capacity_reasons),
                    "preparation_reservation_limit": preparation.preparation_reservation_limit,
                    "required_tokens": preparation.accounting.total_token_reservation if preparation.accounting else None,
                    "manifest_id": preparation.manifest.manifest_id if preparation.manifest else None}
        workflow = VerifiedWorkflowContract.build(workflow_type="research_synthesis",
            workspace_id=request.workspace_id, paper_ids=request.paper_ids, original_input=original,
            contract_versions=(ContractVersionBinding(name="grounded_synthesis", version=preparation.contract_version),
                               ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1"),
                               ContractVersionBinding(name="relationship_verification", version="multimodal-relationship-plan-v2")),
            token_ceiling=token_ceiling, request_ceiling=request_ceiling)
        create_verified_workflow(self.persistence, workflow)
        return VerifiedSynthesisPreparation(workflow=workflow, preparation=preparation, synthesis_plan=plan)

    async def execute_new(self, prepared: VerifiedSynthesisPreparation, *, continue_verification: bool = False,
                          claim_configuration_identity: str | None = None, limits: CapacityLimits | None = None,
                          authorization_expires_at: float | None = None, max_claim_requests: int | None = None,
                          supplementary_plan: VerificationSupplementaryPlan | None = None,
                          supplementary_search=None):
        workflow, record = self._validate(prepared.workflow)
        plan = prepared.synthesis_plan
        expected_plan_identity = plan.plan_identity if plan is not None else _digest({"preparation": prepared.preparation})
        if (workflow.original_input.get("kind") != "new_research_synthesis" or
                expected_plan_identity != workflow.original_input.get("plan_identity") or
                prepared.preparation.input_identity != workflow.original_input.get("input_identity")):
            raise ValueError("prepared synthesis plan differs from durable workflow input")
        if plan is not None and _digest(plan.preparation) != _digest(prepared.preparation):
            raise ValueError("prepared synthesis artifact differs from the exact execution plan preparation")
        if plan is None:
            return self._coverage(workflow, None, None, prepared.preparation.status,
                                  preparation=prepared.preparation)
        reservation_root = {"workflow": workflow.workflow_id, "role": "grounded_generation", "plan": plan.plan_identity}
        reservation_id = _digest(reservation_root)
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        reservations = {item["reservation_id"]: item for item in record["reservations"]}
        prior = reservations.get(reservation_id)
        if prior and prior["state"] == "released" and prior["operation_id"] is None:
            attempt = 1
            while _digest({**reservation_root, "attempt": attempt}) in reservations:
                attempt += 1
            reservation_id = _digest({**reservation_root, "attempt": attempt})
        def bind(auth: OperationAuthorization, exact_plan):
            if exact_plan.plan_identity != plan.plan_identity:
                raise ValueError("generation plan changed before authorization")
            return reserve_workflow_operation(self.persistence, auth, workflow_id=workflow.workflow_id,
                role="grounded_generation", reservation_id=reservation_id,
                stages=(WorkflowStageBinding(stage_id="grounded_synthesis",
                    request_identity=plan.preparation.inference_request.request_identity,
                    payload_identity=plan.preparation.payload.payload_identity,
                    accounting_identity=accounting_identity(plan.preparation.accounting),
                    reserved_tokens=plan.preparation.accounting.total_token_reservation),))
        try:
            result = await self.synthesis.execute(plan, authorization_transform=bind)
        except BaseException as exc:
            self._release_unattached(workflow, reservation_id, exc)
            self._release_eligible_reservations(workflow, primary_exception=exc)
            raise
        try:
            parent = self._associate_generation(workflow, reservation_id, result)
            if parent is None:
                self._release_unattached(workflow, reservation_id)
                self._release_eligible_reservations(workflow)
        except BaseException as exc:
            self._release_unattached(workflow, reservation_id, exc)
            self._release_eligible_reservations(workflow, primary_exception=exc)
            raise
        if parent is None or not continue_verification:
            execution = self._coverage(workflow, result, None, None, preparation=prepared.preparation)
            return execution.model_copy(update={"relationship_coverage": self._relationship_coverage(workflow, execution)})
        return await self.verify_existing(workflow, claim_configuration_identity=claim_configuration_identity,
            limits=limits, authorization_expires_at=authorization_expires_at,
            max_claim_requests=max_claim_requests, generation=result,
            supplementary_plan=supplementary_plan, supplementary_search=supplementary_search)

    def start_existing(self, workspace_id: str, result_id: str, *, token_ceiling: int,
                       request_ceiling: int, execution_binding: str | None = None) -> VerifiedWorkflowContract:
        saved = open_saved_synthesis(self.persistence, workspace_id, result_id)
        workflow = VerifiedWorkflowContract.build(workflow_type="research_synthesis", workspace_id=workspace_id,
            paper_ids=saved.request.paper_ids, original_input={"kind": "existing_research_synthesis",
                "result_id": result_id, "candidate_id": saved.candidate.candidate_id,
                "paper_ids": list(saved.request.paper_ids), "aspect_ids": list(saved.request.aspect_ids),
                "topic": saved.request.topic,
                **({"execution_binding": execution_binding} if execution_binding is not None else {})},
            contract_versions=(ContractVersionBinding(name="grounded_synthesis", version="grounded-synthesis-v1"),
                               ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1"),
                               ContractVersionBinding(name="relationship_verification", version="multimodal-relationship-plan-v2")),
            token_ceiling=token_ceiling, request_ceiling=request_ceiling)
        try:
            existing = self.persistence.workflow_record(workspace_id, workflow.workflow_id)
        except NotFoundError:
            existing = None
        if existing is not None:
            durable = VerifiedWorkflowContract.model_validate_json(json.dumps(existing["workflow_json"]))
            if durable != workflow:
                raise ValueError("existing synthesis workflow identity is bound to a different contract")
            return durable
        create_verified_workflow(self.persistence, workflow)
        reuse_historical_result(self.persistence, workflow, result_id=result_id, workflow_kind="grounded_synthesis",
            role="grounded_parent", reservation_id=_digest({"workflow": workflow.workflow_id, "result": result_id}),
            reopen=lambda ws, rid: open_saved_synthesis(self.persistence, ws, rid))
        self._advance(workflow, "grounded_parent_available")
        return workflow

    async def verify_existing(self, workflow: VerifiedWorkflowContract | str, *, workspace_id: str | None = None,
                              claim_configuration_identity: str | None, limits: CapacityLimits | None,
                              authorization_expires_at: float | None, max_claim_requests: int | None = None,
                              generation: GroundedSynthesisResult | None = None,
                              supplementary_plan: VerificationSupplementaryPlan | None = None,
                              supplementary_search=None) -> VerifiedSynthesisExecution:
        if isinstance(workflow, str):
            if workspace_id is None: raise ValueError("workspace ID is required")
            workflow = self._load(workspace_id, workflow)
        workflow, record = self._validate(workflow)
        if max_claim_requests is not None and max_claim_requests < 0:
            raise ValueError("per-invocation claim request limit must be nonnegative")
        parent_id, saved = self._parent(workflow, record)
        candidates = candidates_from_persisted_result(self.persistence, workflow.workspace_id, parent_id,
            "grounded_synthesis", synthesis_workflow=self.synthesis) if saved.candidate.findings else ()
        completed, blocked, last_recovered = await self._reconcile_claims(workflow, record, candidates)
        outcomes = {item["candidate_id"]: item for item in self.persistence.workflow_candidate_outcomes(
            workflow.workspace_id, workflow.workflow_id)}
        remaining = tuple(c for c in candidates if c.candidate_id not in completed and c.candidate_id not in blocked)
        claim_result = None
        state = load_verified_workflow(self.persistence, workflow.workspace_id, workflow.workflow_id)
        tokens = max(0, state.budget.token_ceiling-state.budget.tokens_reserved-state.budget.tokens_consumed)
        requests = max(0, state.budget.request_ceiling-state.budget.requests_reserved-state.budget.request_attempts)
        request_cap = requests if max_claim_requests is None else min(requests, max_claim_requests)
        if remaining and tokens and request_cap > 0 and claim_configuration_identity and limits is not None:
            plan = plan_verification_batches(self.persistence, ResearchScope(workspace_id=workflow.workspace_id,
                paper_ids=workflow.paper_ids), remaining,
                registration=self.claims.scheduler.registered_client(claim_configuration_identity), limits=limits,
                aggregate_token_budget=tokens, max_requests=request_cap,
                supplementary_plan=supplementary_plan, search=supplementary_search)
            self._record_plan_outcomes(workflow, plan, outcomes)
            if plan.batches:
                auth_transform = self._claim_binder(workflow)
                try:
                    claim_result = await self.claims.execute(plan, authorization_expires_at=authorization_expires_at,
                        authorization_transform=auth_transform)
                except BaseException as exc:
                    self._release_unattached(workflow, auth_transform.reservation, exc)
                    self._release_eligible_reservations(workflow, primary_exception=exc)
                    raise
                try:
                    if claim_result.operation_id:
                        self._associate_claims(workflow, claim_result, auth_transform.reservation)
                        self._advance(workflow, "claim_verification_prepared")
                    else:
                        self._release_unattached(workflow, auth_transform.reservation)
                        if claim_result.status == "cancelled":
                            for outcome in plan.candidate_outcomes:
                                if outcome.status == "batched":
                                    self._record_outcome(workflow, outcomes, outcome.candidate.candidate_id,
                                        "authorization_denied_or_unavailable", reason=claim_result.reason or
                                        "claim verification authorization was denied")
                    self._record_claim_result_outcomes(workflow, plan, claim_result, outcomes)
                    self._release_eligible_reservations(workflow)
                except BaseException as exc:
                    self._release_unattached(workflow, auth_transform.reservation, exc)
                    self._release_eligible_reservations(workflow, primary_exception=exc)
                    raise
        elif remaining:
            execution_state = "capacity_limited" if not tokens or not request_cap else "authorization_denied_or_unavailable"
            reason = ("claim verification workflow budget exhausted" if not tokens or not requests else
                      "claim verification invocation request limit reached" if max_claim_requests is not None and max_claim_requests <= 0 else
                      "claim verification authorization or configuration unavailable")
            for candidate in remaining:
                self._record_outcome(workflow, outcomes, candidate.candidate_id, execution_state, reason=reason)
        else:
            self._release_eligible_reservations(workflow)

        current_outcomes = {item["candidate_id"]: item for item in self.persistence.workflow_candidate_outcomes(
            workflow.workspace_id, workflow.workflow_id)}
        # Do not let an old pre-dispatch denial hide a later authoritative result.
        final_results = self._associated_claims(workflow, candidates)
        terminal = all(c.candidate_id in final_results or c.candidate_id in current_outcomes or
                       c.candidate_id in blocked for c in candidates)
        if candidates and terminal:
            self._advance(workflow, "claim_verification_complete")
        result_for_return = claim_result or last_recovered
        execution = self._coverage(workflow, generation, result_for_return,
                                   preparation_status=None, blocked=blocked)
        return execution.model_copy(update={"relationship_coverage": self._relationship_coverage(workflow, execution)})

    async def verify_relationships(self, workflow: VerifiedWorkflowContract | str, *,
            workspace_id: str | None = None, relationship_configuration_identity: str | None,
            limits: CapacityLimits | None, authorization_expires_at: float | None,
            max_relationship_requests: int | None = None) -> VerifiedSynthesisExecution:
        """Verify only explicit persisted synthesis propositions with separate relationship consent."""
        if self.relationships is None:
            raise ValueError("relationship verification workflow dependency is required")
        if max_relationship_requests is not None and (isinstance(max_relationship_requests, bool) or
                not isinstance(max_relationship_requests, int) or max_relationship_requests < 0):
            raise ValueError("per-invocation relationship request limit must be nonnegative")
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required")
            workflow = self._load(workspace_id, workflow)
        workflow, record = self._validate(workflow)
        parent_id, saved = self._parent(workflow, record)
        candidates = candidates_from_persisted_result(self.persistence, workflow.workspace_id, parent_id,
            "grounded_synthesis", synthesis_workflow=self.synthesis) if saved.candidate.findings else ()
        claims_by_candidate = self._associated_claims(workflow, candidates)
        candidate_by_finding = {item.finding_location.split(".")[-1]: item for item in candidates}
        unique: dict[str, RelationshipCandidateInput] = {}
        for proposition in saved.candidate.relationships:
            result_ids = []
            eligible = True
            for finding_id in proposition.premise_finding_ids:
                candidate = candidate_by_finding.get(finding_id)
                hit = claims_by_candidate.get(candidate.candidate_id) if candidate else None
                if not hit or hit[1] != "supported":
                    eligible = False
                result_ids.append(hit[0] if hit else None)
            request = None
            if eligible and len(result_ids) == len(proposition.premise_finding_ids) and all(result_ids):
                request = RelationshipCandidateInput(premise_result_ids=tuple(result_ids), proposition=RelationshipProposition(
                    kind=proposition.kind, text=proposition.text, scientific_scope=proposition.scientific_scope,
                    material_dimensions=proposition.material_dimensions, target_dimensions=proposition.target_dimensions))
                unique.setdefault(_digest(request), request)

        # Register the canonical proposition inventory even when this invocation has no budget
        # or request capacity. Registration is local, idempotent, and bound to persisted claims.
        from scholarlens.core.relationship_verification import _open_relationship_candidate
        for request in unique.values():
            contexts = {rid: open_supported_verification_premise_context(self.persistence, workflow.workspace_id, rid)
                for rid in request.premise_result_ids}
            candidate = _open_relationship_candidate(self.persistence, workflow.workspace_id, request, contexts)
            register_relationship_proposition(self.persistence, workflow, candidate)

        # Reconcile all durable relationship operations without authorizing or dispatching new work.
        recovered = await self._reconcile_relationships(workflow, record)
        registered_by_input = self._registered_relationships(workflow)
        completed_by_input = self._associated_relationships(workflow)
        blocked_candidates = self._protected_relationship_candidates(workflow)
        pending = [req for key, req in unique.items()
                   if key not in completed_by_input and
                   (registered_by_input.get(key) is None or registered_by_input[key].candidate_id not in blocked_candidates)]

        result = recovered
        if pending:
            state = load_verified_workflow(self.persistence, workflow.workspace_id, workflow.workflow_id)
            tokens = max(0, state.budget.token_ceiling - state.budget.tokens_reserved - state.budget.tokens_consumed)
            requests = max(0, state.budget.request_ceiling - state.budget.requests_reserved - state.budget.request_attempts)
            cap = requests if max_relationship_requests is None else min(requests, max_relationship_requests)
            reason = None
            if not relationship_configuration_identity or limits is None:
                reason = "relationship verification configuration or limits unavailable"
            elif not tokens or not cap:
                reason = ("relationship verification invocation request limit reached" if tokens and requests and
                          max_relationship_requests == 0 else "relationship verification workflow budget exhausted")
            if reason:
                for req in pending:
                    candidate = registered_by_input[_digest(req)]
                    self._record_relationship_outcome(workflow, candidate.candidate_id,
                        "capacity_limited" if "budget" in reason or "limit" in reason else
                        "authorization_denied_or_unavailable", reason)
            else:
                plan = plan_relationship_batches(persistence=self.persistence, workspace_id=workflow.workspace_id,
                    candidates=tuple(pending), configuration_identity=relationship_configuration_identity,
                    scheduler=self.relationships.scheduler, limits=limits, aggregate_token_budget=tokens,
                    max_requests=cap, paper_ids=workflow.paper_ids)
                for outcome in plan.outcomes:
                    if outcome.candidate is not None:
                        register_relationship_proposition(self.persistence, workflow, outcome.candidate)
                    if outcome.status != "prepared":
                        state_name = "capacity_limited" if outcome.status in {
                            "capacity_limited", "budget_limited", "request_limit", "representation_limited"} else "not_attempted"
                        self._record_relationship_outcome(workflow, outcome.candidate_id, state_name,
                            outcome.reason or outcome.status)
                self._advance(workflow, "relationship_verification_prepared")
                if plan.batches:
                    bind = self._relationship_binder(workflow)
                    try:
                        result = await self.relationships.execute(plan,
                            authorization_expires_at=(authorization_expires_at if authorization_expires_at is not None
                                else self.relationships.monotonic() + 3600),
                            authorization_transform=bind)
                    except BaseException as exc:
                        self._release_unattached(workflow, bind.reservation, exc)
                        raise
                    if result.operation_id:
                        try:
                            self._associate_relationships(workflow, result, bind.reservation)
                        except BaseException as exc:
                            self._release_eligible_reservations(workflow, reservation_id=bind.reservation,
                                                                primary_exception=exc)
                            raise
                    else:
                        self._release_unattached(workflow, bind.reservation)
                    for item in result.candidate_results:
                        if item.result_id:
                            continue
                        state_name = ("authorization_denied_or_unavailable" if not result.operation_id else
                            self._relationship_execution_state(item.status))
                        stage_id = relationship_stage_id(item.batch_index) if item.batch_index is not None else None
                        self._record_relationship_outcome(workflow, item.candidate_id, state_name,
                            item.reason or result.reason, operation_id=result.operation_id if stage_id else None,
                            stage_id=stage_id if result.operation_id else None)
                self._release_eligible_reservations(workflow)
        coverage = self._relationship_coverage(workflow, self._coverage(workflow, None, None, None))
        if coverage and all(item.operational_state in {"completed", "not_attempted", "capacity_limited",
                "authorization_denied_or_unavailable", "cancelled", "operational_failure", "unknown_remote_outcome"}
                for item in coverage):
            self._advance(workflow, "relationship_verification_complete")
        base = self._coverage(workflow, None, None, None)
        return base.model_copy(update={"relationships": result, "relationship_coverage": coverage})

    async def recover_child(self, workflow: VerifiedWorkflowContract | str, *, workspace_id: str | None = None,
                            operation_id: str, role: Literal["grounded_generation", "claim_verification", "relationship_verification"],
                            continue_pending: bool = False):
        if role == "grounded_generation" and continue_pending:
            raise ValueError("grounded generation cannot continue pending work during recovery")
        if isinstance(workflow, str):
            if workspace_id is None: raise ValueError("workspace ID is required")
            workflow = self._load(workspace_id, workflow)
        workflow, record = self._validate(workflow)
        res = next((x for x in record["reservations"] if x["operation_id"] == operation_id and x["role"] == role), None)
        if res is None: raise ValueError("operation is not owned by this workflow and role")
        if role == "relationship_verification":
            if self.relationships is None:
                raise ValueError("relationship verification workflow dependency is required")
            recovered = await self.relationships.recover_operation(workflow.workspace_id, operation_id,
                continue_pending=continue_pending)
            try:
                self._associate_relationships(workflow, recovered, res["reservation_id"])
            except BaseException as exc:
                self._release_eligible_reservations(workflow, reservation_id=res["reservation_id"],
                                                    primary_exception=exc)
                raise
            self._release_eligible_reservations(workflow)
            return recovered
        if role == "claim_verification":
            recovered = await self.claims.recover_operation(workflow.workspace_id, operation_id, continue_pending=continue_pending)
            self._associate_claims(workflow, recovered, res["reservation_id"])
            known_outcomes = {item["candidate_id"]: item for item in self.persistence.workflow_candidate_outcomes(
                workflow.workspace_id, workflow.workflow_id)}
            self._record_recovered_outcomes(workflow, recovered, res, known_outcomes)
            self._release_eligible_reservations(workflow)
            return recovered
        result = self.synthesis.recover_operation(workflow.workspace_id, operation_id)
        parent = self._associate_generation(workflow, res["reservation_id"], result)
        self._release_eligible_reservations(workflow)
        return parent

    def _registered_relationships(self, workflow):
        registered = {}
        for raw in self.persistence.workflow_relationship_candidates(workflow.workspace_id, workflow.workflow_id):
            candidate = RelationshipCandidate.model_validate_json(json.dumps(raw))
            request = RelationshipCandidateInput(premise_result_ids=tuple(p.result_id for p in candidate.premises),
                proposition=candidate.proposition)
            key = _digest(request)
            previous = registered.get(key)
            if previous is not None and previous.candidate_id != candidate.candidate_id:
                raise ValueError("one authoritative relationship input has conflicting registered candidates")
            registered[key] = candidate
        return registered

    def _associated_relationships(self, workflow):
        from scholarlens.core.relationship_workflow import open_saved_relationship_assessment
        registered = self._registered_relationships(workflow)
        associated = {}
        for row in self.persistence.workflow_results(workflow.workspace_id, workflow.workflow_id,
                role="relationship_verification"):
            saved = open_saved_relationship_assessment(self.persistence, workflow.workspace_id, row["result_id"])
            req = RelationshipCandidateInput(premise_result_ids=tuple(p.result_id for p in saved.candidate.premises),
                proposition=saved.candidate.proposition)
            key = _digest(req)
            candidate = registered.get(key)
            if candidate is None or candidate != saved.candidate or saved.operation_id != row["operation_id"]:
                raise ValueError("associated relationship result differs from authoritative registered candidate")
            if key in associated:
                raise ValueError("duplicate authoritative relationship results exist for one canonical candidate")
            associated[key] = (row["result_id"], saved)
        return associated

    def _protected_relationship_candidates(self, workflow):
        protected = set()
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        associated_ids = {row["result_id"] for row in self.persistence.workflow_results(workflow.workspace_id,
            workflow.workflow_id, role="relationship_verification")}
        for reservation in record["reservations"]:
            if reservation["role"] != "relationship_verification" or reservation["association_kind"] != "new_execution":
                continue
            bindings = json.loads(reservation["stage_bindings_json"])
            if reservation["operation_id"] is None:
                if reservation["state"] == "reserved":
                    protected.update(cid for binding in bindings for cid in binding.get("candidate_ids", ()))
                continue
            attempts = self.relationships.scheduler.attempts_for_operation(reservation["operation_id"])
            attempted_stages = {item.stage for item in attempts}
            op = self.persistence.load_operation_state(workflow.workspace_id, reservation["operation_id"])
            for binding in bindings:
                ids = set(binding.get("candidate_ids", ()))
                if binding["stage_id"] in attempted_stages or op.state not in {"completed", "failed", "cancelled", "revoked", "expired"}:
                    protected.update(ids)
            for binding in bindings:
                if any(result_id not in associated_ids for result_id in self.persistence.result_ids_for_stage(
                        workflow.workspace_id, reservation["operation_id"], binding["stage_id"])):
                    protected.update(binding.get("candidate_ids", ()))
        return protected

    async def _reconcile_relationships(self, workflow, record):
        recovered = None
        for reservation in record["reservations"]:
            if reservation["role"] != "relationship_verification" or reservation["association_kind"] != "new_execution":
                continue
            if reservation["operation_id"] is None:
                self._release_unattached(workflow, reservation["reservation_id"])
                continue
            item = await self.relationships.recover_operation(workflow.workspace_id,
                reservation["operation_id"], continue_pending=False)
            try:
                self._associate_relationships(workflow, item, reservation["reservation_id"])
            except BaseException as exc:
                self._release_eligible_reservations(workflow, reservation_id=reservation["reservation_id"],
                                                    primary_exception=exc)
                raise
            recovered = item
            self._release_eligible_reservations(workflow, reservation_id=reservation["reservation_id"])
        # A persisted valid result can survive an earlier association checkpoint failure.
        from scholarlens.core.relationship_workflow import open_saved_relationship_assessment
        refreshed = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        registered_candidates = self._registered_relationships(workflow)
        for reservation in refreshed["reservations"]:
            if reservation["role"] != "relationship_verification" or not reservation["operation_id"]:
                continue
            bindings = json.loads(reservation["stage_bindings_json"])
            for binding in bindings:
                for result_id in self.persistence.result_ids_for_stage(workflow.workspace_id,
                        reservation["operation_id"], binding["stage_id"]):
                    try:
                        saved = open_saved_relationship_assessment(self.persistence, workflow.workspace_id, result_id)
                    except Exception:
                        continue
                    if saved.candidate.candidate_id not in binding.get("candidate_ids", ()):
                        raise ValueError("persisted relationship result is outside exact reservation stage")
                    request = RelationshipCandidateInput(
                        premise_result_ids=tuple(p.result_id for p in saved.candidate.premises),
                        proposition=saved.candidate.proposition)
                    if registered_candidates.get(_digest(request)) != saved.candidate:
                        raise ValueError("persisted relationship result differs from registered canonical candidate")
                    self.persistence.associate_verified_workflow_result(workspace_id=workflow.workspace_id,
                        workflow_id=workflow.workflow_id, reservation_id=reservation["reservation_id"],
                        result_id=result_id, role="relationship_verification", operation_id=reservation["operation_id"])
        return recovered

    def _associate_relationships(self, workflow, result, reservation_id):
        if not result.operation_id:
            return
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        reservation = next((item for item in record["reservations"] if item["reservation_id"] == reservation_id), None)
        if reservation is None or reservation["operation_id"] != result.operation_id or reservation["role"] != "relationship_verification":
            raise ValueError("relationship results are not owned by exact workflow reservation and operation")
        from scholarlens.core.relationship_workflow import open_saved_relationship_assessment
        binding_by_stage = {item["stage_id"]: set(item.get("candidate_ids", ()))
            for item in json.loads(reservation["stage_bindings_json"])}
        registered_candidates = self._registered_relationships(workflow)
        for item in result.candidate_results:
            if not item.result_id:
                continue
            stage_id = relationship_stage_id(item.batch_index) if item.batch_index is not None else None
            if stage_id is None or item.candidate_id not in binding_by_stage.get(stage_id, set()):
                raise ValueError("relationship result is outside its exact reserved stage candidate set")
            saved = open_saved_relationship_assessment(self.persistence, workflow.workspace_id, item.result_id)
            if saved.candidate.candidate_id != item.candidate_id or saved.operation_id != result.operation_id:
                raise ValueError("relationship result identity differs from exact recovery candidate")
            request = RelationshipCandidateInput(premise_result_ids=tuple(p.result_id for p in saved.candidate.premises),
                proposition=saved.candidate.proposition)
            if registered_candidates.get(_digest(request)) != saved.candidate:
                raise ValueError("relationship result differs from registered canonical candidate")
            self.persistence.associate_verified_workflow_result(workspace_id=workflow.workspace_id,
                workflow_id=workflow.workflow_id, reservation_id=reservation_id, result_id=item.result_id,
                role="relationship_verification", operation_id=result.operation_id)

    def _relationship_binder(self, workflow):
        def bind(auth, plan):
            candidates_by_batch = {batch.batch_index: tuple(item.candidate_id for item in batch.candidates)
                for batch in plan.batches}
            stages = tuple(WorkflowStageBinding(stage_id=relationship_stage_id(batch.batch_index),
                request_identity=batch.request.request_identity, payload_identity=batch.payload.payload_identity,
                accounting_identity=accounting_identity(batch.accounting),
                reserved_tokens=batch.accounting.total_token_reservation,
                candidate_ids=candidates_by_batch[batch.batch_index]) for batch in plan.batches)
            existing = {item["reservation_id"] for item in self.persistence.workflow_record(
                workflow.workspace_id, workflow.workflow_id)["reservations"]}
            attempt = 0
            reservation_id = _digest({"workflow": workflow.workflow_id, "role": "relationship_verification",
                "authorization": auth.identity, "attempt": attempt})
            while reservation_id in existing:
                attempt += 1
                reservation_id = _digest({"workflow": workflow.workflow_id, "role": "relationship_verification",
                    "authorization": auth.identity, "attempt": attempt})
            bound = reserve_workflow_operation(self.persistence, auth, workflow_id=workflow.workflow_id,
                role="relationship_verification", reservation_id=reservation_id, stages=stages)
            bind.reservation = reservation_id
            return bound
        bind.reservation = None
        return bind

    def _record_relationship_outcome(self, workflow, candidate_id, state, reason, *, operation_id=None, stage_id=None):
        current = {item["candidate_id"] for item in self.persistence.workflow_candidate_outcomes(
            workflow.workspace_id, workflow.workflow_id)}
        if candidate_id not in current:
            self._record_outcome(workflow, {cid: {} for cid in current}, candidate_id, state,
                operation_id=operation_id, stage_id=stage_id, reason=reason)

    @staticmethod
    def _relationship_execution_state(status):
        return {"rate_limited": "capacity_limited", "cancelled": "cancelled",
            "outcome_unknown": "unknown_remote_outcome", "execution_failed": "operational_failure",
            "invalid_response": "operational_failure", "awaiting_persistence": "operational_failure",
            "not_attempted": "not_attempted",
            "supported": "completed", "unsupported": "completed", "insufficient_evidence": "completed"}.get(status, "not_attempted")

    def _relationship_reservation_states(self, workflow):
        states = {}
        if self.relationships is None:
            return states
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        for reservation in record["reservations"]:
            if reservation["role"] != "relationship_verification" or reservation["association_kind"] != "new_execution":
                continue
            for binding in json.loads(reservation["stage_bindings_json"]):
                for candidate_id in binding.get("candidate_ids", ()):
                    states[candidate_id] = self._resolve_candidate_state(
                        workflow, candidate_id, "relationship_verification")
        return states

    def _resolve_candidate_state(self, workflow, candidate_id, role):
        """Resolve current operational state from exact durable candidate ownership."""
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        matches = []
        # Relationship coverage is also reconstructed when relationship execution is
        # not configured. Both child workflows share this validated scheduler.
        scheduler = (self.relationships.scheduler if role == "relationship_verification" and self.relationships is not None
                     else self.claims.scheduler)
        for reservation in record["reservations"]:
            if reservation["role"] != role or reservation["association_kind"] != "new_execution":
                continue
            for binding in json.loads(reservation["stage_bindings_json"]):
                if candidate_id not in binding.get("candidate_ids", ()):
                    continue
                if reservation["operation_id"] is None:
                    matches.append((reservation, binding, None, None, (), False))
                    continue
                operation_id = reservation["operation_id"]
                operation = self.persistence.load_operation_contract(workflow.workspace_id, operation_id)
                authorization = self.persistence.load_authorization(workflow.workspace_id, operation.authorization_id)
                if (authorization.workflow_id != workflow.workflow_id or authorization.workflow_role != role or
                        authorization.workflow_reservation_id != reservation["reservation_id"] or
                        authorization.purpose != reservation["purpose"] or
                        binding["stage_id"] not in {item.stage for item in authorization.stages}):
                    raise ValueError("candidate reservation authorization is incompatible")
                _stage_contract, stage = self.persistence.load_stage(workflow.workspace_id, operation_id,
                                                                      binding["stage_id"])
                attempts = tuple(item for item in scheduler.attempts_for_operation(operation_id)
                                 if item.stage == binding["stage_id"])
                active = (not attempts and stage.state in {"pending", "in_flight"} and
                          self.persistence.load_operation_state(workflow.workspace_id,
                              operation_id).state in {"authorized", "queued", "in_flight"})
                matches.append((reservation, binding, operation, stage, attempts, active))

        meaningful = [item for item in matches if item[4] or item[5]]
        if len(meaningful) > 1:
            raise ValueError("candidate execution has contradictory attempted or active reservation ownership")
        if meaningful:
            reservation, binding, operation, stage, attempts, active = meaningful[0]
            operation_id, stage_id = reservation["operation_id"], binding["stage_id"]
            op_state = self.persistence.load_operation_state(workflow.workspace_id, operation_id).state
            if active:
                return "pending", "authorized stage remains pending"
            if stage.state == "outcome_unknown" or any(item.outcome == "outcome_unknown" for item in attempts):
                return "unknown_remote_outcome", "remote stage outcome is unknown"
            if stage.state == "completed":
                attempt_ids = {item.attempt_identity for item in attempts if item.outcome == "succeeded"}
                for result_id in self.persistence.result_ids_for_stage(workflow.workspace_id, operation_id, stage_id):
                    result_record, provenance = self.persistence.load_result(workflow.workspace_id, result_id)
                    if (result_record.application_validation == "invalid" and
                            result_record.transport_outcome == "succeeded" and
                            provenance.attempt_id in attempt_ids):
                        return "operational_failure", "application response failed validation"
                if self.persistence.result_ids_for_stage(workflow.workspace_id, operation_id, stage_id):
                    return "awaiting_association", "valid application result is persisted and awaiting workflow association"
                if scheduler.completed_response(operation_id, stage_id) is not None:
                    return "awaiting_persistence", "durable provider response is awaiting application-result persistence"
                return "operational_failure", "completed stage has no valid application result"
            if stage.state == "failed" or (stage.state == "pending" and attempts):
                return "operational_failure", "attempted stage failed without an authoritative application result"
            if stage.state == "in_flight":
                return "unknown_remote_outcome", "attempted stage remains in flight"
            if op_state in {"cancelled", "revoked"}:
                return "cancelled", f"operation {op_state} after attempt"
            return "operational_failure", "attempted candidate has no terminal application result"

        if len(matches) == 1:
            evidence = _resolve_candidate_execution(self.persistence, workflow.workflow_id,
                workflow.workspace_id, candidate_id, role)
            if evidence.source == "none":
                return "unverified", None
            return evidence.execution_state, evidence.explicit_reason

        outcomes = {item["candidate_id"]: item for item in self.persistence.workflow_candidate_outcomes(
            workflow.workspace_id, workflow.workflow_id)}
        outcome = outcomes.get(candidate_id)
        if outcome is not None:
            self.persistence.validate_workflow_candidate_outcome_record(workspace_id=workflow.workspace_id,
                workflow_id=workflow.workflow_id, candidate_id=candidate_id,
                execution_state=outcome["execution_state"], operation_id=outcome["operation_id"],
                stage_id=outcome["stage_id"])
            if outcome["operation_id"] is not None:
                raise ValueError("candidate outcome is bound to an unresolved reservation stage")
            return outcome["execution_state"], outcome["reason"]
        if matches:
            return "not_attempted", "only terminal zero-attempt reservation history exists"
        evidence = _resolve_candidate_execution(self.persistence, workflow.workflow_id,
            workflow.workspace_id, candidate_id, role)
        if evidence.source == "none":
            return "unverified", None
        return evidence.execution_state, evidence.explicit_reason

    def _candidate_diagnostic_result(self, workflow, candidate_id, role):
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        state, _reason = self._resolve_candidate_state(workflow, candidate_id, role)
        if state != "operational_failure":
            return None
        scheduler = (self.relationships.scheduler if role == "relationship_verification" and self.relationships is not None
                     else self.claims.scheduler)
        matches = []
        for reservation in record["reservations"]:
            if reservation["role"] != role or not reservation["operation_id"]:
                continue
            for binding in json.loads(reservation["stage_bindings_json"]):
                if candidate_id in binding.get("candidate_ids", ()):
                    matches.append((reservation["operation_id"], binding["stage_id"]))
        attempted = [(op, stage) for op, stage in matches if any(
            item.stage == stage for item in scheduler.attempts_for_operation(op))]
        if len(attempted) != 1:
            return None
        operation_id, stage_id = attempted[0]
        successful = {item.attempt_identity for item in scheduler.attempts_for_operation(operation_id)
                      if item.stage == stage_id and item.outcome == "succeeded"}
        for result_id in self.persistence.result_ids_for_stage(workflow.workspace_id, operation_id, stage_id):
            result_record, provenance = self.persistence.load_result(workflow.workspace_id, result_id)
            if (result_record.application_validation == "invalid" and result_record.transport_outcome == "succeeded"
                    and provenance.attempt_id in successful):
                return result_id
        return None

    def _relationship_coverage(self, workflow, execution):
        if execution.parent_result_id is None:
            return ()
        _parent_id, saved = self._parent(workflow, self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id))
        candidates = candidates_from_persisted_result(self.persistence, workflow.workspace_id, execution.parent_result_id,
            "grounded_synthesis", synthesis_workflow=self.synthesis) if saved.candidate.findings else ()
        by_finding = {item.finding_location.split(".")[-1]: item for item in candidates}
        claims = {item.candidate.candidate_id: item for item in execution.findings}
        registered = self._registered_relationships(workflow)
        associated = self._associated_relationships(workflow)
        reservation_states = self._relationship_reservation_states(workflow)
        grouped = {}
        resolved = []
        for prop in saved.candidate.relationships:
            premise_rows = []
            ids = []
            eligible = True
            for fid in prop.premise_finding_ids:
                candidate = by_finding.get(fid)
                claim = claims.get(candidate.candidate_id) if candidate else None
                scientific_reason = None
                if claim is not None and claim.result_id:
                    saved_claim = open_saved_verification_claim(self.persistence, workflow.workspace_id, claim.result_id)
                    if saved_claim.candidate != candidate or saved_claim.decision.verdict != claim.verdict:
                        raise ValueError("relationship premise coverage differs from authoritative saved claim")
                    scientific_reason = saved_claim.decision.justification
                if claim is not None and claim.result_id:
                    operational_state, limitation = "completed", None
                elif candidate is not None:
                    operational_state, limitation = self._resolve_candidate_state(
                        workflow, candidate.candidate_id, "claim_verification")
                    limitation = limitation or "no authoritative supported claim result"
                else:
                    operational_state, limitation = "unverified", "no authoritative claim candidate"
                if candidate is None or claim is None or claim.verdict != "supported" or not claim.result_id:
                    eligible = False
                premise_rows.append(SynthesisPremiseCoverage(finding_id=fid,
                    candidate_id=candidate.candidate_id if candidate else None,
                    claim_result_id=claim.result_id if claim else None,
                    scientific_verdict=claim.verdict if claim and claim.verdict else "unverified",
                    scientific_reason=scientific_reason,
                    operational_state=operational_state, limitation=limitation))
                ids.append(claim.result_id if claim and claim.result_id else None)
            request = None
            key = None
            if eligible:
                request = RelationshipCandidateInput(premise_result_ids=tuple(ids), proposition=RelationshipProposition(
                    kind=prop.kind, text=prop.text, scientific_scope=prop.scientific_scope,
                    material_dimensions=prop.material_dimensions, target_dimensions=prop.target_dimensions))
                key = _digest(request)
                grouped.setdefault(key, []).append(prop.relationship_id)
            resolved.append((prop, tuple(premise_rows), eligible, key))
        result = []
        for prop, premises, eligible, key in resolved:
            candidate = registered.get(key) if key else None
            associated_item = associated.get(key) if key else None
            saved_rel = associated_item[1] if associated_item else None
            shared = tuple(item for item in grouped.get(key, ()) if item != prop.relationship_id) if key else ()
            result.append(SynthesisRelationshipCoverage(relationship_id=prop.relationship_id,
                aspect_id=prop.aspect_id, kind=prop.kind, text=prop.text, scientific_scope=prop.scientific_scope,
                material_dimensions=prop.material_dimensions, target_dimensions=prop.target_dimensions,
                premise_finding_ids=prop.premise_finding_ids, premises=premises, eligible=eligible,
                canonical_candidate_id=candidate.candidate_id if candidate else None, shared_with_relationship_ids=shared,
                relationship_result_id=associated_item[0] if associated_item else None,
                diagnostic_result_id=self._candidate_diagnostic_result(workflow, candidate.candidate_id,
                    "relationship_verification") if candidate else None,
                scientific_verdict=(saved_rel.assessment.verdict if saved_rel and not saved_rel.assessment.withheld
                    else None),
                operational_state=("completed" if saved_rel else reservation_states.get(candidate.candidate_id,
                    self._resolve_candidate_state(workflow, candidate.candidate_id,
                        "relationship_verification"))[0] if candidate else "unverified"),
                limitations=tuple(filter(None, [saved_rel.assessment.withholding_reason if saved_rel and
                    saved_rel.assessment.withheld else None, None if saved_rel else reservation_states.get(
                    candidate.candidate_id, (None, None))[1] if candidate else
                    ("relationship proposition has no supported premises" if not eligible else None)]))))
        return tuple(result)

    def _claim_binder(self, workflow):
        def bind(auth, plan):
            ids = {}
            for outcome in plan.candidate_outcomes:
                if outcome.status == "batched": ids.setdefault(outcome.batch_index, []).append(outcome.candidate.candidate_id)
            stages = tuple(WorkflowStageBinding(stage_id=verification_stage_id(b.batch_index),
                request_identity=b.request.request_identity, payload_identity=b.payload.payload_identity,
                accounting_identity=accounting_identity(b.accounting), reserved_tokens=b.accounting.total_token_reservation,
                candidate_ids=tuple(ids.get(b.batch_index, ()))) for b in plan.batches)
            existing_ids = {item["reservation_id"] for item in self.persistence.workflow_record(
                workflow.workspace_id, workflow.workflow_id)["reservations"]}
            attempt = 0
            reservation = _digest({"workflow": workflow.workflow_id, "role": "claim_verification",
                                   "authorization": auth.identity, "attempt": attempt})
            while reservation in existing_ids:
                attempt += 1
                reservation = _digest({"workflow": workflow.workflow_id, "role": "claim_verification",
                                       "authorization": auth.identity, "attempt": attempt})
            bound = reserve_workflow_operation(self.persistence, auth, workflow_id=workflow.workflow_id,
                role="claim_verification", reservation_id=reservation, stages=stages)
            bind.reservation = reservation
            return bound
        bind.reservation = None
        return bind

    def _associate_claims(self, workflow, result, reservation_id):
        if not result.operation_id: return
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        reservation = next((item for item in record["reservations"]
                            if item["reservation_id"] == reservation_id), None)
        if reservation is None or reservation["operation_id"] != result.operation_id or reservation["role"] != "claim_verification":
            raise ValueError("claim results are not owned by their exact workflow reservation and operation")
        binding_by_stage = {item["stage_id"]: set(item.get("candidate_ids", ()))
                            for item in json.loads(reservation["stage_bindings_json"])}
        for item in result.candidate_results:
            if item.result_id:
                stage_id = verification_stage_id(item.batch_index) if item.batch_index is not None else None
                if stage_id is None or item.candidate_id not in binding_by_stage.get(stage_id, set()):
                    raise ValueError("claim result candidate is outside its exact reserved verification stage")
                saved = open_saved_verification_claim(self.persistence, workflow.workspace_id, item.result_id)
                if saved.candidate.candidate_id != item.candidate_id or saved.operation_id != result.operation_id:
                    raise ValueError("claim result identity or operation differs from recovery candidate")
                self.persistence.associate_verified_workflow_result(workspace_id=workflow.workspace_id,
                    workflow_id=workflow.workflow_id, reservation_id=reservation_id, result_id=item.result_id,
                    role="claim_verification", operation_id=result.operation_id)

    def _associate_generation(self, workflow, reservation_id, result):
        if result.status != "synthesized" or not result.result_id or not result.operation_id: return None
        saved = open_saved_synthesis(self.persistence, workflow.workspace_id, result.result_id)
        res = next((x for x in self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)["reservations"]
                    if x["reservation_id"] == reservation_id), None)
        if not res or res["operation_id"] != result.operation_id: raise ValueError("generation result is not owned by exact reservation")
        self.persistence.associate_verified_workflow_result(workspace_id=workflow.workspace_id,
            workflow_id=workflow.workflow_id, reservation_id=reservation_id, result_id=result.result_id,
            role="grounded_parent", operation_id=result.operation_id)
        self._advance(workflow, "grounded_parent_available")
        self._release_eligible_reservations(workflow)
        return saved

    async def _reconcile_claims(self, workflow, record, candidates):
        candidate_by_id = {item.candidate_id: item for item in candidates}
        completed = self._associated_claims(workflow, candidates)
        blocked: dict[str, tuple[str, str | None]] = {}
        last_result = None
        known_outcomes = {item["candidate_id"]: item for item in self.persistence.workflow_candidate_outcomes(
            workflow.workspace_id, workflow.workflow_id)}
        for reservation in record["reservations"]:
            if reservation["role"] != "claim_verification" or reservation["association_kind"] != "new_execution":
                continue
            bindings = json.loads(reservation["stage_bindings_json"])
            owned = {cid for stage in bindings for cid in stage.get("candidate_ids", ())}
            if not owned.issubset(candidate_by_id):
                raise ValueError("claim reservation candidates differ from the authoritative synthesis inventory")
            if reservation["operation_id"] is None:
                # A detached reservation never owns an attempt and can be safely returned.
                self._release_unattached(workflow, reservation["reservation_id"])
                continue
            operation_id = reservation["operation_id"]
            try:
                recovered = await self.claims.recover_operation(workflow.workspace_id, operation_id,
                                                                  continue_pending=False)
                self._associate_claims(workflow, recovered, reservation["reservation_id"])
                self._record_recovered_outcomes(workflow, recovered, reservation, known_outcomes)
                last_result = recovered
            except Exception as exc:
                # Recovery failure is operationally visible; the reservation remains conservatively owned.
                reason = f"claim recovery failed: {type(exc).__name__}: {exc}"
                for cid in owned - completed.keys():
                    if self._candidate_attempted(operation_id, bindings, cid):
                        blocked[cid] = ("operational_failure", reason)
                continue
            completed.update(self._associated_claims(workflow, candidates))
            for cid in owned - completed.keys():
                status, reason = self._reservation_candidate_state(workflow, reservation, cid)
                if status is not None:
                    blocked[cid] = (status, reason)
            self._release_eligible_reservations(workflow, reservation_id=reservation["reservation_id"])

        # Recover valid result bundles already persisted to a bound stage even if recovery returned
        # no candidate row (for example after an earlier application checkpoint failure).
        for reservation in record["reservations"]:
            if reservation["role"] != "claim_verification" or not reservation["operation_id"]:
                continue
            for binding in json.loads(reservation["stage_bindings_json"]):
                for result_id in self.persistence.result_ids_for_stage(workflow.workspace_id,
                                                                         reservation["operation_id"], binding["stage_id"]):
                    try:
                        claim = open_saved_verification_claim(self.persistence, workflow.workspace_id, result_id)
                    except Exception:
                        continue  # Invalid diagnostic bundles intentionally remain operational failures.
                    expected = candidate_by_id.get(claim.candidate.candidate_id)
                    if expected is None or claim.candidate != expected or claim.candidate.candidate_id not in binding.get("candidate_ids", ()):
                        raise ValueError("persisted claim result differs from its exact reservation stage candidates")
                    if claim.candidate.candidate_id not in completed:
                        self.persistence.associate_verified_workflow_result(workspace_id=workflow.workspace_id,
                            workflow_id=workflow.workflow_id, reservation_id=reservation["reservation_id"],
                            result_id=result_id, role="claim_verification", operation_id=reservation["operation_id"])
                        completed[claim.candidate.candidate_id] = (result_id, claim.decision.verdict)
                        blocked.pop(claim.candidate.candidate_id, None)
        return completed, blocked, last_result

    def _associated_claims(self, workflow, candidates):
        candidate_by_id = {item.candidate_id: item for item in candidates}
        completed = {}
        for row in self.persistence.workflow_results(workflow.workspace_id, workflow.workflow_id,
                                                       role="claim_verification"):
            claim = open_saved_verification_claim(self.persistence, workflow.workspace_id, row["result_id"])
            expected = candidate_by_id.get(claim.candidate.candidate_id)
            if expected is None or claim.candidate != expected:
                raise ValueError("associated claim result differs from authoritative synthesis candidate")
            if claim.candidate.candidate_id in completed:
                raise ValueError("duplicate associated verification results exist for one synthesis finding")
            completed[claim.candidate.candidate_id] = (row["result_id"], claim.decision.verdict)
        return completed

    def _candidate_attempted(self, operation_id, bindings, candidate_id):
        stages = {item["stage_id"] for item in bindings if candidate_id in item.get("candidate_ids", ())}
        return any(item.stage in stages for item in self.claims.scheduler.attempts_for_operation(operation_id))

    def _reservation_candidate_state(self, workflow, reservation, candidate_id):
        if reservation["operation_id"] is None:
            if reservation["state"] == "released":
                return None, None
            return "not_attempted", "claim capacity is reserved but not attached to an operation"
        state, reason = self._resolve_candidate_state(workflow, candidate_id, "claim_verification")
        if state in {"not_attempted", "cancelled", "authorization_denied_or_unavailable"}:
            return None, None
        return state, reason

    def _record_plan_outcomes(self, workflow, plan, outcomes):
        for item in plan.candidate_outcomes:
            cid = item.candidate.candidate_id
            if cid in outcomes:
                continue
            status = item.status
            if status == "capacity_limited" or status in {"budget_limited", "request_limit", "representation_limited"}:
                state = "capacity_limited"
            elif status in {"configuration_unavailable", "incompatible_table_policies", "authorization_denied_or_unavailable"}:
                state = "authorization_denied_or_unavailable"
            elif status == "not_attempted":
                state = "not_attempted"
            else:
                continue
            self._record_outcome(workflow, outcomes, cid, state, reason="; ".join(item.reasons) or status)

    def _record_claim_result_outcomes(self, workflow, plan, result, outcomes):
        for item in result.candidate_results:
            if item.result_id or item.candidate_id in outcomes:
                continue
            state = {"not_attempted": "not_attempted", "rate_limited": "capacity_limited",
                     "cancelled": "cancelled", "outcome_unknown": "unknown_remote_outcome",
                     "execution_failed": "operational_failure", "invalid_response": "operational_failure"}.get(item.status)
            if state is None:
                continue
            stage_id = verification_stage_id(item.batch_index) if item.batch_index is not None else None
            if result.operation_id and item.status in {"execution_failed", "awaiting_persistence"}:
                durable_state = self.persistence.load_operation_state(workflow.workspace_id,
                                                                        result.operation_id).state
                if durable_state == "outcome_unknown":
                    state = "unknown_remote_outcome"
                elif stage_id is not None and not any(attempt.stage == stage_id
                        for attempt in self.claims.scheduler.attempts_for_operation(result.operation_id)):
                    state = "not_attempted"
            self._record_outcome(workflow, outcomes, item.candidate_id, state,
                operation_id=result.operation_id if stage_id else None, stage_id=stage_id,
                reason=(result.terminal_reason or "; ".join(item.reasons) or item.status))

    def _record_recovered_outcomes(self, workflow, result, reservation, outcomes):
        self._record_claim_result_outcomes(workflow, None, result, outcomes)

    def _record_outcome(self, workflow, outcomes, candidate_id, state, *, operation_id=None,
                        stage_id=None, reason=None):
        if candidate_id in outcomes:
            return
        try:
            record_candidate_execution_outcome(self.persistence, workflow, candidate_id, state,
                operation_id=operation_id, stage_id=stage_id, reason=reason)
        except Exception as exc:
            # Attempt-derived outcomes must satisfy the ledger's exact ownership proof. If that proof
            # is unavailable, retain the existing reservation/attempt as the authoritative evidence.
            logger.warning("Could not record candidate outcome %s for workflow %s", candidate_id,
                           workflow.workflow_id, exc_info=exc)
            return
        outcomes[candidate_id] = {"candidate_id": candidate_id, "execution_state": state,
                                  "operation_id": operation_id, "stage_id": stage_id, "reason": reason}

    def _release_eligible_reservations(self, workflow, *, reservation_id=None, primary_exception=None):
        record = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        for reservation in record["reservations"]:
            if reservation_id is not None and reservation["reservation_id"] != reservation_id:
                continue
            if reservation["association_kind"] != "new_execution":
                continue
            if reservation["operation_id"] is None:
                if reservation["state"] == "reserved":
                    self._release_unattached(workflow, reservation["reservation_id"], primary_exception)
                continue
            if reservation["state"] not in {"attached", "unknown"}:
                continue
            state = self.persistence.load_operation_state(workflow.workspace_id, reservation["operation_id"]).state
            if state not in {"cancelled", "revoked", "expired", "completed", "failed"}:
                continue
            if state == "outcome_unknown" or reservation["state"] == "unknown":
                continue
            # Shared persistence proves stage terminality and returns only unused stage capacity.
            try:
                self.persistence.release_terminal_workflow_reservation(workflow.workspace_id, workflow.workflow_id,
                                                                       reservation["reservation_id"])
            except Exception as cleanup:
                if primary_exception is None:
                    raise
                primary_exception.add_note(
                    f"Failed to release terminal reservation {reservation['reservation_id']}: "
                    f"{type(cleanup).__name__}: {cleanup}")

    def _parent(self, workflow, record):
        rows = self.persistence.workflow_results(workflow.workspace_id, workflow.workflow_id, role="grounded_parent")
        if len(rows) != 1: raise ValueError("workflow has no unique authoritative grounded parent")
        rid = rows[0]["result_id"]
        if workflow.original_input.get("kind") == "existing_research_synthesis" and rid != workflow.original_input.get("result_id"):
            raise ValueError("historical parent identity changed")
        saved = open_saved_synthesis(self.persistence, workflow.workspace_id, rid)
        original = workflow.original_input
        if (saved.candidate.workspace_id != workflow.workspace_id or saved.candidate.paper_ids != workflow.paper_ids or
                saved.candidate.aspect_ids != tuple(original.get("aspect_ids", ())) or
                saved.candidate.topic != original.get("topic")):
            raise ValueError("authoritative grounded parent scope differs from immutable workflow input")
        if original.get("kind") == "existing_research_synthesis" and saved.candidate.candidate_id != original.get("candidate_id"):
            raise ValueError("historical synthesis candidate identity changed")
        return rid, saved

    def _coverage(self, workflow, generation, claims, preparation_status, *, preparation=None, blocked=None):
        blocked = blocked or {}
        try: parent_id, saved = self._parent(workflow, self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id))
        except Exception:
            limitations = self._preparation_limitations(workflow, preparation)
            if generation is not None and generation.reason:
                limitations += (SynthesisCoverageLimitation(scope="workflow", category=self._limitation_category(generation.status), reason=generation.reason),)
            operational = generation.status if generation is not None else preparation_status or "unverified"
            return VerifiedSynthesisExecution(workflow_id=workflow.workflow_id, generation=generation, claims=claims,
                limitations=limitations, preparation_status=preparation.status if preparation else preparation_status,
                operational_status=operational, requested_operation_coverage="abstained" if preparation_status in
                {"insufficient_evidence", "representation_limited", "capacity_limited", "budget_limited"} else "unverified")
        authoritative_candidates = candidates_from_persisted_result(self.persistence, workflow.workspace_id, parent_id,
            "grounded_synthesis", synthesis_workflow=self.synthesis) if saved.candidate.findings else ()
        result_by_candidate = self._associated_claims(workflow, authoritative_candidates)
        positions = tuple(SynthesisPositionCoverage(paper_id=p.paper_id, aspect_id=p.aspect_id,
            position_status=p.status, finding_ids=p.finding_ids,
            limitations=(p.coverage_note,) if p.coverage_note else ()) for p in saved.candidate.positions)
        limitations = list(self._preparation_limitations(workflow, preparation))
        transient = ({item.candidate_id: item for item in claims.candidate_results}
                     if claims is not None else {})
        findings = []
        for candidate in authoritative_candidates:
            hit = result_by_candidate.get(candidate.candidate_id)
            blocked_item = blocked.get(candidate.candidate_id)
            child_item = transient.get(candidate.candidate_id)
            state, state_reason = self._resolve_candidate_state(workflow, candidate.candidate_id,
                                                                   "claim_verification")
            status = "completed" if hit else state
            if status == "unverified" and blocked_item:
                status, state_reason = blocked_item
            reason = None if hit else state_reason
            if child_item is not None and hit is None and state == "unverified":
                status = self._candidate_execution_state(child_item.status)
                reason = "; ".join(child_item.reasons) or child_item.status
            location = candidate.finding_location.split(".")
            finding_id = location[-1]
            aspect_id = location[1] if len(location) >= 4 and location[0] == "aspects" else "unknown"
            findings.append(SynthesisClaimCoverage(candidate=candidate, finding_id=finding_id, aspect_id=aspect_id,
                result_id=hit[0] if hit else None,
                diagnostic_result_id=self._candidate_diagnostic_result(workflow, candidate.candidate_id,
                    "claim_verification") or (child_item.diagnostic_result_id if child_item else None),
                verdict=hit[1] if hit else None, execution_status=status, limitation=reason))
            if reason:
                limitations.append(SynthesisCoverageLimitation(scope="finding", category=self._limitation_category(status, reason),
                    reason=reason, paper_id=candidate.paper_id, candidate_id=candidate.candidate_id))
        requested = "complete" if findings and all(x.result_id for x in findings) else "partial" if any(x.result_id for x in findings) else "abstained" if not findings else "unverified"
        operational = (claims.status if claims is not None else "completed" if requested == "complete" else
                       "partial" if requested == "partial" else "abstained" if requested == "abstained" else "unverified")
        return VerifiedSynthesisExecution(workflow_id=workflow.workflow_id, parent_result_id=parent_id,
            generation=generation, claims=claims, positions=positions, findings=tuple(findings),
            relationship_propositions=saved.candidate.relationships, limitations=tuple(limitations),
            preparation_status=preparation.status if preparation else workflow.original_input.get("preparation_status"),
            operational_status=operational, requested_operation_coverage=requested)

    def _preparation_limitations(self, workflow, preparation):
        raw = workflow.original_input or {}
        selected = preparation
        categories = (("retrieval_gaps", "retrieval"), ("representation_exclusions", "representation"),
                     ("capacity_exclusions", "capacity"), ("capacity_reasons", "budget"))
        values = []
        for key, category in categories:
            entries = tuple(getattr(selected, key, ()) or ()) if selected is not None else tuple(raw.get(key, ()))
            values.extend(SynthesisCoverageLimitation(scope="workflow", category=category, reason=str(item))
                          for item in entries)
        status = selected.status if selected is not None else raw.get("preparation_status")
        if status == "budget_limited":
            required = selected.accounting.total_token_reservation if selected and selected.accounting else raw.get("required_tokens")
            ceiling = selected.preparation_reservation_limit if selected else raw.get("preparation_reservation_limit")
            reason = (f"Grounded synthesis reservation requires {required} tokens; configured limit is {ceiling}."
                      if required is not None else
                      f"Grounded synthesis requires a reservation exceeding the configured token limit of {ceiling}.")
            values.append(SynthesisCoverageLimitation(scope="workflow", category="budget", reason=reason))
        return tuple(values)

    @staticmethod
    def _limitation_category(status, reason=""):
        normalized_reason = reason.lower()
        if "rate_limit" in normalized_reason or "rate limit" in normalized_reason:
            return "rate_limit"
        if "expiry" in normalized_reason or "expired" in normalized_reason:
            return "expiry"
        if "revok" in normalized_reason:
            return "revocation"
        if "persist" in normalized_reason or "checkpoint" in normalized_reason:
            return "persistence"
        return {"rate_limited": "rate_limit", "cancelled": "cancellation",
                "expired": "expiry", "revoked": "revocation", "outcome_unknown": "unknown_outcome",
                "unknown_remote_outcome": "unknown_outcome", "capacity_limited": "capacity",
                "authorization_denied_or_unavailable": "authorization", "operational_failure": "operation",
                "not_attempted": "operation", "execution_failed": "operation",
                "invalid_response": "operation", "persistence_failed": "persistence"}.get(status, "operation")

    @staticmethod
    def _candidate_execution_state(status):
        return {"supported": "completed", "unsupported": "completed", "insufficient_evidence": "completed",
                "rate_limited": "capacity_limited", "cancelled": "cancelled",
                "outcome_unknown": "unknown_remote_outcome", "execution_failed": "operational_failure",
                "invalid_response": "operational_failure", "awaiting_persistence": "operational_failure",
                "not_attempted": "not_attempted"}.get(status, "unverified")

    def _release_unattached(self, workflow, reservation, primary=None):
        try:
            row = next((x for x in self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)["reservations"]
                        if x["reservation_id"] == reservation), None)
            if row and row["operation_id"] is None and row["state"] == "reserved":
                self.persistence.release_unattached_workflow_reservation(workflow.workspace_id, workflow.workflow_id, reservation)
        except Exception as cleanup:
            if primary: primary.add_note(f"Reservation cleanup failed: {type(cleanup).__name__}: {cleanup}")
            else: raise

    def _advance(self, workflow, checkpoint):
        order = {x: i for i, x in enumerate(("created", "grounded_parent_available", "claim_verification_prepared", "claim_verification_complete", "relationship_verification_prepared", "relationship_verification_complete", "finalization_complete"))}
        row = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        if order[checkpoint] > order[row["checkpoint"]]:
            self.persistence.advance_verified_workflow_checkpoint(workflow.workspace_id, workflow.workflow_id, checkpoint=checkpoint)

    def build_finalization(self, workflow: VerifiedWorkflowContract | str, *,
            workspace_id: str | None = None) -> VerifiedFinalizationSnapshot:
        from scholarlens.core.verified_workflow import build_verified_finalization
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required")
            workflow = self._load(workspace_id, workflow)
        self._validate(workflow)
        return build_verified_finalization(self.persistence, workflow)

    def persist_finalization(self, workflow: VerifiedWorkflowContract | str,
            snapshot: VerifiedFinalizationSnapshot | None = None, *, workspace_id: str | None = None,
            now_utc: datetime | None = None) -> ResearchResultContract:
        from scholarlens.core.verified_workflow import persist_verified_finalization
        if isinstance(workflow, str):
            if workspace_id is None:
                raise ValueError("workspace ID is required")
            workflow = self._load(workspace_id, workflow)
        self._validate(workflow)
        return persist_verified_finalization(self.persistence, workflow, snapshot, now_utc=now_utc)

    def open_finalized(self, workspace_id: str, result_id: str) -> VerifiedFinalizationSnapshot:
        from scholarlens.core.verified_workflow import open_finalized_workflow_result
        snapshot = open_finalized_workflow_result(self.persistence, workspace_id, result_id)
        if snapshot.workflow_type != "research_synthesis":
            raise ValueError("finalized result is not research synthesis")
        return snapshot

    def _validate(self, workflow):
        row = self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
        durable = VerifiedWorkflowContract.model_validate_json(json.dumps(row["workflow_json"]))
        if durable != workflow or durable.workflow_type != "research_synthesis" or durable.original_input.get("kind") not in {"new_research_synthesis", "existing_research_synthesis"}:
            raise ValueError("verified synthesis workflow differs from durable contract")
        return durable, row

    def _load(self, workspace, workflow_id):
        row = self.persistence.workflow_record(workspace, workflow_id)
        return VerifiedWorkflowContract.model_validate_json(json.dumps(row["workflow_json"]))


__all__ = ["VerifiedSynthesisPreparation", "VerifiedSynthesisExecution", "SynthesisPositionCoverage",
           "SynthesisClaimCoverage", "SynthesisPremiseCoverage", "SynthesisRelationshipCoverage",
           "SynthesisCoverageLimitation", "VerifiedSynthesisWorkflow"]
