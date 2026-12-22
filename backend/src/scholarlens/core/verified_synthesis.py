"""Durable coordination for grounded synthesis and individual finding verification.

Relationship assessment and scientific finalization intentionally remain outside this module.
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
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, ResearchScope
from scholarlens.core.research_scheduler import OperationAuthorization
from scholarlens.core.grounded_synthesis import SynthesisRelationship
from scholarlens.core.verification_workflow import ClaimVerificationWorkflow, VerificationWorkflowResult, open_saved_verification_claim, verification_stage_id
from scholarlens.core.verified_workflow import (
    ContractVersionBinding, VerifiedWorkflowContract, WorkflowStageBinding,
    create_verified_workflow, load_verified_workflow, record_candidate_execution_outcome,
    reserve_workflow_operation, reuse_historical_result,
)
from scholarlens.storage.research import ResearchPersistence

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
                              "authorization_denied_or_unavailable", "cancelled",
                              "operational_failure", "unknown_remote_outcome", "unverified"] = "unverified"
    limitation: str | None = None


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
    limitations: tuple[SynthesisCoverageLimitation, ...] = ()
    preparation_status: str | None = None
    operational_status: str = "unverified"
    requested_operation_coverage: Literal["unverified", "complete", "partial", "abstained"] = "unverified"


class VerifiedSynthesisWorkflow:
    """Coordinates one immutable synthesis input and its individual finding work."""

    def __init__(self, *, synthesis: GroundedSynthesisWorkflow, claims: ClaimVerificationWorkflow,
                 persistence: ResearchPersistence | None = None):
        self.synthesis, self.claims = synthesis, claims
        self.persistence = persistence or synthesis.persistence
        if (claims.repository is not synthesis.repository or claims.scheduler is not synthesis.scheduler or
                synthesis.persistence.database is not self.persistence.database or
                claims.persistence.database is not self.persistence.database or
                synthesis.repository.database is not self.persistence.database):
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
            return self._coverage(workflow, result, None, None, preparation=prepared.preparation)
        return await self.verify_existing(workflow, claim_configuration_identity=claim_configuration_identity,
            limits=limits, authorization_expires_at=authorization_expires_at,
            max_claim_requests=max_claim_requests, generation=result,
            supplementary_plan=supplementary_plan, supplementary_search=supplementary_search)

    def start_existing(self, workspace_id: str, result_id: str, *, token_ceiling: int,
                       request_ceiling: int) -> VerifiedWorkflowContract:
        saved = open_saved_synthesis(self.persistence, workspace_id, result_id)
        workflow = VerifiedWorkflowContract.build(workflow_type="research_synthesis", workspace_id=workspace_id,
            paper_ids=saved.request.paper_ids, original_input={"kind": "existing_research_synthesis",
                "result_id": result_id, "candidate_id": saved.candidate.candidate_id,
                "paper_ids": list(saved.request.paper_ids), "aspect_ids": list(saved.request.aspect_ids),
                "topic": saved.request.topic},
            contract_versions=(ContractVersionBinding(name="grounded_synthesis", version="grounded-synthesis-v1"),
                               ContractVersionBinding(name="claim_verification", version="multimodal-claim-verification-v1"),
                               ContractVersionBinding(name="relationship_verification", version="multimodal-relationship-plan-v2")),
            token_ceiling=token_ceiling, request_ceiling=request_ceiling)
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
        return self._coverage(workflow, generation, result_for_return,
                              preparation_status=None, blocked=blocked)

    async def recover_child(self, workflow: VerifiedWorkflowContract | str, *, workspace_id: str | None = None,
                            operation_id: str, role: Literal["grounded_generation", "claim_verification"],
                            continue_pending: bool = False):
        if role == "grounded_generation" and continue_pending:
            raise ValueError("grounded generation cannot continue pending work during recovery")
        if isinstance(workflow, str):
            if workspace_id is None: raise ValueError("workspace ID is required")
            workflow = self._load(workspace_id, workflow)
        workflow, record = self._validate(workflow)
        res = next((x for x in record["reservations"] if x["operation_id"] == operation_id and x["role"] == role), None)
        if res is None: raise ValueError("operation is not owned by this workflow and role")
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
        operation_id = reservation["operation_id"]
        bindings = json.loads(reservation["stage_bindings_json"])
        stages = [item for item in bindings if candidate_id in item.get("candidate_ids", ())]
        if not stages:
            raise ValueError("candidate is not bound to inspected claim reservation")
        attempted = self._candidate_attempted(operation_id, bindings, candidate_id)
        op_state = self.persistence.load_operation_state(workflow.workspace_id, operation_id).state
        if attempted:
            if op_state == "outcome_unknown": return "unknown_remote_outcome", "remote verification outcome is unknown"
            if op_state in {"cancelled", "revoked", "expired"}: return "cancelled", f"operation {op_state} after attempt"
            return "operational_failure", "claim verification was attempted but produced no valid associated result"
        if op_state in {"cancelled", "revoked", "expired"}:
            return None, None  # terminal zero-attempt stage is released below and may be planned again
        if op_state in {"completed", "failed"}:
            return None, None
        return "not_attempted", "an attached claim operation already owns this unattempted candidate"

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
        diagnostic_by_candidate = {}
        for reservation in self.persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)["reservations"]:
            if reservation["role"] != "claim_verification" or not reservation["operation_id"]:
                continue
            for binding in json.loads(reservation["stage_bindings_json"]):
                for result_id in self.persistence.result_ids_for_stage(workflow.workspace_id,
                        reservation["operation_id"], binding["stage_id"]):
                    record, _provenance = self.persistence.load_result(workflow.workspace_id, result_id)
                    if record.application_validation == "invalid" and record.transport_outcome == "succeeded":
                        for candidate_id in binding.get("candidate_ids", ()):
                            diagnostic_by_candidate.setdefault(candidate_id, result_id)
        positions = tuple(SynthesisPositionCoverage(paper_id=p.paper_id, aspect_id=p.aspect_id,
            position_status=p.status, finding_ids=p.finding_ids,
            limitations=(p.coverage_note,) if p.coverage_note else ()) for p in saved.candidate.positions)
        limitations = list(self._preparation_limitations(workflow, preparation))
        outcomes = {item["candidate_id"]: item for item in self.persistence.workflow_candidate_outcomes(
            workflow.workspace_id, workflow.workflow_id)}
        transient = ({item.candidate_id: item for item in claims.candidate_results}
                     if claims is not None else {})
        findings = []
        for candidate in authoritative_candidates:
            hit = result_by_candidate.get(candidate.candidate_id)
            outcome = outcomes.get(candidate.candidate_id)
            blocked_item = blocked.get(candidate.candidate_id)
            child_item = transient.get(candidate.candidate_id)
            status = ("completed" if hit else blocked_item[0] if blocked_item else
                      outcome["execution_state"] if outcome else
                      self._candidate_execution_state(child_item.status) if child_item else "unverified")
            reason = (None if hit else blocked_item[1] if blocked_item else outcome.get("reason") if outcome else
                      "; ".join(child_item.reasons) or child_item.status if child_item else None)
            location = candidate.finding_location.split(".")
            finding_id = location[-1]
            aspect_id = location[1] if len(location) >= 4 and location[0] == "aspects" else "unknown"
            findings.append(SynthesisClaimCoverage(candidate=candidate, finding_id=finding_id, aspect_id=aspect_id,
                result_id=hit[0] if hit else None,
                diagnostic_result_id=(child_item.diagnostic_result_id if child_item else None) or
                                     diagnostic_by_candidate.get(candidate.candidate_id),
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
           "SynthesisClaimCoverage", "SynthesisCoverageLimitation", "VerifiedSynthesisWorkflow"]
