"""Shared durable coordination and deterministic verified-result finalization."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field, model_validator

from scholarlens.core.evidence import StrictRecord
from scholarlens.core.research_scheduler import OperationAuthorization
from scholarlens.core.claim_verification import VerificationCandidate, candidates_from_persisted_result
from scholarlens.core.verification_workflow import (
    SavedVerificationClaim,
    open_saved_verification_claim,
    open_supported_verification_premise,
)
from scholarlens.core.relationship_workflow import (
    SavedRelationshipAssessment,
    open_saved_relationship_assessment,
    open_supported_relationship_assessment,
)
from scholarlens.core.relationship_verification import RelationshipCandidate
from scholarlens.storage.research import (
    PersistenceValidationError,
    ResearchPersistence,
    ResearchAuthorizationContract,
    ResearchResultContract,
    ResearchResultDependency,
    ResearchResultProvenance,
    deserialize_binary_record,
)

WORKFLOW_CONTRACT_VERSION = "verified-workflow-v1"
LEGACY_FINALIZATION_CONTRACT_VERSION = "verified-finalization-v1"
FINALIZATION_CONTRACT_VERSION = "verified-finalization-v2"


def _digest(value: object) -> str:
    def normalize(item):
        if hasattr(item, "model_dump"):
            return normalize(item.model_dump(mode="json"))
        if isinstance(item, dict):
            return {str(k): normalize(v) for k, v in item.items()}
        if isinstance(item, (tuple, list)):
            return [normalize(v) for v in item]
        return item
    return hashlib.sha256(json.dumps(normalize(value), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _same_canonical_value(left: object, right: object) -> bool:
    """Compare JSON contracts independent of Python tuple/list decoding details."""
    return _digest(left) == _digest(right)


def _snapshot_semantic_identity(snapshot: "VerifiedFinalizationSnapshot") -> str:
    claim_results = tuple((item.candidate.candidate_id, item.claim_result_id,
        item.scientific_outcome, item.execution_state, item.eligible_for_conclusion)
        if snapshot.contract_version == LEGACY_FINALIZATION_CONTRACT_VERSION else
        (item.candidate.candidate_id, item.claim_result_id, item.scientific_outcome,
         item.execution_state, item.execution_evidence, item.eligible_for_conclusion)
        for item in snapshot.finding_coverage)
    relationship_results = tuple((item.candidate.candidate_id, item.result_id,
        item.scientific_outcome, item.execution_state, item.eligible_for_conclusion)
        if snapshot.contract_version == LEGACY_FINALIZATION_CONTRACT_VERSION else
        (item.candidate.candidate_id, item.result_id, item.scientific_outcome,
         item.execution_state, item.execution_evidence, item.eligible_for_conclusion)
        for item in snapshot.relationship_coverage)
    return _digest({"contract_version": snapshot.contract_version,
        "workflow_id": snapshot.workflow_id, "workflow_type": snapshot.workflow_type,
        "workspace_id": snapshot.workspace_id, "paper_ids": snapshot.paper_ids,
        "verification_scope": snapshot.verification_scope,
        "requested_operation_coverage": snapshot.requested_operation_coverage,
        "parent_result_ids": snapshot.parent_result_ids, "candidates": snapshot.candidates,
        "claim_results": claim_results,
        "relationships": relationship_results,
        "eligible_findings": tuple((item.candidate.candidate_id, item.claim_result_id)
            for item in snapshot.findings),
        "eligible_relationships": tuple((item.candidate.candidate_id, item.result_id,
            item.premise_claim_result_ids) for item in snapshot.relationships)})


def finalization_dependencies(snapshot: "VerifiedFinalizationSnapshot", result_id: str
        ) -> tuple[ResearchResultDependency, ...]:
    """Canonical exact result dependency set for one immutable finalization snapshot."""
    dependencies: list[ResearchResultDependency] = []
    seen: set[tuple[str, str]] = set()
    references: list[tuple[str, str]] = [(item, "candidate_input") for item in snapshot.parent_result_ids]
    references.extend((item.claim_result_id, "required_premise" if item.eligible_for_conclusion else "coverage_record")
        for item in snapshot.finding_coverage if item.claim_result_id)
    references.extend((item.result_id, "required_premise" if item.eligible_for_conclusion else "coverage_record")
        for item in snapshot.relationship_coverage if item.result_id)
    references.extend((premise_id, "required_premise") for item in snapshot.relationships
        for premise_id in item.premise_claim_result_ids)
    for target_id, role in references:
        key = (target_id, role)
        if key in seen:
            continue
        seen.add(key)
        dependencies.append(ResearchResultDependency.build(workspace_id=snapshot.workspace_id,
            result_id=result_id, dependency_number=len(dependencies), dependency_kind="result",
            dependency_role=role, target_result_id=target_id))
    return tuple(dependencies)


class ContractVersionBinding(StrictRecord):
    name: str = Field(min_length=1)
    version: str = Field(min_length=1)


class VerifiedWorkflowContract(StrictRecord):
    """Immutable identity and workflow-wide ceilings for one verified research flow."""
    contract_version: Literal["verified-workflow-v1"] = WORKFLOW_CONTRACT_VERSION
    workflow_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow_type: Literal["verified_qa", "verified_analysis", "research_synthesis"]
    workspace_id: str = Field(min_length=1)
    paper_ids: tuple[str, ...] = Field(min_length=1, max_length=5)
    original_input_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    original_input: Any | None = None
    contract_versions: tuple[ContractVersionBinding, ...] = Field(min_length=1)
    token_ceiling: int = Field(gt=0)
    request_ceiling: int = Field(gt=0)

    @model_validator(mode="after")
    def identity_and_scope(self):
        if len(set(self.paper_ids)) != len(self.paper_ids) or len({item.name for item in self.contract_versions}) != len(self.contract_versions):
            raise ValueError("workflow scope and contract bindings must be unique")
        if self.original_input is not None and _digest(self.original_input) != self.original_input_identity:
            raise ValueError("workflow original input differs from its durable identity")
        expected = _digest({"contract_version": self.contract_version, "workflow_type": self.workflow_type,
            "workspace_id": self.workspace_id, "paper_ids": self.paper_ids,
            "original_input_identity": self.original_input_identity,
            "contract_versions": self.contract_versions})
        if self.workflow_id != expected:
            raise ValueError("workflow identity does not bind its exact source contract")
        return self

    @classmethod
    def build(cls, *, workflow_type: str, workspace_id: str, paper_ids: tuple[str, ...],
              original_input: object, contract_versions: tuple[ContractVersionBinding, ...],
              token_ceiling: int, request_ceiling: int) -> "VerifiedWorkflowContract":
        input_identity = _digest(original_input)
        identity = _digest({"contract_version": WORKFLOW_CONTRACT_VERSION, "workflow_type": workflow_type,
            "workspace_id": workspace_id, "paper_ids": paper_ids,
            "original_input_identity": input_identity, "contract_versions": contract_versions})
        return cls(workflow_id=identity, workflow_type=workflow_type, workspace_id=workspace_id,
            paper_ids=paper_ids, original_input_identity=input_identity, contract_versions=contract_versions,
            original_input=original_input, token_ceiling=token_ceiling, request_ceiling=request_ceiling)


class WorkflowStageBinding(StrictRecord):
    stage_id: str
    request_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    reserved_tokens: int = Field(gt=0)
    candidate_ids: tuple[str, ...] = ()


class WorkflowOperationBinding(StrictRecord):
    workflow_id: str
    reservation_id: str
    role: Literal["grounded_generation", "claim_verification", "relationship_verification"]


class WorkflowBudgetSnapshot(StrictRecord):
    token_ceiling: int
    tokens_reserved: int
    tokens_consumed: int
    request_ceiling: int
    requests_reserved: int
    request_attempts: int
    budget_overrun: bool

    @model_validator(mode="after")
    def within_ceiling(self):
        if not self.budget_overrun and (self.tokens_reserved + self.tokens_consumed > self.token_ceiling or
                self.requests_reserved + self.request_attempts > self.request_ceiling):
            raise ValueError("workflow budget counters exceed approved ceilings")
        return self


class WorkflowExecutionState(StrictRecord):
    workflow_id: str
    state: Literal["active", "partial", "finalized", "abstained", "failed", "cancelled"]
    checkpoint: Literal["created", "grounded_parent_available", "claim_verification_prepared",
        "claim_verification_complete", "relationship_verification_prepared",
        "relationship_verification_complete", "finalization_complete"]
    state_version: int = Field(ge=1)
    budget: WorkflowBudgetSnapshot
    operation_ids: tuple[str, ...]
    parent_result_ids: tuple[str, ...]
    claim_result_ids: tuple[str, ...]
    relationship_result_ids: tuple[str, ...]
    finalized_result_ids: tuple[str, ...]


class WorkflowParentRef(StrictRecord):
    result_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow: Literal["grounded_qa", "structured_analysis"]


class ExecutionAttemptEvidence(StrictRecord):
    attempt_id: str
    request_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    estimated_reserved_tokens: int = Field(gt=0)
    outcome: Literal["in_flight", "provider_rejected", "rate_limited", "response_unusable",
        "succeeded", "outcome_unknown"]
    durable_outcome: str | None = None


class CandidateExecutionEvidence(StrictRecord):
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_state: Literal["not_attempted", "capacity_limited", "authorization_denied_or_unavailable",
        "cancelled", "operational_failure", "unknown_remote_outcome"]
    source: Literal["none", "reservation", "explicit_outcome"]
    reservation_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    operation_id: str | None = None
    stage_id: str | None = None
    authorization_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    stage_binding_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    reservation_state_at_finalization: str | None = None
    operation_state_at_finalization: str | None = None
    stage_state_at_finalization: str | None = None
    attempts: tuple[ExecutionAttemptEvidence, ...] = ()
    explicit_reason: str | None = None

    @model_validator(mode="after")
    def evidence_shape(self):
        if self.source == "none" and any((self.reservation_id, self.operation_id, self.stage_id,
                self.authorization_identity, self.stage_binding_identity, self.attempts, self.explicit_reason)):
            raise ValueError("unreserved execution evidence cannot invent operation records")
        if self.source == "reservation" and (self.reservation_id is None or self.stage_id is None or
                self.stage_binding_identity is None):
            raise ValueError("reserved execution evidence must bind its exact reservation and stage")
        if (self.operation_id is None) != (self.authorization_identity is None):
            raise ValueError("execution evidence operation and authorization identities must be paired")
        if self.source == "explicit_outcome" and self.operation_id is not None and (
                self.reservation_id is None or self.stage_id is None or self.stage_binding_identity is None):
            raise ValueError("bound explicit outcome must include its exact reserved stage evidence")
        return self


class FinalizationCoverage(StrictRecord):
    candidate: VerificationCandidate
    claim_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    scientific_outcome: Literal["supported", "unsupported", "insufficient_evidence", "unverified"]
    execution_state: Literal["completed", "not_attempted", "capacity_limited", "authorization_denied_or_unavailable",
        "cancelled", "operational_failure", "unknown_remote_outcome"]
    execution_evidence: CandidateExecutionEvidence | None = None
    eligible_for_conclusion: bool

    @model_validator(mode="after")
    def eligibility_shape(self):
        if self.eligible_for_conclusion and (self.claim_result_id is None or
                self.scientific_outcome != "supported" or self.execution_state != "completed"):
            raise ValueError("claim coverage eligibility disagrees with its authoritative outcome")
        return self


class FinalizedFinding(StrictRecord):
    candidate: VerificationCandidate
    claim_result_id: str
    claim: SavedVerificationClaim


class FinalizedRelationship(StrictRecord):
    candidate: RelationshipCandidate
    result_id: str
    assessment: SavedRelationshipAssessment
    premise_claim_result_ids: tuple[str, ...]


class RelationshipCoverage(StrictRecord):
    candidate: RelationshipCandidate
    result_id: str | None = None
    scientific_outcome: Literal["supported", "unsupported", "insufficient_evidence", "withheld", "unverified"]
    execution_state: Literal["completed", "not_attempted", "capacity_limited", "authorization_denied_or_unavailable",
        "cancelled", "operational_failure", "unknown_remote_outcome"]
    execution_evidence: CandidateExecutionEvidence | None = None
    eligible_for_conclusion: bool


class VerifiedFinalizationSnapshot(StrictRecord):
    contract_version: Literal["verified-finalization-v1", "verified-finalization-v2"] = FINALIZATION_CONTRACT_VERSION
    semantic_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow_type: Literal["verified_qa", "verified_analysis", "research_synthesis"]
    workspace_id: str
    paper_ids: tuple[str, ...]
    verification_scope: Literal["available_candidates_only"] = "available_candidates_only"
    requested_operation_coverage: Literal["not_assessed"] = "not_assessed"
    parent_result_ids: tuple[str, ...]
    candidates: tuple[VerificationCandidate, ...]
    findings: tuple[FinalizedFinding, ...]
    relationships: tuple[FinalizedRelationship, ...]
    finding_coverage: tuple[FinalizationCoverage, ...]
    relationship_coverage: tuple[RelationshipCoverage, ...]
    status: Literal["complete", "partial", "abstained"]
    semantic_status: Literal["supported", "insufficient"]

    @model_validator(mode="after")
    def validate_coverage(self):
        if tuple(item.candidate.candidate_id for item in self.finding_coverage) != tuple(item.candidate_id for item in self.candidates):
            raise ValueError("finalization must preserve the complete authoritative candidate inventory")
        eligible = {item.candidate.candidate_id for item in self.finding_coverage if item.eligible_for_conclusion}
        if eligible != {item.candidate.candidate_id for item in self.findings}:
            raise ValueError("finalized findings disagree with full candidate coverage")
        if (not self.findings and not self.relationships) != (self.status == "abstained"):
            raise ValueError("finalization abstention must match eligible conclusion presence")
        if self.semantic_status != ("supported" if self.findings or self.relationships else "insufficient"):
            raise ValueError("finalized semantic status disagrees with eligible conclusions")
        if self.contract_version == FINALIZATION_CONTRACT_VERSION:
            if any(item.claim_result_id is None and item.execution_evidence is None
                    for item in self.finding_coverage):
                raise ValueError("v2 missing-claim coverage requires revision-specific execution evidence")
            if any(item.result_id is None and item.execution_evidence is None
                    for item in self.relationship_coverage):
                raise ValueError("v2 missing-relationship coverage requires revision-specific execution evidence")
        return self


def create_verified_workflow(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract) -> WorkflowExecutionState:
    persistence.create_verified_workflow(workflow)
    return load_verified_workflow(persistence, workflow.workspace_id, workflow.workflow_id)


def reserve_workflow_operation(persistence: ResearchPersistence, authorization: OperationAuthorization,
        *, workflow_id: str, role: Literal["grounded_generation", "claim_verification", "relationship_verification"],
        reservation_id: str, stages: tuple[WorkflowStageBinding, ...]) -> OperationAuthorization:
    """Reserve exact planned requests before scheduler consent and authorization."""
    record = persistence.workflow_record(authorization.workspace_id, workflow_id)
    contract = VerifiedWorkflowContract.model_validate_json(json.dumps(record["workflow_json"]))
    checked = tuple(WorkflowStageBinding.model_validate(item.model_dump(mode="python")) for item in stages)
    if authorization.workflow_id is not None or authorization.workflow_reservation_id is not None:
        raise ValueError("authorization is already bound to a workflow")
    if authorization.workspace_id != contract.workspace_id or any(p not in contract.paper_ids for p in authorization.paper_ids):
        raise ValueError("child authorization is outside the durable workflow scope")
    if len(checked) != len(authorization.stages) or {item.stage_id for item in checked} != {item.stage for item in authorization.stages}:
        raise ValueError("reservation must bind every exact child authorization stage")
    for binding in checked:
        permission = next(item for item in authorization.stages if item.stage == binding.stage_id)
        if (permission.initial_request_identity, permission.initial_payload_identity) != (binding.request_identity, binding.payload_identity):
            raise ValueError("workflow reservation request differs from exact scheduler authorization")
    if sum(item.reserved_tokens for item in checked) > authorization.max_reserved_tokens:
        raise ValueError("exact child requests exceed their scheduler token ceiling")
    persistence.reserve_verified_workflow_child(workspace_id=contract.workspace_id, workflow_id=workflow_id,
        reservation_id=reservation_id, role=role, purpose=authorization.purpose,
        paper_ids=authorization.paper_ids, stage_bindings=tuple(item.model_dump(mode="json") for item in checked))
    return OperationAuthorization.model_validate(authorization.model_dump(mode="python") | {
        "workflow_id": workflow_id, "workflow_reservation_id": reservation_id, "workflow_role": role})


def reuse_historical_result(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        *, result_id: str, workflow_kind: Literal["grounded_qa", "structured_analysis"],
        role: str, reservation_id: str, reopen) -> Any:
    """Associate an explicitly reopened history item without charging current-workflow inference budget."""
    reopened = reopen(workflow.workspace_id, result_id)
    if getattr(reopened, "result_id", None) != result_id:
        raise ValueError("historical workflow result did not authoritatively reopen under the requested identity")
    persistence.bind_historical_workflow_result(workspace_id=workflow.workspace_id,
        workflow_id=workflow.workflow_id, reservation_id=reservation_id, result_id=result_id,
        role=role, paper_ids=workflow.paper_ids)
    return reopened


def register_relationship_proposition(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        candidate: RelationshipCandidate) -> None:
    """Register one explicit Phase 6C.2 proposition after authoritatively reopening every premise."""
    if candidate.workspace_id != workflow.workspace_id or not set(candidate.paper_ids).issubset(workflow.paper_ids):
        raise ValueError("relationship proposition is outside the verified workflow scope")
    if len({item.paper_id for item in candidate.premises}) != len(candidate.premises):
        raise ValueError("relationship propositions require distinct-paper premises")
    for premise in candidate.premises:
        claim = open_supported_verification_premise(persistence, workflow.workspace_id, premise.result_id)
        if (claim.candidate.candidate_id, claim.decision.decision_id, claim.candidate.paper_id,
                claim.candidate.original_text, claim.candidate.scientific_conditions,
                claim.candidate.relevant_limitations, claim.batch_identity,
                claim.manifest_id) != (premise.candidate_id, premise.decision_id,
                premise.paper_id, premise.finding, premise.conditions, premise.limitations,
                premise.parent_batch_identity, premise.parent_manifest_id):
            raise ValueError("relationship premise differs from its authoritative supported claim")
    persistence.register_workflow_relationship_candidate(workspace_id=workflow.workspace_id,
        workflow_id=workflow.workflow_id, candidate=candidate)


def record_candidate_execution_outcome(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        candidate_id: str, execution_state: Literal["not_attempted", "capacity_limited",
            "authorization_denied_or_unavailable", "cancelled", "operational_failure", "unknown_remote_outcome"],
        *, operation_id: str | None = None, stage_id: str | None = None, reason: str | None = None) -> None:
    """Record non-scientific execution coverage only for an authoritative persisted candidate."""
    _parents, candidates, _data = _authoritative_inventory(persistence, workflow)
    if candidate_id not in {item.candidate_id for item in candidates}:
        raise ValueError("candidate execution outcome is outside the authoritative original inventory")
    persistence.record_workflow_candidate_outcome(workspace_id=workflow.workspace_id,
        workflow_id=workflow.workflow_id, candidate_id=candidate_id, execution_state=execution_state,
        operation_id=operation_id, stage_id=stage_id, reason=reason)


def load_verified_workflow(persistence: ResearchPersistence, workspace_id: str, workflow_id: str) -> WorkflowExecutionState:
    record = persistence.workflow_record(workspace_id, workflow_id)
    contract = VerifiedWorkflowContract.model_validate_json(json.dumps(record["workflow_json"]))
    reservations = record["reservations"]
    ops = tuple(sorted({item["operation_id"] for item in reservations if item["operation_id"] is not None}))
    result_rows = persistence.workflow_results(workspace_id, workflow_id)
    ids = lambda role: tuple(item["result_id"] for item in result_rows if item["role"] == role)
    finalized = []
    with persistence.database.connection() as connection:
        finalized = [row[0] for row in connection.execute("SELECT result_id FROM research_workflow_finalizations WHERE workspace_id=? AND workflow_id=? ORDER BY revision",
            (workspace_id, workflow_id)).fetchall()]
    return WorkflowExecutionState(workflow_id=workflow_id, state=record["state"], checkpoint=record["checkpoint"],
        state_version=record["state_version"], budget=WorkflowBudgetSnapshot(token_ceiling=record["token_ceiling"],
            tokens_reserved=record["tokens_reserved"], tokens_consumed=record["tokens_consumed"],
            request_ceiling=record["request_ceiling"], requests_reserved=record["requests_reserved"],
            request_attempts=record["request_attempts"], budget_overrun=bool(record["budget_overrun"])),
        operation_ids=ops, parent_result_ids=tuple(sorted(set(ids("grounded_parent") + ids("analysis_group")))),
        claim_result_ids=ids("claim_verification"), relationship_result_ids=ids("relationship_verification"),
        finalized_result_ids=tuple(finalized))


def _authoritative_inventory(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        *, qa_workflow=None, analysis_workflow=None,
        parent_result_ids: tuple[str, ...] | None = None,
        validate_current_execution_outcomes: bool = True) -> tuple[tuple[str, ...], tuple[VerificationCandidate, ...], dict[str, Any]]:
    role = "grounded_parent" if workflow.workflow_type == "verified_qa" else "analysis_group"
    associated_rows = persistence.workflow_results(workflow.workspace_id, workflow.workflow_id, role=role)
    if parent_result_ids is None:
        parent_rows = associated_rows
    else:
        by_id = {item["result_id"]: item for item in associated_rows}
        if len(set(parent_result_ids)) != len(parent_result_ids) or any(item not in by_id for item in parent_result_ids):
            raise ValueError("historical finalization parent association is missing or duplicated")
        parent_rows = tuple(by_id[item] for item in parent_result_ids)
    if not parent_rows:
        raise ValueError("verified workflow has no durably associated grounded parent results")
    parent_ids = tuple(row["result_id"] for row in parent_rows)
    contract_versions = {item.name: item.version for item in workflow.contract_versions}
    if workflow.original_input is None or not isinstance(workflow.original_input, dict):
        raise ValueError("verified workflow lacks its immutable structured original input")
    if workflow.workflow_type == "verified_qa":
        if contract_versions.get("grounded_qa") != "grounded-qa-v1":
            raise ValueError("Q&A parent contract version differs from workflow identity")
        if not isinstance(workflow.original_input.get("question"), str) or not isinstance(workflow.original_input.get("task_kind"), str):
            raise ValueError("verified Q&A original input must bind question and task kind")
    else:
        if contract_versions.get("structured_analysis") != "structured-paper-analysis-v1":
            raise ValueError("analysis parent contract version differs from workflow identity")
        if (tuple(workflow.original_input.get("paper_ids", ())) != workflow.paper_ids or
                not isinstance(workflow.original_input.get("group_names"), (tuple, list)) or
                not workflow.original_input["group_names"] or
                len(set(workflow.original_input["group_names"])) != len(workflow.original_input["group_names"])):
            raise ValueError("verified analysis original input must bind exact papers and groups")
    candidates: list[VerificationCandidate] = []
    parent_data: dict[str, Any] = {}
    for result_id in parent_ids:
        assoc = next(row for row in parent_rows if row["result_id"] == result_id)
        result, _provenance = persistence.load_result(workflow.workspace_id, result_id)
        reservation = next((item for item in persistence.workflow_record(workflow.workspace_id,
            workflow.workflow_id)["reservations"] if item["reservation_id"] == assoc["reservation_id"]), None)
        if reservation is None or reservation["association_kind"] != assoc["association_kind"]:
            raise ValueError("parent result association lacks its exact workflow reservation")
        expected_reservation_role = "grounded_generation" if role in {"grounded_parent", "analysis_group"} else role
        if reservation["role"] != expected_reservation_role:
            raise ValueError("parent result reservation role is incompatible")
        if assoc["association_kind"] == "new_execution":
            if assoc["operation_id"] != result.operation_id or reservation["operation_id"] != result.operation_id:
                raise ValueError("new parent result is not owned by its exact child operation")
        elif assoc["association_kind"] == "historical_reuse":
            if assoc["operation_id"] is not None or reservation["association_kind"] != "historical_reuse":
                raise ValueError("historical parent association has an incompatible operation binding")
        else:
            raise ValueError("parent result association kind is unsupported")
        if workflow.workflow_type == "verified_qa":
            from scholarlens.core.grounded_qa import open_saved_answer
            saved = (qa_workflow.open_saved_answer(workflow.workspace_id, result_id) if qa_workflow is not None
                else open_saved_answer(persistence, workflow.workspace_id, result_id))
            if saved.answer is None:
                raise ValueError("grounded Q&A parent did not reopen with an answer")
            answer = saved.answer
            if (not isinstance(result.result, dict) or result.result.get("contract_version") != "grounded-qa-v1" or
                    answer.workspace_id != workflow.workspace_id or answer.paper_ids != workflow.paper_ids or
                    answer.question != workflow.original_input["question"] or
                    answer.task_kind != workflow.original_input["task_kind"]):
                raise ValueError("grounded Q&A parent is incompatible with the workflow input or scope")
            parent_data[result_id] = saved.answer
            if not saved.answer.findings:
                continue
            candidates.extend(candidates_from_persisted_result(persistence, workflow.workspace_id,
                result_id, "grounded_qa", qa_workflow=qa_workflow))
        else:
            from scholarlens.core.analysis_workflow import open_saved_analysis_group
            saved = (analysis_workflow.open_saved_group(workflow.workspace_id, result_id) if analysis_workflow is not None
                else open_saved_analysis_group(persistence, workflow.workspace_id, result_id))
            parent_data[result_id] = saved
            if (saved.result.contract_version != "structured-paper-analysis-v1" or
                    saved.paper_id not in workflow.paper_ids or
                    saved.group_name not in workflow.original_input["group_names"]):
                raise ValueError("analysis parent is incompatible with the workflow input or scope")
            if not any(field.findings for field in saved.result.fields.values()):
                continue
            candidates.extend(candidates_from_persisted_result(persistence, workflow.workspace_id,
                result_id, "structured_analysis", analysis_workflow=analysis_workflow))
    if len({item.candidate_id for item in candidates}) != len(candidates):
        raise ValueError("authoritative parent results contain duplicate candidate identities")
    if workflow.workflow_type == "verified_analysis":
        group_order = {name: index for index, name in enumerate(workflow.original_input["group_names"])}
        paper_order = {name: index for index, name in enumerate(workflow.paper_ids)}
        parent_ids = tuple(sorted(parent_ids, key=lambda result_id: (
            paper_order[parent_data[result_id].paper_id], group_order[parent_data[result_id].group_name])))
        parent_order = {result_id: index for index, result_id in enumerate(parent_ids)}
        original_order = {item.candidate_id: index for index, item in enumerate(candidates)}
        candidates.sort(key=lambda item: (parent_order[item.parent_result_id], original_order[item.candidate_id]))
    if any(item.workspace_id != workflow.workspace_id or item.paper_id not in workflow.paper_ids for item in candidates):
        raise ValueError("reopened candidate inventory is outside workflow scope")
    if validate_current_execution_outcomes:
        candidate_ids = {item.candidate_id for item in candidates}
        outcome_records = persistence.workflow_candidate_outcomes(workflow.workspace_id, workflow.workflow_id)
        if {item["candidate_id"] for item in outcome_records} - candidate_ids:
            raise ValueError("workflow execution coverage contains a candidate outside its reopened parent results")
        for item in outcome_records:
            persistence.validate_workflow_candidate_outcome_record(workspace_id=workflow.workspace_id,
                workflow_id=workflow.workflow_id, candidate_id=item["candidate_id"],
                execution_state=item["execution_state"], operation_id=item["operation_id"],
                stage_id=item["stage_id"])
    return parent_ids, tuple(candidates), parent_data


def _resolve_candidate_execution(persistence: ResearchPersistence, workflow_id: str,
        workspace_id: str, candidate_id: str, role: Literal["claim_verification", "relationship_verification"]
        ) -> CandidateExecutionEvidence:
    """Resolve one candidate only from its exact reservation stage and immutable attempts."""
    with persistence.database.connection() as connection:
        explicit = connection.execute("SELECT execution_state,operation_id,stage_id,reason FROM research_workflow_candidate_outcomes WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
            (workspace_id, workflow_id, candidate_id)).fetchone()
        if explicit is not None:
            persistence.validate_workflow_candidate_outcome_record(workspace_id=workspace_id,
                workflow_id=workflow_id, candidate_id=candidate_id,
                execution_state=explicit["execution_state"], operation_id=explicit["operation_id"],
                stage_id=explicit["stage_id"])
        reservations = connection.execute("SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND role=? AND association_kind='new_execution' ORDER BY reservation_id",
            (workspace_id, workflow_id, role)).fetchall()
        matching = []
        for reservation in reservations:
            bindings = json.loads(reservation["stage_bindings_json"])
            if not isinstance(bindings, list):
                raise PersistenceValidationError("workflow reservation has incompatible stage bindings")
            for binding in bindings:
                if candidate_id in binding.get("candidate_ids", ()):
                    matching.append((reservation, binding))
        if len(matching) > 1:
            raise PersistenceValidationError("candidate execution is ambiguously bound to multiple reservation stages")
        if explicit is not None and explicit["operation_id"] is not None:
            if not matching or (matching[0][0]["operation_id"], matching[0][1]["stage_id"]) != (
                    explicit["operation_id"], explicit["stage_id"]):
                raise PersistenceValidationError("explicit candidate outcome is bound to a different reservation stage")
        if explicit is not None and explicit["operation_id"] is None and not matching:
            is_relationship = connection.execute("SELECT 1 FROM research_workflow_relationship_candidates WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
                (workspace_id, workflow_id, candidate_id)).fetchone() is not None
            if is_relationship != (role == "relationship_verification"):
                raise PersistenceValidationError("explicit candidate outcome role is incompatible with candidate type")
            return CandidateExecutionEvidence(candidate_id=candidate_id,
                execution_state=explicit["execution_state"], source="explicit_outcome",
                explicit_reason=explicit["reason"])
        if not matching:
            if explicit is not None:
                raise PersistenceValidationError("explicit candidate outcome reservation is absent from durable workflow")
            return CandidateExecutionEvidence(candidate_id=candidate_id, execution_state="not_attempted", source="none")
        reservation, binding = matching[0]
        operation_id = reservation["operation_id"]
        reservation_id = reservation["reservation_id"]
        operation_state = None
        stage_state = None
        authorization_identity = None
        attempts: list[ExecutionAttemptEvidence] = []
        if operation_id is None:
            if reservation["state"] == "released":
                state = "authorization_denied_or_unavailable"
            elif reservation["state"] == "reserved":
                state = "not_attempted"
            else:
                raise PersistenceValidationError("unattached candidate reservation has an incompatible state")
        else:
            op = connection.execute("SELECT o.authorization_id,a.authorization_json,s.state FROM research_operations o "
                "JOIN research_authorizations a ON a.workspace_id=o.workspace_id AND a.authorization_id=o.authorization_id "
                "LEFT JOIN research_operation_state s ON s.workspace_id=o.workspace_id AND s.operation_id=o.operation_id "
                "WHERE o.workspace_id=? AND o.operation_id=?", (workspace_id, operation_id)).fetchone()
            stage = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                (workspace_id, operation_id, binding["stage_id"])).fetchone()
            if op is None or stage is None:
                raise PersistenceValidationError("candidate reservation references a missing operation or stage")
            authorization = deserialize_binary_record(op["authorization_json"], ResearchAuthorizationContract)
            if (authorization.workflow_id != workflow_id or authorization.workflow_role != role or
                    authorization.workflow_reservation_id != reservation_id or
                    authorization.purpose != reservation["purpose"] or binding["stage_id"] not in
                    {item.stage for item in authorization.stages}):
                raise PersistenceValidationError("candidate reservation authorization is incompatible")
            authorization_identity = authorization.authorization_identity
            operation_state, stage_state = op["state"], stage["state"]
            attempt_rows = connection.execute("SELECT wa.attempt_id,wa.request_identity,wa.payload_identity,wa.accounting_identity,wa.estimated_tokens,wa.outcome,ao.outcome AS durable_outcome "
                "FROM research_workflow_attempts wa JOIN research_attempts ra USING(workspace_id,attempt_id) "
                "LEFT JOIN research_attempt_outcomes ao USING(workspace_id,attempt_id) "
                "WHERE wa.workspace_id=? AND wa.workflow_id=? AND wa.reservation_id=? AND wa.stage_id=? ORDER BY ra.attempt_number",
                (workspace_id, workflow_id, reservation_id, binding["stage_id"])).fetchall()
            attempts = [ExecutionAttemptEvidence(attempt_id=item["attempt_id"],
                request_identity=item["request_identity"], payload_identity=item["payload_identity"],
                accounting_identity=item["accounting_identity"], estimated_reserved_tokens=item["estimated_tokens"],
                outcome=item["outcome"], durable_outcome=item["durable_outcome"]) for item in attempt_rows]
            if stage_state == "outcome_unknown" or (stage_state == "in_flight" and attempts):
                state = "unknown_remote_outcome"
            elif stage_state == "failed" or (stage_state == "pending" and attempts):
                state = "operational_failure"
            elif operation_state in {"cancelled", "revoked"}:
                state = "cancelled"
            elif operation_state == "expired":
                state = "authorization_denied_or_unavailable"
            elif stage_state == "completed":
                state = "operational_failure"
            elif stage_state in {"pending", "skipped"}:
                state = "not_attempted"
            else:
                raise PersistenceValidationError("candidate stage execution state is incompatible")
        if explicit is not None and explicit["operation_id"] is not None:
            if explicit["operation_id"] != operation_id or explicit["stage_id"] != binding["stage_id"]:
                raise PersistenceValidationError("explicit candidate outcome is bound to a different reservation stage")
            state = explicit["execution_state"]
        return CandidateExecutionEvidence(candidate_id=candidate_id, execution_state=state,
            source="explicit_outcome" if explicit is not None and explicit["operation_id"] is not None else "reservation",
            reservation_id=reservation_id, operation_id=operation_id, stage_id=binding["stage_id"],
            authorization_identity=authorization_identity, stage_binding_identity=_digest(binding),
            reservation_state_at_finalization=reservation["state"],
            operation_state_at_finalization=operation_state, stage_state_at_finalization=stage_state,
            attempts=tuple(attempts), explicit_reason=explicit["reason"] if explicit is not None else None)


def _execution_state_for_missing_claim(persistence: ResearchPersistence, workflow_id: str,
        workspace_id: str, candidate_id: str) -> str:
    return _resolve_candidate_execution(persistence, workflow_id, workspace_id, candidate_id,
        "claim_verification").execution_state


def _execution_state_for_missing_relationship(persistence: ResearchPersistence, workflow_id: str,
        workspace_id: str, candidate_id: str) -> str:
    return _resolve_candidate_execution(persistence, workflow_id, workspace_id, candidate_id,
        "relationship_verification").execution_state


def build_verified_finalization(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        *, qa_workflow=None, analysis_workflow=None) -> VerifiedFinalizationSnapshot:
    """Reopen the full ledger inventory and deterministically assemble eligible supported results."""
    record = persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
    if not _same_canonical_value(VerifiedWorkflowContract.model_validate_json(
            json.dumps(record["workflow_json"])), workflow):
        raise ValueError("finalization workflow contract differs from its durable identity")
    parent_ids, candidates, parent_data = _authoritative_inventory(persistence, workflow,
        qa_workflow=qa_workflow, analysis_workflow=analysis_workflow)
    candidate_by_id = {item.candidate_id: item for item in candidates}
    claim_rows = persistence.workflow_results(workflow.workspace_id, workflow.workflow_id, role="claim_verification")
    claims: dict[str, SavedVerificationClaim] = {}
    claims_by_result: dict[str, SavedVerificationClaim] = {}
    claim_result_by_candidate: dict[str, str] = {}
    for row in claim_rows:
        claim = open_saved_verification_claim(persistence, workflow.workspace_id, row["result_id"])
        candidate = candidate_by_id.get(claim.candidate.candidate_id)
        if candidate is None or claim.candidate != candidate:
            raise ValueError("persisted claim verification does not match the full parent candidate inventory")
        if claim.candidate.candidate_id in claims:
            raise ValueError("candidate has duplicate persisted claim verification records")
        claims[claim.candidate.candidate_id] = claim
        claims_by_result[row["result_id"]] = claim
        claim_result_by_candidate[claim.candidate.candidate_id] = row["result_id"]
    claim_coverage: list[FinalizationCoverage] = []
    findings: list[FinalizedFinding] = []
    for candidate in candidates:
        claim = claims.get(candidate.candidate_id)
        result_id = claim_result_by_candidate.get(candidate.candidate_id)
        if claim is None:
            evidence = _resolve_candidate_execution(persistence, workflow.workflow_id,
                workflow.workspace_id, candidate.candidate_id, "claim_verification")
            claim_coverage.append(FinalizationCoverage(candidate=candidate, scientific_outcome="unverified",
                execution_state=evidence.execution_state, execution_evidence=evidence,
                eligible_for_conclusion=False))
            continue
        outcome = {"supported": "supported", "unsupported": "unsupported",
            "insufficient_evidence": "insufficient_evidence"}[claim.decision.verdict]
        eligible = outcome == "supported"
        if eligible:
            supported = open_supported_verification_premise(persistence, workflow.workspace_id, result_id)
            if supported != claim or supported.candidate != candidate:
                raise ValueError("supported claim premise differs from its authoritative parent candidate")
            parent_answer = parent_data.get(candidate.parent_result_id)
            if workflow.workflow_type == "verified_qa" and parent_answer is not None and len(parent_answer.paper_ids) > 1:
                # V1 Q&A records have no explicit relationship dependency references.
                eligible = False
        claim_coverage.append(FinalizationCoverage(candidate=candidate, claim_result_id=result_id,
            scientific_outcome=outcome, execution_state="completed", eligible_for_conclusion=eligible))
        if eligible:
            findings.append(FinalizedFinding(candidate=candidate, claim_result_id=result_id, claim=claim))

    relationship_rows = persistence.workflow_results(workflow.workspace_id, workflow.workflow_id,
        role="relationship_verification")
    relationships_by_candidate = {}
    relationship_claim_ids = {}
    for row in relationship_rows:
        saved = open_saved_relationship_assessment(persistence, workflow.workspace_id, row["result_id"])
        key = saved.candidate.candidate_id
        if key in relationships_by_candidate:
            raise ValueError("relationship candidate has duplicate assessment results")
        # Every premise must map to an exact, individually verified candidate record.
        premise_result_ids = tuple(item.result_id for item in saved.candidate.premises)
        premise_claims = []
        for premise_result_id in premise_result_ids:
            premise_claim = claims_by_result.get(premise_result_id)
            if premise_claim is None or premise_claim.decision.verdict != "supported":
                raise ValueError("relationship assessment is attached to a missing or unsupported premise claim")
            authoritative = open_supported_verification_premise(persistence, workflow.workspace_id, premise_result_id)
            if authoritative.candidate.candidate_id != premise_claim.candidate.candidate_id:
                raise ValueError("relationship premise result identity does not bind its original candidate")
            premise_claims.append(premise_result_id)
        relationships_by_candidate[key] = (saved, row["result_id"])
        relationship_claim_ids[key] = tuple(premise_claims)
    registered_relationships = tuple(RelationshipCandidate.model_validate_json(json.dumps(item))
        for item in persistence.workflow_relationship_candidates(workflow.workspace_id, workflow.workflow_id))
    registered_by_id = {item.candidate_id: item for item in registered_relationships}
    if len(registered_by_id) != len(registered_relationships):
        raise ValueError("workflow has duplicate registered relationship proposition identities")
    for proposition in registered_relationships:
        if proposition.workspace_id != workflow.workspace_id or not proposition.paper_ids or any(
                paper_id not in workflow.paper_ids for paper_id in proposition.paper_ids):
            raise ValueError("registered relationship proposition is outside workflow scope")
        for premise in proposition.premises:
            parent_candidate = candidate_by_id.get(premise.candidate_id)
            premise_claim = claims_by_result.get(premise.result_id)
            if parent_candidate is None or premise_claim is None or premise_claim.decision.verdict != "supported":
                raise ValueError("registered relationship premise is missing from authoritative supported claims")
            authoritative = open_supported_verification_premise(persistence, workflow.workspace_id,
                premise.result_id)
            if authoritative.candidate != parent_candidate or (premise.paper_id, premise.finding,
                    premise.conditions, premise.limitations, premise.decision_id,
                    premise.parent_batch_identity, premise.parent_manifest_id) != (
                    parent_candidate.paper_id, parent_candidate.original_text,
                    parent_candidate.scientific_conditions, parent_candidate.relevant_limitations,
                    premise_claim.decision.decision_id, premise_claim.batch_identity,
                    premise_claim.manifest_id):
                raise ValueError("registered relationship premise differs from its exact supported claim")
    if set(relationships_by_candidate) - set(registered_by_id):
        raise ValueError("relationship assessment was not attached to an explicit registered proposition")
    for candidate_id, (saved, _result_id) in relationships_by_candidate.items():
        if saved.candidate != registered_by_id[candidate_id]:
            raise ValueError("relationship assessment candidate differs from the registered explicit proposition")
    # Explicit propositions are registered from authoritative supported premises;
    # none are inferred from free-text parent findings.
    relationship_coverage: list[RelationshipCoverage] = []
    final_relationships: list[FinalizedRelationship] = []
    for candidate in registered_relationships:
        key = candidate.candidate_id
        if key not in relationships_by_candidate:
            evidence = _resolve_candidate_execution(persistence, workflow.workflow_id,
                workflow.workspace_id, key, "relationship_verification")
            relationship_coverage.append(RelationshipCoverage(candidate=candidate,
                scientific_outcome="unverified", execution_state=evidence.execution_state,
                execution_evidence=evidence,
                eligible_for_conclusion=False))
            continue
        saved, result_id = relationships_by_candidate[key]
        assessment = saved.assessment
        if assessment.verdict == "supported" and assessment.withheld is False and assessment.eligible_supported:
            eligible_saved = open_supported_relationship_assessment(persistence, workflow.workspace_id, result_id)
            if eligible_saved != saved or eligible_saved.candidate != saved.candidate:
                raise ValueError("supported relationship differs from its authoritative assessment")
            premise_candidates = {item.candidate_id for item in saved.candidate.premises}
            if not premise_candidates.issubset(candidate_by_id):
                raise ValueError("relationship premise is outside the authoritative original candidate inventory")
            final_relationships.append(FinalizedRelationship(candidate=saved.candidate, result_id=result_id,
                assessment=saved, premise_claim_result_ids=relationship_claim_ids[key]))
            relationship_coverage.append(RelationshipCoverage(candidate=saved.candidate, result_id=result_id,
                scientific_outcome="supported", execution_state="completed", eligible_for_conclusion=True))
        else:
            outcome = "withheld" if assessment.withheld else {"unsupported": "unsupported",
                "insufficient_evidence": "insufficient_evidence"}.get(assessment.verdict, "unverified")
            relationship_coverage.append(RelationshipCoverage(candidate=saved.candidate, result_id=result_id,
                scientific_outcome=outcome, execution_state="completed", eligible_for_conclusion=False))

    candidate_ids = tuple(item.candidate_id for item in candidates)
    coverage_by_id = {item.candidate.candidate_id: item for item in claim_coverage}
    claim_coverage = [coverage_by_id[item] for item in candidate_ids]
    status = "abstained" if not findings and not final_relationships else (
        "complete" if all(item.eligible_for_conclusion for item in claim_coverage) and
            all(item.eligible_for_conclusion for item in relationship_coverage) else "partial")
    provisional = VerifiedFinalizationSnapshot(semantic_identity="0" * 64, workflow_id=workflow.workflow_id,
        workflow_type=workflow.workflow_type, workspace_id=workflow.workspace_id, paper_ids=workflow.paper_ids,
        parent_result_ids=parent_ids, candidates=candidates, findings=tuple(findings),
        relationships=tuple(final_relationships), finding_coverage=tuple(claim_coverage),
        relationship_coverage=tuple(relationship_coverage), status=status,
        semantic_status="supported" if findings or final_relationships else "insufficient")
    semantic_identity = _snapshot_semantic_identity(provisional)
    return provisional.model_copy(update={"semantic_identity": semantic_identity})


def persist_verified_finalization(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        snapshot: VerifiedFinalizationSnapshot | None = None, *, now_utc: datetime | None = None,
        qa_workflow=None, analysis_workflow=None) -> ResearchResultContract:
    """Authoritatively rebuild, compare and atomically persist an immutable snapshot."""
    workflow_record = persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
    expected_state_version = workflow_record["state_version"]
    authoritative = build_verified_finalization(persistence, workflow, qa_workflow=qa_workflow,
        analysis_workflow=analysis_workflow)
    if snapshot is not None and snapshot != authoritative:
        raise PersistenceValidationError("caller finalization snapshot differs from authoritative inventory and eligibility")
    snapshot = authoritative
    if _snapshot_semantic_identity(snapshot) != snapshot.semantic_identity:
        raise PersistenceValidationError("authoritative finalization semantic identity is inconsistent")
    parent, provenance = persistence.load_result(workflow.workspace_id, snapshot.parent_result_ids[0])
    result = ResearchResultContract.build(workspace_id=workflow.workspace_id,
        operation_id=parent.operation_id, stage_id=parent.stage_id, manifest_id=parent.manifest_id,
        transport_outcome="not_dispatched", application_validation="valid",
        semantic_verification="supported" if snapshot.semantic_status == "supported" else "insufficient",
        result={"contract_version": FINALIZATION_CONTRACT_VERSION,
            "semantic_identity": snapshot.semantic_identity,
            "snapshot": snapshot.model_dump(mode="json")},
        created_at_utc=now_utc or datetime.now(timezone.utc))
    dependencies = finalization_dependencies(snapshot, result.result_id)
    local_provenance = ResearchResultProvenance.build(workspace_id=workflow.workspace_id,
        result_id=result.result_id, operation_id=result.operation_id, stage_id=result.stage_id,
        kind="local", attempt_id=None)
    return persistence.save_verified_finalization(workspace_id=workflow.workspace_id,
        workflow_id=workflow.workflow_id, workflow=workflow, snapshot=snapshot,
        expected_state_version=expected_state_version, result=result, dependencies=dependencies,
        provenance=local_provenance, semantic_identity=snapshot.semantic_identity,
        final_state={"complete": "finalized", "partial": "partial", "abstained": "abstained"}[snapshot.status],
        now_utc=now_utc)


def _validate_revision_execution_evidence(persistence: ResearchPersistence, workflow_id: str,
        workspace_id: str, candidate: VerificationCandidate | RelationshipCandidate,
        execution_state: str, evidence: CandidateExecutionEvidence | None,
        role: Literal["claim_verification", "relationship_verification"]) -> None:
    if evidence is None or evidence.candidate_id != candidate.candidate_id or evidence.execution_state != execution_state:
        raise PersistenceValidationError("revision-specific execution evidence is missing or mismatched")
    if evidence.source == "none":
        if execution_state != "not_attempted":
            raise PersistenceValidationError("unreserved revision evidence has a non-undispatched outcome")
        return
    if evidence.source == "explicit_outcome" and evidence.reservation_id is None:
        with persistence.database.connection() as connection:
            explicit = connection.execute("SELECT execution_state,operation_id,stage_id,reason FROM research_workflow_candidate_outcomes WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
                (workspace_id, workflow_id, candidate.candidate_id)).fetchone()
            is_relationship = connection.execute("SELECT 1 FROM research_workflow_relationship_candidates WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
                (workspace_id, workflow_id, candidate.candidate_id)).fetchone() is not None
        if explicit is None or (explicit["execution_state"], explicit["operation_id"],
                explicit["stage_id"], explicit["reason"]) != (execution_state, None, None, evidence.explicit_reason):
            raise PersistenceValidationError("revision execution evidence differs from its immutable explicit outcome")
        if is_relationship != (role == "relationship_verification"):
            raise PersistenceValidationError("revision explicit outcome role differs from candidate type")
        return
    with persistence.database.connection() as connection:
        reservation = connection.execute("SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND reservation_id=?",
            (workspace_id, workflow_id, evidence.reservation_id)).fetchone()
        if (reservation is None or reservation["association_kind"] != "new_execution" or
                reservation["role"] != role or reservation["operation_id"] != evidence.operation_id):
            raise PersistenceValidationError("revision execution evidence references an incompatible reservation")
        bindings = json.loads(reservation["stage_bindings_json"])
        binding = next((item for item in bindings if item.get("stage_id") == evidence.stage_id), None)
        if (binding is None or candidate.candidate_id not in binding.get("candidate_ids", ()) or
                _digest(binding) != evidence.stage_binding_identity):
            raise PersistenceValidationError("revision execution evidence differs from its exact candidate stage binding")
        auth_row = None
        if evidence.operation_id is not None:
            auth_row = connection.execute("SELECT a.authorization_json FROM research_operations o JOIN research_authorizations a USING(workspace_id,authorization_id) WHERE o.workspace_id=? AND o.operation_id=?",
                (workspace_id, evidence.operation_id)).fetchone()
            if auth_row is None:
                raise PersistenceValidationError("revision execution evidence references a missing authorization")
            authorization = deserialize_binary_record(auth_row["authorization_json"], ResearchAuthorizationContract)
            if (authorization.workflow_id != workflow_id or authorization.workflow_role != role or
                    authorization.workflow_reservation_id != evidence.reservation_id or
                    authorization.authorization_identity != evidence.authorization_identity or
                    authorization.purpose != reservation["purpose"] or evidence.stage_id not in
                    {item.stage for item in authorization.stages}):
                raise PersistenceValidationError("revision execution evidence authorization binding is incompatible")
        elif evidence.authorization_identity is not None:
            raise PersistenceValidationError("unattached revision execution evidence invents authorization")
        explicit = connection.execute("SELECT execution_state,operation_id,stage_id,reason FROM research_workflow_candidate_outcomes WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
            (workspace_id, workflow_id, candidate.candidate_id)).fetchone()
        if evidence.source == "explicit_outcome":
            if (explicit is None or (explicit["execution_state"], explicit["operation_id"],
                    explicit["stage_id"], explicit["reason"]) != (execution_state,
                    evidence.operation_id, evidence.stage_id, evidence.explicit_reason)):
                raise PersistenceValidationError("revision execution evidence differs from its immutable explicit outcome")
        for attempt in evidence.attempts:
            durable = connection.execute("SELECT ra.operation_id,ra.stage_id,ra.request_identity,ra.payload_identity,ra.accounting_identity,ra.estimated_reserved_tokens,wa.reservation_id,wa.workflow_id,ao.outcome AS durable_outcome "
                "FROM research_attempts ra JOIN research_workflow_attempts wa USING(workspace_id,attempt_id) "
                "LEFT JOIN research_attempt_outcomes ao USING(workspace_id,attempt_id) "
                "WHERE ra.workspace_id=? AND ra.attempt_id=?", (workspace_id, attempt.attempt_id)).fetchone()
            if (durable is None or (durable["operation_id"], durable["stage_id"],
                    durable["request_identity"], durable["payload_identity"], durable["accounting_identity"],
                    durable["estimated_reserved_tokens"], durable["reservation_id"], durable["workflow_id"]) != (
                    evidence.operation_id, evidence.stage_id, attempt.request_identity, attempt.payload_identity,
                    attempt.accounting_identity, attempt.estimated_reserved_tokens, evidence.reservation_id, workflow_id)):
                raise PersistenceValidationError("revision execution evidence attempt identity is substituted")
            if (attempt.durable_outcome is None and attempt.outcome != "in_flight" or
                    attempt.durable_outcome is not None and attempt.outcome != attempt.durable_outcome):
                raise PersistenceValidationError("revision execution evidence attempt outcome is internally inconsistent")
            if attempt.durable_outcome is not None and durable["durable_outcome"] != attempt.durable_outcome:
                raise PersistenceValidationError("revision execution evidence durable attempt outcome is missing or changed")
        if evidence.source in {"reservation", "explicit_outcome"}:
            if execution_state == "unknown_remote_outcome" and not (
                    any(item.durable_outcome == "outcome_unknown" for item in evidence.attempts) or
                    evidence.stage_state_at_finalization == "in_flight" and any(
                        item.outcome == "in_flight" and item.durable_outcome is None for item in evidence.attempts)):
                raise PersistenceValidationError("historical unknown outcome lacks its durable attempt outcome")
            if execution_state == "operational_failure" and not any(
                    item.durable_outcome in {"provider_rejected", "response_unusable"} or
                    item.outcome in {"provider_rejected", "response_unusable", "rate_limited"}
                    for item in evidence.attempts):
                raise PersistenceValidationError("historical operational failure lacks failed-attempt evidence")
            if execution_state == "cancelled" and evidence.operation_state_at_finalization not in {"cancelled", "revoked"}:
                raise PersistenceValidationError("historical cancellation lacks revision-specific operation evidence")
            if execution_state == "authorization_denied_or_unavailable" and not (
                    evidence.reservation_state_at_finalization == "released" and evidence.operation_id is None or
                    evidence.operation_state_at_finalization == "expired"):
                raise PersistenceValidationError("historical authorization outcome lacks revision-specific evidence")
            if execution_state == "not_attempted":
                valid_unattached = evidence.operation_id is None and evidence.reservation_state_at_finalization == "reserved"
                valid_stage = evidence.operation_id is not None and evidence.stage_state_at_finalization in {"pending", "skipped"} and not evidence.attempts
                if not (valid_unattached or valid_stage):
                    raise PersistenceValidationError("historical undispatched outcome contradicts its stage evidence")


def open_finalized_workflow_result(persistence: ResearchPersistence, workspace_id: str,
        result_id: str, *, qa_workflow=None, analysis_workflow=None) -> VerifiedFinalizationSnapshot:
    """Validate one revision against its own immutable inputs, never the latest workflow inventory."""
    with persistence.database.connection() as connection:
        row = connection.execute("SELECT workflow_id,revision,semantic_identity FROM research_workflow_finalizations WHERE workspace_id=? AND result_id=?",
            (workspace_id, result_id)).fetchone()
        if row is None:
            raise PersistenceValidationError("finalized workflow result is not registered in this workspace")
    result, provenance = persistence.load_result(workspace_id, result_id)
    allowed_result_versions = {FINALIZATION_CONTRACT_VERSION, LEGACY_FINALIZATION_CONTRACT_VERSION}
    if (result.workspace_id != workspace_id or result.result_id != result_id or
            result.transport_outcome != "not_dispatched" or result.application_validation != "valid" or
            not isinstance(result.result, dict) or result.result.get("contract_version") not in allowed_result_versions or
            result.result.get("semantic_identity") != row["semantic_identity"] or provenance.kind != "local"):
        raise PersistenceValidationError("persisted finalization result has incompatible identity or content")
    snapshot = VerifiedFinalizationSnapshot.model_validate_json(json.dumps(result.result.get("snapshot")))
    if (snapshot.contract_version != result.result.get("contract_version") or
            snapshot.semantic_identity != row["semantic_identity"] or snapshot.workflow_id != row["workflow_id"] or
            snapshot.workspace_id != workspace_id or _snapshot_semantic_identity(snapshot) != snapshot.semantic_identity or
            result.semantic_verification != ("supported" if snapshot.semantic_status == "supported" else "insufficient")):
        raise PersistenceValidationError("finalization result and revision ledger identity disagree")
    workflow_record = persistence.workflow_record(workspace_id, row["workflow_id"])
    workflow = VerifiedWorkflowContract.model_validate_json(json.dumps(workflow_record["workflow_json"]))
    if (workflow.workflow_id != snapshot.workflow_id or workflow.workflow_type != snapshot.workflow_type or
            workflow.workspace_id != snapshot.workspace_id or workflow.paper_ids != snapshot.paper_ids):
        raise PersistenceValidationError("finalization revision is incompatible with its immutable workflow contract")
    parent_ids, authoritative_candidates, parent_data = _authoritative_inventory(persistence, workflow,
        qa_workflow=qa_workflow, analysis_workflow=analysis_workflow,
        parent_result_ids=snapshot.parent_result_ids, validate_current_execution_outcomes=False)
    if parent_ids != snapshot.parent_result_ids or authoritative_candidates != snapshot.candidates:
        raise PersistenceValidationError("historical revision candidate inventory differs from its exact parent results")
    candidates = {item.candidate_id: item for item in authoritative_candidates}
    if len(candidates) != len(snapshot.candidates) or len(snapshot.finding_coverage) != len(candidates):
        raise PersistenceValidationError("historical revision omits or duplicates original findings")
    claims_by_id: dict[str, SavedVerificationClaim] = {}
    expected_findings: list[FinalizedFinding] = []
    for candidate, coverage in zip(authoritative_candidates, snapshot.finding_coverage, strict=True):
        if coverage.candidate != candidate:
            raise PersistenceValidationError("historical finding coverage altered original scientific content")
        parent_answer = parent_data.get(candidate.parent_result_id)
        legacy_cross_paper = workflow.workflow_type == "verified_qa" and parent_answer is not None and len(parent_answer.paper_ids) > 1
        if coverage.claim_result_id is None:
            if (coverage.eligible_for_conclusion or coverage.scientific_outcome != "unverified" or
                    coverage.execution_state == "completed"):
                raise PersistenceValidationError("missing claim verification is misrepresented in historical coverage")
            if snapshot.contract_version == FINALIZATION_CONTRACT_VERSION:
                _validate_revision_execution_evidence(persistence, workflow.workflow_id, workspace_id,
                    candidate, coverage.execution_state, coverage.execution_evidence, "claim_verification")
            continue
        if coverage.execution_state != "completed":
            raise PersistenceValidationError("persisted claim result has a non-completed execution state")
        claim = open_saved_verification_claim(persistence, workspace_id, coverage.claim_result_id)
        if claim.candidate != candidate or claim.candidate.candidate_id in claims_by_id:
            raise PersistenceValidationError("historical claim result is duplicated or bound to another candidate")
        claims_by_id[claim.candidate.candidate_id] = claim
        outcome = {"supported": "supported", "unsupported": "unsupported",
            "insufficient_evidence": "insufficient_evidence"}.get(claim.decision.verdict)
        eligible = outcome == "supported" and not legacy_cross_paper
        if (coverage.scientific_outcome != outcome or coverage.eligible_for_conclusion != eligible):
            raise PersistenceValidationError("historical claim coverage disagrees with its authoritative verdict")
        if eligible:
            supported = open_supported_verification_premise(persistence, workspace_id, coverage.claim_result_id)
            if supported != claim or supported.candidate != candidate:
                raise PersistenceValidationError("historical supported claim failed authoritative reopening")
            expected_findings.append(FinalizedFinding(candidate=candidate,
                claim_result_id=coverage.claim_result_id, claim=supported))
    if tuple(expected_findings) != snapshot.findings:
        raise PersistenceValidationError("historical conclusion set differs from authoritative supported claims")

    relationship_candidates = tuple(item.candidate for item in snapshot.relationship_coverage)
    if len({item.candidate_id for item in relationship_candidates}) != len(relationship_candidates):
        raise PersistenceValidationError("historical relationship coverage duplicates a proposition")
    stored_relationships = {item["candidate_id"]: item for item in
        persistence.workflow_relationship_candidate_records(workspace_id, workflow.workflow_id)}
    for candidate in relationship_candidates:
        stored = stored_relationships.get(candidate.candidate_id)
        stored_candidate = None if stored is None else RelationshipCandidate.model_validate_json(
            stored["candidate_json"] if isinstance(stored["candidate_json"], str)
            else json.dumps(stored["candidate_json"]))
        if stored_candidate != candidate:
            raise PersistenceValidationError("historical relationship proposition is missing or altered")
        if candidate.workspace_id != workspace_id or any(paper not in workflow.paper_ids for paper in candidate.paper_ids):
            raise PersistenceValidationError("historical relationship proposition is outside workflow scope")
        for premise in candidate.premises:
            premise_candidate = candidates.get(premise.candidate_id)
            premise_claim = claims_by_id.get(premise.candidate_id)
            coverage = next((item for item in snapshot.finding_coverage
                if item.claim_result_id == premise.result_id), None)
            if (premise_candidate is None or premise_claim is None or coverage is None or
                    not coverage.eligible_for_conclusion or premise_claim.decision.verdict != "supported" or
                    premise_claim.candidate != premise_candidate):
                raise PersistenceValidationError("historical relationship premise is missing or ineligible")
            supported = open_supported_verification_premise(persistence, workspace_id, premise.result_id)
            if supported != premise_claim:
                raise PersistenceValidationError("historical relationship premise failed authoritative claim reopening")
    expected_relationships: list[FinalizedRelationship] = []
    for coverage in snapshot.relationship_coverage:
        if coverage.result_id is None:
            if coverage.eligible_for_conclusion or coverage.scientific_outcome != "unverified" or coverage.execution_state == "completed":
                raise PersistenceValidationError("missing relationship assessment is misrepresented in coverage")
            if snapshot.contract_version == FINALIZATION_CONTRACT_VERSION:
                _validate_revision_execution_evidence(persistence, workflow.workflow_id, workspace_id,
                    coverage.candidate, coverage.execution_state, coverage.execution_evidence,
                    "relationship_verification")
            continue
        if coverage.execution_state != "completed":
            raise PersistenceValidationError("persisted relationship assessment has a non-completed execution state")
        saved = open_saved_relationship_assessment(persistence, workspace_id, coverage.result_id)
        if saved.candidate != coverage.candidate:
            raise PersistenceValidationError("historical relationship assessment is bound to another proposition")
        premise_ids = tuple(item.result_id for item in saved.candidate.premises)
        assessment = saved.assessment
        outcome = ("withheld" if assessment.withheld else "supported" if assessment.verdict == "supported"
            else "unsupported" if assessment.verdict == "unsupported" else "insufficient_evidence")
        premise_coverage = [next((item for item in snapshot.finding_coverage
            if item.claim_result_id == premise_id), None) for premise_id in premise_ids]
        eligible = (outcome == "supported" and assessment.eligible_supported and
            all(item is not None and item.eligible_for_conclusion for item in premise_coverage))
        if coverage.scientific_outcome != outcome or coverage.eligible_for_conclusion != eligible:
            raise PersistenceValidationError("historical relationship coverage disagrees with authoritative assessment")
        if eligible:
            supported = open_supported_relationship_assessment(persistence, workspace_id, coverage.result_id)
            if supported != saved:
                raise PersistenceValidationError("historical supported relationship failed authoritative reopening")
            expected_relationships.append(FinalizedRelationship(candidate=saved.candidate,
                result_id=coverage.result_id, assessment=supported,
                premise_claim_result_ids=premise_ids))
    if tuple(expected_relationships) != snapshot.relationships:
        raise PersistenceValidationError("historical relationship conclusions differ from authoritative assessments")
    eligible_any = bool(expected_findings or expected_relationships)
    expected_status = ("abstained" if not eligible_any else "complete" if
        all(item.eligible_for_conclusion for item in snapshot.finding_coverage) and
        all(item.eligible_for_conclusion for item in snapshot.relationship_coverage) else "partial")
    if snapshot.status != expected_status or snapshot.semantic_status != ("supported" if eligible_any else "insufficient"):
        raise PersistenceValidationError("historical finalization outcome does not match full coverage")
    persistence.validate_prerequisite_results(workspace_id, (result_id,), eligibility="valid")
    expected_dependencies = finalization_dependencies(snapshot, result_id)
    with persistence.database.connection() as connection:
        rows = connection.execute("SELECT * FROM research_result_dependencies WHERE workspace_id=? AND result_id=? ORDER BY dependency_number",
            (workspace_id, result_id)).fetchall()
    actual = tuple((item["dependency_number"], item["dependency_kind"], item["dependency_identity"],
        item["target_result_id"], item["manifest_id"], item["snapshot_id"], item["evidence_id"]) for item in rows)
    expected = tuple((item.dependency_number, item.dependency_kind, item.dependency_identity,
        item.target_result_id, item.manifest_id, item.snapshot_id, item.evidence_id) for item in expected_dependencies)
    if actual != expected:
        raise PersistenceValidationError("historical finalization dependencies are missing, extra, or mismatched")
    return snapshot


__all__ = ["VerifiedWorkflowContract", "WorkflowParentRef", "WorkflowStageBinding", "WorkflowOperationBinding",
    "WorkflowBudgetSnapshot", "WorkflowExecutionState", "FinalizationCoverage", "VerifiedFinalizationSnapshot",
    "FinalizedFinding", "FinalizedRelationship", "RelationshipCoverage", "create_verified_workflow",
    "reserve_workflow_operation", "reuse_historical_result", "register_relationship_proposition",
    "record_candidate_execution_outcome", "load_verified_workflow", "build_verified_finalization",
    "persist_verified_finalization", "open_finalized_workflow_result"]
