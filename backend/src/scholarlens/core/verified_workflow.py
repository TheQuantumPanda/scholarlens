"""Shared durable coordination and deterministic verified-result finalization."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import Field, model_validator, model_serializer

from scholarlens.core.evidence import StrictRecord
from scholarlens.core.grounded_synthesis import SynthesisPosition
from scholarlens.core.research_scheduler import OperationAuthorization
from scholarlens.core.claim_verification import (
    ParentWorkflowKind,
    VerificationCandidate,
    candidates_from_persisted_result,
)
from scholarlens.core.verification_workflow import (
    SavedVerificationClaim,
    open_saved_verification_claim,
    open_supported_verification_premise,
    open_supported_verification_premise_context,
)
from scholarlens.core.relationship_workflow import (
    SavedRelationshipAssessment,
    open_saved_relationship_assessment,
    open_supported_relationship_assessment,
)
from scholarlens.core.relationship_verification import (
    RelationshipCandidate,
    RelationshipCandidateInput,
    RelationshipProposition,
)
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
QA_FINALIZATION_CONTRACT_VERSION = "verified-finalization-v3"
SYNTHESIS_FINALIZATION_CONTRACT_VERSION = "verified-finalization-synthesis-v1"
ANALYSIS_FINALIZATION_CONTRACT_VERSION = "verified-finalization-analysis-v1"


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


def _evidence_for_digest(evidence: "CandidateExecutionEvidence | None") -> object:
    if evidence is None:
        return None
    if evidence.diagnostic_result_id is None:
        return evidence.model_dump(mode="python", exclude={"diagnostic_result_id"})
    return evidence


def _snapshot_semantic_identity(snapshot: "VerifiedFinalizationSnapshot") -> str:
    claim_results = tuple((item.candidate.candidate_id, item.claim_result_id,
        item.scientific_outcome, item.execution_state, item.eligible_for_conclusion)
        if snapshot.contract_version == LEGACY_FINALIZATION_CONTRACT_VERSION else
        (item.candidate.candidate_id, item.claim_result_id, item.scientific_outcome,
         item.execution_state, _evidence_for_digest(item.execution_evidence), item.eligible_for_conclusion)
        for item in snapshot.finding_coverage)
    relationship_results = tuple((item.candidate.candidate_id, item.result_id,
        item.scientific_outcome, item.execution_state, item.eligible_for_conclusion)
        if snapshot.contract_version == LEGACY_FINALIZATION_CONTRACT_VERSION else
        (item.candidate.candidate_id, item.result_id, item.scientific_outcome,
         item.execution_state, _evidence_for_digest(item.execution_evidence), item.eligible_for_conclusion)
        for item in snapshot.relationship_coverage)
    body = {"contract_version": snapshot.contract_version,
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
            item.premise_claim_result_ids, item.proposition_ids)
            if snapshot.contract_version == QA_FINALIZATION_CONTRACT_VERSION else
            (item.candidate.candidate_id, item.result_id, item.premise_claim_result_ids)
            for item in snapshot.relationships)}
    if snapshot.contract_version == QA_FINALIZATION_CONTRACT_VERSION:
        prop_digest_items = tuple(
            {
                **item.model_dump(mode="python"),
                "execution_evidence": _evidence_for_digest(item.execution_evidence),
            }
            if item.execution_evidence is not None
            else item
            for item in snapshot.proposition_coverage
        )
        body.update({
            "answer_completeness": snapshot.answer_completeness,
            "covered_paper_ids": snapshot.covered_paper_ids,
            "missing_paper_ids": snapshot.missing_paper_ids,
            "representation_exclusions": snapshot.representation_exclusions,
            "capacity_exclusions": snapshot.capacity_exclusions,
            "proposition_coverage": prop_digest_items,
            "exclusion_reasons": snapshot.exclusion_reasons,
        })
    elif snapshot.contract_version == ANALYSIS_FINALIZATION_CONTRACT_VERSION:
        group_digest_items = tuple(
            {
                **item.model_dump(mode="python"),
                "execution_evidence": _evidence_for_digest(item.execution_evidence),
            }
            if item.execution_evidence is not None
            else item
            for item in snapshot.analysis_group_coverage
        )
        body.update({
            "analysis_group_coverage": group_digest_items,
            "analysis_field_coverage": snapshot.analysis_field_coverage,
            "exclusion_reasons": snapshot.exclusion_reasons,
        })
    if snapshot.contract_version == SYNTHESIS_FINALIZATION_CONTRACT_VERSION:
        body.update(synthesis=snapshot.synthesis, proposition_coverage=snapshot.proposition_coverage,
            exclusion_reasons=snapshot.exclusion_reasons, semantic_status=snapshot.semantic_status, status=snapshot.status)
    return _digest(body)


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
    if snapshot.contract_version == SYNTHESIS_FINALIZATION_CONTRACT_VERSION:
        references.extend((rid, "coverage_record") for item in snapshot.synthesis.pending_work for rid in item.result_ids)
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
    workflow: ParentWorkflowKind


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
    diagnostic_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    explicit_reason: str | None = None

    @model_validator(mode="after")
    def evidence_shape(self):
        if self.source == "none" and any((self.reservation_id, self.operation_id, self.stage_id,
                self.authorization_identity, self.stage_binding_identity, self.attempts,
                self.diagnostic_result_id, self.explicit_reason)):
            raise ValueError("unreserved execution evidence cannot invent operation records")
        if self.source == "reservation" and (self.reservation_id is None or self.stage_id is None or
                self.stage_binding_identity is None):
            raise ValueError("reserved execution evidence must bind its exact reservation and stage")
        if (self.operation_id is None) != (self.authorization_identity is None):
            raise ValueError("execution evidence operation and authorization identities must be paired")
        if self.source == "explicit_outcome" and self.operation_id is not None and (
                self.reservation_id is None or self.stage_id is None or self.stage_binding_identity is None):
            raise ValueError("bound explicit outcome must include its exact reserved stage evidence")
        if self.diagnostic_result_id is not None and (
                self.reservation_id is None or self.operation_id is None or self.stage_id is None or
                self.execution_state != "operational_failure" or
                self.stage_state_at_finalization != "completed" or
                not any(item.durable_outcome == "succeeded" for item in self.attempts)):
            raise ValueError("diagnostic result evidence requires a completed post-attempt operational failure")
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
    proposition_ids: tuple[str, ...] = ()


class RelationshipCoverage(StrictRecord):
    candidate: RelationshipCandidate
    result_id: str | None = None
    scientific_outcome: Literal["supported", "unsupported", "insufficient_evidence", "withheld", "unverified"]
    execution_state: Literal["completed", "not_attempted", "capacity_limited", "authorization_denied_or_unavailable",
        "cancelled", "operational_failure", "unknown_remote_outcome"]
    execution_evidence: CandidateExecutionEvidence | None = None
    eligible_for_conclusion: bool


PropositionReasonCategory = Literal[
    "supported",
    "unsupported",
    "insufficient_evidence",
    "withheld",
    "unsupported_premise",
    "insufficient_premise",
    "unverified_premise",
    "authorization_denied_or_unavailable",
    "capacity_limited",
    "configuration_unavailable",
    "cancelled",
    "operational_failure",
    "pending_persistence",
    "unknown_remote_outcome",
    "unverified",
]


class PropositionFinalizationCoverage(StrictRecord):
    proposition_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_ref: str = Field(min_length=1, max_length=64)
    kind: Literal["agreement", "disagreement", "contradiction", "superiority", "contextual_difference"]
    text: str
    scientific_scope: str
    material_dimensions: tuple[Literal["task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"], ...]
    target_dimensions: tuple[Literal["task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"], ...] = ()
    premise_finding_ids: tuple[str, ...]
    premise_candidate_ids: tuple[str, ...]
    premise_claim_result_ids: tuple[str | None, ...]
    premise_scientific_outcomes: tuple[Literal["supported", "unsupported", "insufficient_evidence", "unverified"], ...]
    premise_execution_states: tuple[Literal["completed", "not_attempted", "capacity_limited", "authorization_denied_or_unavailable",
        "cancelled", "operational_failure", "unknown_remote_outcome"], ...]
    canonical_request_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    canonical_candidate_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    relationship_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    shared_with_proposition_ids: tuple[str, ...] = ()
    scientific_outcome: Literal["supported", "unsupported", "insufficient_evidence", "withheld", "unverified"]
    execution_state: Literal["completed", "not_attempted", "capacity_limited", "authorization_denied_or_unavailable",
        "cancelled", "operational_failure", "unknown_remote_outcome", "blocked_by_premise"]
    status_reason_category: PropositionReasonCategory
    execution_evidence: CandidateExecutionEvidence | None = None
    eligible_for_conclusion: bool
    exclusion_or_withholding_reason: str | None = None

    @model_validator(mode="after")
    def validate_proposition_coverage(self):
        n = len(self.premise_finding_ids)
        if any(len(seq) != n for seq in (self.premise_candidate_ids, self.premise_claim_result_ids,
                self.premise_scientific_outcomes, self.premise_execution_states)):
            raise ValueError("proposition premise coverage tuples must share exact length")
        if self.eligible_for_conclusion:
            if (self.scientific_outcome != "supported" or self.execution_state != "completed" or
                    self.status_reason_category != "supported" or self.relationship_result_id is None or
                    self.canonical_candidate_id is None or self.canonical_request_identity is None):
                raise ValueError("eligible proposition conclusion disagrees with its outcome or assessment")
            if any(rid is None or out != "supported" or st != "completed" for rid, out, st in zip(
                    self.premise_claim_result_ids, self.premise_scientific_outcomes,
                    self.premise_execution_states, strict=True)):
                raise ValueError("eligible proposition conclusion lacks supported completed premises")
        if self.relationship_result_id is None:
            if self.eligible_for_conclusion or self.scientific_outcome != "unverified" or self.execution_state == "completed":
                raise ValueError("unassessed proposition cannot report a relationship verdict or completed state")
        if self.execution_state != "blocked_by_premise" and self.execution_evidence is not None:
            if self.execution_state != self.execution_evidence.execution_state:
                raise ValueError("proposition execution state disagrees with captured execution evidence")
            if self.canonical_candidate_id is None and (self.execution_evidence.source != "explicit_outcome" or
                    self.execution_evidence.candidate_id != self.canonical_request_identity):
                raise ValueError("unregistered proposition execution evidence lacks exact canonical binding")
        if (self.canonical_candidate_id is None and self.execution_state != "blocked_by_premise" and
                self.status_reason_category == "configuration_unavailable" and self.execution_evidence is None):
            raise ValueError("configuration-unavailable proposition requires authoritative execution evidence")
        return self


AnalysisGroupStatus = Literal[
    "completed",
    "insufficient_evidence",
    "capacity_limited",
    "preparation_failed",
    "authorization_denied_or_unavailable",
    "cancelled",
    "operational_failure",
    "pending_persistence",
    "unknown_remote_outcome",
    "not_attempted",
    "missing",
]


AnalysisFieldStatus = Literal[
    "complete_supported",
    "partial_supported",
    "unsupported",
    "insufficient_evidence",
    "unverified",
    "not_extracted",
]


class AnalysisGroupExecutionEvidence(StrictRecord):
    paper_id: str
    group_name: str
    reservation_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    operation_id: str | None = None
    stage_id: str
    authorization_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    stage_binding_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    reservation_state_at_finalization: str
    operation_state_at_finalization: str | None = None
    stage_state_at_finalization: str | None = None
    attempts: tuple[ExecutionAttemptEvidence, ...] = ()
    diagnostic_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    explicit_reason: str | None = None

    @model_validator(mode="after")
    def group_evidence_shape(self):
        if self.stage_id != self.group_name:
            raise ValueError("analysis group execution evidence stage must match group name")
        if (self.operation_id is None) != (self.authorization_identity is None):
            raise ValueError("group execution evidence operation and authorization identities must be paired")
        if self.diagnostic_result_id is not None and (
                self.operation_id is None or
                self.stage_state_at_finalization != "completed" or
                not any(item.durable_outcome == "succeeded" for item in self.attempts)):
            raise ValueError("analysis group diagnostic evidence requires a completed post-attempt failure")
        return self


class AnalysisGroupFinalizationCoverage(StrictRecord):
    paper_id: str
    group_name: str
    planned_status: Literal["ready", "cached", "insufficient_evidence", "capacity_limited", "preparation_failed", "existing"]
    group_status: AnalysisGroupStatus
    extraction_status: Literal["extracted", "partial_evidence", "insufficient_evidence"] | None = None
    result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    operation_id: str | None = None
    representation_exclusions: tuple[str, ...] = ()
    execution_evidence: AnalysisGroupExecutionEvidence | None = None
    finding_count: int = Field(ge=0)
    supported_finding_count: int = Field(ge=0)
    all_findings_verified: bool
    all_findings_supported: bool
    reason: str | None = None

    @model_validator(mode="after")
    def group_coverage_shape(self):
        if (self.group_status == "completed") != (self.result_id is not None and self.extraction_status is not None):
            raise ValueError("completed analysis group requires persisted result and extraction status")
        if self.result_id is not None and self.execution_evidence is not None:
            raise ValueError("completed analysis group cannot include failure execution evidence")
        if self.supported_finding_count > self.finding_count:
            raise ValueError("supported finding count cannot exceed extracted finding count")
        return self


class AnalysisFieldFinalizationCoverage(StrictRecord):
    paper_id: str
    group_name: str
    field_name: str
    extraction_status: Literal["extracted", "partial_evidence", "insufficient_evidence"] | None = None
    finding_ids: tuple[str, ...] = ()
    claim_result_ids: tuple[str | None, ...] = ()
    scientific_outcomes: tuple[Literal["supported", "unsupported", "insufficient_evidence", "unverified"], ...] = ()
    execution_states: tuple[Literal["completed", "not_attempted", "capacity_limited", "authorization_denied_or_unavailable",
        "cancelled", "operational_failure", "unknown_remote_outcome"], ...] = ()
    supported_count: int = Field(ge=0)
    unsupported_count: int = Field(ge=0)
    insufficient_count: int = Field(ge=0)
    unverified_count: int = Field(ge=0)
    field_status: AnalysisFieldStatus
    all_findings_supported: bool

    @model_validator(mode="after")
    def field_coverage_shape(self):
        n = len(self.finding_ids)
        if any(len(seq) != n for seq in (self.claim_result_ids, self.scientific_outcomes, self.execution_states)):
            raise ValueError("analysis field finding coverage tuples must share exact length")
        if self.supported_count + self.unsupported_count + self.insufficient_count + self.unverified_count != n:
            raise ValueError("analysis field outcome counts disagree with finding count")
        if self.extraction_status is None:
            if self.field_status != "not_extracted" or n != 0 or self.all_findings_supported:
                raise ValueError("missing analysis field cannot claim extracted findings or support")
        elif self.extraction_status == "insufficient_evidence":
            if self.field_status != "insufficient_evidence" or n != 0 or self.all_findings_supported:
                raise ValueError("insufficient analysis field cannot claim findings or full support")
        return self


class SynthesisConclusion(StrictRecord):
    source_id: str
    aspect_id: str
    finding_ids: tuple[str, ...]
    paper_ids: tuple[str, ...]
    classification: Literal["consensus", "potential_disagreement", "insufficient_evidence"]
    scientific_scope: str
    verification_result_id: str
    relationship_kind: Literal["agreement", "disagreement", "contradiction", "superiority", "contextual_difference"] | None = None


class SynthesisPendingWork(StrictRecord):
    candidate_id: str
    state: Literal["pending", "awaiting_persistence", "awaiting_association"]
    result_ids: tuple[str, ...] = ()


class SynthesisFinalizationData(StrictRecord):
    parent_candidate_id: str
    aspect_ids: tuple[str, ...]
    topic: str | None
    positions: tuple["SynthesisPosition", ...]
    limitations: tuple[str, ...]
    capacity_exclusions: tuple[str, ...]
    representation_exclusions: tuple[str, ...]
    retrieval_gaps: tuple[str, ...]
    conclusions: tuple[SynthesisConclusion, ...]
    pending_work: tuple[SynthesisPendingWork, ...] = ()


SynthesisFinalizationData.model_rebuild()


class VerifiedFinalizationSnapshot(StrictRecord):
    contract_version: Literal["verified-finalization-v1", "verified-finalization-v2",
        "verified-finalization-v3", "verified-finalization-analysis-v1", "verified-finalization-synthesis-v1"] = FINALIZATION_CONTRACT_VERSION
    semantic_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow_type: Literal["verified_qa", "verified_analysis", "research_synthesis"]
    workspace_id: str
    paper_ids: tuple[str, ...]
    verification_scope: Literal["available_candidates_only", "complete_parent_inventory"] = "available_candidates_only"
    requested_operation_coverage: Literal["not_assessed", "complete", "partial", "abstained", "unverified"] = "not_assessed"
    answer_completeness: Literal["complete", "partial", "abstained"] | None = None
    covered_paper_ids: tuple[str, ...] = ()
    missing_paper_ids: tuple[str, ...] = ()
    representation_exclusions: tuple[str, ...] = ()
    capacity_exclusions: tuple[str, ...] = ()
    parent_result_ids: tuple[str, ...]
    candidates: tuple[VerificationCandidate, ...]
    findings: tuple[FinalizedFinding, ...]
    relationships: tuple[FinalizedRelationship, ...]
    finding_coverage: tuple[FinalizationCoverage, ...]
    relationship_coverage: tuple[RelationshipCoverage, ...]
    proposition_coverage: tuple[PropositionFinalizationCoverage, ...] = ()
    analysis_group_coverage: tuple[AnalysisGroupFinalizationCoverage, ...] = ()
    analysis_field_coverage: tuple[AnalysisFieldFinalizationCoverage, ...] = ()
    exclusion_reasons: tuple[str, ...] = ()
    status: Literal["complete", "partial", "abstained"]
    semantic_status: Literal["supported", "insufficient", "unverified"]
    synthesis: SynthesisFinalizationData | None = None

    @model_serializer(mode="wrap")
    def serialize_version(self, handler):
        result = handler(self)
        if self.contract_version != SYNTHESIS_FINALIZATION_CONTRACT_VERSION:
            result.pop("synthesis", None)
        return result

    @model_validator(mode="after")
    def validate_coverage(self):
        if tuple(item.candidate.candidate_id for item in self.finding_coverage) != tuple(item.candidate_id for item in self.candidates):
            raise ValueError("finalization must preserve the complete authoritative candidate inventory")
        eligible = {item.candidate.candidate_id for item in self.finding_coverage if item.eligible_for_conclusion}
        if eligible != {item.candidate.candidate_id for item in self.findings}:
            raise ValueError("finalized findings disagree with full candidate coverage")
        if (not self.findings and not self.relationships) != (self.status == "abstained"):
            raise ValueError("finalization abstention must match eligible conclusion presence")
        if (self.contract_version == SYNTHESIS_FINALIZATION_CONTRACT_VERSION) != (self.workflow_type == "research_synthesis") or (self.workflow_type == "research_synthesis" and self.synthesis is None):
            raise ValueError("synthesis finalization contract and payload must match workflow type")
        if self.contract_version != SYNTHESIS_FINALIZATION_CONTRACT_VERSION and self.synthesis is not None:
            raise ValueError("synthesis fields cannot alter existing finalization contracts")
        expected_semantic = ("supported" if self.findings or self.relationships else
            "insufficient" if self.contract_version != SYNTHESIS_FINALIZATION_CONTRACT_VERSION or
            any(c.classification == "insufficient_evidence" for c in self.synthesis.conclusions) else "unverified")
        if self.semantic_status != expected_semantic:
            raise ValueError("finalized semantic status disagrees with eligible conclusions")
        if self.contract_version in {FINALIZATION_CONTRACT_VERSION, QA_FINALIZATION_CONTRACT_VERSION,
                ANALYSIS_FINALIZATION_CONTRACT_VERSION, SYNTHESIS_FINALIZATION_CONTRACT_VERSION}:
            if any(item.claim_result_id is None and item.execution_evidence is None
                    for item in self.finding_coverage):
                raise ValueError("missing-claim coverage requires revision-specific execution evidence")
            if any(item.result_id is None and item.execution_evidence is None
                    for item in self.relationship_coverage):
                raise ValueError("missing-relationship coverage requires revision-specific execution evidence")
        if self.contract_version == QA_FINALIZATION_CONTRACT_VERSION:
            if self.workflow_type != "verified_qa":
                raise ValueError("v3 finalization contract is reserved for verified Q&A workflows")
            if any(item.relationship_result_id is None and item.canonical_candidate_id is not None and
                    item.execution_evidence is None for item in self.proposition_coverage):
                raise ValueError("v3 registered missing-relationship proposition requires execution evidence")
            eligible_rel_ids = {item.result_id for item in self.relationships}
            prop_rel_ids = {item.relationship_result_id for item in self.proposition_coverage if item.eligible_for_conclusion}
            if eligible_rel_ids != prop_rel_ids:
                raise ValueError("finalized relationships disagree with eligible proposition coverage")
            for rel in self.relationships:
                expected_pids = tuple(item.proposition_id for item in self.proposition_coverage
                    if item.eligible_for_conclusion and item.relationship_result_id == rel.result_id)
                if not expected_pids or rel.proposition_ids != expected_pids:
                    raise ValueError("finalized relationship proposition mapping disagrees with coverage")
        if self.contract_version == ANALYSIS_FINALIZATION_CONTRACT_VERSION:
            if self.workflow_type != "verified_analysis":
                raise ValueError("analysis finalization contract is reserved for verified analysis workflows")
            if self.relationships or self.relationship_coverage or self.proposition_coverage:
                raise ValueError("verified structured analysis cannot include relationship verification conclusions")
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


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def _validate_synthesis_original_input(workflow: VerifiedWorkflowContract) -> str:
    from scholarlens.core.grounded_synthesis import ASPECT_IDS
    original = workflow.original_input
    if not isinstance(original, dict):
        raise ValueError("research synthesis workflow lacks structured original input")
    contract_versions = {item.name: item.version for item in workflow.contract_versions}
    if (
        contract_versions.get("grounded_synthesis") != "grounded-synthesis-v1"
        or contract_versions.get("claim_verification") != "multimodal-claim-verification-v1"
        or contract_versions.get("relationship_verification") != "multimodal-relationship-plan-v2"
    ):
        raise ValueError("research synthesis contract versions differ from workflow identity")
    if not (2 <= len(workflow.paper_ids) <= 5):
        raise ValueError("research synthesis workflow requires two to five unique papers")
    raw_papers = original.get("paper_ids")
    if not isinstance(raw_papers, (list, tuple)) or tuple(raw_papers) != workflow.paper_ids:
        raise ValueError("research synthesis original input must bind exact ordered paper scope")
    raw_aspects = original.get("aspect_ids")
    if (
        not isinstance(raw_aspects, (list, tuple))
        or not (1 <= len(raw_aspects) <= 5)
        or len(set(raw_aspects)) != len(raw_aspects)
        or any(not isinstance(item, str) or item not in ASPECT_IDS for item in raw_aspects)
    ):
        raise ValueError("research synthesis original input must bind valid unique aspect identities")
    if "topic" not in original:
        raise ValueError("research synthesis original input must explicitly bind topic (including None)")
    topic = original.get("topic")
    if topic is not None and (not isinstance(topic, str) or not topic.strip() or len(topic) > 1000):
        raise ValueError("research synthesis topic must be None or a nonblank string up to 1000 characters")
    input_kind = original.get("kind")
    if input_kind == "new_research_synthesis":
        if not _is_hex64(original.get("input_identity")) or not _is_hex64(original.get("plan_identity")):
            raise ValueError("new research synthesis requires exact input and plan identities")
        return input_kind
    if input_kind == "existing_research_synthesis":
        if not _is_hex64(original.get("result_id")) or not _is_hex64(original.get("candidate_id")):
            raise ValueError("existing research synthesis requires exact result and candidate identities")
        return input_kind
    raise ValueError("unsupported research synthesis workflow input kind")


def reuse_historical_result(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        *, result_id: str, workflow_kind: ParentWorkflowKind,
        role: str, reservation_id: str, reopen) -> Any:
    """Associate an explicitly reopened history item without charging current-workflow inference budget."""
    expected_kind = {
        "verified_qa": "grounded_qa",
        "verified_analysis": "structured_analysis",
        "research_synthesis": "grounded_synthesis",
    }[workflow.workflow_type]
    if role in {"grounded_parent", "analysis_group"} and workflow_kind != expected_kind:
        raise ValueError("historical parent workflow kind disagrees with verified workflow type")
    reopened = reopen(workflow.workspace_id, result_id)
    if getattr(reopened, "result_id", None) != result_id:
        raise ValueError("historical workflow result did not authoritatively reopen under the requested identity")
    persistence.bind_historical_workflow_result(workspace_id=workflow.workspace_id,
        workflow_id=workflow.workflow_id, reservation_id=reservation_id, result_id=result_id,
        role=role, paper_ids=workflow.paper_ids)
    return reopened


def validate_synthesis_relationship_candidate(persistence: ResearchPersistence,
        workflow: VerifiedWorkflowContract, candidate: RelationshipCandidate) -> RelationshipCandidate:
    """Authoritatively validate a synthesis relationship candidate against the persisted parent and supported claims."""
    from scholarlens.core.claim_verification import _digest as _claim_digest
    if workflow.workflow_type != "research_synthesis":
        raise ValueError("synthesis relationship validation requires a research synthesis workflow")
    candidate = RelationshipCandidate.model_validate(candidate.model_dump(mode="python"))
    if candidate.workspace_id != workflow.workspace_id or not set(candidate.paper_ids).issubset(workflow.paper_ids):
        raise ValueError("relationship proposition is outside the verified workflow scope")
    if len({item.paper_id for item in candidate.premises}) != len(candidate.premises):
        raise ValueError("relationship propositions require distinct-paper premises")
    associated_claims = {
        row["result_id"]
        for row in persistence.workflow_results(workflow.workspace_id, workflow.workflow_id, role="claim_verification")
    }
    for premise in candidate.premises:
        if premise.result_id not in associated_claims:
            raise ValueError("relationship premise is not associated with this workflow")
        ctx = open_supported_verification_premise_context(persistence, workflow.workspace_id, premise.result_id)
        claim = ctx.claim
        bindings = {item.candidate.evidence_id: item.candidate for item in ctx.batch.manifest.candidate_bindings}
        if (
            claim.candidate.candidate_id,
            claim.decision.decision_id,
            claim.candidate.paper_id,
            claim.candidate.original_text,
            claim.candidate.scientific_conditions,
            claim.candidate.relevant_limitations,
            ctx.batch.batch_identity,
            ctx.batch.manifest.manifest_id,
            claim.decision.evidence_basis,
            claim.decision.original_citation_sufficiency,
            _claim_digest(ctx.permission),
            tuple(bindings[eid] for eid in ctx.permission.cited_evidence_ids),
            tuple(bindings[eid] for eid in ctx.permission.supplementary_evidence_ids),
            tuple(bindings[eid] for eid in ctx.permission.accepted_caption_ids),
            ctx.permission.caption_relationships,
        ) != (
            premise.candidate_id,
            premise.decision_id,
            premise.paper_id,
            premise.finding,
            premise.conditions,
            premise.limitations,
            premise.parent_batch_identity,
            premise.parent_manifest_id,
            premise.evidence_basis,
            premise.original_citation_sufficiency,
            premise.permission_identity,
            premise.original_bindings,
            premise.supplementary_bindings,
            premise.caption_bindings,
            premise.caption_relationships,
        ):
            raise ValueError("relationship premise differs from its authoritative supported claim")
    _parents, candidates, parent_data = _authoritative_inventory(persistence, workflow)
    valid_ids = _authoritative_proposition_request_ids(persistence, workflow, candidates, parent_data)
    req = RelationshipCandidateInput(
        premise_result_ids=tuple(item.result_id for item in candidate.premises),
        proposition=candidate.proposition,
    )
    if _digest(req) not in valid_ids:
        raise ValueError("relationship proposition does not match an authoritative synthesis proposition")
    return candidate


def register_relationship_proposition(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        candidate: RelationshipCandidate) -> None:
    """Register one explicit Phase 6C.2 proposition after authoritatively reopening every premise."""
    if workflow.workflow_type == "research_synthesis":
        candidate = validate_synthesis_relationship_candidate(persistence, workflow, candidate)
        persistence.register_workflow_relationship_candidate(workspace_id=workflow.workspace_id,
            workflow_id=workflow.workflow_id, candidate=candidate)
        return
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


def _authoritative_proposition_request_ids(persistence: ResearchPersistence,
        workflow: VerifiedWorkflowContract, candidates: tuple[VerificationCandidate, ...],
        parent_data: dict[str, Any]) -> set[str]:
    if workflow.workflow_type == "verified_qa":
        v2_answers = [ans for ans in parent_data.values() if getattr(ans, "contract_version", None) == "grounded-qa-v2"
            and getattr(ans, "relationships", ())]
        if not v2_answers:
            return set()
        cand_by_finding = {item.finding_location.removeprefix("findings_by_id."): item.candidate_id for item in candidates}
        supported_claims: dict[str, str] = {}
        for row in persistence.workflow_results(workflow.workspace_id, workflow.workflow_id, role="claim_verification"):
            claim = open_saved_verification_claim(persistence, workflow.workspace_id, row["result_id"])
            if claim.decision.verdict == "supported":
                open_supported_verification_premise(persistence, workflow.workspace_id, row["result_id"])
                supported_claims[claim.candidate.candidate_id] = row["result_id"]
        valid_ids: set[str] = set()
        for ans in v2_answers:
            for prop in ans.relationships:
                prem_rids = [supported_claims.get(cand_by_finding.get(fid, "")) for fid in prop.premise_finding_ids]
                if any(rid is None for rid in prem_rids):
                    continue
                req = RelationshipCandidateInput(
                    premise_result_ids=tuple(rid for rid in prem_rids if rid is not None),
                    proposition=RelationshipProposition(
                        kind=prop.kind, text=prop.text, scientific_scope=prop.scientific_scope,
                        material_dimensions=prop.material_dimensions, target_dimensions=prop.target_dimensions,
                    ),
                )
                valid_ids.add(_digest(req))
        return valid_ids
    if workflow.workflow_type != "research_synthesis":
        return set()
    synthesis_parents = [
        cand for cand in parent_data.values()
        if getattr(cand, "contract_version", None) == "grounded-synthesis-v1" and getattr(cand, "relationships", ())
    ]
    if not synthesis_parents:
        return set()
    cand_by_finding: dict[str, VerificationCandidate] = {}
    for item in candidates:
        if item.workflow != "grounded_synthesis" or ".findings_by_id." not in item.finding_location:
            raise ValueError("synthesis verification candidate has invalid location format")
        _prefix, finding_id = item.finding_location.split(".findings_by_id.", 1)
        if finding_id in cand_by_finding:
            raise ValueError("duplicate synthesis finding identity in authoritative candidates")
        cand_by_finding[finding_id] = item
    parent_findings = {
        finding.finding_id: finding
        for parent in synthesis_parents
        for finding in parent.findings
    }
    expected_by_cid = {item.candidate_id: item for item in candidates}
    supported_claims: dict[str, str] = {}
    for row in persistence.workflow_results(workflow.workspace_id, workflow.workflow_id, role="claim_verification"):
        claim = open_saved_verification_claim(persistence, workflow.workspace_id, row["result_id"])
        expected_cand = expected_by_cid.get(claim.candidate.candidate_id)
        if expected_cand is None or claim.candidate != expected_cand:
            raise ValueError("persisted claim verification does not match synthesis parent candidate inventory")
        if claim.decision.verdict == "supported":
            open_supported_verification_premise(persistence, workflow.workspace_id, row["result_id"])
            supported_claims[claim.candidate.candidate_id] = row["result_id"]
    valid_ids: set[str] = set()
    for parent in synthesis_parents:
        for prop in parent.relationships:
            if not (2 <= len(prop.premise_finding_ids) <= 5):
                raise ValueError("synthesis proposition must reference two to five premises")
            if any(fid not in parent_findings or fid not in cand_by_finding for fid in prop.premise_finding_ids):
                raise ValueError("synthesis proposition references an unknown finding")
            premise_findings = [parent_findings[fid] for fid in prop.premise_finding_ids]
            if (
                len({item.paper_id for item in premise_findings}) != len(premise_findings)
                or any(item.paper_id not in workflow.paper_ids for item in premise_findings)
                or any(item.aspect_id != prop.aspect_id for item in premise_findings)
                or any(
                    cand_by_finding[fid].finding_location != f"aspects.{prop.aspect_id}.findings_by_id.{fid}"
                    for fid in prop.premise_finding_ids
                )
            ):
                raise ValueError("synthesis proposition requires distinct-paper premises within the same aspect")
            prem_rids = [supported_claims.get(cand_by_finding[fid].candidate_id) for fid in prop.premise_finding_ids]
            if any(rid is None for rid in prem_rids):
                continue
            req = RelationshipCandidateInput(
                premise_result_ids=tuple(rid for rid in prem_rids if rid is not None),
                proposition=RelationshipProposition(
                    kind=prop.kind, text=prop.text, scientific_scope=prop.scientific_scope,
                    material_dimensions=prop.material_dimensions, target_dimensions=prop.target_dimensions,
                ),
            )
            valid_ids.add(_digest(req))
    return valid_ids


_authoritative_qa_proposition_request_ids = _authoritative_proposition_request_ids


def record_candidate_execution_outcome(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        candidate_id: str, execution_state: Literal["not_attempted", "capacity_limited",
            "authorization_denied_or_unavailable", "cancelled", "operational_failure", "unknown_remote_outcome"],
        *, operation_id: str | None = None, stage_id: str | None = None, reason: str | None = None) -> None:
    """Record non-scientific execution coverage only for an authoritative persisted candidate."""
    _parents, candidates, parent_data = _authoritative_inventory(persistence, workflow)
    original_ids = {item.candidate_id for item in candidates}
    relationship_ids = {item["candidate_id"] for item in
        persistence.workflow_relationship_candidate_records(workflow.workspace_id, workflow.workflow_id)}
    if candidate_id not in original_ids | relationship_ids:
        prop_req_ids = _authoritative_proposition_request_ids(persistence, workflow, candidates, parent_data)
        if candidate_id not in prop_req_ids:
            raise ValueError("candidate execution outcome is outside the authoritative workflow inventory")
        if operation_id is not None or stage_id is not None or execution_state not in {
                "not_attempted", "capacity_limited", "authorization_denied_or_unavailable"}:
            raise PersistenceValidationError("unregistered proposition execution outcome must be pre-dispatch")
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
        *, qa_workflow=None, analysis_workflow=None, synthesis_workflow=None,
        parent_result_ids: tuple[str, ...] | None = None,
        validate_current_execution_outcomes: bool = True) -> tuple[tuple[str, ...], tuple[VerificationCandidate, ...], dict[str, Any]]:
    parent_ids, candidates, parent_data, _meta = _authoritative_inventory_with_meta(
        persistence, workflow, qa_workflow=qa_workflow, analysis_workflow=analysis_workflow,
        synthesis_workflow=synthesis_workflow,
        parent_result_ids=parent_result_ids,
        validate_current_execution_outcomes=validate_current_execution_outcomes)
    return parent_ids, candidates, parent_data


def _validate_analysis_parents_compatible(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        parent_rows: tuple[dict, ...], parent_ids: tuple[str, ...], parent_data: dict[str, Any],
        reservations: tuple[dict, ...]) -> None:
    if workflow.workflow_type != "verified_analysis":
        return
    input_kind = workflow.original_input.get("kind")
    if input_kind not in {"new_structured_analysis", "existing_structured_analysis"}:
        return
    seen_slots: set[tuple[str, str]] = set()
    config_keys: set[str] = set()
    snapshots_by_paper: dict[str, tuple[str, ...]] = {}
    expected_by_slot: dict[tuple[str, str], dict] = {}
    if input_kind == "existing_structured_analysis":
        expected_rids = tuple(workflow.original_input.get("result_ids", ()))
        if not expected_rids or len(set(expected_rids)) != len(expected_rids):
            raise ValueError("existing verified analysis requires unique original parent result identities")
        if any(item not in expected_rids for item in parent_ids):
            raise ValueError("verified analysis parent differs from the workflow original result inventory")
    else:
        raw_expected = workflow.original_input.get("expected_groups")
        if not isinstance(raw_expected, list) or not raw_expected:
            raise ValueError("new verified analysis requires structured expected group inventory")
        expected_by_slot = {(item["paper_id"], item["group_name"]): item for item in raw_expected}

    for row, result_id in zip(parent_rows, parent_ids, strict=True):
        saved = parent_data[result_id]
        slot = (saved.paper_id, saved.group_name)
        if slot in seen_slots:
            raise ValueError("verified analysis workflow has duplicate paper/group parent results")
        seen_slots.add(slot)
        result, _prov = persistence.load_result(workflow.workspace_id, result_id)
        stage, _stage_state = persistence.load_stage(workflow.workspace_id, result.operation_id, saved.group_name)
        manifest = persistence.load_manifest(workflow.workspace_id, result.manifest_id)
        req, _payload, _acc = persistence.load_prepared_request(
            workflow.workspace_id, result.operation_id, saved.group_name, manifest)
        cfg_digest = _digest({"configuration": stage.configuration_identity,
            "capability": stage.capability_profile_identity,
            "accounting": stage.accounting_policy_identity,
            "settings": req.settings})
        config_keys.add(cfg_digest)
        if len(config_keys) > 1:
            raise ValueError("verified analysis cannot combine groups with incompatible configurations")
        paper_snapshots = tuple(sorted({b.candidate.snapshot_id for b in manifest.candidate_bindings
            if b.candidate.paper_id == saved.paper_id}))
        prior_snaps = snapshots_by_paper.get(saved.paper_id)
        if prior_snaps is not None and prior_snaps != paper_snapshots:
            raise ValueError("verified analysis cannot combine groups from different source snapshots for a paper")
        snapshots_by_paper[saved.paper_id] = paper_snapshots

        if input_kind == "existing_structured_analysis":
            if row["association_kind"] != "historical_reuse":
                raise ValueError("existing verified analysis requires historical parent associations")
        else:
            expected = expected_by_slot.get(slot)
            if expected is None or expected.get("planned_status") not in {"ready", "cached"}:
                raise ValueError("verified analysis parent belongs to an excluded or unexpected group slot")
            if cfg_digest != expected.get("configuration_identity") or list(paper_snapshots) != expected.get("source_snapshot_ids"):
                raise ValueError("verified analysis parent configuration or source snapshots differ from original plan")
            if row["association_kind"] == "historical_reuse":
                if expected.get("planned_status") == "cached":
                    if result_id != expected.get("cache_result_id"):
                        raise ValueError("cached analysis parent differs from the planned cache identity")
                elif (result.manifest_id, req.request_identity) != (expected.get("manifest_id"), expected.get("request_identity")):
                    raise ValueError("historically reused analysis parent differs from the planned request")
            elif row["association_kind"] == "new_execution":
                if expected.get("planned_status") != "ready":
                    raise ValueError("newly executed analysis parent attached to a non-ready planned slot")
                reservation = next((item for item in reservations if item["reservation_id"] == row["reservation_id"]), None)
                if reservation is None or tuple(json.loads(reservation["paper_ids_json"])) != (saved.paper_id,):
                    raise ValueError("analysis parent reservation paper scope differs from its group paper")
                stage_bindings = json.loads(reservation["stage_bindings_json"])
                if not any(b.get("stage_id") == saved.group_name and b.get("request_identity") == req.request_identity
                        for b in stage_bindings):
                    raise ValueError("analysis parent reservation does not bind its exact group stage request")


def _authoritative_inventory_with_meta(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        *, qa_workflow=None, analysis_workflow=None, synthesis_workflow=None,
        parent_result_ids: tuple[str, ...] | None = None,
        validate_current_execution_outcomes: bool = True
        ) -> tuple[tuple[str, ...], tuple[VerificationCandidate, ...], dict[str, Any], dict[str, tuple[str, ...]]]:
    if workflow.workflow_type in {"verified_qa", "research_synthesis"}:
        role = "grounded_parent"
    elif workflow.workflow_type == "verified_analysis":
        role = "analysis_group"
    else:
        raise ValueError("unsupported verified workflow type")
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
    if workflow.workflow_type in {"verified_qa", "research_synthesis"} and len(parent_rows) != 1:
        raise ValueError("verified workflow requires exactly one authoritative grounded parent")
    parent_ids = tuple(row["result_id"] for row in parent_rows)
    contract_versions = {item.name: item.version for item in workflow.contract_versions}
    if workflow.original_input is None or not isinstance(workflow.original_input, dict):
        raise ValueError("verified workflow lacks its immutable structured original input")
    if workflow.workflow_type == "verified_qa":
        if contract_versions.get("grounded_qa") not in {"grounded-qa-v1", "grounded-qa-v2"}:
            raise ValueError("Q&A parent contract version differs from workflow identity")
        if not isinstance(workflow.original_input.get("question"), str) or not isinstance(workflow.original_input.get("task_kind"), str):
            raise ValueError("verified Q&A original input must bind question and task kind")
        input_kind = workflow.original_input.get("kind")
        if input_kind == "existing_grounded_qa":
            if parent_ids[0] != workflow.original_input.get("result_id"):
                raise ValueError("verified Q&A parent differs from the workflow original result identity")
        elif input_kind == "new_grounded_qa_v2" and contract_versions.get("grounded_qa") != "grounded-qa-v2":
            raise ValueError("new verified Q&A workflow requires grounded-qa-v2 contract version")
    elif workflow.workflow_type == "research_synthesis":
        input_kind = _validate_synthesis_original_input(workflow)
        if input_kind == "existing_research_synthesis" and parent_ids[0] != workflow.original_input.get("result_id"):
            raise ValueError("research synthesis parent differs from the workflow original result identity")
    elif workflow.workflow_type == "verified_analysis":
        if contract_versions.get("structured_analysis") != "structured-paper-analysis-v1":
            raise ValueError("analysis parent contract version differs from workflow identity")
        if (tuple(workflow.original_input.get("paper_ids", ())) != workflow.paper_ids or
                not isinstance(workflow.original_input.get("group_names"), (tuple, list)) or
                not workflow.original_input["group_names"] or
                len(set(workflow.original_input["group_names"])) != len(workflow.original_input["group_names"])):
            raise ValueError("verified analysis original input must bind exact papers and groups")
        input_kind = workflow.original_input.get("kind")
        if input_kind == "existing_structured_analysis":
            expected_rids = workflow.original_input.get("result_ids")
            if (not isinstance(expected_rids, (tuple, list)) or not expected_rids or
                    len(set(expected_rids)) != len(expected_rids)):
                raise ValueError("existing verified analysis must bind unique original result identities")
            if parent_result_ids is None and set(parent_ids) != set(expected_rids):
                raise ValueError("verified analysis parents differ from the workflow original result inventory")
        elif input_kind == "new_structured_analysis":
            if not isinstance(workflow.original_input.get("plan_identity"), str) or len(workflow.original_input["plan_identity"]) != 64:
                raise ValueError("new verified analysis requires its exact analysis plan identity")
        elif input_kind is not None:
            raise ValueError("unsupported verified analysis workflow input kind")
    candidates: list[VerificationCandidate] = []
    parent_data: dict[str, Any] = {}
    parent_capacity_exclusions: dict[str, tuple[str, ...]] = {}
    reservations = persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)["reservations"]
    for result_id in parent_ids:
        assoc = next(row for row in parent_rows if row["result_id"] == result_id)
        result, _provenance = persistence.load_result(workflow.workspace_id, result_id)
        reservation = next((item for item in reservations if item["reservation_id"] == assoc["reservation_id"]), None)
        if reservation is None or reservation["association_kind"] != assoc["association_kind"]:
            raise ValueError("parent result association lacks its exact workflow reservation")
        expected_reservation_role = "grounded_generation" if role in {"grounded_parent", "analysis_group"} else role
        if reservation["role"] != expected_reservation_role:
            raise ValueError("parent result reservation role is incompatible")
        if assoc["association_kind"] == "new_execution":
            if assoc["operation_id"] != result.operation_id or reservation["operation_id"] != result.operation_id:
                raise ValueError("new parent result is not owned by its exact child operation")
            op = persistence.load_operation_contract(workflow.workspace_id, result.operation_id)
            auth = persistence.load_authorization(workflow.workspace_id, op.authorization_id)
            if (auth.workflow_id, auth.workflow_role, auth.workflow_reservation_id) != (
                    workflow.workflow_id, expected_reservation_role, reservation["reservation_id"]):
                raise ValueError("new parent operation authorization does not belong to this workflow reservation")
        elif assoc["association_kind"] == "historical_reuse":
            if assoc["operation_id"] is not None or reservation["association_kind"] != "historical_reuse":
                raise ValueError("historical parent association has an incompatible operation binding")
            if (
                (workflow.workflow_type == "verified_qa" and workflow.original_input.get("kind") == "new_grounded_qa_v2")
                or (
                    workflow.workflow_type == "research_synthesis"
                    and workflow.original_input.get("kind") == "new_research_synthesis"
                )
            ):
                raise ValueError("new verified workflow cannot use historical parent association")
        else:
            raise ValueError("parent result association kind is unsupported")
        if workflow.workflow_type == "verified_qa":
            if (workflow.original_input.get("kind") == "existing_grounded_qa" and
                    assoc["association_kind"] != "historical_reuse"):
                raise ValueError("existing grounded Q&A workflow requires historical parent association")
            if (workflow.original_input.get("kind") == "new_grounded_qa_v2" and
                    assoc["association_kind"] != "new_execution"):
                raise ValueError("new grounded Q&A workflow requires new execution parent association")
            from scholarlens.core.grounded_qa import open_saved_answer
            saved = (qa_workflow.open_saved_answer(workflow.workspace_id, result_id) if qa_workflow is not None
                else open_saved_answer(persistence, workflow.workspace_id, result_id))
            if saved.answer is None:
                raise ValueError("grounded Q&A parent did not reopen with an answer")
            answer = saved.answer
            if (not isinstance(result.result, dict) or result.result.get("contract_version") != answer.contract_version or
                    answer.contract_version != contract_versions.get("grounded_qa") or
                    answer.workspace_id != workflow.workspace_id or answer.paper_ids != workflow.paper_ids or
                    answer.question != workflow.original_input["question"] or
                    answer.task_kind != workflow.original_input["task_kind"]):
                raise ValueError("grounded Q&A parent is incompatible with the workflow input or scope")
            parent_data[result_id] = saved.answer
            parent_capacity_exclusions[result_id] = saved.capacity_exclusions
            if not saved.answer.findings:
                continue
            candidates.extend(candidates_from_persisted_result(persistence, workflow.workspace_id,
                result_id, "grounded_qa", qa_workflow=qa_workflow))
        elif workflow.workflow_type == "research_synthesis":
            syn_kind = workflow.original_input.get("kind")
            if syn_kind == "existing_research_synthesis" and assoc["association_kind"] != "historical_reuse":
                raise ValueError("existing research synthesis workflow requires historical parent association")
            if syn_kind == "new_research_synthesis" and assoc["association_kind"] != "new_execution":
                raise ValueError("new research synthesis workflow requires new execution parent association")
            from scholarlens.core.grounded_synthesis import (
                GroundedSynthesisWorkflow,
                _load_synthesis_continuation,
                open_saved_synthesis,
            )
            if synthesis_workflow is not None:
                if (
                    not isinstance(synthesis_workflow, GroundedSynthesisWorkflow)
                    or synthesis_workflow.persistence.repository is not persistence.repository
                    or synthesis_workflow.persistence.database is not persistence.database
                ):
                    raise ValueError("synthesis workflow must share the authoritative persistence repository")
                saved = open_saved_synthesis(synthesis_workflow.persistence, workflow.workspace_id, result_id)
            else:
                saved = open_saved_synthesis(persistence, workflow.workspace_id, result_id)
            if saved.status != "synthesized" or saved.candidate is None or saved.manifest_id is None:
                raise ValueError("grounded synthesis parent did not reopen as a valid candidate")
            cand = saved.candidate
            if (
                not isinstance(result.result, dict)
                or result.result.get("contract_version") != cand.contract_version
                or cand.contract_version != contract_versions.get("grounded_synthesis")
                or cand.workspace_id != workflow.workspace_id
                or cand.paper_ids != workflow.paper_ids
                or cand.aspect_ids != tuple(workflow.original_input["aspect_ids"])
                or cand.topic != workflow.original_input["topic"]
                or saved.request.workspace_id != workflow.workspace_id
                or saved.request.paper_ids != workflow.paper_ids
                or saved.request.aspect_ids != tuple(workflow.original_input["aspect_ids"])
                or saved.request.topic != workflow.original_input["topic"]
            ):
                raise ValueError("grounded synthesis parent is incompatible with the workflow input or scope")
            if syn_kind == "new_research_synthesis":
                continuation = _load_synthesis_continuation(persistence, workflow.workspace_id, result.operation_id)
                if (
                    result.result.get("input_identity") != workflow.original_input["input_identity"]
                    or continuation.descriptor.input_identity != workflow.original_input["input_identity"]
                    or continuation.descriptor.plan_identity != workflow.original_input["plan_identity"]
                    or continuation.request_input != saved.request
                ):
                    raise ValueError("new research synthesis parent disagrees with workflow input or plan identity")
            elif (
                result_id != workflow.original_input["result_id"]
                or cand.candidate_id != workflow.original_input["candidate_id"]
            ):
                raise ValueError("existing research synthesis parent disagrees with workflow result or candidate identity")
            parent_data[result_id] = cand
            raw_cap_excl = result.result.get("capacity_exclusions", ())
            parent_capacity_exclusions[result_id] = tuple(raw_cap_excl) if isinstance(raw_cap_excl, (list, tuple)) else ()
            if not cand.findings:
                continue
            candidates.extend(candidates_from_persisted_result(persistence, workflow.workspace_id,
                result_id, "grounded_synthesis", synthesis_workflow=synthesis_workflow))
        elif workflow.workflow_type == "verified_analysis":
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
    _validate_analysis_parents_compatible(persistence, workflow, parent_rows, parent_ids, parent_data, reservations)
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
        relationship_ids = {item["candidate_id"] for item in
            persistence.workflow_relationship_candidate_records(workflow.workspace_id, workflow.workflow_id)}
        outcome_records = persistence.workflow_candidate_outcomes(workflow.workspace_id, workflow.workflow_id)
        extra_outcome_ids = {item["candidate_id"] for item in outcome_records} - (candidate_ids | relationship_ids)
        if extra_outcome_ids:
            prop_req_ids = _authoritative_proposition_request_ids(persistence, workflow, tuple(candidates), parent_data)
            if extra_outcome_ids - prop_req_ids:
                raise ValueError("workflow execution coverage contains a candidate outside its reopened parent results")
            for item in outcome_records:
                if item["candidate_id"] in extra_outcome_ids and (
                        item["operation_id"] is not None or item["stage_id"] is not None or
                        item["execution_state"] not in {"not_attempted", "capacity_limited", "authorization_denied_or_unavailable"}):
                    raise PersistenceValidationError("unregistered proposition execution outcome must be pre-dispatch")
        for item in outcome_records:
            persistence.validate_workflow_candidate_outcome_record(workspace_id=workflow.workspace_id,
                workflow_id=workflow.workflow_id, candidate_id=item["candidate_id"],
                execution_state=item["execution_state"], operation_id=item["operation_id"],
                stage_id=item["stage_id"])
    return parent_ids, tuple(candidates), parent_data, parent_capacity_exclusions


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
            non_released = [item for item in matching if item[0]["state"] != "released"]
            if not non_released:
                matching = [max(matching, key=lambda item: (item[0]["created_at_utc"], item[0]["reservation_id"]))]
            elif len(non_released) == 1:
                matching = non_released
            else:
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
        diagnostic_result_id = None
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
                diag_rows = connection.execute(
                    "SELECT result_id FROM research_results "
                    "WHERE workspace_id=? AND operation_id=? AND stage_id=? AND application_validation='invalid' "
                    "ORDER BY result_id",
                    (workspace_id, operation_id, binding["stage_id"]),
                ).fetchall()
                succeeded_attempts = {item.attempt_id for item in attempts if item.durable_outcome == "succeeded"}
                for diag_row in diag_rows:
                    diag_res, diag_prov = persistence.load_result(workspace_id, diag_row["result_id"])
                    if (diag_res.transport_outcome == "succeeded" and
                            diag_res.application_validation == "invalid" and
                            diag_res.semantic_verification == "unverified" and
                            diag_prov.kind == "inference_attempt" and
                            diag_prov.attempt_id in succeeded_attempts):
                        diagnostic_result_id = diag_row["result_id"]
                        break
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
            attempts=tuple(attempts), diagnostic_result_id=diagnostic_result_id,
            explicit_reason=explicit["reason"] if explicit is not None and explicit["operation_id"] is not None else None)


def _execution_state_for_missing_claim(persistence: ResearchPersistence, workflow_id: str,
        workspace_id: str, candidate_id: str) -> str:
    return _resolve_candidate_execution(persistence, workflow_id, workspace_id, candidate_id,
        "claim_verification").execution_state


def _execution_state_for_missing_relationship(persistence: ResearchPersistence, workflow_id: str,
        workspace_id: str, candidate_id: str) -> str:
    return _resolve_candidate_execution(persistence, workflow_id, workspace_id, candidate_id,
        "relationship_verification").execution_state


def _execution_reason_category(evidence: CandidateExecutionEvidence | None) -> PropositionReasonCategory:
    if evidence is None:
        return "unverified"
    state = evidence.execution_state
    if state == "capacity_limited":
        return "capacity_limited"
    if state == "authorization_denied_or_unavailable":
        if "configuration" in (evidence.explicit_reason or "").lower():
            return "configuration_unavailable"
        return "authorization_denied_or_unavailable"
    if state == "cancelled":
        return "cancelled"
    if state == "unknown_remote_outcome":
        return "unknown_remote_outcome"
    if state == "operational_failure":
        if evidence.stage_state_at_finalization == "completed" and evidence.diagnostic_result_id is None:
            return "pending_persistence"
        return "operational_failure"
    return "unverified"


def _blocked_premise_reason_category(premise_coverages: tuple[FinalizationCoverage, ...]) -> PropositionReasonCategory:
    if any(item.scientific_outcome == "unsupported" for item in premise_coverages):
        return "unsupported_premise"
    if any(item.scientific_outcome == "insufficient_evidence" for item in premise_coverages):
        return "insufficient_premise"
    priority = {
        "unknown_remote_outcome": 0,
        "pending_persistence": 1,
        "operational_failure": 2,
        "cancelled": 3,
        "authorization_denied_or_unavailable": 4,
        "configuration_unavailable": 5,
        "capacity_limited": 6,
        "unverified": 7,
    }
    categories: list[PropositionReasonCategory] = []
    for item in premise_coverages:
        if item.eligible_for_conclusion and item.scientific_outcome == "supported":
            continue
        if item.claim_result_id is None:
            cat = _execution_reason_category(item.execution_evidence)
            categories.append("unverified_premise" if cat == "unverified" else cat)
        else:
            categories.append("unverified_premise")
    if not categories:
        return "unverified_premise"
    return min(categories, key=lambda cat: priority.get(cat, 99))


def _build_qa_proposition_coverage(
        persistence: ResearchPersistence,
        workflow: VerifiedWorkflowContract,
        *,
        parent_answer: Any,
        candidates: tuple[VerificationCandidate, ...],
        claim_coverage: tuple[FinalizationCoverage, ...],
        registered_relationships: tuple[RelationshipCandidate, ...],
        relationship_coverage: tuple[RelationshipCoverage, ...],
        final_relationships: tuple[FinalizedRelationship, ...],
        assessments_by_cid: dict[str, tuple[SavedRelationshipAssessment, str]],
        unregistered_outcomes: dict[str, CandidateExecutionEvidence] | None = None,
        unregistered_default_reason: PropositionReasonCategory = "unverified",
        ) -> tuple[tuple[PropositionFinalizationCoverage, ...], tuple[FinalizedRelationship, ...]]:
    if parent_answer.contract_version == "grounded-qa-v1":
        if registered_relationships or relationship_coverage or final_relationships:
            raise ValueError("grounded Q&A v1 workflow cannot include relationship propositions or assessments")
        return (), final_relationships

    candidate_by_finding = {(item.finding_location.rsplit("findings_by_id.", 1)[-1] if workflow.workflow_type == "research_synthesis" else item.finding_location.removeprefix("findings_by_id.")): item for item in candidates}
    finding_cov_by_cid = {item.candidate.candidate_id: item for item in claim_coverage}
    registered_by_input: dict[str, RelationshipCandidate] = {}
    for reg in registered_relationships:
        req = RelationshipCandidateInput(
            premise_result_ids=tuple(p.result_id for p in reg.premises),
            proposition=reg.proposition,
        )
        req_key = _digest(req)
        if req_key in registered_by_input:
            raise ValueError("workflow contains duplicate registered relationship inputs")
        registered_by_input[req_key] = reg
    rel_cov_by_cid = {item.candidate.candidate_id: item for item in relationship_coverage}

    expected_by_input: dict[str, list[Any]] = {}
    for prop in parent_answer.relationships:
        prem_cands = [candidate_by_finding.get(fid) for fid in prop.premise_finding_ids]
        if any(c is None for c in prem_cands):
            raise ValueError("grounded v2 relationship references a missing finding candidate")
        prem_covs = tuple(finding_cov_by_cid[c.candidate_id] for c in prem_cands if c is not None)
        if all(c.eligible_for_conclusion and c.scientific_outcome == "supported" and c.claim_result_id is not None
                for c in prem_covs):
            req = RelationshipCandidateInput(
                premise_result_ids=tuple(c.claim_result_id for c in prem_covs if c.claim_result_id is not None),
                proposition=RelationshipProposition(
                    kind=prop.kind,
                    text=prop.text,
                    scientific_scope=prop.scientific_scope,
                    material_dimensions=prop.material_dimensions,
                    target_dimensions=prop.target_dimensions,
                ),
            )
            expected_by_input.setdefault(_digest(req), []).append(prop)

    if set(registered_by_input) - set(expected_by_input):
        raise ValueError("registered relationship proposition is absent from or incompatible with the authoritative grounded answer")

    proposition_coverage: list[PropositionFinalizationCoverage] = []
    for prop in parent_answer.relationships:
        prem_cands = tuple(candidate_by_finding[fid] for fid in prop.premise_finding_ids)
        prem_cids = tuple(c.candidate_id for c in prem_cands)
        prem_covs = tuple(finding_cov_by_cid[cid] for cid in prem_cids)
        prem_rids = tuple(c.claim_result_id for c in prem_covs)
        prem_outcomes = tuple(c.scientific_outcome for c in prem_covs)
        prem_states = tuple(c.execution_state for c in prem_covs)
        all_supported = all(
            c.eligible_for_conclusion and c.scientific_outcome == "supported" and c.claim_result_id is not None
            for c in prem_covs
        )
        if not all_supported:
            reason_cat = _blocked_premise_reason_category(prem_covs)
            proposition_coverage.append(PropositionFinalizationCoverage(
                proposition_id=prop.relationship_id,
                provider_ref=prop.relationship_ref if workflow.workflow_type == "research_synthesis" else prop.provider_ref,
                kind=prop.kind,
                text=prop.text,
                scientific_scope=prop.scientific_scope,
                material_dimensions=prop.material_dimensions,
                target_dimensions=prop.target_dimensions,
                premise_finding_ids=prop.premise_finding_ids,
                premise_candidate_ids=prem_cids,
                premise_claim_result_ids=prem_rids,
                premise_scientific_outcomes=prem_outcomes,
                premise_execution_states=prem_states,
                scientific_outcome="unverified",
                execution_state="blocked_by_premise",
                status_reason_category=reason_cat,
                eligible_for_conclusion=False,
                exclusion_or_withholding_reason="one or more exact proposition premises lack an authoritatively supported claim result",
            ))
            continue

        req = RelationshipCandidateInput(
            premise_result_ids=tuple(rid for rid in prem_rids if rid is not None),
            proposition=RelationshipProposition(
                kind=prop.kind,
                text=prop.text,
                scientific_scope=prop.scientific_scope,
                material_dimensions=prop.material_dimensions,
                target_dimensions=prop.target_dimensions,
            ),
        )
        req_key = _digest(req)
        shared_ids = tuple(item.relationship_id for item in expected_by_input[req_key]
            if item.relationship_id != prop.relationship_id)
        reg = registered_by_input.get(req_key)
        if reg is None:
            unreg_ev = None if unregistered_outcomes is None else unregistered_outcomes.get(req_key)
            if unreg_ev is not None:
                unreg_exec_state = unreg_ev.execution_state
                unreg_reason_cat = _execution_reason_category(unreg_ev)
                unreg_excl_reason = unreg_ev.explicit_reason or "relationship proposition was not prepared or registered"
            else:
                unreg_exec_state = "not_attempted"
                unreg_reason_cat = unregistered_default_reason
                unreg_excl_reason = (
                    "workflow verification budget exhausted before relationship preparation"
                    if unregistered_default_reason == "capacity_limited"
                    else "relationship proposition was not prepared or registered"
                )
            proposition_coverage.append(PropositionFinalizationCoverage(
                proposition_id=prop.relationship_id,
                provider_ref=prop.relationship_ref if workflow.workflow_type == "research_synthesis" else prop.provider_ref,
                kind=prop.kind,
                text=prop.text,
                scientific_scope=prop.scientific_scope,
                material_dimensions=prop.material_dimensions,
                target_dimensions=prop.target_dimensions,
                premise_finding_ids=prop.premise_finding_ids,
                premise_candidate_ids=prem_cids,
                premise_claim_result_ids=prem_rids,
                premise_scientific_outcomes=prem_outcomes,
                premise_execution_states=prem_states,
                canonical_request_identity=req_key,
                shared_with_proposition_ids=shared_ids,
                scientific_outcome="unverified",
                execution_state=unreg_exec_state,
                status_reason_category=unreg_reason_cat,
                execution_evidence=unreg_ev,
                eligible_for_conclusion=False,
                exclusion_or_withholding_reason=unreg_excl_reason,
            ))
            continue

        rcov = rel_cov_by_cid[reg.candidate_id]
        if rcov.result_id is not None:
            saved_rel, _rid = assessments_by_cid[reg.candidate_id]
            reason_cat: PropositionReasonCategory = (
                "withheld" if saved_rel.assessment.withheld else rcov.scientific_outcome
            )
            excl_reason = saved_rel.assessment.withholding_reason
            if not rcov.eligible_for_conclusion and excl_reason is None:
                excl_reason = saved_rel.assessment.justification
        else:
            reason_cat = _execution_reason_category(rcov.execution_evidence)
            excl_reason = None if rcov.execution_evidence is None else rcov.execution_evidence.explicit_reason
        proposition_coverage.append(PropositionFinalizationCoverage(
            proposition_id=prop.relationship_id,
            provider_ref=prop.relationship_ref if workflow.workflow_type == "research_synthesis" else prop.provider_ref,
            kind=prop.kind,
            text=prop.text,
            scientific_scope=prop.scientific_scope,
            material_dimensions=prop.material_dimensions,
            target_dimensions=prop.target_dimensions,
            premise_finding_ids=prop.premise_finding_ids,
            premise_candidate_ids=prem_cids,
            premise_claim_result_ids=prem_rids,
            premise_scientific_outcomes=prem_outcomes,
            premise_execution_states=prem_states,
            canonical_request_identity=req_key,
            canonical_candidate_id=reg.candidate_id,
            relationship_result_id=rcov.result_id,
            shared_with_proposition_ids=shared_ids,
            scientific_outcome=rcov.scientific_outcome,
            execution_state=rcov.execution_state,
            status_reason_category=reason_cat,
            execution_evidence=rcov.execution_evidence,
            eligible_for_conclusion=rcov.eligible_for_conclusion,
            exclusion_or_withholding_reason=excl_reason,
        ))

    updated_relationships = []
    for rel in final_relationships:
        req = RelationshipCandidateInput(
            premise_result_ids=rel.premise_claim_result_ids,
            proposition=rel.candidate.proposition,
        )
        pids = tuple(item.relationship_id for item in expected_by_input[_digest(req)])
        updated_relationships.append(rel.model_copy(update={"proposition_ids": pids}))
    return tuple(proposition_coverage), tuple(updated_relationships)


def _qa_requested_coverage_and_exclusions(
        workflow: VerifiedWorkflowContract,
        *,
        parent_answer: Any,
        capacity_exclusions: tuple[str, ...],
        candidates: tuple[VerificationCandidate, ...],
        claim_coverage: tuple[FinalizationCoverage, ...],
        proposition_coverage: tuple[PropositionFinalizationCoverage, ...],
        findings: tuple[FinalizedFinding, ...],
        relationships: tuple[FinalizedRelationship, ...],
        ) -> tuple[
            Literal["available_candidates_only", "complete_parent_inventory"],
            Literal["not_assessed", "complete", "partial", "abstained", "unverified"],
            Literal["complete", "partial", "abstained"],
            tuple[str, ...],
            tuple[str, ...],
        ]:
    covered_papers = parent_answer.covered_paper_ids
    missing_papers = tuple(paper for paper in workflow.paper_ids if paper not in covered_papers)
    rep_exclusions = parent_answer.representation_exclusions
    if (parent_answer.completeness == "abstained" and not rep_exclusions and not capacity_exclusions and
            not candidates and not proposition_coverage):
        requested_cov: Literal["not_assessed", "complete", "partial", "abstained", "unverified"] = "abstained"
    elif not candidates:
        requested_cov = "partial" if (rep_exclusions or capacity_exclusions) else "unverified"
    else:
        all_claims_done = all(item.claim_result_id is not None for item in claim_coverage)
        all_props_done = all(item.relationship_result_id is not None for item in proposition_coverage)
        answer_complete = (
            parent_answer.completeness == "complete"
            and not rep_exclusions
            and not capacity_exclusions
            and (parent_answer.task_kind != "cross_paper" or covered_papers == workflow.paper_ids)
        )
        if answer_complete and all_claims_done and all_props_done:
            requested_cov = "complete"
        elif (any(item.claim_result_id is not None for item in claim_coverage) or
                any(item.relationship_result_id is not None for item in proposition_coverage)):
            requested_cov = "partial"
        else:
            requested_cov = "unverified"

    if not findings and not relationships:
        status: Literal["complete", "partial", "abstained"] = "abstained"
    elif (all(item.eligible_for_conclusion for item in claim_coverage) and
            all(item.eligible_for_conclusion for item in proposition_coverage) and
            requested_cov == "complete"):
        status = "complete"
    else:
        status = "partial"

    reasons: list[str] = []
    if parent_answer.completeness == "abstained":
        reasons.append("grounded_answer_abstained")
    elif parent_answer.completeness == "partial":
        reasons.append("grounded_answer_partial")
    if missing_papers:
        reasons.append(f"missing_paper_coverage:{','.join(missing_papers)}")
    if rep_exclusions:
        reasons.append(f"representation_exclusions:{len(rep_exclusions)}")
    if capacity_exclusions:
        reasons.append(f"capacity_exclusions:{len(capacity_exclusions)}")
    if parent_answer.contract_version == "grounded-qa-v1" and len(parent_answer.paper_ids) > 1 and candidates:
        reasons.append("legacy_cross_paper_qa_v1_excluded")
    if any(not item.eligible_for_conclusion for item in claim_coverage):
        reasons.append("ineligible_or_unverified_findings")
    if any(item.scientific_outcome == "withheld" for item in proposition_coverage):
        reasons.append("withheld_relationship_assessments")
    if any(not item.eligible_for_conclusion for item in proposition_coverage):
        reasons.append("ineligible_or_unverified_propositions")
    if status == "abstained" and candidates:
        reasons.append("no_eligible_verified_conclusions")
    return "complete_parent_inventory", requested_cov, status, missing_papers, tuple(reasons)


def _resolve_analysis_group_execution(
        persistence: ResearchPersistence,
        workflow_id: str,
        workspace_id: str,
        paper_id: str,
        group_name: str,
        planned_status: str,
        planned_reason: str | None,
        ) -> tuple[AnalysisGroupStatus, AnalysisGroupExecutionEvidence | None, str | None]:
    if planned_status in {"insufficient_evidence", "capacity_limited", "preparation_failed"}:
        return planned_status, None, planned_reason
    with persistence.database.connection() as connection:
        reservations = connection.execute(
            "SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? "
            "AND role='grounded_generation' AND association_kind='new_execution' ORDER BY reservation_id",
            (workspace_id, workflow_id),
        ).fetchall()
        matching: list[tuple[Any, dict]] = []
        for reservation in reservations:
            if tuple(json.loads(reservation["paper_ids_json"])) != (paper_id,):
                continue
            bindings = json.loads(reservation["stage_bindings_json"])
            if not isinstance(bindings, list):
                raise PersistenceValidationError("analysis reservation has incompatible stage bindings")
            for binding in bindings:
                if binding.get("stage_id") == group_name:
                    matching.append((reservation, binding))
        if len(matching) > 1:
            non_released = [item for item in matching if item[0]["state"] != "released"]
            if not non_released:
                matching = [max(matching, key=lambda item: (item[0]["created_at_utc"], item[0]["reservation_id"]))]
            elif len(non_released) == 1:
                matching = non_released
            else:
                raise PersistenceValidationError("analysis group is ambiguously bound to multiple reservations")
        if not matching:
            return "missing", None, planned_reason or "analysis group result is absent from workflow"
        reservation, binding = matching[0]
        operation_id = reservation["operation_id"]
        reservation_id = reservation["reservation_id"]
        operation_state = None
        stage_state = None
        authorization_identity = None
        diagnostic_result_id = None
        attempts: list[ExecutionAttemptEvidence] = []
        reason = None
        if operation_id is None:
            if reservation["state"] == "released":
                group_status: AnalysisGroupStatus = "authorization_denied_or_unavailable"
                reason = "analysis generation authorization was denied or unavailable"
            elif reservation["state"] == "reserved":
                group_status = "not_attempted"
                reason = "pending analysis generation reservation"
            else:
                raise PersistenceValidationError("unattached analysis reservation has an incompatible state")
        else:
            op = connection.execute(
                "SELECT o.authorization_id,a.authorization_json,s.state FROM research_operations o "
                "JOIN research_authorizations a ON a.workspace_id=o.workspace_id AND a.authorization_id=o.authorization_id "
                "LEFT JOIN research_operation_state s ON s.workspace_id=o.workspace_id AND s.operation_id=o.operation_id "
                "WHERE o.workspace_id=? AND o.operation_id=?",
                (workspace_id, operation_id),
            ).fetchone()
            stage = connection.execute(
                "SELECT state FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                (workspace_id, operation_id, group_name),
            ).fetchone()
            if op is None or stage is None:
                raise PersistenceValidationError("analysis reservation references a missing operation or stage")
            authorization = deserialize_binary_record(op["authorization_json"], ResearchAuthorizationContract)
            if (authorization.workflow_id != workflow_id or authorization.workflow_role != "grounded_generation" or
                    authorization.workflow_reservation_id != reservation_id or
                    authorization.paper_ids != (paper_id,) or
                    authorization.purpose != reservation["purpose"] or
                    group_name not in {item.stage for item in authorization.stages}):
                raise PersistenceValidationError("analysis reservation authorization is incompatible")
            authorization_identity = authorization.authorization_identity
            operation_state, stage_state = op["state"], stage["state"]
            attempt_rows = connection.execute(
                "SELECT wa.attempt_id,wa.request_identity,wa.payload_identity,wa.accounting_identity,wa.estimated_tokens,wa.outcome,ao.outcome AS durable_outcome "
                "FROM research_workflow_attempts wa JOIN research_attempts ra USING(workspace_id,attempt_id) "
                "LEFT JOIN research_attempt_outcomes ao USING(workspace_id,attempt_id) "
                "WHERE wa.workspace_id=? AND wa.workflow_id=? AND wa.reservation_id=? AND wa.stage_id=? ORDER BY ra.attempt_number",
                (workspace_id, workflow_id, reservation_id, group_name),
            ).fetchall()
            attempts = [
                ExecutionAttemptEvidence(
                    attempt_id=item["attempt_id"],
                    request_identity=item["request_identity"],
                    payload_identity=item["payload_identity"],
                    accounting_identity=item["accounting_identity"],
                    estimated_reserved_tokens=item["estimated_tokens"],
                    outcome=item["outcome"],
                    durable_outcome=item["durable_outcome"],
                )
                for item in attempt_rows
            ]
            if stage_state == "outcome_unknown" or (stage_state == "in_flight" and attempts):
                group_status = "unknown_remote_outcome"
            elif stage_state == "failed" or (stage_state == "pending" and attempts):
                group_status = "operational_failure"
            elif operation_state in {"cancelled", "revoked"}:
                group_status = "cancelled"
            elif operation_state == "expired":
                group_status = "authorization_denied_or_unavailable"
            elif stage_state == "completed":
                diag_rows = connection.execute(
                    "SELECT result_id FROM research_results "
                    "WHERE workspace_id=? AND operation_id=? AND stage_id=? AND application_validation='invalid' "
                    "ORDER BY result_id",
                    (workspace_id, operation_id, group_name),
                ).fetchall()
                succeeded_attempts = {item.attempt_id for item in attempts if item.durable_outcome == "succeeded"}
                for diag_row in diag_rows:
                    diag_res, diag_prov = persistence.load_result(workspace_id, diag_row["result_id"])
                    if (diag_res.application_validation == "invalid" and
                            diag_res.semantic_verification == "unverified" and
                            diag_prov.kind == "inference_attempt" and
                            diag_prov.attempt_id in succeeded_attempts):
                        diagnostic_result_id = diag_row["result_id"]
                        break
                group_status = "operational_failure" if diagnostic_result_id is not None else "pending_persistence"
            elif stage_state in {"pending", "skipped"}:
                group_status = "not_attempted"
            else:
                raise PersistenceValidationError("analysis group stage execution state is incompatible")
        return group_status, AnalysisGroupExecutionEvidence(
            paper_id=paper_id,
            group_name=group_name,
            reservation_id=reservation_id,
            operation_id=operation_id,
            stage_id=group_name,
            authorization_identity=authorization_identity,
            stage_binding_identity=_digest(binding),
            reservation_state_at_finalization=reservation["state"],
            operation_state_at_finalization=operation_state,
            stage_state_at_finalization=stage_state,
            attempts=tuple(attempts),
            diagnostic_result_id=diagnostic_result_id,
            explicit_reason=reason,
        ), reason


def _validate_revision_group_execution_evidence(
        persistence: ResearchPersistence,
        workflow_id: str,
        workspace_id: str,
        paper_id: str,
        group_name: str,
        group_status: AnalysisGroupStatus,
        evidence: AnalysisGroupExecutionEvidence | None,
        *,
        planned_status: str,
        ) -> None:
    if planned_status in {"insufficient_evidence", "capacity_limited", "preparation_failed"}:
        if group_status != planned_status or evidence is not None:
            raise PersistenceValidationError("planned excluded analysis group disagrees with its execution coverage")
        return
    if evidence is None:
        if group_status != "missing":
            raise PersistenceValidationError("missing analysis group lacks revision execution evidence")
        return
    if (evidence.paper_id, evidence.group_name) != (paper_id, group_name):
        raise PersistenceValidationError("analysis group execution evidence identity mismatch")
    with persistence.database.connection() as connection:
        reservation = connection.execute(
            "SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND reservation_id=?",
            (workspace_id, workflow_id, evidence.reservation_id),
        ).fetchone()
        if (reservation is None or reservation["association_kind"] != "new_execution" or
                reservation["role"] != "grounded_generation" or
                tuple(json.loads(reservation["paper_ids_json"])) != (paper_id,)):
            raise PersistenceValidationError("analysis group execution evidence references an incompatible reservation")
        if evidence.operation_id is not None:
            if reservation["operation_id"] != evidence.operation_id:
                raise PersistenceValidationError("analysis group execution evidence operation mismatch")
        elif reservation["operation_id"] is not None:
            if evidence.reservation_state_at_finalization != "reserved" or group_status != "not_attempted":
                raise PersistenceValidationError("analysis group pre-authorization evidence is incompatible")
            later_auth_row = connection.execute(
                "SELECT a.authorization_json FROM research_operations o "
                "JOIN research_authorizations a USING(workspace_id,authorization_id) "
                "WHERE o.workspace_id=? AND o.operation_id=?",
                (workspace_id, reservation["operation_id"]),
            ).fetchone()
            if later_auth_row is None:
                raise PersistenceValidationError("analysis group later operation lacks authorization")
            later_auth = deserialize_binary_record(later_auth_row["authorization_json"], ResearchAuthorizationContract)
            if (later_auth.workflow_id != workflow_id or later_auth.workflow_role != "grounded_generation" or
                    later_auth.workflow_reservation_id != evidence.reservation_id or
                    later_auth.paper_ids != (paper_id,) or
                    later_auth.purpose != reservation["purpose"] or
                    group_name not in {item.stage for item in later_auth.stages}):
                raise PersistenceValidationError("analysis group later authorization binding is incompatible")
        bindings = json.loads(reservation["stage_bindings_json"])
        binding = next((item for item in bindings if item.get("stage_id") == group_name), None)
        if binding is None or _digest(binding) != evidence.stage_binding_identity:
            raise PersistenceValidationError("analysis group execution evidence differs from exact stage binding")
        if evidence.operation_id is not None:
            auth_row = connection.execute(
                "SELECT a.authorization_json FROM research_operations o "
                "JOIN research_authorizations a USING(workspace_id,authorization_id) "
                "WHERE o.workspace_id=? AND o.operation_id=?",
                (workspace_id, evidence.operation_id),
            ).fetchone()
            if auth_row is None:
                raise PersistenceValidationError("analysis group execution evidence references missing authorization")
            authorization = deserialize_binary_record(auth_row["authorization_json"], ResearchAuthorizationContract)
            if (authorization.workflow_id != workflow_id or authorization.workflow_role != "grounded_generation" or
                    authorization.workflow_reservation_id != evidence.reservation_id or
                    authorization.paper_ids != (paper_id,) or
                    authorization.authorization_identity != evidence.authorization_identity or
                    authorization.purpose != reservation["purpose"] or
                    group_name not in {item.stage for item in authorization.stages}):
                raise PersistenceValidationError("analysis group authorization binding is incompatible")
        elif evidence.authorization_identity is not None:
            raise PersistenceValidationError("unattached analysis group evidence invents authorization")
        for attempt in evidence.attempts:
            durable = connection.execute(
                "SELECT ra.operation_id,ra.stage_id,ra.request_identity,ra.payload_identity,ra.accounting_identity,"
                "ra.estimated_reserved_tokens,wa.reservation_id,wa.workflow_id,ao.outcome AS durable_outcome "
                "FROM research_attempts ra JOIN research_workflow_attempts wa USING(workspace_id,attempt_id) "
                "LEFT JOIN research_attempt_outcomes ao USING(workspace_id,attempt_id) "
                "WHERE ra.workspace_id=? AND ra.attempt_id=?",
                (workspace_id, attempt.attempt_id),
            ).fetchone()
            if (durable is None or (durable["operation_id"], durable["stage_id"], durable["request_identity"],
                    durable["payload_identity"], durable["accounting_identity"], durable["estimated_reserved_tokens"],
                    durable["reservation_id"], durable["workflow_id"]) != (evidence.operation_id, group_name,
                    attempt.request_identity, attempt.payload_identity, attempt.accounting_identity,
                    attempt.estimated_reserved_tokens, evidence.reservation_id, workflow_id)):
                raise PersistenceValidationError("analysis group attempt identity is substituted")
            if (attempt.durable_outcome is None and attempt.outcome != "in_flight" or
                    attempt.durable_outcome is not None and attempt.outcome != attempt.durable_outcome):
                raise PersistenceValidationError("analysis group attempt outcome is internally inconsistent")
            if attempt.durable_outcome is not None and durable["durable_outcome"] != attempt.durable_outcome:
                raise PersistenceValidationError("analysis group durable attempt outcome is missing or changed")
        if evidence.diagnostic_result_id is not None:
            diag_res, diag_prov = persistence.load_result(workspace_id, evidence.diagnostic_result_id)
            succeeded_attempts = {item.attempt_id for item in evidence.attempts if item.durable_outcome == "succeeded"}
            if (group_status != "operational_failure" or evidence.stage_state_at_finalization != "completed" or
                    diag_res.workspace_id != workspace_id or diag_res.operation_id != evidence.operation_id or
                    diag_res.stage_id != group_name or diag_res.application_validation != "invalid" or
                    diag_res.semantic_verification != "unverified" or diag_prov.kind != "inference_attempt" or
                    diag_prov.attempt_id not in succeeded_attempts):
                raise PersistenceValidationError("analysis group diagnostic binding is invalid")
        if group_status == "unknown_remote_outcome" and not (
                any(item.durable_outcome == "outcome_unknown" for item in evidence.attempts) or
                (evidence.stage_state_at_finalization == "in_flight" and any(
                    item.outcome == "in_flight" and item.durable_outcome is None for item in evidence.attempts))):
            raise PersistenceValidationError("historical analysis unknown outcome lacks durable attempt evidence")
        if group_status == "operational_failure" and not (
                any(item.durable_outcome in {"provider_rejected", "response_unusable"} or
                    item.outcome in {"provider_rejected", "response_unusable", "rate_limited"}
                    for item in evidence.attempts) or
                (evidence.diagnostic_result_id is not None and evidence.stage_state_at_finalization == "completed")):
            raise PersistenceValidationError("historical analysis operational failure lacks failed-attempt or diagnostic evidence")
        if group_status == "pending_persistence" and not (
                evidence.diagnostic_result_id is None and evidence.stage_state_at_finalization == "completed" and
                any(item.durable_outcome == "succeeded" for item in evidence.attempts)):
            raise PersistenceValidationError("historical analysis pending persistence lacks completed attempt evidence")
        if group_status == "cancelled" and evidence.operation_state_at_finalization not in {"cancelled", "revoked"}:
            raise PersistenceValidationError("historical analysis cancellation lacks operation evidence")
        if group_status == "authorization_denied_or_unavailable" and not (
                (evidence.reservation_state_at_finalization == "released" and evidence.operation_id is None) or
                evidence.operation_state_at_finalization == "expired"):
            raise PersistenceValidationError("historical analysis authorization denial lacks reservation evidence")
        if group_status == "not_attempted":
            valid_unattached = evidence.operation_id is None and evidence.reservation_state_at_finalization == "reserved"
            valid_stage = evidence.operation_id is not None and evidence.stage_state_at_finalization in {"pending", "skipped"} and not evidence.attempts
            if not (valid_unattached or valid_stage):
                raise PersistenceValidationError("historical analysis undispatched state contradicts stage evidence")


def _build_analysis_finalization_coverage(
        persistence: ResearchPersistence,
        workflow: VerifiedWorkflowContract,
        *,
        parent_ids: tuple[str, ...],
        parent_data: dict[str, Any],
        candidates: tuple[VerificationCandidate, ...],
        claim_coverage: tuple[FinalizationCoverage, ...],
        findings: tuple[FinalizedFinding, ...],
        existing_group_evidence: dict[tuple[str, str], tuple[AnalysisGroupStatus, AnalysisGroupExecutionEvidence | None, str | None]] | None = None,
        ) -> tuple[
            tuple[AnalysisGroupFinalizationCoverage, ...],
            tuple[AnalysisFieldFinalizationCoverage, ...],
            Literal["available_candidates_only", "complete_parent_inventory"],
            Literal["not_assessed", "complete", "partial", "abstained", "unverified"],
            Literal["complete", "partial", "abstained"],
            tuple[str, ...],
            tuple[str, ...],
        ]:
    from scholarlens.core.analysis import EXTRACTION_GROUPS

    input_kind = workflow.original_input.get("kind")
    group_names = tuple(workflow.original_input.get("group_names", ()))
    expected_by_slot: dict[tuple[str, str], dict] = {}
    if input_kind == "new_structured_analysis":
        expected_by_slot = {
            (item["paper_id"], item["group_name"]): item
            for item in workflow.original_input.get("expected_groups", ())
        }
    group_defs = {item.name: item for item in EXTRACTION_GROUPS}
    parent_by_slot = {(parent_data[pid].paper_id, parent_data[pid].group_name): parent_data[pid] for pid in parent_ids}
    cov_by_loc = {
        (item.candidate.parent_result_id, item.candidate.finding_location): item
        for item in claim_coverage
    }

    group_coverages: list[AnalysisGroupFinalizationCoverage] = []
    field_coverages: list[AnalysisFieldFinalizationCoverage] = []
    for paper_id in workflow.paper_ids:
        for group_name in group_names:
            group_def = group_defs.get(group_name)
            if group_def is None:
                raise ValueError(f"unknown structured analysis extraction group: {group_name}")
            slot_meta = expected_by_slot.get((paper_id, group_name), {})
            planned_status = slot_meta.get("planned_status", "existing") if input_kind == "new_structured_analysis" else "existing"
            planned_reason = slot_meta.get("reason")
            saved = parent_by_slot.get((paper_id, group_name))
            if saved is None:
                if existing_group_evidence is not None and (paper_id, group_name) in existing_group_evidence:
                    grp_status, grp_evidence, grp_reason = existing_group_evidence[(paper_id, group_name)]
                else:
                    grp_status, grp_evidence, grp_reason = _resolve_analysis_group_execution(
                        persistence,
                        workflow.workflow_id,
                        workflow.workspace_id,
                        paper_id,
                        group_name,
                        planned_status,
                        planned_reason,
                    )
                group_coverages.append(AnalysisGroupFinalizationCoverage(
                    paper_id=paper_id,
                    group_name=group_name,
                    planned_status=planned_status,
                    group_status=grp_status,
                    extraction_status=None,
                    result_id=None,
                    operation_id=None if grp_evidence is None else grp_evidence.operation_id,
                    representation_exclusions=(),
                    execution_evidence=grp_evidence,
                    finding_count=0,
                    supported_finding_count=0,
                    all_findings_verified=False,
                    all_findings_supported=False,
                    reason=grp_reason,
                ))
                for field_def in group_def.fields:
                    field_coverages.append(AnalysisFieldFinalizationCoverage(
                        paper_id=paper_id,
                        group_name=group_name,
                        field_name=field_def.name,
                        extraction_status=None,
                        supported_count=0,
                        unsupported_count=0,
                        insufficient_count=0,
                        unverified_count=0,
                        field_status="not_extracted",
                        all_findings_supported=False,
                    ))
                continue

            grp_findings = 0
            grp_supported = 0
            grp_verified = 0
            for field_def in group_def.fields:
                field_res = saved.result.fields[field_def.name]
                fcovs = [
                    cov_by_loc[(saved.result_id, f"fields.{field_def.name}.findings[{idx}]")]
                    for idx in range(len(field_res.findings))
                ]
                grp_findings += len(fcovs)
                f_ids = tuple(item.candidate.candidate_id for item in fcovs)
                c_rids = tuple(item.claim_result_id for item in fcovs)
                outcomes = tuple(item.scientific_outcome for item in fcovs)
                exec_states = tuple(item.execution_state for item in fcovs)
                sup = sum(1 for item in fcovs if item.eligible_for_conclusion and item.scientific_outcome == "supported")
                unsup = sum(1 for item in fcovs if item.scientific_outcome == "unsupported")
                insuf = sum(1 for item in fcovs if item.scientific_outcome == "insufficient_evidence")
                unv = sum(1 for item in fcovs if item.scientific_outcome == "unverified")
                grp_supported += sup
                grp_verified += sum(1 for item in fcovs if item.claim_result_id is not None)
                if field_res.status == "insufficient_evidence":
                    f_status: AnalysisFieldStatus = "insufficient_evidence"
                    f_all_sup = False
                elif sup == len(fcovs) and field_res.status == "extracted":
                    f_status = "complete_supported"
                    f_all_sup = True
                elif sup > 0:
                    f_status = "partial_supported"
                    f_all_sup = False
                elif unsup > 0:
                    f_status = "unsupported"
                    f_all_sup = False
                elif insuf == len(fcovs):
                    f_status = "insufficient_evidence"
                    f_all_sup = False
                else:
                    f_status = "unverified"
                    f_all_sup = False
                field_coverages.append(AnalysisFieldFinalizationCoverage(
                    paper_id=paper_id,
                    group_name=group_name,
                    field_name=field_def.name,
                    extraction_status=field_res.status,
                    finding_ids=f_ids,
                    claim_result_ids=c_rids,
                    scientific_outcomes=outcomes,
                    execution_states=exec_states,
                    supported_count=sup,
                    unsupported_count=unsup,
                    insufficient_count=insuf,
                    unverified_count=unv,
                    field_status=f_status,
                    all_findings_supported=f_all_sup,
                ))
            group_coverages.append(AnalysisGroupFinalizationCoverage(
                paper_id=paper_id,
                group_name=group_name,
                planned_status=planned_status,
                group_status="completed",
                extraction_status=saved.status,
                result_id=saved.result_id,
                operation_id=saved.operation_id,
                representation_exclusions=saved.representation_exclusions,
                execution_evidence=None,
                finding_count=grp_findings,
                supported_finding_count=grp_supported,
                all_findings_verified=(grp_verified == grp_findings),
                all_findings_supported=(grp_findings > 0 and grp_supported == grp_findings and saved.status == "extracted"),
                reason=None,
            ))

    missing_papers = tuple(
        paper_id
        for paper_id in workflow.paper_ids
        if not any(g.paper_id == paper_id and g.group_status == "completed" for g in group_coverages)
    )
    all_groups_done = all(g.group_status == "completed" for g in group_coverages)
    no_rep_exclusions = not any(g.representation_exclusions for g in group_coverages)
    if not candidates:
        if all_groups_done and no_rep_exclusions:
            requested_cov: Literal["not_assessed", "complete", "partial", "abstained", "unverified"] = "abstained"
        elif any(g.group_status == "completed" or g.group_status in {"insufficient_evidence", "capacity_limited"}
                 for g in group_coverages):
            requested_cov = "partial"
        else:
            requested_cov = "unverified"
    else:
        all_claims_done = all(item.claim_result_id is not None for item in claim_coverage)
        if all_groups_done and no_rep_exclusions and all_claims_done:
            requested_cov = "complete"
        elif (any(item.claim_result_id is not None for item in claim_coverage) or
              any(g.group_status == "completed" for g in group_coverages)):
            requested_cov = "partial"
        else:
            requested_cov = "unverified"

    if not findings:
        status: Literal["complete", "partial", "abstained"] = "abstained"
    elif (requested_cov == "complete" and
          all(f.field_status == "complete_supported" for f in field_coverages)):
        status = "complete"
    else:
        status = "partial"

    reasons: list[str] = []
    incomplete_count = sum(1 for g in group_coverages if g.group_status != "completed")
    if incomplete_count:
        reasons.append(f"incomplete_groups:{incomplete_count}")
    if missing_papers:
        reasons.append(f"missing_paper_coverage:{','.join(missing_papers)}")
    rep_excl_count = sum(len(g.representation_exclusions) for g in group_coverages)
    if rep_excl_count:
        reasons.append(f"representation_exclusions:{rep_excl_count}")
    partial_fields = sum(1 for f in field_coverages if f.extraction_status == "partial_evidence")
    if partial_fields:
        reasons.append(f"partial_evidence_fields:{partial_fields}")
    insuf_fields = sum(1 for f in field_coverages if f.extraction_status == "insufficient_evidence")
    if insuf_fields:
        reasons.append(f"insufficient_evidence_fields:{insuf_fields}")
    if any(not item.eligible_for_conclusion for item in claim_coverage):
        reasons.append("ineligible_or_unverified_findings")
    if status == "abstained" and (candidates or any(g.group_status == "completed" for g in group_coverages)):
        reasons.append("no_eligible_verified_conclusions")
    return (
        tuple(group_coverages),
        tuple(field_coverages),
        "complete_parent_inventory",
        requested_cov,
        status,
        missing_papers,
        tuple(reasons),
    )


def _synthesis_pending_work(persistence, workspace_id, coverage, captured=None):
    result = []
    captured_by_id = None if captured is None else {item.candidate_id: item for item in captured}
    for item in coverage:
        ev = item.execution_evidence
        if ev is None or ev.operation_id is None:
            continue
        if (ev.execution_state == "not_attempted" and ev.stage_state_at_finalization == "pending"
                and ev.operation_state_at_finalization in {"authorized", "queued", "in_flight"}):
            pending = SynthesisPendingWork(candidate_id=ev.candidate_id, state="pending")
        elif (ev.stage_state_at_finalization == "completed" and ev.diagnostic_result_id is None
                and any(a.durable_outcome == "succeeded" for a in ev.attempts)):
            if captured_by_id is None:
                ids = tuple(rid for rid in persistence.result_ids_for_stage(workspace_id, ev.operation_id, ev.stage_id)
                    if persistence.load_result(workspace_id, rid)[0].application_validation == "valid")
            else:
                old = captured_by_id.get(ev.candidate_id)
                if old is None:
                    raise PersistenceValidationError("historical synthesis omits pending persistence coverage")
                ids = old.result_ids
            for rid in ids:
                saved, provenance = persistence.load_result(workspace_id, rid)
                if (saved.operation_id != ev.operation_id or saved.stage_id != ev.stage_id or
                        saved.application_validation != "valid" or provenance.attempt_id not in
                        {a.attempt_id for a in ev.attempts if a.durable_outcome == "succeeded"}):
                    raise PersistenceValidationError("pending synthesis result is outside captured execution")
            pending = SynthesisPendingWork(candidate_id=ev.candidate_id,
                state="awaiting_association" if ids else "awaiting_persistence", result_ids=ids)
        else:
            continue
        result.append(pending)
    if captured is not None and tuple(result) != captured:
        raise PersistenceValidationError("historical synthesis pending coverage is inconsistent")
    return tuple(result)


def _synthesis_finalization_data(parent, capacity_exclusions, claim_coverage, proposition_coverage, parent_payload):
    by_fid = {item.finding_location.rsplit("findings_by_id.", 1)[-1]: item for item in
        (coverage.candidate for coverage in claim_coverage)}
    coverage_by_id = {item.candidate.candidate_id: item for item in claim_coverage}
    findings = {item.finding_id: item for item in parent.findings}
    conclusions = []
    for finding in parent.findings:
        coverage = coverage_by_id[by_fid[finding.finding_id].candidate_id]
        if coverage.scientific_outcome == "insufficient_evidence":
            conclusions.append(SynthesisConclusion(source_id=finding.finding_id, aspect_id=finding.aspect_id,
                finding_ids=(finding.finding_id,), paper_ids=(finding.paper_id,),
                classification="insufficient_evidence", scientific_scope=finding.text,
                verification_result_id=coverage.claim_result_id))
    for original, coverage in zip(parent.relationships, proposition_coverage, strict=True):
        classification = None
        if coverage.scientific_outcome == "insufficient_evidence":
            classification = "insufficient_evidence"
        elif coverage.eligible_for_conclusion:
            classification = {"agreement": "consensus", "disagreement": "potential_disagreement",
                "contradiction": "potential_disagreement"}.get(original.kind)
        if classification is not None:
            conclusions.append(SynthesisConclusion(source_id=original.relationship_id, aspect_id=original.aspect_id,
                finding_ids=original.premise_finding_ids,
                paper_ids=tuple(findings[fid].paper_id for fid in original.premise_finding_ids),
                classification=classification, scientific_scope=original.scientific_scope,
                verification_result_id=coverage.relationship_result_id, relationship_kind=original.kind))
    return SynthesisFinalizationData(parent_candidate_id=parent.candidate_id, aspect_ids=parent.aspect_ids,
        topic=parent.topic, positions=parent.positions, limitations=parent.limitations,
        capacity_exclusions=capacity_exclusions,
        representation_exclusions=tuple(parent_payload["representation_exclusions"]),
        retrieval_gaps=tuple(parent_payload["retrieval_gaps"]), conclusions=tuple(conclusions))


def build_verified_finalization(persistence: ResearchPersistence, workflow: VerifiedWorkflowContract,
        *, qa_workflow=None, analysis_workflow=None) -> VerifiedFinalizationSnapshot:
    """Reopen the full ledger inventory and deterministically assemble eligible supported results."""
    record = persistence.workflow_record(workflow.workspace_id, workflow.workflow_id)
    if not _same_canonical_value(VerifiedWorkflowContract.model_validate_json(
            json.dumps(record["workflow_json"])), workflow):
        raise ValueError("finalization workflow contract differs from its durable identity")
    parent_ids, candidates, parent_data, parent_capacity = _authoritative_inventory_with_meta(
        persistence, workflow, qa_workflow=qa_workflow, analysis_workflow=analysis_workflow)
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
            if (workflow.workflow_type == "verified_qa" and parent_answer is not None and
                    parent_answer.contract_version == "grounded-qa-v1" and len(parent_answer.paper_ids) > 1):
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
    if workflow.workflow_type == "research_synthesis":
        parent = parent_data[parent_ids[0]]
        outcomes = {row["candidate_id"]: CandidateExecutionEvidence(candidate_id=row["candidate_id"],
            execution_state=row["execution_state"], source="explicit_outcome", explicit_reason=row["reason"])
            for row in persistence.workflow_candidate_outcomes(workflow.workspace_id, workflow.workflow_id)
            if row["operation_id"] is None and row["stage_id"] is None}
        props, rels = _build_qa_proposition_coverage(persistence, workflow, parent_answer=parent,
            candidates=candidates, claim_coverage=tuple(claim_coverage), registered_relationships=registered_relationships,
            relationship_coverage=tuple(relationship_coverage), final_relationships=tuple(final_relationships),
            assessments_by_cid=relationships_by_candidate, unregistered_outcomes=outcomes)
        data = _synthesis_finalization_data(parent, parent_capacity[parent_ids[0]], tuple(claim_coverage), props, persistence.load_result(workflow.workspace_id, parent_ids[0])[0].result)
        data = data.model_copy(update={"pending_work": _synthesis_pending_work(persistence, workflow.workspace_id,
            (*claim_coverage, *relationship_coverage))})
        status = "abstained" if not findings and not rels else "complete" if (
            all(c.eligible_for_conclusion for c in claim_coverage) and all(c.eligible_for_conclusion for c in props)
            and all(p.finding_ids for p in parent.positions)) else "partial"
        provisional = VerifiedFinalizationSnapshot(contract_version=SYNTHESIS_FINALIZATION_CONTRACT_VERSION,
            semantic_identity="0" * 64, workflow_id=workflow.workflow_id, workflow_type=workflow.workflow_type,
            workspace_id=workflow.workspace_id, paper_ids=workflow.paper_ids, parent_result_ids=parent_ids,
            candidates=candidates, findings=tuple(findings), relationships=rels, finding_coverage=tuple(claim_coverage),
            relationship_coverage=tuple(relationship_coverage), proposition_coverage=props, synthesis=data,
            verification_scope="complete_parent_inventory", requested_operation_coverage=("unverified" if not claim_rows else status),
            status=status, semantic_status="supported" if findings or rels else
                "insufficient" if data.conclusions else "unverified")
    elif workflow.workflow_type == "verified_qa":
        parent_answer = parent_data[parent_ids[0]]
        cap_exclusions = parent_capacity.get(parent_ids[0], ())
        budget_exhausted = (
            record["tokens_reserved"] + record["tokens_consumed"] >= record["token_ceiling"] or
            record["requests_reserved"] + record["request_attempts"] >= record["request_ceiling"] or
            bool(record["budget_overrun"])
        )
        unregistered_outcomes = {
            row["candidate_id"]: CandidateExecutionEvidence(
                candidate_id=row["candidate_id"],
                execution_state=row["execution_state"],
                source="explicit_outcome",
                explicit_reason=row["reason"],
            )
            for row in persistence.workflow_candidate_outcomes(workflow.workspace_id, workflow.workflow_id)
            if row["operation_id"] is None and row["stage_id"] is None
        }
        prop_cov, final_rels_tuple = _build_qa_proposition_coverage(
            persistence,
            workflow,
            parent_answer=parent_answer,
            candidates=candidates,
            claim_coverage=tuple(claim_coverage),
            registered_relationships=registered_relationships,
            relationship_coverage=tuple(relationship_coverage),
            final_relationships=tuple(final_relationships),
            assessments_by_cid=relationships_by_candidate,
            unregistered_outcomes=unregistered_outcomes,
            unregistered_default_reason="capacity_limited" if budget_exhausted else "unverified",
        )
        ver_scope, req_cov, status, missing_papers, excl_reasons = _qa_requested_coverage_and_exclusions(
            workflow,
            parent_answer=parent_answer,
            capacity_exclusions=cap_exclusions,
            candidates=candidates,
            claim_coverage=tuple(claim_coverage),
            proposition_coverage=prop_cov,
            findings=tuple(findings),
            relationships=final_rels_tuple,
        )
        provisional = VerifiedFinalizationSnapshot(
            contract_version=QA_FINALIZATION_CONTRACT_VERSION,
            semantic_identity="0" * 64,
            workflow_id=workflow.workflow_id,
            workflow_type=workflow.workflow_type,
            workspace_id=workflow.workspace_id,
            paper_ids=workflow.paper_ids,
            verification_scope=ver_scope,
            requested_operation_coverage=req_cov,
            answer_completeness=parent_answer.completeness,
            covered_paper_ids=parent_answer.covered_paper_ids,
            missing_paper_ids=missing_papers,
            representation_exclusions=parent_answer.representation_exclusions,
            capacity_exclusions=cap_exclusions,
            parent_result_ids=parent_ids,
            candidates=candidates,
            findings=tuple(findings),
            relationships=final_rels_tuple,
            finding_coverage=tuple(claim_coverage),
            relationship_coverage=tuple(relationship_coverage),
            proposition_coverage=prop_cov,
            exclusion_reasons=excl_reasons,
            status=status,
            semantic_status="supported" if findings or final_rels_tuple else "insufficient",
        )
    elif workflow.workflow_type == "verified_analysis" and workflow.original_input.get("kind") in {
            "new_structured_analysis", "existing_structured_analysis"}:
        if registered_relationships or relationship_coverage or final_relationships:
            raise ValueError("verified structured analysis cannot contain relationship assessments")
        group_cov, field_cov, ver_scope, req_cov, status, missing_papers, excl_reasons = _build_analysis_finalization_coverage(
            persistence,
            workflow,
            parent_ids=parent_ids,
            parent_data=parent_data,
            candidates=candidates,
            claim_coverage=tuple(claim_coverage),
            findings=tuple(findings),
            existing_group_evidence=None,
        )
        provisional = VerifiedFinalizationSnapshot(
            contract_version=ANALYSIS_FINALIZATION_CONTRACT_VERSION,
            semantic_identity="0" * 64,
            workflow_id=workflow.workflow_id,
            workflow_type=workflow.workflow_type,
            workspace_id=workflow.workspace_id,
            paper_ids=workflow.paper_ids,
            verification_scope=ver_scope,
            requested_operation_coverage=req_cov,
            missing_paper_ids=missing_papers,
            parent_result_ids=parent_ids,
            candidates=candidates,
            findings=tuple(findings),
            relationships=(),
            finding_coverage=tuple(claim_coverage),
            relationship_coverage=(),
            analysis_group_coverage=group_cov,
            analysis_field_coverage=field_cov,
            exclusion_reasons=excl_reasons,
            status=status,
            semantic_status="supported" if findings else "insufficient",
        )
    else:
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


def finalization_workflow_state(snapshot: VerifiedFinalizationSnapshot) -> str:
    # An abstaining QA snapshot may still have an explicitly reserved, unattached
    # claim stage that can be authorized later. Preserve operational continuation
    # only when the revision captured that exact durable state.
    if snapshot.workflow_type == "verified_qa" and snapshot.status == "abstained" and any(
            item.execution_state == "not_attempted" and item.execution_evidence is not None and
            item.execution_evidence.source == "reservation" and
            item.execution_evidence.reservation_state_at_finalization == "reserved" and
            item.execution_evidence.operation_id is None
            for item in snapshot.finding_coverage):
        return "partial"
    # A synthesis snapshot may abstain while verification remains available.
    if snapshot.contract_version == SYNTHESIS_FINALIZATION_CONTRACT_VERSION and snapshot.status != "complete":
        return "partial"
    return {"complete": "finalized", "partial": "partial", "abstained": "abstained"}[snapshot.status]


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
        semantic_verification=snapshot.semantic_status,
        result={"contract_version": snapshot.contract_version,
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
        final_state=finalization_workflow_state(snapshot),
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
        if reservation is None or reservation["association_kind"] != "new_execution" or reservation["role"] != role:
            raise PersistenceValidationError("revision execution evidence references an incompatible reservation")
        if evidence.operation_id is not None:
            if reservation["operation_id"] != evidence.operation_id:
                raise PersistenceValidationError("revision execution evidence references an incompatible reservation")
        elif reservation["operation_id"] is not None:
            if evidence.reservation_state_at_finalization != "reserved" or execution_state != "not_attempted":
                raise PersistenceValidationError("revision execution evidence references an incompatible reservation")
            later_auth_row = connection.execute(
                "SELECT a.authorization_json FROM research_operations o "
                "JOIN research_authorizations a USING(workspace_id,authorization_id) "
                "WHERE o.workspace_id=? AND o.operation_id=?",
                (workspace_id, reservation["operation_id"]),
            ).fetchone()
            if later_auth_row is None:
                raise PersistenceValidationError("revision execution evidence later operation lacks authorization")
            later_auth = deserialize_binary_record(later_auth_row["authorization_json"], ResearchAuthorizationContract)
            if (later_auth.workflow_id != workflow_id or later_auth.workflow_role != role or
                    later_auth.workflow_reservation_id != evidence.reservation_id or
                    later_auth.purpose != reservation["purpose"] or evidence.stage_id not in
                    {item.stage for item in later_auth.stages}):
                raise PersistenceValidationError("revision execution evidence later authorization binding is incompatible")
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
        if evidence.diagnostic_result_id is not None:
            diag_res, diag_prov = persistence.load_result(workspace_id, evidence.diagnostic_result_id)
            succeeded_attempts = {item.attempt_id for item in evidence.attempts if item.durable_outcome == "succeeded"}
            if (execution_state != "operational_failure" or evidence.stage_state_at_finalization != "completed" or
                    diag_res.workspace_id != workspace_id or diag_res.operation_id != evidence.operation_id or
                    diag_res.stage_id != evidence.stage_id or diag_res.transport_outcome != "succeeded" or
                    diag_res.application_validation != "invalid" or diag_res.semantic_verification != "unverified" or
                    diag_prov.kind != "inference_attempt" or diag_prov.attempt_id not in succeeded_attempts):
                raise PersistenceValidationError("revision execution evidence diagnostic binding is invalid")
        if evidence.source in {"reservation", "explicit_outcome"}:
            if execution_state == "unknown_remote_outcome" and not (
                    any(item.durable_outcome == "outcome_unknown" for item in evidence.attempts) or
                    evidence.stage_state_at_finalization == "in_flight" and any(
                        item.outcome == "in_flight" and item.durable_outcome is None for item in evidence.attempts)):
                raise PersistenceValidationError("historical unknown outcome lacks its durable attempt outcome")
            if execution_state == "operational_failure" and not (
                    any(item.durable_outcome in {"provider_rejected", "response_unusable"} or
                        item.outcome in {"provider_rejected", "response_unusable", "rate_limited"}
                        for item in evidence.attempts) or
                    (evidence.stage_state_at_finalization == "completed" and
                        any(item.durable_outcome == "succeeded" for item in evidence.attempts))):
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
    allowed_result_versions = {
        FINALIZATION_CONTRACT_VERSION,
        LEGACY_FINALIZATION_CONTRACT_VERSION,
        QA_FINALIZATION_CONTRACT_VERSION,
        ANALYSIS_FINALIZATION_CONTRACT_VERSION,
        SYNTHESIS_FINALIZATION_CONTRACT_VERSION,
    }
    if (result.workspace_id != workspace_id or result.result_id != result_id or
            result.transport_outcome != "not_dispatched" or result.application_validation != "valid" or
            not isinstance(result.result, dict) or result.result.get("contract_version") not in allowed_result_versions or
            result.result.get("semantic_identity") != row["semantic_identity"] or provenance.kind != "local"):
        raise PersistenceValidationError("persisted finalization result has incompatible identity or content")
    snapshot = VerifiedFinalizationSnapshot.model_validate_json(json.dumps(result.result.get("snapshot")))
    if (snapshot.contract_version != result.result.get("contract_version") or
            snapshot.semantic_identity != row["semantic_identity"] or snapshot.workflow_id != row["workflow_id"] or
            snapshot.workspace_id != workspace_id or _snapshot_semantic_identity(snapshot) != snapshot.semantic_identity or
            result.semantic_verification != (snapshot.semantic_status)):
        raise PersistenceValidationError("finalization result and revision ledger identity disagree")
    workflow_record = persistence.workflow_record(workspace_id, row["workflow_id"])
    workflow = VerifiedWorkflowContract.model_validate_json(json.dumps(workflow_record["workflow_json"]))
    if (workflow.workflow_id != snapshot.workflow_id or workflow.workflow_type != snapshot.workflow_type or
            workflow.workspace_id != snapshot.workspace_id or workflow.paper_ids != snapshot.paper_ids):
        raise PersistenceValidationError("finalization revision is incompatible with its immutable workflow contract")
    if snapshot.contract_version == QA_FINALIZATION_CONTRACT_VERSION and workflow.workflow_type != "verified_qa":
        raise PersistenceValidationError("v3 finalization revision is reserved for verified Q&A workflows")
    if snapshot.contract_version == ANALYSIS_FINALIZATION_CONTRACT_VERSION and workflow.workflow_type != "verified_analysis":
        raise PersistenceValidationError("analysis finalization revision is reserved for verified analysis workflows")
    parent_ids, authoritative_candidates, parent_data, parent_capacity = _authoritative_inventory_with_meta(
        persistence, workflow, qa_workflow=qa_workflow, analysis_workflow=analysis_workflow,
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
        legacy_cross_paper = (workflow.workflow_type == "verified_qa" and parent_answer is not None and
            parent_answer.contract_version == "grounded-qa-v1" and len(parent_answer.paper_ids) > 1)
        if coverage.claim_result_id is None:
            if (coverage.eligible_for_conclusion or coverage.scientific_outcome != "unverified" or
                    coverage.execution_state == "completed"):
                raise PersistenceValidationError("missing claim verification is misrepresented in historical coverage")
            if snapshot.contract_version in {FINALIZATION_CONTRACT_VERSION, QA_FINALIZATION_CONTRACT_VERSION,
                    ANALYSIS_FINALIZATION_CONTRACT_VERSION, SYNTHESIS_FINALIZATION_CONTRACT_VERSION}:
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
    assessments_by_cid: dict[str, tuple[SavedRelationshipAssessment, str]] = {}
    for coverage in snapshot.relationship_coverage:
        if coverage.result_id is None:
            if coverage.eligible_for_conclusion or coverage.scientific_outcome != "unverified" or coverage.execution_state == "completed":
                raise PersistenceValidationError("missing relationship assessment is misrepresented in coverage")
            if snapshot.contract_version in {FINALIZATION_CONTRACT_VERSION, QA_FINALIZATION_CONTRACT_VERSION, SYNTHESIS_FINALIZATION_CONTRACT_VERSION}:
                _validate_revision_execution_evidence(persistence, workflow.workflow_id, workspace_id,
                    coverage.candidate, coverage.execution_state, coverage.execution_evidence,
                    "relationship_verification")
            continue
        if coverage.execution_state != "completed":
            raise PersistenceValidationError("persisted relationship assessment has a non-completed execution state")
        saved = open_saved_relationship_assessment(persistence, workspace_id, coverage.result_id)
        if saved.candidate != coverage.candidate:
            raise PersistenceValidationError("historical relationship assessment is bound to another proposition")
        assessments_by_cid[coverage.candidate.candidate_id] = (saved, coverage.result_id)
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
    if snapshot.contract_version == SYNTHESIS_FINALIZATION_CONTRACT_VERSION:
        parent = parent_data[parent_ids[0]]
        outcomes = {}
        for prop in snapshot.proposition_coverage:
            ev = prop.execution_evidence
            if prop.canonical_candidate_id is None and ev is not None:
                rows = persistence.workflow_candidate_outcomes(workspace_id, workflow.workflow_id)
                if not any(row["candidate_id"] == ev.candidate_id and row["execution_state"] == ev.execution_state
                        and row["reason"] == ev.explicit_reason and row["operation_id"] is None and row["stage_id"] is None for row in rows):
                    raise PersistenceValidationError("historical synthesis proposition execution evidence changed")
                outcomes[prop.canonical_request_identity] = ev
        props, rels = _build_qa_proposition_coverage(persistence, workflow, parent_answer=parent,
            candidates=authoritative_candidates, claim_coverage=snapshot.finding_coverage,
            registered_relationships=relationship_candidates, relationship_coverage=snapshot.relationship_coverage,
            final_relationships=tuple(expected_relationships), assessments_by_cid=assessments_by_cid,
            unregistered_outcomes=outcomes)
        data = _synthesis_finalization_data(parent, parent_capacity[parent_ids[0]], snapshot.finding_coverage, props, persistence.load_result(workspace_id, parent_ids[0])[0].result)
        data = data.model_copy(update={"pending_work": _synthesis_pending_work(persistence, workspace_id,
            (*snapshot.finding_coverage, *snapshot.relationship_coverage), snapshot.synthesis.pending_work)})
        status = "abstained" if not expected_findings and not rels else "complete" if (
            all(c.eligible_for_conclusion for c in snapshot.finding_coverage) and all(c.eligible_for_conclusion for c in props)
            and all(p.finding_ids for p in parent.positions)) else "partial"
        requested = "unverified" if not any(c.claim_result_id for c in snapshot.finding_coverage) else status
        if (snapshot.synthesis != data or snapshot.proposition_coverage != props or snapshot.relationships != rels
                or snapshot.status != status or snapshot.requested_operation_coverage != requested
                or snapshot.verification_scope != "complete_parent_inventory"):
            raise PersistenceValidationError("historical synthesis differs from authoritative inventory or classification")
    elif snapshot.contract_version == QA_FINALIZATION_CONTRACT_VERSION:
        parent_answer = parent_data[parent_ids[0]]
        cap_exclusions = parent_capacity.get(parent_ids[0], ())
        if (snapshot.answer_completeness != parent_answer.completeness or
                snapshot.covered_paper_ids != parent_answer.covered_paper_ids or
                snapshot.representation_exclusions != parent_answer.representation_exclusions or
                snapshot.capacity_exclusions != cap_exclusions):
            raise PersistenceValidationError("historical v3 finalization metadata disagrees with authoritative grounded parent")
        rev_unregistered_outcomes: dict[str, CandidateExecutionEvidence] = {}
        for item in snapshot.proposition_coverage:
            if item.canonical_candidate_id is None and item.canonical_request_identity is not None and item.execution_evidence is not None:
                ev = item.execution_evidence
                if (ev.candidate_id != item.canonical_request_identity or ev.source != "explicit_outcome" or
                        ev.reservation_id is not None or ev.operation_id is not None or ev.stage_id is not None or
                        ev.execution_state not in {"not_attempted", "capacity_limited", "authorization_denied_or_unavailable"}):
                    raise PersistenceValidationError("historical unregistered proposition execution evidence is incompatible")
                with persistence.database.connection() as connection:
                    explicit = connection.execute(
                        "SELECT execution_state,operation_id,stage_id,reason FROM research_workflow_candidate_outcomes "
                        "WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
                        (workspace_id, workflow.workflow_id, ev.candidate_id),
                    ).fetchone()
                if explicit is None or (explicit["execution_state"], explicit["operation_id"],
                        explicit["stage_id"], explicit["reason"]) != (
                        ev.execution_state, None, None, ev.explicit_reason):
                    raise PersistenceValidationError("historical unregistered proposition differs from its immutable outcome")
                rev_unregistered_outcomes[item.canonical_request_identity] = ev
        budget_exhausted = (
            workflow_record["tokens_reserved"] + workflow_record["tokens_consumed"] >= workflow_record["token_ceiling"] or
            workflow_record["requests_reserved"] + workflow_record["request_attempts"] >= workflow_record["request_ceiling"] or
            bool(workflow_record["budget_overrun"])
        )
        try:
            expected_props, updated_rels = _build_qa_proposition_coverage(
                persistence,
                workflow,
                parent_answer=parent_answer,
                candidates=authoritative_candidates,
                claim_coverage=snapshot.finding_coverage,
                registered_relationships=relationship_candidates,
                relationship_coverage=snapshot.relationship_coverage,
                final_relationships=tuple(expected_relationships),
                assessments_by_cid=assessments_by_cid,
                unregistered_outcomes=rev_unregistered_outcomes,
            )
        except ValueError as exc:
            raise PersistenceValidationError("historical v3 proposition coverage disagrees with authoritative parent or assessments") from exc
        if len(expected_props) != len(snapshot.proposition_coverage):
            raise PersistenceValidationError("historical v3 finalization omits or duplicates original propositions")
        for expected_prop, actual_prop in zip(expected_props, snapshot.proposition_coverage, strict=True):
            if (actual_prop.canonical_candidate_id is None and actual_prop.canonical_request_identity is not None and
                    actual_prop.execution_evidence is None):
                if actual_prop.status_reason_category == "capacity_limited" and budget_exhausted:
                    expected_prop = expected_prop.model_copy(update={
                        "status_reason_category": "capacity_limited",
                        "exclusion_or_withholding_reason": "workflow verification budget exhausted before relationship preparation",
                    })
                elif actual_prop.status_reason_category != "unverified":
                    raise PersistenceValidationError("historical unregistered proposition lacks authoritative exclusion evidence")
            if actual_prop != expected_prop:
                raise PersistenceValidationError("historical v3 proposition coverage disagrees with authoritative reconstruction")
        if updated_rels != snapshot.relationships:
            raise PersistenceValidationError("historical relationship conclusions differ from authoritative assessments")
        ver_scope, req_cov, expected_status, expected_missing, expected_reasons = _qa_requested_coverage_and_exclusions(
            workflow,
            parent_answer=parent_answer,
            capacity_exclusions=cap_exclusions,
            candidates=authoritative_candidates,
            claim_coverage=snapshot.finding_coverage,
            proposition_coverage=snapshot.proposition_coverage,
            findings=tuple(expected_findings),
            relationships=updated_rels,
        )
        eligible_any = bool(expected_findings or updated_rels)
        if (snapshot.verification_scope != ver_scope or
                snapshot.requested_operation_coverage != req_cov or
                snapshot.missing_paper_ids != expected_missing or
                snapshot.exclusion_reasons != expected_reasons or
                snapshot.status != expected_status or
                snapshot.semantic_status != ("supported" if eligible_any else "insufficient")):
            raise PersistenceValidationError("historical v3 finalization outcome does not match full coverage")
    elif snapshot.contract_version == ANALYSIS_FINALIZATION_CONTRACT_VERSION:
        if expected_relationships or snapshot.relationships or snapshot.relationship_coverage:
            raise PersistenceValidationError("historical analysis finalization cannot include relationships")
        existing_group_evidence: dict[tuple[str, str], tuple[AnalysisGroupStatus, AnalysisGroupExecutionEvidence | None, str | None]] = {}
        for item in snapshot.analysis_group_coverage:
            if item.result_id is None:
                _validate_revision_group_execution_evidence(
                    persistence,
                    workflow.workflow_id,
                    workspace_id,
                    item.paper_id,
                    item.group_name,
                    item.group_status,
                    item.execution_evidence,
                    planned_status=item.planned_status,
                )
                existing_group_evidence[(item.paper_id, item.group_name)] = (
                    item.group_status,
                    item.execution_evidence,
                    item.reason,
                )
        expected_groups, expected_fields, ver_scope, req_cov, expected_status, expected_missing, expected_reasons = _build_analysis_finalization_coverage(
            persistence,
            workflow,
            parent_ids=parent_ids,
            parent_data=parent_data,
            candidates=authoritative_candidates,
            claim_coverage=snapshot.finding_coverage,
            findings=tuple(expected_findings),
            existing_group_evidence=existing_group_evidence,
        )
        if (snapshot.analysis_group_coverage != expected_groups or
                snapshot.analysis_field_coverage != expected_fields or
                snapshot.verification_scope != ver_scope or
                snapshot.requested_operation_coverage != req_cov or
                snapshot.missing_paper_ids != expected_missing or
                snapshot.exclusion_reasons != expected_reasons or
                snapshot.status != expected_status or
                snapshot.semantic_status != ("supported" if expected_findings else "insufficient")):
            raise PersistenceValidationError("historical analysis finalization differs from authoritative coverage")
    else:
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
    "WorkflowBudgetSnapshot", "WorkflowExecutionState", "FinalizationCoverage", "PropositionFinalizationCoverage",
    "AnalysisGroupExecutionEvidence", "AnalysisGroupFinalizationCoverage", "AnalysisFieldFinalizationCoverage",
    "VerifiedFinalizationSnapshot", "FinalizedFinding", "FinalizedRelationship", "RelationshipCoverage",
    "QA_FINALIZATION_CONTRACT_VERSION", "ANALYSIS_FINALIZATION_CONTRACT_VERSION",
    "create_verified_workflow", "reserve_workflow_operation",
    "reuse_historical_result", "register_relationship_proposition", "record_candidate_execution_outcome",
    "load_verified_workflow", "build_verified_finalization", "persist_verified_finalization",
    "open_finalized_workflow_result"]
