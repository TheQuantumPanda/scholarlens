"""Authorized relationship verification execution, persistence, recovery, and historical reopening."""
from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

from pydantic import Field, model_validator

from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile, account_payload, accounting_identity
from scholarlens.core.evidence import StrictRecord
from scholarlens.core.inference import (
    PreparedInferenceRequest,
    ResearchInferenceResponse,
    serialize_manifest_request,
)
from scholarlens.core.relationship_verification import (
    _PROMPT_VERSION,
    PlannedRelationshipOutcome,
    PreparedRelationshipBatch,
    RelationshipCandidate,
    RelationshipCandidateInput,
    RelationshipPlan,
    RelationshipPlanningStatus,
    ValidatedRelationshipAssessment,
    ValidatedRelationshipBatch,
    _digest,
    _manifest_from_contexts,
    _open_relationship_candidate,
    _relationship_configuration_identity,
    _relationship_prompt,
    _relationship_workflow_identity,
    _response_schema_for,
    _validate_relationship_registration,
    revalidate_relationship_batch,
    revalidate_relationship_plan,
    validate_relationship_response,
)
from scholarlens.core.research_evidence import CapacityLimits, ResearchScope
from scholarlens.core.research_scheduler import (
    ConsentConfirmation,
    OperationAuthorization,
    ResearchAttempt,
    ResearchInferenceScheduler,
    StagePermission,
    manifest_permissions,
    validate_authoritative_manifest,
)
from scholarlens.core.verification_workflow import (
    open_supported_verification_premise,
    open_supported_verification_premise_context,
)
from scholarlens.storage.repository import LocalRepository
from scholarlens.storage.research import (
    ResearchPersistence,
    ResearchResultContract,
    ResearchResultDependency,
    ResearchResultProvenance,
)

RELATIONSHIP_WORKFLOW_EXECUTION_VERSION = "relationship-verification-execution-v1"
RELATIONSHIP_RESULT_CONTRACT_VERSION = "relationship-verification-assessment-v1"
RELATIONSHIP_PERSISTENCE_FORMAT_VERSION = "relationship-verification-persistence-v1"
RELATIONSHIP_DIAGNOSTIC_CONTRACT_VERSION = "relationship-verification-diagnostic-v1"
RELATIONSHIP_CONTINUATION_CONTRACT_VERSION = "relationship-verification-continuation-v1"
RELATIONSHIP_STAGE_PREFIX = "relationship_batch_"


def _require_relationship_persistence_format(value: Any, artifact: str) -> None:
    if (
        not isinstance(value, dict)
        or value.get("persistence_format_version") != RELATIONSHIP_PERSISTENCE_FORMAT_VERSION
    ):
        raise ValueError(
            f"unsupported relationship persistence format for {artifact}; incompatible relationship artifacts "
            "cannot be reopened or finalized"
        )


def _semantic_status_for_assessment(
    assessment: ValidatedRelationshipAssessment,
) -> Literal["supported", "unsupported", "insufficient", "unverified"]:
    if assessment.verdict == "supported":
        if assessment.eligible_supported != (not assessment.withheld):
            raise ValueError("relationship assessment eligibility disagrees with withholding")
        return "unverified" if assessment.withheld else "supported"
    if assessment.verdict == "unsupported":
        return "unsupported"
    return "insufficient"


RelationshipBatchExecutionStatus = Literal[
    "completed",
    "awaiting_persistence",
    "invalid_response",
    "not_attempted",
    "cancelled",
    "rate_limited",
    "execution_failed",
    "outcome_unknown",
]

RelationshipCandidateStatus = Literal[
    "supported",
    "withheld",
    "unsupported",
    "insufficient_evidence",
    "awaiting_persistence",
    "invalid_response",
    "not_attempted",
    "cancelled",
    "rate_limited",
    "execution_failed",
    "outcome_unknown",
    "capacity_limited",
    "budget_limited",
    "request_limit",
    "representation_limited",
    "incompatible_table_policies",
    "preparation_failed",
]

RelationshipWorkflowStatus = Literal[
    "completed",
    "partial",
    "preparation_failed",
    "awaiting_persistence",
    "invalid_response",
    "not_attempted",
    "cancelled",
    "rate_limited",
    "outcome_unknown",
    "execution_failed",
]


def _candidate_status_for_assessment(
    assessment: ValidatedRelationshipAssessment,
) -> RelationshipCandidateStatus:
    if assessment.verdict == "supported":
        return "withheld" if assessment.withheld else "supported"
    return assessment.verdict


def relationship_stage_id(batch_index: int) -> str:
    """Return the canonical scheduler stage identifier for one relationship verification batch."""
    if batch_index < 0:
        raise ValueError("relationship batch index must be non-negative")
    return f"{RELATIONSHIP_STAGE_PREFIX}{batch_index}"


class RelationshipConsentGrant(StrictRecord):
    """Exact consent receipt binding one relationship batch plan and its scheduler authorization."""

    plan_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    authorization_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    receipt_id: str = Field(min_length=16)
    reserved_tokens: int = Field(ge=1)
    total_requests: int = Field(ge=1)


class RelationshipConsentBoundary(Protocol):
    """Trusted confirmation boundary paired with the inference scheduler."""

    async def confirm_exact_relationship_verification(
        self,
        plan: RelationshipPlan,
        authorization: OperationAuthorization,
    ) -> RelationshipConsentGrant | None: ...

    async def obtain_consent(
        self,
        authorization: OperationAuthorization,
    ) -> ConsentConfirmation | None: ...


class RelationshipContinuationCandidateRef(StrictRecord):
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    relationship_alias: str = Field(min_length=1)
    premise_result_ids: tuple[str, ...] = Field(min_length=2, max_length=15)


class RelationshipContinuationBatchRef(StrictRecord):
    batch_index: int = Field(ge=0)
    stage_id: str = Field(min_length=1)
    batch_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    request_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    client_configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    capability_profile_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_policy_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    prompt_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    schema_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_refs: tuple[RelationshipContinuationCandidateRef, ...] = Field(min_length=1, max_length=15)


class RelationshipContinuationOutcomeRef(StrictRecord):
    request: RelationshipCandidateInput
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: RelationshipPlanningStatus
    batch_index: int | None = Field(default=None, ge=0)
    batch_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    relationship_alias: str | None = Field(default=None, min_length=1)
    required_tokens: int | None = Field(default=None, ge=1)
    reason: str | None = None


class RelationshipContinuationDescriptor(StrictRecord):
    """Compact durable continuation metadata bound inside authorization.purpose without outbound payloads or bytes."""

    contract_version: Literal["relationship-verification-continuation-v1"] = RELATIONSHIP_CONTINUATION_CONTRACT_VERSION
    persistence_format_version: str = Field(min_length=1)
    workflow_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_status: Literal["prepared", "partial"]
    workspace_id: str = Field(min_length=1)
    paper_ids: tuple[str, ...] = Field(min_length=2, max_length=5)
    explicit_paper_scope: bool
    limits: CapacityLimits
    aggregate_token_budget: int = Field(ge=1)
    total_reserved_tokens: int = Field(ge=1)
    max_requests: int | None = Field(default=None, ge=1)
    total_requests: int = Field(ge=1)
    configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    client_configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    capability_profile_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_policy_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    profile: ModelCapabilityProfile
    accounting_policy: AccountingPolicy
    batches: tuple[RelationshipContinuationBatchRef, ...] = Field(min_length=1)
    outcomes: tuple[RelationshipContinuationOutcomeRef, ...] = Field(min_length=1)


class RelationshipCandidateResult(StrictRecord):
    request: RelationshipCandidateInput
    candidate: RelationshipCandidate | None = None
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: RelationshipCandidateStatus
    semantic_status: Literal["supported", "unsupported", "insufficient", "unverified"] = "unverified"
    verdict: Literal["supported", "unsupported", "insufficient_evidence"] | None = None
    withheld: bool = False
    withholding_reason: str | None = None
    eligible_supported: bool = False
    assessment: ValidatedRelationshipAssessment | None = None
    result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    batch_index: int | None = Field(default=None, ge=0)
    batch_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    relationship_alias: str | None = None
    attempt_id: str | None = None
    diagnostic_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    reason: str | None = None

    @model_validator(mode="after")
    def consistency(self):
        if self.candidate is not None and self.candidate_id != self.candidate.candidate_id:
            raise ValueError("relationship candidate result identity disagrees with candidate")
        if self.assessment is not None:
            if self.verdict != self.assessment.verdict:
                raise ValueError("relationship candidate result verdict disagrees with assessment")
            if self.withheld != self.assessment.withheld or self.withholding_reason != self.assessment.withholding_reason:
                raise ValueError("relationship candidate result withholding disagrees with assessment")
            if self.eligible_supported != self.assessment.eligible_supported:
                raise ValueError("relationship candidate result eligibility disagrees with assessment")
            if self.semantic_status != _semantic_status_for_assessment(self.assessment):
                raise ValueError("relationship candidate result semantic status disagrees with assessment")
        elif self.eligible_supported or self.verdict is not None or self.withheld:
            raise ValueError("uncompleted relationship candidate result cannot assert verdict or eligibility")
        return self


class RelationshipBatchExecutionResult(StrictRecord):
    batch_index: int = Field(ge=0)
    stage_id: str = Field(min_length=1)
    batch_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: RelationshipBatchExecutionStatus
    terminal_reason: Literal["cancelled", "revoked", "expired"] | None = None
    attempt_id: str | None = None
    result_ids: tuple[str, ...] = ()
    diagnostic_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    assessments: tuple[ValidatedRelationshipAssessment, ...] = ()
    reason: str | None = None


class RelationshipWorkflowResult(StrictRecord):
    status: RelationshipWorkflowStatus
    workspace_id: str = Field(min_length=1)
    paper_ids: tuple[str, ...] = Field(max_length=5)
    plan_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    operation_id: str | None = None
    execution_source: Literal["new_authorization", "durable_recovery", "durable_continuation"] | None = None
    terminal_reason: Literal["cancelled", "revoked", "expired"] | None = None
    batch_results: tuple[RelationshipBatchExecutionResult, ...] = ()
    candidate_results: tuple[RelationshipCandidateResult, ...] = ()
    total_reserved_tokens: int = Field(default=0, ge=0)
    total_requests_authorized: int = Field(default=0, ge=0)
    reason: str | None = None


class SavedRelationshipAssessment(StrictRecord):
    """Authoritatively reopened and revalidated persisted relationship assessment."""

    result_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    workspace_id: str = Field(min_length=1)
    operation_id: str
    stage_id: str
    manifest_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    attempt_id: str
    batch_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate: RelationshipCandidate
    assessment: ValidatedRelationshipAssessment
    semantic_verification: Literal["supported", "unsupported", "insufficient", "unverified"]


class SavedRelationshipBatch(StrictRecord):
    """Authoritatively reopened and revalidated relationship verification batch."""

    workspace_id: str = Field(min_length=1)
    operation_id: str
    stage_id: str
    batch: PreparedRelationshipBatch
    attempt_id: str
    assessments: tuple[SavedRelationshipAssessment, ...]


@dataclass(frozen=True)
class _ReconstructedRelationshipStage:
    batch: PreparedRelationshipBatch
    stage_id: str
    request: PreparedInferenceRequest
    payload: Any
    accounting: Any


def _relationship_result_payload(
    batch: PreparedRelationshipBatch,
    candidate: RelationshipCandidate,
    assessment: ValidatedRelationshipAssessment,
    *,
    relationship_alias: str,
) -> dict[str, Any]:
    return {
        "contract_version": RELATIONSHIP_RESULT_CONTRACT_VERSION,
        "persistence_format_version": RELATIONSHIP_PERSISTENCE_FORMAT_VERSION,
        "execution_workflow_version": RELATIONSHIP_WORKFLOW_EXECUTION_VERSION,
        "workflow_identity": batch.workflow_identity,
        "batch_identity": batch.batch_identity,
        "batch_index": batch.batch_index,
        "relationship_alias": relationship_alias,
        "candidate_id": candidate.candidate_id,
        "workspace_id": candidate.workspace_id,
        "paper_ids": candidate.paper_ids,
        "premise_result_ids": tuple(premise.result_id for premise in candidate.premises),
        "verdict": assessment.verdict,
        "withheld": assessment.withheld,
        "withholding_reason": assessment.withholding_reason,
        "eligible_supported": assessment.eligible_supported,
        "assessment": assessment.model_dump(mode="python"),
        "request_identity": batch.request.request_identity,
        "payload_identity": batch.payload.payload_identity,
        "accounting_identity": accounting_identity(batch.accounting),
        "configuration_identity": batch.configuration_identity,
        "client_configuration_identity": batch.client_configuration_identity,
        "capability_profile_identity": batch.profile.identity,
        "accounting_policy_identity": batch.accounting_policy.identity,
        "prompt_identity": batch.prompt_identity,
        "schema_identity": batch.schema_identity,
    }


def _relationship_diagnostic_payload(batch: PreparedRelationshipBatch, error: str) -> dict[str, Any]:
    return {
        "contract_version": RELATIONSHIP_DIAGNOSTIC_CONTRACT_VERSION,
        "persistence_format_version": RELATIONSHIP_PERSISTENCE_FORMAT_VERSION,
        "execution_workflow_version": RELATIONSHIP_WORKFLOW_EXECUTION_VERSION,
        "diagnostic": "invalid_relationship_response",
        "batch_identity": batch.batch_identity,
        "batch_index": batch.batch_index,
        "relationship_aliases": batch.relationship_aliases,
        "candidate_ids": tuple(candidate.candidate_id for candidate in batch.candidates),
        "request_identity": batch.request.request_identity,
        "payload_identity": batch.payload.payload_identity,
        "accounting_identity": accounting_identity(batch.accounting),
        "error": error,
    }


def _relationship_dependencies(
    batch: PreparedRelationshipBatch,
    result_id: str,
    candidate_index: int,
) -> tuple[ResearchResultDependency, ...]:
    candidate = batch.candidates[candidate_index]
    relationship_alias = batch.relationship_aliases[candidate_index]
    alias_to_id = {item.alias: item.evidence_id for item in batch.manifest.aliases}
    snapshot_by_evidence = {
        binding.candidate.evidence_id: binding.candidate.snapshot_id
        for binding in batch.manifest.candidate_bindings
    }
    dependencies: list[ResearchResultDependency] = [
        ResearchResultDependency.build(
            workspace_id=batch.workspace_id,
            result_id=result_id,
            dependency_number=0,
            dependency_kind="manifest",
            manifest_id=batch.manifest.manifest_id,
        )
    ]
    next_number = 1
    for premise in candidate.premises:
        dependencies.append(
            ResearchResultDependency.build(
                workspace_id=batch.workspace_id,
                result_id=result_id,
                dependency_number=next_number,
                dependency_kind="result",
                dependency_role="required_premise",
                target_result_id=premise.result_id,
            )
        )
        next_number += 1
    evidence_ids = sorted(
        {
            alias_to_id[alias]
            for perm in batch.permissions
            if perm.relationship_alias == relationship_alias
            for alias in perm.permitted_aliases
        }
    )
    for evidence_id in evidence_ids:
        snapshot_id = snapshot_by_evidence.get(evidence_id)
        if snapshot_id is None:
            raise ValueError("relationship permitted evidence lacks canonical snapshot binding")
        dependencies.append(
            ResearchResultDependency.build(
                workspace_id=batch.workspace_id,
                result_id=result_id,
                dependency_number=next_number,
                dependency_kind="evidence",
                snapshot_id=snapshot_id,
                evidence_id=evidence_id,
            )
        )
        next_number += 1
    return tuple(dependencies)


def _diagnostic_dependencies(
    batch: PreparedRelationshipBatch,
    result_id: str,
) -> tuple[ResearchResultDependency, ...]:
    dependencies: list[ResearchResultDependency] = [
        ResearchResultDependency.build(
            workspace_id=batch.workspace_id,
            result_id=result_id,
            dependency_number=0,
            dependency_kind="manifest",
            manifest_id=batch.manifest.manifest_id,
        )
    ]
    next_number = 1
    for premise_id in dict.fromkeys(p.result_id for c in batch.candidates for p in c.premises):
        dependencies.append(
            ResearchResultDependency.build(
                workspace_id=batch.workspace_id,
                result_id=result_id,
                dependency_number=next_number,
                dependency_kind="result",
                dependency_role="required_premise",
                target_result_id=premise_id,
            )
        )
        next_number += 1
    for binding in batch.manifest.candidate_bindings:
        dependencies.append(
            ResearchResultDependency.build(
                workspace_id=batch.workspace_id,
                result_id=result_id,
                dependency_number=next_number,
                dependency_kind="evidence",
                snapshot_id=binding.candidate.snapshot_id,
                evidence_id=binding.candidate.evidence_id,
            )
        )
        next_number += 1
    return tuple(dependencies)


def _load_operation_descriptor(
    persistence: ResearchPersistence,
    workspace_id: str,
    operation_id: str,
):
    operation = persistence.load_operation_contract(workspace_id, operation_id)
    authorization = persistence.load_authorization(workspace_id, operation.authorization_id)
    purpose_parts = authorization.purpose.split(":", maxsplit=2)
    if len(purpose_parts) != 3 or purpose_parts[:2] != ["relationship_verification", "v1"]:
        raise ValueError("durable relationship authorization has no supported continuation descriptor")
    token = purpose_parts[2]
    try:
        descriptor_json = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("utf-8")
        descriptor_data = json.loads(descriptor_json)
        _require_relationship_persistence_format(descriptor_data, "continuation descriptor")
        descriptor = RelationshipContinuationDescriptor.model_validate_json(descriptor_json)
    except Exception as exc:
        if isinstance(exc, ValueError) and "unsupported relationship persistence format" in str(exc):
            raise
        raise ValueError("durable relationship continuation descriptor is invalid") from exc

    if (
        descriptor.workspace_id != workspace_id
        or operation.workspace_id != workspace_id
        or authorization.workspace_id != workspace_id
        or authorization.paper_ids != descriptor.paper_ids
        or len(set(descriptor.paper_ids)) != len(descriptor.paper_ids)
        or not (2 <= len(descriptor.paper_ids) <= 5)
        or descriptor.workflow_identity != _relationship_workflow_identity()
        or descriptor.profile.identity != descriptor.capability_profile_identity
        or descriptor.accounting_policy.identity != descriptor.accounting_policy_identity
        or descriptor.profile.model_id != descriptor.model_id
        or descriptor.total_requests != len(descriptor.batches)
        or len(authorization.stages) != len(descriptor.batches)
        or authorization.max_request_attempts != len(descriptor.batches)
        or authorization.max_reserved_tokens != descriptor.total_reserved_tokens
        or descriptor.total_reserved_tokens > descriptor.aggregate_token_budget
        or (descriptor.max_requests is not None and descriptor.total_requests > descriptor.max_requests)
    ):
        raise ValueError("durable relationship authorization and continuation descriptor disagree")

    expected_assignments: dict[tuple[int, str], RelationshipContinuationCandidateRef] = {}
    for idx, (batch_ref, permission) in enumerate(zip(descriptor.batches, authorization.stages, strict=True)):
        if batch_ref.batch_index != idx or batch_ref.stage_id != relationship_stage_id(idx):
            raise ValueError("continuation relationship batch index or stage identifier is out of order")
        if (
            batch_ref.client_configuration_identity != descriptor.client_configuration_identity
            or batch_ref.capability_profile_identity != descriptor.capability_profile_identity
            or batch_ref.accounting_policy_identity != descriptor.accounting_policy_identity
            or batch_ref.provider_id != descriptor.provider_id
            or batch_ref.model_id != descriptor.model_id
        ):
            raise ValueError("continuation relationship batch configuration disagrees with operation configuration")
        if (
            permission.stage != batch_ref.stage_id
            or permission.provider_id != batch_ref.provider_id
            or permission.model_configuration_identity != batch_ref.client_configuration_identity
            or permission.capability_profile_identity != batch_ref.capability_profile_identity
            or permission.accounting_policy_identity != batch_ref.accounting_policy_identity
            or permission.initial_request_identity != batch_ref.request_identity
            or permission.initial_payload_identity != batch_ref.payload_identity
        ):
            raise ValueError("authorization stage permissions disagree with continuation relationship batch")
        expected_aliases = tuple(f"R{pos}" for pos in range(1, len(batch_ref.candidate_refs) + 1))
        if tuple(cref.relationship_alias for cref in batch_ref.candidate_refs) != expected_aliases:
            raise ValueError("continuation relationship aliases are out of order")
        for cref in batch_ref.candidate_refs:
            expected_assignments[(idx, cref.relationship_alias)] = cref

    seen_request_ids: set[str] = set()
    seen_outcome_ids: set[str] = set()
    seen_assignments: set[tuple[int, str]] = set()
    for ref in descriptor.outcomes:
        req_id = _digest(ref.request)
        if req_id in seen_request_ids or ref.candidate_id in seen_outcome_ids:
            raise ValueError("duplicate request or candidate in relationship continuation descriptor")
        seen_request_ids.add(req_id)
        seen_outcome_ids.add(ref.candidate_id)
        if ref.status == "prepared":
            if ref.batch_index is None or ref.relationship_alias is None or ref.batch_identity is None:
                raise ValueError("prepared continuation outcome requires batch assignment")
            assignment = (ref.batch_index, ref.relationship_alias)
            if assignment in seen_assignments or assignment not in expected_assignments:
                raise ValueError("continuation relationship assignment is duplicated or invalid")
            cref = expected_assignments[assignment]
            if (
                cref.candidate_id != ref.candidate_id
                or cref.premise_result_ids != ref.request.premise_result_ids
                or descriptor.batches[ref.batch_index].batch_identity != ref.batch_identity
            ):
                raise ValueError("continuation relationship assignment disagrees with batch reference")
            seen_assignments.add(assignment)
        elif any(v is not None for v in (ref.batch_index, ref.batch_identity, ref.relationship_alias)):
            raise ValueError("unprepared continuation outcome cannot reference a batch")
    if seen_assignments != set(expected_assignments):
        raise ValueError("continuation relationship outcomes do not cover all prepared stage items")

    return operation, authorization, descriptor


def _reopen_premise_cached(
    persistence: ResearchPersistence,
    workspace_id: str,
    premise_result_id: str,
    premise_cache: dict[str, Any],
):
    if premise_result_id not in premise_cache:
        premise_cache[premise_result_id] = open_supported_verification_premise_context(
            persistence, workspace_id, premise_result_id
        )
    return premise_cache[premise_result_id]


def _reconstruct_single_stage(
    persistence: ResearchPersistence,
    workspace_id: str,
    operation_id: str,
    descriptor: RelationshipContinuationDescriptor,
    authorization: OperationAuthorization,
    stage_id: str,
    *,
    premise_cache: dict[str, Any] | None = None,
) -> _ReconstructedRelationshipStage:
    batch_ref = next((item for item in descriptor.batches if item.stage_id == stage_id), None)
    if batch_ref is None:
        raise ValueError("relationship batch stage is absent from durable continuation")
    if batch_ref.stage_id != relationship_stage_id(batch_ref.batch_index):
        raise ValueError("continuation batch stage identifier disagrees with batch index")

    manifest = validate_authoritative_manifest(
        persistence.repository,
        persistence.load_prepared_manifest(workspace_id, operation_id, stage_id),
    )
    if (
        manifest.manifest_id != batch_ref.manifest_id
        or manifest.scope.workspace_id != workspace_id
        or manifest.scope.paper_ids != descriptor.paper_ids
        or manifest.capacity_limits != descriptor.limits
    ):
        raise ValueError("persisted relationship manifest disagrees with continuation descriptor")

    request, payload, accounting = persistence.load_prepared_request(
        workspace_id, operation_id, stage_id, manifest
    )
    stage_contract, _stage_state = persistence.load_stage(workspace_id, operation_id, stage_id)
    stage_perm = stage_contract.stage_permission

    cache = premise_cache if premise_cache is not None else {}
    outcome_by_cid = {item.candidate_id: item for item in descriptor.outcomes if item.status == "prepared"}
    stage_contexts: dict[str, Any] = {}
    rebuilt_candidates: list[RelationshipCandidate] = []
    for cref in batch_ref.candidate_refs:
        outcome_ref = outcome_by_cid.get(cref.candidate_id)
        if outcome_ref is None or outcome_ref.request.premise_result_ids != cref.premise_result_ids:
            raise ValueError("continuation stage candidate is missing matching request specification")
        for rid in outcome_ref.request.premise_result_ids:
            stage_contexts[rid] = _reopen_premise_cached(persistence, workspace_id, rid, cache)
        cand = _open_relationship_candidate(persistence, workspace_id, outcome_ref.request, stage_contexts)
        if cand.candidate_id != cref.candidate_id or not set(cand.paper_ids).issubset(descriptor.paper_ids):
            raise ValueError("reconstructed relationship candidate disagrees with continuation descriptor")
        rebuilt_candidates.append(cand)

    candidates = tuple(rebuilt_candidates)
    rebuilt_manifest, status, reason, permission_values = _manifest_from_contexts(
        persistence.repository,
        workspace_id,
        descriptor.paper_ids,
        candidates,
        stage_contexts,
        descriptor.limits,
    )
    if status != "prepared" or rebuilt_manifest != manifest:
        raise ValueError(f"reconstructed relationship manifest disagrees with persisted stage ({status}: {reason})")

    from scholarlens.core.relationship_verification import RelationshipEvidencePermission

    aliases = tuple(cref.relationship_alias for cref in batch_ref.candidate_refs)
    permissions = tuple(
        RelationshipEvidencePermission(**permission_values[(alias, premise.result_id)])
        for alias, candidate in zip(aliases, candidates, strict=True)
        for premise in candidate.premises
    )
    prompt = _relationship_prompt(candidates, aliases, permissions)
    schema = _response_schema_for(aliases, manifest)
    prompt_identity = _digest({"version": _PROMPT_VERSION, "prompt": prompt})
    schema_identity = _digest(schema)
    expected_request = serialize_manifest_request(
        manifest,
        selected_aliases=tuple(item.alias for item in manifest.aliases),
        prompt=prompt,
        settings=request.settings,
        response_schema=schema,
    )
    expected_accounting = account_payload(
        request_identity=request.request_identity,
        payload=payload,
        profile=descriptor.profile,
        policy=descriptor.accounting_policy,
    )
    config_identity = _relationship_configuration_identity(
        client_configuration_identity=stage_contract.configuration_identity,
        capability_profile_identity=stage_contract.capability_profile_identity,
        accounting_policy_identity=stage_contract.accounting_policy_identity,
        settings=request.settings,
    )
    if (
        request != expected_request
        or request.request_identity != batch_ref.request_identity
        or payload.payload_identity != batch_ref.payload_identity
        or accounting != expected_accounting
        or accounting_identity(accounting) != batch_ref.accounting_identity
        or accounting.capacity_exceeded
        or config_identity != descriptor.configuration_identity
        or (
            stage_contract.configuration_identity,
            stage_contract.capability_profile_identity,
            stage_contract.accounting_policy_identity,
        )
        != (
            batch_ref.client_configuration_identity,
            batch_ref.capability_profile_identity,
            batch_ref.accounting_policy_identity,
        )
        or (
            stage_perm.stage,
            stage_perm.provider_id,
            stage_perm.model_configuration_identity,
            stage_perm.capability_profile_identity,
            stage_perm.accounting_policy_identity,
            stage_perm.initial_request_identity,
            stage_perm.initial_payload_identity,
        )
        != (
            stage_id,
            batch_ref.provider_id,
            batch_ref.client_configuration_identity,
            batch_ref.capability_profile_identity,
            batch_ref.accounting_policy_identity,
            request.request_identity,
            payload.payload_identity,
        )
        or request.settings.model_id != batch_ref.model_id
        or prompt_identity != batch_ref.prompt_identity
        or schema_identity != batch_ref.schema_identity
    ):
        raise ValueError("persisted relationship stage contracts disagree with reconstructed batch")

    batch_values = dict(
        batch_index=batch_ref.batch_index,
        workspace_id=workspace_id,
        paper_ids=descriptor.paper_ids,
        candidates=candidates,
        relationship_aliases=aliases,
        permissions=permissions,
        manifest=manifest,
        request=request,
        payload=payload,
        accounting=accounting,
        profile=descriptor.profile,
        accounting_policy=descriptor.accounting_policy,
        provider_id=batch_ref.provider_id,
        model_id=batch_ref.model_id,
        client_configuration_identity=batch_ref.client_configuration_identity,
        configuration_identity=config_identity,
        workflow_identity=_relationship_workflow_identity(),
        prompt_identity=prompt_identity,
        schema_identity=schema_identity,
    )
    batch = PreparedRelationshipBatch(
        **batch_values,
        batch_identity=_digest({"contract_version": "multimodal-relationship-batch-v1", **batch_values}),
    )
    if batch.batch_identity != batch_ref.batch_identity:
        raise ValueError("reconstructed relationship batch identity disagrees with continuation descriptor")

    ev_ids, rep_perms, cap_links = manifest_permissions(batch.manifest, batch.request.selected_aliases)
    if (
        not set(ev_ids).issubset(authorization.permitted_evidence_ids)
        or not set(rep_perms).issubset(authorization.permitted_representations)
        or not set(cap_links).issubset(authorization.permitted_caption_relationships)
        or accounting.total_token_reservation > authorization.max_reserved_tokens
    ):
        raise ValueError("reconstructed relationship stage permissions exceed persisted authorization")

    return _ReconstructedRelationshipStage(
        batch=batch,
        stage_id=stage_id,
        request=request,
        payload=payload,
        accounting=accounting,
    )


def _load_stage_assessments(
    persistence: ResearchPersistence,
    workspace_id: str,
    operation_id: str,
    stage: _ReconstructedRelationshipStage,
    attempt_id: str,
) -> ValidatedRelationshipBatch:
    attempt = persistence.load_attempt(workspace_id, attempt_id)
    outcome = persistence.load_attempt_outcome(workspace_id, attempt_id)
    response = persistence.load_attempt_response(workspace_id, attempt_id)
    if (
        (
            attempt.operation_id,
            attempt.stage_id,
            attempt.request_identity,
            attempt.payload_identity,
            attempt.accounting_identity,
            outcome.outcome,
            response.request_identity,
        )
        != (
            operation_id,
            stage.stage_id,
            stage.request.request_identity,
            stage.payload.payload_identity,
            accounting_identity(stage.accounting),
            "succeeded",
            stage.request.request_identity,
        )
    ):
        raise ValueError("saved relationship attempt or response binding is invalid")
    return validate_relationship_response(response.content, stage.batch)


def _verify_saved_assessment_against_batch(
    persistence: ResearchPersistence,
    workspace_id: str,
    operation_id: str,
    stage_id: str,
    batch: PreparedRelationshipBatch,
    attempt_id: str,
    validated_batch: ValidatedRelationshipBatch,
    result_id: str,
) -> SavedRelationshipAssessment:
    persistence.validate_prerequisite_results(workspace_id, (result_id,), eligibility="valid")
    result, provenance = persistence.load_result(workspace_id, result_id)
    if (
        result.workspace_id != workspace_id
        or result.result_id != result_id
        or result.operation_id != operation_id
        or result.stage_id != stage_id
        or result.manifest_id != batch.manifest.manifest_id
        or result.transport_outcome != "succeeded"
        or result.application_validation != "valid"
        or result.semantic_verification not in {"supported", "unsupported", "insufficient", "unverified"}
        or provenance.workspace_id != workspace_id
        or provenance.result_id != result_id
        or provenance.operation_id != operation_id
        or provenance.stage_id != stage_id
        or provenance.kind != "inference_attempt"
        or provenance.attempt_id != attempt_id
        or not isinstance(result.result, dict)
    ):
        raise ValueError("saved result does not bind this exact relationship attempt")
    _require_relationship_persistence_format(result.result, "saved relationship assessment")

    stored_candidate_id = result.result.get("candidate_id")
    matched = [
        (idx, candidate, assessment)
        for idx, (candidate, assessment) in enumerate(zip(batch.candidates, validated_batch.assessments, strict=True))
        if candidate.candidate_id == stored_candidate_id
    ]
    if len(matched) != 1:
        raise ValueError("saved relationship assessment candidate is absent from reconstructed batch assessments")
    rel_index, candidate, assessment = matched[0]
    expected_semantic = _semantic_status_for_assessment(assessment)
    expected_payload = _relationship_result_payload(
        batch, candidate, assessment, relationship_alias=batch.relationship_aliases[rel_index]
    )
    try:
        stored_assessment = ValidatedRelationshipAssessment.model_validate(
            result.result.get("assessment"), strict=False
        )
    except Exception as exc:
        raise ValueError("stored relationship assessment failed schema validation") from exc
    if (
        result.semantic_verification != expected_semantic
        or stored_assessment != assessment
        or _digest(expected_payload) != _digest(result.result)
    ):
        raise ValueError("stored relationship assessment differs from revalidated provider response")

    for premise in candidate.premises:
        open_supported_verification_premise(persistence, workspace_id, premise.result_id)

    expected_deps = _relationship_dependencies(batch, result_id, rel_index)
    with persistence.database.connection() as connection:
        rows = connection.execute(
            "SELECT dependency_number,dependency_kind,target_result_id,manifest_id,snapshot_id,evidence_id,dependency_identity "
            "FROM research_result_dependencies WHERE workspace_id=? AND result_id=? ORDER BY dependency_number",
            (workspace_id, result_id),
        ).fetchall()
    actual_tuples = [
        (
            row["dependency_number"],
            row["dependency_kind"],
            row["target_result_id"],
            row["manifest_id"],
            row["snapshot_id"],
            row["evidence_id"],
            row["dependency_identity"],
        )
        for row in rows
    ]
    expected_tuples = [
        (
            dep.dependency_number,
            dep.dependency_kind,
            dep.target_result_id,
            dep.manifest_id,
            dep.snapshot_id,
            dep.evidence_id,
            dep.dependency_identity,
        )
        for dep in expected_deps
    ]
    if actual_tuples != expected_tuples:
        raise ValueError("stored relationship assessment dependencies disagree with authoritative bindings")

    return SavedRelationshipAssessment(
        result_id=result_id,
        workspace_id=workspace_id,
        operation_id=operation_id,
        stage_id=stage_id,
        manifest_id=result.manifest_id,
        attempt_id=attempt_id,
        batch_identity=batch.batch_identity,
        candidate=candidate,
        assessment=assessment,
        semantic_verification=expected_semantic,
    )


def open_saved_relationship_assessment(
    persistence: ResearchPersistence,
    workspace_id: str,
    result_id: str,
) -> SavedRelationshipAssessment:
    """Reopen a persisted relationship assessment against its stage's authoritative response and premises."""
    persistence.validate_prerequisite_results(workspace_id, (result_id,), eligibility="valid")
    result, provenance = persistence.load_result(workspace_id, result_id)
    if (
        result.workspace_id != workspace_id
        or result.result_id != result_id
        or result.transport_outcome != "succeeded"
        or result.application_validation != "valid"
        or result.semantic_verification not in {"supported", "unsupported", "insufficient", "unverified"}
        or not result.stage_id.startswith(RELATIONSHIP_STAGE_PREFIX)
        or provenance.workspace_id != workspace_id
        or provenance.result_id != result_id
        or provenance.operation_id != result.operation_id
        or provenance.stage_id != result.stage_id
        or provenance.kind != "inference_attempt"
        or provenance.attempt_id is None
        or not isinstance(result.result, dict)
    ):
        raise ValueError("saved result is not a valid relationship verification assessment")

    _operation, authorization, descriptor = _load_operation_descriptor(persistence, workspace_id, result.operation_id)
    stage = _reconstruct_single_stage(
        persistence, workspace_id, result.operation_id, descriptor, authorization, result.stage_id
    )
    validated_batch = _load_stage_assessments(
        persistence, workspace_id, result.operation_id, stage, provenance.attempt_id
    )
    return _verify_saved_assessment_against_batch(
        persistence,
        workspace_id,
        result.operation_id,
        stage.stage_id,
        stage.batch,
        provenance.attempt_id,
        validated_batch,
        result_id,
    )


def open_supported_relationship_assessment(
    persistence: ResearchPersistence,
    workspace_id: str,
    result_id: str,
) -> SavedRelationshipAssessment:
    """Authoritatively reopen a persisted relationship assessment and require an eligible supported verdict."""
    saved = open_saved_relationship_assessment(persistence, workspace_id, result_id)
    if (
        saved.assessment.verdict != "supported"
        or saved.assessment.withheld
        or not saved.assessment.eligible_supported
        or saved.semantic_verification != "supported"
    ):
        raise ValueError("persisted relationship assessment is not an eligible supported relationship")
    persistence.validate_prerequisite_results(workspace_id, (result_id,), eligibility="verified_finalization")
    return saved


def open_saved_relationship_batch(
    persistence: ResearchPersistence,
    workspace_id: str,
    operation_id: str,
    stage_id: str,
) -> SavedRelationshipBatch:
    """Reopen and revalidate every assessment of a persisted relationship batch stage."""
    _operation, authorization, descriptor = _load_operation_descriptor(persistence, workspace_id, operation_id)
    stage = _reconstruct_single_stage(
        persistence, workspace_id, operation_id, descriptor, authorization, stage_id
    )
    result_ids = persistence.result_ids_for_stage(workspace_id, operation_id, stage_id)
    if len(result_ids) != len(stage.batch.candidates):
        raise ValueError("persisted relationship batch results are incomplete or missing")
    _first_result, first_prov = persistence.load_result(workspace_id, result_ids[0])
    if first_prov.attempt_id is None:
        raise ValueError("persisted relationship batch lacks inference attempt provenance")
    validated_batch = _load_stage_assessments(
        persistence, workspace_id, operation_id, stage, first_prov.attempt_id
    )
    assessments = [
        _verify_saved_assessment_against_batch(
            persistence, workspace_id, operation_id, stage_id, stage.batch, first_prov.attempt_id, validated_batch, rid
        )
        for rid in result_ids
    ]
    by_cid = {item.candidate.candidate_id: item for item in assessments}
    if len(by_cid) != len(stage.batch.candidates):
        raise ValueError("persisted relationship batch contains duplicate or mismatched assessments")
    ordered = tuple(by_cid[cand.candidate_id] for cand in stage.batch.candidates)
    return SavedRelationshipBatch(
        workspace_id=workspace_id,
        operation_id=operation_id,
        stage_id=stage_id,
        batch=stage.batch,
        attempt_id=first_prov.attempt_id,
        assessments=ordered,
    )


class RelationshipVerificationWorkflow:
    """Authorize, execute, persist, recover, and reopen relationship verification operations."""

    def __init__(
        self,
        *,
        repository: LocalRepository,
        scheduler: ResearchInferenceScheduler,
        consent: RelationshipConsentBoundary,
        persistence: ResearchPersistence | None = None,
        utc_now=lambda: datetime.now(timezone.utc),
        monotonic=lambda: 0.0,
    ):
        if not scheduler.uses_consent_provider(consent):
            raise ValueError("relationship consent boundary must also be the scheduler's trusted consent provider")
        self.repository = repository
        self.scheduler = scheduler
        self.consent = consent
        self.authorization_transform = None
        self.persistence = persistence or ResearchPersistence(repository)
        self.utc_now = utc_now
        self.monotonic = monotonic

    def _validate_batch_registration(self, batch: PreparedRelationshipBatch) -> None:
        registration = self.scheduler.registered_client(batch.client_configuration_identity)
        settings, profile, policy, config_id = _validate_relationship_registration(registration)
        if (
            config_id != batch.configuration_identity
            or registration.provider_id != batch.provider_id
            or registration.model_id != batch.model_id
            or settings != batch.request.settings
            or profile != batch.profile
            or policy != batch.accounting_policy
        ):
            raise ValueError("relationship batch configuration differs from scheduler's registered client")
        payload = registration.prepare_payload(batch.request)
        computed = account_payload(
            request_identity=batch.request.request_identity,
            payload=payload,
            profile=profile,
            policy=policy,
        )
        accounting = registration.verify_request_accounting(batch.request, payload, computed)
        if payload != batch.payload or accounting != batch.accounting or accounting.capacity_exceeded:
            raise ValueError("relationship batch payload or accounting differs from registered client")

    def _build_continuation_descriptor(
        self,
        plan: RelationshipPlan,
        batches: tuple[PreparedRelationshipBatch, ...],
    ) -> RelationshipContinuationDescriptor:
        first_batch = batches[0]
        batch_refs = tuple(
            RelationshipContinuationBatchRef(
                batch_index=b.batch_index,
                stage_id=relationship_stage_id(b.batch_index),
                batch_identity=b.batch_identity,
                manifest_id=b.manifest.manifest_id,
                request_identity=b.request.request_identity,
                payload_identity=b.payload.payload_identity,
                accounting_identity=accounting_identity(b.accounting),
                client_configuration_identity=b.client_configuration_identity,
                capability_profile_identity=b.profile.identity,
                accounting_policy_identity=b.accounting_policy.identity,
                provider_id=b.provider_id,
                model_id=b.model_id,
                prompt_identity=b.prompt_identity,
                schema_identity=b.schema_identity,
                candidate_refs=tuple(
                    RelationshipContinuationCandidateRef(
                        candidate_id=c.candidate_id,
                        relationship_alias=alias,
                        premise_result_ids=tuple(p.result_id for p in c.premises),
                    )
                    for alias, c in zip(b.relationship_aliases, b.candidates, strict=True)
                ),
            )
            for b in batches
        )
        return RelationshipContinuationDescriptor(
            contract_version=RELATIONSHIP_CONTINUATION_CONTRACT_VERSION,
            persistence_format_version=RELATIONSHIP_PERSISTENCE_FORMAT_VERSION,
            workflow_identity=plan.workflow_identity,
            plan_identity=plan.plan_identity,
            plan_status="prepared" if plan.status == "prepared" else "partial",
            workspace_id=plan.workspace_id,
            paper_ids=plan.paper_ids,
            explicit_paper_scope=plan.explicit_paper_scope,
            limits=plan.limits,
            aggregate_token_budget=plan.aggregate_token_budget,
            total_reserved_tokens=plan.planned_reservation,
            max_requests=plan.max_requests,
            total_requests=len(batches),
            configuration_identity=plan.configuration_identity,
            client_configuration_identity=plan.client_configuration_identity,
            capability_profile_identity=plan.capability_profile_identity,
            accounting_policy_identity=plan.accounting_policy_identity,
            provider_id=plan.provider_id,
            model_id=plan.model_id,
            profile=first_batch.profile,
            accounting_policy=first_batch.accounting_policy,
            batches=batch_refs,
            outcomes=tuple(
                RelationshipContinuationOutcomeRef(
                    request=o.request,
                    candidate_id=o.candidate_id,
                    status=o.status,
                    batch_index=o.batch_index,
                    batch_identity=o.batch_identity,
                    relationship_alias=o.relationship_alias,
                    required_tokens=o.required_tokens,
                    reason=o.reason,
                )
                for o in plan.outcomes
            ),
        )

    def _build_authorization(
        self,
        plan: RelationshipPlan,
        *,
        authorization_expires_at: float,
    ) -> OperationAuthorization:
        ev_union: set[str] = set()
        rep_union: set[str] = set()
        cap_union: set[str] = set()
        stages: list[StagePermission] = []

        for batch in plan.batches:
            ev_ids, rep_perms, cap_links = manifest_permissions(batch.manifest, batch.request.selected_aliases)
            ev_union.update(ev_ids)
            rep_union.update(rep_perms)
            cap_union.update(cap_links)
            stage_id = relationship_stage_id(batch.batch_index)
            stages.append(
                StagePermission(
                    stage=stage_id,
                    provider_id=batch.provider_id,
                    model_configuration_identity=batch.client_configuration_identity,
                    capability_profile_identity=batch.profile.identity,
                    accounting_policy_identity=batch.accounting_policy.identity,
                    initial_request_identity=batch.request.request_identity,
                    initial_payload_identity=batch.payload.payload_identity,
                )
            )

        descriptor = self._build_continuation_descriptor(plan, plan.batches)
        descriptor_json = json.dumps(
            descriptor.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        descriptor_token = base64.urlsafe_b64encode(descriptor_json.encode("utf-8")).decode("ascii").rstrip("=")
        return OperationAuthorization(
            purpose=f"relationship_verification:v1:{descriptor_token}",
            workspace_id=plan.workspace_id,
            paper_ids=plan.paper_ids,
            permitted_evidence_ids=tuple(sorted(ev_union)),
            permitted_representations=tuple(sorted(rep_union)),
            permitted_caption_relationships=tuple(sorted(cap_union)),
            stages=tuple(stages),
            max_request_attempts=len(plan.batches),
            max_reserved_tokens=plan.planned_reservation,
            expires_at=authorization_expires_at,
        )

    async def execute(
        self,
        plan: RelationshipPlan,
        *,
        authorization_expires_at: float,
        authorization_transform=None,
    ) -> RelationshipWorkflowResult:
        """Confirm, authorize, checkpoint, and sequentially execute eligible relationship batches."""
        if isinstance(authorization_expires_at, bool) or not isinstance(authorization_expires_at, (int, float)):
            raise ValueError("authorization expiry must be numeric")
        if authorization_expires_at <= self.monotonic():
            raise ValueError("relationship authorization expiry must be in the future")

        plan = revalidate_relationship_plan(persistence=self.persistence, plan=plan, scheduler=self.scheduler)

        if not plan.batches or plan.status == "failed":
            candidate_results = tuple(
                RelationshipCandidateResult(
                    request=outcome.request,
                    candidate=outcome.candidate,
                    candidate_id=outcome.candidate_id,
                    status=outcome.status,  # type: ignore[arg-type]
                    semantic_status="unverified",
                    reason=outcome.reason,
                )
                for outcome in plan.outcomes
            )
            return RelationshipWorkflowResult(
                status="preparation_failed",
                workspace_id=plan.workspace_id,
                paper_ids=plan.paper_ids,
                plan_identity=plan.plan_identity,
                candidate_results=candidate_results,
                batch_results=(),
                reason="no relationship candidates qualified for dispatch",
            )

        authorization = self._build_authorization(plan, authorization_expires_at=authorization_expires_at)
        transform = authorization_transform or self.authorization_transform
        if transform is not None:
            authorization = transform(authorization, plan)
        try:
            grant = await self.consent.confirm_exact_relationship_verification(plan, authorization)
        except asyncio.CancelledError:
            return self._unauthorized_cancelled_result(plan, "relationship authorization was cancelled")
        if grant is None:
            return self._unauthorized_cancelled_result(plan, "relationship authorization was denied")

        grant = RelationshipConsentGrant.model_validate(grant.model_dump(mode="python"))
        if (
            grant.plan_identity,
            grant.authorization_identity,
            grant.reserved_tokens,
            grant.total_requests,
        ) != (
            plan.plan_identity,
            authorization.identity,
            plan.planned_reservation,
            len(plan.batches),
        ):
            return self._unauthorized_cancelled_result(
                plan, "consent did not bind the exact prepared relationship plan"
            )

        if authorization_expires_at <= self.monotonic():
            return self._unauthorized_cancelled_result(
                plan, "relationship authorization expired before execution", terminal_reason="expired"
            )
        plan = revalidate_relationship_plan(persistence=self.persistence, plan=plan, scheduler=self.scheduler)

        try:
            operation_id = await self.scheduler.authorize_operation(
                authorization, expected_receipt_id=grant.receipt_id
            )
        except Exception as exc:
            return self._unauthorized_cancelled_result(
                plan, f"relationship authorization failed: {type(exc).__name__}"
            )

        now_utc = self.utc_now().astimezone(timezone.utc)
        for batch in plan.batches:
            stage_id = relationship_stage_id(batch.batch_index)
            try:
                self.persistence.save_prepared_request(
                    operation_id=operation_id,
                    stage_id=stage_id,
                    manifest=batch.manifest,
                    request=batch.request,
                    payload=batch.payload,
                    accounting=batch.accounting,
                    created_at_utc=now_utc,
                )
            except Exception as exc:
                batch_results = tuple(
                    RelationshipBatchExecutionResult(
                        batch_index=b.batch_index,
                        stage_id=relationship_stage_id(b.batch_index),
                        batch_identity=b.batch_identity,
                        manifest_id=b.manifest.manifest_id,
                        status="execution_failed" if b.batch_index == batch.batch_index else "not_attempted",
                        reason=(
                            f"authorized relationship batch inputs could not be checkpointed: {type(exc).__name__}"
                            if b.batch_index == batch.batch_index
                            else "prior batch checkpoint failed"
                        ),
                    )
                    for b in plan.batches
                )
                return self._build_workflow_result(
                    plan=plan,
                    operation_id=operation_id,
                    execution_source="new_authorization",
                    batch_results=batch_results,
                    terminal_reason=None,
                    reason=f"authorized relationship batch {batch.batch_index} could not be checkpointed",
                )

        stages = tuple(
            _ReconstructedRelationshipStage(
                batch=batch,
                stage_id=relationship_stage_id(batch.batch_index),
                request=batch.request,
                payload=batch.payload,
                accounting=batch.accounting,
            )
            for batch in plan.batches
        )
        return await self._execute_stages(
            plan=plan,
            operation_id=operation_id,
            stages=stages,
            execution_source="new_authorization",
            allow_dispatch=True,
        )

    async def recover_operation(
        self,
        workspace_id: str,
        operation_id: str,
        *,
        continue_pending: bool = False,
    ) -> RelationshipWorkflowResult:
        """Recover persisted relationship batches independently and optionally dispatch pending stages."""
        self.scheduler.recover_operations(workspace_id)
        _operation, authorization, descriptor = _load_operation_descriptor(self.persistence, workspace_id, operation_id)
        premise_cache: dict[str, Any] = {}

        stage_entries: list[
            tuple[RelationshipContinuationBatchRef, _ReconstructedRelationshipStage | None, str | None]
        ] = []
        ev_union: set[str] = set()
        rep_union: set[str] = set()
        cap_union: set[str] = set()
        total_tokens = 0
        op_eligible = True
        op_eligibility_reason: str | None = None

        for batch_ref in descriptor.batches:
            try:
                stage = _reconstruct_single_stage(
                    self.persistence,
                    workspace_id,
                    operation_id,
                    descriptor,
                    authorization,
                    batch_ref.stage_id,
                    premise_cache=premise_cache,
                )
            except Exception as exc:
                stage_entries.append((batch_ref, None, f"{type(exc).__name__}: {exc}"))
                if op_eligible:
                    op_eligible = False
                    op_eligibility_reason = (
                        f"operation-level relationship eligibility failed at stage {batch_ref.stage_id}: "
                        f"{type(exc).__name__}"
                    )
                continue
            stage_entries.append((batch_ref, stage, None))
            ev_ids, rep_perms, cap_links = manifest_permissions(stage.batch.manifest, stage.batch.request.selected_aliases)
            ev_union.update(ev_ids)
            rep_union.update(rep_perms)
            cap_union.update(cap_links)
            total_tokens += stage.accounting.total_token_reservation

        if op_eligible and (
            total_tokens != descriptor.total_reserved_tokens
            or set(authorization.permitted_evidence_ids) != ev_union
            or set(authorization.permitted_representations) != rep_union
            or set(authorization.permitted_caption_relationships) != cap_union
        ):
            op_eligible = False
            op_eligibility_reason = "persisted relationship authorization permissions disagree with reconstructed batches"

        candidate_by_id: dict[str, RelationshipCandidate] = {}
        for _batch_ref, stage, _err in stage_entries:
            if stage is not None:
                for cand in stage.batch.candidates:
                    candidate_by_id[cand.candidate_id] = cand

        plan_outcomes = tuple(
            {
                "request": ref.request,
                "candidate": candidate_by_id.get(ref.candidate_id),
                "candidate_id": ref.candidate_id,
                "status": ref.status,
                "batch_index": ref.batch_index,
                "batch_identity": ref.batch_identity,
                "relationship_alias": ref.relationship_alias,
                "required_tokens": ref.required_tokens,
                "reason": ref.reason,
            }
            for ref in descriptor.outcomes
        )
        return await self._execute_stages_from_descriptor(
            descriptor=descriptor,
            plan_outcomes=plan_outcomes,
            operation_id=operation_id,
            stage_entries=tuple(stage_entries),
            operation_eligible=op_eligible,
            operation_eligibility_reason=op_eligibility_reason,
            execution_source="durable_continuation" if continue_pending else "durable_recovery",
            allow_dispatch=continue_pending,
        )

    async def _execute_stages(
        self,
        *,
        plan: RelationshipPlan,
        operation_id: str,
        stages: tuple[_ReconstructedRelationshipStage, ...],
        execution_source: Literal["new_authorization", "durable_recovery", "durable_continuation"],
        allow_dispatch: bool,
    ) -> RelationshipWorkflowResult:
        descriptor = self._build_continuation_descriptor(plan, tuple(s.batch for s in stages))
        batch_refs = descriptor.batches
        plan_outcomes = tuple(
            {
                "request": outcome.request,
                "candidate": outcome.candidate,
                "candidate_id": outcome.candidate_id,
                "status": outcome.status,
                "batch_index": outcome.batch_index,
                "batch_identity": outcome.batch_identity,
                "relationship_alias": outcome.relationship_alias,
                "required_tokens": outcome.required_tokens,
                "reason": outcome.reason,
            }
            for outcome in plan.outcomes
        )
        return await self._execute_stages_from_descriptor(
            descriptor=descriptor,
            plan_outcomes=plan_outcomes,
            operation_id=operation_id,
            stage_entries=tuple((ref, s, None) for ref, s in zip(batch_refs, stages, strict=True)),
            operation_eligible=True,
            operation_eligibility_reason=None,
            execution_source=execution_source,
            allow_dispatch=allow_dispatch,
        )

    async def _execute_stages_from_descriptor(
        self,
        *,
        descriptor: RelationshipContinuationDescriptor,
        plan_outcomes: tuple[dict[str, Any], ...],
        operation_id: str,
        stage_entries: tuple[
            tuple[RelationshipContinuationBatchRef, _ReconstructedRelationshipStage | None, str | None], ...
        ],
        operation_eligible: bool,
        operation_eligibility_reason: str | None,
        execution_source: Literal["new_authorization", "durable_recovery", "durable_continuation"],
        allow_dispatch: bool,
    ) -> RelationshipWorkflowResult:
        batch_results: list[RelationshipBatchExecutionResult] = []
        halted = False
        halted_reason: str | None = None

        for batch_ref, stage, recon_error in stage_entries:
            stage_id = batch_ref.stage_id
            attempts = [
                item for item in self.scheduler.attempts_for_operation(operation_id) if item.stage == stage_id
            ]
            completed = self.scheduler.completed_response(operation_id, stage_id)

            if stage is None:
                if attempts and completed is None:
                    prior = attempts[-1]
                    fail_status: RelationshipBatchExecutionStatus = (
                        "outcome_unknown"
                        if prior.outcome == "outcome_unknown"
                        else "rate_limited"
                        if prior.outcome == "rate_limited"
                        else "execution_failed"
                    )
                    batch_results.append(
                        RelationshipBatchExecutionResult(
                            batch_index=batch_ref.batch_index,
                            stage_id=stage_id,
                            batch_identity=batch_ref.batch_identity,
                            manifest_id=batch_ref.manifest_id,
                            status=fail_status,
                            attempt_id=prior.attempt_identity,
                            reason=recon_error
                            or "attempted relationship stage could not be reconstructed and will not be replayed",
                        )
                    )
                else:
                    op_state_missing = self.scheduler.operation_state(operation_id)
                    term_missing: Literal["cancelled", "revoked", "expired"] | None = (
                        op_state_missing.state
                        if op_state_missing.state in {"cancelled", "revoked", "expired"}
                        else None
                    )
                    batch_results.append(
                        RelationshipBatchExecutionResult(
                            batch_index=batch_ref.batch_index,
                            stage_id=stage_id,
                            batch_identity=batch_ref.batch_identity,
                            manifest_id=batch_ref.manifest_id,
                            status="execution_failed",
                            terminal_reason=term_missing,
                            attempt_id=attempts[-1].attempt_identity if attempts else None,
                            reason=recon_error or "relationship stage could not be reconstructed from durable sources",
                        )
                    )
                halted = True
                halted_reason = batch_results[-1].reason
                continue

            batch = stage.batch
            if completed is not None:
                batch_result = self._validate_and_persist_batch(
                    batch, operation_id, stage_id, stage.request, stage.payload, stage.accounting, completed, attempts
                )
                batch_results.append(batch_result)
                if batch_result.status != "completed":
                    halted = True
                    halted_reason = batch_result.reason or f"batch {batch.batch_index} ended with {batch_result.status}"
                continue

            if attempts:
                prior = attempts[-1]
                status: RelationshipBatchExecutionStatus = (
                    "outcome_unknown"
                    if prior.outcome == "outcome_unknown"
                    else "rate_limited"
                    if prior.outcome == "rate_limited"
                    else "execution_failed"
                )
                batch_results.append(
                    RelationshipBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status=status,
                        attempt_id=prior.attempt_identity,
                        reason="attempted relationship stage has no completed response and will not be replayed",
                    )
                )
                halted = True
                halted_reason = batch_results[-1].reason
                continue

            op_state = self.scheduler.operation_state(operation_id)
            terminal_reason: Literal["cancelled", "revoked", "expired"] | None = (
                op_state.state if op_state.state in {"cancelled", "revoked", "expired"} else None
            )

            if not allow_dispatch:
                batch_results.append(
                    RelationshipBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="cancelled" if terminal_reason is not None else "not_attempted",
                        terminal_reason=terminal_reason,
                        reason=(
                            f"operation is {terminal_reason}"
                            if terminal_reason is not None
                            else "relationship batch has not been dispatched"
                        ),
                    )
                )
                continue

            if halted:
                batch_results.append(
                    RelationshipBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="not_attempted",
                        terminal_reason=terminal_reason,
                        reason=halted_reason or "halted after prior batch issue",
                    )
                )
                continue

            if op_state.remote_outcome_unknown or op_state.state == "outcome_unknown":
                batch_results.append(
                    RelationshipBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="outcome_unknown",
                        reason="prior remote outcome is unknown; pending relationship batches will not be dispatched",
                    )
                )
                halted = True
                halted_reason = batch_results[-1].reason
                continue

            if terminal_reason is not None or op_state.state != "authorized":
                batch_results.append(
                    RelationshipBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="cancelled",
                        terminal_reason=terminal_reason,
                        reason="pending batch dispatch requires active unexpired authorization",
                    )
                )
                halted = True
                halted_reason = batch_results[-1].reason
                continue

            if not operation_eligible:
                batch_results.append(
                    RelationshipBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="execution_failed",
                        terminal_reason=terminal_reason,
                        reason=operation_eligibility_reason
                        or "operation-level relationship eligibility could not be established",
                    )
                )
                halted = True
                halted_reason = batch_results[-1].reason
                continue

            authorization = self.scheduler.operation_authorization(operation_id)
            if (
                authorization.max_request_attempts - op_state.request_attempts < 1
                or authorization.max_reserved_tokens - op_state.reserved_tokens
                < stage.accounting.total_token_reservation
            ):
                batch_results.append(
                    RelationshipBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="execution_failed",
                        reason="remaining authorized attempt or token budget is insufficient for pending batch",
                    )
                )
                halted = True
                halted_reason = batch_results[-1].reason
                continue

            try:
                self._validate_batch_registration(batch)
                premise_result_ids = tuple(
                    dict.fromkeys(p.result_id for candidate in batch.candidates for p in candidate.premises)
                )
                self.scheduler.validate_stage_prerequisites(
                    operation_id, stage_id, premise_result_ids, eligibility="verified_finalization"
                )
                revalidate_relationship_batch(persistence=self.persistence, batch=batch, scheduler=self.scheduler)
            except Exception as exc:
                batch_results.append(
                    RelationshipBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="execution_failed",
                        reason=f"pending relationship batch failed pre-dispatch premise revalidation: {type(exc).__name__}",
                    )
                )
                halted = True
                halted_reason = batch_results[-1].reason
                continue

            try:
                response = await self.scheduler.dispatch(
                    operation_id=operation_id,
                    stage=stage_id,
                    manifest=batch.manifest,
                    request=batch.request,
                )
            except asyncio.CancelledError:
                failed = self._failed_batch_result(
                    batch, stage_id, operation_id, "relationship execution was cancelled"
                )
                batch_results.append(failed)
                halted = True
                halted_reason = failed.reason
                continue
            except Exception as exc:
                failed = self._failed_batch_result(
                    batch, stage_id, operation_id, f"{type(exc).__name__}: inference failed"
                )
                batch_results.append(failed)
                halted = True
                halted_reason = failed.reason
                continue

            attempts = [
                item for item in self.scheduler.attempts_for_operation(operation_id) if item.stage == stage_id
            ]
            batch_result = self._validate_and_persist_batch(
                batch, operation_id, stage_id, stage.request, stage.payload, stage.accounting, response, attempts
            )
            batch_results.append(batch_result)
            if batch_result.status != "completed":
                halted = True
                halted_reason = batch_result.reason or f"batch {batch.batch_index} ended with {batch_result.status}"

        final_state = self.scheduler.operation_state(operation_id)
        final_terminal: Literal["cancelled", "revoked", "expired"] | None = (
            final_state.state if final_state.state in {"cancelled", "revoked", "expired"} else None
        )
        return self._compose_result_from_batches(
            descriptor=descriptor,
            plan_outcomes=plan_outcomes,
            operation_id=operation_id,
            execution_source=execution_source,
            batch_results=tuple(batch_results),
            terminal_reason=final_terminal,
        )

    def _validate_and_persist_batch(
        self,
        batch: PreparedRelationshipBatch,
        operation_id: str,
        stage_id: str,
        prepared_request: PreparedInferenceRequest,
        prepared_payload: Any,
        prepared_accounting: Any,
        response: ResearchInferenceResponse,
        attempts: list[ResearchAttempt],
    ) -> RelationshipBatchExecutionResult:
        if not attempts or attempts[-1].outcome != "succeeded":
            return RelationshipBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=stage_id,
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="execution_failed",
                reason="completed relationship batch lacks a successful durable attempt",
            )
        attempt_id = attempts[-1].attempt_identity
        try:
            attempt = self.persistence.load_attempt(batch.workspace_id, attempt_id)
            outcome = self.persistence.load_attempt_outcome(batch.workspace_id, attempt_id)
            stored_request, stored_payload, stored_accounting = self.persistence.load_prepared_request(
                batch.workspace_id, operation_id, stage_id, batch.manifest
            )
            stored_response = self.persistence.load_attempt_response(batch.workspace_id, attempt_id)
        except Exception as exc:
            return RelationshipBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=stage_id,
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="execution_failed",
                attempt_id=attempt_id,
                reason=f"durable relationship attempt or response record could not be loaded: {type(exc).__name__}",
            )
        if (
            response.request_identity != prepared_request.request_identity
            or stored_response != response
            or stored_request != prepared_request
            or stored_payload != prepared_payload
            or stored_accounting != prepared_accounting
            or (
                attempt.operation_id,
                attempt.stage_id,
                attempt.request_identity,
                attempt.payload_identity,
                attempt.accounting_identity,
                outcome.outcome,
            )
            != (
                operation_id,
                stage_id,
                prepared_request.request_identity,
                prepared_payload.payload_identity,
                accounting_identity(prepared_accounting),
                "succeeded",
            )
        ):
            return RelationshipBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=stage_id,
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="execution_failed",
                attempt_id=attempt_id,
                reason="durable relationship response disagrees with its exact prepared request",
            )

        try:
            validated = validate_relationship_response(response.content, batch)
        except Exception as exc:
            try:
                diagnostic_id = self._persist_invalid_diagnostic(
                    batch, operation_id, stage_id, attempt_id, f"{type(exc).__name__}: {exc}"
                )
            except Exception as persist_exc:
                return RelationshipBatchExecutionResult(
                    batch_index=batch.batch_index,
                    stage_id=stage_id,
                    batch_identity=batch.batch_identity,
                    manifest_id=batch.manifest.manifest_id,
                    status="awaiting_persistence",
                    attempt_id=attempt_id,
                    reason=f"invalid-response diagnostic persistence failed: {type(persist_exc).__name__}",
                )
            return RelationshipBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=stage_id,
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="invalid_response",
                attempt_id=attempt_id,
                diagnostic_result_id=diagnostic_id,
                reason="provider relationship response failed strict schema, alias, context, or permission validation",
            )

        if not self.persistence.result_ids_for_stage(batch.workspace_id, operation_id, stage_id):
            try:
                self._verify_batch_premises_before_persist(batch)
            except Exception as exc:
                return RelationshipBatchExecutionResult(
                    batch_index=batch.batch_index,
                    stage_id=stage_id,
                    batch_identity=batch.batch_identity,
                    manifest_id=batch.manifest.manifest_id,
                    status="execution_failed",
                    attempt_id=attempt_id,
                    reason=(
                        "participating supported premise is no longer authoritatively valid before persistence: "
                        f"{type(exc).__name__}"
                    ),
                )

        try:
            result_ids = self._persist_batch_assessments(batch, operation_id, stage_id, attempt_id, validated)
        except Exception as exc:
            return RelationshipBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=stage_id,
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="awaiting_persistence",
                attempt_id=attempt_id,
                reason=f"relationship assessment persistence failed: {type(exc).__name__}",
            )
        return RelationshipBatchExecutionResult(
            batch_index=batch.batch_index,
            stage_id=stage_id,
            batch_identity=batch.batch_identity,
            manifest_id=batch.manifest.manifest_id,
            status="completed",
            attempt_id=attempt_id,
            result_ids=result_ids,
            assessments=validated.assessments,
        )

    def _verify_batch_premises_before_persist(self, batch: PreparedRelationshipBatch) -> None:
        """Reopen every participating supported premise before newly persisting post-inference assessments."""
        premise_ids = tuple(dict.fromkeys(p.result_id for c in batch.candidates for p in c.premises))
        contexts = {
            rid: open_supported_verification_premise_context(self.persistence, batch.workspace_id, rid)
            for rid in premise_ids
        }
        for candidate in batch.candidates:
            source = RelationshipCandidateInput(
                premise_result_ids=tuple(p.result_id for p in candidate.premises),
                proposition=candidate.proposition,
            )
            rebuilt = _open_relationship_candidate(self.persistence, batch.workspace_id, source, contexts)
            if rebuilt != candidate:
                raise ValueError("participating supported premise changed during relationship inference")

    def _persist_batch_assessments(
        self,
        batch: PreparedRelationshipBatch,
        operation_id: str,
        stage_id: str,
        attempt_id: str,
        validated: ValidatedRelationshipBatch,
    ) -> tuple[str, ...]:
        existing_ids = self.persistence.result_ids_for_stage(batch.workspace_id, operation_id, stage_id)
        now_utc = self.utc_now().astimezone(timezone.utc)

        expected_entries: list[
            tuple[ResearchResultContract, tuple[ResearchResultDependency, ...], ResearchResultProvenance]
        ] = []
        for idx, (candidate, assessment) in enumerate(zip(batch.candidates, validated.assessments, strict=True)):
            payload = _relationship_result_payload(
                batch, candidate, assessment, relationship_alias=batch.relationship_aliases[idx]
            )
            contract = ResearchResultContract.build(
                workspace_id=batch.workspace_id,
                operation_id=operation_id,
                stage_id=stage_id,
                manifest_id=batch.manifest.manifest_id,
                transport_outcome="succeeded",
                application_validation="valid",
                semantic_verification=_semantic_status_for_assessment(assessment),
                result=payload,
                created_at_utc=now_utc,
            )
            provenance = ResearchResultProvenance.build(
                workspace_id=batch.workspace_id,
                result_id=contract.result_id,
                operation_id=operation_id,
                stage_id=stage_id,
                kind="inference_attempt",
                attempt_id=attempt_id,
            )
            deps = _relationship_dependencies(batch, contract.result_id, idx)
            expected_entries.append((contract, deps, provenance))

        if existing_ids:
            if len(existing_ids) != len(batch.candidates):
                raise ValueError("persisted relationship stage contains an incomplete set of assessment results")
            verified_by_cid: dict[str, SavedRelationshipAssessment] = {}
            for existing_id in existing_ids:
                verified = _verify_saved_assessment_against_batch(
                    self.persistence,
                    batch.workspace_id,
                    operation_id,
                    stage_id,
                    batch,
                    attempt_id,
                    validated,
                    existing_id,
                )
                if verified.candidate.candidate_id in verified_by_cid:
                    raise ValueError("persisted relationship stage contains duplicate candidate assessments")
                verified_by_cid[verified.candidate.candidate_id] = verified
            if set(verified_by_cid) != {candidate.candidate_id for candidate in batch.candidates}:
                raise ValueError("persisted relationship stage results disagree with batch candidates")
            return tuple(verified_by_cid[candidate.candidate_id].result_id for candidate in batch.candidates)

        self.persistence.save_result_bundles(tuple(expected_entries))
        return tuple(entry[0].result_id for entry in expected_entries)

    def _persist_invalid_diagnostic(
        self,
        batch: PreparedRelationshipBatch,
        operation_id: str,
        stage_id: str,
        attempt_id: str,
        error: str,
    ) -> str:
        diagnostic = _relationship_diagnostic_payload(batch, error)
        existing_ids = self.persistence.result_ids_for_stage(batch.workspace_id, operation_id, stage_id)
        for existing_id in existing_ids:
            prior, provenance = self.persistence.load_result(batch.workspace_id, existing_id)
            if provenance.attempt_id != attempt_id:
                continue
            if (
                prior.application_validation != "invalid"
                or prior.semantic_verification != "unverified"
                or not isinstance(prior.result, dict)
                or prior.result.get("batch_identity") != batch.batch_identity
            ):
                raise ValueError("persisted invalid diagnostic conflicts with relationship validation failure")
            return prior.result_id

        contract = ResearchResultContract.build(
            workspace_id=batch.workspace_id,
            operation_id=operation_id,
            stage_id=stage_id,
            manifest_id=batch.manifest.manifest_id,
            transport_outcome="succeeded",
            application_validation="invalid",
            semantic_verification="unverified",
            result=diagnostic,
            created_at_utc=self.utc_now().astimezone(timezone.utc),
        )
        provenance = ResearchResultProvenance.build(
            workspace_id=batch.workspace_id,
            result_id=contract.result_id,
            operation_id=operation_id,
            stage_id=stage_id,
            kind="inference_attempt",
            attempt_id=attempt_id,
        )
        deps = _diagnostic_dependencies(batch, contract.result_id)
        self.persistence.save_result_bundle(contract, deps, provenance=provenance)
        return contract.result_id

    def _failed_batch_result(
        self,
        batch: PreparedRelationshipBatch,
        stage_id: str,
        operation_id: str,
        reason: str,
    ) -> RelationshipBatchExecutionResult:
        try:
            state = self.scheduler.operation_state(operation_id)
            attempts = [
                item for item in self.scheduler.attempts_for_operation(operation_id) if item.stage == stage_id
            ]
        except Exception:
            state, attempts = None, []
        terminal_reason: Literal["cancelled", "revoked", "expired"] | None = (
            state.state if state is not None and state.state in {"cancelled", "revoked", "expired"} else None
        )
        if state is not None and (state.remote_outcome_unknown or state.state == "outcome_unknown"):
            status: RelationshipBatchExecutionStatus = "outcome_unknown"
        elif attempts and attempts[-1].outcome == "rate_limited":
            status = "rate_limited"
        elif terminal_reason is not None:
            status = "cancelled"
        else:
            status = "execution_failed"
        return RelationshipBatchExecutionResult(
            batch_index=batch.batch_index,
            stage_id=stage_id,
            batch_identity=batch.batch_identity,
            manifest_id=batch.manifest.manifest_id,
            status=status,
            terminal_reason=terminal_reason,
            attempt_id=attempts[-1].attempt_identity if attempts else None,
            reason=reason,
        )

    def _unauthorized_cancelled_result(
        self,
        plan: RelationshipPlan,
        reason: str,
        *,
        terminal_reason: Literal["cancelled", "revoked", "expired"] = "cancelled",
    ) -> RelationshipWorkflowResult:
        batch_results = tuple(
            RelationshipBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=relationship_stage_id(batch.batch_index),
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="cancelled",
                terminal_reason=terminal_reason,
                reason=reason,
            )
            for batch in plan.batches
        )
        return self._build_workflow_result(
            plan=plan,
            operation_id=None,
            execution_source="new_authorization",
            batch_results=batch_results,
            terminal_reason=terminal_reason,
            reason=reason,
        )

    def _build_workflow_result(
        self,
        *,
        plan: RelationshipPlan,
        operation_id: str | None,
        execution_source: Literal["new_authorization", "durable_recovery", "durable_continuation"],
        batch_results: tuple[RelationshipBatchExecutionResult, ...],
        terminal_reason: Literal["cancelled", "revoked", "expired"] | None,
        reason: str | None = None,
    ) -> RelationshipWorkflowResult:
        descriptor = self._build_continuation_descriptor(plan, plan.batches)
        return self._compose_result_from_batches(
            descriptor=descriptor,
            plan_outcomes=tuple(
                {
                    "request": outcome.request,
                    "candidate": outcome.candidate,
                    "candidate_id": outcome.candidate_id,
                    "status": outcome.status,
                    "batch_index": outcome.batch_index,
                    "batch_identity": outcome.batch_identity,
                    "relationship_alias": outcome.relationship_alias,
                    "required_tokens": outcome.required_tokens,
                    "reason": outcome.reason,
                }
                for outcome in plan.outcomes
            ),
            operation_id=operation_id,
            execution_source=execution_source,
            batch_results=batch_results,
            terminal_reason=terminal_reason,
            reason=reason,
        )

    def _compose_result_from_batches(
        self,
        *,
        descriptor: RelationshipContinuationDescriptor,
        plan_outcomes: tuple[dict[str, Any], ...],
        operation_id: str | None,
        execution_source: Literal["new_authorization", "durable_recovery", "durable_continuation"],
        batch_results: tuple[RelationshipBatchExecutionResult, ...],
        terminal_reason: Literal["cancelled", "revoked", "expired"] | None,
        reason: str | None = None,
    ) -> RelationshipWorkflowResult:
        batch_by_index = {item.batch_index: item for item in batch_results}
        assessment_by_key: dict[tuple[int, str], tuple[ValidatedRelationshipAssessment, str]] = {}
        for bres in batch_results:
            if bres.status == "completed":
                for assessment, rid in zip(bres.assessments, bres.result_ids, strict=True):
                    assessment_by_key[(bres.batch_index, assessment.candidate.candidate_id)] = (assessment, rid)

        candidate_results: list[RelationshipCandidateResult] = []
        for outcome in plan_outcomes:
            candidate = outcome["candidate"]
            cid = candidate.candidate_id if candidate is not None else outcome["candidate_id"]
            req = outcome["request"]
            if outcome["status"] != "prepared":
                candidate_results.append(
                    RelationshipCandidateResult(
                        request=req,
                        candidate=candidate,
                        candidate_id=cid,
                        status=outcome["status"],
                        semantic_status="unverified",
                        reason=outcome["reason"],
                    )
                )
                continue
            b_idx = outcome["batch_index"]
            alias = outcome["relationship_alias"]
            bres = batch_by_index[b_idx]
            if bres.status == "completed":
                assessment, rid = assessment_by_key[(b_idx, cid)]
                candidate_results.append(
                    RelationshipCandidateResult(
                        request=req,
                        candidate=candidate,
                        candidate_id=cid,
                        status=_candidate_status_for_assessment(assessment),
                        semantic_status=_semantic_status_for_assessment(assessment),
                        verdict=assessment.verdict,
                        withheld=assessment.withheld,
                        withholding_reason=assessment.withholding_reason,
                        eligible_supported=assessment.eligible_supported,
                        assessment=assessment,
                        result_id=rid,
                        batch_index=b_idx,
                        batch_identity=bres.batch_identity,
                        relationship_alias=alias,
                        attempt_id=bres.attempt_id,
                    )
                )
            else:
                candidate_results.append(
                    RelationshipCandidateResult(
                        request=req,
                        candidate=candidate,
                        candidate_id=cid,
                        status=bres.status,
                        semantic_status="unverified",
                        batch_index=b_idx,
                        batch_identity=bres.batch_identity,
                        relationship_alias=alias,
                        attempt_id=bres.attempt_id,
                        diagnostic_result_id=bres.diagnostic_result_id,
                        reason=bres.reason,
                    )
                )

        batch_statuses = [item.status for item in batch_results]
        has_completed = any(s == "completed" for s in batch_statuses)
        all_completed = bool(batch_statuses) and all(s == "completed" for s in batch_statuses)
        if all_completed and descriptor.plan_status == "prepared":
            overall_status: RelationshipWorkflowStatus = "completed"
        elif has_completed:
            overall_status = "partial"
        elif "outcome_unknown" in batch_statuses:
            overall_status = "outcome_unknown"
        elif "awaiting_persistence" in batch_statuses:
            overall_status = "awaiting_persistence"
        elif "invalid_response" in batch_statuses:
            overall_status = "invalid_response"
        elif "rate_limited" in batch_statuses:
            overall_status = "rate_limited"
        elif "execution_failed" in batch_statuses:
            overall_status = "execution_failed"
        elif "cancelled" in batch_statuses:
            overall_status = "cancelled"
        elif "not_attempted" in batch_statuses:
            overall_status = "not_attempted"
        else:
            overall_status = "execution_failed"

        return RelationshipWorkflowResult(
            status=overall_status,
            workspace_id=descriptor.workspace_id,
            paper_ids=descriptor.paper_ids,
            plan_identity=descriptor.plan_identity,
            operation_id=operation_id,
            execution_source=execution_source,
            terminal_reason=terminal_reason,
            batch_results=batch_results,
            candidate_results=tuple(candidate_results),
            total_reserved_tokens=descriptor.total_reserved_tokens if operation_id is not None else 0,
            total_requests_authorized=descriptor.total_requests if operation_id is not None else 0,
            reason=reason or next((item.reason for item in batch_results if item.reason), None),
        )

    def open_saved_assessment(self, workspace_id: str, result_id: str) -> SavedRelationshipAssessment:
        """Authoritatively reopen and revalidate one persisted relationship assessment."""
        return open_saved_relationship_assessment(self.persistence, workspace_id, result_id)

    def open_supported_assessment(self, workspace_id: str, result_id: str) -> SavedRelationshipAssessment:
        """Authoritatively reopen a persisted relationship assessment and require eligible supported status."""
        return open_supported_relationship_assessment(self.persistence, workspace_id, result_id)

    def open_saved_batch(self, workspace_id: str, operation_id: str, stage_id: str) -> SavedRelationshipBatch:
        """Authoritatively reopen and revalidate one persisted relationship batch stage."""
        return open_saved_relationship_batch(self.persistence, workspace_id, operation_id, stage_id)
