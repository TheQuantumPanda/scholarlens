"""Authorized claim verification execution, persistence, and recovery."""
from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

from pydantic import Field, model_validator

from scholarlens.core.accounting import accounting_identity, account_payload
from scholarlens.core.claim_verification import (
    VERIFICATION_PROMPT_VERSION,
    VERIFICATION_SCHEMA_VERSION,
    VERIFICATION_SUPPLEMENTARY_PROMPT_VERSION,
    CandidatePlanningStatus,
    ClaimEvidencePermission,
    PreparedVerificationBatch,
    ValidatedVerificationDecision,
    VerificationBatchPlan,
    VerificationCandidate,
    VerificationParentRef,
    VerificationSupplementaryOutcome,
    has_trusted_supplementary_preparation,
    _record_trusted_supplementary_preparation,
    _assemble_verified_candidates,
    _build_verification_prompt,
    _configuration_identity,
    _digest,
    _reopen_parent,
    _reopen_parents_once,
    _validate_registration,
    _workflow_identity,
    derive_supplementary_query,
    validate_verification_response,
    verification_response_schema,
)
from scholarlens.core.evidence import StrictRecord
from scholarlens.core.inference import (
    PreparedInferenceRequest,
    PromptText,
    ResearchInferenceResponse,
    serialize_manifest_request,
)
from scholarlens.core.research_evidence import CapacityLimits, PreparedEvidenceManifest, ResearchScope
from scholarlens.core.research_scheduler import (
    ConsentConfirmation,
    OperationAuthorization,
    ResearchAttempt,
    ResearchInferenceScheduler,
    StagePermission,
    manifest_permissions,
    validate_authoritative_manifest,
)
from scholarlens.storage.repository import LocalRepository
from scholarlens.storage.research import (
    ResearchPersistence,
    ResearchResultContract,
    ResearchResultDependency,
    ResearchResultProvenance,
)

VERIFICATION_WORKFLOW_EXECUTION_VERSION = "claim-verification-execution-v1"
VERIFICATION_RESULT_CONTRACT_VERSION = "claim-verification-verdict-v1"
VERIFICATION_SUPPLEMENTARY_RESULT_CONTRACT_VERSION = "claim-verification-verdict-v2"
VERIFICATION_PERSISTENCE_FORMAT_VERSION = "claim-verification-persistence-v1"
VERIFICATION_DIAGNOSTIC_CONTRACT_VERSION = "claim-verification-diagnostic-v1"
VERIFICATION_STAGE_PREFIX = "verification_batch_"


def _require_persistence_format(value: Any, artifact: str) -> None:
    if not isinstance(value, dict) or value.get("persistence_format_version") != VERIFICATION_PERSISTENCE_FORMAT_VERSION:
        raise ValueError(
            f"unsupported verification persistence format for {artifact}; incompatible intermediate "
            "verification artifacts cannot be reopened or used as supported premises"
        )

_VERDICT_TO_SEMANTIC: dict[
    Literal["supported", "unsupported", "insufficient_evidence"],
    Literal["supported", "unsupported", "insufficient"],
] = {
    "supported": "supported",
    "unsupported": "unsupported",
    "insufficient_evidence": "insufficient",
}

VerificationBatchExecutionStatus = Literal[
    "completed",
    "awaiting_persistence",
    "invalid_response",
    "not_attempted",
    "cancelled",
    "rate_limited",
    "execution_failed",
    "outcome_unknown",
]

VerificationCandidateStatus = Literal[
    "supported",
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
    "representation_limited",
    "incompatible_table_policies",
    "preparation_failed",
]

VerificationWorkflowStatus = Literal[
    "completed",
    "partial",
    "no_candidates",
    "preparation_failed",
    "awaiting_persistence",
    "invalid_response",
    "not_attempted",
    "cancelled",
    "rate_limited",
    "outcome_unknown",
    "execution_failed",
]


def verification_stage_id(batch_index: int) -> str:
    """Return the canonical scheduler stage identifier for one verification batch."""
    if batch_index < 0:
        raise ValueError("verification batch index must be non-negative")
    return f"{VERIFICATION_STAGE_PREFIX}{batch_index}"


class VerificationConsentGrant(StrictRecord):
    """Exact consent receipt binding one verification batch plan and its scheduler authorization."""

    plan_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    authorization_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    receipt_id: str = Field(min_length=16)
    reserved_tokens: int = Field(ge=1)
    total_requests: int = Field(ge=1)


class VerificationConsentBoundary(Protocol):
    """Trusted confirmation boundary paired with the inference scheduler."""

    async def confirm_exact_verification(
        self,
        plan: VerificationBatchPlan,
        authorization: OperationAuthorization,
    ) -> VerificationConsentGrant | None: ...

    async def obtain_consent(
        self,
        authorization: OperationAuthorization,
    ) -> ConsentConfirmation | None: ...


class VerificationContinuationCandidateRef(StrictRecord):
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    parent_result_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow: Literal["structured_analysis", "grounded_qa"]
    finding_location: str = Field(min_length=1)
    claim_alias: str = Field(min_length=1)


class VerificationContinuationBatchRef(StrictRecord):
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
    candidate_refs: tuple[VerificationContinuationCandidateRef, ...] = Field(min_length=1, max_length=15)


class VerificationContinuationOutcomeRef(StrictRecord):
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    parent_result_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow: Literal["structured_analysis", "grounded_qa"]
    finding_location: str = Field(min_length=1)
    status: CandidatePlanningStatus
    batch_index: int | None = Field(default=None, ge=0)
    batch_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    claim_alias: str | None = Field(default=None, min_length=1)
    required_tokens: int | None = Field(default=None, ge=1)
    reasons: tuple[str, ...] = ()


class VerificationContinuationDescriptor(StrictRecord):
    """Compact durable continuation metadata bound inside authorization.purpose without image payloads."""

    contract_version: Literal[
        "claim-verification-continuation-v1", "claim-verification-continuation-v2"
    ] = "claim-verification-continuation-v1"
    persistence_format_version: str = Field(min_length=1)
    workflow_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    plan_status: Literal["prepared", "partial"]
    workspace_id: str = Field(min_length=1)
    paper_ids: tuple[str, ...] = Field(min_length=1, max_length=5)
    parent_results: tuple[VerificationParentRef, ...] = Field(min_length=1)
    empty_parent_results: tuple[VerificationParentRef, ...] = ()
    aggregate_token_budget: int = Field(ge=1)
    total_reserved_tokens: int = Field(ge=1)
    max_requests: int | None = Field(default=None, ge=1)
    total_requests: int = Field(ge=1)
    configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    batches: tuple[VerificationContinuationBatchRef, ...] = Field(min_length=1)
    candidate_plan_outcomes: tuple[VerificationContinuationOutcomeRef, ...] = Field(min_length=1)
    supplementary_outcome: VerificationSupplementaryOutcome | None = None


class VerificationCandidateResult(StrictRecord):
    candidate: VerificationCandidate | None = None
    candidate_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    parent_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    finding_location: str | None = None
    status: VerificationCandidateStatus
    semantic_status: Literal["supported", "unsupported", "insufficient", "unverified"] = "unverified"
    decision: ValidatedVerificationDecision | None = None
    result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    batch_index: int | None = Field(default=None, ge=0)
    batch_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    claim_alias: str | None = None
    attempt_id: str | None = None
    diagnostic_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def sync_candidate_identity(self):
        if self.candidate is not None:
            if self.candidate_id is None:
                object.__setattr__(self, "candidate_id", self.candidate.candidate_id)
            elif self.candidate_id != self.candidate.candidate_id:
                raise ValueError("candidate result identity disagrees with candidate")
            if self.parent_result_id is None:
                object.__setattr__(self, "parent_result_id", self.candidate.parent_result_id)
            elif self.parent_result_id != self.candidate.parent_result_id:
                raise ValueError("candidate result parent identity disagrees with candidate")
            if self.finding_location is None:
                object.__setattr__(self, "finding_location", self.candidate.finding_location)
            elif self.finding_location != self.candidate.finding_location:
                raise ValueError("candidate result finding location disagrees with candidate")
        elif self.candidate_id is None or self.parent_result_id is None or self.finding_location is None:
            raise ValueError("candidate result requires candidate or explicit candidate reference")
        return self


class VerificationBatchExecutionResult(StrictRecord):
    batch_index: int = Field(ge=0)
    stage_id: str = Field(min_length=1)
    batch_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: VerificationBatchExecutionStatus
    terminal_reason: Literal["cancelled", "revoked", "expired"] | None = None
    attempt_id: str | None = None
    result_ids: tuple[str, ...] = ()
    diagnostic_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    decisions: tuple[ValidatedVerificationDecision, ...] = ()
    reason: str | None = None


class VerificationWorkflowResult(StrictRecord):
    status: VerificationWorkflowStatus
    workspace_id: str = Field(min_length=1)
    paper_ids: tuple[str, ...] = Field(min_length=1, max_length=5)
    plan_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    operation_id: str | None = None
    execution_source: Literal["new_authorization", "durable_recovery", "durable_continuation"] | None = None
    terminal_reason: Literal["cancelled", "revoked", "expired"] | None = None
    batch_results: tuple[VerificationBatchExecutionResult, ...] = ()
    candidate_results: tuple[VerificationCandidateResult, ...] = ()
    total_reserved_tokens: int = Field(default=0, ge=0)
    total_requests_authorized: int = Field(default=0, ge=0)
    supplementary_outcome: VerificationSupplementaryOutcome | None = None
    reason: str | None = None


class SavedVerificationClaim(StrictRecord):
    """Authoritatively reopened and revalidated claim verification verdict."""

    result_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    workspace_id: str = Field(min_length=1)
    operation_id: str
    stage_id: str
    manifest_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    attempt_id: str
    batch_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate: VerificationCandidate
    decision: ValidatedVerificationDecision
    semantic_verification: Literal["supported", "unsupported", "insufficient"]


class SavedVerificationBatch(StrictRecord):
    """Authoritatively reopened and revalidated verification batch."""

    workspace_id: str = Field(min_length=1)
    operation_id: str
    stage_id: str
    batch: PreparedVerificationBatch
    attempt_id: str
    claims: tuple[SavedVerificationClaim, ...]


class SavedSupportedPremiseContext(StrictRecord):
    """One supported verdict and its exact revalidated claim-verification batch context."""

    claim: SavedVerificationClaim
    batch: PreparedVerificationBatch
    permission: ClaimEvidencePermission

    @model_validator(mode="after")
    def exact_membership(self):
        if (self.claim.decision.verdict != "supported" or self.claim.semantic_verification != "supported" or
                self.permission.candidate_id != self.claim.candidate.candidate_id or
                self.batch.batch_identity != self.claim.batch_identity or
                self.permission.parent_result_id != self.claim.candidate.parent_result_id):
            raise ValueError("supported premise context does not match exact verified claim")
        return self


@dataclass(frozen=True)
class _ReconstructedStage:
    batch: PreparedVerificationBatch
    stage_id: str
    request: PreparedInferenceRequest
    payload: Any
    accounting: Any


@dataclass(frozen=True)
class _LoadedVerificationContinuation:
    descriptor: VerificationContinuationDescriptor
    candidates: tuple[VerificationCandidate, ...]
    stages: tuple[_ReconstructedStage, ...]


_ReopenedParentEntry = tuple[PreparedEvidenceManifest, tuple[str, ...], tuple[VerificationCandidate, ...]]


def _verification_result_payload(
    batch: PreparedVerificationBatch,
    candidate: VerificationCandidate,
    decision: ValidatedVerificationDecision,
    *,
    claim_alias: str,
) -> dict[str, Any]:
    contract_version = (
        VERIFICATION_SUPPLEMENTARY_RESULT_CONTRACT_VERSION
        if decision.evidence_basis == "expanded_with_supplementary"
        else VERIFICATION_RESULT_CONTRACT_VERSION
    )
    return {
        "contract_version": contract_version,
        "persistence_format_version": VERIFICATION_PERSISTENCE_FORMAT_VERSION,
        "execution_workflow_version": VERIFICATION_WORKFLOW_EXECUTION_VERSION,
        "workflow_identity": batch.workflow_identity,
        "batch_identity": batch.batch_identity,
        "batch_index": batch.batch_index,
        "claim_alias": claim_alias,
        "candidate_id": candidate.candidate_id,
        "parent_result_id": candidate.parent_result_id,
        "parent_workflow": candidate.workflow,
        "finding_location": candidate.finding_location,
        "paper_id": candidate.paper_id,
        "verdict": decision.verdict,
        "evidence_basis": decision.evidence_basis,
        "original_citation_sufficiency": decision.original_citation_sufficiency,
        "decision": decision.model_dump(mode="python"),
        "request_identity": batch.request.request_identity,
        "payload_identity": batch.payload.payload_identity,
        "accounting_identity": accounting_identity(batch.accounting),
        "configuration_identity": batch.configuration_identity,
        "client_configuration_identity": batch.client_configuration_identity,
        "capability_profile_identity": batch.capability_profile_identity,
        "accounting_policy_identity": batch.accounting_policy_identity,
        "prompt_identity": batch.prompt_identity,
        "schema_identity": batch.schema_identity,
    }


def _validate_supplementary_historical_binding(
    candidates: tuple[VerificationCandidate, ...],
    reopened: dict[tuple[str, str], _ReopenedParentEntry],
    scope: ResearchScope,
    supplementary: VerificationSupplementaryOutcome,
    *,
    batch_index: int,
) -> VerificationSupplementaryOutcome:
    """Validate persisted supplementary provenance against exact historical parent snapshots without rerunning retrieval."""
    supp = VerificationSupplementaryOutcome.model_validate(supplementary.model_dump(mode="python"))
    if (
        not supp.applied
        or supp.status != "prepared"
        or supp.applied_batch_index != batch_index
        or not supp.supplementary_bindings
    ):
        raise ValueError("applied batch supplementary provenance must be prepared with selected bindings")
    if supp.workspace_id != scope.workspace_id or supp.paper_id not in scope.paper_ids:
        raise ValueError("supplementary provenance belongs outside selected verification scope")
    target = next((c for c in candidates if c.candidate_id == supp.target_candidate_id), None)
    if (
        target is None
        or target.workspace_id != supp.workspace_id
        or target.paper_id != supp.paper_id
        or target.parent_result_id != supp.parent_result_id
        or target.parent_manifest_id != supp.parent_manifest_id
        or target.workflow != supp.workflow
        or target.finding_location != supp.finding_location
    ):
        raise ValueError("supplementary provenance target disagrees with batch candidate")
    if supp.query_text != derive_supplementary_query(target):
        raise ValueError("supplementary provenance query disagrees with derived candidate query")
    parent_entry = reopened.get((target.parent_result_id, target.workflow))
    if parent_entry is None:
        raise ValueError("supplementary target parent manifest is unavailable")
    parent_manifest = parent_entry[0]
    if parent_manifest.manifest_id != supp.parent_manifest_id:
        raise ValueError("supplementary provenance parent manifest identity disagrees with reopened parent")
    parent_bindings = {item.candidate.evidence_id: item.candidate for item in parent_manifest.candidate_bindings}
    for ref in target.cited_evidence:
        binding = parent_bindings.get(ref.evidence_id)
        if binding is None:
            raise ValueError("supplementary target original citation is absent from parent manifest")
        if (
            binding.paper_id,
            binding.document_id,
            binding.snapshot_id,
            binding.pdf_sha256,
            binding.extraction_revision,
            binding.pipeline_version,
            binding.schema_version,
        ) != (
            supp.index_binding.paper_id,
            supp.index_binding.document_id,
            supp.index_binding.snapshot_id,
            supp.index_binding.pdf_sha256,
            supp.index_binding.extraction_revision,
            supp.index_binding.pipeline_version,
            supp.index_binding.schema_version,
        ):
            raise ValueError("supplementary provenance snapshot disagrees with historical parent snapshot")
    return supp


def _verification_diagnostic_payload(batch: PreparedVerificationBatch, error: str) -> dict[str, Any]:
    return {
        "contract_version": VERIFICATION_DIAGNOSTIC_CONTRACT_VERSION,
        "execution_workflow_version": VERIFICATION_WORKFLOW_EXECUTION_VERSION,
        "diagnostic": "invalid_verification_response",
        "batch_identity": batch.batch_identity,
        "batch_index": batch.batch_index,
        "claim_aliases": batch.claim_aliases,
        "candidate_ids": tuple(candidate.candidate_id for candidate in batch.candidates),
        "request_identity": batch.request.request_identity,
        "payload_identity": batch.payload.payload_identity,
        "accounting_identity": accounting_identity(batch.accounting),
        "error": error,
    }


def _claim_dependencies(
    batch: PreparedVerificationBatch,
    result_id: str,
    claim_index: int,
) -> tuple[ResearchResultDependency, ...]:
    candidate = batch.candidates[claim_index]
    perm = batch.claim_permissions[claim_index]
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
        ),
        ResearchResultDependency.build(
            workspace_id=batch.workspace_id,
            result_id=result_id,
            dependency_number=1,
            dependency_kind="result",
            dependency_role="candidate_input",
            target_result_id=candidate.parent_result_id,
        ),
    ]
    for number, evidence_id in enumerate(sorted(perm.permitted_evidence_ids), start=2):
        snapshot_id = snapshot_by_evidence.get(evidence_id)
        if snapshot_id is None:
            raise ValueError("claim permitted evidence is missing canonical snapshot binding")
        dependencies.append(
            ResearchResultDependency.build(
                workspace_id=batch.workspace_id,
                result_id=result_id,
                dependency_number=number,
                dependency_kind="evidence",
                snapshot_id=snapshot_id,
                evidence_id=evidence_id,
            )
        )
    return tuple(dependencies)


def _diagnostic_dependencies(
    batch: PreparedVerificationBatch,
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
    for parent_id in dict.fromkeys(candidate.parent_result_id for candidate in batch.candidates):
        dependencies.append(
            ResearchResultDependency.build(
                workspace_id=batch.workspace_id,
                result_id=result_id,
                dependency_number=next_number,
                dependency_kind="result",
                dependency_role="candidate_input",
                target_result_id=parent_id,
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


def _reconstruct_batch_from_persisted_stage(
    persistence: ResearchPersistence,
    scope: ResearchScope,
    batch_ref: VerificationContinuationBatchRef,
    candidates: tuple[VerificationCandidate, ...],
    parent_refs: tuple[VerificationParentRef, ...],
    reopened: dict[tuple[str, str], tuple[PreparedEvidenceManifest, tuple[str, ...], tuple[VerificationCandidate, ...]]],
    *,
    operation_id: str,
    supplementary: VerificationSupplementaryOutcome | None = None,
) -> _ReconstructedStage:
    stage_id = verification_stage_id(batch_ref.batch_index)
    if batch_ref.stage_id != stage_id:
        raise ValueError("continuation batch stage identifier disagrees with batch index")
    manifest = validate_authoritative_manifest(
        persistence.repository,
        persistence.load_prepared_manifest(scope.workspace_id, operation_id, stage_id),
    )
    if manifest.manifest_id != batch_ref.manifest_id:
        raise ValueError("persisted stage manifest differs from continuation descriptor")
    request, payload, accounting = persistence.load_prepared_request(
        scope.workspace_id, operation_id, stage_id, manifest
    )
    stage_contract, _stage_state = persistence.load_stage(scope.workspace_id, operation_id, stage_id)
    permission = stage_contract.stage_permission

    assembly = _assemble_verified_candidates(
        persistence,
        scope,
        candidates,
        parent_refs,
        (),
        reopened,
        limits=manifest.capacity_limits,
        requirements=manifest.assembly_requirements,
        supplementary=supplementary,
    )
    if assembly.status != "prepared" or assembly.manifest != manifest:
        raise ValueError("reconstructed multimodal evidence assembly differs from persisted stage manifest")

    claim_aliases = tuple(ref.claim_alias for ref in batch_ref.candidate_refs)
    expected_aliases = tuple(f"C{i}" for i in range(1, len(candidates) + 1))
    if claim_aliases != expected_aliases:
        raise ValueError("continuation claim aliases do not match candidate order")
    supplementary_enabled = assembly.supplementary_policy == "bounded_one_pass_v1"
    prompt = _build_verification_prompt(
        candidates,
        claim_aliases,
        assembly.claim_permissions,
        supplementary_enabled=supplementary_enabled,
    )
    schema = verification_response_schema(claim_aliases)
    prompt_version = VERIFICATION_SUPPLEMENTARY_PROMPT_VERSION if supplementary_enabled else VERIFICATION_PROMPT_VERSION
    prompt_identity = _digest({"version": prompt_version, "prompt": prompt})
    schema_identity = _digest(schema)
    selected = tuple(item.alias for item in manifest.aliases)
    expected_request = serialize_manifest_request(
        manifest,
        selected_aliases=selected,
        prompt=prompt,
        settings=request.settings,
        response_schema=schema,
    )
    config_identity = _configuration_identity(
        client_configuration_identity=stage_contract.configuration_identity,
        capability_profile_identity=stage_contract.capability_profile_identity,
        accounting_policy_identity=stage_contract.accounting_policy_identity,
        settings=request.settings,
    )
    if (
        request != expected_request
        or request.request_identity != batch_ref.request_identity
        or payload.payload_identity != batch_ref.payload_identity
        or accounting_identity(accounting) != batch_ref.accounting_identity
        or accounting.capacity_exceeded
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
            permission.stage,
            permission.provider_id,
            permission.model_configuration_identity,
            permission.capability_profile_identity,
            permission.accounting_policy_identity,
            permission.initial_request_identity,
            permission.initial_payload_identity,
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
        raise ValueError("persisted stage contracts disagree with reconstructed verification batch")

    batch = PreparedVerificationBatch.build(
        batch_index=batch_ref.batch_index,
        workspace_id=scope.workspace_id,
        paper_ids=scope.paper_ids,
        candidates=candidates,
        claim_aliases=claim_aliases,
        assembly=assembly,
        manifest=manifest,
        claim_permissions=assembly.claim_permissions,
        request=request,
        payload=payload,
        accounting=accounting,
        workflow_identity=_workflow_identity(),
        prompt_identity=prompt_identity,
        schema_identity=schema_identity,
        configuration_identity=config_identity,
        client_configuration_identity=stage_contract.configuration_identity,
        capability_profile_identity=stage_contract.capability_profile_identity,
        accounting_policy_identity=stage_contract.accounting_policy_identity,
        provider_id=batch_ref.provider_id,
        model_id=batch_ref.model_id,
    )
    if batch.batch_identity != batch_ref.batch_identity:
        raise ValueError("reconstructed verification batch identity disagrees with continuation descriptor")
    return _ReconstructedStage(
        batch=batch,
        stage_id=stage_id,
        request=request,
        payload=payload,
        accounting=accounting,
    )


def _load_operation_descriptor(
    persistence: ResearchPersistence,
    workspace_id: str,
    operation_id: str,
):
    operation = persistence.load_operation_contract(workspace_id, operation_id)
    authorization = persistence.load_authorization(workspace_id, operation.authorization_id)
    purpose_parts = authorization.purpose.split(":", maxsplit=2)
    if len(purpose_parts) != 3 or purpose_parts[:2] != ["claim_verification", "v1"]:
        raise ValueError("durable verification authorization has no supported continuation descriptor")
    token = purpose_parts[2]
    try:
        descriptor_json = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)).decode("utf-8")
        descriptor_data = json.loads(descriptor_json)
        _require_persistence_format(descriptor_data, "continuation descriptor")
        descriptor = VerificationContinuationDescriptor.model_validate_json(descriptor_json)
    except Exception as exc:
        if isinstance(exc, ValueError) and "unsupported verification persistence format" in str(exc):
            raise
        raise ValueError("durable verification continuation descriptor is invalid") from exc

    if (
        descriptor.workspace_id != workspace_id
        or operation.workspace_id != workspace_id
        or authorization.workspace_id != workspace_id
        or authorization.paper_ids != descriptor.paper_ids
        or descriptor.workflow_identity != _workflow_identity()
        or descriptor.total_requests != len(descriptor.batches)
        or len(authorization.stages) != len(descriptor.batches)
        or authorization.max_request_attempts != len(descriptor.batches)
        or authorization.max_reserved_tokens != descriptor.total_reserved_tokens
        or descriptor.total_reserved_tokens > descriptor.aggregate_token_budget
        or (descriptor.max_requests is not None and descriptor.total_requests > descriptor.max_requests)
    ):
        raise ValueError("durable verification authorization and continuation descriptor disagree")

    empty_keys = {(item.result_id, item.workflow) for item in descriptor.empty_parent_results}
    parent_keys = [(item.result_id, item.workflow) for item in descriptor.parent_results]
    if len(set(parent_keys)) != len(parent_keys) or not empty_keys.issubset(set(parent_keys)):
        raise ValueError("continuation descriptor parent references are invalid")
    parent_key_set = set(parent_keys)

    expected_assignments: dict[tuple[int, str], VerificationContinuationCandidateRef] = {}
    for idx, (batch_ref, permission) in enumerate(zip(descriptor.batches, authorization.stages, strict=True)):
        if batch_ref.batch_index != idx or batch_ref.stage_id != verification_stage_id(idx):
            raise ValueError("continuation batch index or stage identifier is out of order")
        if (
            permission.stage != batch_ref.stage_id
            or permission.provider_id != batch_ref.provider_id
            or permission.model_configuration_identity != batch_ref.client_configuration_identity
            or permission.capability_profile_identity != batch_ref.capability_profile_identity
            or permission.accounting_policy_identity != batch_ref.accounting_policy_identity
            or permission.initial_request_identity != batch_ref.request_identity
            or permission.initial_payload_identity != batch_ref.payload_identity
        ):
            raise ValueError("authorization stage permissions disagree with continuation batch")
        for cref in batch_ref.candidate_refs:
            if (cref.parent_result_id, cref.workflow) not in parent_key_set or (
                cref.parent_result_id,
                cref.workflow,
            ) in empty_keys:
                raise ValueError("continuation batch candidate parent membership is inconsistent")
            expected_assignments[(idx, cref.claim_alias)] = cref

    seen_outcome_ids: set[str] = set()
    seen_assignments: set[tuple[int, str]] = set()
    for ref in descriptor.candidate_plan_outcomes:
        if ref.candidate_id in seen_outcome_ids:
            raise ValueError("duplicate candidate in continuation descriptor")
        seen_outcome_ids.add(ref.candidate_id)
        if (ref.parent_result_id, ref.workflow) not in parent_key_set or (
            ref.parent_result_id,
            ref.workflow,
        ) in empty_keys:
            raise ValueError("continuation outcome parent membership is inconsistent")
        if ref.status == "batched":
            if ref.batch_index is None or ref.claim_alias is None:
                raise ValueError("batched continuation outcome requires batch assignment")
            assignment = (ref.batch_index, ref.claim_alias)
            if assignment in seen_assignments or assignment not in expected_assignments:
                raise ValueError("continuation candidate assignment is duplicated or invalid")
            cref = expected_assignments[assignment]
            if (
                cref.candidate_id,
                cref.parent_result_id,
                cref.workflow,
                cref.finding_location,
            ) != (ref.candidate_id, ref.parent_result_id, ref.workflow, ref.finding_location):
                raise ValueError("continuation candidate assignment disagrees with batch reference")
            seen_assignments.add(assignment)
    if seen_assignments != set(expected_assignments):
        raise ValueError("continuation candidate outcomes do not cover all batched stage claims")

    if descriptor.supplementary_outcome is not None:
        if descriptor.contract_version != "claim-verification-continuation-v2":
            raise ValueError("supplementary continuation descriptor must use contract version v2")
        supp = descriptor.supplementary_outcome
        supp_parent = (supp.parent_result_id, supp.workflow)
        if (
            supp.workspace_id != descriptor.workspace_id
            or supp.paper_id not in descriptor.paper_ids
            or supp_parent not in parent_key_set
            or supp_parent in empty_keys
        ):
            raise ValueError("supplementary outcome scope or parent reference is invalid in continuation descriptor")
        if supp.applied:
            if (
                supp.status != "prepared"
                or supp.applied_batch_index is None
                or not (0 <= supp.applied_batch_index < len(descriptor.batches))
                or not supp.supplementary_bindings
            ):
                raise ValueError("applied supplementary outcome has invalid batch assignment in continuation descriptor")
            target_ids = {
                cref.candidate_id for cref in descriptor.batches[supp.applied_batch_index].candidate_refs
            }
            if supp.target_candidate_id not in target_ids:
                raise ValueError("supplementary target candidate is absent from its assigned continuation batch")
        elif supp.applied_batch_index is not None:
            raise ValueError("unapplied supplementary outcome cannot assign an applied batch index")

    return operation, authorization, descriptor


def _reopen_parent_cached(
    persistence: ResearchPersistence,
    workspace_id: str,
    parent_result_id: str,
    workflow: Literal["structured_analysis", "grounded_qa"],
    reopened_cache: dict[tuple[str, str], _ReopenedParentEntry],
) -> _ReopenedParentEntry:
    key = (parent_result_id, workflow)
    if key not in reopened_cache:
        parent_manifest, parent_papers, parent_candidates = _reopen_parent(
            persistence, workspace_id, parent_result_id, workflow
        )
        if parent_manifest.scope.workspace_id != workspace_id:
            raise ValueError("persisted parent manifest belongs to a different workspace")
        reopened_cache[key] = (parent_manifest, parent_papers, parent_candidates)
    return reopened_cache[key]


def _reconstruct_single_stage(
    persistence: ResearchPersistence,
    workspace_id: str,
    operation_id: str,
    descriptor: VerificationContinuationDescriptor,
    authorization: OperationAuthorization,
    stage_id: str,
    *,
    reopened_cache: dict[tuple[str, str], _ReopenedParentEntry] | None = None,
) -> _ReconstructedStage:
    batch_ref = next((item for item in descriptor.batches if item.stage_id == stage_id), None)
    if batch_ref is None:
        raise ValueError("verification batch stage is absent from durable continuation")
    scope = ResearchScope(workspace_id=descriptor.workspace_id, paper_ids=descriptor.paper_ids)
    cache = reopened_cache if reopened_cache is not None else {}

    seen_stage_parents: set[tuple[str, str]] = set()
    stage_parent_refs: list[VerificationParentRef] = []
    stage_reopened: dict[tuple[str, str], _ReopenedParentEntry] = {}
    batch_candidates: list[VerificationCandidate] = []
    for cref in batch_ref.candidate_refs:
        pkey = (cref.parent_result_id, cref.workflow)
        parent_manifest, parent_papers, parent_candidates = _reopen_parent_cached(
            persistence, workspace_id, cref.parent_result_id, cref.workflow, cache
        )
        stage_reopened[pkey] = (parent_manifest, parent_papers, parent_candidates)
        if pkey not in seen_stage_parents:
            seen_stage_parents.add(pkey)
            stage_parent_refs.append(VerificationParentRef(result_id=cref.parent_result_id, workflow=cref.workflow))
        matched = next((cand for cand in parent_candidates if cand.candidate_id == cref.candidate_id), None)
        if (
            matched is None
            or matched.workspace_id != workspace_id
            or matched.paper_id not in scope.paper_ids
            or matched.paper_id not in parent_papers
            or (matched.parent_result_id, matched.workflow, matched.finding_location)
            != (cref.parent_result_id, cref.workflow, cref.finding_location)
        ):
            raise ValueError("stage candidate does not match authoritative persisted finding within selected scope")
        batch_candidates.append(matched)

    stage_supp: VerificationSupplementaryOutcome | None = None
    if (
        descriptor.supplementary_outcome is not None
        and descriptor.supplementary_outcome.applied
        and descriptor.supplementary_outcome.applied_batch_index == batch_ref.batch_index
    ):
        stage_supp = _validate_supplementary_historical_binding(
            tuple(batch_candidates),
            stage_reopened,
            scope,
            descriptor.supplementary_outcome,
            batch_index=batch_ref.batch_index,
        )

    stage = _reconstruct_batch_from_persisted_stage(
        persistence,
        scope,
        batch_ref,
        tuple(batch_candidates),
        tuple(stage_parent_refs),
        stage_reopened,
        operation_id=operation_id,
        supplementary=stage_supp,
    )
    if stage.batch.configuration_identity != descriptor.configuration_identity:
        raise ValueError("reconstructed batch configuration disagrees with continuation descriptor")
    ev_ids, rep_perms, cap_links = manifest_permissions(stage.batch.manifest, stage.batch.request.selected_aliases)
    if (
        not set(ev_ids).issubset(authorization.permitted_evidence_ids)
        or not set(rep_perms).issubset(authorization.permitted_representations)
        or not set(cap_links).issubset(authorization.permitted_caption_relationships)
        or stage.accounting.total_token_reservation > authorization.max_reserved_tokens
    ):
        raise ValueError("reconstructed stage permissions exceed persisted verification authorization")
    return stage


def _verify_saved_claim_against_batch(
    persistence: ResearchPersistence,
    workspace_id: str,
    operation_id: str,
    stage_id: str,
    batch: PreparedVerificationBatch,
    attempt_id: str,
    decisions: tuple[ValidatedVerificationDecision, ...],
    result_id: str,
) -> SavedVerificationClaim:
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
        or result.semantic_verification not in {"supported", "unsupported", "insufficient"}
        or provenance.workspace_id != workspace_id
        or provenance.result_id != result_id
        or provenance.operation_id != operation_id
        or provenance.stage_id != stage_id
        or provenance.kind != "inference_attempt"
        or provenance.attempt_id != attempt_id
        or not isinstance(result.result, dict)
    ):
        raise ValueError("saved result does not bind this exact verification attempt")
    _require_persistence_format(result.result, "saved verdict")

    stored_candidate_id = result.result.get("candidate_id")
    matched = [
        (idx, candidate, decision)
        for idx, (candidate, decision) in enumerate(zip(batch.candidates, decisions, strict=True))
        if candidate.candidate_id == stored_candidate_id
    ]
    if len(matched) != 1:
        raise ValueError("saved claim verdict candidate is absent from reconstructed batch decisions")
    claim_index, candidate, decision = matched[0]
    expected_semantic = _VERDICT_TO_SEMANTIC[decision.verdict]
    expected_payload = _verification_result_payload(
        batch, candidate, decision, claim_alias=batch.claim_aliases[claim_index]
    )
    try:
        stored_decision = ValidatedVerificationDecision.model_validate(result.result.get("decision"), strict=False)
    except Exception as exc:
        raise ValueError("stored verification decision failed schema validation") from exc
    if (
        result.semantic_verification != expected_semantic
        or stored_decision != decision
        or _digest(expected_payload) != _digest(result.result)
    ):
        raise ValueError("stored claim verdict differs from revalidated provider response")

    expected_deps = _claim_dependencies(batch, result_id, claim_index)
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
        raise ValueError("stored claim verdict dependencies disagree with claim permissions")

    return SavedVerificationClaim(
        result_id=result_id,
        workspace_id=workspace_id,
        operation_id=operation_id,
        stage_id=stage_id,
        manifest_id=result.manifest_id,
        attempt_id=attempt_id,
        batch_identity=batch.batch_identity,
        candidate=candidate,
        decision=decision,
        semantic_verification=expected_semantic,
    )


def _load_stage_decisions(
    persistence: ResearchPersistence,
    workspace_id: str,
    operation_id: str,
    stage: _ReconstructedStage,
    attempt_id: str,
) -> tuple[ValidatedVerificationDecision, ...]:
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
        raise ValueError("saved claim verdict attempt or response binding is invalid")
    return validate_verification_response(response.content, stage.batch)


def open_saved_verification_claim(
    persistence: ResearchPersistence,
    workspace_id: str,
    result_id: str,
) -> SavedVerificationClaim:
    """Reopen a persisted claim verdict against its stage's authoritative response without requiring unrelated batches."""
    persistence.validate_prerequisite_results(workspace_id, (result_id,), eligibility="valid")
    result, provenance = persistence.load_result(workspace_id, result_id)
    if (
        result.workspace_id != workspace_id
        or result.result_id != result_id
        or result.transport_outcome != "succeeded"
        or result.application_validation != "valid"
        or result.semantic_verification not in {"supported", "unsupported", "insufficient"}
        or not result.stage_id.startswith(VERIFICATION_STAGE_PREFIX)
        or provenance.workspace_id != workspace_id
        or provenance.result_id != result_id
        or provenance.operation_id != result.operation_id
        or provenance.stage_id != result.stage_id
        or provenance.kind != "inference_attempt"
        or provenance.attempt_id is None
        or not isinstance(result.result, dict)
    ):
        raise ValueError("saved result is not a valid claim verification verdict")

    _operation, authorization, descriptor = _load_operation_descriptor(persistence, workspace_id, result.operation_id)
    stage = _reconstruct_single_stage(
        persistence, workspace_id, result.operation_id, descriptor, authorization, result.stage_id
    )
    decisions = _load_stage_decisions(persistence, workspace_id, result.operation_id, stage, provenance.attempt_id)
    return _verify_saved_claim_against_batch(
        persistence,
        workspace_id,
        result.operation_id,
        stage.stage_id,
        stage.batch,
        provenance.attempt_id,
        decisions,
        result_id,
    )


def open_supported_verification_premise(
    persistence: ResearchPersistence,
    workspace_id: str,
    result_id: str,
) -> SavedVerificationClaim:
    """Authoritatively reopen a persisted claim verdict and verify it is eligible as a supported premise."""
    claim = open_saved_verification_claim(persistence, workspace_id, result_id)
    if claim.decision.verdict != "supported" or claim.semantic_verification != "supported":
        raise ValueError("persisted verification claim is not a supported premise")
    persistence.validate_prerequisite_results(workspace_id, (result_id,), eligibility="verified_finalization")
    return claim


def open_supported_verification_premise_context(
    persistence: ResearchPersistence,
    workspace_id: str,
    result_id: str,
) -> SavedSupportedPremiseContext:
    """Reopen one supported result and its exact stage, without requiring sibling result rows."""
    claim = open_supported_verification_premise(persistence, workspace_id, result_id)
    _operation, authorization, descriptor = _load_operation_descriptor(
        persistence, workspace_id, claim.operation_id
    )
    stage = _reconstruct_single_stage(
        persistence, workspace_id, claim.operation_id, descriptor, authorization, claim.stage_id
    )
    decisions = _load_stage_decisions(
        persistence, workspace_id, claim.operation_id, stage, claim.attempt_id
    )
    exact_claim = _verify_saved_claim_against_batch(
        persistence, workspace_id, claim.operation_id, claim.stage_id, stage.batch,
        claim.attempt_id, decisions, result_id,
    )
    permissions = [item for item in stage.batch.claim_permissions
                   if item.candidate_id == exact_claim.candidate.candidate_id]
    if len(permissions) != 1:
        raise ValueError("supported premise has no unique exact stage permission")
    if exact_claim != claim:
        raise ValueError("supported premise changed while reopening its exact verification stage")
    return SavedSupportedPremiseContext(claim=exact_claim, batch=stage.batch, permission=permissions[0])


def open_saved_verification_batch(
    persistence: ResearchPersistence,
    workspace_id: str,
    operation_id: str,
    stage_id: str,
) -> SavedVerificationBatch:
    """Reopen and revalidate every claim verdict of a persisted verification batch stage."""
    _operation, authorization, descriptor = _load_operation_descriptor(persistence, workspace_id, operation_id)
    stage = _reconstruct_single_stage(
        persistence, workspace_id, operation_id, descriptor, authorization, stage_id
    )
    result_ids = persistence.result_ids_for_stage(workspace_id, operation_id, stage_id)
    if len(result_ids) != len(stage.batch.candidates):
        raise ValueError("persisted verification batch results are incomplete or missing")
    first_result, first_prov = persistence.load_result(workspace_id, result_ids[0])
    if first_prov.attempt_id is None:
        raise ValueError("persisted verification batch lacks inference attempt provenance")
    decisions = _load_stage_decisions(persistence, workspace_id, operation_id, stage, first_prov.attempt_id)
    claims = [
        _verify_saved_claim_against_batch(
            persistence, workspace_id, operation_id, stage_id, stage.batch, first_prov.attempt_id, decisions, rid
        )
        for rid in result_ids
    ]
    claims_by_cid = {claim.candidate.candidate_id: claim for claim in claims}
    if len(claims_by_cid) != len(stage.batch.candidates):
        raise ValueError("persisted verification batch contains duplicate or mismatched claims")
    ordered_claims = tuple(claims_by_cid[cand.candidate_id] for cand in stage.batch.candidates)
    return SavedVerificationBatch(
        workspace_id=workspace_id,
        operation_id=operation_id,
        stage_id=stage_id,
        batch=stage.batch,
        attempt_id=first_prov.attempt_id,
        claims=ordered_claims,
    )


class ClaimVerificationWorkflow:
    """Authorize, execute, persist, recover, and reopen citation-only claim verification batches."""

    def __init__(
        self,
        *,
        repository: LocalRepository,
        scheduler: ResearchInferenceScheduler,
        consent: VerificationConsentBoundary,
        persistence: ResearchPersistence | None = None,
        utc_now=lambda: datetime.now(timezone.utc),
        monotonic=lambda: 0.0,
    ):
        if not scheduler.uses_consent_provider(consent):
            raise ValueError("verification consent boundary must also be the scheduler's trusted consent provider")
        self.repository = repository
        self.scheduler = scheduler
        self.consent = consent
        self.authorization_transform = None
        self.persistence = persistence or ResearchPersistence(repository)
        self.utc_now = utc_now
        self.monotonic = monotonic

    def _revalidate_plan(self, plan: VerificationBatchPlan, *, check_registration: bool = True) -> VerificationBatchPlan:
        # The receipt is deliberately operation-local process state and is
        # checked on the original object before canonical reconstruction.
        trusted_receipt = (
            plan.supplementary_outcome is not None
            and plan.supplementary_outcome.applied
        )
        if trusted_receipt and not has_trusted_supplementary_preparation(plan):
            raise ValueError("supplementary plan lacks a trusted retrieval preparation receipt")
        plan = VerificationBatchPlan.model_validate(plan.model_dump(mode="python"))
        if trusted_receipt:
            _record_trusted_supplementary_preparation(plan)
        scope = ResearchScope(workspace_id=plan.workspace_id, paper_ids=plan.paper_ids)
        empty_keys = {(item.result_id, item.workflow) for item in plan.empty_parent_results}
        for empty_ref in plan.empty_parent_results:
            parent_manifest, parent_papers, parent_candidates = _reopen_parent(
                self.persistence, plan.workspace_id, empty_ref.result_id, empty_ref.workflow
            )
            if (
                parent_manifest.scope.workspace_id != plan.workspace_id
                or not set(parent_papers).issubset(plan.paper_ids)
                or parent_candidates
            ):
                raise ValueError("verification plan empty_parent_results disagrees with persisted parent")
        if not plan.candidates:
            return plan

        reopened, _ordered_parents = _reopen_parents_once(self.persistence, scope, plan.candidates)
        authoritative_by_id: dict[str, VerificationCandidate] = {}
        for key, (_manifest, _papers, parent_candidates) in reopened.items():
            if key in empty_keys:
                raise ValueError("verification plan parent cannot be both empty and populated")
            for candidate in parent_candidates:
                authoritative_by_id[candidate.candidate_id] = candidate
        for candidate in plan.candidates:
            if authoritative_by_id.get(candidate.candidate_id) != candidate:
                raise ValueError("verification plan candidate differs from persisted parent finding")
            if any(ref.origin != "original" for ref in candidate.cited_evidence):
                raise ValueError("authoritative verification candidate citations must remain original")

        plan_supp: VerificationSupplementaryOutcome | None = None
        if plan.supplementary_outcome is not None:
            plan_supp = VerificationSupplementaryOutcome.model_validate(
                plan.supplementary_outcome.model_dump(mode="python")
            )
            if plan_supp.workspace_id != plan.workspace_id or plan_supp.paper_id not in plan.paper_ids:
                raise ValueError("verification plan supplementary outcome is outside selected scope")
            if (plan_supp.parent_result_id, plan_supp.workflow) not in reopened:
                raise ValueError("verification plan supplementary parent is absent from reopened parents")

        applied_supp_batches = 0
        for batch in plan.batches:
            batch_supp: VerificationSupplementaryOutcome | None = None
            supplementary_enabled = batch.assembly.supplementary_policy == "bounded_one_pass_v1"
            if not supplementary_enabled:
                if batch.assembly.supplementary_provenance is not None:
                    raise ValueError("citation-only verification batch cannot carry supplementary provenance")
                for perm in batch.claim_permissions:
                    if perm.supplementary_evidence_ids or perm.supplementary_aliases or any(
                        origin != "original" for origin in perm.evidence_origins.values()
                    ):
                        raise ValueError("supplementary evidence is disabled in citation-only verification batch")
                if plan_supp is not None and plan_supp.applied and plan_supp.applied_batch_index == batch.batch_index:
                    raise ValueError("applied supplementary outcome disagrees with citation-only verification batch")
            else:
                applied_supp_batches += 1
                if applied_supp_batches > 1:
                    raise ValueError("at most one bounded supplementary pass is permitted per verification operation")
                if batch.assembly.supplementary_provenance is None:
                    raise ValueError("supplementary verification batch requires authoritative supplementary provenance")
                batch_supp = _validate_supplementary_historical_binding(
                    batch.candidates,
                    reopened,
                    scope,
                    batch.assembly.supplementary_provenance,
                    batch_index=batch.batch_index,
                )
                if plan_supp != batch_supp:
                    raise ValueError("plan supplementary outcome disagrees with prepared supplementary batch provenance")
                for perm in batch.claim_permissions:
                    if perm.candidate_id != batch_supp.target_candidate_id:
                        if perm.supplementary_evidence_ids or perm.supplementary_aliases or any(
                            origin != "original" for origin in perm.evidence_origins.values()
                        ):
                            raise ValueError("non-target claim cannot borrow supplementary evidence")
                    else:
                        supp_eids = set(perm.supplementary_evidence_ids)
                        for eid, origin in perm.evidence_origins.items():
                            if origin == "supplementary" and eid not in supp_eids:
                                raise ValueError("unauthorized supplementary evidence origin in claim permission")

            seen_parents: set[tuple[str, str]] = set()
            batch_parent_refs: list[VerificationParentRef] = []
            for candidate in batch.candidates:
                pkey = (candidate.parent_result_id, candidate.workflow)
                if pkey not in seen_parents:
                    seen_parents.add(pkey)
                    batch_parent_refs.append(VerificationParentRef(result_id=candidate.parent_result_id, workflow=candidate.workflow))
            parent_result_ids = tuple(ref.result_id for ref in batch_parent_refs)
            self.persistence.validate_prerequisite_results(
                plan.workspace_id, parent_result_ids, eligibility="verification_candidate"
            )
            rebuilt_assembly = _assemble_verified_candidates(
                self.persistence,
                scope,
                batch.candidates,
                tuple(batch_parent_refs),
                (),
                reopened,
                limits=batch.manifest.capacity_limits,
                requirements=batch.manifest.assembly_requirements,
                supplementary=batch_supp,
            )
            if rebuilt_assembly.status != "prepared" or rebuilt_assembly != batch.assembly:
                raise ValueError("prepared batch assembly differs from authoritative parent provenance")
            validate_authoritative_manifest(self.repository, batch.manifest)
            expected_prompt = _build_verification_prompt(
                batch.candidates,
                batch.claim_aliases,
                batch.claim_permissions,
                supplementary_enabled=supplementary_enabled,
            )
            expected_prompt_version = (
                VERIFICATION_SUPPLEMENTARY_PROMPT_VERSION if supplementary_enabled else VERIFICATION_PROMPT_VERSION
            )
            expected_prompt_identity = _digest({"version": expected_prompt_version, "prompt": expected_prompt})
            expected_schema = verification_response_schema(batch.claim_aliases)
            expected_request = serialize_manifest_request(
                batch.manifest,
                selected_aliases=tuple(item.alias for item in batch.manifest.aliases),
                prompt=expected_prompt,
                settings=batch.request.settings,
                response_schema=expected_schema,
            )
            if expected_request != batch.request or expected_prompt_identity != batch.prompt_identity:
                raise ValueError("prepared batch request differs from authoritative manifest serialization")
            if check_registration:
                self._validate_batch_registration(batch)
        if plan_supp is not None and plan_supp.applied and applied_supp_batches != 1:
            raise ValueError("applied supplementary outcome has no matching supplementary verification batch")
        return plan

    def _validate_batch_registration(self, batch: PreparedVerificationBatch) -> None:
        registration = self.scheduler.registered_client(batch.client_configuration_identity)
        settings, profile, policy, config_id = _validate_registration(registration)
        if (
            config_id != batch.configuration_identity
            or registration.provider_id != batch.provider_id
            or registration.model_id != batch.model_id
            or settings != batch.request.settings
            or profile.identity != batch.capability_profile_identity
            or policy.identity != batch.accounting_policy_identity
        ):
            raise ValueError("verification batch configuration differs from scheduler's registered client")
        payload = registration.prepare_payload(batch.request)
        computed = account_payload(
            request_identity=batch.request.request_identity,
            payload=payload,
            profile=profile,
            policy=policy,
        )
        accounting = registration.verify_request_accounting(batch.request, payload, computed)
        if payload != batch.payload or accounting != batch.accounting or accounting.capacity_exceeded:
            raise ValueError("verification batch payload or accounting differs from registered client")

    def _build_continuation_descriptor(
        self,
        plan: VerificationBatchPlan,
        batches: tuple[PreparedVerificationBatch, ...],
    ) -> VerificationContinuationDescriptor:
        batch_refs = tuple(
            VerificationContinuationBatchRef(
                batch_index=b.batch_index,
                stage_id=verification_stage_id(b.batch_index),
                batch_identity=b.batch_identity,
                manifest_id=b.manifest.manifest_id,
                request_identity=b.request.request_identity,
                payload_identity=b.payload.payload_identity,
                accounting_identity=accounting_identity(b.accounting),
                client_configuration_identity=b.client_configuration_identity,
                capability_profile_identity=b.capability_profile_identity,
                accounting_policy_identity=b.accounting_policy_identity,
                provider_id=b.provider_id,
                model_id=b.model_id,
                prompt_identity=b.prompt_identity,
                schema_identity=b.schema_identity,
                candidate_refs=tuple(
                    VerificationContinuationCandidateRef(
                        candidate_id=c.candidate_id,
                        parent_result_id=c.parent_result_id,
                        workflow=c.workflow,
                        finding_location=c.finding_location,
                        claim_alias=alias,
                    )
                    for alias, c in zip(b.claim_aliases, b.candidates, strict=True)
                ),
            )
            for b in batches
        )
        contract_version: Literal["claim-verification-continuation-v1", "claim-verification-continuation-v2"] = (
            "claim-verification-continuation-v2"
            if plan.supplementary_outcome is not None
            else "claim-verification-continuation-v1"
        )
        return VerificationContinuationDescriptor(
            contract_version=contract_version,
            persistence_format_version=VERIFICATION_PERSISTENCE_FORMAT_VERSION,
            workflow_identity=_workflow_identity(),
            plan_identity=plan.plan_identity,
            plan_status=plan.status,
            workspace_id=plan.workspace_id,
            paper_ids=plan.paper_ids,
            parent_results=plan.parent_results,
            empty_parent_results=plan.empty_parent_results,
            aggregate_token_budget=plan.aggregate_token_budget,
            total_reserved_tokens=plan.total_reserved_tokens,
            max_requests=plan.max_requests,
            total_requests=plan.total_requests,
            configuration_identity=plan.configuration_identity,
            batches=batch_refs,
            candidate_plan_outcomes=tuple(
                VerificationContinuationOutcomeRef(
                    candidate_id=o.candidate.candidate_id,
                    parent_result_id=o.candidate.parent_result_id,
                    workflow=o.candidate.workflow,
                    finding_location=o.candidate.finding_location,
                    status=o.status,
                    batch_index=o.batch_index,
                    batch_identity=o.batch_identity,
                    claim_alias=o.claim_alias,
                    required_tokens=o.required_tokens,
                    reasons=o.reasons,
                )
                for o in plan.candidate_outcomes
            ),
            supplementary_outcome=plan.supplementary_outcome,
        )

    def _build_authorization(
        self,
        plan: VerificationBatchPlan,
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
            stage_id = verification_stage_id(batch.batch_index)
            stages.append(
                StagePermission(
                    stage=stage_id,
                    provider_id=batch.provider_id,
                    model_configuration_identity=batch.client_configuration_identity,
                    capability_profile_identity=batch.capability_profile_identity,
                    accounting_policy_identity=batch.accounting_policy_identity,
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
            purpose=f"claim_verification:v1:{descriptor_token}",
            workspace_id=plan.workspace_id,
            paper_ids=plan.paper_ids,
            permitted_evidence_ids=tuple(sorted(ev_union)),
            permitted_representations=tuple(sorted(rep_union)),
            permitted_caption_relationships=tuple(sorted(cap_union)),
            stages=tuple(stages),
            max_request_attempts=len(plan.batches),
            max_reserved_tokens=plan.total_reserved_tokens,
            expires_at=authorization_expires_at,
        )

    async def execute(
        self,
        plan: VerificationBatchPlan,
        *,
        authorization_expires_at: float,
        authorization_transform=None,
    ) -> VerificationWorkflowResult:
        """Confirm, authorize, checkpoint, and sequentially execute eligible verification batches."""
        if isinstance(authorization_expires_at, bool) or not isinstance(authorization_expires_at, (int, float)):
            raise ValueError("authorization expiry must be numeric")
        if authorization_expires_at <= self.monotonic():
            raise ValueError("verification authorization expiry must be in the future")
        plan = self._revalidate_plan(plan, check_registration=True)

        if plan.status == "no_candidates":
            return VerificationWorkflowResult(
                status="no_candidates",
                workspace_id=plan.workspace_id,
                paper_ids=plan.paper_ids,
                plan_identity=plan.plan_identity,
                candidate_results=(),
                batch_results=(),
                reason="no verification candidates were found in selected parent results",
            )

        if not plan.batches or plan.status == "failed":
            candidate_results = tuple(
                VerificationCandidateResult(
                    candidate=outcome.candidate,
                    status=outcome.status,
                    semantic_status="unverified",
                    reasons=outcome.reasons,
                )
                for outcome in plan.candidate_outcomes
            )
            return VerificationWorkflowResult(
                status="preparation_failed",
                workspace_id=plan.workspace_id,
                paper_ids=plan.paper_ids,
                plan_identity=plan.plan_identity,
                candidate_results=candidate_results,
                batch_results=(),
                reason="no verification candidates qualified for dispatch",
            )

        authorization = self._build_authorization(plan, authorization_expires_at=authorization_expires_at)
        transform = authorization_transform or self.authorization_transform
        if transform is not None:
            authorization = transform(authorization, plan)
        try:
            grant = await self.consent.confirm_exact_verification(plan, authorization)
        except asyncio.CancelledError:
            return self._unauthorized_cancelled_result(plan, "verification authorization was cancelled")
        if grant is None:
            return self._unauthorized_cancelled_result(plan, "verification authorization was denied")

        grant = VerificationConsentGrant.model_validate(grant.model_dump(mode="python"))
        if (
            grant.plan_identity,
            grant.authorization_identity,
            grant.reserved_tokens,
            grant.total_requests,
        ) != (
            plan.plan_identity,
            authorization.identity,
            plan.total_reserved_tokens,
            plan.total_requests,
        ):
            return self._unauthorized_cancelled_result(plan, "consent did not bind the exact prepared verification plan")

        # Re-validate after consent before durable authorization and dispatch.
        if authorization_expires_at <= self.monotonic():
            return self._unauthorized_cancelled_result(
                plan, "verification authorization expired before execution", terminal_reason="expired"
            )
        self._revalidate_plan(plan, check_registration=True)

        try:
            operation_id = await self.scheduler.authorize_operation(
                authorization, expected_receipt_id=grant.receipt_id
            )
        except Exception as exc:
            return self._unauthorized_cancelled_result(
                plan, f"verification authorization failed: {type(exc).__name__}"
            )

        now_utc = self.utc_now().astimezone(timezone.utc)
        for batch in plan.batches:
            stage_id = verification_stage_id(batch.batch_index)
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
                    VerificationBatchExecutionResult(
                        batch_index=b.batch_index,
                        stage_id=verification_stage_id(b.batch_index),
                        batch_identity=b.batch_identity,
                        manifest_id=b.manifest.manifest_id,
                        status="execution_failed" if b.batch_index == batch.batch_index else "not_attempted",
                        reason=(
                            f"authorized batch inputs could not be checkpointed: {type(exc).__name__}"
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
                    reason=f"authorized verification batch {batch.batch_index} could not be checkpointed",
                )

        stages = tuple(
            _ReconstructedStage(
                batch=batch,
                stage_id=verification_stage_id(batch.batch_index),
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
    ) -> VerificationWorkflowResult:
        """Recover persisted verification batches independently and optionally dispatch pending stages under full authority."""
        self.scheduler.recover_operations(workspace_id)
        _operation, authorization, descriptor = _load_operation_descriptor(self.persistence, workspace_id, operation_id)
        reopened_cache: dict[tuple[str, str], _ReopenedParentEntry] = {}

        stage_entries: list[tuple[VerificationContinuationBatchRef, _ReconstructedStage | None, str | None]] = []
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
                    reopened_cache=reopened_cache,
                )
            except Exception as exc:
                stage_entries.append((batch_ref, None, f"{type(exc).__name__}: {exc}"))
                if op_eligible:
                    op_eligible = False
                    op_eligibility_reason = (
                        f"operation-level verification eligibility failed at stage {batch_ref.stage_id}: {type(exc).__name__}"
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
            op_eligibility_reason = "persisted verification authorization permissions disagree with reconstructed batches"

        candidate_by_id: dict[str, VerificationCandidate] = {}
        for _key, (_manifest, _papers, parent_candidates) in reopened_cache.items():
            for cand in parent_candidates:
                candidate_by_id[cand.candidate_id] = cand
        for ref in descriptor.candidate_plan_outcomes:
            if ref.candidate_id not in candidate_by_id:
                try:
                    _m, _p, parent_cands = _reopen_parent_cached(
                        self.persistence, workspace_id, ref.parent_result_id, ref.workflow, reopened_cache
                    )
                    for cand in parent_cands:
                        candidate_by_id[cand.candidate_id] = cand
                except Exception:
                    pass

        plan_outcomes = tuple(
            {
                "candidate": candidate_by_id.get(ref.candidate_id),
                "candidate_id": ref.candidate_id,
                "parent_result_id": ref.parent_result_id,
                "finding_location": ref.finding_location,
                "status": ref.status,
                "batch_index": ref.batch_index,
                "batch_identity": ref.batch_identity,
                "claim_alias": ref.claim_alias,
                "required_tokens": ref.required_tokens,
                "reasons": ref.reasons,
            }
            for ref in descriptor.candidate_plan_outcomes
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
        plan: VerificationBatchPlan,
        operation_id: str,
        stages: tuple[_ReconstructedStage, ...],
        execution_source: Literal["new_authorization", "durable_recovery", "durable_continuation"],
        allow_dispatch: bool,
    ) -> VerificationWorkflowResult:
        descriptor = self._build_continuation_descriptor(plan, tuple(s.batch for s in stages))
        batch_refs = descriptor.batches
        plan_outcomes = tuple(
            {
                "candidate": outcome.candidate,
                "candidate_id": outcome.candidate.candidate_id,
                "parent_result_id": outcome.candidate.parent_result_id,
                "finding_location": outcome.candidate.finding_location,
                "status": outcome.status,
                "batch_index": outcome.batch_index,
                "batch_identity": outcome.batch_identity,
                "claim_alias": outcome.claim_alias,
                "required_tokens": outcome.required_tokens,
                "reasons": outcome.reasons,
            }
            for outcome in plan.candidate_outcomes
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
        descriptor: VerificationContinuationDescriptor,
        plan_outcomes: tuple[dict[str, Any], ...],
        operation_id: str,
        stage_entries: tuple[tuple[VerificationContinuationBatchRef, _ReconstructedStage | None, str | None], ...],
        operation_eligible: bool,
        operation_eligibility_reason: str | None,
        execution_source: Literal["new_authorization", "durable_recovery", "durable_continuation"],
        allow_dispatch: bool,
    ) -> VerificationWorkflowResult:
        batch_results: list[VerificationBatchExecutionResult] = []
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
                    fail_status: VerificationBatchExecutionStatus = (
                        "outcome_unknown"
                        if prior.outcome == "outcome_unknown"
                        else "rate_limited"
                        if prior.outcome == "rate_limited"
                        else "execution_failed"
                    )
                    batch_results.append(
                        VerificationBatchExecutionResult(
                            batch_index=batch_ref.batch_index,
                            stage_id=stage_id,
                            batch_identity=batch_ref.batch_identity,
                            manifest_id=batch_ref.manifest_id,
                            status=fail_status,
                            attempt_id=prior.attempt_identity,
                            reason=recon_error or "attempted verification stage could not be reconstructed and will not be replayed",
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
                        VerificationBatchExecutionResult(
                            batch_index=batch_ref.batch_index,
                            stage_id=stage_id,
                            batch_identity=batch_ref.batch_identity,
                            manifest_id=batch_ref.manifest_id,
                            status="execution_failed",
                            terminal_reason=term_missing,
                            attempt_id=attempts[-1].attempt_identity if attempts else None,
                            reason=recon_error or "verification stage could not be reconstructed from durable sources",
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
                status: VerificationBatchExecutionStatus = (
                    "outcome_unknown"
                    if prior.outcome == "outcome_unknown"
                    else "rate_limited"
                    if prior.outcome == "rate_limited"
                    else "execution_failed"
                )
                batch_results.append(
                    VerificationBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status=status,
                        attempt_id=prior.attempt_identity,
                        reason="attempted verification stage has no completed response and will not be replayed",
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
                    VerificationBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="cancelled" if terminal_reason is not None else "not_attempted",
                        terminal_reason=terminal_reason,
                        reason=(
                            f"operation is {terminal_reason}"
                            if terminal_reason is not None
                            else "verification batch has not been dispatched"
                        ),
                    )
                )
                continue

            if halted:
                batch_results.append(
                    VerificationBatchExecutionResult(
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
                    VerificationBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="outcome_unknown",
                        reason="prior remote outcome is unknown; pending batches will not be dispatched",
                    )
                )
                halted = True
                halted_reason = batch_results[-1].reason
                continue

            if terminal_reason is not None or op_state.state != "authorized":
                batch_results.append(
                    VerificationBatchExecutionResult(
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
                    VerificationBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="execution_failed",
                        terminal_reason=terminal_reason,
                        reason=operation_eligibility_reason or "operation-level verification eligibility could not be established",
                    )
                )
                halted = True
                halted_reason = batch_results[-1].reason
                continue

            authorization = self.scheduler.operation_authorization(operation_id)
            if (
                authorization.max_request_attempts - op_state.request_attempts < 1
                or authorization.max_reserved_tokens - op_state.reserved_tokens < stage.accounting.total_token_reservation
            ):
                batch_results.append(
                    VerificationBatchExecutionResult(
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
                parent_result_ids = tuple(
                    dict.fromkeys(candidate.parent_result_id for candidate in batch.candidates)
                )
                self.scheduler.validate_stage_prerequisites(
                    operation_id, stage_id, parent_result_ids, eligibility="verification_candidate"
                )
            except Exception as exc:
                batch_results.append(
                    VerificationBatchExecutionResult(
                        batch_index=batch.batch_index,
                        stage_id=stage_id,
                        batch_identity=batch.batch_identity,
                        manifest_id=batch.manifest.manifest_id,
                        status="execution_failed",
                        reason=f"pending verification batch failed pre-dispatch eligibility check: {type(exc).__name__}",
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
                    batch, stage_id, operation_id, "verification execution was cancelled"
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
        batch: PreparedVerificationBatch,
        operation_id: str,
        stage_id: str,
        prepared_request: PreparedInferenceRequest,
        prepared_payload: Any,
        prepared_accounting: Any,
        response: ResearchInferenceResponse,
        attempts: list[ResearchAttempt],
    ) -> VerificationBatchExecutionResult:
        if not attempts or attempts[-1].outcome != "succeeded":
            return VerificationBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=stage_id,
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="execution_failed",
                reason="completed verification batch lacks a successful durable attempt",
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
            return VerificationBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=stage_id,
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="execution_failed",
                attempt_id=attempt_id,
                reason=f"durable verification attempt or response record could not be loaded: {type(exc).__name__}",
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
            return VerificationBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=stage_id,
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="execution_failed",
                attempt_id=attempt_id,
                reason="durable verification response disagrees with its exact prepared request",
            )

        try:
            decisions = validate_verification_response(response.content, batch)
        except Exception as exc:
            try:
                diagnostic_id = self._persist_invalid_diagnostic(
                    batch, operation_id, stage_id, attempt_id, f"{type(exc).__name__}: {exc}"
                )
            except Exception as persist_exc:
                return VerificationBatchExecutionResult(
                    batch_index=batch.batch_index,
                    stage_id=stage_id,
                    batch_identity=batch.batch_identity,
                    manifest_id=batch.manifest.manifest_id,
                    status="awaiting_persistence",
                    attempt_id=attempt_id,
                    reason=f"invalid-response diagnostic persistence failed: {type(persist_exc).__name__}",
                )
            return VerificationBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=stage_id,
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="invalid_response",
                attempt_id=attempt_id,
                diagnostic_result_id=diagnostic_id,
                reason="provider verification response failed strict schema, alias, or citation validation",
            )

        try:
            result_ids = self._persist_batch_decisions(batch, operation_id, stage_id, attempt_id, decisions)
        except Exception as exc:
            return VerificationBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=stage_id,
                batch_identity=batch.batch_identity,
                manifest_id=batch.manifest.manifest_id,
                status="awaiting_persistence",
                attempt_id=attempt_id,
                reason=f"verification verdict persistence failed: {type(exc).__name__}",
            )
        return VerificationBatchExecutionResult(
            batch_index=batch.batch_index,
            stage_id=stage_id,
            batch_identity=batch.batch_identity,
            manifest_id=batch.manifest.manifest_id,
            status="completed",
            attempt_id=attempt_id,
            result_ids=result_ids,
            decisions=decisions,
        )

    def _persist_batch_decisions(
        self,
        batch: PreparedVerificationBatch,
        operation_id: str,
        stage_id: str,
        attempt_id: str,
        decisions: tuple[ValidatedVerificationDecision, ...],
    ) -> tuple[str, ...]:
        existing_ids = self.persistence.result_ids_for_stage(batch.workspace_id, operation_id, stage_id)
        now_utc = self.utc_now().astimezone(timezone.utc)

        expected_entries: list[
            tuple[ResearchResultContract, tuple[ResearchResultDependency, ...], ResearchResultProvenance]
        ] = []
        for idx, (candidate, decision) in enumerate(zip(batch.candidates, decisions, strict=True)):
            payload = _verification_result_payload(
                batch, candidate, decision, claim_alias=batch.claim_aliases[idx]
            )
            contract = ResearchResultContract.build(
                workspace_id=batch.workspace_id,
                operation_id=operation_id,
                stage_id=stage_id,
                manifest_id=batch.manifest.manifest_id,
                transport_outcome="succeeded",
                application_validation="valid",
                semantic_verification=_VERDICT_TO_SEMANTIC[decision.verdict],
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
            deps = _claim_dependencies(batch, contract.result_id, idx)
            expected_entries.append((contract, deps, provenance))

        if existing_ids:
            if len(existing_ids) != len(batch.candidates):
                raise ValueError("persisted verification stage contains an incomplete set of claim results")
            verified_by_cid: dict[str, SavedVerificationClaim] = {}
            for existing_id in existing_ids:
                verified = _verify_saved_claim_against_batch(
                    self.persistence,
                    batch.workspace_id,
                    operation_id,
                    stage_id,
                    batch,
                    attempt_id,
                    decisions,
                    existing_id,
                )
                if verified.candidate.candidate_id in verified_by_cid:
                    raise ValueError("persisted verification stage contains duplicate candidate results")
                verified_by_cid[verified.candidate.candidate_id] = verified
            if set(verified_by_cid) != {candidate.candidate_id for candidate in batch.candidates}:
                raise ValueError("persisted verification stage results disagree with batch candidates")
            return tuple(verified_by_cid[candidate.candidate_id].result_id for candidate in batch.candidates)

        self.persistence.save_result_bundles(tuple(expected_entries))
        return tuple(entry[0].result_id for entry in expected_entries)

    def _persist_invalid_diagnostic(
        self,
        batch: PreparedVerificationBatch,
        operation_id: str,
        stage_id: str,
        attempt_id: str,
        error: str,
    ) -> str:
        diagnostic = _verification_diagnostic_payload(batch, error)
        existing_ids = self.persistence.result_ids_for_stage(batch.workspace_id, operation_id, stage_id)
        for existing_id in existing_ids:
            prior, provenance = self.persistence.load_result(batch.workspace_id, existing_id)
            if provenance.attempt_id != attempt_id:
                continue
            if (
                prior.application_validation != "invalid"
                or prior.semantic_verification != "unverified"
                or prior.result.get("batch_identity") != batch.batch_identity
            ):
                raise ValueError("persisted invalid diagnostic conflicts with response validation failure")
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
        batch: PreparedVerificationBatch,
        stage_id: str,
        operation_id: str,
        reason: str,
    ) -> VerificationBatchExecutionResult:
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
            status: VerificationBatchExecutionStatus = "outcome_unknown"
        elif attempts and attempts[-1].outcome == "rate_limited":
            status = "rate_limited"
        elif terminal_reason is not None:
            status = "cancelled"
        else:
            status = "execution_failed"
        return VerificationBatchExecutionResult(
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
        plan: VerificationBatchPlan,
        reason: str,
        *,
        terminal_reason: Literal["cancelled", "revoked", "expired"] = "cancelled",
    ) -> VerificationWorkflowResult:
        batch_results = tuple(
            VerificationBatchExecutionResult(
                batch_index=batch.batch_index,
                stage_id=verification_stage_id(batch.batch_index),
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
        plan: VerificationBatchPlan,
        operation_id: str | None,
        execution_source: Literal["new_authorization", "durable_recovery", "durable_continuation"],
        batch_results: tuple[VerificationBatchExecutionResult, ...],
        terminal_reason: Literal["cancelled", "revoked", "expired"] | None,
        reason: str | None = None,
    ) -> VerificationWorkflowResult:
        descriptor = self._build_continuation_descriptor(plan, plan.batches)
        return self._compose_result_from_batches(
            descriptor=descriptor,
            plan_outcomes=tuple(
                {
                    "candidate": outcome.candidate,
                    "candidate_id": outcome.candidate.candidate_id,
                    "parent_result_id": outcome.candidate.parent_result_id,
                    "finding_location": outcome.candidate.finding_location,
                    "status": outcome.status,
                    "batch_index": outcome.batch_index,
                    "batch_identity": outcome.batch_identity,
                    "claim_alias": outcome.claim_alias,
                    "required_tokens": outcome.required_tokens,
                    "reasons": outcome.reasons,
                }
                for outcome in plan.candidate_outcomes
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
        descriptor: VerificationContinuationDescriptor,
        plan_outcomes: tuple[dict[str, Any], ...],
        operation_id: str | None,
        execution_source: Literal["new_authorization", "durable_recovery", "durable_continuation"],
        batch_results: tuple[VerificationBatchExecutionResult, ...],
        terminal_reason: Literal["cancelled", "revoked", "expired"] | None,
        reason: str | None = None,
    ) -> VerificationWorkflowResult:
        batch_by_index = {item.batch_index: item for item in batch_results}
        decision_by_key: dict[tuple[int, str], tuple[ValidatedVerificationDecision, str]] = {}
        for bres in batch_results:
            if bres.status == "completed":
                for decision, rid in zip(bres.decisions, bres.result_ids, strict=True):
                    decision_by_key[(bres.batch_index, decision.candidate_id)] = (decision, rid)

        candidate_results: list[VerificationCandidateResult] = []
        for outcome in plan_outcomes:
            candidate = outcome["candidate"]
            cid = candidate.candidate_id if candidate is not None else outcome["candidate_id"]
            pid = candidate.parent_result_id if candidate is not None else outcome["parent_result_id"]
            loc = candidate.finding_location if candidate is not None else outcome["finding_location"]
            if outcome["status"] != "batched":
                candidate_results.append(
                    VerificationCandidateResult(
                        candidate=candidate,
                        candidate_id=cid,
                        parent_result_id=pid,
                        finding_location=loc,
                        status=outcome["status"],
                        semantic_status="unverified",
                        reasons=outcome["reasons"],
                    )
                )
                continue
            b_idx = outcome["batch_index"]
            alias = outcome["claim_alias"]
            bres = batch_by_index[b_idx]
            if bres.status == "completed":
                decision, rid = decision_by_key[(b_idx, cid)]
                candidate_results.append(
                    VerificationCandidateResult(
                        candidate=candidate,
                        candidate_id=cid,
                        parent_result_id=pid,
                        finding_location=loc,
                        status=decision.verdict,
                        semantic_status=_VERDICT_TO_SEMANTIC[decision.verdict],
                        decision=decision,
                        result_id=rid,
                        batch_index=b_idx,
                        batch_identity=bres.batch_identity,
                        claim_alias=alias,
                        attempt_id=bres.attempt_id,
                    )
                )
            else:
                candidate_results.append(
                    VerificationCandidateResult(
                        candidate=candidate,
                        candidate_id=cid,
                        parent_result_id=pid,
                        finding_location=loc,
                        status=bres.status,
                        semantic_status="unverified",
                        batch_index=b_idx,
                        batch_identity=bres.batch_identity,
                        claim_alias=alias,
                        attempt_id=bres.attempt_id,
                        diagnostic_result_id=bres.diagnostic_result_id,
                        reasons=(bres.reason,) if bres.reason else (),
                    )
                )

        batch_statuses = [item.status for item in batch_results]
        has_completed = any(s == "completed" for s in batch_statuses)
        all_completed = bool(batch_statuses) and all(s == "completed" for s in batch_statuses)
        if all_completed and descriptor.plan_status == "prepared":
            overall_status: VerificationWorkflowStatus = "completed"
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

        return VerificationWorkflowResult(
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
            supplementary_outcome=descriptor.supplementary_outcome,
            reason=reason or next((item.reason for item in batch_results if item.reason), None),
        )

    def open_saved_claim(self, workspace_id: str, result_id: str) -> SavedVerificationClaim:
        """Authoritatively reopen and revalidate one persisted claim verification verdict."""
        return open_saved_verification_claim(self.persistence, workspace_id, result_id)

    def open_supported_premise(self, workspace_id: str, result_id: str) -> SavedVerificationClaim:
        """Authoritatively reopen a persisted claim verdict and require supported-premise eligibility."""
        return open_supported_verification_premise(self.persistence, workspace_id, result_id)

    def open_saved_batch(self, workspace_id: str, operation_id: str, stage_id: str) -> SavedVerificationBatch:
        """Authoritatively reopen and revalidate one persisted verification batch stage."""
        return open_saved_verification_batch(self.persistence, workspace_id, operation_id, stage_id)
