"""Authoritative local preparation and strict validation for Phase 6C.2 relationships."""
from __future__ import annotations

import base64
import hashlib
import json
from typing import Literal

from pydantic import Field, model_validator

from scholarlens.core.accounting import (AccountingPolicy, ModelCapabilityProfile, PreparedOutboundPayload,
    RequestAccounting, account_payload, accounting_identity, validate_policy, validate_profile)
from scholarlens.core.evidence import CanonicalEvidence, StrictRecord, TableEvidence
from scholarlens.core.inference import InferenceSettings, PreparedInferenceRequest, serialize_manifest_request
from scholarlens.core.research_evidence import (AssemblyRequirements, CapacityLimits, EvidenceCandidate,
    ManifestCaptionLink, PreparedEvidenceManifest, ResearchScope, assemble_representations, prepare_manifest,
    resolve_candidates, validate_prepared_manifest)
from scholarlens.core.research_scheduler import ResearchInferenceScheduler, manifest_permissions

CONTEXT_DIMENSIONS = ("task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope")
RELATIONSHIP_KINDS = ("agreement", "disagreement", "contradiction", "superiority", "contextual_difference")
_WORKFLOW_VERSION = "multimodal-relationship-verification-v1"
_PROMPT_VERSION = "multimodal-relationship-verification-prompt-v1"


def _json_safe(value: object) -> object:
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump(mode="python"))
    if isinstance(value, bytes):
        return {"$bytes_base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


class RelationshipProposition(StrictRecord):
    kind: Literal["agreement", "disagreement", "contradiction", "superiority", "contextual_difference"]
    text: str = Field(min_length=1, max_length=800)
    scientific_scope: str = Field(min_length=1, max_length=500)
    material_dimensions: tuple[Literal["task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"], ...] = Field(min_length=1, max_length=7)
    target_dimensions: tuple[Literal["task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"], ...] = ()

    @model_validator(mode="after")
    def valid_dimensions(self):
        if len(set(self.material_dimensions)) != len(self.material_dimensions) or len(set(self.target_dimensions)) != len(self.target_dimensions):
            raise ValueError("relationship dimensions must be unique")
        if self.kind == "contextual_difference" and not self.target_dimensions:
            raise ValueError("contextual difference must name its target dimensions")
        if self.kind != "contextual_difference" and self.target_dimensions:
            raise ValueError("target dimensions are reserved for contextual difference")
        return self


class RelationshipCandidateInput(StrictRecord):
    """Explicit caller-authored proposition. It cannot assert premise validity."""
    premise_result_ids: tuple[str, ...] = Field(min_length=2, max_length=15)
    proposition: RelationshipProposition

    @model_validator(mode="after")
    def unique_premises(self):
        if len(set(self.premise_result_ids)) != len(self.premise_result_ids):
            raise ValueError("relationship input contains duplicate premise result IDs")
        return self


class RelationshipPremise(StrictRecord):
    result_id: str
    candidate_id: str
    decision_id: str
    paper_id: str
    finding: str
    conditions: tuple[str, ...]
    limitations: tuple[str, ...]
    evidence_basis: Literal["citation_only", "expanded_with_supplementary"]
    original_citation_sufficiency: Literal["assessed_via_citation_only", "not_separately_assessed"]
    parent_batch_identity: str
    parent_manifest_id: str
    permission_identity: str
    original_bindings: tuple[EvidenceCandidate, ...] = ()
    supplementary_bindings: tuple[EvidenceCandidate, ...] = ()
    caption_bindings: tuple[EvidenceCandidate, ...] = ()
    caption_relationships: tuple[ManifestCaptionLink, ...] = ()

    @model_validator(mode="after")
    def unique_source_roles(self):
        for group in (self.original_bindings, self.supplementary_bindings, self.caption_bindings):
            ids = [item.evidence_id for item in group]
            if len(ids) != len(set(ids)):
                raise ValueError("premise source role contains duplicate evidence bindings")
        link_keys = [(link.source_evidence_id, link.target_evidence_id) for link in self.caption_relationships]
        if len(link_keys) != len(set(link_keys)):
            raise ValueError("premise caption relationships contain duplicates")
        direct_ids = {item.evidence_id for item in self.original_bindings} | {
            item.evidence_id for item in self.supplementary_bindings
        }
        caption_ids = {item.evidence_id for item in self.caption_bindings}
        if {link.source_evidence_id for link in self.caption_relationships} != caption_ids:
            raise ValueError("premise caption relationships disagree with caption bindings")
        if any(link.target_evidence_id not in direct_ids for link in self.caption_relationships):
            raise ValueError("premise caption relationship target is outside direct premise bindings")
        return self


class RelationshipCandidate(StrictRecord):
    contract_version: Literal["multimodal-relationship-candidate-v1"] = "multimodal-relationship-candidate-v1"
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    workspace_id: str
    paper_ids: tuple[str, ...] = Field(min_length=2, max_length=5)
    proposition: RelationshipProposition
    premises: tuple[RelationshipPremise, ...] = Field(min_length=2, max_length=15)

    @model_validator(mode="after")
    def identity(self):
        if len({item.paper_id for item in self.premises}) != len(self.premises):
            raise ValueError("cross-paper relationship premises must come from distinct papers")
        if self.paper_ids != tuple(item.paper_id for item in self.premises):
            raise ValueError("relationship paper scope must match ordered participating premises")
        body = self.model_dump(mode="python", exclude={"candidate_id"})
        if self.candidate_id != _digest(body):
            raise ValueError("relationship candidate identity mismatch")
        return self

    @classmethod
    def build(cls, workspace_id: str, proposition: RelationshipProposition,
              premise_records: tuple[RelationshipPremise, ...]) -> "RelationshipCandidate":
        values = {"contract_version": "multimodal-relationship-candidate-v1", "workspace_id": workspace_id,
            "paper_ids": tuple(item.paper_id for item in premise_records), "proposition": proposition,
            "premises": premise_records}
        return cls(candidate_id=_digest(values), **values)


class RelationshipEvidencePermission(StrictRecord):
    relationship_alias: str
    premise_alias: str
    premise_result_id: str
    paper_alias: str
    original_aliases: tuple[str, ...] = ()
    supplementary_aliases: tuple[str, ...] = ()
    caption_aliases: tuple[str, ...] = ()
    caption_relationships: tuple[ManifestCaptionLink, ...] = ()
    permitted_aliases: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def exact_role_union(self):
        for role in (self.original_aliases, self.supplementary_aliases, self.caption_aliases, self.permitted_aliases):
            if tuple(sorted(set(role))) != role:
                raise ValueError("premise permission aliases must be unique and deterministically ordered")
        roles = self.original_aliases + self.supplementary_aliases + self.caption_aliases
        if set(roles) != set(self.permitted_aliases):
            raise ValueError("premise permission roles must exactly cover permitted aliases")
        link_keys = [(link.source_evidence_id, link.target_evidence_id) for link in self.caption_relationships]
        if len(link_keys) != len(set(link_keys)):
            raise ValueError("premise permission caption relationships contain duplicates")
        if bool(self.caption_aliases) != bool(self.caption_relationships):
            raise ValueError("premise permission caption aliases and caption relationships must agree")
        return self


RelationshipPlanningStatus = Literal[
    "prepared",
    "capacity_limited",
    "budget_limited",
    "request_limit",
    "representation_limited",
    "incompatible_table_policies",
    "preparation_failed",
]


class PlannedRelationshipOutcome(StrictRecord):
    request: RelationshipCandidateInput
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate: RelationshipCandidate | None = None
    status: RelationshipPlanningStatus
    batch_index: int | None = Field(default=None, ge=0)
    batch_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    relationship_alias: str | None = Field(default=None, min_length=1)
    required_tokens: int | None = Field(default=None, ge=1)
    reason: str | None = None

    @model_validator(mode="after")
    def valid_outcome(self):
        if self.candidate is not None and self.candidate_id != self.candidate.candidate_id:
            raise ValueError("planned relationship outcome candidate identity mismatch")
        if self.status == "preparation_failed":
            if self.candidate is not None and self.candidate_id != self.candidate.candidate_id:
                raise ValueError("failed relationship outcome candidate identity mismatch")
            if self.candidate is None and self.candidate_id != _digest(self.request):
                raise ValueError("failed relationship outcome input identity mismatch")
        elif self.candidate is None:
            raise ValueError("non-failed relationship outcome requires a built candidate")
        else:
            if (self.request.premise_result_ids != tuple(p.result_id for p in self.candidate.premises) or
                    self.request.proposition != self.candidate.proposition):
                raise ValueError("planned relationship outcome candidate disagrees with original request")
        if self.status == "prepared":
            if (self.batch_index is None or self.batch_identity is None or
                    self.relationship_alias is None or self.required_tokens is None):
                raise ValueError("prepared relationship outcome requires batch and alias bindings")
        elif any(v is not None for v in (self.batch_index, self.batch_identity, self.relationship_alias)):
            raise ValueError("unprepared relationship outcome cannot reference a batch")
        return self


class RelationshipContextResponse(StrictRecord):
    dimension: Literal["task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"]
    status: Literal["comparable", "different", "unknown", "not_applicable"]
    reasoning: str = Field(max_length=240)
    evidence_aliases: tuple[str, ...]


class RelationshipDecisionResponse(StrictRecord):
    relationship_alias: str = Field(min_length=1)
    verdict: Literal["supported", "unsupported", "insufficient_evidence"]
    justification: str = Field(min_length=1, max_length=240)
    evidence_aliases: tuple[str, ...]
    context: tuple[RelationshipContextResponse, ...] = Field(min_length=7, max_length=7)


class RelationshipResponse(StrictRecord):
    decisions: tuple[RelationshipDecisionResponse, ...] = Field(min_length=1, max_length=15)


class RelationshipEvidenceReference(StrictRecord):
    premise_result_id: str
    origin: Literal["original", "supplementary"]
    association: Literal["original_citation", "supplementary_context", "accepted_caption"]
    caption_for_evidence_ids: tuple[str, ...] = ()
    evidence_alias: str
    evidence_id: str
    evidence: CanonicalEvidence
    source_binding: EvidenceCandidate

    @model_validator(mode="after")
    def canonical_binding(self):
        e, b = self.evidence, self.source_binding
        if self.evidence_id != e.evidence_id or b.evidence_id != e.evidence_id:
            raise ValueError("relationship evidence identity mismatch")
        if (b.paper_id, b.document_id, b.pdf_sha256, b.extraction_revision, b.pipeline_version, b.schema_version) != (
                e.ownership.paper_id, e.ownership.document_id, e.pdf_sha256, e.extraction_revision,
                e.pipeline_version, e.schema_version):
            raise ValueError("relationship evidence source binding conflicts with canonical provenance")
        if self.association == "original_citation":
            if self.origin != "original" or self.caption_for_evidence_ids:
                raise ValueError("original relationship citations must have original origin and no caption targets")
        elif self.association == "supplementary_context":
            if self.origin != "supplementary" or self.caption_for_evidence_ids:
                raise ValueError("supplementary relationship context must have supplementary origin and no caption targets")
        elif self.association == "accepted_caption":
            if (not self.caption_for_evidence_ids or
                    len(set(self.caption_for_evidence_ids)) != len(self.caption_for_evidence_ids) or
                    self.evidence_id in self.caption_for_evidence_ids):
                raise ValueError("accepted caption relationship reference must bind unique target evidence IDs")
        return self


class ValidatedContextAssessment(StrictRecord):
    dimension: Literal["task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"]
    status: Literal["comparable", "different", "unknown", "not_applicable"]
    reasoning: str
    evidence: tuple[RelationshipEvidenceReference, ...]


class ValidatedRelationshipAssessment(StrictRecord):
    contract_version: Literal["multimodal-relationship-assessment-v1"] = "multimodal-relationship-assessment-v1"
    batch_identity: str
    candidate: RelationshipCandidate
    verdict: Literal["supported", "unsupported", "insufficient_evidence"]
    justification: str
    evidence: tuple[RelationshipEvidenceReference, ...]
    context: tuple[ValidatedContextAssessment, ...]
    withheld: bool
    withholding_reason: str | None
    eligible_supported: bool
    decision_identity: str

    @model_validator(mode="after")
    def identity_and_eligibility(self):
        if self.eligible_supported != (self.verdict == "supported" and not self.withheld):
            raise ValueError("relationship eligibility must follow verdict and withholding")
        body = self.model_dump(mode="python", exclude={"decision_identity"})
        if self.decision_identity != _digest(body):
            raise ValueError("relationship assessment identity mismatch")
        return self


class ValidatedRelationshipBatch(StrictRecord):
    contract_version: Literal["multimodal-relationship-assessment-batch-v1"] = "multimodal-relationship-assessment-batch-v1"
    batch_identity: str
    assessments: tuple[ValidatedRelationshipAssessment, ...]
    assessment_identity: str

    @model_validator(mode="after")
    def identity_and_order(self):
        if any(item.batch_identity != self.batch_identity for item in self.assessments):
            raise ValueError("relationship assessments do not bind the response batch")
        if self.assessment_identity != _digest(self.model_dump(mode="python", exclude={"assessment_identity"})):
            raise ValueError("validated relationship batch identity mismatch")
        return self


def _relationship_workflow_identity() -> str:
    return _digest({"workflow": _WORKFLOW_VERSION})


def _relationship_configuration_identity(
    *,
    client_configuration_identity: str,
    capability_profile_identity: str,
    accounting_policy_identity: str,
    settings: InferenceSettings,
) -> str:
    return _digest(
        {
            "configuration": client_configuration_identity,
            "capability": capability_profile_identity,
            "accounting": accounting_policy_identity,
            "settings": settings,
        }
    )


def _validate_relationship_registration(registration) -> tuple[InferenceSettings, ModelCapabilityProfile, AccountingPolicy, str]:
    profile = validate_profile(registration.capability_profile)
    policy = validate_policy(registration.accounting_policy)
    settings = InferenceSettings.model_validate(registration.inference_settings.model_dump(mode="python"))
    if not isinstance(registration.provider_id, str) or not registration.provider_id.strip():
        raise ValueError("registered client requires a provider identity")
    if registration.model_id != settings.model_id or profile.model_id != settings.model_id:
        raise ValueError("registered client model settings disagree with capability profile")
    if not isinstance(registration.configuration_identity, str) or len(registration.configuration_identity) != 64:
        raise ValueError("registered client configuration identity must be a SHA-256 digest")
    config_id = _relationship_configuration_identity(
        client_configuration_identity=registration.configuration_identity,
        capability_profile_identity=profile.identity,
        accounting_policy_identity=policy.identity,
        settings=settings,
    )
    return settings, profile, policy, config_id


class PreparedRelationshipBatch(StrictRecord):
    contract_version: Literal["multimodal-relationship-batch-v1"] = "multimodal-relationship-batch-v1"
    batch_index: int = Field(ge=0)
    workspace_id: str
    paper_ids: tuple[str, ...] = Field(min_length=2, max_length=5)
    candidates: tuple[RelationshipCandidate, ...] = Field(min_length=1, max_length=15)
    relationship_aliases: tuple[str, ...] = Field(min_length=1, max_length=15)
    permissions: tuple[RelationshipEvidencePermission, ...]
    manifest: PreparedEvidenceManifest
    request: PreparedInferenceRequest
    payload: PreparedOutboundPayload
    accounting: RequestAccounting
    profile: ModelCapabilityProfile
    accounting_policy: AccountingPolicy
    provider_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    client_configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    workflow_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    schema_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    batch_identity: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def integrity(self):
        _validate_batch_contract(self)
        if self.batch_identity != _digest(self.model_dump(mode="python", exclude={"batch_identity"})):
            raise ValueError("relationship batch identity mismatch")
        return self


class RelationshipPlan(StrictRecord):
    contract_version: Literal["multimodal-relationship-plan-v2"] = "multimodal-relationship-plan-v2"
    status: Literal["prepared", "partial", "failed"]
    workspace_id: str = Field(min_length=1)
    paper_ids: tuple[str, ...] = Field(max_length=5)
    explicit_paper_scope: bool = False
    requests: tuple[RelationshipCandidateInput, ...] = Field(min_length=1)
    outcomes: tuple[PlannedRelationshipOutcome, ...] = Field(min_length=1)
    batches: tuple[PreparedRelationshipBatch, ...]
    limits: CapacityLimits
    configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    client_configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    capability_profile_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_policy_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    workflow_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    aggregate_token_budget: int = Field(ge=1)
    max_requests: int | None = Field(default=None, ge=1)
    planned_reservation: int = Field(ge=0)
    plan_identity: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def exact_accounting(self):
        if len(set(self.paper_ids)) != len(self.paper_ids) or any(not p.strip() for p in self.paper_ids):
            raise ValueError("relationship plan paper scope must contain unique nonblank paper IDs")
        has_built = any(item.candidate is not None for item in self.outcomes)
        if (self.explicit_paper_scope or self.batches or has_built) and not (2 <= len(self.paper_ids) <= 5):
            raise ValueError("relationship operation requires between two and five selected papers")
        if self.workflow_identity != _relationship_workflow_identity():
            raise ValueError("relationship plan workflow identity mismatch")
        request_ids = [_digest(item) for item in self.requests]
        if len(set(request_ids)) != len(request_ids):
            raise ValueError("relationship plan contains duplicate requests")
        if len(self.outcomes) != len(self.requests):
            raise ValueError("relationship plan must record one outcome per ordered request")
        for req, outcome in zip(self.requests, self.outcomes, strict=True):
            if outcome.request != req:
                raise ValueError("relationship plan outcomes must preserve exact request order")
            if outcome.candidate is not None:
                if outcome.candidate.workspace_id != self.workspace_id:
                    raise ValueError("relationship candidate crosses workspace ownership")
                if not set(outcome.candidate.paper_ids).issubset(self.paper_ids):
                    raise ValueError("relationship candidate exceeds operation paper scope")
        candidate_ids = [item.candidate_id for item in self.outcomes]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("relationship plan contains duplicate candidate outcomes")
        assignment_ids = [candidate.candidate_id for batch in self.batches for candidate in batch.candidates]
        if len(assignment_ids) != len(set(assignment_ids)):
            raise ValueError("relationship plan assigns a candidate more than once")
        if set(assignment_ids) != {item.candidate_id for item in self.outcomes if item.status == "prepared"}:
            raise ValueError("relationship plan assignments do not match prepared outcomes")
        if tuple(batch.batch_index for batch in self.batches) != tuple(range(len(self.batches))):
            raise ValueError("relationship plan batch indexes must match deterministic batch order")
        expected_assignments: set[tuple[int, str, str]] = set()
        for batch in self.batches:
            if (batch.workspace_id, batch.paper_ids) != (self.workspace_id, self.paper_ids):
                raise ValueError("relationship batch exceeds plan workspace or paper scope")
            if batch.manifest.capacity_limits != self.limits:
                raise ValueError("relationship batch capacity limits disagree with plan")
            if (
                batch.configuration_identity,
                batch.client_configuration_identity,
                batch.profile.identity,
                batch.accounting_policy.identity,
                batch.provider_id,
                batch.model_id,
                batch.workflow_identity,
            ) != (
                self.configuration_identity,
                self.client_configuration_identity,
                self.capability_profile_identity,
                self.accounting_policy_identity,
                self.provider_id,
                self.model_id,
                self.workflow_identity,
            ):
                raise ValueError("relationship plan mixes provider or model configurations across batches")
            for alias, candidate in zip(batch.relationship_aliases, batch.candidates, strict=True):
                expected_assignments.add((batch.batch_index, alias, candidate.candidate_id))
        seen_assignments: set[tuple[int, str, str]] = set()
        for outcome in self.outcomes:
            if outcome.status == "prepared":
                if outcome.batch_index is None or outcome.batch_index >= len(self.batches):
                    raise ValueError("prepared relationship outcome points to an invalid batch")
                batch = self.batches[outcome.batch_index]
                assignment = (outcome.batch_index, outcome.relationship_alias, outcome.candidate_id)
                if (
                    assignment in seen_assignments
                    or outcome.batch_identity != batch.batch_identity
                    or outcome.relationship_alias not in batch.relationship_aliases
                    or batch.candidates[batch.relationship_aliases.index(outcome.relationship_alias)] != outcome.candidate
                    or outcome.required_tokens != batch.accounting.total_token_reservation
                ):
                    raise ValueError("prepared relationship outcome disagrees with batch assignment")
                seen_assignments.add(assignment)
        if seen_assignments != expected_assignments:
            raise ValueError("relationship plan outcomes do not cover prepared batch assignments")
        prepared_count = len(seen_assignments)
        expected_status = (
            "prepared" if prepared_count == len(self.requests)
            else "failed" if prepared_count == 0
            else "partial"
        )
        if self.status != expected_status:
            raise ValueError("relationship plan status disagrees with prepared outcome counts")
        if self.planned_reservation != sum(item.accounting.total_token_reservation for item in self.batches):
            raise ValueError("relationship plan reservation does not match batches")
        if self.planned_reservation > self.aggregate_token_budget:
            raise ValueError("relationship plan exceeds aggregate token budget")
        if self.max_requests is not None and len(self.batches) > self.max_requests:
            raise ValueError("relationship plan exceeds maximum request count")
        if self.plan_identity != _digest(self.model_dump(mode="python", exclude={"plan_identity"})):
            raise ValueError("relationship plan identity mismatch")
        return self


def relationship_response_schema(evidence_aliases: tuple[str, ...], relationship_aliases: tuple[str, ...]) -> dict[str, object]:
    context_item = {"type": "object", "properties": {"dimension": {"enum": list(CONTEXT_DIMENSIONS)},
        "status": {"enum": ["comparable", "different", "unknown", "not_applicable"]},
        "reasoning": {"type": "string", "maxLength": 240},
        "evidence_aliases": {"type": "array", "items": {"enum": list(evidence_aliases)} }},
        "required": ["dimension", "status", "reasoning", "evidence_aliases"], "additionalProperties": False}
    decision = {"type": "object", "properties": {"relationship_alias": {"enum": list(relationship_aliases)},
        "verdict": {"enum": ["supported", "unsupported", "insufficient_evidence"]},
        "justification": {"type": "string", "minLength": 1, "maxLength": 240},
        "evidence_aliases": {"type": "array", "items": {"enum": list(evidence_aliases)}},
        "context": {"type": "array", "minItems": 7, "maxItems": 7, "items": context_item}},
        "required": ["relationship_alias", "verdict", "justification", "evidence_aliases", "context"], "additionalProperties": False}
    return {"type": "object", "properties": {"decisions": {"type": "array", "minItems": len(relationship_aliases),
        "maxItems": len(relationship_aliases), "items": decision}}, "required": ["decisions"], "additionalProperties": False}


def _relationship_prompt(candidates: tuple[RelationshipCandidate, ...], aliases: tuple[str, ...],
                         permissions: tuple[RelationshipEvidencePermission, ...]) -> str:
    records = []
    for alias, candidate in zip(aliases, candidates, strict=True):
        prem = []
        for permission in permissions:
            if permission.relationship_alias != alias:
                continue
            index = next(i for i, item in enumerate(candidate.premises) if item.result_id == permission.premise_result_id)
            source = candidate.premises[index]
            prem.append({"premise_alias": permission.premise_alias, "paper_alias": permission.paper_alias,
                "finding": source.finding, "conditions": source.conditions, "limitations": source.limitations,
                "evidence_basis": source.evidence_basis,
                "original_citation_sufficiency": source.original_citation_sufficiency,
                "permitted_evidence": {"original": permission.original_aliases,
                    "supplementary": permission.supplementary_aliases, "accepted_caption": permission.caption_aliases}})
        records.append({"relationship_alias": alias, "proposition": candidate.proposition.model_dump(mode="json"),
            "premises": prem})
    return ("Jointly assess each explicit proposed relationship and task, dataset, metric, baseline, method, "
        "experimental conditions, and scope. Use only the evidence aliases listed for that relationship and premise. "
        "Unknown is not evidence of difference or equivalence. Numerical differences alone do not establish superiority. "
        "Different methods do not automatically invalidate comparison. Return exactly one decision per relationship. "
        "Use concise justifications, no confidence scores, no hidden reasoning, and do not rewrite findings.\n" +
        json.dumps(records, ensure_ascii=False, separators=(",", ":")))


def _response_schema_for(batch_aliases: tuple[str, ...], manifest: PreparedEvidenceManifest):
    return relationship_response_schema(tuple(item.alias for item in manifest.aliases), batch_aliases)


def _validate_batch_contract(batch: PreparedRelationshipBatch) -> None:
    if not 1 <= len(batch.candidates) <= 15 or len(set(c.candidate_id for c in batch.candidates)) != len(batch.candidates):
        raise ValueError("relationship batch candidates must be unique and within the fifteen-decision limit")
    if len(set(batch.paper_ids)) != len(batch.paper_ids) or not (2 <= len(batch.paper_ids) <= 5):
        raise ValueError("relationship batch paper scope must contain two to five unique papers")
    expected_aliases = tuple(f"R{i}" for i in range(1, len(batch.candidates) + 1))
    if batch.relationship_aliases != expected_aliases:
        raise ValueError("relationship aliases do not match candidate order")
    checked_manifest = validate_prepared_manifest(batch.manifest)
    if (checked_manifest.scope.workspace_id, checked_manifest.scope.paper_ids) != (batch.workspace_id, batch.paper_ids):
        raise ValueError("relationship manifest is outside exact batch scope")
    permission_keys = [(p.relationship_alias, p.premise_result_id) for p in batch.permissions]
    if len(set(permission_keys)) != len(permission_keys):
        raise ValueError("relationship permissions contain duplicate premise assignments")
    manifest_link_set = set(checked_manifest.caption_links)
    for alias, candidate in zip(batch.relationship_aliases, batch.candidates, strict=True):
        if not set(candidate.paper_ids).issubset(batch.paper_ids):
            raise ValueError("relationship candidate exceeds batch paper scope")
        perms = [p for p in batch.permissions if p.relationship_alias == alias]
        if len(perms) != len(candidate.premises) or tuple(p.premise_result_id for p in perms) != tuple(p.result_id for p in candidate.premises):
            raise ValueError("relationship premise permission coverage differs from candidate")
        relation_index = batch.relationship_aliases.index(alias) + 1
        for premise_index, (permission, premise) in enumerate(zip(perms, candidate.premises, strict=True), 1):
            if permission.premise_alias != f"F{relation_index}_{premise_index}":
                raise ValueError("temporary premise aliases do not match relationship order")
            paper_ref = f"P{batch.paper_ids.index(premise.paper_id)+1}"
            if permission.paper_alias != paper_ref:
                raise ValueError("premise paper alias differs from manifest serializer attribution")
            alias_to_id = {item.alias: item.evidence_id for item in checked_manifest.aliases}
            expected_roles = (
                {b.evidence_id for b in premise.original_bindings},
                {b.evidence_id for b in premise.supplementary_bindings},
                {b.evidence_id for b in premise.caption_bindings},
            )
            actual_roles = tuple({alias_to_id[a] for a in role} for role in
                (permission.original_aliases, permission.supplementary_aliases, permission.caption_aliases))
            if actual_roles != expected_roles:
                raise ValueError("relationship premise aliases differ from canonical source permissions")
            if (permission.caption_relationships != premise.caption_relationships or
                    not set(permission.caption_relationships).issubset(manifest_link_set)):
                raise ValueError("relationship premise caption links differ from manifest links")
    expected_prompt = _relationship_prompt(batch.candidates, batch.relationship_aliases, batch.permissions)
    schema = _response_schema_for(batch.relationship_aliases, checked_manifest)
    if batch.workflow_identity != _relationship_workflow_identity():
        raise ValueError("relationship workflow identity mismatch")
    if batch.prompt_identity != _digest({"version": _PROMPT_VERSION, "prompt": expected_prompt}) or batch.schema_identity != _digest(schema):
        raise ValueError("relationship prompt or schema identity mismatch")
    expected_request = serialize_manifest_request(checked_manifest,
        selected_aliases=tuple(item.alias for item in checked_manifest.aliases), prompt=expected_prompt,
        settings=batch.request.settings, response_schema=schema)
    if expected_request != batch.request:
        raise ValueError("relationship inference request differs from exact manifest serialization")
    used_papers = {paper_id for candidate in batch.candidates for paper_id in candidate.paper_ids}
    expected_papers = tuple((f"P{i+1}", paper_id) for i, paper_id in enumerate(batch.paper_ids) if paper_id in used_papers)
    actual_papers = tuple((item.paper_ref, item.paper_id) for item in batch.request.paper_attributions)
    if actual_papers != expected_papers or batch.request.manifest_id != checked_manifest.manifest_id:
        raise ValueError("relationship request paper attributions or manifest identity are inconsistent")
    if batch.request.settings.model_id != batch.profile.model_id or batch.model_id != batch.profile.model_id:
        raise ValueError("relationship request model differs from registered capability profile")
    if (batch.accounting.request_identity != batch.request.request_identity or
        batch.accounting.payload_identity != batch.payload.payload_identity or
        batch.accounting.serialized_body != batch.payload.body or
        batch.accounting.capability_profile_identity != batch.profile.identity or
        batch.accounting.accounting_policy_identity != batch.accounting_policy.identity or
        batch.accounting.capacity_exceeded):
        raise ValueError("relationship payload or accounting binding is invalid")
    expected_accounting = account_payload(request_identity=batch.request.request_identity, payload=batch.payload,
        profile=batch.profile, policy=batch.accounting_policy)
    if expected_accounting != batch.accounting:
        raise ValueError("relationship accounting does not match exact payload and registered identities")
    config = _relationship_configuration_identity(
        client_configuration_identity=batch.client_configuration_identity,
        capability_profile_identity=batch.profile.identity,
        accounting_policy_identity=batch.accounting_policy.identity,
        settings=batch.request.settings,
    )
    if batch.configuration_identity != config:
        raise ValueError("relationship provider configuration identity mismatch")


def _strict_response_data(raw: str):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("relationship response must be nonblank JSON")
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    try:
        data = json.loads(raw, object_pairs_hook=pairs,
            parse_constant=lambda value: (_ for _ in ()).throw(ValueError("non-finite JSON constant")))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("relationship response is malformed JSON") from exc
    if not isinstance(data, dict):
        raise ValueError("relationship response must be a JSON object")
    # Use the established strict JSON parsing behavior so JSON arrays become tuple fields.
    return RelationshipResponse.model_validate_json(json.dumps(data, ensure_ascii=False, allow_nan=False))


def _reference_records(batch: PreparedRelationshipBatch, relationship_alias: str, evidence_aliases: tuple[str, ...]):
    if len(set(evidence_aliases)) != len(evidence_aliases):
        raise ValueError("relationship evidence aliases must be unique")
    relevant = [p for p in batch.permissions if p.relationship_alias == relationship_alias]
    alias_to_id = {item.alias: item.evidence_id for item in batch.manifest.aliases}
    source_by_id = {item.evidence.evidence_id: item.evidence for item in batch.manifest.sources}
    binding_by_id = {item.candidate.evidence_id: item.candidate for item in batch.manifest.candidate_bindings}
    refs = []
    for perm in relevant:
        orig_ids = {alias_to_id[a] for a in perm.original_aliases}
        supp_ids = {alias_to_id[a] for a in perm.supplementary_aliases}
        for alias in evidence_aliases:
            if alias not in perm.permitted_aliases:
                continue
            evidence_id = alias_to_id.get(alias)
            if evidence_id is None or evidence_id not in source_by_id or evidence_id not in binding_by_id:
                raise ValueError("relationship response references evidence outside authoritative sources")
            emitted_for_perm = 0
            if alias in perm.original_aliases:
                refs.append(
                    RelationshipEvidenceReference(
                        premise_result_id=perm.premise_result_id,
                        origin="original",
                        association="original_citation",
                        caption_for_evidence_ids=(),
                        evidence_alias=alias,
                        evidence_id=evidence_id,
                        evidence=source_by_id[evidence_id],
                        source_binding=binding_by_id[evidence_id],
                    )
                )
                emitted_for_perm += 1
            if alias in perm.supplementary_aliases:
                refs.append(
                    RelationshipEvidenceReference(
                        premise_result_id=perm.premise_result_id,
                        origin="supplementary",
                        association="supplementary_context",
                        caption_for_evidence_ids=(),
                        evidence_alias=alias,
                        evidence_id=evidence_id,
                        evidence=source_by_id[evidence_id],
                        source_binding=binding_by_id[evidence_id],
                    )
                )
                emitted_for_perm += 1
            if alias in perm.caption_aliases:
                targets = tuple(
                    sorted(
                        link.target_evidence_id
                        for link in perm.caption_relationships
                        if link.source_evidence_id == evidence_id
                    )
                )
                orig_targets = tuple(t for t in targets if t in orig_ids)
                supp_targets = tuple(t for t in targets if t in supp_ids and t not in orig_ids)
                if not orig_targets and not supp_targets:
                    raise ValueError("accepted caption lacks authoritative target provenance for premise")
                if orig_targets:
                    refs.append(
                        RelationshipEvidenceReference(
                            premise_result_id=perm.premise_result_id,
                            origin="original",
                            association="accepted_caption",
                            caption_for_evidence_ids=orig_targets,
                            evidence_alias=alias,
                            evidence_id=evidence_id,
                            evidence=source_by_id[evidence_id],
                            source_binding=binding_by_id[evidence_id],
                        )
                    )
                    emitted_for_perm += 1
                if supp_targets:
                    refs.append(
                        RelationshipEvidenceReference(
                            premise_result_id=perm.premise_result_id,
                            origin="supplementary",
                            association="accepted_caption",
                            caption_for_evidence_ids=supp_targets,
                            evidence_alias=alias,
                            evidence_id=evidence_id,
                            evidence=source_by_id[evidence_id],
                            source_binding=binding_by_id[evidence_id],
                        )
                    )
                    emitted_for_perm += 1
            if emitted_for_perm == 0:
                raise ValueError("relationship evidence reference assignment is incomplete")
    return tuple(refs)


def _withholding(candidate: RelationshipCandidate, decision: RelationshipDecisionResponse):
    if decision.verdict != "supported":
        return None
    context = {item.dimension: item for item in decision.context}
    material = set(candidate.proposition.material_dimensions)
    required = set()
    if candidate.proposition.kind == "superiority":
        required.update(("task", "dataset", "metric", "experimental_conditions", "scope"))
    elif candidate.proposition.kind == "contradiction":
        required.update(("task", "dataset", "metric", "experimental_conditions", "scope"))
        if "baseline" in material:
            required.add("baseline")
    elif candidate.proposition.kind == "agreement":
        required.update(material)
    for dimension in CONTEXT_DIMENSIONS:
        if dimension not in required:
            continue
        if context[dimension].status != "comparable":
            return f"supported {candidate.proposition.kind} requires established comparability for {dimension}"
    if candidate.proposition.kind == "superiority" and "baseline" in material and context["baseline"].status != "comparable":
        return "superiority requires an established comparable baseline for this proposition"
    if candidate.proposition.kind == "contextual_difference":
        if any(context[dimension].status != "different" for dimension in candidate.proposition.target_dimensions):
            return "contextual-difference proposition lacks an established difference in its named dimension"
    return None


def validate_relationship_response(raw: str, batch: PreparedRelationshipBatch) -> ValidatedRelationshipBatch:
    """Validate exact batch coverage and return canonical, provenance-bound assessments."""
    checked = PreparedRelationshipBatch.model_validate(batch.model_dump(mode="python"))
    response = _strict_response_data(raw)
    actual = tuple(item.relationship_alias for item in response.decisions)
    if len(set(actual)) != len(actual) or set(actual) != set(checked.relationship_aliases):
        raise ValueError("relationship response must cover each prepared relationship exactly once")
    ordered = sorted(response.decisions, key=lambda item: checked.relationship_aliases.index(item.relationship_alias))
    assessments = []
    for relationship_alias, candidate, decision in zip(checked.relationship_aliases, checked.candidates, ordered, strict=True):
        if not decision.justification.strip():
            raise ValueError("relationship verdict justification must be nonblank")
        if len(set(decision.evidence_aliases)) != len(decision.evidence_aliases):
            raise ValueError("relationship verdict evidence aliases must be unique")
        dims = tuple(item.dimension for item in decision.context)
        if len(set(dims)) != 7 or set(dims) != set(CONTEXT_DIMENSIONS):
            raise ValueError("relationship response must contain each context dimension exactly once")
        all_aliases = {item.alias for item in checked.manifest.aliases}
        relevant = [p for p in checked.permissions if p.relationship_alias == relationship_alias]
        by_premise = {p.premise_result_id: set(p.permitted_aliases) for p in relevant}
        all_permitted = set().union(*by_premise.values())
        for aliases in (decision.evidence_aliases, *(item.evidence_aliases for item in decision.context)):
            if len(set(aliases)) != len(aliases):
                raise ValueError("evidence alias references must be unique")
            if set(aliases) - all_aliases or set(aliases) - all_permitted:
                raise ValueError("response references unsent or cross-relationship evidence")
        if decision.verdict == "insufficient_evidence":
            if decision.evidence_aliases:
                raise ValueError("insufficient relationship verdict must be evidence-free")
        else:
            if not decision.evidence_aliases or any(not (set(decision.evidence_aliases) & aliases) for aliases in by_premise.values()):
                raise ValueError("supported and unsupported relationships require applicable evidence from every premise")
        canonical_verdict_refs = _reference_records(checked, relationship_alias, decision.evidence_aliases)
        contexts = []
        for item in sorted(decision.context, key=lambda x: CONTEXT_DIMENSIONS.index(x.dimension)):
            if item.status in ("comparable", "different"):
                if not item.reasoning.strip() or not item.evidence_aliases:
                    raise ValueError("established context requires concise reasoning and evidence")
                if any(not (set(item.evidence_aliases) & aliases) for aliases in by_premise.values()):
                    raise ValueError("established context must cite applicable evidence for each premise")
            if item.status == "not_applicable" and not item.reasoning.strip():
                raise ValueError("not-applicable context requires justification")
            if item.status == "unknown" and item.evidence_aliases:
                raise ValueError("unknown context assessment cannot cite evidence as an established comparison")
            refs = _reference_records(checked, relationship_alias, item.evidence_aliases)
            contexts.append(ValidatedContextAssessment(dimension=item.dimension, status=item.status,
                reasoning=item.reasoning, evidence=refs))
        withholding_reason = _withholding(candidate, decision)
        withheld = decision.verdict == "supported" and withholding_reason is not None
        values = dict(contract_version="multimodal-relationship-assessment-v1", batch_identity=checked.batch_identity,
            candidate=candidate, verdict=decision.verdict,
            justification=decision.justification, evidence=canonical_verdict_refs, context=tuple(contexts),
            withheld=withheld, withholding_reason=withholding_reason,
            eligible_supported=(decision.verdict == "supported" and not withheld))
        assessments.append(ValidatedRelationshipAssessment(decision_identity=_digest(values), **values))
    batch_values = dict(contract_version="multimodal-relationship-assessment-batch-v1",
        batch_identity=checked.batch_identity, assessments=tuple(assessments))
    return ValidatedRelationshipBatch(assessment_identity=_digest(batch_values), **batch_values)


def _manifest_from_contexts(repository, workspace_id: str, paper_ids: tuple[str, ...],
                            candidates: tuple[RelationshipCandidate, ...], contexts: dict[str, object],
                            limits: CapacityLimits):
    binding_by_id = {}
    parent_source_by_id = {}
    needed_by_premise = {}
    required_modalities: dict[str, set[str]] = {}
    available_modalities: dict[str, set[str]] = {}
    for candidate in candidates:
        for premise in candidate.premises:
            context = contexts[premise.result_id]
            batch = context.batch
            permission = context.permission
            if (context.claim.candidate.candidate_id, context.claim.decision.decision_id,
                batch.batch_identity, _digest(permission)) != (premise.candidate_id, premise.decision_id,
                premise.parent_batch_identity, premise.permission_identity):
                raise ValueError("relationship candidate premise differs from authoritative reopened verdict")
            expected_binding_groups = (tuple(premise.original_bindings), tuple(premise.supplementary_bindings),
                tuple(premise.caption_bindings))
            actual_binding_groups = tuple(tuple({item.candidate.evidence_id: item.candidate for item in batch.manifest.candidate_bindings
                if item.candidate.evidence_id in ids}[eid] for eid in ids)
                for ids in (permission.cited_evidence_ids, permission.supplementary_evidence_ids, permission.accepted_caption_ids))
            if (expected_binding_groups != actual_binding_groups or
                    premise.caption_relationships != permission.caption_relationships or
                    premise.parent_manifest_id != batch.manifest.manifest_id):
                raise ValueError("relationship premise bindings differ from its exact verification manifest")
            permitted_ids = set(permission.permitted_evidence_ids)
            manifest_bindings = {item.candidate.evidence_id: item.candidate for item in batch.manifest.candidate_bindings}
            manifest_sources = {item.evidence.evidence_id: item for item in batch.manifest.sources}
            if not permitted_ids.issubset(manifest_bindings) or not permitted_ids.issubset(manifest_sources):
                raise ValueError("supported premise permission references evidence outside its authoritative stage manifest")
            local = {}
            for evidence_id in permission.permitted_evidence_ids:
                binding = manifest_bindings[evidence_id]
                source = manifest_sources[evidence_id]
                if source.binding != binding or source.workspace_id != workspace_id:
                    raise ValueError("premise evidence conflicts with its authoritative manifest binding")
                if evidence_id in binding_by_id and (binding_by_id[evidence_id] != binding or parent_source_by_id[evidence_id].evidence != source.evidence):
                    raise ValueError("conflicting canonical source bindings across supported premises")
                binding_by_id[evidence_id] = binding
                parent_source_by_id[evidence_id] = source
                local[evidence_id] = binding
            needed_by_premise[premise.result_id] = (permission, batch.manifest, local)
            original_reps = {r.evidence_id: set() for r in batch.manifest.representations}
            for rep in batch.manifest.representations:
                original_reps.setdefault(rep.evidence_id, set()).add(rep.modality)
            for evidence_id in permission.permitted_evidence_ids:
                required_modalities.setdefault(evidence_id, set()).update(original_reps.get(evidence_id, set()))
                evidence = parent_source_by_id[evidence_id].evidence
                if isinstance(evidence, TableEvidence):
                    available_modalities[evidence_id] = set(({"table_cells"} if evidence.cells and any(c.text.strip() for c in evidence.cells) else set()) |
                        ({"image"} if evidence.crop is not None else set()))
    selected_bindings = tuple(binding_by_id.values())
    modes = {"both": {"table_cells", "image"}, "crop": {"image"}, "cells": {"table_cells"}}
    table_ids = tuple(sorted(eid for eid, source in parent_source_by_id.items() if isinstance(source.evidence, TableEvidence)))
    compatible_modes = [mode for mode in ("both", "crop", "cells") if all(
        required_modalities.get(eid, set()).issubset(modes[mode]) and modes[mode].issubset(available_modalities.get(eid, set()))
        for eid in table_ids)]
    if table_ids and not compatible_modes:
        return None, "incompatible_table_policies", "persisted verified table representations have no common available policy", {}
    requirements = AssemblyRequirements(table_mode=compatible_modes[0] if compatible_modes else "both", require_figure_crop=True)
    scope = ResearchScope(workspace_id=workspace_id, paper_ids=paper_ids)
    resolved = resolve_candidates(repository, scope, selected_bindings)
    assembly = assemble_representations(repository, resolved, requirements)
    manifest = prepare_manifest(repository, scope, resolved, assembly, requirements, limits)
    manifest = validate_prepared_manifest(manifest)
    if manifest.exclusions:
        return None, "representation_limited", "required original or supplementary representation is unavailable", {}
    if manifest.capacity_exclusions:
        return None, "capacity_limited", "manifest representation or byte capacity exceeded", {}
    alias_by_id = {item.evidence_id: item.alias for item in manifest.aliases}
    manifest_links = set(manifest.caption_links)
    relation_premises = {}
    for candidate_index, candidate in enumerate(candidates, 1):
        rel_alias = f"R{candidate_index}"
        for premise_index, premise in enumerate(candidate.premises, 1):
            permission, _source_manifest, _local_bindings = needed_by_premise[premise.result_id]
            direct_original = set(permission.cited_evidence_ids)
            supplementary = set(permission.supplementary_evidence_ids)
            captions = set(permission.accepted_caption_ids)
            if set(permission.permitted_evidence_ids) != direct_original | supplementary | captions:
                raise ValueError("authoritative premise permission roles do not cover exact permitted evidence")
            if not set(permission.caption_relationships).issubset(manifest_links):
                raise ValueError("fresh relationship manifest omitted an accepted caption relationship")
            aliases = lambda ids: tuple(sorted(alias_by_id[eid] for eid in ids if eid in alias_by_id))
            permitted = aliases(set(permission.permitted_evidence_ids))
            if len(permitted) != len(permission.permitted_evidence_ids):
                raise ValueError("fresh relationship manifest omitted a required premise representation")
            relation_premises[(rel_alias, premise.result_id)] = dict(relationship_alias=rel_alias,
                premise_alias=f"F{candidate_index}_{premise_index}", premise_result_id=premise.result_id,
                paper_alias=f"P{paper_ids.index(premise.paper_id)+1}", original_aliases=aliases(direct_original),
                supplementary_aliases=aliases(supplementary), caption_aliases=aliases(captions),
                caption_relationships=permission.caption_relationships,
                permitted_aliases=permitted)
    return manifest, "prepared", None, relation_premises


def _prepare_batch(persistence, workspace_id: str, paper_ids: tuple[str, ...],
                   candidates: tuple[RelationshipCandidate, ...], contexts: dict[str, object],
                   registration, limits: CapacityLimits, batch_index: int):
    if not 1 <= len(candidates) <= 15:
        return None, "capacity_limited", "relationship batch must contain one to fifteen decisions"
    if len(set(paper_ids)) != len(paper_ids) or not (2 <= len(paper_ids) <= 5):
        return None, "preparation_failed", "relationship operation paper scope must contain two to five unique papers"
    if any(not set(candidate.paper_ids).issubset(paper_ids) for candidate in candidates):
        return None, "preparation_failed", "relationship candidate exceeds operation paper scope"
    settings, profile, policy, config_identity = _validate_relationship_registration(registration)
    try:
        manifest, status, reason, permission_values = _manifest_from_contexts(persistence.repository, workspace_id,
            paper_ids, candidates, contexts, limits)
    except Exception as exc:
        return None, "preparation_failed", f"authoritative evidence preparation failed: {type(exc).__name__}"
    if status != "prepared":
        return None, status, reason
    aliases = tuple(f"R{i}" for i in range(1, len(candidates)+1))
    permissions = tuple(RelationshipEvidencePermission(**permission_values[(alias, premise.result_id)])
        for alias, candidate in zip(aliases, candidates, strict=True) for premise in candidate.premises)
    prompt = _relationship_prompt(candidates, aliases, permissions)
    schema = _response_schema_for(aliases, manifest)
    try:
        request = serialize_manifest_request(manifest, selected_aliases=tuple(item.alias for item in manifest.aliases),
            prompt=prompt, settings=settings, response_schema=schema)
        payload = registration.prepare_payload(request)
        accounting = registration.verify_request_accounting(request, payload, account_payload(
            request_identity=request.request_identity, payload=payload, profile=profile, policy=policy))
    except Exception as exc:
        return None, "preparation_failed", f"typed Groq payload preparation failed: {type(exc).__name__}"
    if accounting.capacity_exceeded:
        return None, "capacity_limited", ",".join(accounting.capacity_exceeded)
    values = dict(batch_index=batch_index, workspace_id=workspace_id, paper_ids=paper_ids, candidates=candidates,
        relationship_aliases=aliases, permissions=permissions, manifest=manifest, request=request, payload=payload,
        accounting=accounting, profile=profile, accounting_policy=policy,
        provider_id=registration.provider_id, model_id=registration.model_id,
        client_configuration_identity=registration.configuration_identity, configuration_identity=config_identity,
        workflow_identity=_relationship_workflow_identity(),
        prompt_identity=_digest({"version": _PROMPT_VERSION, "prompt": prompt}), schema_identity=_digest(schema))
    return PreparedRelationshipBatch(**values, batch_identity=_digest({
        "contract_version": "multimodal-relationship-batch-v1", **values})), "prepared", None


def _open_relationship_candidate(persistence, workspace_id: str, input_candidate: RelationshipCandidateInput,
                                 contexts: dict[str, object]):
    from scholarlens.core.claim_verification import _digest as claim_digest
    premise_records = []
    for result_id in input_candidate.premise_result_ids:
        context = contexts[result_id]
        claim = context.claim
        if claim.workspace_id != workspace_id or claim.decision.verdict != "supported" or claim.semantic_verification != "supported":
            raise ValueError("relationship premise is not authoritatively supported")
        bindings = {item.candidate.evidence_id: item.candidate for item in context.batch.manifest.candidate_bindings}
        premise_records.append(RelationshipPremise(result_id=result_id, candidate_id=claim.candidate.candidate_id,
            decision_id=claim.decision.decision_id, paper_id=claim.candidate.paper_id,
            finding=claim.candidate.original_text, conditions=claim.candidate.scientific_conditions,
            limitations=claim.candidate.relevant_limitations, evidence_basis=claim.decision.evidence_basis,
            original_citation_sufficiency=claim.decision.original_citation_sufficiency,
            parent_batch_identity=context.batch.batch_identity, parent_manifest_id=context.batch.manifest.manifest_id,
            permission_identity=claim_digest(context.permission),
            original_bindings=tuple(bindings[eid] for eid in context.permission.cited_evidence_ids),
            supplementary_bindings=tuple(bindings[eid] for eid in context.permission.supplementary_evidence_ids),
            caption_bindings=tuple(bindings[eid] for eid in context.permission.accepted_caption_ids),
            caption_relationships=context.permission.caption_relationships))
    if len({item.paper_id for item in premise_records}) != len(premise_records):
        raise ValueError("relationship premises must come from distinct papers")
    return RelationshipCandidate.build(workspace_id, input_candidate.proposition, tuple(premise_records))


def plan_relationship_batches(*, persistence, workspace_id: str, candidates: tuple[RelationshipCandidateInput, ...],
    configuration_identity: str, scheduler: ResearchInferenceScheduler, limits: CapacityLimits,
    aggregate_token_budget: int, max_requests: int | None = None,
    paper_ids: tuple[str, ...] | None = None) -> RelationshipPlan:
    """Authoritatively reopen premises, greedily pack explicit relationships, and account exact Groq payloads."""
    from scholarlens.core.verification_workflow import open_supported_verification_premise_context
    if not candidates or aggregate_token_budget < 1 or (max_requests is not None and max_requests < 1):
        raise ValueError("relationship candidates and positive aggregate capacity are required")
    limits = CapacityLimits.model_validate(limits.model_dump(mode="python"))
    checked_inputs = tuple(RelationshipCandidateInput.model_validate(item.model_dump(mode="python")) for item in candidates)
    candidate_input_ids = [_digest(item) for item in checked_inputs]
    if len(set(candidate_input_ids)) != len(candidate_input_ids):
        raise ValueError("relationship planning inputs must be unique")
    explicit_scope = paper_ids is not None
    selected_papers: tuple[str, ...] | None = None
    if paper_ids is not None:
        if (not isinstance(paper_ids, tuple) or len(set(paper_ids)) != len(paper_ids) or
                any(not isinstance(p, str) or not p.strip() for p in paper_ids) or
                not (2 <= len(paper_ids) <= 5)):
            raise ValueError("relationship operation paper scope must contain two to five unique papers")
        selected_papers = paper_ids
    registration = scheduler.registered_client(configuration_identity)
    _settings, profile, policy, config_identity = _validate_relationship_registration(registration)
    premise_ids = tuple(dict.fromkeys(rid for candidate in checked_inputs for rid in candidate.premise_result_ids))
    contexts = {}
    context_errors = {}
    for rid in premise_ids:
        try:
            contexts[rid] = open_supported_verification_premise_context(persistence, workspace_id, rid)
        except Exception as exc:
            context_errors[rid] = f"supported premise reopening failed: {type(exc).__name__}"
            continue
        if selected_papers is not None and contexts[rid].claim.candidate.paper_id not in selected_papers:
            raise ValueError("relationship premise is outside selected paper scope")
    built = []
    input_by_candidate_id: dict[str, RelationshipCandidateInput] = {}
    failed_input_outcomes: dict[str, PlannedRelationshipOutcome] = {}
    for input_id, item in zip(candidate_input_ids, checked_inputs, strict=True):
        if any(rid in context_errors for rid in item.premise_result_ids):
            failed_input_outcomes[input_id] = PlannedRelationshipOutcome(
                request=item, candidate_id=input_id, candidate=None, status="preparation_failed",
                reason=next(context_errors[rid] for rid in item.premise_result_ids if rid in context_errors))
            continue
        try:
            relationship_candidate = _open_relationship_candidate(persistence, workspace_id, item, contexts)
        except Exception as exc:
            failed_input_outcomes[input_id] = PlannedRelationshipOutcome(
                request=item, candidate_id=input_id, candidate=None, status="preparation_failed",
                reason=f"candidate validation failed: {type(exc).__name__}")
            continue
        built.append(relationship_candidate)
        input_by_candidate_id[relationship_candidate.candidate_id] = item
    built = tuple(built)
    derived_papers = tuple(dict.fromkeys(p for candidate in built for p in candidate.paper_ids))
    if selected_papers is None:
        if len(derived_papers) > 5:
            raise ValueError("relationship operation paper scope cannot exceed five papers")
        if built and len(derived_papers) < 2:
            raise ValueError("relationship operation requires at least two distinct papers")
        scope_papers = derived_papers
    else:
        scope_papers = selected_papers

    prepared_batches: list[PreparedRelationshipBatch] = []
    outcomes: dict[str, PlannedRelationshipOutcome] = {}
    pending: list[RelationshipCandidate] = []
    reserved = 0

    def _record_prepared(batch: PreparedRelationshipBatch, batch_candidates: list[RelationshipCandidate] | tuple[RelationshipCandidate, ...]) -> None:
        nonlocal reserved
        prepared_batches.append(batch)
        reserved += batch.accounting.total_token_reservation
        for alias, candidate in zip(batch.relationship_aliases, batch_candidates, strict=True):
            outcomes[candidate.candidate_id] = PlannedRelationshipOutcome(
                request=input_by_candidate_id[candidate.candidate_id],
                candidate_id=candidate.candidate_id,
                candidate=candidate,
                status="prepared",
                batch_index=batch.batch_index,
                batch_identity=batch.batch_identity,
                relationship_alias=alias,
                required_tokens=batch.accounting.total_token_reservation,
            )

    def _record_unprepared(candidate: RelationshipCandidate, status: RelationshipPlanningStatus, reason: str | None,
                           required_tokens: int | None = None) -> None:
        outcomes[candidate.candidate_id] = PlannedRelationshipOutcome(
            request=input_by_candidate_id[candidate.candidate_id],
            candidate_id=candidate.candidate_id,
            candidate=candidate,
            status=status,
            required_tokens=required_tokens,
            reason=reason,
        )

    def _flush_individually(items: list[RelationshipCandidate]) -> None:
        for candidate in items:
            one, one_status, one_reason = _prepare_batch(persistence, workspace_id, scope_papers, (candidate,),
                contexts, registration, limits, len(prepared_batches))
            if one is None:
                _record_unprepared(candidate, one_status, one_reason)
            elif reserved + one.accounting.total_token_reservation > aggregate_token_budget:
                _record_unprepared(candidate, "budget_limited", "aggregate token budget exceeded",
                    required_tokens=one.accounting.total_token_reservation)
            elif max_requests is not None and len(prepared_batches) >= max_requests:
                _record_unprepared(candidate, "request_limit", "maximum prepared request count reached",
                    required_tokens=one.accounting.total_token_reservation)
            else:
                _record_prepared(one, (candidate,))

    def flush_pending():
        nonlocal pending
        if not pending:
            return
        batch, status, reason = _prepare_batch(persistence, workspace_id, scope_papers, tuple(pending), contexts,
            registration, limits, len(prepared_batches))
        if batch is None:
            retry = list(pending)
            pending = []
            if len(retry) > 1:
                _flush_individually(retry)
            else:
                _record_unprepared(retry[0], status, reason)
            return
        if reserved + batch.accounting.total_token_reservation > aggregate_token_budget:
            retry = list(pending)
            pending = []
            if len(retry) > 1:
                _flush_individually(retry)
            else:
                _record_unprepared(retry[0], "budget_limited", "aggregate token budget exceeded",
                    required_tokens=batch.accounting.total_token_reservation)
            return
        if max_requests is not None and len(prepared_batches) >= max_requests:
            for candidate in pending:
                _record_unprepared(candidate, "request_limit", "maximum prepared request count reached")
            pending = []
            return
        _record_prepared(batch, pending)
        pending = []

    for candidate in built:
        if len(pending) >= 15:
            flush_pending()
        trial = tuple((*pending, candidate))
        batch, status, reason = _prepare_batch(persistence, workspace_id, scope_papers, trial, contexts,
            registration, limits, len(prepared_batches))
        if batch is None:
            if pending:
                flush_pending()
                if candidate.candidate_id in outcomes:
                    continue
                singleton, singleton_status, singleton_reason = _prepare_batch(persistence, workspace_id, scope_papers,
                    (candidate,), contexts, registration, limits, len(prepared_batches))
                if singleton is None:
                    _record_unprepared(candidate, singleton_status, singleton_reason)
                else:
                    pending = [candidate]
            else:
                _record_unprepared(candidate, status, reason)
        else:
            pending.append(candidate)
    flush_pending()
    # Candidate IDs bind full authoritative provenance, unlike caller supplied object hashes.
    ordered_outcomes = tuple(
        failed_input_outcomes[input_id] if input_id in failed_input_outcomes
        else outcomes[next(candidate.candidate_id for candidate in built if input_by_candidate_id[candidate.candidate_id] == item)]
        for input_id, item in zip(candidate_input_ids, checked_inputs, strict=True)
    )
    prepared_count = sum(1 for item in ordered_outcomes if item.status == "prepared")
    plan_status: Literal["prepared", "partial", "failed"] = (
        "prepared" if prepared_count == len(checked_inputs)
        else "failed" if prepared_count == 0
        else "partial"
    )
    values = dict(
        status=plan_status,
        workspace_id=workspace_id,
        paper_ids=scope_papers,
        explicit_paper_scope=explicit_scope,
        requests=checked_inputs,
        outcomes=ordered_outcomes,
        batches=tuple(prepared_batches),
        limits=limits,
        configuration_identity=config_identity,
        client_configuration_identity=registration.configuration_identity,
        capability_profile_identity=profile.identity,
        accounting_policy_identity=policy.identity,
        provider_id=registration.provider_id,
        model_id=registration.model_id,
        workflow_identity=_relationship_workflow_identity(),
        aggregate_token_budget=aggregate_token_budget,
        max_requests=max_requests,
        planned_reservation=reserved,
    )
    return RelationshipPlan(**values, plan_identity=_digest({"contract_version": "multimodal-relationship-plan-v2", **values}))


def revalidate_relationship_batch(*, persistence, batch: PreparedRelationshipBatch,
    scheduler: ResearchInferenceScheduler) -> PreparedRelationshipBatch:
    """Reopen every exact premise and rebuild the batch before any later consent or dispatch step."""
    from scholarlens.core.verification_workflow import open_supported_verification_premise_context
    checked = PreparedRelationshipBatch.model_validate(batch.model_dump(mode="python"))
    registration = scheduler.registered_client(checked.client_configuration_identity)
    premise_ids = tuple(dict.fromkeys(p.result_id for candidate in checked.candidates for p in candidate.premises))
    contexts = {rid: open_supported_verification_premise_context(persistence, checked.workspace_id, rid) for rid in premise_ids}
    rebuilt_candidates = []
    for candidate in checked.candidates:
        source = RelationshipCandidateInput(premise_result_ids=tuple(p.result_id for p in candidate.premises),
            proposition=candidate.proposition)
        rebuilt_candidates.append(_open_relationship_candidate(persistence, checked.workspace_id, source, contexts))
    rebuilt, status, reason = _prepare_batch(persistence, checked.workspace_id, checked.paper_ids,
        tuple(rebuilt_candidates), contexts, registration, checked.manifest.capacity_limits, checked.batch_index)
    if status != "prepared" or rebuilt != checked:
        raise ValueError(f"relationship batch failed authoritative revalidation: {status}: {reason or 'identity mismatch'}")
    return rebuilt


def revalidate_relationship_plan(*, persistence, plan: RelationshipPlan,
    scheduler: ResearchInferenceScheduler) -> RelationshipPlan:
    """Authoritatively reopen premises and replay full whole-plan preparation before consent or authorization."""
    checked = RelationshipPlan.model_validate(plan.model_dump(mode="python"))
    registration = scheduler.registered_client(checked.client_configuration_identity)
    settings, profile, policy, config_identity = _validate_relationship_registration(registration)
    if (
        config_identity != checked.configuration_identity
        or registration.provider_id != checked.provider_id
        or registration.model_id != checked.model_id
        or profile.identity != checked.capability_profile_identity
        or policy.identity != checked.accounting_policy_identity
        or any(batch.request.settings != settings for batch in checked.batches)
    ):
        raise ValueError("relationship plan configuration disagrees with scheduler's registered client")
    rebuilt = plan_relationship_batches(
        persistence=persistence,
        workspace_id=checked.workspace_id,
        candidates=checked.requests,
        configuration_identity=checked.client_configuration_identity,
        scheduler=scheduler,
        limits=checked.limits,
        aggregate_token_budget=checked.aggregate_token_budget,
        max_requests=checked.max_requests,
        paper_ids=checked.paper_ids if checked.explicit_paper_scope else None,
    )
    if rebuilt != checked or rebuilt.plan_identity != checked.plan_identity:
        raise ValueError("relationship plan failed authoritative whole-plan revalidation")
    return rebuilt
