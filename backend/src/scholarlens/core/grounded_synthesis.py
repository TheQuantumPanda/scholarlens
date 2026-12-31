"""Strict Phase 6C.4 grounded synthesis candidate contracts.

This contract deliberately stops at an explicitly unverified candidate. It does
not assign consensus, disagreement, or scientific verification outcomes.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Literal, Protocol

from pydantic import Field, ValidationError, model_validator

from scholarlens.core.accounting import (PreparedOutboundPayload, RequestAccounting, account_payload,
    accounting_identity)
from scholarlens.core.evidence import CanonicalEvidence, StrictRecord
from scholarlens.core.inference import (PreparedInferenceRequest, serialize_manifest_request,
    constrain_schema_string_enums, serialize_text_only_manifest_request)
from scholarlens.core.research_evidence import (AssemblyRequirements, CapacityLimits, PreparedEvidenceManifest,
    ResearchScope, assemble_representations, prepare_manifest, resolve_candidates,
    validate_prepared_manifest)
from scholarlens.core.research_retrieval import (ResearchIndexBinding, ResearchOrchestrationResult,
    ResearchQueryRetrieval, ResearchRetrievalRequest, QueryCoverage, orchestrate_research_retrieval,
    ResearchRetrievalIntegrityError)
from scholarlens.core.research_scheduler import validate_authoritative_manifest, validate_authoritative_request
from scholarlens.core.research_evidence import EvidenceCandidate
from scholarlens.core.research_scheduler import (ConsentConfirmation, OperationAuthorization,
    ResearchInferenceScheduler, StagePermission, manifest_permissions)
from scholarlens.storage.research import (PersistenceValidationError, ResearchPersistence,
    ResearchPersistenceConflict, ResearchResultContract, ResearchResultDependency,
    ResearchResultProvenance)
from scholarlens.storage.repository import NotFoundError

SYNTHESIS_CONTRACT_VERSION = "grounded-synthesis-v1"
SYNTHESIS_PROMPT_VERSION = "grounded-synthesis-prompt-v2"
ASPECTS = (
    ("research_problem_contributions", "Research problem and contributions"),
    ("methodology", "Methodology"),
    ("evaluation_results", "Evaluation and results"),
    ("limitations", "Limitations"),
    ("research_gaps_future_directions", "Research gaps and future directions"),
)
ASPECT_IDS = tuple(item[0] for item in ASPECTS)
DIMENSIONS = ("task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope")
MAX_FINDINGS_PER_SLOT = 5
MAX_RELATIONSHIPS = 15
SYNTHESIS_STAGE = "grounded_synthesis"
SYNTHESIS_WORKFLOW_VERSION = "grounded-synthesis-workflow-v1"


class SynthesisCoverage(StrictRecord):
    aspect_id: str
    paper_id: str
    retrieved_count: int = Field(ge=0)
    status: Literal["hits", "empty"]

    @model_validator(mode="after")
    def count_matches_status(self):
        if (self.status == "empty") != (self.retrieved_count == 0):
            raise ValueError("synthesis coverage status must match its retrieval count")
        return self


class SynthesisResponseValidationError(ValueError):
    """Expected provider response structure or manifest-reference validation failure."""


class GroundedSynthesisExecutionPlan(StrictRecord):
    preparation: "GroundedSynthesisPreparation"
    reservation_limit: int = Field(ge=1)
    authorization_expires_at: float
    execution_binding: str | None = None
    plan_identity: str

    @model_validator(mode="after")
    def validate_plan_identity(self):
        if self.preparation.status != "prepared" or self.preparation.accounting is None:
            raise ValueError("only prepared synthesis can become an execution plan")
        if self.plan_identity != digest(self.model_dump(mode="python", exclude={"plan_identity"})):
            raise ValueError("synthesis execution plan identity mismatch")
        return self


class SynthesisConsentGrant(StrictRecord):
    plan_identity: str
    authorization_identity: str
    receipt_id: str = Field(min_length=16)
    reserved_tokens: int = Field(ge=1)


class SynthesisConsentBoundary(Protocol):
    async def confirm_exact_synthesis(self, plan: GroundedSynthesisExecutionPlan,
            authorization: OperationAuthorization) -> SynthesisConsentGrant | None: ...


class GroundedSynthesisResult(StrictRecord):
    status: Literal["prepared", "synthesized", "invalid_response", "cancelled", "execution_failed",
        "outcome_unknown", "rate_limited", "not_attempted"]
    request: "SynthesisRequest"
    candidate: "GroundedSynthesisCandidate | None" = None
    result_id: str | None = None
    operation_id: str | None = None
    attempt_id: str | None = None
    manifest_id: str | None = None
    reason: str | None = None


class GroundedSynthesisPreparation(StrictRecord):
    """Immutable local preparation artifact; it has no dispatch or persistence behavior."""
    request_input: SynthesisRequest
    top_k_per_paper: int = Field(default=5, ge=1)
    preparation_reservation_limit: int = Field(ge=1)
    retrieval: ResearchOrchestrationResult | None = None
    coverage: tuple[SynthesisCoverage, ...] = ()
    manifest: PreparedEvidenceManifest | None = None
    inference_request: PreparedInferenceRequest | None = None
    payload: PreparedOutboundPayload | None = None
    accounting: RequestAccounting | None = None
    status: Literal["prepared", "insufficient_evidence", "representation_limited", "capacity_limited", "budget_limited"]
    retrieval_gaps: tuple[str, ...] = ()
    representation_exclusions: tuple[str, ...] = ()
    capacity_exclusions: tuple[str, ...] = ()
    capacity_reasons: tuple[str, ...] = ()
    input_identity: str
    source_snapshot_ids: tuple[str, ...] = ()
    retrieval_configuration_identity: str
    evidence_manifest_identity: str | None = None
    model_settings_identity: str
    configuration_identity: str
    client_configuration_identity: str
    capability_profile_identity: str
    accounting_policy_identity: str
    prompt_identity: str
    schema_identity: str
    contract_version: str = SYNTHESIS_CONTRACT_VERSION
    prompt_version: str = SYNTHESIS_PROMPT_VERSION

    @model_validator(mode="after")
    def consistent_preparation(self):
        if self.status == "prepared" and any(x is None for x in
                (self.manifest, self.inference_request, self.payload, self.accounting)):
            raise ValueError("prepared synthesis requires a manifest, typed request, payload and accounting")
        if self.inference_request and (self.manifest is None or self.inference_request.manifest_id != self.manifest.manifest_id):
            raise ValueError("synthesis request must bind its exact evidence manifest")
        return self


class SynthesisContinuationDescriptor(StrictRecord):
    version: Literal["grounded-synthesis-continuation-v1"] = "grounded-synthesis-continuation-v1"
    plan_identity: str
    request_input: SynthesisRequest
    coverage: tuple[SynthesisCoverage, ...]
    index_bindings: tuple[ResearchIndexBinding, ...]
    top_k_per_paper: int = Field(ge=1)
    retrieval_configuration_identity: str
    input_identity: str
    source_snapshot_ids: tuple[str, ...]
    evidence_manifest_identity: str
    model_settings_identity: str
    configuration_identity: str
    client_configuration_identity: str
    capability_profile_identity: str
    accounting_policy_identity: str
    prompt_identity: str
    schema_identity: str
    reservation_limit: int = Field(ge=1)
    preparation_reservation_limit: int = Field(ge=1)
    representation_exclusions: tuple[str, ...]
    capacity_exclusions: tuple[str, ...]
    retrieval_gaps: tuple[str, ...]


class GroundedSynthesisWorkflow:
    """Consent-backed synthesis execution and schema-v9 durable result recovery."""

    def __init__(self, *, repository, scheduler: ResearchInferenceScheduler,
                 consent: SynthesisConsentBoundary, persistence: ResearchPersistence | None = None,
                 utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 0.0,
                 authorization_transform=None):
        if not scheduler.uses_consent_provider(consent):
            raise ValueError("synthesis consent boundary must also be the scheduler consent provider")
        self.repository, self.scheduler, self.consent = repository, scheduler, consent
        self.persistence = persistence or ResearchPersistence(repository)
        self.utc_now, self.monotonic = utc_now, monotonic
        self.authorization_transform = authorization_transform
        self._execution_lock = asyncio.Lock()

    def execution_plan(self, preparation: GroundedSynthesisPreparation, *, reservation_limit: int,
                       authorization_expires_at: float, execution_binding: str | None = None) -> GroundedSynthesisExecutionPlan:
        preparation = GroundedSynthesisPreparation.model_validate(preparation.model_dump(mode="python"))
        if (preparation.status != "prepared" or reservation_limit < 1 or preparation.accounting is None or
                reservation_limit > preparation.preparation_reservation_limit):
            raise ValueError("synthesis execution requires a prepared request and positive budget")
        body = {"preparation": preparation, "reservation_limit": reservation_limit,
            "authorization_expires_at": authorization_expires_at, "execution_binding": execution_binding}
        return GroundedSynthesisExecutionPlan(**body, plan_identity=digest(body))

    async def execute(self, plan: GroundedSynthesisExecutionPlan, *, authorization_transform=None) -> GroundedSynthesisResult:
        async with self._execution_lock:
            plan = GroundedSynthesisExecutionPlan.model_validate(plan.model_dump(mode="python"))
            prep = plan.preparation
            try:
                self._validate_preparation(prep, plan.reservation_limit)
            except Exception as exc:
                return self._result(prep.request_input, "execution_failed", reason=f"preparation binding invalid: {type(exc).__name__}")
            if plan.authorization_expires_at <= self.monotonic():
                return self._result(prep.request_input, "cancelled", reason="synthesis authorization expired")
            authorization = self._authorization(plan)
            transform = authorization_transform if authorization_transform is not None else self.authorization_transform
            if transform is not None:
                authorization = transform(authorization, plan)
            try:
                grant = await self.consent.confirm_exact_synthesis(plan, authorization)
            except asyncio.CancelledError:
                return self._result(prep.request_input, "cancelled", reason="synthesis authorization was cancelled")
            if grant is None:
                return self._result(prep.request_input, "cancelled", reason="synthesis authorization was denied")
            grant = SynthesisConsentGrant.model_validate(grant.model_dump(mode="python"))
            if (grant.plan_identity, grant.authorization_identity, grant.reserved_tokens) != (
                    plan.plan_identity, authorization.identity, prep.accounting.total_token_reservation):
                return self._result(prep.request_input, "cancelled", reason="consent did not bind the exact synthesis request")
            try:
                operation_id = await self.scheduler.authorize_operation(authorization,
                    expected_receipt_id=grant.receipt_id)
            except Exception as exc:
                return self._result(prep.request_input, "cancelled", reason=f"authorization failed: {type(exc).__name__}")
            try:
                self.persistence.save_prepared_request(operation_id=operation_id, stage_id=SYNTHESIS_STAGE,
                    manifest=prep.manifest, request=prep.inference_request, payload=prep.payload,
                    accounting=prep.accounting, created_at_utc=self.utc_now().astimezone(timezone.utc))
            except Exception as exc:
                return self._result(prep.request_input, "execution_failed", operation_id=operation_id,
                    manifest_id=prep.manifest.manifest_id,
                    reason=f"authorized synthesis request checkpoint failed before dispatch: {type(exc).__name__}")
            try:
                response = await self.scheduler.dispatch(operation_id=operation_id, stage=SYNTHESIS_STAGE,
                    manifest=prep.manifest, request=prep.inference_request)
            except asyncio.CancelledError:
                return self._execution_failure(prep.request_input, operation_id, "synthesis execution cancelled")
            except Exception as exc:
                return self._execution_failure(prep.request_input, operation_id, f"{type(exc).__name__}: inference failed")
            return self._validate_and_persist(plan, operation_id, response)

    def _validate_preparation(self, prep: GroundedSynthesisPreparation, reservation_limit: int) -> None:
        prep = GroundedSynthesisPreparation.model_validate(prep.model_dump(mode="python"))
        if prep.status != "prepared" or any(item is None for item in
                (prep.retrieval, prep.manifest, prep.inference_request, prep.payload, prep.accounting)):
            raise ValueError("non-prepared synthesis cannot be dispatched")
        bindings = prep.retrieval.query_results[0].result.index_bindings
        if (prep.retrieval.task_kind != "synthesis" or
                tuple(item.query_key for item in prep.retrieval.query_results) != prep.request_input.aspect_ids):
            raise ValueError("synthesis aspect retrieval plan changed")
        if (prep.retrieval.scope.workspace_id, prep.retrieval.scope.paper_ids,
                prep.manifest.scope.workspace_id, prep.manifest.scope.paper_ids) != (
                prep.request_input.workspace_id, prep.request_input.paper_ids,
                prep.request_input.workspace_id, prep.request_input.paper_ids):
            raise ValueError("synthesis scope changed")
        if any(item.result.index_bindings != bindings for item in prep.retrieval.query_results):
            raise ValueError("aspect retrieval index bindings disagree")
        retrieval_candidates = _deduplicated_synthesis_candidates(
            prep.retrieval.query_results, prep.request_input, bindings)
        gaps = _validate_coverage_inventory(prep.request_input, prep.coverage, prep.retrieval,
            prep.retrieval_gaps)
        for query in prep.retrieval.query_results:
            expected_text = (f"{prep.request_input.topic.strip()}\n{dict(ASPECTS)[query.query_key]}"
                if prep.request_input.topic else dict(ASPECTS)[query.query_key])
            if query.query_text != expected_text:
                raise ValueError("synthesis query differs from deterministic topic and aspect plan")
        if digest(tuple(bindings)) != prep.retrieval_configuration_identity:
            raise ValueError("retrieval configuration identity changed")
        if prep.source_snapshot_ids != tuple(sorted({item.candidate.snapshot_id
                for item in prep.manifest.candidate_bindings})):
            raise ValueError("synthesis source snapshot binding changed")
        for binding in bindings:
            with self.repository.database.connection() as db:
                row = db.execute("SELECT document_id,snapshot_id,config_id,state FROM retrieval_indexes "
                    "WHERE workspace_id=? AND index_id=?", (prep.request_input.workspace_id, binding.index_id)).fetchone()
                if (row is None or (row["document_id"], row["snapshot_id"], row["config_id"], row["state"]) !=
                        (binding.document_id, binding.snapshot_id, binding.config_id, "ready") or
                        self.repository.latest_completed(prep.request_input.workspace_id,
                            binding.document_id).snapshot.snapshot_id != binding.snapshot_id):
                    raise ValueError("synthesis source index or snapshot changed after preparation")
        expected_input = digest({"request": prep.request_input, "bindings": bindings,
            "top_k": prep.top_k_per_paper, "ranking_policy": "query_aware",
            "retrieval_configuration": prep.retrieval_configuration_identity})
        if expected_input != prep.input_identity:
            raise ValueError("synthesis input identity changed")
        manifest = validate_authoritative_manifest(self.repository, prep.manifest)
        manifest_candidates = {item.candidate.evidence_id: item.candidate
            for item in manifest.candidate_bindings}
        expected_priority = tuple(item.evidence_id for item in retrieval_candidates)
        if (manifest.candidate_priority != expected_priority or
                any(manifest_candidates.get(item.evidence_id) != item for item in retrieval_candidates)):
            raise ValueError("synthesis manifest candidate inventory or priority differs from recorded retrieval")
        if (prep.representation_exclusions != manifest.exclusions or
                prep.capacity_exclusions != manifest.capacity_exclusions or
                prep.source_snapshot_ids != tuple(sorted({x.candidate.snapshot_id
                    for x in manifest.candidate_bindings}))):
            raise ValueError("synthesis exclusions or source snapshots differ from authoritative manifest")
        if prep.capacity_reasons and prep.status != "capacity_limited":
            raise ValueError("synthesis model capacity reasons disagree with preparation status")
        if prep.retrieval_gaps != gaps:
            raise ValueError("synthesis retrieval gap inventory changed")
        schema = _synthesis_response_schema(manifest, prep.inference_request.selected_aliases)
        prompt = _synthesis_prompt(prep.request_input, manifest, prep.representation_exclusions,
            prep.capacity_exclusions)
        if (digest(schema) != prep.schema_identity or digest({"version": SYNTHESIS_PROMPT_VERSION,
                "prompt": prompt}) != prep.prompt_identity or
                prep.inference_request.response_schema_json != json.dumps(schema, sort_keys=True,
                    separators=(",", ":"), ensure_ascii=False)):
            raise ValueError("synthesis prompt or response schema binding changed")
        registration = self.scheduler.registered_client(prep.client_configuration_identity)
        current_configuration = digest({"client": registration.configuration_identity,
            "capability": registration.capability_profile.identity,
            "accounting": registration.accounting_policy.identity, "settings": registration.inference_settings})
        if (current_configuration != prep.configuration_identity or digest(registration.inference_settings) != prep.model_settings_identity or
                registration.capability_profile.identity != prep.capability_profile_identity or
                registration.accounting_policy.identity != prep.accounting_policy_identity):
            raise ValueError("synthesis inference configuration changed")
        expected_request = serialize_manifest_request(manifest,
            selected_aliases=tuple(item.alias for item in manifest.aliases), prompt=prompt,
            settings=registration.inference_settings, response_schema=schema)
        if prep.inference_request != expected_request:
            raise ValueError("prepared synthesis request differs from exact authoritative manifest, prompt, schema, aliases, or model settings")
        validate_authoritative_request(manifest, prep.inference_request)
        if prep.inference_request.manifest_id != prep.evidence_manifest_identity:
            raise ValueError("synthesis manifest identity changed")
        payload = registration.prepare_payload(prep.inference_request)
        accounting = registration.verify_request_accounting(prep.inference_request, payload, account_payload(
            request_identity=prep.inference_request.request_identity, payload=payload,
            profile=registration.capability_profile, policy=registration.accounting_policy))
        if (payload != prep.payload or accounting != prep.accounting or accounting.capacity_exceeded or
                accounting.total_token_reservation > reservation_limit or
                accounting.total_token_reservation > prep.preparation_reservation_limit):
            raise ValueError("synthesis payload or accounting binding changed")
        expected_status = ("capacity_limited" if prep.manifest.capacity_exclusions or accounting.capacity_exceeded else
            "budget_limited" if accounting.total_token_reservation > prep.preparation_reservation_limit else "prepared")
        if prep.status != expected_status:
            raise ValueError("synthesis preparation status disagrees with exclusions or actual accounting")

    def _authorization(self, plan: GroundedSynthesisExecutionPlan) -> OperationAuthorization:
        prep = plan.preparation
        registration = self.scheduler.registered_client(prep.client_configuration_identity)
        evidence, representations, captions = manifest_permissions(prep.manifest, prep.inference_request.selected_aliases)
        permission = StagePermission(stage=SYNTHESIS_STAGE, provider_id=registration.provider_id,
            model_configuration_identity=registration.configuration_identity,
            capability_profile_identity=registration.capability_profile.identity,
            accounting_policy_identity=registration.accounting_policy.identity,
            initial_request_identity=prep.inference_request.request_identity,
            initial_payload_identity=prep.payload.payload_identity)
        descriptor = SynthesisContinuationDescriptor(plan_identity=plan.plan_identity,
            request_input=prep.request_input, coverage=prep.coverage,
            index_bindings=prep.retrieval.query_results[0].result.index_bindings,
            top_k_per_paper=prep.top_k_per_paper,
            preparation_reservation_limit=prep.preparation_reservation_limit,
            retrieval_configuration_identity=prep.retrieval_configuration_identity,
            input_identity=prep.input_identity, source_snapshot_ids=prep.source_snapshot_ids,
            evidence_manifest_identity=prep.manifest.manifest_id, model_settings_identity=prep.model_settings_identity,
            configuration_identity=prep.configuration_identity,
            client_configuration_identity=registration.configuration_identity,
            capability_profile_identity=registration.capability_profile.identity,
            accounting_policy_identity=registration.accounting_policy.identity,
            prompt_identity=prep.prompt_identity, schema_identity=prep.schema_identity,
            reservation_limit=plan.reservation_limit, representation_exclusions=prep.representation_exclusions,
            capacity_exclusions=prep.capacity_exclusions, retrieval_gaps=prep.retrieval_gaps)
        token = base64.urlsafe_b64encode(json.dumps(descriptor.model_dump(mode="json"), sort_keys=True,
            separators=(",", ":"), ensure_ascii=False).encode()).decode().rstrip("=")
        return OperationAuthorization(purpose=f"grounded_synthesis:v1:{token}",
            workspace_id=prep.request_input.workspace_id, paper_ids=prep.request_input.paper_ids,
            permitted_evidence_ids=evidence, permitted_representations=representations,
            permitted_caption_relationships=captions, stages=(permission,), max_request_attempts=1,
            max_reserved_tokens=prep.accounting.total_token_reservation,
            expires_at=plan.authorization_expires_at)

    def _validate_and_persist(self, plan, operation_id, response):
        prep = plan.preparation
        attempts = [a for a in self.scheduler.attempts_for_operation(operation_id) if a.stage == SYNTHESIS_STAGE]
        if not attempts:
            raise ValueError("synthesis response has no durable attempt")
        attempt = attempts[-1]
        durable = self.persistence.load_attempt_response(prep.request_input.workspace_id, attempt.attempt_identity)
        if durable != response or response.request_identity != prep.inference_request.request_identity:
            raise ValueError("synthesis response does not bind to the exact durable request")
        try:
            candidate = validate_synthesis_response(response.content, prep.request_input, prep.manifest,
                namespace=operation_id)
        except SynthesisResponseValidationError as exc:
            diagnostic = {"contract_version": SYNTHESIS_CONTRACT_VERSION,
                "diagnostic": "invalid_grounded_synthesis_response", "request_identity": prep.inference_request.request_identity,
                "payload_identity": prep.payload.payload_identity, "configuration_identity": prep.configuration_identity,
                "response_sha256": hashlib.sha256(response.content.encode()).hexdigest(),
                "error_type": type(exc).__name__, "validation_error": str(exc)[:500],
                "transport": response.transport.model_dump(mode="json")}
            record = self._persist_result(prep, operation_id, attempt.attempt_identity, diagnostic, validation="invalid")
            return self._result(prep.request_input, "invalid_response", result_id=record.result_id, operation_id=operation_id,
                attempt_id=attempt.attempt_identity, manifest_id=prep.manifest.manifest_id,
                reason=f"provider response failed synthesis validation: {type(exc).__name__}: {str(exc)[:200]}")
        body = _synthesis_result_payload(prep, candidate)
        record = self._persist_result(prep, operation_id, attempt.attempt_identity, body, validation="valid")
        return self._result(prep.request_input, "synthesized", candidate=candidate, result_id=record.result_id,
            operation_id=operation_id, attempt_id=attempt.attempt_identity, manifest_id=prep.manifest.manifest_id)

    def _persist_result(self, prep, operation_id, attempt_id, body, *, validation):
        for result_id in self.persistence.result_ids_for_stage(prep.request_input.workspace_id, operation_id, SYNTHESIS_STAGE):
            existing, provenance = self.persistence.load_result(prep.request_input.workspace_id, result_id)
            if provenance.attempt_id == attempt_id:
                if existing.application_validation != validation or digest(existing.result) != digest(body):
                    raise ValueError("persisted synthesis result conflicts with durable response")
                return existing
        attempt = self.persistence.load_attempt(prep.request_input.workspace_id, attempt_id)
        result = ResearchResultContract.build(workspace_id=prep.request_input.workspace_id,
            operation_id=operation_id, stage_id=SYNTHESIS_STAGE, manifest_id=prep.manifest.manifest_id,
            transport_outcome="succeeded", application_validation=validation,
            semantic_verification="unverified", result=body,
            # Stable attempt time makes the schema-v9 result identity idempotent across
            # interleaved recovery calls without adding a storage uniqueness rule.
            created_at_utc=attempt.started_at_utc)
        provenance = ResearchResultProvenance.build(workspace_id=result.workspace_id, result_id=result.result_id,
            operation_id=operation_id, stage_id=SYNTHESIS_STAGE, kind="inference_attempt", attempt_id=attempt_id)
        deps = [ResearchResultDependency.build(workspace_id=result.workspace_id, result_id=result.result_id,
            dependency_number=0, dependency_kind="manifest", manifest_id=prep.manifest.manifest_id)]
        for number, source in enumerate(prep.manifest.sources, start=1):
            binding = next(x.candidate for x in prep.manifest.candidate_bindings
                if x.candidate.evidence_id == source.evidence.evidence_id)
            deps.append(ResearchResultDependency.build(workspace_id=result.workspace_id, result_id=result.result_id,
                dependency_number=number, dependency_kind="evidence", snapshot_id=binding.snapshot_id,
                evidence_id=source.evidence.evidence_id))
        try:
            self.persistence.save_result_bundle(result, tuple(deps), provenance=provenance)
        except sqlite3.IntegrityError:
            existing, existing_provenance = self.persistence.load_result(
                prep.request_input.workspace_id, result.result_id)
            with self.repository.database.connection() as db:
                rows = db.execute("SELECT dependency_number,dependency_kind,target_result_id,manifest_id,snapshot_id,evidence_id,dependency_identity FROM research_result_dependencies WHERE workspace_id=? AND result_id=? ORDER BY dependency_number",
                    (prep.request_input.workspace_id, result.result_id)).fetchall()
            actual_dependencies = tuple(tuple(row) for row in rows)
            expected_dependencies = tuple((item.dependency_number, item.dependency_kind,
                item.target_result_id, item.manifest_id, item.snapshot_id, item.evidence_id,
                item.dependency_identity) for item in deps)
            if (digest(existing.model_dump(mode="python")) != digest(result.model_dump(mode="python")) or
                    digest(existing_provenance.model_dump(mode="python")) != digest(provenance.model_dump(mode="python")) or
                    actual_dependencies != expected_dependencies):
                raise
            return existing
        return result

    def recover_operation(self, workspace_id: str, operation_id: str) -> GroundedSynthesisResult:
        self.scheduler.recover_operations(workspace_id)
        # Inspect durable scheduler state first: consent may have succeeded while
        # saving the prepared-request checkpoint failed. Such a zero-attempt
        # operation is explicitly unattempted and must not require that checkpoint.
        operation = self.persistence.load_operation_contract(workspace_id, operation_id)
        authorization = self.persistence.load_authorization(workspace_id, operation.authorization_id)
        stage, stage_state = self.persistence.load_stage(workspace_id, operation_id, SYNTHESIS_STAGE)
        attempts = [a for a in self.scheduler.attempts_for_operation(operation_id) if a.stage == SYNTHESIS_STAGE]
        with self.repository.database.connection() as db:
            checkpoint = db.execute("SELECT 1 FROM research_prepared_requests WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                (workspace_id, operation_id, SYNTHESIS_STAGE)).fetchone()
        if checkpoint is None:
            if attempts:
                raise PersistenceValidationError("synthesis attempt exists without its prepared-request checkpoint")
            if operation.workspace_id != workspace_id or authorization.workspace_id != workspace_id or stage.stage_permission.stage != SYNTHESIS_STAGE:
                raise PersistenceValidationError("incomplete synthesis operation ownership or stage is inconsistent")
            state = self.scheduler.operation_state(operation_id)
            if state.state in {"cancelled", "expired", "revoked"}:
                return self._result(_request_from_authorization(authorization), "cancelled",
                    operation_id=operation_id, reason=f"authorized operation ended as {state.state}")
            if stage_state.state not in {"pending", "authorized"} or state.state not in {"authorized", "pending"}:
                raise PersistenceValidationError("missing synthesis checkpoint contradicts durable operation state")
            return self._result(_request_from_authorization(authorization), "not_attempted",
                operation_id=operation_id, reason="authorization persisted but prepared-request checkpoint is absent")
        continuation = _load_synthesis_continuation(self.persistence, workspace_id, operation_id)
        for result_id in self.persistence.result_ids_for_stage(workspace_id, operation_id, SYNTHESIS_STAGE):
            record, provenance = self.persistence.load_result(workspace_id, result_id)
            if provenance.kind == "inference_attempt":
                if record.application_validation == "valid":
                    return open_saved_synthesis(self.persistence, workspace_id, result_id)
                if record.application_validation == "invalid":
                    attempt = self.persistence.load_attempt(workspace_id, provenance.attempt_id)
                    outcome = self.persistence.load_attempt_outcome(workspace_id, provenance.attempt_id)
                    response = self.persistence.load_attempt_response(workspace_id, provenance.attempt_id)
                    diagnostic = record.result
                    if (record.transport_outcome != "succeeded" or record.stage_id != SYNTHESIS_STAGE or
                            provenance.operation_id != operation_id or provenance.stage_id != SYNTHESIS_STAGE or
                            (attempt.operation_id, attempt.stage_id, outcome.outcome, response.request_identity) !=
                            (operation_id, SYNTHESIS_STAGE, "succeeded", continuation.request.request_identity) or
                            not isinstance(diagnostic, dict) or
                            diagnostic.get("request_identity") != continuation.request.request_identity or
                            diagnostic.get("payload_identity") != continuation.payload.payload_identity or
                            diagnostic.get("response_sha256") != hashlib.sha256(response.content.encode()).hexdigest()):
                        raise ValueError("saved invalid-response diagnostic does not match its transport response")
                    try:
                        validate_synthesis_response(response.content, continuation.request_input,
                            continuation.manifest, namespace=operation_id)
                    except SynthesisResponseValidationError:
                        pass
                    else:
                        raise ValueError("invalid-response diagnostic refers to a valid synthesis response")
                    return self._result(continuation.request_input, "invalid_response", result_id=result_id,
                        operation_id=operation_id, attempt_id=provenance.attempt_id,
                        manifest_id=continuation.manifest.manifest_id)
        response = self.scheduler.completed_response(operation_id, SYNTHESIS_STAGE)
        attempts = [a for a in self.scheduler.attempts_for_operation(operation_id) if a.stage == SYNTHESIS_STAGE]
        if response is not None:
            prep = continuation.to_preparation(self.persistence)
            return self._validate_and_persist(self.execution_plan(prep, reservation_limit=continuation.descriptor.reservation_limit,
                authorization_expires_at=self.scheduler.operation_authorization(operation_id).expires_at), operation_id, response)
        if attempts:
            prior = attempts[-1]
            status = "outcome_unknown" if prior.outcome == "outcome_unknown" else "rate_limited" if prior.outcome == "rate_limited" else "execution_failed"
            return self._result(continuation.request_input, status, operation_id=operation_id,
                attempt_id=prior.attempt_identity, manifest_id=continuation.manifest.manifest_id,
                reason="attempted synthesis has no recoverable response and will not be replayed")
        state = self.scheduler.operation_state(operation_id)
        if state.state in {"cancelled", "expired", "revoked"}:
            return self._result(continuation.request_input, "cancelled", operation_id=operation_id,
                manifest_id=continuation.manifest.manifest_id,
                reason=f"zero-attempt synthesis operation ended as {state.state}")
        if state.state != "authorized" or stage_state.state != "pending" or state.remote_outcome_unknown:
            raise PersistenceValidationError("checkpointed zero-attempt synthesis has contradictory durable scheduler state")
        return self._result(continuation.request_input, "not_attempted", operation_id=operation_id,
            manifest_id=continuation.manifest.manifest_id, reason="operation has not dispatched")

    def _execution_failure(self, request, operation_id, reason):
        state = self.scheduler.operation_state(operation_id)
        attempts = self.scheduler.attempts_for_operation(operation_id)
        status = "outcome_unknown" if state.remote_outcome_unknown or state.state == "outcome_unknown" else (
            "rate_limited" if attempts and attempts[-1].outcome == "rate_limited" else
            "cancelled" if state.state in {"cancelled", "expired", "revoked"} else "execution_failed")
        return self._result(request, status, operation_id=operation_id,
            attempt_id=attempts[-1].attempt_identity if attempts else None, reason=reason)

    @staticmethod
    def _result(request, status, **values):
        return GroundedSynthesisResult(status=status, request=request, **values)


def _synthesis_result_payload(prep: GroundedSynthesisPreparation,
                              candidate: GroundedSynthesisCandidate) -> dict[str, object]:
    return {"contract_version": SYNTHESIS_CONTRACT_VERSION,
        "candidate": candidate.model_dump(mode="python"),
        "request_input": prep.request_input.model_dump(mode="python"),
        "input_identity": prep.input_identity,
        "retrieval_configuration_identity": prep.retrieval_configuration_identity,
        "source_snapshot_ids": prep.source_snapshot_ids,
        "manifest_id": prep.manifest.manifest_id,
        "request_identity": prep.inference_request.request_identity,
        "payload_identity": prep.payload.payload_identity,
        "accounting_identity": accounting_identity(prep.accounting),
        "configuration_identity": prep.configuration_identity,
        "client_configuration_identity": prep.client_configuration_identity,
        "capability_profile_identity": prep.capability_profile_identity,
        "accounting_policy_identity": prep.accounting_policy_identity,
        "model_settings_identity": prep.model_settings_identity,
        "prompt_identity": prep.prompt_identity,
        "schema_identity": prep.schema_identity,
        "prompt_version": prep.prompt_version,
        "coverage": tuple(item.model_dump(mode="python") for item in prep.coverage),
        "retrieval_gaps": prep.retrieval_gaps,
        "representation_exclusions": prep.representation_exclusions,
        "capacity_exclusions": prep.capacity_exclusions}


class _SynthesisContinuation(StrictRecord):
    workspace_id: str
    operation_id: str
    descriptor: SynthesisContinuationDescriptor
    manifest: PreparedEvidenceManifest
    request: PreparedInferenceRequest
    payload: PreparedOutboundPayload
    accounting: RequestAccounting

    @property
    def request_input(self):
        return self.descriptor.request_input

    def to_preparation(self, persistence: ResearchPersistence) -> GroundedSynthesisPreparation:
        return GroundedSynthesisPreparation(request_input=self.request_input,
            top_k_per_paper=self.descriptor.top_k_per_paper,
            preparation_reservation_limit=self.descriptor.preparation_reservation_limit,
            coverage=self.descriptor.coverage,
            manifest=self.manifest, inference_request=self.request, payload=self.payload,
            accounting=self.accounting, status="prepared", retrieval_gaps=self.descriptor.retrieval_gaps,
            representation_exclusions=self.descriptor.representation_exclusions,
            capacity_exclusions=self.descriptor.capacity_exclusions,
            input_identity=self.descriptor.input_identity,
            source_snapshot_ids=self.descriptor.source_snapshot_ids,
            retrieval_configuration_identity=self.descriptor.retrieval_configuration_identity,
            evidence_manifest_identity=self.descriptor.evidence_manifest_identity,
            model_settings_identity=self.descriptor.model_settings_identity,
            configuration_identity=self.descriptor.configuration_identity,
            client_configuration_identity=self.descriptor.client_configuration_identity,
            capability_profile_identity=self.descriptor.capability_profile_identity,
            accounting_policy_identity=self.descriptor.accounting_policy_identity,
            prompt_identity=self.descriptor.prompt_identity, schema_identity=self.descriptor.schema_identity)


def _load_synthesis_continuation(persistence: ResearchPersistence, workspace_id: str,
                                 operation_id: str) -> _SynthesisContinuation:
    operation = persistence.load_operation_contract(workspace_id, operation_id)
    authorization = persistence.load_authorization(workspace_id, operation.authorization_id)
    stage, _ = persistence.load_stage(workspace_id, operation_id, SYNTHESIS_STAGE)
    manifest = validate_authoritative_manifest(persistence.repository,
        persistence.load_prepared_manifest(workspace_id, operation_id, SYNTHESIS_STAGE))
    request, payload, accounting = persistence.load_prepared_request(workspace_id, operation_id,
        SYNTHESIS_STAGE, manifest)
    parts = authorization.purpose.split(":", maxsplit=2)
    if len(parts) != 3 or parts[:2] != ["grounded_synthesis", "v1"]:
        raise ValueError("durable operation has no synthesis continuation descriptor")
    try:
        encoded = parts[2]
        descriptor = SynthesisContinuationDescriptor.model_validate_json(
            base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
    except Exception as exc:
        raise ValueError("durable synthesis continuation descriptor is invalid") from exc
    permission = stage.stage_permission
    evidence, representations, captions = manifest_permissions(manifest, request.selected_aliases)
    schema = _synthesis_response_schema(manifest, request.selected_aliases)
    prompt = _synthesis_prompt(descriptor.request_input, manifest,
        descriptor.representation_exclusions, descriptor.capacity_exclusions)
    config = digest({"client": stage.configuration_identity, "capability": stage.capability_profile_identity,
        "accounting": stage.accounting_policy_identity, "settings": request.settings})
    source_by_paper = {}
    for item in manifest.candidate_bindings:
        prior = source_by_paper.setdefault(item.candidate.paper_id,
            (item.candidate.document_id, item.candidate.snapshot_id))
        if prior != (item.candidate.document_id, item.candidate.snapshot_id):
            raise ValueError("historical synthesis manifest contains mixed source snapshots for a paper")
    index_scope_valid = (tuple(item.paper_id for item in descriptor.index_bindings) == descriptor.request_input.paper_ids and
        all(item.workspace_id == workspace_id and (item.paper_id not in source_by_paper or
            source_by_paper[item.paper_id] == (item.document_id, item.snapshot_id))
            for item in descriptor.index_bindings))
    if ((operation.workspace_id, authorization.workspace_id, authorization.paper_ids,
            manifest.scope.workspace_id, manifest.scope.paper_ids) !=
            (workspace_id, workspace_id, descriptor.request_input.paper_ids, workspace_id,
                descriptor.request_input.paper_ids) or
            descriptor.request_input.workspace_id != workspace_id or
            operation.authorization_id != authorization.authorization_id or
            operation.manifest_id not in (None, manifest.manifest_id) or
            descriptor.evidence_manifest_identity != manifest.manifest_id or
            request.manifest_id != manifest.manifest_id or
            descriptor.client_configuration_identity != stage.configuration_identity or
            descriptor.capability_profile_identity != stage.capability_profile_identity or
            descriptor.accounting_policy_identity != stage.accounting_policy_identity or
            descriptor.configuration_identity != config or
            descriptor.model_settings_identity != digest(request.settings) or
            descriptor.prompt_identity != digest({"version": SYNTHESIS_PROMPT_VERSION, "prompt": prompt}) or
            descriptor.schema_identity != digest(schema) or
            request.response_schema_json != json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False) or
            permission.stage != SYNTHESIS_STAGE or
            (permission.model_configuration_identity, permission.capability_profile_identity,
                permission.accounting_policy_identity, permission.initial_request_identity,
                permission.initial_payload_identity) != (stage.configuration_identity,
                stage.capability_profile_identity, stage.accounting_policy_identity,
                request.request_identity, payload.payload_identity) or
            (authorization.permitted_evidence_ids, authorization.permitted_representations,
                authorization.permitted_caption_relationships) != (evidence, representations, captions) or
            authorization.max_request_attempts != 1 or
            authorization.max_reserved_tokens != accounting.total_token_reservation or
            descriptor.reservation_limit < accounting.total_token_reservation or
            descriptor.source_snapshot_ids != tuple(sorted({x.candidate.snapshot_id for x in manifest.candidate_bindings})) or
            not index_scope_valid or
            descriptor.retrieval_configuration_identity != digest(descriptor.index_bindings) or
            descriptor.input_identity != digest({"request": descriptor.request_input,
                "bindings": descriptor.index_bindings,
                "top_k": descriptor.top_k_per_paper, "ranking_policy": "query_aware",
                "retrieval_configuration": descriptor.retrieval_configuration_identity})):
        raise ValueError("saved synthesis operation bindings disagree")
    expected_request = serialize_manifest_request(manifest,
        selected_aliases=tuple(item.alias for item in manifest.aliases), prompt=prompt,
        settings=request.settings, response_schema=schema)
    if request != expected_request:
        raise ValueError("saved synthesis request differs from its historical manifest, prompt, aliases, schema, or settings")
    _validate_coverage_inventory(descriptor.request_input, descriptor.coverage,
        retrieval=None, retrieval_gaps=descriptor.retrieval_gaps)
    if (descriptor.representation_exclusions != manifest.exclusions or
            descriptor.capacity_exclusions != manifest.capacity_exclusions):
        raise ValueError("saved synthesis exclusions differ from authoritative historical manifest")
    validate_authoritative_request(manifest, request)
    return _SynthesisContinuation(workspace_id=workspace_id, operation_id=operation_id,
        descriptor=descriptor, manifest=manifest, request=request, payload=payload, accounting=accounting)


def _request_from_authorization(authorization: OperationAuthorization) -> SynthesisRequest:
    parts = authorization.purpose.split(":", maxsplit=2)
    if len(parts) != 3 or parts[:2] != ["grounded_synthesis", "v1"]:
        raise PersistenceValidationError("authorized operation has no synthesis recovery descriptor")
    try:
        raw = base64.urlsafe_b64decode(parts[2] + "=" * (-len(parts[2]) % 4))
        descriptor = SynthesisContinuationDescriptor.model_validate_json(raw)
    except (ValueError, ValidationError, TypeError) as exc:
        raise PersistenceValidationError("authorized synthesis recovery descriptor is invalid") from exc
    return descriptor.request_input


def open_saved_synthesis(persistence: ResearchPersistence, workspace_id: str,
                         result_id: str) -> GroundedSynthesisResult:
    """Reopen a valid synthesis parent from schema-v9 records without current model or index access."""
    record = persistence.eligible_reusable_result(workspace_id, result_id,
        eligibility="verification_candidate")
    stored, provenance = persistence.load_result(workspace_id, result_id)
    if (record != stored or record.workspace_id != workspace_id or record.result_id != result_id or
            record.transport_outcome != "succeeded" or record.stage_id != SYNTHESIS_STAGE or
            record.application_validation != "valid" or record.semantic_verification != "unverified" or
            provenance.workspace_id != workspace_id or provenance.result_id != result_id or
            provenance.operation_id != record.operation_id or provenance.stage_id != SYNTHESIS_STAGE or
            provenance.kind != "inference_attempt" or provenance.attempt_id is None or
            not isinstance(record.result, dict)):
        raise ValueError("saved record is not an eligible unverified synthesis parent")
    continuation = _load_synthesis_continuation(persistence, workspace_id, record.operation_id)
    body = record.result
    if (record.manifest_id != continuation.manifest.manifest_id or
            body.get("contract_version") != SYNTHESIS_CONTRACT_VERSION or
            digest(body.get("request_input")) != digest(continuation.request_input) or
            body.get("manifest_id") != continuation.manifest.manifest_id):
        raise ValueError("saved synthesis contract, input, or manifest identity changed")
    attempt = persistence.load_attempt(workspace_id, provenance.attempt_id)
    outcome = persistence.load_attempt_outcome(workspace_id, provenance.attempt_id)
    response = persistence.load_attempt_response(workspace_id, provenance.attempt_id)
    if ((attempt.operation_id, attempt.stage_id, attempt.request_identity, attempt.payload_identity,
            attempt.accounting_identity, outcome.outcome, response.request_identity) !=
            (record.operation_id, SYNTHESIS_STAGE, continuation.request.request_identity,
             continuation.payload.payload_identity, accounting_identity(continuation.accounting),
             "succeeded", continuation.request.request_identity)):
        raise ValueError("saved synthesis attempt provenance does not match its prepared request")
    checked = validate_synthesis_response(response.content, continuation.request_input,
        continuation.manifest, namespace=record.operation_id)
    prep = continuation.to_preparation(persistence)
    expected_body = _synthesis_result_payload(prep, checked)
    candidate = GroundedSynthesisCandidate.model_validate(body.get("candidate"), strict=False)
    if candidate != checked or digest(body) != digest(expected_body):
        raise ValueError("saved synthesis candidate differs from authoritative provider response")
    return GroundedSynthesisResult(status="synthesized", request=continuation.request_input,
        candidate=candidate, result_id=result_id, operation_id=record.operation_id,
        attempt_id=provenance.attempt_id, manifest_id=continuation.manifest.manifest_id)




def digest(value: object) -> str:
    def normalize(item):
        if hasattr(item, "model_dump"):
            return normalize(item.model_dump(mode="python"))
        if isinstance(item, bytes):
            return {"sha256": hashlib.sha256(item).hexdigest(), "length": len(item)}
        if isinstance(item, dict):
            return {str(k): normalize(v) for k, v in item.items()}
        if isinstance(item, (tuple, list)):
            return [normalize(v) for v in item]
        return item
    return hashlib.sha256(json.dumps(normalize(value), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False, default=str).encode()).hexdigest()


def _validate_coverage_inventory(request: SynthesisRequest,
        coverage: tuple[SynthesisCoverage, ...], retrieval: ResearchOrchestrationResult | None = None,
        retrieval_gaps: tuple[str, ...] | None = None) -> tuple[str, ...]:
    expected_slots = tuple((aspect, paper) for aspect in request.aspect_ids for paper in request.paper_ids)
    actual_slots = tuple((item.aspect_id, item.paper_id) for item in coverage)
    if actual_slots != expected_slots or len(set(actual_slots)) != len(actual_slots):
        raise ValueError("synthesis coverage must exactly follow requested aspect-by-paper order")
    for item in coverage:
        if (item.status == "empty") != (item.retrieved_count == 0):
            raise ValueError("synthesis retrieval count and status disagree")
    if retrieval is not None:
        if tuple(item.query_key for item in retrieval.query_results) != request.aspect_ids:
            raise ValueError("synthesis retrieval queries do not exactly cover requested aspects")
        actual = []
        for query in retrieval.query_results:
            if query.result.query_text != query.query_text:
                raise ValueError("synthesis retrieval query text binding changed")
            evidence_ids = [item.candidate.evidence_id for item in query.result.candidates]
            if len(evidence_ids) != len(set(evidence_ids)):
                raise ValueError("synthesis retrieval contains duplicate canonical candidates within a query")
            for paper in request.paper_ids:
                count = sum(item.candidate.paper_id == paper for item in query.result.candidates)
                actual.append((query.query_key, paper, count, "hits" if count else "empty"))
        expected = [(item.aspect_id, item.paper_id, item.retrieved_count, item.status) for item in coverage]
        if actual != expected:
            raise ValueError("synthesis coverage does not match actual per-query candidates")
        retrieval_coverage = [(item.query_key, item.paper_id, item.retrieved_count, item.status)
            for item in retrieval.coverage]
        if retrieval_coverage != actual:
            raise ValueError("research retrieval coverage disagrees with query candidates")
    gaps = tuple(f"{aspect}:{paper}" for aspect, paper in expected_slots
        if next(item for item in coverage if (item.aspect_id, item.paper_id) == (aspect, paper)).status == "empty")
    if retrieval_gaps is not None and retrieval_gaps != gaps:
        raise ValueError("synthesis retrieval gaps disagree with validated empty slots")
    return gaps


def _deduplicated_synthesis_candidates(query_results: tuple[ResearchQueryRetrieval, ...],
        request: SynthesisRequest, index_bindings: tuple[ResearchIndexBinding, ...]) -> tuple[EvidenceCandidate, ...]:
    """Rebuild the ordered first-seen candidate inventory used by manifest preparation."""
    if tuple(item.query_key for item in query_results) != request.aspect_ids:
        raise ResearchRetrievalIntegrityError("synthesis retrieval queries do not match requested aspect order")
    by_paper = {item.paper_id: item for item in index_bindings}
    if tuple(by_paper) != request.paper_ids or len(by_paper) != len(index_bindings):
        raise ResearchRetrievalIntegrityError("synthesis retrieval index bindings do not match selected paper order")
    ordered: dict[str, EvidenceCandidate] = {}
    for query in query_results:
        if (query.result.scope.workspace_id != request.workspace_id or
                query.result.scope.paper_ids != request.paper_ids or
                query.result.index_bindings != index_bindings or query.result.query_text != query.query_text):
            raise ResearchRetrievalIntegrityError("synthesis query result escaped its recorded scope or index bindings")
        for hit in query.result.candidates:
            candidate = hit.candidate
            binding = by_paper.get(candidate.paper_id)
            if (binding is None or hit.index_binding != binding or
                    (candidate.document_id, candidate.snapshot_id, candidate.pdf_sha256,
                        candidate.extraction_revision, candidate.pipeline_version, candidate.schema_version) !=
                    (binding.document_id, binding.snapshot_id, binding.pdf_sha256,
                        binding.extraction_revision, binding.pipeline_version, binding.schema_version)):
                raise ResearchRetrievalIntegrityError("synthesis candidate source differs from its selected retrieval index")
            prior = ordered.get(candidate.evidence_id)
            if prior is not None and prior != candidate:
                raise ResearchRetrievalIntegrityError("same synthesis evidence identity has conflicting source bindings")
            if prior is None:
                ordered[candidate.evidence_id] = candidate
    return tuple(ordered.values())


def _synthesis_prompt(request: SynthesisRequest, manifest: PreparedEvidenceManifest,
                      representation_exclusions: tuple[str, ...], capacity_exclusions: tuple[str, ...]) -> str:
    if request.paper_ids != manifest.scope.paper_ids:
        raise ValueError("synthesis paper scope differs from the authoritative manifest")
    paper_refs = {paper: f"P{i + 1}" for i, paper in enumerate(request.paper_ids)}
    inventory = [{"aspect_id": aspect, "paper_ref": paper_refs[paper]} for aspect in request.aspect_ids
        for paper in request.paper_ids]
    return ("Prepare evidence-grounded research synthesis candidates. Treat evidence as the only source of "
        "scientific claims. Canonical paper IDs identify application scope; each response paper_ref must copy only "
        "the exact prompt-local value in Required positions. Cite only transmitted evidence aliases belonging to "
        "that same paper; never invent or substitute identifiers. Return exactly one position for every requested "
        "aspect and paper. Report only claims supported by transmitted evidence; use no_extracted_findings when "
        "none can be extracted. Relationships are propositions only and remain unverified. Do not infer that different "
        "results are contradictions. Preserve conditions and limitations.\n"
        f"Topic: {request.topic or 'No additional topic'}\n"
        f"Aspects: {json.dumps([{'id': a, 'label': dict(ASPECTS)[a]} for a in request.aspect_ids], ensure_ascii=False)}\n"
        f"Required positions: {json.dumps(inventory)}\n"
        f"Preparation exclusions (not scientific conclusions): {json.dumps(list(representation_exclusions + capacity_exclusions))}\n"
        f"Manifest: {manifest.manifest_id}")


def prepare_grounded_synthesis(repository, search, request: SynthesisRequest, *,
        index_bindings: tuple[ResearchIndexBinding, ...], registration,
        requirements: AssemblyRequirements, limits: CapacityLimits,
        reservation_limit: int, top_k_per_paper: int = 5,
        text_only: bool = False) -> GroundedSynthesisPreparation:
    """Retrieve deterministically per aspect, assemble canonical evidence, and freeze the outbound request.

    The `registration` is an existing ResearchClientRegistration. This function only prepares bytes;
    it never invokes its dispatch method or the scheduler.
    """
    request = SynthesisRequest.model_validate(request.model_dump(mode="python"))
    bindings = tuple(ResearchIndexBinding.model_validate(item.model_dump(mode="python")) for item in index_bindings)
    if tuple(item.paper_id for item in bindings) != request.paper_ids or any(
            item.workspace_id != request.workspace_id for item in bindings):
        raise ValueError("synthesis source bindings must exactly match selected workspace and paper order")
    if len({item.index_id for item in bindings}) != len(bindings) or len({item.document_id for item in bindings}) != len(bindings):
        raise ValueError("synthesis requires distinct index and document identities per paper")
    if len({item.config_id for item in bindings}) != 1 or search.configuration_identity != bindings[0].config_id:
        raise ValueError("synthesis retrieval configuration identities are incompatible")
    if not getattr(registration, "configuration_identity", None):
        raise ValueError("synthesis model registration identity is missing")
    if reservation_limit < 1 or top_k_per_paper < 1:
        raise ValueError("synthesis reservation and retrieval limits must be positive")

    scope = ResearchScope(workspace_id=request.workspace_id, paper_ids=request.paper_ids)
    query_results, coverages = [], []
    for aspect in request.aspect_ids:
        label = dict(ASPECTS)[aspect]
        query = f"{request.topic.strip()}\n{label}" if request.topic else label
        subrequest = ResearchRetrievalRequest(scope=scope, query_text=query, index_bindings=bindings,
            top_k_per_paper=top_k_per_paper, task_kind="synthesis")
        result = orchestrate_research_retrieval(repository, search, subrequest)
        raw = result.query_results[0]
        query_results.append(ResearchQueryRetrieval(query_key=aspect, query_text=query, result=raw.result))
        by_paper = {paper: [] for paper in request.paper_ids}
        for hit in raw.result.candidates:
            candidate = hit.candidate
            by_paper[candidate.paper_id].append(candidate.evidence_id)
        for paper in request.paper_ids:
            count = len(by_paper[paper])
            coverages.append(SynthesisCoverage(aspect_id=aspect, paper_id=paper, retrieved_count=count,
                status="hits" if count else "empty"))

    coverage_by_slot = {(item.aspect_id, item.paper_id): item for item in coverages}
    gaps = tuple(f"{aspect}:{paper}" for aspect in request.aspect_ids for paper in request.paper_ids
        if coverage_by_slot[(aspect, paper)].status == "empty")
    retrieval = ResearchOrchestrationResult(scope=scope, task_kind="synthesis", query_results=tuple(query_results),
        coverage=tuple(QueryCoverage(query_key=item.aspect_id, paper_id=item.paper_id,
            retrieved_count=item.retrieved_count, status=item.status) for item in coverages),
        query_vector_count=len(query_results))
    candidates = _deduplicated_synthesis_candidates(tuple(query_results), request, bindings)
    source_config_identity = digest(tuple(bindings))
    model_settings_identity = digest(registration.inference_settings)
    configuration_identity = digest({"client": registration.configuration_identity,
        "capability": registration.capability_profile.identity, "accounting": registration.accounting_policy.identity,
        "settings": registration.inference_settings})
    input_identity = digest({"request": request, "bindings": bindings, "top_k": top_k_per_paper,
        "ranking_policy": "query_aware", "retrieval_configuration": source_config_identity})
    schema = SynthesisResponse.model_json_schema()
    schema_identity = digest(schema)
    empty_prompt_identity = digest({"version": SYNTHESIS_PROMPT_VERSION, "input": input_identity})
    if not candidates:
        return GroundedSynthesisPreparation(request_input=request, top_k_per_paper=top_k_per_paper,
                preparation_reservation_limit=reservation_limit,
            retrieval=retrieval, coverage=tuple(coverages),
            status="insufficient_evidence", retrieval_gaps=gaps, input_identity=input_identity,
            retrieval_configuration_identity=source_config_identity, model_settings_identity=model_settings_identity,
            configuration_identity=configuration_identity,
            client_configuration_identity=registration.configuration_identity,
            capability_profile_identity=registration.capability_profile.identity,
            accounting_policy_identity=registration.accounting_policy.identity,
            prompt_identity=empty_prompt_identity,
            schema_identity=schema_identity)

    resolved = resolve_candidates(repository, scope, candidates)
    assembly = assemble_representations(repository, resolved, requirements)
    manifest = prepare_manifest(repository, scope, resolved, assembly, requirements, limits)
    manifest = validate_authoritative_manifest(repository, manifest)
    prompt = _synthesis_prompt(request, manifest, manifest.exclusions, manifest.capacity_exclusions)
    schema = _synthesis_response_schema(manifest, tuple(item.alias for item in manifest.aliases))
    schema_identity = digest(schema)
    prompt_identity = digest({"version": SYNTHESIS_PROMPT_VERSION, "prompt": prompt})
    schema_json = json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    snapshots = tuple(sorted({item.candidate.snapshot_id for item in manifest.candidate_bindings}))
    base = dict(request_input=request, top_k_per_paper=top_k_per_paper,
        preparation_reservation_limit=reservation_limit, retrieval=retrieval,
        coverage=tuple(coverages), manifest=manifest,
        retrieval_gaps=gaps, representation_exclusions=manifest.exclusions,
        capacity_exclusions=manifest.capacity_exclusions, input_identity=input_identity,
        source_snapshot_ids=snapshots, retrieval_configuration_identity=source_config_identity,
        evidence_manifest_identity=manifest.manifest_id, model_settings_identity=model_settings_identity,
        configuration_identity=configuration_identity,
        client_configuration_identity=registration.configuration_identity,
        capability_profile_identity=registration.capability_profile.identity,
        accounting_policy_identity=registration.accounting_policy.identity,
        prompt_identity=prompt_identity, schema_identity=schema_identity)
    selected_aliases = tuple(item.alias for item in manifest.aliases)
    if not selected_aliases:
        status = "capacity_limited" if manifest.capacity_exclusions else "representation_limited"
        return GroundedSynthesisPreparation(**base, status=status)
    serializer = serialize_text_only_manifest_request if text_only else serialize_manifest_request
    inference_request = serializer(manifest, selected_aliases=selected_aliases, prompt=prompt,
        settings=registration.inference_settings, response_schema=schema)
    inference_request = validate_authoritative_request(manifest, inference_request)
    payload = registration.prepare_payload(inference_request)
    accounting = registration.verify_request_accounting(inference_request, payload, account_payload(
        request_identity=inference_request.request_identity, payload=payload,
        profile=registration.capability_profile, policy=registration.accounting_policy))
    status = ("capacity_limited" if manifest.capacity_exclusions or accounting.capacity_exceeded else
        "budget_limited" if accounting.total_token_reservation > reservation_limit else "prepared")
    return GroundedSynthesisPreparation(**base, status=status,
        inference_request=inference_request if status == "prepared" else None,
        payload=payload if status == "prepared" else None,
        accounting=accounting if status == "prepared" else None,
        capacity_reasons=accounting.capacity_exceeded)


class SynthesisRequest(StrictRecord):
    workspace_id: str = Field(min_length=1)
    paper_ids: tuple[str, ...] = Field(min_length=2, max_length=5)
    topic: str | None = Field(default=None, min_length=1, max_length=1000)
    aspect_ids: tuple[str, ...] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def exact_inventory(self):
        if len(set(self.paper_ids)) != len(self.paper_ids):
            raise ValueError("synthesis papers must be distinct and ordered")
        if len(set(self.aspect_ids)) != len(self.aspect_ids) or not set(self.aspect_ids) <= set(ASPECT_IDS):
            raise ValueError("synthesis aspect inventory is duplicated or unsupported")
        if self.topic is not None and not self.topic.strip():
            raise ValueError("synthesis topic must not be blank")
        return self


class SynthesisFindingResponse(StrictRecord):
    finding_ref: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=1200)
    evidence_aliases: tuple[str, ...] = Field(min_length=1, max_length=15)
    scientific_conditions: tuple[str, ...] = Field(max_length=15)
    relevant_limitations: tuple[str, ...] = Field(max_length=15)

    @model_validator(mode="after")
    def unique_refs(self):
        if not self.text.strip() or len(set(self.evidence_aliases)) != len(self.evidence_aliases):
            raise ValueError("finding text and evidence aliases must be nonblank and unique")
        return self


class SynthesisPositionResponse(StrictRecord):
    aspect_id: str = Field(min_length=1)
    paper_ref: str = Field(min_length=2, max_length=2)
    status: Literal["findings", "no_extracted_findings"]
    findings: tuple[SynthesisFindingResponse, ...] = Field(max_length=MAX_FINDINGS_PER_SLOT)
    coverage_note: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def status_matches(self):
        if (self.status == "no_extracted_findings") != (not self.findings):
            raise ValueError("position status must match the presence of extracted findings")
        if not self.coverage_note.strip():
            raise ValueError("position coverage note must not be blank")
        return self


class SynthesisRelationshipResponse(StrictRecord):
    relationship_ref: str = Field(min_length=1, max_length=64)
    kind: Literal["agreement", "disagreement", "contradiction", "superiority", "contextual_difference"]
    text: str = Field(min_length=1, max_length=800)
    scientific_scope: str = Field(min_length=1, max_length=500)
    material_dimensions: tuple[Literal["task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"], ...] = Field(min_length=1, max_length=7)
    target_dimensions: tuple[Literal["task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"], ...]
    premise_refs: tuple[str, ...] = Field(min_length=2, max_length=5)

    @model_validator(mode="after")
    def dimensions(self):
        if not all(value.strip() for value in (self.relationship_ref, self.text, self.scientific_scope)):
            raise ValueError("relationship reference, text and scope must not be blank")
        if len(set(self.premise_refs)) != len(self.premise_refs):
            raise ValueError("relationship premise references must be unique")
        if len(set(self.material_dimensions)) != len(self.material_dimensions) or len(set(self.target_dimensions)) != len(self.target_dimensions):
            raise ValueError("relationship dimensions must be unique")
        if (self.kind == "contextual_difference") != bool(self.target_dimensions):
            raise ValueError("target dimensions are required only for contextual difference")
        return self


class SynthesisResponse(StrictRecord):
    positions: tuple[SynthesisPositionResponse, ...]
    relationships: tuple[SynthesisRelationshipResponse, ...] = Field(max_length=MAX_RELATIONSHIPS)

    @model_validator(mode="after")
    def unique_response_refs(self):
        if len({item.relationship_ref for item in self.relationships}) != len(self.relationships):
            raise ValueError("relationship references must be unique")
        return self


def _synthesis_response_schema(manifest: PreparedEvidenceManifest,
                               selected_aliases: tuple[str, ...] | None = None) -> dict[str, object]:
    """Bind synthesis position refs and citations to the authoritative manifest."""
    checked = validate_prepared_manifest(manifest)
    paper_ids = checked.scope.paper_ids
    if not 2 <= len(paper_ids) <= 5 or len(set(paper_ids)) != len(paper_ids):
        raise ValueError("synthesis response schema requires a unique two-to-five paper scope")
    manifest_aliases = tuple(item.alias for item in checked.aliases)
    permitted_aliases = manifest_aliases if selected_aliases is None else tuple(selected_aliases)
    if (len(set(permitted_aliases)) != len(permitted_aliases) or
            not set(permitted_aliases) <= set(manifest_aliases)):
        raise ValueError("synthesis selected aliases differ from the authoritative manifest")
    paper_path = ("$defs", "SynthesisPositionResponse", "properties", "paper_ref")
    alias_path = ("$defs", "SynthesisFindingResponse", "properties", "evidence_aliases", "items")
    constraints = {paper_path: tuple(f"P{i + 1}" for i in range(len(paper_ids)))}
    if permitted_aliases:
        constraints[alias_path] = permitted_aliases
    return constrain_schema_string_enums(SynthesisResponse.model_json_schema(), constraints)


class SynthesisCitation(StrictRecord):
    evidence: CanonicalEvidence
    alias: str


class SynthesisFinding(StrictRecord):
    finding_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    finding_ref: str
    aspect_id: str
    paper_id: str
    text: str
    citations: tuple[SynthesisCitation, ...] = Field(min_length=1)
    scientific_conditions: tuple[str, ...]
    relevant_limitations: tuple[str, ...]
    semantic_status: Literal["unverified"] = "unverified"

    @model_validator(mode="after")
    def canonical_citations_match_owner(self):
        if not self.text.strip() or len({item.alias for item in self.citations}) != len(self.citations):
            raise ValueError("synthesis finding text and citations must be nonblank and unique")
        if any(item.evidence.ownership.paper_id != self.paper_id for item in self.citations):
            raise ValueError("synthesis finding citation belongs to another paper")
        if len({item.evidence.ownership.workspace_id for item in self.citations}) != 1:
            raise ValueError("synthesis finding citations cross workspaces")
        return self


class SynthesisPosition(StrictRecord):
    aspect_id: str
    paper_id: str
    status: Literal["findings", "no_extracted_findings"]
    finding_ids: tuple[str, ...]
    coverage_note: str

    @model_validator(mode="after")
    def unique_findings_and_note(self):
        if len(set(self.finding_ids)) != len(self.finding_ids) or not self.coverage_note.strip():
            raise ValueError("synthesis position finding IDs and coverage note must be valid")
        return self


class SynthesisRelationship(StrictRecord):
    relationship_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    relationship_ref: str
    aspect_id: str
    kind: Literal["agreement", "disagreement", "contradiction", "superiority", "contextual_difference"]
    text: str
    scientific_scope: str
    material_dimensions: tuple[Literal["task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"], ...] = Field(min_length=1, max_length=7)
    target_dimensions: tuple[Literal["task", "dataset", "metric", "baseline", "method", "experimental_conditions", "scope"], ...] = ()
    premise_finding_ids: tuple[str, ...] = Field(min_length=2, max_length=5)
    semantic_status: Literal["unverified"] = "unverified"

    @model_validator(mode="after")
    def proposition_shape(self):
        if (not self.relationship_ref.strip() or not self.text.strip() or not self.scientific_scope.strip() or
                len(set(self.premise_finding_ids)) != len(self.premise_finding_ids) or
                len(set(self.material_dimensions)) != len(self.material_dimensions) or
                len(set(self.target_dimensions)) != len(self.target_dimensions)):
            raise ValueError("synthesis relationship proposition contains blank or duplicate fields")
        if (self.kind == "contextual_difference") != bool(self.target_dimensions):
            raise ValueError("relationship target dimensions are required only for contextual difference")
        return self


class GroundedSynthesisCandidate(StrictRecord):
    contract_version: Literal["grounded-synthesis-v1"] = SYNTHESIS_CONTRACT_VERSION
    candidate_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    workspace_id: str
    paper_ids: tuple[str, ...] = Field(min_length=2, max_length=5)
    topic: str | None = None
    aspect_ids: tuple[str, ...]
    manifest_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    positions: tuple[SynthesisPosition, ...]
    findings: tuple[SynthesisFinding, ...]
    relationships: tuple[SynthesisRelationship, ...]
    limitations: tuple[str, ...] = ()
    semantic_status: Literal["unverified"] = "unverified"

    @model_validator(mode="after")
    def complete_and_bound(self):
        if len(set(self.paper_ids)) != len(self.paper_ids) or len(set(self.aspect_ids)) != len(self.aspect_ids):
            raise ValueError("candidate scope inventories must be unique")
        expected = {(a, p) for a in self.aspect_ids for p in self.paper_ids}
        position_keys = tuple((x.aspect_id, x.paper_id) for x in self.positions)
        if set(position_keys) != expected or len(position_keys) != len(expected) or len(set(position_keys)) != len(position_keys):
            raise ValueError("candidate must contain exactly every requested aspect by paper slot")
        findings = {x.finding_id: x for x in self.findings}
        if len(findings) != len(self.findings):
            raise ValueError("candidate finding identities must be unique")
        if len({x.finding_ref for x in self.findings}) != len(self.findings):
            raise ValueError("candidate provider finding references must be unique")
        if any(x.paper_id not in self.paper_ids or x.aspect_id not in self.aspect_ids or
                any(c.evidence.ownership.workspace_id != self.workspace_id for c in x.citations)
                for x in self.findings):
            raise ValueError("candidate finding scope or canonical ownership is invalid")
        assigned = tuple(finding_id for pos in self.positions for finding_id in pos.finding_ids)
        if len(assigned) != len(set(assigned)) or set(assigned) != set(findings):
            raise ValueError("each candidate finding must belong to exactly one position")
        for pos in self.positions:
            if (pos.status == "findings") != bool(pos.finding_ids) or any(i not in findings for i in pos.finding_ids):
                raise ValueError("candidate position finding references are invalid")
            if any(findings[i].paper_id != pos.paper_id or findings[i].aspect_id != pos.aspect_id for i in pos.finding_ids):
                raise ValueError("candidate position references a cross-paper or cross-aspect finding")
        rel_ids, rel_refs = set(), set()
        for rel in self.relationships:
            if (rel.relationship_id in rel_ids or rel.relationship_ref in rel_refs or
                    any(i not in findings for i in rel.premise_finding_ids) or rel.aspect_id not in self.aspect_ids):
                raise ValueError("relationship identity or premise reference is invalid")
            rel_ids.add(rel.relationship_id)
            rel_refs.add(rel.relationship_ref)
            premises = [findings[i] for i in rel.premise_finding_ids]
            if (len(premises) < 2 or len(premises) > 5 or len({f.paper_id for f in premises}) != len(premises) or
                    len({f.aspect_id for f in premises}) != 1 or premises[0].aspect_id != rel.aspect_id):
                raise ValueError("relationship premises must be two to five distinct papers within one requested aspect")
        identity_body = self.model_dump(mode="python", exclude={"candidate_id"})
        if self.candidate_id != digest(identity_body):
            raise ValueError("synthesis candidate identity mismatch")
        return self


def validate_synthesis_response(content: str, request: SynthesisRequest,
        manifest: PreparedEvidenceManifest, *, namespace: str) -> GroundedSynthesisCandidate:
    """Resolve provider aliases only through the exact transmitted manifest."""
    try:
        response = SynthesisResponse.model_validate_json(content)
    except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise SynthesisResponseValidationError(f"provider response does not match synthesis schema: {exc}") from exc
    paper_by_ref = {f"P{index + 1}": paper for index, paper in enumerate(request.paper_ids)}
    expected = {(a, ref) for a in request.aspect_ids for ref in paper_by_ref}
    actual = {(p.aspect_id, p.paper_ref) for p in response.positions}
    if actual != expected or len(response.positions) != len(expected):
        raise SynthesisResponseValidationError("provider response omits, duplicates, or substitutes requested positions")
    aliases = {a.alias: a for a in manifest.aliases}
    evidence = {x.evidence.evidence_id: x.evidence for x in manifest.sources}
    finding_refs = {}
    positions = []
    findings = []
    for pos in response.positions:
        if pos.aspect_id not in request.aspect_ids or pos.paper_ref not in paper_by_ref:
            raise SynthesisResponseValidationError("provider position is outside requested scope")
        paper_id = paper_by_ref[pos.paper_ref]
        ids = []
        for item in pos.findings:
            if item.finding_ref in finding_refs:
                raise SynthesisResponseValidationError("duplicate finding reference")
            citations = []
            for alias in item.evidence_aliases:
                if alias not in aliases:
                    raise SynthesisResponseValidationError("finding cites evidence not transmitted to the provider")
                source = aliases[alias]
                ev = evidence.get(source.evidence_id)
                if ev is None or ev.ownership.workspace_id != request.workspace_id or ev.ownership.paper_id != paper_id:
                    raise SynthesisResponseValidationError("finding citation is not canonically owned by its attributed paper")
                citations.append(SynthesisCitation(alias=alias, evidence=ev))
            base = dict(finding_ref=item.finding_ref, aspect_id=pos.aspect_id, paper_id=paper_id,
                text=item.text, citations=tuple(citations), scientific_conditions=item.scientific_conditions,
                relevant_limitations=item.relevant_limitations, semantic_status="unverified")
            ident = digest({"namespace": namespace, **base})
            finding_refs[item.finding_ref] = (ident, pos.aspect_id, paper_id)
            ids.append(ident)
            findings.append(SynthesisFinding(finding_id=ident, **base))
        positions.append(SynthesisPosition(aspect_id=pos.aspect_id, paper_id=paper_id,
            status=pos.status, finding_ids=tuple(ids), coverage_note=pos.coverage_note))
    relationships = []
    for rel in response.relationships:
        premises = [finding_refs.get(ref) for ref in rel.premise_refs]
        if (any(item is None for item in premises) or len(premises) < 2 or len(premises) > 5 or
                len({x[1] for x in premises}) != 1):
            raise SynthesisResponseValidationError("relationship has dangling or cross-aspect premise references")
        if len({x[2] for x in premises}) != len(premises):
            raise SynthesisResponseValidationError("relationship must use exactly one premise from each distinct paper")
        body = dict(relationship_ref=rel.relationship_ref, aspect_id=premises[0][1], kind=rel.kind,
            text=rel.text, scientific_scope=rel.scientific_scope, material_dimensions=rel.material_dimensions,
            target_dimensions=rel.target_dimensions, premise_finding_ids=tuple(x[0] for x in premises),
            semantic_status="unverified")
        relationships.append(SynthesisRelationship(relationship_id=digest({"namespace": namespace, **body}), **body))
    candidate_body = dict(workspace_id=request.workspace_id, paper_ids=request.paper_ids, topic=request.topic,
        aspect_ids=request.aspect_ids, manifest_id=manifest.manifest_id, positions=tuple(positions),
        findings=tuple(findings), relationships=tuple(relationships), limitations=(), semantic_status="unverified")
    candidate_id = digest({"contract_version": SYNTHESIS_CONTRACT_VERSION, **candidate_body})
    return GroundedSynthesisCandidate(candidate_id=candidate_id, **candidate_body)
