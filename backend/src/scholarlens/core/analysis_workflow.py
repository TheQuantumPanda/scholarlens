"""Durable, paper-isolated execution for grouped structured analysis.

This workflow uses schema-v8 scheduler and result/cache records. Dispatch remains
disabled by default in the scheduler and every provider call requires that boundary.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import datetime, timezone
from typing import Literal, Protocol

from pydantic import Field, model_validator

from scholarlens.core.accounting import PreparedOutboundPayload, RequestAccounting, account_payload
from scholarlens.core.analysis import EXTRACTION_GROUPS, ExtractionGroup
from scholarlens.core.inference import PreparedInferenceRequest, serialize_manifest_request
from scholarlens.core.evidence import StrictRecord
from scholarlens.core.research_evidence import PreparedEvidenceManifest
from scholarlens.core.research_retrieval import ResearchOrchestrationResult
from scholarlens.core.research_scheduler import (ConsentConfirmation, OperationAuthorization,
    ResearchInferenceScheduler, StagePermission, manifest_permissions,
    validate_authoritative_manifest, validate_authoritative_request)
from scholarlens.core.structured_analysis import (ANALYSIS_CONTRACT_VERSION, PROMPT_VERSION,
    AnalysisPreparationError, AnalysisResponseError, NoRetrievedEvidenceError,
    ValidatedAnalysisGroup, group_identity, group_prompt, prepare_analysis_group,
    prepare_group_manifest, response_model, validate_analysis_response)
from scholarlens.storage.research import (ResearchCacheContract, ResearchPersistence,
    ResearchResultContract, ResearchResultDependency, ResearchResultProvenance,
    accounting_identity)
from scholarlens.storage.repository import LocalRepository, NotFoundError


def _digest(value: object) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False, default=lambda item: item.model_dump(mode="json") if hasattr(item, "model_dump") else str(item))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class PlannedGroup(StrictRecord):
    paper_id: str
    group_name: str
    status: Literal["ready", "cached", "insufficient_evidence", "capacity_limited", "preparation_failed"]
    manifest: PreparedEvidenceManifest | None = None
    request: PreparedInferenceRequest | None = None
    group_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    configuration_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    client_configuration_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    capability_profile_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    accounting_policy_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    source_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    retrieval_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    payload: PreparedOutboundPayload | None = None
    accounting: RequestAccounting | None = None
    cache_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    workflow_identity: str | None = None
    prompt_identity: str | None = None
    schema_identity: str | None = None
    source_snapshot_ids: tuple[str, ...] = ()
    index_ids: tuple[str, ...] = ()
    index_bindings: tuple[tuple[str, str, str], ...] = ()
    reason: str | None = None

    @model_validator(mode="after")
    def state_shape(self):
        if self.status in {"ready", "cached"}:
            if any(value is None for value in (self.manifest, self.request, self.group_identity,
                    self.configuration_identity, self.client_configuration_identity, self.payload, self.accounting)):
                raise ValueError("ready analysis groups require exact prepared request bindings")
        if (self.status == "cached") != (self.cache_result_id is not None):
            raise ValueError("cached group status must bind exactly one persisted result")
        return self


class PlannedPaper(StrictRecord):
    paper_id: str
    groups: tuple[PlannedGroup, ...] = Field(min_length=3, max_length=3)

    @model_validator(mode="after")
    def exact_groups(self):
        if tuple(group.group_name for group in self.groups) != tuple(group.name for group in EXTRACTION_GROUPS):
            raise ValueError("paper plan must contain all established groups in stable order")
        if any(group.paper_id != self.paper_id for group in self.groups):
            raise ValueError("paper plan contains cross-paper group data")
        return self


class AnalysisBatchPlan(StrictRecord):
    workspace_id: str
    paper_ids: tuple[str, ...] = Field(min_length=1, max_length=5)
    papers: tuple[PlannedPaper, ...] = Field(min_length=1, max_length=5)
    aggregate_budget: int = Field(ge=1)
    planned_reservation: int = Field(ge=0)
    uncached_reservation: int = Field(ge=0)
    authorization_expires_at: float = Field(gt=0, allow_inf_nan=False)
    execution_binding: str | None = None
    plan_identity: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def valid_identity(self):
        if len(set(self.paper_ids)) != len(self.paper_ids) or tuple(item.paper_id for item in self.papers) != self.paper_ids:
            raise ValueError("batch paper order must be unique and match paper plans")
        if self.uncached_reservation > self.aggregate_budget:
            raise ValueError("planned analysis exceeds aggregate authorization budget")
        expected_uncached = sum(group.accounting.total_token_reservation for paper in self.papers
            for group in paper.groups if group.status == "ready" and group.accounting is not None)
        if self.uncached_reservation != expected_uncached:
            raise ValueError("uncached reservation does not match planned requests")
        if self.plan_identity != _plan_identity(self):
            raise ValueError("analysis batch plan identity mismatch")
        return self


def _plan_payload(plan: AnalysisBatchPlan) -> dict[str, object]:
    return {
        "workspace_id": plan.workspace_id, "paper_ids": plan.paper_ids,
        "aggregate_budget": plan.aggregate_budget, "planned_reservation": plan.planned_reservation,
        "uncached_reservation": plan.uncached_reservation,
        "authorization_expires_at": plan.authorization_expires_at,
        "papers": [{"paper_id": paper.paper_id, "groups": [{
            "group_name": group.group_name, "status": group.status,
            "cache_result_id": group.cache_result_id,
            "manifest_id": None if group.manifest is None else group.manifest.manifest_id,
            "request_identity": None if group.request is None else group.request.request_identity,
            "group_identity": group.group_identity, "configuration_identity": group.configuration_identity,
            "client_configuration_identity": group.client_configuration_identity,
            "capability_profile_identity": group.capability_profile_identity,
            "accounting_policy_identity": group.accounting_policy_identity,
            "source_identity": group.source_identity, "retrieval_identity": group.retrieval_identity,
            "workflow_identity": group.workflow_identity, "prompt_identity": group.prompt_identity,
            "schema_identity": group.schema_identity,
            "source_snapshot_ids": group.source_snapshot_ids,
            "index_ids": group.index_ids, "index_bindings": group.index_bindings,
            "payload_identity": None if group.payload is None else group.payload.payload_identity,
            "accounting": None if group.accounting is None else group.accounting.model_dump(mode="json"),
        } for group in paper.groups]} for paper in plan.papers],
        "execution_binding": plan.execution_binding,
    }


def _plan_identity(plan: AnalysisBatchPlan) -> str:
    return _digest(_plan_payload(plan))


class BatchConsentGrant(StrictRecord):
    plan_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    receipt_id: str = Field(min_length=16)
    approved_paper_ids: tuple[str, ...] = Field(min_length=1, max_length=5)
    approved_reserved_tokens: int = Field(ge=1)
    new_reserved_tokens: int = Field(ge=1)
    authorization_identities: tuple[str, ...] = Field(min_length=1, max_length=5)
    existing_operations: tuple[tuple[str, str, int], ...] = ()


class PaperOperationReceipt(StrictRecord):
    plan_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    paper_id: str
    authorization_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    receipt_id: str = Field(min_length=16)


class AnalysisBatchConsentBoundary(Protocol):
    """Trusted consent UI: consumes one batch confirmation and mints unique paper receipts."""
    async def obtain_batch_confirmation(self, plan: AnalysisBatchPlan,
            authorizations: tuple[OperationAuthorization, ...],
            existing_operations: tuple[tuple[str, str, int], ...]) -> BatchConsentGrant | None: ...
    async def bind_paper_receipt(self, grant: BatchConsentGrant, plan: AnalysisBatchPlan,
                                 authorization: OperationAuthorization) -> PaperOperationReceipt | None: ...
    async def obtain_consent(self, authorization: OperationAuthorization) -> ConsentConfirmation | None: ...


class AnalysisGroupResult(StrictRecord):
    paper_id: str
    group_name: str
    status: Literal["extracted", "partial_evidence", "insufficient_evidence", "cached",
        "capacity_limited", "preparation_failed", "invalid_response", "execution_failed",
        "rate_limited", "cancelled", "outcome_unknown", "not_attempted"]
    execution_source: Literal["cache", "recovered", "previous_authorization", "new_authorization"] | None = None
    current_configuration_eligible: bool | None = None
    representation_exclusions: tuple[str, ...] = ()
    result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    result: ValidatedAnalysisGroup | None = None
    reason: str | None = None


class SavedAnalysisGroup(StrictRecord):
    """Authoritatively reopened historical structured-analysis group result."""
    paper_id: str
    group_name: str
    status: Literal["extracted", "partial_evidence", "insufficient_evidence"]
    result_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    operation_id: str
    attempt_id: str
    manifest_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    result: ValidatedAnalysisGroup
    execution_source: Literal["saved_history"] = "saved_history"
    representation_exclusions: tuple[str, ...] = ()


class AnalysisWorkflowResult(StrictRecord):
    plan_identity: str
    status: Literal["completed", "partial", "failed", "cancelled", "rate_limited", "outcome_unknown"]
    groups: tuple[AnalysisGroupResult, ...]


class AnalysisPlanningError(ValueError):
    pass


class StructuredAnalysisWorkflow:
    """Plan, authorize, execute, persist, recover and reuse grouped paper analysis."""

    def __init__(self, *, repository: LocalRepository, scheduler: ResearchInferenceScheduler,
                 consent: AnalysisBatchConsentBoundary, persistence: ResearchPersistence | None = None,
                 utc_now=lambda: datetime.now(timezone.utc), monotonic=lambda: 0.0):
        self.repository = repository
        self.scheduler = scheduler
        self.consent = consent
        if not scheduler.uses_consent_provider(consent):
            raise ValueError("batch consent boundary must also be the scheduler's trusted consent provider")
        self.persistence = persistence or ResearchPersistence(repository)
        self.utc_now = utc_now
        self.monotonic = monotonic
        self._execution_lock = asyncio.Lock()

    def plan(self, retrieval: ResearchOrchestrationResult, *, paper_ids: tuple[str, ...],
             configuration_identity: str, aggregate_budget: int, authorization_expires_at: float,
             requirements, limits, text_only: bool = False,
             execution_binding: str | None = None) -> AnalysisBatchPlan:
        return self._plan(retrieval, paper_ids=paper_ids, configuration_identity=configuration_identity,
            aggregate_budget=aggregate_budget, authorization_expires_at=authorization_expires_at,
            requirements=requirements, limits=limits, text_only=text_only,
            execution_binding=execution_binding, recovery_only=False)

    def plan_for_recovery(self, retrieval: ResearchOrchestrationResult, *, paper_ids: tuple[str, ...],
             configuration_identity: str, aggregate_budget: int, authorization_expires_at: float,
             requirements, limits, text_only: bool = False,
             execution_binding: str | None = None) -> AnalysisBatchPlan:
        """Rebuild exact analysis request bindings for non-dispatching reconciliation."""
        return self._plan(retrieval, paper_ids=paper_ids, configuration_identity=configuration_identity,
            aggregate_budget=aggregate_budget, authorization_expires_at=authorization_expires_at,
            requirements=requirements, limits=limits, text_only=text_only,
            execution_binding=execution_binding, recovery_only=True)

    def _plan(self, retrieval: ResearchOrchestrationResult, *, paper_ids: tuple[str, ...],
             configuration_identity: str, aggregate_budget: int, authorization_expires_at: float,
             requirements, limits, text_only: bool, execution_binding: str | None,
             recovery_only: bool) -> AnalysisBatchPlan:
        retrieval = ResearchOrchestrationResult.model_validate(retrieval.model_dump(mode="python"))
        if retrieval.task_kind != "structured_analysis" or retrieval.scope.paper_ids != paper_ids:
            raise AnalysisPlanningError("retrieval scope must exactly match selected paper order")
        if not paper_ids or len(paper_ids) > 5 or len(set(paper_ids)) != len(paper_ids):
            raise AnalysisPlanningError("analysis requires one to five unique papers")
        if aggregate_budget < 1 or (not recovery_only and authorization_expires_at <= self.monotonic()):
            raise AnalysisPlanningError("aggregate budget and future authorization expiry are required")
        registration = self.scheduler.registered_client(configuration_identity)
        papers: list[PlannedPaper] = []
        total_uncached_reservation = 0
        total_request_reservation = 0
        for paper_id in paper_ids:
            groups: list[PlannedGroup] = []
            try:
                self._authoritative_paper_indexes(retrieval, paper_id)
            except Exception as exc:
                papers.append(PlannedPaper(paper_id=paper_id, groups=tuple(PlannedGroup(
                    paper_id=paper_id, group_name=group.name, status="preparation_failed",
                    reason=f"index provenance unavailable: {type(exc).__name__}") for group in EXTRACTION_GROUPS)))
                continue
            for group in EXTRACTION_GROUPS:
                group_indexes = self._authoritative_paper_indexes(retrieval, paper_id,
                    query_keys=tuple(field.name for field in group.fields))
                retrieval_identity = self._paper_retrieval_identity(retrieval, paper_id, group, group_indexes)
                try:
                    manifest = prepare_group_manifest(self.repository, retrieval, paper_id,
                        group, requirements, limits)
                    prepared = prepare_analysis_group(manifest, group, registration.inference_settings,
                        retrieval_identity=retrieval_identity,
                        source_identity=self._source_identity(manifest), text_only=text_only)
                except NoRetrievedEvidenceError as exc:
                    groups.append(PlannedGroup(paper_id=paper_id, group_name=group.name,
                        status="insufficient_evidence", reason=str(exc)))
                    continue
                except Exception as exc:
                    groups.append(PlannedGroup(paper_id=paper_id, group_name=group.name,
                        status="preparation_failed", reason=type(exc).__name__))
                    continue
                if prepared.status != "prepared" or prepared.request is None:
                    groups.append(PlannedGroup(paper_id=paper_id, group_name=group.name,
                        status="capacity_limited" if prepared.status == "capacity_limited" else "preparation_failed",
                        manifest=manifest, reason=prepared.reason))
                    continue
                request = prepared.request
                payload = registration.prepare_payload(request)
                accounting = account_payload(request_identity=request.request_identity, payload=payload,
                    profile=registration.capability_profile, policy=registration.accounting_policy)
                accounting = registration.verify_request_accounting(request, payload, accounting)
                if accounting.capacity_exceeded:
                    groups.append(PlannedGroup(paper_id=paper_id, group_name=group.name,
                        status="capacity_limited", manifest=manifest, reason=",".join(accounting.capacity_exceeded)))
                    continue
                source_identity = self._source_identity(manifest)
                manifest = validate_authoritative_manifest(self.repository, manifest)
                validate_authoritative_request(manifest, request)
                identity = group_identity(source_identity=source_identity, retrieval_identity=retrieval_identity,
                    manifest=manifest, group=group, request=request)
                config_identity = _digest({"configuration": registration.configuration_identity,
                    "capability": registration.capability_profile.identity,
                    "accounting": registration.accounting_policy.identity,
                    "settings": registration.inference_settings})
                workflow_identity = _digest({"contract": ANALYSIS_CONTRACT_VERSION,
                    "workflow": "structured-paper-analysis", "group": group.name,
                    "fields": [field.name for field in group.fields]})
                prompt_identity = _digest({"version": PROMPT_VERSION, "prompt": group_prompt(group)})
                schema_identity = _digest(response_model(group).model_json_schema())
                snapshots = tuple(sorted({item.candidate.snapshot_id for item in manifest.candidate_bindings
                    if item.candidate.paper_id == paper_id}))
                index_bindings = group_indexes
                index_ids = tuple(sorted({item[0] for item in index_bindings}))
                cache_result_id = self._cached_result_id(workspace_id=retrieval.scope.workspace_id,
                    configuration_identity=config_identity, input_identity=identity,
                    workflow_identity=workflow_identity, prompt_identity=prompt_identity,
                    schema_identity=schema_identity, source_snapshot_ids=snapshots,
                    manifest=manifest, index_ids=index_ids, index_bindings=index_bindings,
                    paper_id=paper_id, group=group, request=request,
                    expected_payload_identity=payload.payload_identity,
                    expected_accounting_identity=accounting_identity(accounting),
                    client_configuration_identity=registration.configuration_identity,
                    capability_profile_identity=registration.capability_profile.identity,
                    accounting_policy_identity=registration.accounting_policy.identity)
                total_request_reservation += accounting.total_token_reservation
                if cache_result_id is None:
                    total_uncached_reservation += accounting.total_token_reservation
                groups.append(PlannedGroup(paper_id=paper_id, group_name=group.name,
                    status="cached" if cache_result_id else "ready", manifest=manifest, request=request,
                    group_identity=identity, configuration_identity=config_identity, payload=payload,
                    client_configuration_identity=registration.configuration_identity,
                    capability_profile_identity=registration.capability_profile.identity,
                    accounting_policy_identity=registration.accounting_policy.identity,
                    source_identity=source_identity, retrieval_identity=retrieval_identity,
                    accounting=accounting, cache_result_id=cache_result_id,
                    workflow_identity=workflow_identity, prompt_identity=prompt_identity,
                    schema_identity=schema_identity, source_snapshot_ids=snapshots,
                    index_ids=index_ids, index_bindings=index_bindings))
            papers.append(PlannedPaper(paper_id=paper_id, groups=tuple(groups)))
        if total_uncached_reservation > aggregate_budget:
            raise AnalysisPlanningError("uncached requests exceed the approved aggregate token budget")
        provisional = AnalysisBatchPlan.model_construct(workspace_id=retrieval.scope.workspace_id,
            paper_ids=paper_ids, papers=tuple(papers), aggregate_budget=aggregate_budget,
            planned_reservation=total_request_reservation, uncached_reservation=total_uncached_reservation,
            authorization_expires_at=authorization_expires_at, execution_binding=execution_binding,
            plan_identity="0" * 64)
        return AnalysisBatchPlan.model_validate({**provisional.model_dump(mode="python"),
            "plan_identity": _plan_identity(provisional)})

    def _authoritative_paper_indexes(self, retrieval: ResearchOrchestrationResult,
                                     paper_id: str,
                                     query_keys: tuple[str, ...] | None = None) -> tuple[tuple[str, str, str], ...]:
        bindings = { (binding.index_id, binding.snapshot_id, binding.config_id, binding.document_id)
            for query in retrieval.query_results if query_keys is None or query.query_key in query_keys
            for binding in query.result.index_bindings
            if binding.paper_id == paper_id }
        if not bindings:
            raise ValueError("paper retrieval has no index bindings")
        checked: set[tuple[str, str, str]] = set()
        with self.repository.database.connection() as db:
            for index_id, snapshot_id, config_id, document_id in bindings:
                row = db.execute("SELECT document_id,snapshot_id,config_id,state FROM retrieval_indexes "
                    "WHERE workspace_id=? AND index_id=?", (retrieval.scope.workspace_id, index_id)).fetchone()
                if row is None or (row["document_id"], row["snapshot_id"], row["config_id"], row["state"]) != (
                        document_id, snapshot_id, config_id, "ready"):
                    raise ValueError("retrieval index binding is stale or inconsistent")
                checked.add((index_id, row["snapshot_id"], row["config_id"]))
        return tuple(sorted(checked))

    @staticmethod
    def _paper_retrieval_identity(retrieval: ResearchOrchestrationResult, paper_id: str,
                                  group: ExtractionGroup,
                                  authoritative_indexes: tuple[tuple[str, str, str], ...]) -> str:
        """Hash only the selected paper's authoritative query hits and index bindings."""
        query_keys = {field.name for field in group.fields}
        return _digest({"task_kind": retrieval.task_kind,
            "workspace_id": retrieval.scope.workspace_id, "paper_id": paper_id,
            "authoritative_indexes": authoritative_indexes,
            "queries": [{"key": query.query_key, "query": query.query_text,
                "status": query.result.status,
                "bindings": [item.model_dump(mode="json") for item in query.result.index_bindings
                    if item.paper_id == paper_id],
                "candidates": [item.model_dump(mode="json") for item in query.result.candidates
                    if item.candidate.paper_id == paper_id]}
                for query in retrieval.query_results if query.query_key in query_keys],
            "coverage": [item.model_dump(mode="json") for item in retrieval.coverage
                if item.paper_id == paper_id and item.query_key in query_keys]})

    def _source_identity(self, manifest: PreparedEvidenceManifest) -> str:
        return _digest({"workspace_id": manifest.scope.workspace_id, "paper_ids": manifest.scope.paper_ids,
            "bindings": [item.model_dump(mode="json") for item in manifest.candidate_bindings],
            "sources": [{"evidence_id": item.evidence.evidence_id,
                "pdf_sha256": item.evidence.pdf_sha256,
                "extraction_revision": item.evidence.extraction_revision,
                "pipeline_version": item.evidence.pipeline_version,
                "schema_version": item.evidence.schema_version} for item in manifest.sources]})

    def _cached_result_id(self, *, workspace_id: str, configuration_identity: str,
            input_identity: str, workflow_identity: str, prompt_identity: str, schema_identity: str,
            source_snapshot_ids: tuple[str, ...], manifest: PreparedEvidenceManifest,
            index_ids: tuple[str, ...], index_bindings: tuple[tuple[str, str, str], ...],
        paper_id: str, group: ExtractionGroup, request: PreparedInferenceRequest,
        expected_payload_identity: str, expected_accounting_identity: str,
        client_configuration_identity: str, capability_profile_identity: str,
        accounting_policy_identity: str) -> str | None:
        now = self.utc_now().astimezone(timezone.utc)
        expected_cache = ResearchCacheContract.build(workspace_id=workspace_id,
            configuration_identity=configuration_identity, input_identity=input_identity,
            workflow_identity=workflow_identity, prompt_identity=prompt_identity,
            schema_identity=schema_identity, source_snapshot_ids=source_snapshot_ids,
            manifest_ids=(manifest.manifest_id,), index_ids=index_ids,
            index_bindings=index_bindings, cache=None, created_at_utc=now)
        cache_existed = True
        try:
            self.persistence.load_cache(workspace_id, expected_cache.cache_identity)
        except NotFoundError:
            cache_existed = False
        cache = self.persistence.eligible_cache(workspace_id, configuration_identity=configuration_identity,
            input_identity=input_identity, workflow_identity=workflow_identity, prompt_identity=prompt_identity,
            schema_identity=schema_identity, source_snapshot_ids=source_snapshot_ids,
            manifest_ids=(manifest.manifest_id,), index_ids=index_ids, index_bindings=index_bindings, now_utc=now)
        if cache is None:
            if cache_existed:
                raise AnalysisPlanningError("matching cache reference failed authoritative eligibility")
            return None
        result_id = cache.cache.get("result_id") if isinstance(cache.cache, dict) else None
        if not isinstance(result_id, str):
            self.persistence.invalidate_cache(workspace_id, cache.cache_identity)
            raise AnalysisPlanningError("matching cache entry does not reference a persisted result")
        try:
            result_record = self.persistence.eligible_reusable_result(workspace_id, result_id,
                eligibility="verification_candidate")
            result, provenance = self.persistence.load_result(workspace_id, result_id)
            checked = ValidatedAnalysisGroup.model_validate(result.result, strict=False)
            if provenance.result_id != result_record.result_id:
                raise ValueError("cache result provenance does not match its result")
            checked = self._revalidate_group_payload(checked, manifest, paper_id, group)
            self._validate_cached_record_binding(result_record, provenance, manifest, paper_id, group)
            operation = self.persistence.load_operation_contract(workspace_id, result_record.operation_id)
            authorization = self.persistence.load_authorization(workspace_id, operation.authorization_id)
            stage, stage_state = self.persistence.load_stage(workspace_id, result_record.operation_id, group.name)
            attempt = self.persistence.load_attempt(workspace_id, provenance.attempt_id)
            outcome = self.persistence.load_attempt_outcome(workspace_id, provenance.attempt_id)
            prepared_request, payload, accounting = self.persistence.load_prepared_request(
                workspace_id, result_record.operation_id, group.name, manifest)
            if (authorization.paper_ids != (paper_id,) or stage_state.state != "completed" or
                    stage.configuration_identity != client_configuration_identity or
                    stage.capability_profile_identity != capability_profile_identity or
                    stage.accounting_policy_identity != accounting_policy_identity or
                    (prepared_request.request_identity, payload.payload_identity, accounting_identity(accounting)) !=
                    (request.request_identity, expected_payload_identity, expected_accounting_identity) or
                    (attempt.operation_id, attempt.stage_id, attempt.request_identity, attempt.payload_identity,
                     attempt.accounting_identity, outcome.outcome) !=
                    (result_record.operation_id, group.name, request.request_identity,
                     payload.payload_identity, accounting_identity(accounting), "succeeded")):
                raise ValueError("cached result is not bound to the expected request and inference configuration")
            return result_id
        except Exception as exc:
            self.persistence.invalidate_cache(workspace_id, cache.cache_identity)
            raise AnalysisPlanningError("matching cache reference points to an invalid persisted result") from exc

    @staticmethod
    def _validate_cached_record_binding(record: ResearchResultContract, provenance,
                                        manifest: PreparedEvidenceManifest, paper_id: str,
                                        group: ExtractionGroup) -> None:
        if (record.workspace_id != manifest.scope.workspace_id or
                (record.operation_id, record.stage_id, record.manifest_id) !=
                (provenance.operation_id, group.name, manifest.manifest_id) or
                provenance.workspace_id != manifest.scope.workspace_id or
                provenance.kind != "inference_attempt" or provenance.attempt_id is None or
                record.application_validation != "valid" or
                record.semantic_verification != "unverified" or record.transport_outcome != "succeeded"):
            raise ValueError("cached analysis result binding is invalid")

    @staticmethod
    def _revalidate_group_payload(result: ValidatedAnalysisGroup,
                                  manifest: PreparedEvidenceManifest, paper_id: str,
                                  group: ExtractionGroup) -> ValidatedAnalysisGroup:
        """Rebuild the response through the authoritative contract/provenance validator."""
        if (result.workspace_id, result.paper_id, result.group_name) != (
                manifest.scope.workspace_id, paper_id, group.name):
            raise ValueError("cached analysis paper or group scope changed")
        if set(result.fields) != {item.name for item in group.fields}:
            raise ValueError("cached analysis fields do not match extraction group")
        aliases = {item.alias: item.evidence_id for item in manifest.aliases}
        sources = {item.evidence.evidence_id: item.evidence for item in manifest.sources}
        response: dict[str, object] = {}
        for field in result.fields.values():
            if field.status == "insufficient_evidence" and field.findings:
                raise ValueError("cached insufficient field contains findings")
            if field.status != "insufficient_evidence" and not field.findings:
                raise ValueError("cached extracted field has no findings")
        for definition in group.fields:
            field = result.fields[definition.name]
            findings = []
            for finding in field.findings:
                if (not finding.evidence_aliases or
                        len(finding.evidence_aliases) != len(finding.evidence) or
                        len(set(finding.evidence_aliases)) != len(finding.evidence_aliases)):
                    raise ValueError("cached finding citations are empty, duplicated, or unaligned")
                for alias, evidence in zip(finding.evidence_aliases, finding.evidence, strict=True):
                    if alias not in aliases or aliases[alias] != evidence.evidence_id or sources.get(evidence.evidence_id) != evidence:
                        raise ValueError("cached analysis citation differs from authoritative manifest")
                findings.append({"value": finding.value, "evidence_aliases": list(finding.evidence_aliases),
                    "scientific_conditions": list(finding.scientific_conditions),
                    "relevant_limitations": list(finding.relevant_limitations)})
            response[definition.name] = {"status": field.status, "findings": findings}
        checked = validate_analysis_response(json.dumps(response, ensure_ascii=False), manifest, group)
        if checked != result:
            raise ValueError("cached group status or normalized findings disagree with response validation")
        return checked

    async def execute(self, plan: AnalysisBatchPlan, *, authorization_transform=None) -> AnalysisWorkflowResult:
        """Obtain one batch confirmation, authorize paper scopes, then run sequentially."""
        async with self._execution_lock:
            return await self._execute_locked(plan, authorization_transform=authorization_transform,
                recovery_only=False)

    async def recover(self, plan: AnalysisBatchPlan) -> AnalysisWorkflowResult:
        """Reopen exact durable responses without consent or provider dispatch."""
        async with self._execution_lock:
            return await self._execute_locked(plan, recovery_only=True)

    async def _execute_locked(self, plan: AnalysisBatchPlan, *, authorization_transform=None,
                              recovery_only: bool = False) -> AnalysisWorkflowResult:
        plan = AnalysisBatchPlan.model_validate(plan.model_dump(mode="python"))
        if _plan_identity(plan) != plan.plan_identity:
            raise AnalysisPlanningError("analysis plan changed after construction")
        # Restore durable responses first. Recovery only reconstructs state; it never dispatches.
        if any(group.status == "ready" for paper in plan.papers for group in paper.groups):
            self.scheduler.recover_operations(plan.workspace_id)
        existing: dict[tuple[str, str], str] = {}
        new_keys: list[tuple[str, str]] = []
        execution_sources: dict[tuple[str, str], str] = {}
        group_lookup = {(paper.paper_id, group.group_name): group
            for paper in plan.papers for group in paper.groups}
        for paper in plan.papers:
            for group_plan in paper.groups:
                if group_plan.status != "ready":
                    continue
                expected_group = next(item for item in EXTRACTION_GROUPS if item.name == group_plan.group_name)
                try:
                    self._validate_planned_group(group_plan, expected_group)
                except Exception as exc:
                    raise AnalysisPlanningError("planned request or authoritative source changed before authorization") from exc
                registration = self.scheduler.registered_client(group_plan.client_configuration_identity)
                matches = self.scheduler.matching_stage_operations(workspace_id=plan.workspace_id,
                    paper_id=paper.paper_id, stage=group_plan.group_name,
                    request_identity=group_plan.request.request_identity,
                    payload_identity=group_plan.payload.payload_identity,
                    manifest_id=group_plan.manifest.manifest_id,
                    configuration_identity=registration.configuration_identity,
                    capability_profile_identity=registration.capability_profile.identity,
                    accounting_policy_identity=registration.accounting_policy.identity)
                bound_execution = plan.execution_binding is not None
                purpose_identity = plan.execution_binding if bound_execution else plan.plan_identity
                expected_purpose = f"structured_analysis:{purpose_identity}:{paper.paper_id}"
                if bound_execution:
                    matches = tuple(operation_id for operation_id in matches
                        if self.scheduler.operation_authorization(operation_id).purpose == expected_purpose)
                if len(matches) > 1:
                    raise AnalysisPlanningError("multiple durable operations match one exact bound analysis stage")
                if matches:
                    existing[(paper.paper_id, group_plan.group_name)] = matches[0]
                    execution_sources[(paper.paper_id, group_plan.group_name)] = "previous_authorization"
                else:
                    historical = self.scheduler.matching_historical_stage_operations(
                        workspace_id=plan.workspace_id, paper_id=paper.paper_id,
                        stage=group_plan.group_name, request_identity=group_plan.request.request_identity,
                        payload_identity=group_plan.payload.payload_identity,
                        manifest_id=group_plan.manifest.manifest_id)
                    if bound_execution:
                        historical = tuple(operation_id for operation_id in historical
                            if self.scheduler.operation_authorization(operation_id).purpose == expected_purpose)
                    recoverable = next((operation_id for operation_id in historical
                        if self.scheduler.completed_response(operation_id, group_plan.group_name) is not None), None)
                    attempted = next((operation_id for operation_id in historical
                        if self.scheduler.attempts_for_operation(operation_id) and
                        any(item.stage == group_plan.group_name for item in
                            self.scheduler.attempts_for_operation(operation_id))), None)
                    if recoverable is not None or attempted is not None:
                        operation_id = recoverable or attempted
                        existing[(paper.paper_id, group_plan.group_name)] = operation_id
                        execution_sources[(paper.paper_id, group_plan.group_name)] = (
                            "recovered" if recoverable is not None else "previous_authorization")
                    else:
                        new_keys.append((paper.paper_id, group_plan.group_name))
                        execution_sources[(paper.paper_id, group_plan.group_name)] = "new_authorization"

        # Historical completed responses are local durable work. Validate and checkpoint them
        # before requesting consent for any other uncached stages in the batch.
        recovered_results: dict[tuple[str, str], AnalysisGroupResult] = {}
        for key, operation_id in existing.items():
            paper_id, group_name = key
            group_plan = group_lookup[key]
            response = self.scheduler.completed_response(operation_id, group_name)
            attempts = [item for item in self.scheduler.attempts_for_operation(operation_id)
                if item.stage == group_name]
            if response is None or not attempts or attempts[-1].outcome != "succeeded":
                continue
            group = next(item for item in EXTRACTION_GROUPS if item.name == group_name)
            try:
                self._validate_response_attempt_binding(operation_id, group_plan, response,
                    allow_historical_accounting=True)
                checked = validate_analysis_response(response.content, group_plan.manifest, group)
                record = self._persist_group_result(operation_id, group_plan, checked,
                    transport="succeeded", validation="valid", diagnostic=None)
                current = self._operation_has_current_configuration(operation_id, group_plan)
                if current:
                    self._save_group_cache(group_plan, record.result_id)
                recovered_results[key] = AnalysisGroupResult(paper_id=paper_id, group_name=group_name,
                    status=checked.status, execution_source="recovered", current_configuration_eligible=current,
                    representation_exclusions=self._manifest_exclusions(group_plan),
                    result_id=record.result_id, result=checked)
            except Exception as exc:
                recovered_results[key] = AnalysisGroupResult(paper_id=paper_id, group_name=group_name,
                    status="execution_failed", execution_source="recovered",
                    reason=f"historical response failed local revalidation: {type(exc).__name__}")

        if recovery_only:
            # This branch is deliberately before budget, consent and authorization logic.
            # It can only return local authoritative responses or an explicit incomplete state.
            for key, operation_id in existing.items():
                if key in recovered_results:
                    continue
                paper_id, group_name = key
                attempts = [item for item in self.scheduler.attempts_for_operation(operation_id)
                    if item.stage == group_name]
                if attempts:
                    outcome = attempts[-1].outcome
                    status = "outcome_unknown" if outcome in {"outcome_unknown", "in_flight"} else "execution_failed"
                    reason = "durable operation has no completed validated response; automatic replay is blocked"
                else:
                    status, reason = "not_attempted", "durable operation has no completed response or provider attempt"
                recovered_results[key] = AnalysisGroupResult(paper_id=paper_id, group_name=group_name,
                    status=status, execution_source="recovered", reason=reason)
            recovered = self._without_dispatch(plan, "partial", "read-only recovery did not dispatch",
                execution_sources=execution_sources, recovered_results=recovered_results)
            states = {item.status for item in recovered.groups}
            successful = {"cached", "extracted", "partial_evidence", "insufficient_evidence"}
            if states and states <= successful:
                return recovered.model_copy(update={"status": "completed"})
            if "outcome_unknown" in states:
                return recovered.model_copy(update={"status": "outcome_unknown"})
            if not states or not states.intersection(successful):
                return recovered.model_copy(update={"status": "failed"})
            return recovered

        def without_dispatch(status: str, reason: str) -> AnalysisWorkflowResult:
            return self._without_dispatch(plan, status, reason, execution_sources=execution_sources,
                recovered_results=recovered_results)

        prior_operation_budgets = sum(self.scheduler.operation_authorization(operation_id).max_reserved_tokens
            for operation_id in set(existing.values()))
        new_operation_budgets = sum(
            sum(group_lookup[(paper_id, group_name)].accounting.total_token_reservation for key_paper, group_name in new_keys
                if key_paper == paper_id)
            for paper_id in {paper_id for paper_id, _ in new_keys})
        if prior_operation_budgets + new_operation_budgets > plan.aggregate_budget:
            return without_dispatch("failed", "existing paper authorizations plus new requests exceed the aggregate batch budget")
        existing_bindings = tuple(sorted((operation_id,
            self.scheduler.operation_authorization(operation_id).identity,
            self.scheduler.operation_authorization(operation_id).max_reserved_tokens)
            for operation_id in set(existing.values())))

        new_authorizations: dict[str, OperationAuthorization] = {}
        purpose_identity = (plan.execution_binding if plan.execution_binding is not None else plan.plan_identity)
        for paper in plan.papers:
            pending = [group_lookup[key] for key in new_keys if key[0] == paper.paper_id]
            if not pending:
                continue
            stages = []
            allowed_evidence: set[str] = set()
            allowed_representations: set[str] = set()
            allowed_captions: set[str] = set()
            for item in pending:
                configured = self.scheduler.registered_client(next(group.client_configuration_identity
                    for group in plan.papers if group.paper_id == paper.paper_id
                    for group in group.groups if group.group_name == item.group_name))
                evidence, representations, captions = manifest_permissions(item.manifest,
                    item.request.selected_aliases)
                allowed_evidence.update(evidence)
                allowed_representations.update(representations)
                allowed_captions.update(captions)
                stages.append(StagePermission(stage=item.group_name, provider_id=configured.provider_id,
                    model_configuration_identity=configured.configuration_identity,
                    capability_profile_identity=configured.capability_profile.identity,
                    accounting_policy_identity=configured.accounting_policy.identity,
                    initial_request_identity=item.request.request_identity,
                    initial_payload_identity=item.payload.payload_identity))
            reserved = sum(item.accounting.total_token_reservation for item in pending)
            new_authorizations[paper.paper_id] = OperationAuthorization(
                purpose=f"structured_analysis:{purpose_identity}:{paper.paper_id}",
                workspace_id=plan.workspace_id, paper_ids=(paper.paper_id,),
                permitted_evidence_ids=tuple(sorted(allowed_evidence)),
                permitted_representations=tuple(sorted(allowed_representations)),
                permitted_caption_relationships=tuple(sorted(allowed_captions)), stages=tuple(stages),
                max_request_attempts=len(stages), max_reserved_tokens=reserved,
                expires_at=plan.authorization_expires_at)

        operation_ids: dict[tuple[str, str], str] = dict(existing)
        if new_authorizations:
            check_plan = AnalysisBatchPlan.model_validate(plan.model_dump(mode="python"))
            if check_plan.plan_identity != plan.plan_identity:
                raise AnalysisPlanningError("analysis plan changed before batch authorization")
            ordered_authorizations = tuple(new_authorizations[paper.paper_id]
                for paper in plan.papers if paper.paper_id in new_authorizations)
            if authorization_transform is not None:
                ordered_authorizations = tuple(authorization_transform(ordered_authorizations, plan))
                new_authorizations = {auth.paper_ids[0]: auth for auth in ordered_authorizations}
            receipt = await self.consent.obtain_batch_confirmation(plan, ordered_authorizations, existing_bindings)
            if receipt is None:
                return without_dispatch("cancelled", "batch consent was denied")
            receipt = BatchConsentGrant.model_validate(receipt.model_dump(mode="python"))
            if plan.plan_identity != _plan_identity(plan):
                return without_dispatch("cancelled", "analysis plan changed while consent was being obtained")
            expected_papers = tuple(paper.paper_id for paper in plan.papers if paper.paper_id in new_authorizations)
            new_budget = sum(auth.max_reserved_tokens for auth in new_authorizations.values())
            expected_budget = prior_operation_budgets + new_budget
            if (receipt.plan_identity != plan.plan_identity or receipt.approved_paper_ids != expected_papers or
                    receipt.approved_reserved_tokens != expected_budget or
                    receipt.new_reserved_tokens != new_budget or
                    receipt.authorization_identities != tuple(item.identity for item in ordered_authorizations) or
                    receipt.existing_operations != existing_bindings or
                    expected_budget > plan.aggregate_budget):
                return without_dispatch("cancelled", "batch confirmation did not bind the exact plan and budget")
            paper_receipts = []
            for paper_id in expected_papers:
                auth = new_authorizations[paper_id]
                item = await self.consent.bind_paper_receipt(receipt, plan, auth)
                if item is None:
                    return without_dispatch("cancelled", "paper authorization receipt was denied")
                item = PaperOperationReceipt.model_validate(item.model_dump(mode="python"))
                if (item.plan_identity, item.paper_id, item.authorization_identity) != (
                        plan.plan_identity, paper_id, auth.identity):
                    return without_dispatch("cancelled", "paper receipt binding did not match the approved operation")
                paper_receipts.append(item)
            if plan.plan_identity != _plan_identity(plan):
                return without_dispatch("cancelled", "analysis plan changed before paper authorization")
            receipt_ids = [receipt.receipt_id, *(item.receipt_id for item in paper_receipts)]
            if len(set(receipt_ids)) != len(receipt_ids):
                return without_dispatch("cancelled", "consent receipt was reused")
            try:
                operation_ids_ordered = await self.scheduler.authorize_operations_atomically(
                    ordered_authorizations, expected_receipt_ids=tuple(item.receipt_id for item in paper_receipts))
                for item, operation_id in zip(paper_receipts, operation_ids_ordered):
                    for key in new_keys:
                        if key[0] == item.paper_id:
                            operation_ids[key] = operation_id
            except BaseException as exc:
                if isinstance(exc, asyncio.CancelledError):
                    return without_dispatch("cancelled", "batch authorization was interrupted")
                return without_dispatch("cancelled", "not all paper operations were durably authorized")

        outcomes: list[AnalysisGroupResult] = []
        stopped_status: str | None = None
        for paper in plan.papers:
            for group_plan in paper.groups:
                group = next(item for item in EXTRACTION_GROUPS if item.name == group_plan.group_name)
                recovered = recovered_results.get((paper.paper_id, group.name))
                if recovered is not None:
                    outcomes.append(recovered)
                    continue
                if group_plan.status == "cached":
                    try:
                        cached = self._load_cached_group(plan.workspace_id, group_plan, paper.paper_id, group)
                        outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                            status="cached", execution_source="cache", current_configuration_eligible=True,
                            representation_exclusions=self._manifest_exclusions(group_plan),
                            result_id=group_plan.cache_result_id, result=cached))
                    except Exception:
                        outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                            status="preparation_failed", reason="cached result failed authoritative revalidation"))
                    continue
                if group_plan.status in {"capacity_limited", "preparation_failed", "insufficient_evidence"}:
                    outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                        status=group_plan.status, reason=group_plan.reason,
                        representation_exclusions=self._manifest_exclusions(group_plan)))
                    continue
                operation_id = operation_ids.get((paper.paper_id, group.name))
                if operation_id is None:
                    outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                        status="preparation_failed", reason="no authorized paper operation"))
                    stopped_status = "failed"
                    break
                attempt_history = self.scheduler.attempts_for_operation(operation_id)
                stage_attempts = [item for item in attempt_history if item.stage == group.name]
                prior = stage_attempts[-1] if stage_attempts else None
                response = self.scheduler.completed_response(operation_id, group.name)
                if prior is not None and response is None:
                    if prior.outcome == "outcome_unknown":
                        outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                            status="outcome_unknown", execution_source=execution_sources.get((paper.paper_id, group.name)),
                            reason="remote outcome is unknown; dispatch is blocked"))
                        stopped_status = "outcome_unknown"
                    else:
                        status = "rate_limited" if prior.outcome == "rate_limited" else "execution_failed"
                        outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                            status=status, execution_source=execution_sources.get((paper.paper_id, group.name)),
                            reason=prior.failure_category or prior.outcome))
                        stopped_status = "rate_limited" if status == "rate_limited" else "failed"
                    break
                source = ("recovered" if response is not None and prior is not None and
                    prior.outcome == "succeeded" else execution_sources[(paper.paper_id, group.name)])
                try:
                    if response is None:
                        response = await self.scheduler.dispatch(operation_id=operation_id, stage=group.name,
                            manifest=group_plan.manifest, request=group_plan.request)
                    self._validate_response_attempt_binding(operation_id, group_plan, response,
                        allow_historical_accounting=source == "recovered")
                    checked = validate_analysis_response(response.content, group_plan.manifest, group)
                    result_record = self._persist_group_result(operation_id, group_plan, checked,
                        transport="succeeded", validation="valid", diagnostic=None)
                    if self._operation_has_current_configuration(operation_id, group_plan):
                        self._save_group_cache(group_plan, result_record.result_id)
                    outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                        status=checked.status, execution_source=source,
                        current_configuration_eligible=self._operation_has_current_configuration(operation_id, group_plan),
                        representation_exclusions=self._manifest_exclusions(group_plan),
                        result_id=result_record.result_id, result=checked))
                except asyncio.CancelledError:
                    state = self.scheduler.operation_state(operation_id)
                    cancelled_status = ("outcome_unknown" if state.remote_outcome_unknown or
                        state.state == "outcome_unknown" else "cancelled")
                    outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                        status=cancelled_status, execution_source=source,
                        reason="remote outcome is unknown after cancellation" if cancelled_status == "outcome_unknown"
                            else "workflow execution was cancelled"))
                    stopped_status = cancelled_status
                    break
                except AnalysisResponseError as exc:
                    try:
                        invalid_record = self._persist_group_result(operation_id, group_plan, None,
                            transport="succeeded", validation="invalid",
                            diagnostic="invalid_structured_analysis_response")
                    except Exception:
                        outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                            status="execution_failed", execution_source=source,
                            reason="invalid response diagnostic could not be persisted"))
                        stopped_status = "failed"
                        break
                    outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                        status="invalid_response", execution_source=source,
                        result_id=invalid_record.result_id, reason=str(exc)))
                    stopped_status = "failed"
                    break
                except Exception as exc:
                    state = self.scheduler.operation_state(operation_id)
                    if state.latest_attempt_outcome == "response_unusable" and not state.remote_outcome_unknown:
                        try:
                            invalid_record = self._persist_group_result(operation_id, group_plan, None,
                                transport="unknown", validation="invalid",
                                diagnostic="provider_response_failed_structural_validation")
                            outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                                status="invalid_response", execution_source=source,
                                result_id=invalid_record.result_id,
                                reason="provider response did not satisfy the structured response contract"))
                            stopped_status = "failed"
                            break
                        except Exception:
                            status, overall = "execution_failed", "failed"
                    elif state.state in {"cancelled", "revoked", "expired"}:
                        status, overall = "cancelled", "cancelled"
                    elif state.state == "outcome_unknown" or state.remote_outcome_unknown:
                        status, overall = "outcome_unknown", "outcome_unknown"
                    elif state.latest_attempt_outcome == "rate_limited":
                        status, overall = "rate_limited", "rate_limited"
                    else:
                        status, overall = "execution_failed", "failed"
                    outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                        status=status, execution_source=source,
                        reason=f"{type(exc).__name__}: {exc}"))
                    stopped_status = overall
                    break
            if stopped_status:
                break
        expected_count = sum(len(paper.groups) for paper in plan.papers)
        if stopped_status:
            for paper in plan.papers:
                for group_plan in paper.groups:
                    if any(item.paper_id == paper.paper_id and item.group_name == group_plan.group_name
                            for item in outcomes):
                        continue
                    group = next(item for item in EXTRACTION_GROUPS if item.name == group_plan.group_name)
                    recovered = recovered_results.get((paper.paper_id, group_plan.group_name))
                    if recovered is not None:
                        outcomes.append(recovered)
                    elif group_plan.status == "cached":
                        try:
                            cached = self._load_cached_group(plan.workspace_id, group_plan, paper.paper_id, group)
                            outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                                status="cached", execution_source="cache", current_configuration_eligible=True,
                                result_id=group_plan.cache_result_id,
                                result=cached, representation_exclusions=self._manifest_exclusions(group_plan)))
                        except Exception:
                            outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                                status="preparation_failed", reason="cached result failed authoritative revalidation"))
                    elif group_plan.status == "ready":
                        outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                            status="not_attempted", execution_source=execution_sources.get(
                                (paper.paper_id, group_plan.group_name)),
                            reason="stage was not dispatched after an earlier failure"))
                    else:
                        outcomes.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                            status=group_plan.status, reason=group_plan.reason,
                            representation_exclusions=self._manifest_exclusions(group_plan)))
            success = any(item.status in {"cached", "extracted", "partial_evidence", "insufficient_evidence"}
                for item in outcomes)
            overall = ("partial" if success else "failed") if stopped_status == "failed" else stopped_status
        else:
            successful = {"cached", "extracted", "partial_evidence", "insufficient_evidence"}
            success_count = sum(item.status in successful for item in outcomes)
            overall = ("completed" if success_count == expected_count else
                "partial" if success_count else
                "rate_limited" if any(item.status == "rate_limited" for item in outcomes) else
                "outcome_unknown" if any(item.status == "outcome_unknown" for item in outcomes) else
                "cancelled" if any(item.status == "cancelled" for item in outcomes) else "failed")
        return AnalysisWorkflowResult(plan_identity=plan.plan_identity, status=overall, groups=tuple(outcomes))

    def _without_dispatch(self, plan: AnalysisBatchPlan, status: str, reason: str, *,
                          execution_sources: dict[tuple[str, str], str] | None = None,
                          recovered_results: dict[tuple[str, str], AnalysisGroupResult] | None = None) -> AnalysisWorkflowResult:
        groups = []
        for paper in plan.papers:
            for planned in paper.groups:
                group = next(item for item in EXTRACTION_GROUPS if item.name == planned.group_name)
                recovered = (recovered_results or {}).get((paper.paper_id, group.name))
                if recovered is not None:
                    groups.append(recovered)
                    continue
                if planned.status == "cached":
                    try:
                        result = self._load_cached_group(plan.workspace_id, planned, paper.paper_id, group)
                        groups.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                            status="cached", execution_source="cache", current_configuration_eligible=True,
                            result_id=planned.cache_result_id,
                            result=result, representation_exclusions=self._manifest_exclusions(planned)))
                    except Exception:
                        groups.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                            status="preparation_failed", reason="cached result failed authoritative revalidation"))
                elif planned.status == "ready":
                    groups.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                        status="not_attempted", execution_source=(execution_sources or {}).get(
                            (paper.paper_id, planned.group_name)), reason=reason))
                else:
                    groups.append(AnalysisGroupResult(paper_id=paper.paper_id, group_name=group.name,
                        status=planned.status, reason=planned.reason or reason,
                        representation_exclusions=self._manifest_exclusions(planned)))
        return AnalysisWorkflowResult(plan_identity=plan.plan_identity, status=status, groups=tuple(groups))

    @staticmethod
    def _manifest_exclusions(planned: PlannedGroup) -> tuple[str, ...]:
        if planned.manifest is None:
            return ()
        return tuple(sorted(set(planned.manifest.exclusions) | set(planned.manifest.capacity_exclusions)))

    def _load_cached_group(self, workspace_id: str, planned: PlannedGroup,
                           paper_id: str, group: ExtractionGroup) -> ValidatedAnalysisGroup:
        registration = self._validate_planned_group(planned, group)
        cache = self.persistence.eligible_cache(workspace_id,
            configuration_identity=planned.configuration_identity, input_identity=planned.group_identity,
            workflow_identity=planned.workflow_identity, prompt_identity=planned.prompt_identity,
            schema_identity=planned.schema_identity, source_snapshot_ids=planned.source_snapshot_ids,
            manifest_ids=(planned.manifest.manifest_id,), index_ids=planned.index_ids,
            index_bindings=planned.index_bindings, now_utc=self.utc_now().astimezone(timezone.utc))
        if cache is None or cache.cache.get("result_id") != planned.cache_result_id:
            raise ValueError("cached reference is no longer eligible")
        record = self.persistence.eligible_reusable_result(workspace_id, planned.cache_result_id,
            eligibility="verification_candidate")
        result, provenance = self.persistence.load_result(workspace_id, planned.cache_result_id)
        self._validate_cached_record_binding(record, provenance, planned.manifest, paper_id, group)
        operation = self.persistence.load_operation_contract(workspace_id, record.operation_id)
        authorization = self.persistence.load_authorization(workspace_id, operation.authorization_id)
        stage, stage_state = self.persistence.load_stage(workspace_id, record.operation_id, group.name)
        if (authorization.paper_ids != (paper_id,) or stage_state.state != "completed" or
                stage.configuration_identity != registration.configuration_identity or
                stage.capability_profile_identity != registration.capability_profile.identity or
                stage.accounting_policy_identity != registration.accounting_policy.identity):
            raise ValueError("cached result's historical operation configuration differs from current analysis")
        attempt = self.persistence.load_attempt(workspace_id, provenance.attempt_id)
        attempt_outcome = self.persistence.load_attempt_outcome(workspace_id, provenance.attempt_id)
        _stored_request, payload, accounting = self.persistence.load_prepared_request(
            workspace_id, record.operation_id, group.name, planned.manifest)
        if (attempt.operation_id, attempt.stage_id, attempt.request_identity, attempt.payload_identity,
                attempt.accounting_identity, attempt_outcome.outcome) != (record.operation_id, group.name,
                planned.request.request_identity, planned.payload.payload_identity,
                accounting_identity(accounting), "succeeded"):
            raise ValueError("cached result's exact attempt binding changed")
        checked = ValidatedAnalysisGroup.model_validate(result.result, strict=False)
        checked = self._revalidate_group_payload(checked, planned.manifest, paper_id, group)
        return checked

    def revalidate_result_for_comparison(self, plan: AnalysisBatchPlan, planned: PlannedGroup,
                                         result_id: str) -> tuple[ValidatedAnalysisGroup, bool]:
        """Validate a persisted group reference and derive current-config eligibility locally."""
        group = next((item for item in EXTRACTION_GROUPS if item.name == planned.group_name), None)
        if group is None or planned.paper_id not in plan.paper_ids or plan.workspace_id != planned.manifest.scope.workspace_id:
            raise ValueError("comparison group is outside its authoritative plan scope")
        self._validate_planned_group(planned, group)
        result_record = self.persistence.eligible_reusable_result(plan.workspace_id, result_id,
            eligibility="verification_candidate")
        result, provenance = self.persistence.load_result(plan.workspace_id, result_id)
        self._validate_cached_record_binding(result_record, provenance, planned.manifest, planned.paper_id, group)
        checked = ValidatedAnalysisGroup.model_validate(result.result, strict=False)
        checked = self._revalidate_group_payload(checked, planned.manifest, planned.paper_id, group)
        operation = self.persistence.load_operation_contract(plan.workspace_id, result_record.operation_id)
        authorization = self.persistence.load_authorization(plan.workspace_id, operation.authorization_id)
        stage, stage_state = self.persistence.load_stage(plan.workspace_id, result_record.operation_id, group.name)
        if authorization.paper_ids != (planned.paper_id,) or stage_state.state != "completed":
            raise ValueError("comparison result lacks an exact completed paper-scoped stage")
        attempt = self.persistence.load_attempt(plan.workspace_id, provenance.attempt_id)
        outcome = self.persistence.load_attempt_outcome(plan.workspace_id, provenance.attempt_id)
        stored_request, payload, accounting = self.persistence.load_prepared_request(
            plan.workspace_id, result_record.operation_id, group.name, planned.manifest)
        response = self.persistence.load_attempt_response(plan.workspace_id, provenance.attempt_id)
        if ((stored_request.request_identity, payload.payload_identity, response.request_identity) !=
                (planned.request.request_identity, planned.payload.payload_identity, planned.request.request_identity) or
                (attempt.operation_id, attempt.stage_id, attempt.request_identity, attempt.payload_identity,
                 attempt.accounting_identity, outcome.outcome) !=
                (result_record.operation_id, group.name, planned.request.request_identity,
                 planned.payload.payload_identity, accounting_identity(accounting), "succeeded") or
                validate_analysis_response(response.content, planned.manifest, group) != checked):
            raise ValueError("comparison result is not bound to its exact successful response and request")
        current_configuration = (stage.configuration_identity == planned.client_configuration_identity and
            stage.capability_profile_identity == planned.capability_profile_identity and
            stage.accounting_policy_identity == planned.accounting_policy_identity)
        cache = self.persistence.eligible_cache(plan.workspace_id,
            configuration_identity=planned.configuration_identity, input_identity=planned.group_identity,
            workflow_identity=planned.workflow_identity, prompt_identity=planned.prompt_identity,
            schema_identity=planned.schema_identity, source_snapshot_ids=planned.source_snapshot_ids,
            manifest_ids=(planned.manifest.manifest_id,), index_ids=planned.index_ids,
            index_bindings=planned.index_bindings, now_utc=self.utc_now().astimezone(timezone.utc))
        cache_binds_result = (cache is not None and isinstance(cache.cache, dict) and
            cache.cache.get("result_id") == result_id)
        # Both the persisted stage configuration and the eligible result reference must
        # match; a supplied workflow eligibility flag is never used as authority.
        return checked, current_configuration and cache_binds_result

    def open_saved_group(self, workspace_id: str, result_id: str) -> SavedAnalysisGroup:
        """Reopen a persisted group historically without requiring a current analysis plan."""
        return open_saved_analysis_group(self.persistence, workspace_id, result_id)

    def _validate_planned_group(self, planned: PlannedGroup, group: ExtractionGroup):
        if any(value is None for value in (planned.manifest, planned.request, planned.payload,
                planned.accounting, planned.group_identity, planned.configuration_identity,
                planned.client_configuration_identity, planned.capability_profile_identity,
                planned.accounting_policy_identity, planned.source_identity, planned.retrieval_identity,
                planned.workflow_identity, planned.prompt_identity, planned.schema_identity)):
            raise ValueError("planned group is missing an exact cache or request identity")
        manifest = validate_authoritative_manifest(self.repository, planned.manifest)
        validate_authoritative_request(manifest, planned.request)
        registration = self.scheduler.registered_client(planned.client_configuration_identity)
        configuration_identity = _digest({"configuration": registration.configuration_identity,
            "capability": registration.capability_profile.identity,
            "accounting": registration.accounting_policy.identity,
            "settings": registration.inference_settings})
        if (planned.request.settings != registration.inference_settings or
                registration.configuration_identity != planned.client_configuration_identity or
                registration.capability_profile.identity != planned.capability_profile_identity or
                registration.accounting_policy.identity != planned.accounting_policy_identity or
                configuration_identity != planned.configuration_identity):
            raise ValueError("planned inference configuration changed")
        payload = registration.prepare_payload(planned.request)
        accounting = registration.verify_request_accounting(planned.request, payload,
            account_payload(request_identity=planned.request.request_identity, payload=payload,
                profile=registration.capability_profile, policy=registration.accounting_policy))
        if (payload != planned.payload or accounting != planned.accounting or accounting.capacity_exceeded):
            raise ValueError("planned payload or accounting changed")
        source_identity = self._source_identity(manifest)
        if source_identity != planned.source_identity:
            raise ValueError("authoritative source identity changed")
        expected_group_identity = group_identity(source_identity=source_identity,
            retrieval_identity=planned.retrieval_identity, manifest=manifest, group=group,
            request=planned.request)
        if expected_group_identity != planned.group_identity:
            raise ValueError("group request identity changed")
        if (planned.workflow_identity != _digest({"contract": ANALYSIS_CONTRACT_VERSION,
                "workflow": "structured-paper-analysis", "group": group.name,
                "fields": [field.name for field in group.fields]}) or
                planned.prompt_identity != _digest({"version": PROMPT_VERSION, "prompt": group_prompt(group)}) or
                planned.schema_identity != _digest(response_model(group).model_json_schema())):
            raise ValueError("workflow, prompt, or schema identity changed")
        snapshots = tuple(sorted({item.candidate.snapshot_id for item in manifest.candidate_bindings
            if item.candidate.paper_id == planned.paper_id}))
        if snapshots != planned.source_snapshot_ids:
            raise ValueError("planned source snapshot set changed")
        self._validate_index_bindings(manifest.scope.workspace_id, planned.index_bindings)
        if planned.index_ids != tuple(sorted({item[0] for item in planned.index_bindings})):
            raise ValueError("planned index identity set changed")
        return registration

    def _validate_index_bindings(self, workspace_id: str,
                                 index_bindings: tuple[tuple[str, str, str], ...]) -> None:
        with self.repository.database.connection() as db:
            for index_id, snapshot_id, config_id in index_bindings:
                row = db.execute("SELECT snapshot_id,config_id,state FROM retrieval_indexes "
                    "WHERE workspace_id=? AND index_id=?", (workspace_id, index_id)).fetchone()
                if row is None or (row["snapshot_id"], row["config_id"], row["state"]) != (
                        snapshot_id, config_id, "ready"):
                    raise ValueError("planned index binding is stale")

    def _persist_group_result(self, operation_id: str, planned: PlannedGroup,
            result: ValidatedAnalysisGroup | None, *, transport: str, validation: str,
            diagnostic: str | None) -> ResearchResultContract:
        attempts = self.scheduler.attempts_for_operation(operation_id)
        attempt = next((item for item in reversed(attempts) if item.stage == planned.group_name), None)
        if attempt is None:
            raise RuntimeError("completed stage has no durable attempt record")
        result_body = result.model_dump(mode="python") if result is not None else {
            "contract_version": ANALYSIS_CONTRACT_VERSION, "diagnostic": diagnostic,
            "group_name": planned.group_name, "paper_id": planned.paper_id}
        record = ResearchResultContract.build(workspace_id=planned.manifest.scope.workspace_id,
            operation_id=operation_id, stage_id=planned.group_name, manifest_id=planned.manifest.manifest_id,
            transport_outcome=transport, application_validation=validation,
            semantic_verification="unverified", result=result_body, created_at_utc=self.utc_now().astimezone(timezone.utc))
        provenance = ResearchResultProvenance.build(workspace_id=record.workspace_id, result_id=record.result_id,
            operation_id=operation_id, stage_id=planned.group_name, kind="inference_attempt",
            attempt_id=attempt.attempt_identity)
        for existing_id in self.persistence.result_ids_for_stage(record.workspace_id, operation_id, planned.group_name):
            existing, existing_provenance = self.persistence.load_result(record.workspace_id, existing_id)
            if existing_provenance.attempt_id != attempt.attempt_identity:
                continue
            if (existing.manifest_id != record.manifest_id or existing.application_validation != validation or
                    existing.transport_outcome != transport or existing.semantic_verification != "unverified" or
                    _digest(existing.result) != _digest(result_body)):
                raise RuntimeError("persisted stage result conflicts with the recovered response")
            if validation == "valid":
                self.persistence.eligible_reusable_result(record.workspace_id, existing_id,
                    eligibility="verification_candidate")
                cached = ValidatedAnalysisGroup.model_validate(existing.result, strict=False)
                self._revalidate_group_payload(cached, planned.manifest, planned.paper_id,
                    next(item for item in EXTRACTION_GROUPS if item.name == planned.group_name))
            return existing
        dependencies = [ResearchResultDependency.build(workspace_id=record.workspace_id,
            result_id=record.result_id, dependency_number=0, dependency_kind="manifest",
            manifest_id=planned.manifest.manifest_id)]
        for number, item in enumerate(planned.manifest.sources, start=1):
            binding = next(binding.candidate for binding in planned.manifest.candidate_bindings
                if binding.candidate.evidence_id == item.evidence.evidence_id)
            dependencies.append(ResearchResultDependency.build(workspace_id=record.workspace_id,
                result_id=record.result_id, dependency_number=number, dependency_kind="evidence",
                snapshot_id=binding.snapshot_id, evidence_id=item.evidence.evidence_id))
        self.persistence.save_result_bundle(record, tuple(dependencies), provenance=provenance)
        return record

    def _validate_response_attempt_binding(self, operation_id: str, planned: PlannedGroup, response, *,
                                           allow_historical_accounting: bool = False) -> None:
        if response.request_identity != planned.request.request_identity:
            raise ValueError("provider response does not match the exact planned request")
        attempts = [item for item in self.scheduler.attempts_for_operation(operation_id)
            if item.stage == planned.group_name]
        if not attempts or attempts[-1].outcome != "succeeded":
            raise ValueError("response has no successful durable stage attempt")
        attempt = self.persistence.load_attempt(planned.manifest.scope.workspace_id,
            attempts[-1].attempt_identity)
        outcome = self.persistence.load_attempt_outcome(planned.manifest.scope.workspace_id,
            attempts[-1].attempt_identity)
        request, payload, accounting = self.persistence.load_prepared_request(
            planned.manifest.scope.workspace_id, operation_id, planned.group_name, planned.manifest)
        persisted_response = self.persistence.load_attempt_response(planned.manifest.scope.workspace_id,
            attempts[-1].attempt_identity)
        if (request != planned.request or payload != planned.payload or
                (not allow_historical_accounting and accounting != planned.accounting) or
                (attempt.operation_id, attempt.stage_id, attempt.request_identity, attempt.payload_identity,
                 attempt.accounting_identity, outcome.outcome) !=
                (operation_id, planned.group_name, planned.request.request_identity,
                 planned.payload.payload_identity, accounting_identity(accounting), "succeeded") or
                persisted_response != response):
            raise ValueError("durable response and attempt do not bind to the current planned request")

    def _operation_has_current_configuration(self, operation_id: str, planned: PlannedGroup) -> bool:
        stage, _state = self.persistence.load_stage(planned.manifest.scope.workspace_id,
            operation_id, planned.group_name)
        return (stage.configuration_identity == planned.client_configuration_identity and
            stage.capability_profile_identity == planned.capability_profile_identity and
            stage.accounting_policy_identity == planned.accounting_policy_identity)

    def _save_group_cache(self, planned: PlannedGroup, result_id: str) -> None:
        cache = ResearchCacheContract.build(workspace_id=planned.manifest.scope.workspace_id,
            configuration_identity=planned.configuration_identity, input_identity=planned.group_identity,
            workflow_identity=planned.workflow_identity, prompt_identity=planned.prompt_identity,
            schema_identity=planned.schema_identity, source_snapshot_ids=planned.source_snapshot_ids,
            manifest_ids=(planned.manifest.manifest_id,), index_ids=planned.index_ids,
            index_bindings=planned.index_bindings, cache={"result_id": result_id},
            created_at_utc=self.utc_now().astimezone(timezone.utc))
        self.persistence.save_cache(cache)


def open_saved_analysis_group(persistence: ResearchPersistence, workspace_id: str,
                              result_id: str) -> SavedAnalysisGroup:
    """Reopen and revalidate one persisted analysis group against its exact original request."""
    result_record = persistence.eligible_reusable_result(workspace_id, result_id,
        eligibility="verification_candidate")
    result, provenance = persistence.load_result(workspace_id, result_id)
    if (result_record != result or result.workspace_id != workspace_id or result.result_id != result_id or
            result.transport_outcome != "succeeded" or result.application_validation != "valid" or
            result.semantic_verification != "unverified" or not isinstance(result.result, dict) or
            provenance.workspace_id != workspace_id or provenance.result_id != result_id or
            provenance.operation_id != result.operation_id or provenance.stage_id != result.stage_id or
            provenance.kind != "inference_attempt" or provenance.attempt_id is None):
        raise ValueError("saved result is not a valid unverified structured analysis group")
    group = next((item for item in EXTRACTION_GROUPS if item.name == result.stage_id), None)
    if group is None:
        raise ValueError("saved result is not a structured analysis extraction group")
    manifest = validate_authoritative_manifest(persistence.repository,
        persistence.load_manifest(workspace_id, result.manifest_id))
    prepared_manifest = persistence.load_prepared_manifest(workspace_id, result.operation_id, group.name)
    if (prepared_manifest.manifest_id != manifest.manifest_id or
            manifest.scope.workspace_id != workspace_id or len(manifest.scope.paper_ids) != 1):
        raise ValueError("saved analysis manifest scope disagrees with its prepared stage")
    if manifest.capacity_exclusions or not manifest.representations or not manifest.aliases:
        raise ValueError("saved analysis manifest has no valid dispatchable representations")
    paper_id = manifest.scope.paper_ids[0]
    operation = persistence.load_operation_contract(workspace_id, result.operation_id)
    authorization = persistence.load_authorization(workspace_id, operation.authorization_id)
    stage, stage_state = persistence.load_stage(workspace_id, result.operation_id, group.name)
    permission = stage.stage_permission
    if (operation.workspace_id != workspace_id or operation.manifest_id not in (None, manifest.manifest_id) or
            authorization.workspace_id != workspace_id or authorization.paper_ids != (paper_id,) or
            not authorization.purpose.startswith("structured_analysis:") or
            stage_state.state != "completed" or permission.stage != group.name or
            permission not in authorization.stages or
            (permission.model_configuration_identity, permission.capability_profile_identity,
             permission.accounting_policy_identity) != (
                stage.configuration_identity, stage.capability_profile_identity,
                stage.accounting_policy_identity)):
        raise ValueError("saved analysis lacks an exact completed paper-scoped authorization and stage")
    request, payload, accounting = persistence.load_prepared_request(
        workspace_id, result.operation_id, group.name, manifest)
    request = validate_authoritative_request(manifest, request)
    if (request.manifest_id != manifest.manifest_id or
            permission.initial_request_identity not in (None, request.request_identity) or
            permission.initial_payload_identity not in (None, payload.payload_identity) or
            accounting.capacity_exceeded or
            accounting.total_token_reservation > authorization.max_reserved_tokens):
        raise ValueError("saved analysis request or accounting disagrees with its stage authorization")
    expected_request = serialize_manifest_request(
        manifest,
        selected_aliases=tuple(item.alias for item in manifest.aliases),
        prompt=group_prompt(group),
        settings=request.settings,
        response_schema=response_model(group).model_json_schema(),
    )
    if expected_request != request:
        raise ValueError("saved analysis request differs from its exact original manifest and group contract")
    attempt = persistence.load_attempt(workspace_id, provenance.attempt_id)
    outcome = persistence.load_attempt_outcome(workspace_id, provenance.attempt_id)
    response = persistence.load_attempt_response(workspace_id, provenance.attempt_id)
    if (attempt.operation_id, attempt.stage_id, attempt.request_identity, attempt.payload_identity,
            attempt.accounting_identity, outcome.outcome, response.request_identity) != (
            result.operation_id, group.name, request.request_identity, payload.payload_identity,
            accounting_identity(accounting), "succeeded", request.request_identity):
        raise ValueError("saved analysis provenance does not match its durable attempt and response")
    stored_group = ValidatedAnalysisGroup.model_validate(result.result, strict=False)
    stored_group = StructuredAnalysisWorkflow._revalidate_group_payload(stored_group, manifest, paper_id, group)
    checked = validate_analysis_response(response.content, manifest, group)
    if checked != stored_group or _digest(checked.model_dump(mode="python")) != _digest(result.result):
        raise ValueError("saved analysis differs from its revalidated provider response")
    return SavedAnalysisGroup(
        paper_id=paper_id,
        group_name=group.name,
        status=checked.status,
        result_id=result_id,
        operation_id=result.operation_id,
        attempt_id=provenance.attempt_id,
        manifest_id=manifest.manifest_id,
        result=checked,
        execution_source="saved_history",
        representation_exclusions=manifest.exclusions,
    )

