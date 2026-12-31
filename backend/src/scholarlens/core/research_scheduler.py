"""In-memory authorization and sequential quota boundary for research inference."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from contextlib import contextmanager
import hashlib
import json
import math
import secrets
from collections.abc import Awaitable, Callable, Collection, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal, Protocol

from pydantic import Field, model_validator

from scholarlens.core.accounting import (AccountingPolicy, ModelCapabilityProfile, PreparedOutboundPayload,
    RequestAccounting, accounting_identity, account_payload, verify_accounting,
    validate_policy, validate_profile)
from scholarlens.core.evidence import StrictRecord
from scholarlens.core.inference import (CaptionContext, EvidenceImage, EvidenceTable, EvidenceText,
    InferenceContent, InferenceSettings, InferenceTransportMetadata, InferenceUsage, PreparedInferenceRequest,
    ResearchInferenceResponse, serialize_manifest_request)
from scholarlens.core.research_evidence import (AliasMapping, ManifestCaptionLink, ManifestRepresentation,
    PreparedEvidenceManifest, ResearchScope,
    assemble_representations, prepare_manifest, resolve_candidates, validate_prepared_manifest)
from scholarlens.core.evaluation_inference import (EvaluationNoEvidenceAuthorization,
    EvaluationNoEvidenceRequest, EvaluationQAResponse, EvaluationAnalysisResponse,
    EvaluationSynthesisResponse, PilotBudgetBinding, PilotBudgetConflictError,
    PilotBudgetExhaustedError, PilotBudgetSnapshot, QuotaError)

def _digest(value: object) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _authorization_key(authorization: "OperationAuthorization") -> str:
    return _digest({"workspace_id": authorization.workspace_id,
        "paper_ids": authorization.paper_ids,
        "permitted_evidence_ids": authorization.permitted_evidence_ids,
        "permitted_representations": authorization.permitted_representations,
        "permitted_caption_relationships": authorization.permitted_caption_relationships,
        "stages": [item.model_dump(mode="json") for item in authorization.stages],
        "max_request_attempts": authorization.max_request_attempts,
        "max_reserved_tokens": authorization.max_reserved_tokens,
        "workflow_id": authorization.workflow_id,
        "workflow_reservation_id": authorization.workflow_reservation_id,
        "workflow_role": authorization.workflow_role})


def representation_permission(evidence_id: str, modality: str, content_sha256: str) -> str:
    return f"{evidence_id}:{modality}:{content_sha256}"


def manifest_permissions(manifest: PreparedEvidenceManifest, aliases: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    manifest = validate_prepared_manifest(manifest)
    alias_ids = {item.alias: item.evidence_id for item in manifest.aliases}
    if not set(aliases).issubset(alias_ids):
        raise ValueError("authorization aliases are absent from the manifest")
    evidence_ids = tuple(sorted({alias_ids[alias] for alias in aliases}))
    evidence_set = set(evidence_ids)
    representations = tuple(sorted(representation_permission(rep.evidence_id, rep.modality, rep.content_sha256)
        for rep in manifest.representations if rep.evidence_id in evidence_set))
    links = tuple(sorted(f"{link.source_evidence_id}:{link.target_evidence_id}" for link in manifest.caption_links
        if link.source_evidence_id in evidence_set and link.target_evidence_id in evidence_set))
    return evidence_ids, representations, links


class OperationAuthorization(StrictRecord):
    purpose: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)
    paper_ids: tuple[str, ...] = Field(min_length=1, max_length=5)
    permitted_evidence_ids: tuple[str, ...] = Field(min_length=1)
    permitted_representations: tuple[str, ...] = Field(min_length=1)
    permitted_caption_relationships: tuple[str, ...] = ()
    stages: tuple["StagePermission", ...] = Field(min_length=1)
    max_request_attempts: int = Field(ge=1)
    max_reserved_tokens: int = Field(ge=1)
    workflow_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    workflow_reservation_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    workflow_role: Literal["grounded_generation", "claim_verification", "relationship_verification"] | None = None
    expires_at: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def unique_permissions(self):
        for values in (self.paper_ids, self.permitted_evidence_ids, self.permitted_representations,
                       self.permitted_caption_relationships):
            if len(set(values)) != len(values):
                raise ValueError("authorization scopes and permissions must be unique")
        stage_names = tuple(stage.stage for stage in self.stages)
        if len(set(stage_names)) != len(stage_names):
            raise ValueError("stage permissions must be unique")
        if (self.workflow_id is None) != (self.workflow_reservation_id is None) or (self.workflow_id is None) != (self.workflow_role is None):
            raise ValueError("workflow authorization requires a complete ledger binding")
        return self

    @property
    def identity(self) -> str:
        return _digest(self.model_dump(mode="json"))


class StagePermission(StrictRecord):
    stage: str = Field(min_length=1)
    provider_id: str = Field(min_length=1)
    model_configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    capability_profile_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_policy_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    initial_request_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    initial_payload_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    request_builder_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def exactly_bind_request_or_builder(self):
        is_initial = (self.initial_request_identity is not None and self.initial_payload_identity is not None
                      and self.request_builder_identity is None)
        is_dependent = self.initial_request_identity is None and self.initial_payload_identity is None and self.request_builder_identity is not None
        if not (is_initial or is_dependent):
            raise ValueError("stage must bind exact initial request/payload or a trusted dependent-stage builder")
        return self


@dataclass(frozen=True)
class TrustedStageRequestBuilder:
    stage: str
    identity: str
    build_request: Callable[[str, "AuthorizedStageEvidence"], "StageRequestInputs"]


class AuthorizedSourceProvenance(StrictRecord):
    """Minimal immutable provenance, excluding the full canonical evidence object."""
    evidence_id: str
    workspace_id: str
    paper_id: str
    document_id: str
    snapshot_id: str
    pdf_sha256: str
    extraction_revision: str
    pipeline_version: str
    schema_version: str
    modality: str
    page_number: int | None


class AuthorizedStageEvidence(StrictRecord):
    """Only consented representations plus the provenance needed to identify them."""
    manifest_id: str
    scope: ResearchScope
    provenance: tuple[AuthorizedSourceProvenance, ...]
    representations: tuple[ManifestRepresentation, ...]
    aliases: tuple[AliasMapping, ...]
    caption_links: tuple[ManifestCaptionLink, ...]


class StageRequestInputs(StrictRecord):
    """Bounded builder output; only selection and application prompt/schema are caller-built."""
    selected_aliases: tuple[str, ...] = Field(min_length=1)
    prompt: str = Field(min_length=1)
    response_schema: dict[str, object] | None = None

    @model_validator(mode="after")
    def validate_selection_and_prompt(self):
        if len(set(self.selected_aliases)) != len(self.selected_aliases):
            raise ValueError("stage request aliases must be unique")
        if not self.prompt.strip():
            raise ValueError("stage request prompt must contain non-whitespace text")
        return self


class ConsentConfirmation(StrictRecord):
    """Opaque result returned only by the backend's configured consent provider."""
    authorization_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    receipt_id: str = Field(min_length=16)


class ConsentProvider(Protocol):
    async def obtain_consent(self, authorization: OperationAuthorization) -> ConsentConfirmation | None: ...


class ProviderRateLimit(StrictRecord):
    window_seconds: float = Field(gt=0, allow_inf_nan=False)
    max_requests: int = Field(ge=1)
    max_reserved_tokens: int = Field(ge=1)


class OperationState(StrictRecord):
    operation_id: str
    authorization_identity: str
    state: Literal["authorized", "in_flight", "cancel_requested", "revocation_requested",
                   "cancelled", "revoked", "expired", "outcome_unknown"]
    cancellation_requested: bool = False
    revocation_requested: bool = False
    request_attempts: int = Field(ge=0)
    reserved_tokens: int = Field(ge=0)
    latest_attempt_outcome: Literal["unattempted", "provider_rejected", "rate_limited",
        "response_unusable", "succeeded", "outcome_unknown"] = "unattempted"
    remote_outcome_unknown: bool = False


class ResearchAttempt(StrictRecord):
    attempt_identity: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    outcome: Literal["unattempted", "provider_rejected", "rate_limited",
        "response_unusable", "succeeded", "outcome_unknown"]
    estimated_reserved_tokens: int = Field(ge=0)
    provider_reported_tokens: int | None = Field(default=None, ge=0)
    provider_usage: InferenceUsage | None = None
    usage_reliable: bool = False
    failure_category: str | None = None
    transport: InferenceTransportMetadata | None = None


@dataclass(frozen=True)
class ResearchClientRegistration:
    provider_id: str
    model_id: str
    configuration_identity: str
    inference_settings: InferenceSettings
    capability_profile: ModelCapabilityProfile
    accounting_policy: AccountingPolicy
    prepare_payload: Callable[[PreparedInferenceRequest | EvaluationNoEvidenceRequest], PreparedOutboundPayload]
    verify_request_accounting: Callable[[PreparedInferenceRequest | EvaluationNoEvidenceRequest, PreparedOutboundPayload,
        RequestAccounting], RequestAccounting]
    dispatch: Callable[[PreparedInferenceRequest | EvaluationNoEvidenceRequest, PreparedOutboundPayload, RequestAccounting,
        "DispatchApproval"], Awaitable[ResearchInferenceResponse]]
    bind_scheduler: Callable[[str, object], None] | None = None


class DispatchApproval:
    """Ephemeral, operation-bound, single-use permit minted by ResearchInferenceScheduler."""
    __slots__ = ("scheduler_id", "client_id", "operation_id", "request_identity", "payload_identity",
                 "accounting_identity", "reservation_identity", "_consumer", "_used", "_seal")

    def __init__(self, scheduler_id: str, client_id: str, operation_id: str, request_identity: str,
                 payload_identity: str, accounting_digest: str, reservation_identity: str,
                 consumer: Callable[["DispatchApproval"], bool],
                 *, _seal: object):
        self.scheduler_id = scheduler_id
        self.client_id = client_id
        self.operation_id = operation_id
        self.request_identity = request_identity
        self.payload_identity = payload_identity
        self.accounting_identity = accounting_digest
        self.reservation_identity = reservation_identity
        self._consumer = consumer
        self._used = False
        self._seal = _seal

    def consume(self, *, scheduler_id: str, client_id: str, request_identity: str,
                payload_identity: str, accounting_digest: str, reservation_identity: str) -> bool:
        if self._used or (self.scheduler_id, self.client_id, self.request_identity,
                          self.payload_identity, self.accounting_identity, self.reservation_identity) != (
                scheduler_id, client_id, request_identity, payload_identity, accounting_digest, reservation_identity):
            return False
        if not self._consumer(self):
            return False
        self._used = True
        return True


@dataclass
class _Operation:
    operation_id: str
    authorization: OperationAuthorization
    state: str = "authorized"
    attempts: int = 0
    reserved_tokens: int = 0
    cancellation_requested: bool = False
    revocation_requested: bool = False
    attempts_by_reservation: dict[str, int] = field(default_factory=dict)
    used_stage_requests: set[str] = field(default_factory=set)
    remote_outcome_unknown: bool = False
    latest_attempt_outcome: str = "unattempted"
    attempt_history: list[ResearchAttempt] = field(default_factory=list)
    completed_responses: dict[str, ResearchInferenceResponse] = field(default_factory=dict)
    durable_state_version: int = 1
    durable_stage_versions: dict[str, int] = field(default_factory=dict)
    last_attempt_id: str | None = None
    durable_authorization_identity: str | None = None


class PilotBudgetEnforcer:
    """Coordinates pilot-wide cumulative budget ownership, continuity, checks, charges, and recovery."""

    def __init__(self, *, evaluation_store, binding: PilotBudgetBinding,
                 pilot_workspaces: Collection[str],
                 case_bindings: dict[str, tuple[str, tuple[str, ...]]] | None = None) -> None:
        self.evaluation_store = evaluation_store
        self.binding = PilotBudgetBinding.model_validate(binding.model_dump(mode="python"))
        self.pilot_workspaces = tuple(sorted(set(pilot_workspaces)))
        self.case_bindings = dict(case_bindings or {})
        if not self.pilot_workspaces:
            raise ValueError("pilot budget requires at least one pilot workspace")

    @property
    def budget_identity(self) -> str:
        return self.binding.budget_identity

    def applies_to_workspace(self, workspace_id: str) -> bool:
        return workspace_id in self.pilot_workspaces

    def validate_case_binding(self, *, case_id: str, workspace_id: str, paper_ids: tuple[str, ...],
                              benchmark_version: str, benchmark_fingerprint: str,
                              configuration_fingerprint: str, experiment_id: str) -> bool:
        expected = self.case_bindings.get(case_id)
        return (expected is not None and expected == (workspace_id, paper_ids) and
            benchmark_version == self.binding.benchmark_version and
            benchmark_fingerprint == self.binding.benchmark_fingerprints_digest and
            configuration_fingerprint == self.binding.configuration_fingerprint and
            experiment_id == self.binding.experiment_id)

    def ensure_bound(self, persistence, *, now_utc: datetime) -> PilotBudgetSnapshot:
        app_info = persistence.inspect_paired_store_continuity(self.pilot_workspaces)
        sidecar_info = self.evaluation_store.inspect_store_continuity()
        pairing = app_info["pairing"]
        ownership = sidecar_info["ownership"]
        exp_id = self.binding.experiment_id
        bud_id = self.binding.budget_identity

        if pairing is None and ownership is None:
            if (
                sidecar_info["budgets"]
                or sidecar_info["operations"]
                or sidecar_info["attempts"]
                or sidecar_info["charges"]
                or app_info["sidecar_checkpoints"]
                or app_info["eval_quota_attempt_identities"]
                or app_info["workspace_attempt_count"] > 0
            ):
                raise PilotBudgetConflictError(
                    "missing or ambiguous continuity metadata with existing attempts or budget records"
                )
            store_identity = secrets.token_hex(32)
            persistence.begin_paired_store_init(
                experiment_id=exp_id,
                budget_identity=bud_id,
                sidecar_store_identity=store_identity,
                pilot_workspaces=self.pilot_workspaces,
                now_utc=now_utc,
            )
            snapshot = self.evaluation_store.initialize_pilot_ownership_and_budget(
                store_identity=store_identity,
                binding=self.binding,
            )
            persistence.activate_paired_store(
                experiment_id=exp_id,
                budget_identity=bud_id,
                sidecar_store_identity=store_identity,
                now_utc=now_utc,
            )
            return snapshot

        if pairing is None:
            raise PilotBudgetConflictError(
                "evaluation sidecar already exists while paired application continuity metadata is missing"
            )
        if pairing["pairing_state"] != "active":
            raise PilotBudgetConflictError(
                "paired-store initialization was interrupted before completion; refusing silent reset"
            )
        if (
            pairing["experiment_id"] != exp_id
            or pairing["budget_identity"] != bud_id
            or tuple(pairing["pilot_workspaces"]) != self.pilot_workspaces
        ):
            raise PilotBudgetConflictError("application paired store metadata belongs to a different experiment or scope")

        snapshot = self.evaluation_store.ensure_pilot_budget(
            self.binding,
            expected_store_identity=pairing["sidecar_store_identity"],
        )

        # Authoritative Configuration A ownership check on all sidecar operations and attempts.
        for op in sidecar_info["operations"]:
            if op["experiment_id"] != exp_id or op["budget_identity"] != bud_id:
                raise PilotBudgetConflictError("evaluation sidecar contains unowned or foreign-experiment operation")
        attempts_by_id = {item["attempt_identity"]: item for item in sidecar_info["attempts"]}
        for item in sidecar_info["attempts"]:
            if item["experiment_id"] != exp_id or item["budget_identity"] != bud_id:
                raise PilotBudgetConflictError("evaluation sidecar contains unowned or foreign-experiment attempt")
        charges_by_id = {item["attempt_identity"]: item for item in sidecar_info["charges"]}

        # Sidecar rollback / deletion detection: every mirrored Config A attempt in App DB must exist in Sidecar.
        max_ckpt_seq = 0
        for ckpt in app_info["sidecar_checkpoints"]:
            if ckpt["experiment_id"] != exp_id or ckpt["budget_identity"] != bud_id:
                raise PilotBudgetConflictError("application sidecar checkpoint belongs to another experiment")
            max_ckpt_seq = max(max_ckpt_seq, int(ckpt["a_sequence"]))
            att = attempts_by_id.get(ckpt["attempt_identity"])
            if (
                att is None
                or att["operation_id"] != ckpt["operation_id"]
                or att["reserved_tokens"] != ckpt["reserved_tokens"]
                or att["a_sequence"] != ckpt["a_sequence"]
                or ckpt["attempt_identity"] not in charges_by_id
            ):
                raise PilotBudgetConflictError(
                    "evaluation sidecar is missing mirrored Configuration A attempt (possible stale backup or replacement)"
                )
        if int(ownership["a_sequence"]) < max_ckpt_seq:
            raise PilotBudgetConflictError("evaluation sidecar sequence is behind application checkpoint sequence")
        for eval_att_id, res_tok in app_info["eval_quota_attempt_identities"]:
            att = attempts_by_id.get(eval_att_id)
            if att is None or att["reserved_tokens"] != res_tok:
                raise PilotBudgetConflictError(
                    "evaluation sidecar is missing Configuration A quota event record (possible stale backup or loss)"
                )

        # App DB B/C/D ownership & rollback check: every B/C/D charge in Sidecar must match owned research_attempts.
        repo_attempts = persistence.list_workspace_attempts_for_reconciliation(
            self.pilot_workspaces,
            expected_experiment_id=exp_id,
            expected_budget_identity=bud_id,
        )
        repo_by_id = {item["attempt_id"]: item for item in repo_attempts}
        for charge_id, charge in charges_by_id.items():
            if charge["budget_identity"] != bud_id:
                raise PilotBudgetConflictError("sidecar contains budget charge for another budget identity")
            if charge_id in attempts_by_id:
                continue
            repo_item = repo_by_id.get(charge_id)
            if repo_item is None or (
                repo_item["workspace_id"],
                repo_item["operation_id"],
                repo_item["stage_id"],
                repo_item["estimated_reserved_tokens"],
            ) != (
                charge["workspace_id"],
                charge["operation_id"],
                charge["stage_id"],
                int(charge["reserved_tokens"]),
            ):
                raise PilotBudgetConflictError(
                    "application database is missing previously charged B/C/D attempt (possible stale backup or mismatch)"
                )
        return snapshot

    def snapshot(self) -> PilotBudgetSnapshot:
        return self.evaluation_store.pilot_budget_snapshot(self.binding.budget_identity)

    def check_available(self, workspace_id: str, reserved_tokens: int) -> None:
        if not self.applies_to_workspace(workspace_id):
            raise PilotBudgetConflictError(f"workspace {workspace_id!r} is outside this pilot budget")
        self.evaluation_store.check_pilot_budget_available(
            budget_identity=self.binding.budget_identity,
            reserved_tokens=reserved_tokens,
        )

    def reserve_charge(self, *, attempt_identity: str, workspace_id: str, operation_id: str,
                       stage_id: str, reserved_tokens: int, now_utc: datetime) -> None:
        if not self.applies_to_workspace(workspace_id):
            raise PilotBudgetConflictError(f"workspace {workspace_id!r} is outside this pilot budget")
        self.evaluation_store.reserve_pilot_budget_charge(
            budget_identity=self.binding.budget_identity,
            attempt_identity=attempt_identity,
            workspace_id=workspace_id,
            operation_id=operation_id,
            stage_id=stage_id,
            reserved_tokens=reserved_tokens,
            now_utc=now_utc,
        )

    def record_outcome(self, *, attempt_identity: str, outcome: str, usage: object | None,
                       usage_status: str, now_utc: datetime) -> None:
        self.evaluation_store.record_pilot_budget_outcome(
            budget_identity=self.binding.budget_identity,
            attempt_identity=attempt_identity,
            outcome=outcome,
            usage=usage,
            usage_status=usage_status,
            now_utc=now_utc,
        )

    def reconcile(self, persistence, *, now_utc: datetime) -> PilotBudgetSnapshot:
        self.ensure_bound(persistence, now_utc=now_utc)
        sidecar_info = self.evaluation_store.inspect_store_continuity()
        persistence.sync_sidecar_checkpoints(
            experiment_id=self.binding.experiment_id,
            budget_identity=self.binding.budget_identity,
            attempts=sidecar_info["attempts"],
            now_utc=now_utc,
        )
        attempts = persistence.list_workspace_attempts_for_reconciliation(
            self.pilot_workspaces,
            expected_experiment_id=self.binding.experiment_id,
            expected_budget_identity=self.binding.budget_identity,
        )
        return self.evaluation_store.reconcile_pilot_budget_attempts(
            budget_identity=self.binding.budget_identity,
            repository_attempts=attempts,
            now_utc=now_utc,
        )


def _normalize_rate_limit_windows(value: ProviderRateLimit | Sequence[ProviderRateLimit]) -> tuple[ProviderRateLimit, ...]:
    items = (value,) if isinstance(value, ProviderRateLimit) else tuple(value)
    if not items:
        raise ValueError("each registered provider requires at least one rate limit window")
    validated = tuple(ProviderRateLimit.model_validate(item.model_dump(mode="python")) for item in items)
    return tuple(sorted(validated, key=lambda item: item.window_seconds))


class ResearchInferenceScheduler:
    """Sequential scheduler backed by durable authorization and dispatch checkpoints."""

    def __init__(self, *, repository, consent_provider: ConsentProvider,
                 registrations: tuple[ResearchClientRegistration, ...],
                 dependent_stage_builders: tuple[TrustedStageRequestBuilder, ...] = (),
                 rate_limits: dict[str, ProviderRateLimit | Sequence[ProviderRateLimit]],
                 dispatch_enabled: bool = False,
                 clock: Callable[[], float], sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 utc_now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
                 evaluation_store=None,
                 max_quota_wait_seconds: float | None = None,
                 pilot_budget: PilotBudgetEnforcer | None = None):
        self._repository = repository
        self._consent_provider = consent_provider
        self._registrations = {item.configuration_identity: item for item in registrations}
        if len(self._registrations) != len(registrations):
            raise ValueError("client configuration identities must be unique")
        if any(item.model_id != validate_profile(item.capability_profile).model_id for item in registrations):
            raise ValueError("registered model must match its trusted capability profile")
        for item in registrations:
            validate_policy(item.accounting_policy)
        self._stage_builders = {item.identity: item for item in dependent_stage_builders}
        if len(self._stage_builders) != len(dependent_stage_builders):
            raise ValueError("dependent stage builder identities must be unique")
        self._rate_limit_windows = {key: _normalize_rate_limit_windows(value)
                                    for key, value in rate_limits.items()}
        self._rate_limits = {key: windows[0] for key, windows in self._rate_limit_windows.items()}
        if set(self._rate_limits) != {item.provider_id for item in registrations}:
            raise ValueError("every registered provider requires an explicit rate limit")
        if max_quota_wait_seconds is not None and (
            isinstance(max_quota_wait_seconds, bool)
            or not math.isfinite(max_quota_wait_seconds)
            or max_quota_wait_seconds < 0
        ):
            raise ValueError("max_quota_wait_seconds must be a finite non-negative number")
        self._max_quota_wait_seconds = max_quota_wait_seconds
        self.dispatch_enabled = dispatch_enabled
        self._clock = clock
        self._last_clock_value: float | None = None
        self._sleep = sleep
        self._utc_now = utc_now
        self._clock_origin = float(clock())
        self._utc_origin = utc_now().astimezone(timezone.utc)
        from scholarlens.storage.research import ResearchPersistence
        self._persistence = ResearchPersistence(repository)
        if evaluation_store is None:
            from scholarlens.storage.evaluation_inference import EvaluationInferenceStore
            database_path = repository.database.path
            evaluation_store = EvaluationInferenceStore(database_path.with_name(
                database_path.name + ".evaluation-inference.sqlite3"))
        self._evaluation_store = evaluation_store
        if pilot_budget is not None and pilot_budget.evaluation_store is not self._evaluation_store:
            raise ValueError("pilot budget must share the scheduler evaluation store")
        self._pilot_budget = pilot_budget
        self._evaluation_eligibility_check = None
        self._evaluation_scope = ContextVar(f"evaluation_scope_{id(self)}", default=None)
        self._pilot_budget_ready: bool = (self._pilot_budget is None)
        if self._pilot_budget is not None:
            self._pilot_budget.ensure_bound(self._persistence, now_utc=self._durable_time())
        self._scheduler_id = secrets.token_hex(16)
        self._approval_seal = object()
        self._operations: dict[str, _Operation] = {}
        self._executor_claimed = False
        self._recovered_workspaces: set[str] = set()
        self._active_dispatches = 0
        self._used_consent_receipts: set[str] = set()
        self._events: dict[str, list[tuple[float, int, str]]] = {key: [] for key in self._rate_limits}
        self._cooldown_until: dict[str, float] = {key: 0.0 for key in self._rate_limits}
        self._pending_approvals: dict[str, tuple[tuple[str, str, str, str, str, str, str], str, str, int]] = {}
        self._pending_authorization_keys: set[str] = set()
        self._durable_attempts: dict[str, dict[str, object]] = {}
        self._lock = asyncio.Lock()
        for registration in registrations:
            if registration.bind_scheduler is not None:
                registration.bind_scheduler(self._scheduler_id, self._approval_seal)

    def bind_evaluation_eligibility(self, check) -> None:
        """Install the runner's persisted evaluation gate at scheduler admission."""
        self._evaluation_eligibility_check = check

    @contextmanager
    def evaluation_scope(self, *, case_id: str, configuration: str, workspace_id: str,
                         paper_ids: tuple[str, ...], parent_result_identity: str | None):
        token = self._evaluation_scope.set((case_id, configuration, workspace_id, tuple(paper_ids),
            parent_result_identity))
        try:
            yield
        finally:
            self._evaluation_scope.reset(token)

    def _require_evaluation_eligibility(self, *, workspace_id: str, paper_ids: tuple[str, ...],
                                        stage: str | None = None) -> None:
        if self._pilot_budget is None:
            return
        scope = self._evaluation_scope.get()
        check = self._evaluation_eligibility_check
        if check is None:
            raise PermissionError("evaluation smoke eligibility is unavailable")
        if scope is None:
            # Once the persisted gate passes, separately authorized workflow
            # continuations may enter the shared scheduler without runner context.
            if check(None, None, workspace_id, tuple(paper_ids), None, stage):
                return
            raise PermissionError("evaluation smoke eligibility is unavailable")
        case_id, configuration, scoped_workspace, scoped_papers, parent = scope
        if (workspace_id != scoped_workspace or not paper_ids or
                len(set(paper_ids)) != len(paper_ids) or not set(paper_ids).issubset(scoped_papers)):
            raise PermissionError("evaluation scheduler request differs from its case scope")
        if not check(case_id, configuration, workspace_id, tuple(paper_ids), parent, stage):
            raise PermissionError("evaluation request is not eligible under the persisted TXT-01 smoke gate")

    async def authorize_operation(self, authorization: OperationAuthorization, *,
                                  expected_receipt_id: str | None = None) -> str:
        """Obtain backend consent for an intent; caller-supplied approval records are not accepted."""
        authorization = OperationAuthorization.model_validate(authorization.model_dump(mode="python"))
        if self._pilot_budget is not None:
            self._require_evaluation_eligibility(workspace_id=authorization.workspace_id,
                paper_ids=authorization.paper_ids, stage=authorization.stages[0].stage if authorization.stages else None)
        if not authorization.purpose.startswith("structured_analysis:"):
            return await self._authorize_operation_reserved(authorization,
                expected_receipt_id=expected_receipt_id)
        authorization_key = _authorization_key(authorization)
        async with self._lock:
            if authorization_key in self._pending_authorization_keys or any(
                    _authorization_key(item.authorization) == authorization_key and
                    item.state not in {"revoked", "cancelled", "expired"}
                    for item in self._operations.values()):
                raise PermissionError("an equivalent paper authorization is already pending or durable")
            for existing_operation_id in self._persistence.list_operation_ids(authorization.workspace_id):
                try:
                    contract = self._persistence.load_operation_contract(authorization.workspace_id,
                        existing_operation_id)
                    persisted_authorization = self._persistence.load_authorization(authorization.workspace_id,
                        contract.authorization_id)
                    persisted_state = self._persistence.load_operation_state(authorization.workspace_id,
                        existing_operation_id)
                except Exception:
                    continue
                if (persisted_state.state not in {"revoked", "cancelled", "expired"} and
                        _authorization_key(persisted_authorization) == authorization_key):
                    raise PermissionError("an equivalent paper authorization is already pending or durable")
            self._pending_authorization_keys.add(authorization_key)
        try:
            return await self._authorize_operation_reserved(authorization,
                expected_receipt_id=expected_receipt_id)
        finally:
            async with self._lock:
                self._pending_authorization_keys.discard(authorization_key)

    async def authorize_operations_atomically(self, authorizations: tuple[OperationAuthorization, ...], *,
                                               expected_receipt_ids: tuple[str, ...]) -> tuple[str, ...]:
        """Confirm every exact paper receipt, then durably activate the full set in one SQLite transaction."""
        checked = tuple(OperationAuthorization.model_validate(item.model_dump(mode="python"))
            for item in authorizations)
        if (not checked or len(checked) != len(expected_receipt_ids) or
                len({item.workspace_id for item in checked}) != 1 or
                any(not item.purpose.startswith("structured_analysis:") or len(item.paper_ids) != 1
                    for item in checked) or len({item.paper_ids[0] for item in checked}) != len(checked)):
            raise PermissionError("atomic authorization requires unique exact paper operations")
        if self._pilot_budget is not None:
            for item in checked:
                self._require_evaluation_eligibility(workspace_id=item.workspace_id,
                    paper_ids=item.paper_ids, stage=item.stages[0].stage if item.stages else None)
        keys = tuple(_authorization_key(item) for item in checked)
        async with self._lock:
            if len(set(keys)) != len(keys) or any(key in self._pending_authorization_keys for key in keys):
                raise PermissionError("paper authorization is already pending")
            for key, authorization in zip(keys, checked):
                if any(_authorization_key(item.authorization) == key and item.state not in
                        {"revoked", "cancelled", "expired"} for item in self._operations.values()):
                    raise PermissionError("equivalent paper authorization is already durable")
                for persisted_id in self._persistence.list_operation_ids(authorization.workspace_id):
                    try:
                        contract = self._persistence.load_operation_contract(authorization.workspace_id, persisted_id)
                        persisted_auth = self._persistence.load_authorization(authorization.workspace_id,
                            contract.authorization_id)
                        persisted_state = self._persistence.load_operation_state(authorization.workspace_id, persisted_id)
                    except Exception:
                        continue
                    if (persisted_state.state not in {"revoked", "cancelled", "expired"} and
                            _authorization_key(persisted_auth) == key):
                        raise PermissionError("equivalent paper authorization is already durable")
            self._pending_authorization_keys.update(keys)
        try:
            confirmations = []
            for authorization, expected_id in zip(checked, expected_receipt_ids):
                if authorization.expires_at <= self._now():
                    raise PermissionError("authorization is already expired")
                for permission in authorization.stages:
                    registration = self._registrations.get(permission.model_configuration_identity)
                    if (registration is None or permission.provider_id != registration.provider_id or
                            permission.capability_profile_identity != validate_profile(registration.capability_profile).identity or
                            permission.accounting_policy_identity != validate_policy(registration.accounting_policy).identity):
                        raise PermissionError("authorization stage configuration is not registered")
                confirmation = await self._consent_provider.obtain_consent(authorization)
                if confirmation is None:
                    raise PermissionError("operation was not authorized")
                confirmation = ConsentConfirmation.model_validate(confirmation.model_dump(mode="python"))
                if (confirmation.authorization_identity != authorization.identity or
                        confirmation.receipt_id != expected_id or authorization.expires_at <= self._now()):
                    raise PermissionError("paper consent receipt differs from its batch-bound authorization")
                confirmations.append(confirmation)
            if len({item.receipt_id for item in confirmations}) != len(confirmations):
                raise PermissionError("consent receipt was reused")
            from scholarlens.storage.research import (ResearchAuthorizationContract,
                ResearchOperationContract, ResearchOperationState, ResearchStageContract, ResearchStageState, _sha256)
            now_utc = self._durable_time()
            records = []
            operation_ids = []
            for authorization, confirmation in zip(checked, confirmations):
                operation_id = "op_" + secrets.token_hex(16)
                operation_ids.append(operation_id)
                expiry = now_utc + timedelta(seconds=authorization.expires_at - self._now())
                durable_auth = ResearchAuthorizationContract.build(workspace_id=authorization.workspace_id,
                    authorization_id="auth_" + secrets.token_hex(16), purpose=authorization.purpose,
                    workflow_id=authorization.workflow_id,
                    workflow_reservation_id=authorization.workflow_reservation_id,
                    workflow_role=authorization.workflow_role,
                    paper_ids=authorization.paper_ids, permitted_evidence_ids=authorization.permitted_evidence_ids,
                    permitted_representations=authorization.permitted_representations,
                    permitted_caption_relationships=authorization.permitted_caption_relationships,
                    stages=authorization.stages, max_request_attempts=authorization.max_request_attempts,
                    max_reserved_tokens=authorization.max_reserved_tokens,
                    consent_receipt_identity=_sha256(confirmation.receipt_id.encode("utf-8")),
                    issued_at_utc=now_utc, expires_at_utc=expiry)
                durable_operation = ResearchOperationContract.build(workspace_id=authorization.workspace_id,
                    operation_id=operation_id, authorization_id=durable_auth.authorization_id,
                    manifest_id=None, created_at_utc=now_utc)
                initial = ResearchOperationState(workspace_id=authorization.workspace_id, operation_id=operation_id,
                    state="authorized", request_attempts=0, reserved_tokens=0, state_version=1, updated_at_utc=now_utc)
                stage_records = []
                for permission in authorization.stages:
                    registration = self._registrations[permission.model_configuration_identity]
                    contract = ResearchStageContract.build(workspace_id=authorization.workspace_id,
                        operation_id=operation_id, stage_id=permission.stage,
                        configuration_identity=registration.configuration_identity,
                        capability_profile_identity=permission.capability_profile_identity,
                        accounting_policy_identity=permission.accounting_policy_identity,
                        stage_permission=permission, created_at_utc=now_utc)
                    stage_records.append((contract, ResearchStageState(workspace_id=authorization.workspace_id,
                        operation_id=operation_id, stage_id=permission.stage, state="pending", state_version=1,
                        updated_at_utc=now_utc)))
                records.append((durable_auth, durable_operation, initial, tuple(stage_records)))
            self._persistence.save_authorized_operations(tuple(records))
            async with self._lock:
                self._used_consent_receipts.update(item.receipt_id for item in confirmations)
                for operation_id, authorization, durable_auth in zip(operation_ids, checked,
                        (item[0] for item in records)):
                    operation = _Operation(operation_id, authorization)
                    operation.durable_authorization_identity = durable_auth.authorization_identity
                    operation.durable_stage_versions = {item.stage: 1 for item in authorization.stages}
                    self._operations[operation_id] = operation
            return tuple(operation_ids)
        finally:
            async with self._lock:
                self._pending_authorization_keys.difference_update(keys)

    async def _authorize_operation_reserved(self, authorization: OperationAuthorization, *,
                                            expected_receipt_id: str | None) -> str:
        authorization = OperationAuthorization.model_validate(authorization.model_dump(mode="python"))
        for stage_permission in authorization.stages:
            registration = self._registrations.get(stage_permission.model_configuration_identity)
            if registration is None or stage_permission.provider_id != registration.provider_id:
                raise PermissionError("authorization stage provider configuration is not registered")
            if (stage_permission.capability_profile_identity != validate_profile(registration.capability_profile).identity or
                    stage_permission.accounting_policy_identity != validate_policy(registration.accounting_policy).identity):
                raise PermissionError("authorization stage capability or accounting profile is not registered")
            if stage_permission.request_builder_identity is not None:
                builder = self._stage_builders.get(stage_permission.request_builder_identity)
                if builder is None or builder.stage != stage_permission.stage:
                    raise PermissionError("dependent-stage builder is not trusted or does not match stage")
        now = self._now()
        if authorization.expires_at <= now:
            raise PermissionError("authorization is already expired")
        receipt = await self._consent_provider.obtain_consent(authorization)
        if receipt is None:
            raise PermissionError("operation was not authorized")
        receipt = ConsentConfirmation.model_validate(receipt.model_dump(mode="python"))
        if receipt.authorization_identity != authorization.identity:
            raise PermissionError("consent receipt does not bind this operation intent")
        if expected_receipt_id is not None and receipt.receipt_id != expected_receipt_id:
            raise PermissionError("scheduler consent receipt differs from the batch-bound paper receipt")
        if authorization.expires_at <= self._now():
            raise PermissionError("authorization expired while awaiting consent")
        operation_id = "op_" + secrets.token_hex(16)
        async with self._lock:
            if receipt.receipt_id in self._used_consent_receipts:
                raise PermissionError("consent receipt has already been used")
            now_utc = self._durable_time()
            lifetime = authorization.expires_at - self._now()
            durable_expiry = now_utc + timedelta(seconds=lifetime)
            from scholarlens.storage.research import (ResearchAuthorizationContract,
                ResearchOperationContract, ResearchOperationState, ResearchStageContract, ResearchStageState)
            from scholarlens.storage.research import _sha256
            receipt_identity = _sha256(receipt.receipt_id.encode("utf-8"))
            durable_auth = ResearchAuthorizationContract.build(workspace_id=authorization.workspace_id,
                authorization_id="auth_" + secrets.token_hex(16), purpose=authorization.purpose,
                workflow_id=authorization.workflow_id,
                workflow_reservation_id=authorization.workflow_reservation_id,
                workflow_role=authorization.workflow_role,
                paper_ids=authorization.paper_ids, permitted_evidence_ids=authorization.permitted_evidence_ids,
                permitted_representations=authorization.permitted_representations,
                permitted_caption_relationships=authorization.permitted_caption_relationships,
                stages=authorization.stages, max_request_attempts=authorization.max_request_attempts,
                max_reserved_tokens=authorization.max_reserved_tokens, consent_receipt_identity=receipt_identity,
                issued_at_utc=now_utc, expires_at_utc=durable_expiry)
            durable_operation = ResearchOperationContract.build(workspace_id=authorization.workspace_id,
                operation_id=operation_id, authorization_id=durable_auth.authorization_id,
                manifest_id=None, created_at_utc=now_utc)
            initial = ResearchOperationState(workspace_id=authorization.workspace_id, operation_id=operation_id,
                state="authorized", request_attempts=0, reserved_tokens=0, state_version=1, updated_at_utc=now_utc)
            stage_records = []
            for permission in authorization.stages:
                registration = self._registrations[permission.model_configuration_identity]
                stage_contract = ResearchStageContract.build(workspace_id=authorization.workspace_id,
                    operation_id=operation_id, stage_id=permission.stage,
                    configuration_identity=registration.configuration_identity,
                    capability_profile_identity=permission.capability_profile_identity,
                    accounting_policy_identity=permission.accounting_policy_identity,
                    stage_permission=permission, created_at_utc=now_utc)
                stage_records.append((stage_contract, ResearchStageState(workspace_id=authorization.workspace_id,
                    operation_id=operation_id, stage_id=permission.stage, state="pending", state_version=1,
                    updated_at_utc=now_utc)))
            try:
                self._persistence.save_authorized_operation(durable_auth, durable_operation, initial, tuple(stage_records))
            except Exception as exc:
                raise PermissionError("durable authorization could not be committed") from exc
            self._used_consent_receipts.add(receipt.receipt_id)
            operation = _Operation(operation_id, authorization)
            operation.durable_authorization_identity = durable_auth.authorization_identity
            operation.durable_stage_versions = {permission.stage: 1 for permission in authorization.stages}
            self._operations[operation_id] = operation
        return operation_id

    def registered_client(self, configuration_identity: str) -> ResearchClientRegistration:
        """Return a trusted registered client profile for local workflow planning."""
        registration = self._registrations.get(configuration_identity)
        if registration is None:
            raise PermissionError("model configuration is not registered")
        return registration

    def uses_consent_provider(self, provider: ConsentProvider) -> bool:
        """Allow a workflow to verify it shares its trusted receipt boundary with this scheduler."""
        return self._consent_provider is provider

    def operation_authorization(self, operation_id: str) -> OperationAuthorization:
        """Return the immutable in-memory authorization reconstructed from durable records."""
        operation = self._operations.get(operation_id)
        if operation is None:
            raise PermissionError("unknown operation")
        return OperationAuthorization.model_validate(operation.authorization.model_dump(mode="python"))

    def matching_stage_operations(self, *, workspace_id: str, paper_id: str, stage: str,
                                  request_identity: str, payload_identity: str,
                                  manifest_id: str, configuration_identity: str,
                                  capability_profile_identity: str,
                                  accounting_policy_identity: str) -> tuple[str, ...]:
        """Find durable operations already bound to the exact request, without dispatching."""
        matches = []
        for operation_id in self._persistence.list_operation_ids(workspace_id):
            try:
                operation = self._persistence.load_operation_contract(workspace_id, operation_id)
                authorization = self._persistence.load_authorization(workspace_id, operation.authorization_id)
                stage_contract, _state = self._persistence.load_stage(workspace_id, operation_id, stage)
                operation_state = self._persistence.load_operation_state(workspace_id, operation_id)
            except Exception:
                continue
            if (_state.state in {"cancelled", "revoked", "expired"} or
                    operation_state.state in {"cancelled", "revoked", "expired"}):
                continue
            permission = stage_contract.stage_permission
            if (authorization.paper_ids == (paper_id,) and authorization.workspace_id == workspace_id and
                    permission.stage == stage and permission.initial_request_identity == request_identity and
                    permission.initial_payload_identity == payload_identity and
                    stage_contract.configuration_identity == configuration_identity and
                    stage_contract.capability_profile_identity == capability_profile_identity and
                    stage_contract.accounting_policy_identity == accounting_policy_identity and
                    authorization.purpose.startswith("structured_analysis:") and
                    operation.manifest_id in (None, manifest_id)):
                matches.append(operation_id)
        return tuple(matches)

    def matching_historical_stage_operations(self, *, workspace_id: str, paper_id: str, stage: str,
                                             request_identity: str, payload_identity: str,
                                             manifest_id: str) -> tuple[str, ...]:
        """Find exact historical request attempts without declaring current cache eligibility."""
        matches = []
        for operation_id in self._persistence.list_operation_ids(workspace_id):
            try:
                operation = self._persistence.load_operation_contract(workspace_id, operation_id)
                authorization = self._persistence.load_authorization(workspace_id, operation.authorization_id)
                stage_contract, stage_state = self._persistence.load_stage(workspace_id, operation_id, stage)
                operation_state = self._persistence.load_operation_state(workspace_id, operation_id)
            except Exception:
                continue
            permission = stage_contract.stage_permission
            if (authorization.paper_ids == (paper_id,) and authorization.workspace_id == workspace_id and
                    permission.stage == stage and permission.initial_request_identity == request_identity and
                    permission.initial_payload_identity == payload_identity and
                    authorization.purpose.startswith("structured_analysis:") and
                    operation.manifest_id in (None, manifest_id)):
                matches.append(operation_id)
        return tuple(matches)

    def operation_state(self, operation_id: str) -> OperationState:
        operation = self._operations.get(operation_id)
        if operation is None:
            raise PermissionError("unknown operation")
        self._refresh_expiry(operation)
        return OperationState(operation_id=operation_id, authorization_identity=operation.durable_authorization_identity or operation.authorization.identity,
            state=operation.state, request_attempts=operation.attempts, reserved_tokens=operation.reserved_tokens,
            cancellation_requested=operation.cancellation_requested,
            revocation_requested=operation.revocation_requested,
            latest_attempt_outcome=operation.latest_attempt_outcome,
            remote_outcome_unknown=operation.remote_outcome_unknown)

    def provider_rate_limits(self, provider_id: str) -> tuple[ProviderRateLimit, ...]:
        """Return all configured quota windows for a registered provider."""
        return self._rate_limit_windows[provider_id]

    @property
    def pilot_budget(self) -> PilotBudgetEnforcer | None:
        return self._pilot_budget

    @staticmethod
    def _wait_until_expired(now: float, at: float, window_seconds: float) -> float:
        expires_at = at + window_seconds
        wait = max(0.0, expires_at - now)
        while (now + wait) - at < window_seconds:
            bumped_target = math.nextafter(now + wait, math.inf)
            next_wait = bumped_target - now
            if next_wait <= wait:
                next_wait = math.nextafter(wait, math.inf)
            wait = next_wait
        return wait

    def _window_wait_seconds(self, provider_id: str, reserved_tokens: int, now: float) -> float | None:
        windows = self._rate_limit_windows[provider_id]
        max_window = max(window.window_seconds for window in windows)
        events = self._events[provider_id]
        events[:] = sorted(
            ((at, tokens, identity) for at, tokens, identity in events if now - at < max_window),
            key=lambda item: item[0],
        )
        required_wait: float | None = None
        for window in windows:
            if reserved_tokens > window.max_reserved_tokens or window.max_requests < 1:
                raise QuotaError("request_exceeds_provider_token_window")
            win_events = [item for item in events if now - item[0] < window.window_seconds]
            wait_for_window = 0.0
            if len(win_events) >= window.max_requests:
                idx = len(win_events) - window.max_requests
                wait_for_window = max(
                    wait_for_window,
                    self._wait_until_expired(now, win_events[idx][0], window.window_seconds),
                )
            total_tokens = sum(item[1] for item in win_events)
            if total_tokens + reserved_tokens > window.max_reserved_tokens:
                remaining = total_tokens
                token_wait = 0.0
                for at, tokens, _identity in win_events:
                    remaining -= tokens
                    token_wait = max(token_wait, self._wait_until_expired(now, at, window.window_seconds))
                    if remaining + reserved_tokens <= window.max_reserved_tokens:
                        break
                wait_for_window = max(wait_for_window, token_wait)
            if len(win_events) >= window.max_requests or total_tokens + reserved_tokens > window.max_reserved_tokens:
                required_wait = wait_for_window if required_wait is None else max(required_wait, wait_for_window)
        return required_wait

    def _require_pilot_budget_ready(self, workspace_id: str) -> None:
        if (
            not self._executor_claimed
            or workspace_id not in self._recovered_workspaces
            or (self._pilot_budget is not None and not self._pilot_budget_ready)
        ):
            raise PermissionError("workspace executor recovery and budget reconciliation required before dispatch")

    def recover_operations(self, workspace_id: str) -> tuple[str, ...]:
        """Claim the single local executor and reconstruct persisted operations without dispatching."""
        if self._active_dispatches or self._pending_approvals:
            raise PermissionError("cannot recover while a dispatch, permit, or provider attempt is active")
        if self._executor_claimed:
            if workspace_id not in self._recovered_workspaces or (
                self._pilot_budget is not None and not self._pilot_budget_ready
            ):
                if self._pilot_budget is not None:
                    self._pilot_budget_ready = False
                try:
                    restored_ids: list[str] = []
                    restored_ops: dict[str, _Operation] = {}
                    if workspace_id not in self._recovered_workspaces:
                        restored_ids, restored_ops = self._prepare_workspace_recovery(workspace_id)
                    if self._evaluation_store is not None:
                        self._evaluation_store.recover_unknown()
                    if self._pilot_budget is not None:
                        self._pilot_budget.reconcile(self._persistence, now_utc=self._durable_time())
                        self._pilot_budget_ready = True
                    if restored_ops:
                        self._operations.update(restored_ops)
                    self._recovered_workspaces.add(workspace_id)
                    if not restored_ids:
                        return tuple(operation_id for operation_id, operation in self._operations.items()
                                     if operation.authorization.workspace_id == workspace_id)
                    return tuple(restored_ids)
                except BaseException:
                    self._pilot_budget_ready = (self._pilot_budget is None)
                    if self._pilot_budget is not None:
                        self._recovered_workspaces.clear()
                    raise
            return tuple(operation_id for operation_id, operation in self._operations.items()
                         if operation.authorization.workspace_id == workspace_id)
        if self._pilot_budget is not None:
            self._pilot_budget_ready = False
        self._persistence.claim_executor(self._scheduler_id, now_utc=self._durable_time())
        self._executor_claimed = True
        try:
            if self._evaluation_store is not None:
                self._evaluation_store.recover_unknown()
            self._restore_provider_limits()
            restored_ids, restored_ops = self._prepare_workspace_recovery(workspace_id)
            if self._pilot_budget is not None:
                self._pilot_budget.reconcile(self._persistence, now_utc=self._durable_time())
                self._pilot_budget_ready = True
            self._operations.update(restored_ops)
            self._recovered_workspaces.add(workspace_id)
            return tuple(restored_ids)
        except BaseException:
            self._pilot_budget_ready = (self._pilot_budget is None)
            self._persistence.release_executor(self._scheduler_id)
            self._executor_claimed = False
            self._recovered_workspaces.clear()
            raise

    def release_executor(self) -> None:
        """Release the local execution lease after all provider calls have returned."""
        if self._active_dispatches or self._pending_approvals:
            raise PermissionError("cannot release executor ownership while dispatch work is active")
        self._persistence.release_executor(self._scheduler_id)
        self._executor_claimed = False
        self._recovered_workspaces.clear()
        self._pilot_budget_ready = (self._pilot_budget is None)

    def _ensure_executor(self, workspace_id: str) -> None:
        if (
            not self._executor_claimed
            or workspace_id not in self._recovered_workspaces
            or (self._pilot_budget is not None and not self._pilot_budget_ready)
        ):
            self.recover_operations(workspace_id)

    async def authorize_no_evidence(self, *, authorization: EvaluationNoEvidenceAuthorization,
                                    request: EvaluationNoEvidenceRequest,
                                    expected_receipt_id: str | None = None) -> str:
        """Persist one explicit, exact evaluation-only consent without a research manifest."""
        if self._evaluation_store is None:
            raise PermissionError("evaluation persistence is not configured")
        authorization = EvaluationNoEvidenceAuthorization.model_validate(authorization.model_dump(mode="python"))
        request = EvaluationNoEvidenceRequest.model_validate(request.model_dump(mode="python"))
        if self._pilot_budget is not None:
            self._require_evaluation_eligibility(workspace_id=authorization.workspace_id,
                paper_ids=request.task.paper_scope, stage="generation")
        if self._durable_time().timestamp() >= authorization.expires_at:
            raise PermissionError("evaluation authorization expired before consent")
        if (authorization.request_identity, authorization.payload_identity,
            authorization.task_contract_identity, authorization.model_id) != (
                request.request_identity, request.payload_identity, request.task_contract_identity,
                request.settings.model_id):
            raise PermissionError("evaluation authorization does not bind the exact task and request")
        if authorization.evaluation_case_id is not None:
            if (authorization.evaluation_configuration != "A" or
                    authorization.benchmark_version is None or authorization.benchmark_fingerprint is None or
                    authorization.configuration_fingerprint is None or authorization.experiment_id is None or
                    authorization.budget_identity is None):
                raise PermissionError("case-scoped no-evidence authorization binding is incomplete")
            if (self._pilot_budget is None or not self._pilot_budget.validate_case_binding(
                    case_id=authorization.evaluation_case_id, workspace_id=authorization.workspace_id,
                    paper_ids=request.task.paper_scope, benchmark_version=authorization.benchmark_version,
                    benchmark_fingerprint=authorization.benchmark_fingerprint,
                    configuration_fingerprint=authorization.configuration_fingerprint,
                    experiment_id=authorization.experiment_id)):
                raise PermissionError("no-evidence authorization is outside the authoritative frozen case scope")
        registration = self._registrations.get(authorization.client_configuration_identity)
        if registration is None or (registration.provider_id, registration.model_id,
                registration.configuration_identity, registration.accounting_policy.identity,
                registration.capability_profile.identity) != (authorization.provider_id, authorization.model_id,
                authorization.client_configuration_identity, authorization.accounting_policy_identity,
                authorization.capability_profile_identity):
            raise PermissionError("evaluation provider or accounting configuration is not registered")
        if request.settings != registration.inference_settings:
            raise PermissionError("evaluation generation settings differ from registered client")
        payload = registration.prepare_payload(request)
        if payload.payload_identity != request.payload_identity:
            raise PermissionError("evaluation provider payload differs from request identity")
        from scholarlens.core.accounting import account_payload
        accounting = account_payload(request_identity=request.request_identity, payload=payload,
            profile=registration.capability_profile, policy=registration.accounting_policy)
        accounting = registration.verify_request_accounting(request, payload, accounting)
        if accounting_identity(accounting) != authorization.accounting_identity:
            raise PermissionError("evaluation accounting identity differs from authorization")
        if accounting.capacity_exceeded or accounting.total_token_reservation > authorization.max_reserved_tokens:
            raise CapacityError(accounting.capacity_exceeded or "evaluation request exceeds authorized token budget")
        receipt = await self._consent_provider.obtain_consent(authorization)  # type: ignore[arg-type]
        receipt = None if receipt is None else ConsentConfirmation.model_validate(receipt.model_dump(mode="python"))
        if receipt is None or receipt.authorization_identity != authorization.identity:
            raise PermissionError("explicit evaluation consent was not confirmed for this authorization")
        if expected_receipt_id is not None and receipt.receipt_id != expected_receipt_id:
            raise PermissionError("evaluation consent receipt identity mismatch")
        if receipt.receipt_id in self._used_consent_receipts:
            raise PermissionError("evaluation consent receipt was already consumed")
        if self._pilot_budget is not None:
            if (
                authorization.experiment_id != self._pilot_budget.binding.experiment_id
                or authorization.budget_identity != self._pilot_budget.budget_identity
            ):
                raise PilotBudgetConflictError("evaluation authorization does not bind the authoritative pilot experiment")
            if not self._pilot_budget.applies_to_workspace(authorization.workspace_id):
                raise PilotBudgetConflictError("evaluation authorization workspace is outside pilot scope")
        self._evaluation_store.authorize(authorization, request, accounting.model_dump(mode="json"),
            receipt_id=receipt.receipt_id)
        self._used_consent_receipts.add(receipt.receipt_id)
        return authorization.operation_id

    async def dispatch_no_evidence(self, *, operation_id: str,
                                   request: EvaluationNoEvidenceRequest) -> ResearchInferenceResponse:
        """Dispatch one authorized control request through shared quota and transport permit boundaries."""
        if not self.dispatch_enabled or self._evaluation_store is None:
            raise PermissionError("evaluation dispatch is disabled or persistence is unavailable")
        initial = self._evaluation_store.get_operation(operation_id)
        if initial is None:
            raise PermissionError("unknown evaluation operation")
        initial_auth = json.loads(initial["authorization_json"])["authorization"]
        if self._pilot_budget is not None:
            initial_request = EvaluationNoEvidenceRequest.model_validate_json(initial["request_json"])
            self._require_evaluation_eligibility(workspace_id=initial_auth["workspace_id"],
                paper_ids=initial_request.task.paper_scope, stage="generation")
        self._ensure_executor(initial_auth["workspace_id"])
        self._active_dispatches += 1
        try:
            await self._lock.acquire()
        except asyncio.CancelledError:
            self._active_dispatches -= 1
            raise
        try:
            self._require_pilot_budget_ready(initial_auth["workspace_id"])
            stored = self._evaluation_store.get_operation(operation_id)
            if stored is None:
                raise PermissionError("evaluation operation is not eligible for dispatch")
            if stored["operation_state"] == "completed":
                saved = self._evaluation_store.load_response(operation_id)
                if saved is None:
                    raise PermissionError("completed evaluation response is unavailable")
                return ResearchInferenceResponse.model_validate_json(json.dumps(saved))
            if stored["operation_state"] != "authorized":
                raise PermissionError("evaluation operation is not eligible for dispatch")
            auth_doc = json.loads(stored["authorization_json"])
            authorization = EvaluationNoEvidenceAuthorization.model_validate(auth_doc["authorization"])
            exact = EvaluationNoEvidenceRequest.model_validate_json(stored["request_json"])
            if self._pilot_budget is not None:
                self._require_evaluation_eligibility(workspace_id=authorization.workspace_id,
                    paper_ids=exact.task.paper_scope, stage="generation")
            if authorization.identity != stored["authorization_identity"]:
                raise PermissionError("durable evaluation authorization identity is inconsistent")
            if authorization.evaluation_case_id is not None and (
                    authorization.evaluation_configuration != "A" or
                    authorization.experiment_id != stored.get("experiment_id") or
                    authorization.budget_identity != stored.get("budget_identity")):
                raise PermissionError("durable case-scoped evaluation authorization binding changed")
            request = EvaluationNoEvidenceRequest.model_validate(request.model_dump(mode="python"))
            if request.request_identity != exact.request_identity or request.payload_identity != exact.payload_identity:
                raise PermissionError("evaluation request changed after authorization")
            if self._durable_time().timestamp() >= authorization.expires_at:
                raise PermissionError("evaluation authorization expired")
            registration = self._registrations[authorization.client_configuration_identity]
            payload = registration.prepare_payload(exact)
            accounting = registration.verify_request_accounting(exact, payload,
                RequestAccounting.model_validate_json(stored["accounting_json"]))
            if (accounting_identity(accounting) != authorization.accounting_identity or
                    exact.request_identity != authorization.request_identity or
                    exact.payload_identity != authorization.payload_identity or
                    exact.task_contract_identity != authorization.task_contract_identity):
                raise PermissionError("durable evaluation request or accounting identity changed")
            windows = self._rate_limit_windows[authorization.provider_id]
            if accounting.capacity_exceeded or any(
                accounting.total_token_reservation > window.max_reserved_tokens or window.max_requests < 1
                for window in windows
            ):
                raise CapacityError(accounting.capacity_exceeded or "request_exceeds_provider_token_window")
            if self._pilot_budget is not None:
                self._pilot_budget.check_available(authorization.workspace_id, accounting.total_token_reservation)
            now = self._now()
            cooldown = self._cooldown_until[authorization.provider_id] - now
            if cooldown > 0:
                if self._max_quota_wait_seconds is not None and cooldown > self._max_quota_wait_seconds:
                    raise QuotaError("provider_cooldown_wait_exceeds_limit")
                await self._sleep(cooldown)
                now = self._now()
            if self._durable_time().timestamp() >= authorization.expires_at:
                raise PermissionError("evaluation authorization expired while waiting for provider quota")
            try:
                wait_needed = self._window_wait_seconds(authorization.provider_id, accounting.total_token_reservation, now)
            except QuotaError:
                raise QuotaError("provider_quota_unavailable_for_evaluation")
            if wait_needed is not None:
                raise QuotaError("provider_quota_unavailable_for_evaluation")
            reservation_id = secrets.token_hex(16)
            accounting_digest = accounting_identity(accounting)
            def consume(approval: DispatchApproval) -> bool:
                try:
                    self._require_evaluation_eligibility(workspace_id=authorization.workspace_id,
                        paper_ids=exact.task.paper_scope, stage="generation")
                except PermissionError:
                    return False
                if approval._seal is not self._approval_seal:
                    return False
                if self._pilot_budget is not None and not self._pilot_budget_ready:
                    return False
                if self._durable_time().timestamp() >= authorization.expires_at:
                    return False
                if self._window_wait_seconds(authorization.provider_id, accounting.total_token_reservation, self._now()) is not None:
                    return False
                dispatched_at = self._durable_time()
                a_sequence = self._evaluation_store.begin_attempt(
                    operation_id=operation_id,
                    attempt_identity=reservation_id,
                    provider_id=authorization.provider_id,
                    accounting_identity=accounting_digest,
                    reserved_tokens=accounting.total_token_reservation,
                    now_utc=dispatched_at,
                    budget_identity=None if self._pilot_budget is None else self._pilot_budget.budget_identity,
                    workspace_id=authorization.workspace_id,
                )
                try:
                    self._persistence.record_external_provider_event(
                        provider_id=authorization.provider_id,
                        attempt_identity=f"evaluation:{reservation_id}",
                        dispatched_at_utc=dispatched_at,
                        reserved_tokens=accounting.total_token_reservation,
                    )
                    if self._pilot_budget is not None:
                        if a_sequence is None:
                            raise PilotBudgetConflictError("missing Configuration A sequence counter")
                        self._persistence.record_sidecar_checkpoint(
                            attempt_identity=reservation_id,
                            experiment_id=self._pilot_budget.binding.experiment_id,
                            budget_identity=self._pilot_budget.budget_identity,
                            operation_id=operation_id,
                            reserved_tokens=accounting.total_token_reservation,
                            a_sequence=a_sequence,
                            now_utc=dispatched_at,
                        )
                except Exception:
                    if self._pilot_budget is not None:
                        self._pilot_budget_ready = False
                        self._recovered_workspaces.clear()
                    return False
                events = self._events[authorization.provider_id]
                events.append((self._now(), accounting.total_token_reservation, f"evaluation:{reservation_id}"))
                return True
            approval = DispatchApproval(self._scheduler_id, registration.configuration_identity, operation_id,
                exact.request_identity, payload.payload_identity, accounting_digest, reservation_id,
                consume, _seal=self._approval_seal)
            try:
                response = await registration.dispatch(exact, payload, accounting, approval)
                if not approval._used or response.request_identity != exact.request_identity:
                    raise PermissionError("evaluation transport response did not match its single-use permit")
                response_type = {"qa": EvaluationQAResponse,
                    "structured_analysis": EvaluationAnalysisResponse,
                    "research_synthesis": EvaluationSynthesisResponse}[exact.task.kind]
                try:
                    checked_response = response_type.model_validate_json(response.content)
                    if exact.task.kind == "research_synthesis":
                        for aspect in checked_response.model_dump(mode="python").values():
                            paper_ids = tuple(item["paper_id"] for item in aspect["per_paper_positions"])
                            if paper_ids != exact.task.paper_scope:
                                raise ValueError("synthesis positions must match exact authorized paper scope")
                except (ValueError, TypeError):
                    self._evaluation_store.complete_attempt(reservation_id, state="invalid_response",
                        usage=None if response.usage is None else response.usage.model_dump(mode="json"),
                        usage_status="provider_reported" if response.usage is not None else "unavailable",
                        response=None, failure_category="evaluation_response_contract_invalid")
                    raise PermissionError("provider response does not satisfy the evaluation response contract")
                self._evaluation_store.complete_attempt(reservation_id, state="completed",
                    usage=None if response.usage is None else response.usage.model_dump(mode="json"),
                    usage_status="provider_reported" if response.usage is not None else "unavailable",
                    response=response.model_dump(mode="json"), failure_category=None)
                return response
            except BaseException as exc:
                if approval._used:
                    usage = getattr(exc, "usage", None)
                    state = "unknown" if getattr(exc, "outcome", "outcome_unknown") == "outcome_unknown" else "provider_failed"
                    cooldown = getattr(exc, "cooldown_seconds", None)
                    cooldown_until = None
                    if (getattr(exc, "outcome", None) == "rate_limited" and isinstance(cooldown, (int, float))
                            and not isinstance(cooldown, bool) and math.isfinite(cooldown) and cooldown >= 0):
                        cooldown_until = self._durable_time() + timedelta(seconds=cooldown)
                        self._cooldown_until[authorization.provider_id] = max(self._cooldown_until[authorization.provider_id],
                            self._now() + cooldown)
                    try:
                        self._evaluation_store.complete_attempt(reservation_id, state=state,
                            usage=(usage.model_dump(mode="json") if hasattr(usage, "model_dump") else usage),
                            usage_status="provider_reported" if usage is not None else "unavailable",
                            response=None, failure_category=getattr(exc, "category", type(exc).__name__),
                            cooldown_until_utc=cooldown_until)
                        if cooldown_until is not None:
                            self._persistence.save_provider_cooldown(authorization.provider_id,
                                cooldown_until, now_utc=self._durable_time())
                    except Exception:
                        # In-flight remains authoritative and recovery will conservatively mark it unknown.
                        pass
                raise
        finally:
            self._lock.release()
            self._active_dispatches -= 1

    def cancel_no_evidence(self, operation_id: str) -> str:
        """Durably cancel unstarted evaluation work or request cancellation of an in-flight attempt."""
        if self._evaluation_store is None:
            raise PermissionError("evaluation persistence is unavailable")
        return self._evaluation_store.cancel_operation(operation_id)

    def _restore_provider_limits(self) -> None:
        now_utc = self._durable_time()
        now_mono = self._now()
        for provider_id, windows in self._rate_limit_windows.items():
            max_window_seconds = max(window.window_seconds for window in windows)
            restored = []
            persisted = list(self._persistence.list_provider_events(provider_id))
            if self._evaluation_store is not None:
                persisted.extend(self._evaluation_store.list_provider_events(provider_id))
            unique: dict[str, tuple[datetime, int, str]] = {}
            for event in persisted:
                previous = unique.get(event[2])
                if previous is not None and previous != event:
                    raise PermissionError("conflicting durable provider quota event identity")
                unique[event[2]] = event
            for dispatched_at, tokens, identity in unique.values():
                age = (now_utc - dispatched_at).total_seconds()
                if age < max_window_seconds:
                    restored.append((now_mono - age, tokens, identity))
            restored.sort(key=lambda item: item[0])
            self._events[provider_id] = restored
        for provider_id, until in self._persistence.load_provider_cooldowns().items():
            if provider_id in self._cooldown_until:
                remaining = max(0.0, (until - now_utc).total_seconds())
                self._cooldown_until[provider_id] = max(self._cooldown_until[provider_id], now_mono + remaining)
        if self._evaluation_store is not None:
            for provider_id, until in self._evaluation_store.provider_cooldowns().items():
                if provider_id in self._cooldown_until:
                    remaining = max(0.0, (until - now_utc).total_seconds())
                    self._cooldown_until[provider_id] = max(self._cooldown_until[provider_id], now_mono + remaining)

    def _restore_workspace(self, workspace_id: str) -> tuple[str, ...]:
        restored_ids, restored_ops = self._prepare_workspace_recovery(workspace_id)
        self._operations.update(restored_ops)
        return tuple(restored_ids)

    def _prepare_workspace_recovery(self, workspace_id: str) -> tuple[list[str], dict[str, _Operation]]:
        from scholarlens.storage.research import ResearchOperationState
        now_utc = self._durable_time()
        now_mono = self._now()
        restored_ops: dict[str, _Operation] = {}
        restored_ids: list[str] = []
        for operation_id in self._persistence.list_operation_ids(workspace_id):
            durable_operation = self._persistence.load_operation_contract(workspace_id, operation_id)
            durable_auth = self._persistence.load_authorization(workspace_id, durable_operation.authorization_id)
            persisted_state = self._persistence.load_operation_state(workspace_id, operation_id)
            remaining = (durable_auth.expires_at_utc - now_utc).total_seconds()
            expiry = max(0.000001, now_mono + max(0.000001, remaining))
            authorization = OperationAuthorization(purpose=durable_auth.purpose, workspace_id=durable_auth.workspace_id,
                paper_ids=durable_auth.paper_ids, permitted_evidence_ids=durable_auth.permitted_evidence_ids,
                permitted_representations=durable_auth.permitted_representations,
                permitted_caption_relationships=durable_auth.permitted_caption_relationships,
                stages=durable_auth.stages, max_request_attempts=durable_auth.max_request_attempts,
                max_reserved_tokens=durable_auth.max_reserved_tokens, expires_at=expiry)
            operation = _Operation(operation_id, authorization, state=persisted_state.state,
                attempts=persisted_state.request_attempts, reserved_tokens=persisted_state.reserved_tokens,
                cancellation_requested=persisted_state.cancellation_requested,
                revocation_requested=persisted_state.revocation_requested,
                durable_state_version=persisted_state.state_version,
                durable_authorization_identity=durable_auth.authorization_identity)
            operation.durable_stage_versions = {}
            stages = self._persistence.list_stage_ids(workspace_id, operation_id)
            for stage_id in stages:
                _contract, stage_state = self._persistence.load_stage(workspace_id, operation_id, stage_id)
                operation.durable_stage_versions[stage_id] = stage_state.state_version
                if stage_state.state == "completed":
                    response = self._persistence.latest_successful_response(workspace_id, operation_id, stage_id)
                    operation.completed_responses[stage_id] = response
            attempts = self._persistence.list_operation_attempts(workspace_id, operation_id)
            for attempt, outcome in attempts:
                outcome_name = "outcome_unknown" if outcome is None else outcome.outcome
                usage = None if outcome is None else outcome.provider_usage
                reliable = usage is not None and all(value is not None for value in (
                    usage.prompt_tokens, usage.completion_tokens, usage.total_tokens))
                reported = None if not reliable else usage.total_tokens
                operation.attempt_history.append(ResearchAttempt(attempt_identity=attempt.attempt_id,
                    operation_id=operation_id, stage=attempt.stage_id, outcome=outcome_name,
                    estimated_reserved_tokens=attempt.estimated_reserved_tokens, provider_reported_tokens=reported,
                    provider_usage=usage, usage_reliable=bool(reliable),
                    failure_category=None if outcome is None else outcome.failure_category,
                    transport=None if outcome is None else outcome.transport))
            if operation.attempt_history:
                latest = operation.attempt_history[-1]
                operation.latest_attempt_outcome = latest.outcome
                operation.remote_outcome_unknown = latest.outcome == "outcome_unknown"
                operation.last_attempt_id = latest.attempt_identity
            source_status = "available"
            try:
                from scholarlens.storage.repository import NotFoundError
                from scholarlens.storage.assets import AssetIntegrityError
                from scholarlens.core.research_scheduler import validate_authoritative_manifest
                for stage_id in stages:
                    try:
                        manifest = self._persistence.load_prepared_manifest_for_stage(workspace_id, operation_id, stage_id)
                    except NotFoundError:
                        continue
                    validate_authoritative_manifest(self._repository, manifest)
            except (NotFoundError, AssetIntegrityError):
                source_status = "missing"
            except Exception:
                source_status = "invalidated"
            self._persistence.set_operation_source_status(workspace_id, operation_id, source_status, now_utc=now_utc)
            restored_ops[operation_id] = operation
            restored_ids.append(operation_id)
        return restored_ids, restored_ops

    def attempts_for_operation(self, operation_id: str) -> tuple[ResearchAttempt, ...]:
        operation = self._operations.get(operation_id)
        if operation is None:
            raise PermissionError("unknown operation")
        return tuple(operation.attempt_history)

    def completed_response(self, operation_id: str, stage: str) -> ResearchInferenceResponse | None:
        operation = self._operations.get(operation_id)
        if operation is None:
            raise PermissionError("unknown operation")
        return operation.completed_responses.get(stage)

    def validate_stage_prerequisites(self, operation_id: str, stage: str, result_ids: tuple[str, ...], *,
                                     eligibility: Literal["valid", "verification_candidate",
                                                          "verified_finalization"] = "valid"):
        """Validate exact persisted prerequisites before a workflow builds a stage request."""
        operation = self._operations.get(operation_id)
        if operation is None:
            raise PermissionError("unknown operation")
        self._check_active(operation, stage=stage)
        permission = next((item for item in operation.authorization.stages if item.stage == stage), None)
        if permission is None:
            raise PermissionError("workflow stage is not authorized")
        return self._persistence.validate_prerequisite_results(operation.authorization.workspace_id,
            result_ids, eligibility=eligibility)

    def cancel(self, operation_id: str) -> None:
        operation = self._operations.get(operation_id)
        if operation is None:
            raise PermissionError("unknown operation")
        operation.durable_state_version = self._persistence.request_operation_stop(
            operation.authorization.workspace_id, operation_id, kind="cancel",
            expected_state_version=operation.durable_state_version, now_utc=self._durable_time())
        operation.cancellation_requested = True
        if operation.state == "authorized":
            operation.state = "cancelled"
        elif operation.state == "in_flight":
            operation.state = "cancel_requested"

    def revoke(self, operation_id: str) -> None:
        operation = self._operations.get(operation_id)
        if operation is None:
            raise PermissionError("unknown operation")
        operation.durable_state_version = self._persistence.request_operation_stop(
            operation.authorization.workspace_id, operation_id, kind="revoke",
            expected_state_version=operation.durable_state_version, now_utc=self._durable_time())
        operation.revocation_requested = True
        if operation.state == "authorized":
            operation.state = "revoked"
        elif operation.state == "in_flight":
            operation.state = "revocation_requested"

    def _refresh_expiry(self, operation: _Operation) -> None:
        if operation.state in {"authorized", "in_flight"} and self._now() >= operation.authorization.expires_at:
            if operation.state == "authorized":
                operation.durable_state_version = self._persistence.mark_operation_expired(
                    operation.authorization.workspace_id, operation.operation_id,
                    expected_state_version=operation.durable_state_version, now_utc=self._durable_time())
            operation.state = "expired"

    def _now(self) -> float:
        value = self._clock()
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RuntimeError("scheduler clock must return finite monotonic seconds")
        value = float(value)
        if self._last_clock_value is not None and value < self._last_clock_value:
            raise RuntimeError("scheduler clock moved backwards")
        self._last_clock_value = value
        return value

    def _durable_time(self) -> datetime:
        return self._utc_origin + timedelta(seconds=max(0.0, self._now() - self._clock_origin))

    def _check_active(self, operation: _Operation, *, stage: str) -> None:
        self._refresh_expiry(operation)
        if self._persistence.operation_source_status(operation.authorization.workspace_id, operation.operation_id) != "available":
            raise PermissionError("required research sources are missing or invalidated")
        if operation.state != "authorized" or operation.remote_outcome_unknown:
            raise PermissionError(f"operation is {operation.state}")
        if not any(item.stage == stage for item in operation.authorization.stages):
            raise PermissionError("workflow stage is not authorized")

    def _consume_approval(self, approval: DispatchApproval) -> bool:
        pending = self._pending_approvals.get(approval.reservation_identity)
        if pending is None:
            return False
        expected, stage, provider_id, reserved_tokens = (pending["expected"], pending["stage"],
            pending["provider_id"], pending["reserved_tokens"])
        operation = self._operations.get(approval.operation_id)
        if expected != (approval.operation_id, approval.client_id, approval.request_identity,
                        approval.payload_identity, approval.accounting_identity,
                        approval.reservation_identity) or operation is None:
            return False
        try:
            self._check_active(operation, stage=stage)
            if self._pilot_budget is not None:
                self._require_evaluation_eligibility(workspace_id=operation.authorization.workspace_id,
                    paper_ids=operation.authorization.paper_ids, stage=stage)
        except PermissionError:
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        if (operation.attempts > operation.authorization.max_request_attempts or
                operation.reserved_tokens > operation.authorization.max_reserved_tokens or
                reserved_tokens > operation.authorization.max_reserved_tokens or
                operation.attempts_by_reservation.get(approval.reservation_identity) != reserved_tokens):
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        # This callback runs after the adapter acquired its transport lock and
        # immediately before it sends the approved bytes.
        try:
            manifest = validate_authoritative_manifest(self._repository, pending["manifest"])
            request = validate_authoritative_request(manifest, pending["request"])
            if manifest.manifest_id != pending["manifest_id"]:
                raise ValueError("authoritative manifest changed")
            registration = pending["registration"]
            permission = pending["permission"]
            _validate_authorized_scope(operation.authorization, permission, registration, manifest, request)
            payload = registration.prepare_payload(request)
            approved_payload = pending["payload"]
            if payload.payload_identity != approval.payload_identity or payload.body != approved_payload.body:
                raise ValueError("approved payload changed before dispatch")
            profile = validate_profile(registration.capability_profile)
            policy = validate_policy(registration.accounting_policy)
            verified = registration.verify_request_accounting(request, payload, pending["accounting"])
            if (accounting_identity(verified) != approval.accounting_identity or
                    verified.capacity_exceeded or profile.identity != permission.capability_profile_identity or
                    policy.identity != permission.accounting_policy_identity):
                raise ValueError("accounting or trusted profile changed before dispatch")
        except Exception:
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        # Source and payload validation is synchronous but may be expensive. Recheck
        # consent after it, immediately before accounting the local dispatch event.
        try:
            self._check_active(operation, stage=stage)
        except PermissionError:
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        quota = self._rate_limits[provider_id]
        now = self._now()
        if now >= operation.authorization.expires_at:
            operation.state = "expired"
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        if (operation.state != "authorized" or operation.cancellation_requested or
                operation.revocation_requested or operation.remote_outcome_unknown):
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        if now < self._cooldown_until[provider_id]:
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        if (
            not self._executor_claimed
            or operation.authorization.workspace_id not in self._recovered_workspaces
            or (self._pilot_budget is not None and not self._pilot_budget_ready)
        ):
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        if self._window_wait_seconds(provider_id, reserved_tokens, now) is not None:
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        windows = self._rate_limit_windows[provider_id]
        quota = self._rate_limits[provider_id]
        additional_windows = tuple(
            (window.window_seconds, window.max_requests, window.max_reserved_tokens)
            for window in windows[1:]
        )
        events = self._events[provider_id]
        from scholarlens.storage.research import ResearchAttemptContract
        now_utc = self._durable_time()
        attempt = ResearchAttemptContract(workspace_id=operation.authorization.workspace_id,
            attempt_id=approval.reservation_identity, operation_id=operation.operation_id, stage_id=stage,
            attempt_number=operation.attempts, request_identity=approval.request_identity,
            payload_identity=approval.payload_identity, accounting_identity=approval.accounting_identity,
            estimated_reserved_tokens=reserved_tokens, started_at_utc=now_utc)
        try:
            operation_version, stage_version = self._persistence.checkpoint_dispatch_start(
                manifest=manifest, request=request, payload=payload, accounting=pending["accounting"],
                attempt=attempt, provider_id=provider_id, now_utc=now_utc, current_utc=self._durable_time,
                expected_operation_version=operation.durable_state_version,
                expected_stage_version=operation.durable_stage_versions[stage],
                max_attempts=operation.authorization.max_request_attempts,
                max_reserved_tokens=operation.authorization.max_reserved_tokens,
                provider_window_seconds=quota.window_seconds, provider_max_requests=quota.max_requests,
                provider_max_tokens=quota.max_reserved_tokens,
                additional_provider_windows=additional_windows,
                pilot_ownership=(None if self._pilot_budget is None else (
                    self._pilot_budget.binding.experiment_id, self._pilot_budget.budget_identity)))
        except Exception:
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        operation.durable_state_version = operation_version
        operation.durable_stage_versions[stage] = stage_version
        expired_after_commit = self._now() >= operation.authorization.expires_at
        if expired_after_commit or operation.cancellation_requested or operation.revocation_requested:
            terminal = "cancelled" if operation.cancellation_requested else "revoked" if operation.revocation_requested else "expired"
            try:
                operation.durable_state_version, operation.durable_stage_versions[stage] = self._persistence.abort_unattempted_dispatch(
                    workspace_id=operation.authorization.workspace_id, operation_id=operation.operation_id,
                    stage_id=stage, attempt_id=approval.reservation_identity,
                    expected_operation_version=operation_version, expected_stage_version=stage_version,
                    now_utc=self._durable_time(), terminal_state=terminal)
            except Exception:
                # The committed start cannot be refunded. Keep its charge and
                # block this operation; transport has not been authorized.
                operation.state = "outcome_unknown"
                operation.remote_outcome_unknown = True
                operation.last_attempt_id = approval.reservation_identity
                self._durable_attempts[approval.reservation_identity] = {
                    "workspace_id": operation.authorization.workspace_id,
                    "operation_version": operation_version, "stage_version": stage_version,
                }
                events.append((now, reserved_tokens, approval.reservation_identity))
                if self._pilot_budget is not None:
                    self._pilot_budget_ready = False
                    self._recovered_workspaces.clear()
                self._pending_approvals.pop(approval.reservation_identity, None)
                return False
            operation.attempts -= 1
            operation.reserved_tokens -= reserved_tokens
            operation.attempts_by_reservation.pop(approval.reservation_identity, None)
            operation.state = terminal
            self._pending_approvals.pop(approval.reservation_identity, None)
            return False
        if self._pilot_budget is not None:
            try:
                self._pilot_budget.reserve_charge(
                    attempt_identity=approval.reservation_identity,
                    workspace_id=operation.authorization.workspace_id,
                    operation_id=operation.operation_id,
                    stage_id=stage,
                    reserved_tokens=reserved_tokens,
                    now_utc=now_utc,
                )
            except Exception as exc:
                try:
                    operation.durable_state_version, operation.durable_stage_versions[stage] = self._persistence.abort_unattempted_dispatch(
                        workspace_id=operation.authorization.workspace_id, operation_id=operation.operation_id,
                        stage_id=stage, attempt_id=approval.reservation_identity,
                        expected_operation_version=operation_version, expected_stage_version=stage_version,
                        now_utc=self._durable_time(), terminal_state="authorized")
                except Exception:
                    operation.state = "outcome_unknown"
                    operation.remote_outcome_unknown = True
                    operation.last_attempt_id = approval.reservation_identity
                    self._durable_attempts[approval.reservation_identity] = {
                        "workspace_id": operation.authorization.workspace_id,
                        "operation_version": operation_version, "stage_version": stage_version,
                    }
                    events.append((now, reserved_tokens, approval.reservation_identity))
                    self._pilot_budget_ready = False
                    self._recovered_workspaces.clear()
                    self._pending_approvals.pop(approval.reservation_identity, None)
                    return False
                self._pending_approvals.pop(approval.reservation_identity, None)
                if isinstance(exc, (PilotBudgetExhaustedError, PilotBudgetConflictError)):
                    raise
                return False
        operation.last_attempt_id = approval.reservation_identity
        self._durable_attempts[approval.reservation_identity] = {
            "workspace_id": operation.authorization.workspace_id, "operation_version": operation_version,
            "stage_version": stage_version,
        }
        events.append((now, reserved_tokens, approval.reservation_identity))
        operation.state = "in_flight"
        self._pending_approvals.pop(approval.reservation_identity, None)
        return True

    async def dispatch(self, *, operation_id: str, stage: str, manifest: PreparedEvidenceManifest,
                       request: PreparedInferenceRequest | None = None) -> ResearchInferenceResponse:
        if not self.dispatch_enabled:
            raise PermissionError("production research dispatch is disabled pending durable checkpoints")
        waiting_operation = self._operations.get(operation_id)
        if self._pilot_budget is not None and waiting_operation is not None:
            self._require_evaluation_eligibility(workspace_id=waiting_operation.authorization.workspace_id,
                paper_ids=waiting_operation.authorization.paper_ids, stage=stage)
        if waiting_operation is not None:
            self._ensure_executor(waiting_operation.authorization.workspace_id)
        self._active_dispatches += 1
        try:
            await self._lock.acquire()
        except asyncio.CancelledError:
            self._record_task_cancellation(waiting_operation)
            self._active_dispatches -= 1
            raise
        try:  # shared across all registered generation and verification clients
            operation = self._operations.get(operation_id)
            if operation is None:
                raise PermissionError("unknown operation")
            self._require_pilot_budget_ready(operation.authorization.workspace_id)
            operation = self._operations.get(operation_id)
            if operation is None:
                raise PermissionError("unknown operation")
            self._check_active(operation, stage=stage)
            if self._pilot_budget is not None:
                self._require_evaluation_eligibility(workspace_id=operation.authorization.workspace_id,
                    paper_ids=operation.authorization.paper_ids, stage=stage)
            if stage in operation.completed_responses:
                if operation.reserved_tokens > operation.authorization.max_reserved_tokens:
                    raise QuotaError("operation_token_budget_exceeded")
                return operation.completed_responses[stage]
            authorization = operation.authorization
            permission = next((item for item in authorization.stages if item.stage == stage), None)
            if permission is None:
                raise PermissionError("workflow stage is not authorized")
            registration = self._registrations.get(permission.model_configuration_identity)
            if registration is None:
                raise PermissionError("authorized model configuration is not registered for recovery")
            windows = self._rate_limit_windows[permission.provider_id]
            prepared = self._prepare_authorized_stage(operation, permission, registration, manifest, request)
            baseline_identity = (prepared[1].request_identity, prepared[3].payload_identity,
                                 accounting_identity(prepared[4]))
            if any(prepared[4].total_token_reservation > window.max_reserved_tokens or window.max_requests < 1
                   for window in windows):
                raise QuotaError("request_exceeds_provider_token_window")
            wait_started = self._now()
            accumulated_wait = 0.0
            while True:
                self._require_pilot_budget_ready(operation.authorization.workspace_id)
                self._check_active(operation, stage=stage)
                self._check_budgets(operation, authorization, prepared[4])
                if self._pilot_budget is not None:
                    self._pilot_budget.check_available(
                        operation.authorization.workspace_id,
                        prepared[4].total_token_reservation,
                    )
                now = self._now()
                elapsed_wait = max(0.0, now - wait_started, accumulated_wait)
                remaining_wait_budget = (
                    None if self._max_quota_wait_seconds is None
                    else max(0.0, self._max_quota_wait_seconds - elapsed_wait)
                )
                cooldown_wait = max(0.0, self._cooldown_until[permission.provider_id] - now)
                if cooldown_wait:
                    if remaining_wait_budget is not None and cooldown_wait > remaining_wait_budget:
                        raise QuotaError("provider_cooldown_wait_exceeds_limit")
                    accumulated_wait += cooldown_wait
                    try:
                        await self._sleep(cooldown_wait)
                    except asyncio.CancelledError:
                        self._record_task_cancellation(operation)
                        raise
                    continue
                wait = self._window_wait_seconds(permission.provider_id, prepared[4].total_token_reservation, now)
                if wait is None:
                    break
                if remaining_wait_budget is not None and wait > remaining_wait_budget:
                    raise QuotaError("provider_quota_wait_exceeds_limit")
                accumulated_wait += wait
                try:
                    await self._sleep(wait)
                except asyncio.CancelledError:
                    self._record_task_cancellation(operation)
                    raise
            # Source, request, provider bytes and accounting may have changed during quota waiting.
            self._require_pilot_budget_ready(operation.authorization.workspace_id)
            self._check_active(operation, stage=stage)
            prepared = self._prepare_authorized_stage(operation, permission, registration, manifest, request)
            payload, accounting = prepared[3], prepared[4]
            if (prepared[1].request_identity, payload.payload_identity, accounting_identity(accounting)) != baseline_identity:
                raise PermissionError("prepared stage inputs changed during quota wait")
            if accounting.capacity_exceeded:
                raise CapacityError(accounting.capacity_exceeded)
            if any(accounting.total_token_reservation > window.max_reserved_tokens or window.max_requests < 1
                   for window in windows):
                raise QuotaError("request_exceeds_provider_token_window")
            self._check_budgets(operation, authorization, accounting)
            if self._pilot_budget is not None:
                self._pilot_budget.check_available(
                    operation.authorization.workspace_id,
                    accounting.total_token_reservation,
                )
            # Re-evaluate the provider window after the asynchronous delay and fresh payload preparation.
            now = self._now()
            if self._window_wait_seconds(permission.provider_id, accounting.total_token_reservation, now) is not None:
                raise QuotaError("provider_quota_changed_during_preflight")
            reservation_id = secrets.token_hex(16)
            operation.attempts += 1
            operation.reserved_tokens += accounting.total_token_reservation
            operation.attempts_by_reservation[reservation_id] = accounting.total_token_reservation
            digest = accounting_identity(accounting)
            approval = DispatchApproval(self._scheduler_id, registration.configuration_identity, operation_id,
                prepared[1].request_identity, payload.payload_identity, digest, reservation_id,
                self._consume_approval, _seal=self._approval_seal)
            self._pending_approvals[reservation_id] = {
                "expected": (operation_id, registration.configuration_identity, prepared[1].request_identity,
                    payload.payload_identity, digest, reservation_id),
                "stage": stage, "provider_id": permission.provider_id,
                "reserved_tokens": accounting.total_token_reservation,
                "manifest": manifest, "manifest_id": manifest.manifest_id,
                "request": prepared[1], "payload": payload, "accounting": accounting,
                "registration": registration, "permission": permission,
            }
            try:
                response = await registration.dispatch(prepared[1], payload, accounting, approval)
                if not approval._used:
                    raise PermissionError("transport did not consume scheduler dispatch approval")
                if response.request_identity != prepared[1].request_identity:
                    raise PermissionError("provider response request identity mismatch")
                self._record_attempt(operation, reservation_id, stage, accounting, "succeeded", response=response)
                operation.completed_responses[stage] = response
            except asyncio.CancelledError:
                self._cleanup_failed_dispatch(operation, permission.provider_id, accounting, approval,
                    reservation_id, stage=stage, cancelled=True)
                raise
            except BaseException as exc:
                self._cleanup_failed_dispatch(operation, permission.provider_id, accounting, approval,
                    reservation_id, stage=stage, error=exc, cancelled=False)
                raise
            if operation.cancellation_requested:
                operation.state = "cancelled"
            elif operation.revocation_requested:
                operation.state = "revoked"
            elif self._now() >= authorization.expires_at:
                operation.state = "expired"
            else:
                operation.state = "authorized"
            return response
        finally:
            self._lock.release()
            self._active_dispatches -= 1

    def _record_task_cancellation(self, operation: _Operation | None) -> None:
        if operation is None:
            return
        if operation.cancellation_requested:
            return
        operation.durable_state_version = self._persistence.request_operation_stop(
            operation.authorization.workspace_id, operation.operation_id, kind="cancel",
            expected_state_version=operation.durable_state_version, now_utc=self._durable_time())
        operation.cancellation_requested = True
        if operation.state == "authorized":
            operation.state = "cancelled"
        elif operation.state in {"in_flight", "revocation_requested"}:
            operation.state = "cancel_requested"

    async def dispatch_dependent_stage(self, *, operation_id: str, stage: str,
                                      manifest: PreparedEvidenceManifest) -> ResearchInferenceResponse:
        """Build dependent prompt/schema internally through the consented application builder."""
        return await self.dispatch(operation_id=operation_id, stage=stage, manifest=manifest, request=None)

    def _check_budgets(self, operation: _Operation, authorization: OperationAuthorization,
                       accounting: RequestAccounting) -> None:
        if operation.attempts >= authorization.max_request_attempts:
            raise QuotaError("operation_attempt_limit_exceeded")
        if accounting.total_token_reservation > authorization.max_reserved_tokens - operation.reserved_tokens:
            raise QuotaError("operation_token_budget_exceeded")

    def _record_attempt(self, operation: _Operation, reservation_id: str, stage: str,
                        accounting: RequestAccounting, outcome: str, *, response=None, error=None) -> None:
        usage = response.usage if response is not None else getattr(error, "usage", None)
        transport = response.transport if response is not None else getattr(error, "transport", None)
        reliable = False
        actual_tokens = None
        checked_usage = None
        if usage is not None:
            try:
                if not isinstance(usage, dict):
                    usage = (usage.model_dump(mode="python") if hasattr(usage, "model_dump") else {
                        "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens})
                checked = InferenceUsage.model_validate(usage)
                checked_usage = checked
                if all(value is not None for value in
                       (checked.prompt_tokens, checked.completion_tokens, checked.total_tokens)):
                    actual_tokens = checked.total_tokens
                    reliable = True
            except (AttributeError, TypeError, ValueError):
                # Do not credit malformed provider metrics; retain the reservation.
                reliable = False
        category = getattr(error, "category", None)
        attempt = ResearchAttempt(attempt_identity=reservation_id, operation_id=operation.operation_id,
            stage=stage, outcome=outcome, estimated_reserved_tokens=accounting.total_token_reservation,
            provider_reported_tokens=actual_tokens, provider_usage=checked_usage, usage_reliable=reliable,
            failure_category=category, transport=transport)
        durable = self._durable_attempts.get(reservation_id)
        if durable is None:
            raise RuntimeError("attempt completion has no durable start checkpoint")
        from scholarlens.storage.research import ResearchAttemptOutcome
        now_utc = self._durable_time()
        next_state = ("cancelled" if operation.cancellation_requested else "revoked" if operation.revocation_requested
                      else "expired" if self._now() >= operation.authorization.expires_at
                      else "outcome_unknown" if outcome == "outcome_unknown" else "authorized")
        durable_outcome = ResearchAttemptOutcome(workspace_id=durable["workspace_id"], attempt_id=reservation_id,
            outcome=outcome, provider_usage=checked_usage, transport=transport,
            failure_category=category, completed_at_utc=now_utc)
        cooldown = getattr(error, "cooldown_seconds", None)
        provider_id = getattr(transport, "provider_id", None)
        cooldown_until_utc = None
        if outcome == "rate_limited" and provider_id in self._cooldown_until and isinstance(cooldown, (int, float)) and not isinstance(cooldown, bool) and math.isfinite(cooldown) and cooldown >= 0:
            cooldown_mono = max(self._cooldown_until[provider_id], self._now() + cooldown)
            cooldown_until_utc = now_utc + timedelta(seconds=max(0.0, cooldown_mono - self._now()))
        try:
            (operation.durable_state_version, operation.durable_stage_versions[stage],
             operation.reserved_tokens) = self._persistence.checkpoint_dispatch_completion(
                outcome=durable_outcome, response=response, operation_id=operation.operation_id, stage_id=stage,
                expected_operation_version=operation.durable_state_version, expected_stage_version=durable["stage_version"],
                operation_state=next_state, now_utc=now_utc,
                provider_id=provider_id if cooldown_until_utc is not None else None,
                cooldown_until_utc=cooldown_until_utc)
        except Exception:
            operation.state = "outcome_unknown"
            operation.remote_outcome_unknown = True
            self._durable_attempts.pop(reservation_id, None)
            if self._pilot_budget is not None:
                self._pilot_budget_ready = False
                self._recovered_workspaces.clear()
            raise RuntimeError("durable completion checkpoint failed; response withheld and retry blocked") from None
        durable_state = self._persistence.load_operation_state(durable["workspace_id"], operation.operation_id)
        operation.state = durable_state.state
        operation.cancellation_requested = durable_state.cancellation_requested
        operation.revocation_requested = durable_state.revocation_requested
        self._durable_attempts.pop(reservation_id, None)
        operation.latest_attempt_outcome = outcome
        operation.remote_outcome_unknown = outcome == "outcome_unknown"
        operation.attempt_history.append(attempt)
        if self._pilot_budget is not None:
            try:
                self._pilot_budget.record_outcome(
                    attempt_identity=reservation_id,
                    outcome=outcome,
                    usage=checked_usage,
                    usage_status="provider_reported" if reliable and checked_usage is not None else "unavailable",
                    now_utc=now_utc,
                )
            except BaseException:
                self._pilot_budget_ready = False
                self._recovered_workspaces.clear()
                raise
        if cooldown_until_utc is not None and provider_id in self._cooldown_until:
            self._cooldown_until[provider_id] = max(self._cooldown_until[provider_id],
                self._now() + (cooldown_until_utc - self._durable_time()).total_seconds())

    def _prepare_authorized_stage(self, operation: _Operation, permission: "StagePermission", registration,
                                  manifest, request):
        manifest = validate_authoritative_manifest(self._repository, manifest)
        if permission.request_builder_identity is None:
            if request is None:
                raise PermissionError("initial authorized request must be supplied exactly")
            request = validate_authoritative_request(manifest, request)
        else:
            if request is not None:
                raise PermissionError("dependent-stage prompts and schemas are built by the application")
            builder = self._stage_builders[permission.request_builder_identity]
            _validate_manifest_scope_for_authorization(operation.authorization, manifest)
            view = _authorized_stage_view(operation.authorization, manifest)
            inputs = StageRequestInputs.model_validate(
                builder.build_request(operation.operation_id, view).model_dump(mode="python"))
            if not set(inputs.selected_aliases).issubset({item.alias for item in view.aliases}):
                raise PermissionError("dependent request selects an unauthorized evidence alias")
            request = serialize_manifest_request(manifest, selected_aliases=inputs.selected_aliases,
                prompt=inputs.prompt, settings=registration.inference_settings,
                response_schema=inputs.response_schema)
            request = validate_authoritative_request(manifest, request)
        _validate_authorized_scope(operation.authorization, permission, registration, manifest, request)
        if permission.initial_request_identity is not None and (
                request.request_identity != permission.initial_request_identity):
            raise PermissionError("initial request identity was not included in operation consent")
        profile = validate_profile(registration.capability_profile)
        policy = validate_policy(registration.accounting_policy)
        payload = registration.prepare_payload(request)
        if permission.initial_payload_identity is not None and payload.payload_identity != permission.initial_payload_identity:
            raise PermissionError("initial payload identity was not included in operation consent")
        accounting = registration.verify_request_accounting(request, payload,
            account_request(request, payload, profile, policy))
        if accounting.capacity_exceeded:
            raise CapacityError(accounting.capacity_exceeded)
        if (accounting.request_identity != request.request_identity or
                accounting.payload_identity != payload.payload_identity):
            raise PermissionError("accounting does not bind the prepared request and payload")
        return manifest, request, registration, payload, accounting

    def _cleanup_failed_dispatch(self, operation: _Operation, provider_id: str, accounting,
                                 approval: DispatchApproval, reservation_id: str, *, stage: str,
                                 cancelled: bool, error: BaseException | None = None) -> None:
        self._pending_approvals.pop(reservation_id, None)
        if not approval._used and reservation_id in self._durable_attempts:
            operation.state = "outcome_unknown"
            operation.remote_outcome_unknown = True
            return
        if approval._used and reservation_id not in self._durable_attempts:
            return
        if approval._used:
            if cancelled:
                self._record_task_cancellation(operation)
            outcome = getattr(error, "outcome", None)
            if cancelled or outcome not in {"provider_rejected", "rate_limited", "response_unusable"}:
                outcome = "outcome_unknown"
            else:
                outcome = outcome or "provider_rejected"
            self._record_attempt(operation, reservation_id, stage, accounting, outcome, error=error)
            if operation.cancellation_requested:
                operation.state = "cancelled"
            elif operation.revocation_requested:
                operation.state = "revoked"
            elif self._now() >= operation.authorization.expires_at:
                operation.state = "expired"
            elif outcome == "outcome_unknown":
                operation.state = "outcome_unknown"
            else:
                operation.state = "authorized"
            return
        operation.attempts -= 1
        operation.reserved_tokens -= accounting.total_token_reservation
        operation.attempts_by_reservation.pop(reservation_id, None)
        if cancelled:
            self._record_task_cancellation(operation)
        if operation.cancellation_requested:
            operation.state = "cancelled"
        elif operation.revocation_requested:
            operation.state = "revoked"
        elif self._now() >= operation.authorization.expires_at:
            operation.state = "expired"
        else:
            operation.state = "authorized"


class CapacityError(ValueError):
    def __init__(self, reasons: tuple[str, ...]):
        self.reasons = reasons
        super().__init__("request capacity exceeded: " + ",".join(reasons))


def account_request(request: PreparedInferenceRequest, payload: PreparedOutboundPayload,
                    profile: ModelCapabilityProfile, policy: AccountingPolicy) -> RequestAccounting:
    return account_payload(request_identity=request.request_identity, payload=payload, profile=profile, policy=policy)


def validate_authoritative_manifest(repository, manifest: PreparedEvidenceManifest) -> PreparedEvidenceManifest:
    """Reconstruct from selected candidates and persisted snapshots/assets at the dispatch trust boundary."""
    manifest = validate_prepared_manifest(manifest)
    bindings = {item.candidate.evidence_id: item.candidate for item in manifest.candidate_bindings}
    candidates = tuple(bindings[evidence_id] for evidence_id in manifest.candidate_priority)
    resolved = resolve_candidates(repository, manifest.scope, candidates)
    assembly = assemble_representations(repository, resolved, manifest.assembly_requirements)
    reconstructed = prepare_manifest(repository, manifest.scope, resolved, assembly,
        manifest.assembly_requirements, manifest.capacity_limits)
    if reconstructed.manifest_id != manifest.manifest_id:
        raise ValueError("manifest differs from authoritative repository-backed preparation")
    return reconstructed


def validate_authoritative_request(manifest: PreparedEvidenceManifest,
                                   request: PreparedInferenceRequest) -> PreparedInferenceRequest:
    request = PreparedInferenceRequest.model_validate(request.model_dump(mode="python"))
    prompt_parts = [part for message in request.messages for part in message.content if part.kind == "prompt_text"]
    if len(prompt_parts) != 1:
        raise ValueError("prepared request must contain exactly one prompt")
    schema = None if request.response_schema_json is None else json.loads(request.response_schema_json)
    expected = serialize_manifest_request(manifest, selected_aliases=request.selected_aliases,
        prompt=prompt_parts[0].text, settings=request.settings, response_schema=schema)
    if expected.model_dump(mode="python") != request.model_dump(mode="python"):
        raise ValueError("prepared request differs from authoritative manifest serialization")
    return expected


def _validate_authorized_scope(authorization: OperationAuthorization, permission: StagePermission,
                               registration: ResearchClientRegistration, manifest: PreparedEvidenceManifest,
                               request: PreparedInferenceRequest) -> None:
    if (manifest.scope.workspace_id, manifest.scope.paper_ids) != (authorization.workspace_id, authorization.paper_ids):
        raise PermissionError("request scope is outside operation authorization")
    if permission not in authorization.stages:
        raise PermissionError("workflow stage is not authorized")
    if (registration.provider_id, registration.model_id, registration.configuration_identity) != (
            permission.provider_id, request.settings.model_id, permission.model_configuration_identity):
        raise PermissionError("provider or model configuration is not authorized")
    alias_ids = {item.alias: item.evidence_id for item in manifest.aliases}
    selected_ids = {alias_ids[alias] for alias in request.selected_aliases}
    if not selected_ids.issubset(set(authorization.permitted_evidence_ids)):
        raise PermissionError("request includes evidence outside operation authorization")
    permitted_reps = set(authorization.permitted_representations)
    actual_reps: set[str] = set()
    modality_for = {EvidenceText: "text", EvidenceTable: "table_cells", EvidenceImage: "image"}
    for message in request.messages:
        for part in message.content:
            for cls, modality in modality_for.items():
                if isinstance(part, cls):
                    evidence_id = alias_ids[part.alias]
                    record = next(rep for rep in manifest.representations
                                  if rep.evidence_id == evidence_id and rep.modality == modality)
                    actual_reps.add(representation_permission(evidence_id, modality, record.content_sha256))
    if not actual_reps.issubset(permitted_reps):
        raise PermissionError("request includes representations outside operation authorization")
    actual_links = {f"{alias_ids[part.caption_alias]}:{alias_ids[part.target_alias]}"
                    for message in request.messages for part in message.content if isinstance(part, CaptionContext)}
    if not actual_links.issubset(set(authorization.permitted_caption_relationships)):
        raise PermissionError("request includes caption relationships outside operation authorization")


def _validate_manifest_scope_for_authorization(authorization: OperationAuthorization,
                                               manifest: PreparedEvidenceManifest) -> None:
    if (manifest.scope.workspace_id != authorization.workspace_id or
            manifest.scope.paper_ids != authorization.paper_ids):
        raise PermissionError("request scope is outside operation authorization")


def _authorized_stage_view(authorization: OperationAuthorization,
                           manifest: PreparedEvidenceManifest) -> AuthorizedStageEvidence:
    permitted = set(authorization.permitted_evidence_ids)
    alias_ids = {item.alias: item.evidence_id for item in manifest.aliases}
    permitted_reps = set(authorization.permitted_representations)
    selected = set()
    reps = []
    for rep in manifest.representations:
        key = representation_permission(rep.evidence_id, rep.modality, rep.content_sha256)
        if rep.evidence_id in permitted and key in permitted_reps:
            selected.add(rep.evidence_id)
            reps.append(rep)
    if not selected:
        raise PermissionError("authorization contains no available canonical representations")
    allowed_links = set(authorization.permitted_caption_relationships)
    links = tuple(link for link in manifest.caption_links
        if link.source_evidence_id in selected and link.target_evidence_id in selected and
        f"{link.source_evidence_id}:{link.target_evidence_id}" in allowed_links)
    provenance = []
    for source in manifest.sources:
        evidence = source.evidence
        if evidence.evidence_id in selected:
            provenance.append(AuthorizedSourceProvenance(
                evidence_id=evidence.evidence_id,
                workspace_id=source.workspace_id,
                paper_id=evidence.ownership.paper_id,
                document_id=evidence.ownership.document_id,
                snapshot_id=source.binding.snapshot_id,
                pdf_sha256=evidence.pdf_sha256,
                extraction_revision=evidence.extraction_revision,
                pipeline_version=evidence.pipeline_version,
                schema_version=evidence.schema_version,
                modality=evidence.modality,
                page_number=evidence.page_number,
            ))
    return AuthorizedStageEvidence(
        manifest_id=manifest.manifest_id,
        scope=manifest.scope,
        provenance=tuple(provenance),
        representations=tuple(reps),
        aliases=tuple(alias for alias in manifest.aliases if alias.evidence_id in selected),
        caption_links=links,
    )
