"""Phase 6C.5c.2 Task 2A.1 explicit evaluation provider and multi-workspace composition.

This module composes the evaluation-specific Qwen provider registration, shared
scheduler, and group-workspace ``ScholarLensRuntimeBoundary`` instances over
existing frozen benchmark routing and preparation contracts. Live dispatch
remains disabled; Task 2A.2 adds durable cumulative budget enforcement.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import httpx

from scholarlens.adapters.groq import GroqClient, GroqConfig, groq_research_registration
from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile, validate_policy, validate_profile
from scholarlens.core.analysis_workflow import StructuredAnalysisWorkflow
from scholarlens.core.grounded_qa import GroundedQAWorkflow
from scholarlens.core.grounded_synthesis import GroundedSynthesisWorkflow
from scholarlens.core.evaluation_inference import PilotBudgetBinding, PilotBudgetConfig, PilotBudgetSnapshot
from scholarlens.core.inference import InferenceSettings
from scholarlens.core.relationship_workflow import RelationshipVerificationWorkflow
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits
from scholarlens.core.research_retrieval import ResearchIndexBinding, ResearchSearchBoundary
from scholarlens.core.research_scheduler import (
    ConsentProvider,
    PilotBudgetEnforcer,
    ProviderRateLimit,
    ResearchClientRegistration,
    ResearchInferenceScheduler,
)
from scholarlens.core.retrieval import EVIDENCE_REPRESENTATION_TEXT_ONLY_V1
from scholarlens.core.verification_workflow import ClaimVerificationWorkflow
from scholarlens.core.verified_analysis import VerifiedAnalysisWorkflow
from scholarlens.core.verified_qa import VerifiedQAWorkflow
from scholarlens.core.verified_synthesis import VerifiedSynthesisWorkflow
from scholarlens.embedding.planning import LEGACY_MULTIMODAL_POLICY_VERSION
from scholarlens.phase6c5_preparation import PAPER_GROUP, PreparationRoutingError, route_case
from scholarlens.phase6c5_runner import (
    DurableExecutionHandle,
    ExecutionOutcome,
    ExperimentConfiguration,
    FrozenBenchmark,
    Prerequisite,
    TaskProjection,
)
from scholarlens.phase6c5_runtime import RuntimeLimits, ScholarLensRuntimeBoundary
from scholarlens.storage.evaluation_inference import EvaluationInferenceStore
from scholarlens.storage.repository import LocalRepository
from scholarlens.storage.research import ResearchPersistence

EVALUATION_MODEL_ID = "qwen/qwen3.8-27b"
EVALUATION_PROVIDER_ID = "groq"
EVALUATION_TEMPERATURE = 0.2
EVALUATION_MAX_COMPLETION_TOKENS = 4096
EVALUATION_TOP_K_PER_PAPER = 5
EVALUATION_MULTIMODAL_POLICY = LEGACY_MULTIMODAL_POLICY_VERSION  # "canonical-v1"
EVALUATION_TEXT_ONLY_POLICY = EVIDENCE_REPRESENTATION_TEXT_ONLY_V1  # "canonical-text-only-v1"
MAX_PAPERS_PER_WORKSPACE = 5

APPROVED_PILOT_CASE_ORDER = ("TXT-01", "UNA-03", "TBL-03", "FIG-04", "ANA-01", "XQA-01", "SYN-03")

QWEN_DOCUMENTED_CONTEXT_WINDOW = 131_072
QWEN_DOCUMENTED_MAX_COMPLETION_TOKENS = 16_384
QWEN_DOCUMENTED_MAX_FILE_BYTES = 20 * 1024 * 1024
QWEN_MODEL_CLASSIFICATION = "Preview"
QWEN_SUPPORTED_REASONING_EFFORTS = frozenset({"none", "default", "low", "medium", "high"})
SUPPORTED_STRUCTURED_OUTPUT_MODES = frozenset({"schema_aware", "strict", "compatibility"})

_SYNTHETIC_KEY_PLACEHOLDER = "synthetic-offline-only-key"


def _has_synthetic_marker(value: str) -> bool:
    lowered = value.lower()
    return "synthetic" in lowered or "fake" in lowered


def _is_fake_http_client(http_client: httpx.AsyncClient | None) -> bool:
    if http_client is None or not isinstance(http_client, httpx.AsyncClient):
        return False
    transport = getattr(http_client, "_transport", None)
    return transport is not None and not isinstance(transport, httpx.AsyncHTTPTransport)


@dataclass(frozen=True)
class EvaluationQuotaWindowCeilings:
    """Approved local quota-window ceilings (not cumulative pilot expenditure)."""

    requests_per_minute: int = 9
    requests_per_day: int = 90
    tokens_per_minute: int = 7_200
    tokens_per_day: int = 180_000
    minute_window_seconds: float = 60.0
    day_window_seconds: float = 86_400.0

    def __post_init__(self) -> None:
        if (
            self.requests_per_minute != 9
            or self.requests_per_day != 90
            or self.tokens_per_minute != 7_200
            or self.tokens_per_day != 180_000
            or self.minute_window_seconds != 60.0
            or self.day_window_seconds != 86_400.0
        ):
            raise ValueError("evaluation quota-window ceilings must match the approved local limits")

    def minute_rate_limit(self) -> ProviderRateLimit:
        return ProviderRateLimit(
            window_seconds=self.minute_window_seconds,
            max_requests=self.requests_per_minute,
            max_reserved_tokens=self.tokens_per_minute,
        )

    def daily_rate_limit(self) -> ProviderRateLimit:
        return ProviderRateLimit(
            window_seconds=self.day_window_seconds,
            max_requests=self.requests_per_day,
            max_reserved_tokens=self.tokens_per_day,
        )

    def rate_limits(self) -> tuple[ProviderRateLimit, ProviderRateLimit]:
        return (self.minute_rate_limit(), self.daily_rate_limit())


APPROVED_LOCAL_QUOTA_CEILINGS = EvaluationQuotaWindowCeilings()


def make_synthetic_pilot_budget(
    *,
    max_requests: int,
    max_reserved_tokens: int,
    label: str = "synthetic-offline-pilot-budget-v1",
) -> PilotBudgetConfig:
    """Build an explicit synthetic cumulative budget fixture for offline tests."""
    return PilotBudgetConfig(
        max_requests=max_requests,
        max_reserved_tokens=max_reserved_tokens,
        synthetic=True,
        label=label,
    )


@dataclass(frozen=True, kw_only=True)
class EvaluationProviderConfiguration:
    """Explicit validated provider configuration for Phase 6C.5c.2 evaluation."""

    reasoning_effort: str
    structured_output_mode: Literal["schema_aware", "strict", "compatibility"]
    capability_profile: ModelCapabilityProfile
    accounting_policy: AccountingPolicy
    model_id: str = EVALUATION_MODEL_ID
    generation_model_id: str = EVALUATION_MODEL_ID
    verification_model_id: str = EVALUATION_MODEL_ID
    temperature: float = EVALUATION_TEMPERATURE
    max_completion_tokens: int = EVALUATION_MAX_COMPLETION_TOKENS
    top_k_per_paper: int = EVALUATION_TOP_K_PER_PAPER
    sequential: bool = True
    automatic_retries: bool = False
    provider_fallback: bool = False
    max_retries: int = 0
    synthetic: bool = True
    allow_live_dispatch: bool = False
    quota_ceilings: EvaluationQuotaWindowCeilings = APPROVED_LOCAL_QUOTA_CEILINGS

    def __post_init__(self) -> None:
        if (
            self.model_id != EVALUATION_MODEL_ID
            or self.generation_model_id != EVALUATION_MODEL_ID
            or self.verification_model_id != EVALUATION_MODEL_ID
        ):
            raise ValueError("evaluation requires qwen/qwen3.8-27b for both generation and verification")
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or float(self.temperature) != EVALUATION_TEMPERATURE
        ):
            raise ValueError("evaluation temperature must be 0.2")
        if (
            isinstance(self.max_completion_tokens, bool)
            or not isinstance(self.max_completion_tokens, int)
            or self.max_completion_tokens != EVALUATION_MAX_COMPLETION_TOKENS
        ):
            raise ValueError("evaluation max_completion_tokens must be 4096")
        if (
            isinstance(self.top_k_per_paper, bool)
            or not isinstance(self.top_k_per_paper, int)
            or self.top_k_per_paper != EVALUATION_TOP_K_PER_PAPER
        ):
            raise ValueError("evaluation top_k_per_paper must be 5")
        if not self.sequential:
            raise ValueError("evaluation requires sequential provider execution")
        if self.automatic_retries or self.provider_fallback:
            raise ValueError("evaluation disables automatic transport retries and model/provider fallback")
        if isinstance(self.max_retries, bool) or self.max_retries != 0:
            raise ValueError("evaluation requires zero automatic transport retries")
        if not isinstance(self.reasoning_effort, str) or self.reasoning_effort not in QWEN_SUPPORTED_REASONING_EFFORTS:
            raise ValueError("reasoning_effort must be an explicit supported Qwen value")
        if self.structured_output_mode not in SUPPORTED_STRUCTURED_OUTPUT_MODES:
            raise ValueError("structured_output_mode must be schema_aware, strict, or compatibility")
        if not isinstance(self.capability_profile, ModelCapabilityProfile):
            raise ValueError("explicit validated ModelCapabilityProfile is required")
        if not isinstance(self.accounting_policy, AccountingPolicy):
            raise ValueError("explicit validated AccountingPolicy is required")
        profile = validate_profile(self.capability_profile)
        policy = validate_policy(self.accounting_policy)
        if profile.model_id != EVALUATION_MODEL_ID:
            raise ValueError("capability profile model_id must match qwen/qwen3.8-27b")
        if not 1 <= profile.context_tokens <= QWEN_DOCUMENTED_CONTEXT_WINDOW:
            raise ValueError("capability profile context_tokens exceeds documented Qwen window")
        if not EVALUATION_MAX_COMPLETION_TOKENS <= profile.max_completion_tokens <= QWEN_DOCUMENTED_MAX_COMPLETION_TOKENS:
            raise ValueError("capability profile max_completion_tokens is incompatible with 4096..16384 bounds")
        if not profile.supports_images or profile.max_images < 1:
            raise ValueError("evaluation capability profile must support multimodal image inputs")
        if not 1 <= profile.max_image_bytes <= QWEN_DOCUMENTED_MAX_FILE_BYTES:
            raise ValueError("capability profile max_image_bytes must be within documented 20 MB bound")
        if not 1 <= profile.max_payload_bytes <= QWEN_DOCUMENTED_MAX_FILE_BYTES:
            raise ValueError("capability profile max_payload_bytes must be within documented 20 MB bound")
        if profile.max_encoded_image_bytes < 1:
            raise ValueError("capability profile max_encoded_image_bytes must be positive")
        if policy.visual_tokens_per_image < 1:
            raise ValueError("accounting policy visual_tokens_per_image must be positive for multimodal inputs")
        if not isinstance(self.synthetic, bool) or not isinstance(self.allow_live_dispatch, bool):
            raise ValueError("synthetic and allow_live_dispatch must be booleans")
        if self.allow_live_dispatch:
            raise PermissionError("live dispatch cannot be enabled in Task 2A.1")
        if not self.synthetic and any(
            _has_synthetic_marker(item)
            for item in (profile.profile_id, profile.version, policy.policy_id, policy.version)
        ):
            raise ValueError("synthetic profile or accounting policy cannot be marked non-synthetic")
        if not isinstance(self.quota_ceilings, EvaluationQuotaWindowCeilings):
            raise ValueError("quota_ceilings must be an EvaluationQuotaWindowCeilings instance")

    def to_groq_config(self, *, api_key: str) -> GroqConfig:
        """Build an explicit GroqConfig without consulting environment defaults."""
        return GroqConfig(
            api_key=api_key,
            model=self.model_id,
            temperature=self.temperature,
            max_completion_tokens=self.max_completion_tokens,
            reasoning_effort=self.reasoning_effort,
            structured_output_mode=self.structured_output_mode,
            max_retries=0,
            max_retry_delay_seconds=0.0,
            max_total_retry_delay_seconds=0.0,
        )

    def to_inference_settings(self) -> InferenceSettings:
        return InferenceSettings(
            model_id=self.model_id,
            temperature=self.temperature,
            max_completion_tokens=self.max_completion_tokens,
            reasoning_effort=self.reasoning_effort,
            structured_output_mode=self.structured_output_mode,
        )

    def to_experiment_configuration(
        self,
        *,
        benchmark: FrozenBenchmark | None = None,
        multimodal_index_config_id: str | None = None,
        text_only_index_config_id: str | None = None,
        embedding_model_runtime_identity: str | None = None,
        source_snapshot_identities: tuple[tuple[str, str | None], ...] = (),
        index_identities: tuple[tuple[str, str | None], ...] = (),
        limits: CapacityLimits | None = None,
    ) -> ExperimentConfiguration:
        capacity = limits or CapacityLimits(max_evidence_objects=32, max_representations=64, max_content_bytes=2_000_000)
        kwargs: dict[str, Any] = {}
        if benchmark is not None:
            kwargs["benchmark_version"] = benchmark.version
            kwargs["artifact_fingerprints"] = tuple(sorted(benchmark.fingerprints.items()))
        return ExperimentConfiguration(
            **kwargs,
            generation_model_identity=self.generation_model_id,
            verification_model_identity=self.verification_model_id,
            same_generation_and_verification_model=True,
            generation_temperature=self.temperature,
            per_workflow_output_limits=(
                ("qa", self.max_completion_tokens),
                ("structured_analysis", self.max_completion_tokens),
                ("research_synthesis", self.max_completion_tokens),
            ),
            embedding_model_runtime_identity=embedding_model_runtime_identity,
            text_only_representation_policy=EVALUATION_TEXT_ONLY_POLICY,
            multimodal_representation_policy=EVALUATION_MULTIMODAL_POLICY,
            derived_index_configuration_identities=(
                ("B", text_only_index_config_id),
                ("C/D", multimodal_index_config_id),
            ),
            source_snapshot_identities=source_snapshot_identities,
            index_identities=index_identities,
            top_k_per_paper=self.top_k_per_paper,
            evidence_capacity_settings=(
                ("max_evidence_objects", capacity.max_evidence_objects),
                ("max_representations", capacity.max_representations),
                ("max_content_bytes", capacity.max_content_bytes),
            ),
            provider_capability_profile_identity=self.capability_profile.identity,
            accounting_profile_identity=self.accounting_policy.identity,
            sequential=True,
            automatic_retries=False,
            provider_fallback=False,
            transport_profile="synthetic" if self.synthetic else "injected",
        )


def make_synthetic_qwen_configuration(
    *,
    reasoning_effort: str = "none",
    structured_output_mode: Literal["schema_aware", "strict", "compatibility"] = "schema_aware",
    context_tokens: int = QWEN_DOCUMENTED_CONTEXT_WINDOW,
    max_payload_bytes: int = QWEN_DOCUMENTED_MAX_FILE_BYTES,
    max_images: int = 8,
    max_image_bytes: int = 5 * 1024 * 1024,
    max_encoded_image_bytes: int = 10 * 1024 * 1024,
    text_chars_per_token: int = 4,
    schema_chars_per_token: int = 4,
    visual_tokens_per_image: int = 256,
    framing_tokens_per_message: int = 8,
) -> EvaluationProviderConfiguration:
    """Create a clearly marked synthetic Qwen configuration for offline tests only."""
    profile = ModelCapabilityProfile(
        profile_id="synthetic-qwen3.8-27b",
        version="synthetic-offline-v1",
        model_id=EVALUATION_MODEL_ID,
        supports_images=True,
        context_tokens=context_tokens,
        max_completion_tokens=EVALUATION_MAX_COMPLETION_TOKENS,
        max_payload_bytes=max_payload_bytes,
        max_images=max_images,
        max_image_bytes=max_image_bytes,
        max_encoded_image_bytes=max_encoded_image_bytes,
    )
    policy = AccountingPolicy(
        policy_id="synthetic-qwen3.8-27b-accounting",
        version="synthetic-offline-v1",
        text_chars_per_token=text_chars_per_token,
        schema_chars_per_token=schema_chars_per_token,
        visual_tokens_per_image=visual_tokens_per_image,
        framing_tokens_per_message=framing_tokens_per_message,
    )
    return EvaluationProviderConfiguration(
        reasoning_effort=reasoning_effort,
        structured_output_mode=structured_output_mode,
        capability_profile=profile,
        accounting_policy=policy,
        synthetic=True,
        allow_live_dispatch=False,
    )


def build_evaluation_registration(
    config: EvaluationProviderConfiguration,
    *,
    http_client: httpx.AsyncClient | None = None,
    api_key: str | None = None,
) -> tuple[GroqClient, ResearchClientRegistration]:
    """Build the single shared Qwen GroqClient and scheduler registration."""
    if not isinstance(config, EvaluationProviderConfiguration):
        raise ValueError("config must be a validated EvaluationProviderConfiguration")
    if config.synthetic:
        if not _is_fake_http_client(http_client):
            raise PermissionError("synthetic evaluation configuration requires an injected fake HTTP transport")
        resolved_key = _SYNTHETIC_KEY_PLACEHOLDER if api_key is None else api_key
    else:
        if api_key is None:
            raise ValueError("explicit api_key is required for non-synthetic provider configuration")
        resolved_key = api_key
    groq_config = config.to_groq_config(api_key=resolved_key)
    client = GroqClient(groq_config, client=http_client, enable_typed_research_transport=True)
    registration = groq_research_registration(
        client,
        profile=config.capability_profile,
        policy=config.accounting_policy,
    )
    return client, registration


def build_evaluation_scheduler(
    *,
    repository: LocalRepository,
    consent_provider: ConsentProvider,
    provider_config: EvaluationProviderConfiguration,
    registration: ResearchClientRegistration,
    evaluation_store: EvaluationInferenceStore | None = None,
    rate_limits: dict[str, ProviderRateLimit | Sequence[ProviderRateLimit]] | None = None,
    pilot_budget: PilotBudgetEnforcer | None = None,
    max_quota_wait_seconds: float | None = 120.0,
    dispatch_enabled: bool = False,
    http_client: httpx.AsyncClient | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = asyncio.sleep,
    utc_now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> ResearchInferenceScheduler:
    """Build one shared sequential scheduler for all workspace boundaries."""
    if not isinstance(provider_config, EvaluationProviderConfiguration):
        raise ValueError("provider_config must be a validated EvaluationProviderConfiguration")
    if registration.provider_id != EVALUATION_PROVIDER_ID or registration.model_id != EVALUATION_MODEL_ID:
        raise ValueError("evaluation scheduler only registers groq qwen/qwen3.8-27b")
    if (
        registration.capability_profile != provider_config.capability_profile
        or registration.accounting_policy != provider_config.accounting_policy
        or registration.inference_settings != provider_config.to_inference_settings()
    ):
        raise ValueError("registration differs from validated evaluation provider configuration")
    if dispatch_enabled:
        if not provider_config.synthetic or not _is_fake_http_client(http_client):
            raise PermissionError("live dispatch is disabled; dispatch_enabled requires a synthetic fake transport")
    effective_limits: dict[str, ProviderRateLimit | Sequence[ProviderRateLimit]] = (
        {EVALUATION_PROVIDER_ID: provider_config.quota_ceilings.rate_limits()}
        if rate_limits is None
        else dict(rate_limits)
    )
    if set(effective_limits) != {EVALUATION_PROVIDER_ID}:
        raise ValueError("evaluation scheduler only permits groq rate limits without provider fallback")
    return ResearchInferenceScheduler(
        repository=repository,
        consent_provider=consent_provider,
        registrations=(registration,),
        rate_limits=effective_limits,
        dispatch_enabled=dispatch_enabled,
        clock=clock,
        sleep=sleep,
        utc_now=utc_now,
        evaluation_store=evaluation_store,
        max_quota_wait_seconds=max_quota_wait_seconds,
        pilot_budget=pilot_budget,
    )


@dataclass(frozen=True)
class PaperWorkspaceBinding:
    """Exact paper-to-workspace and dual-policy index bindings."""

    paper_id: str
    workspace_id: str
    multimodal_binding: ResearchIndexBinding
    text_only_binding: ResearchIndexBinding

    def __post_init__(self) -> None:
        if self.paper_id not in PAPER_GROUP:
            raise PreparationRoutingError(f"unknown benchmark paper: {self.paper_id}")
        if not self.workspace_id:
            raise PreparationRoutingError(f"{self.paper_id}: workspace identity is required")
        for label, binding in (("multimodal", self.multimodal_binding), ("text_only", self.text_only_binding)):
            if binding.paper_id != self.paper_id:
                raise ValueError(f"{self.paper_id}: {label} binding paper_id mismatch")
            if binding.workspace_id != self.workspace_id:
                raise ValueError(f"{self.paper_id}: {label} binding workspace_id mismatch")
        if self.multimodal_binding.document_id != self.text_only_binding.document_id:
            raise ValueError(f"{self.paper_id}: multimodal and text-only document identities differ")
        if self.multimodal_binding.snapshot_id != self.text_only_binding.snapshot_id:
            raise ValueError(f"{self.paper_id}: multimodal and text-only snapshot identities differ")
        if self.multimodal_binding.pdf_sha256 != self.text_only_binding.pdf_sha256:
            raise ValueError(f"{self.paper_id}: multimodal and text-only source fingerprints differ")
        if (
            self.multimodal_binding.extraction_revision,
            self.multimodal_binding.pipeline_version,
            self.multimodal_binding.schema_version,
        ) != (
            self.text_only_binding.extraction_revision,
            self.text_only_binding.pipeline_version,
            self.text_only_binding.schema_version,
        ):
            raise ValueError(f"{self.paper_id}: multimodal and text-only snapshot metadata differ")
        if self.multimodal_binding.index_id == self.text_only_binding.index_id:
            raise ValueError(f"{self.paper_id}: multimodal and text-only index identities must be distinct")
        if self.multimodal_binding.config_id == self.text_only_binding.config_id:
            raise ValueError(f"{self.paper_id}: multimodal and text-only configuration identities must be distinct")


def select_pilot_cases(benchmark: FrozenBenchmark) -> tuple[dict[str, Any], ...]:
    """Return the seven approved pilot cases in the approved execution order."""
    by_id = {case["case_id"]: case for case in benchmark.cases}
    missing = [case_id for case_id in APPROVED_PILOT_CASE_ORDER if case_id not in by_id]
    if missing:
        raise ValueError(f"benchmark is missing approved pilot cases: {missing}")
    return tuple(by_id[case_id] for case_id in APPROVED_PILOT_CASE_ORDER)


def _validate_workspace_map(workspace_by_group: Mapping[str, str]) -> dict[str, str]:
    if (
        set(workspace_by_group) != set("ABCD")
        or any(not isinstance(value, str) or not value for value in workspace_by_group.values())
        or len(set(workspace_by_group.values())) != 4
    ):
        raise PreparationRoutingError("workspace mapping is missing or ambiguous")
    return {group: workspace_by_group[group] for group in "ABCD"}


def validate_paper_bindings(
    *,
    benchmark: FrozenBenchmark,
    workspace_by_group: Mapping[str, str],
    paper_bindings: Mapping[str, PaperWorkspaceBinding],
    text_only_search: ResearchSearchBoundary,
    multimodal_search: ResearchSearchBoundary,
    repository: LocalRepository | None = None,
    validate_persisted_indexes: bool = True,
) -> dict[str, PaperWorkspaceBinding]:
    """Validate paper bindings against routing, frozen fingerprints, policies, and storage."""
    group_map = _validate_workspace_map(workspace_by_group)
    text_policy = getattr(getattr(text_only_search, "configuration", None), "evidence_representation", None)
    multi_policy = getattr(getattr(multimodal_search, "configuration", None), "evidence_representation", None)
    if text_policy != EVALUATION_TEXT_ONLY_POLICY:
        raise ValueError(f"text-only search must enforce {EVALUATION_TEXT_ONLY_POLICY}")
    if multi_policy != EVALUATION_MULTIMODAL_POLICY:
        raise ValueError(f"multimodal search must enforce {EVALUATION_MULTIMODAL_POLICY}")
    if text_only_search.configuration_identity == multimodal_search.configuration_identity:
        raise ValueError("text-only and multimodal search configuration identities must be distinct")

    expected_sha_by_paper = {
        paper["paper_id"]: paper["expected_sha256"]
        for paper in benchmark.corpus_manifest.get("papers", ())
    }
    validated: dict[str, PaperWorkspaceBinding] = {}
    papers_per_workspace: dict[str, list[str]] = {ws: [] for ws in group_map.values()}
    seen_documents: set[tuple[str, str]] = set()
    seen_indexes: set[str] = set()

    for key_paper_id, binding in paper_bindings.items():
        if not isinstance(binding, PaperWorkspaceBinding):
            raise ValueError("paper_bindings values must be PaperWorkspaceBinding instances")
        if key_paper_id != binding.paper_id:
            raise ValueError(f"paper binding key {key_paper_id} disagrees with {binding.paper_id}")
        expected_workspace = group_map[PAPER_GROUP[binding.paper_id]]
        if binding.workspace_id != expected_workspace:
            raise PreparationRoutingError(
                f"{binding.paper_id}: workspace {binding.workspace_id} differs from routed {expected_workspace}"
            )
        expected_sha = expected_sha_by_paper.get(binding.paper_id)
        if expected_sha is None or binding.multimodal_binding.pdf_sha256 != expected_sha:
            raise ValueError(f"{binding.paper_id}: source fingerprint disagrees with frozen corpus manifest")
        if binding.text_only_binding.config_id != text_only_search.configuration_identity:
            raise ValueError(f"{binding.paper_id}: text-only index config_id differs from text-only search")
        if binding.multimodal_binding.config_id != multimodal_search.configuration_identity:
            raise ValueError(f"{binding.paper_id}: multimodal index config_id differs from multimodal search")

        doc_key = (binding.workspace_id, binding.multimodal_binding.document_id)
        if doc_key in seen_documents:
            raise ValueError(f"{binding.paper_id}: duplicate document identity in workspace")
        seen_documents.add(doc_key)

        for idx_id in (binding.multimodal_binding.index_id, binding.text_only_binding.index_id):
            if idx_id in seen_indexes:
                raise ValueError(f"{binding.paper_id}: duplicate index identity {idx_id}")
            seen_indexes.add(idx_id)

        papers_per_workspace[binding.workspace_id].append(binding.paper_id)
        if len(papers_per_workspace[binding.workspace_id]) > MAX_PAPERS_PER_WORKSPACE:
            raise ValueError(f"workspace {binding.workspace_id} exceeds the five-paper limit")

        if validate_persisted_indexes:
            if repository is None:
                raise ValueError("repository is required to validate persisted bindings")
            source_bytes = repository.read_source_pdf(binding.workspace_id, binding.multimodal_binding.document_id)
            if hashlib.sha256(source_bytes).hexdigest() != expected_sha:
                raise ValueError(f"{binding.paper_id}: persisted source PDF digest mismatch")
            latest = repository.latest_completed(binding.workspace_id, binding.multimodal_binding.document_id)
            if (
                latest.snapshot.snapshot_id != binding.multimodal_binding.snapshot_id
                or latest.snapshot.pdf_sha256 != expected_sha
            ):
                raise ValueError(f"{binding.paper_id}: persisted snapshot does not match binding")
            text_only_search.validate_index_binding(binding.text_only_binding)
            multimodal_search.validate_index_binding(binding.multimodal_binding)
        validated[binding.paper_id] = binding
    return validated


class MultiWorkspaceRuntimeBoundary:
    """Routes frozen benchmark cases to their workspace-specific ScholarLensRuntimeBoundary."""

    def __init__(
        self,
        *,
        benchmark: FrozenBenchmark,
        workspace_by_group: Mapping[str, str],
        workspace_boundaries: Mapping[str, ScholarLensRuntimeBoundary],
    ) -> None:
        self.benchmark = benchmark
        self.workspace_by_group = _validate_workspace_map(workspace_by_group)
        expected_workspaces = set(self.workspace_by_group.values())
        if set(workspace_boundaries) != expected_workspaces:
            raise PreparationRoutingError("workspace boundaries must cover exactly the four group workspaces")
        schedulers = {id(boundary.scheduler) for boundary in workspace_boundaries.values()}
        eval_schedulers = {id(boundary.evaluation_scheduler) for boundary in workspace_boundaries.values()}
        gen_configs = {boundary.generation_configuration_identity for boundary in workspace_boundaries.values()}
        ver_configs = {boundary.verification_configuration_identity for boundary in workspace_boundaries.values()}
        eval_configs = {boundary.evaluation_registration_identity for boundary in workspace_boundaries.values()}
        if len(schedulers) != 1 or len(eval_schedulers) != 1:
            raise ValueError("all workspace boundaries must share the same scheduler instance")
        if len(gen_configs) != 1 or len(ver_configs) != 1 or len(eval_configs) != 1 or gen_configs != ver_configs or gen_configs != eval_configs:
            raise ValueError("all workspace boundaries must share the same provider registration identity")
        self.workspace_boundaries = dict(workspace_boundaries)
        self._cases_by_id = {case["case_id"]: case for case in benchmark.cases}
        self._smoke_store = None

    def bind_smoke_gate(self, store) -> None:
        """Bind the existing persisted gate and expose its check at runtime/scheduler admission."""
        self._smoke_store = store

        def eligible(case_id, configuration, workspace_id, paper_ids, parent_result_identity, stage):
            try:
                if case_id is None and configuration is None:
                    return bool(store.has_valid_txt01_smoke_gate(
                        validate_persisted_result=self.validate_persisted_smoke_result))
                routed_workspace, routed_papers = self.resolve_case(case_id)
                if (workspace_id != routed_workspace or tuple(paper_ids) != routed_papers or
                        configuration not in {"A", "B", "C", "D"}):
                    return False
                validator = self.validate_persisted_smoke_result
                if store.has_valid_txt01_smoke_gate(validate_persisted_result=validator):
                    return True
                if case_id != "TXT-01":
                    return False
                if configuration == "A":
                    return stage in (None, "generation")
                # Grounded workflow stages are named by their existing immutable
                # StagePermission records; scheduler authorization remains the authority.
                if stage is not None and (not isinstance(stage, str) or not stage):
                    return False
                previous = {"B": ("A",), "C": ("A", "B"), "D": ("A", "B", "C")}[configuration]
                records = tuple(store.load_checkpoint("TXT-01", item) for item in previous)
                if any(record is None or record.get("state") != "completed" or
                       not validator(record) for record in records):
                    return False
                if configuration == "D":
                    c_record = records[-1]
                    if (not parent_result_identity or parent_result_identity != c_record.get("result_identity")):
                        return False
                return True
            except Exception:
                return False

        schedulers = {id(boundary.scheduler): boundary.scheduler for boundary in self.workspace_boundaries.values()}
        evaluation_schedulers = {id(boundary.evaluation_scheduler): boundary.evaluation_scheduler
            for boundary in self.workspace_boundaries.values()}
        for boundary in self.workspace_boundaries.values():
            boundary.bind_smoke_eligibility(eligible)
        for scheduler in schedulers.values():
            scheduler.bind_evaluation_eligibility(eligible)
        for scheduler in evaluation_schedulers.values():
            scheduler.bind_evaluation_eligibility(eligible)

    def resolve_case(self, case_id: str) -> tuple[str, tuple[str, ...]]:
        case = self._cases_by_id.get(case_id)
        if case is None:
            raise PreparationRoutingError(f"unknown benchmark case: {case_id}")
        return route_case(case, self.workspace_by_group)

    def boundary_for_case(self, case_id: str) -> ScholarLensRuntimeBoundary:
        workspace_id, _ = self.resolve_case(case_id)
        return self.workspace_boundaries[workspace_id]

    def preflight(
        self,
        case_id: str,
        projection: TaskProjection,
        configuration: str,
        parent_result_identity: str | None = None,
    ) -> tuple[Prerequisite, ...]:
        workspace_id, expected_scope = self.resolve_case(case_id)
        if projection.paper_scope != expected_scope:
            return (
                Prerequisite(
                    "case-routing-paper-scope",
                    "incompatible",
                    ",".join(projection.paper_scope),
                    f"expected routed scope {expected_scope} for {case_id} in {workspace_id}",
                ),
            )
        return self.workspace_boundaries[workspace_id].preflight(
            case_id,
            projection,
            configuration,
            parent_result_identity,
        )

    def prepare(
        self,
        case_id: str,
        projection: TaskProjection,
        configuration: str,
        parent_result_identity: str | None,
    ) -> DurableExecutionHandle:
        workspace_id, expected_scope = self.resolve_case(case_id)
        if projection.paper_scope != expected_scope:
            raise PreparationRoutingError(f"{case_id}: projection paper scope disagrees with frozen routing")
        return self.workspace_boundaries[workspace_id].prepare(
            case_id,
            projection,
            configuration,
            parent_result_identity,
        )

    async def dispatch(self, handle: DurableExecutionHandle, *, configuration: str) -> ExecutionOutcome:
        boundary = self._boundary_from_handle(handle)
        return await boundary.dispatch(handle, configuration=configuration)

    async def reconcile(self, handle: DurableExecutionHandle, *, configuration: str) -> ExecutionOutcome:
        boundary = self._boundary_from_handle(handle)
        return await boundary.reconcile(handle, configuration=configuration)

    def validate_persisted_smoke_result(self, checkpoint: dict[str, Any]) -> bool:
        handle = DurableExecutionHandle.from_json(checkpoint["handle"])
        boundary = self._boundary_from_handle(handle)
        return boundary.validate_persisted_smoke_result(checkpoint)

    def _boundary_from_handle(self, handle: DurableExecutionHandle) -> ScholarLensRuntimeBoundary:
        metadata = dict(handle.metadata)
        case_id = metadata.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise PreparationRoutingError("execution handle is missing case_id metadata")
        workspace_id, expected_scope = self.resolve_case(case_id)
        raw_scope = metadata.get("paper_scope")
        if raw_scope is None or tuple(json.loads(raw_scope)) != expected_scope:
            raise PreparationRoutingError(f"{case_id}: handle paper scope disagrees with frozen routing")
        return self.workspace_boundaries[workspace_id]


@dataclass(frozen=True)
class ComposedEvaluationRuntime:
    """Complete Task 2A.1/2A.2 composition bundle exposing shared scheduler and budget."""

    experiment_id: str
    benchmark: FrozenBenchmark
    provider_config: EvaluationProviderConfiguration
    experiment_configuration: ExperimentConfiguration
    client: GroqClient
    registration: ResearchClientRegistration
    scheduler: ResearchInferenceScheduler
    evaluation_store: EvaluationInferenceStore
    repository: LocalRepository
    text_only_search: ResearchSearchBoundary
    multimodal_search: ResearchSearchBoundary
    workspace_by_group: Mapping[str, str]
    paper_bindings: Mapping[str, PaperWorkspaceBinding]
    workspace_boundaries: Mapping[str, ScholarLensRuntimeBoundary]
    boundary: MultiWorkspaceRuntimeBoundary
    pilot_budget: PilotBudgetConfig
    budget_binding: PilotBudgetBinding
    budget_enforcer: PilotBudgetEnforcer

    def budget_snapshot(self, *, reconcile: bool = False) -> PilotBudgetSnapshot:
        if reconcile:
            persistence = ResearchPersistence(self.repository)
            return self.budget_enforcer.reconcile(persistence, now_utc=self.scheduler._durable_time())
        return self.budget_enforcer.snapshot()

    async def aclose(self) -> None:
        if self.scheduler._executor_claimed:
            self.scheduler.release_executor()
        await self.client.aclose()


def compose_multi_workspace_runtime(
    *,
    experiment_id: str,
    benchmark: FrozenBenchmark,
    provider_config: EvaluationProviderConfiguration,
    pilot_budget: PilotBudgetConfig,
    repository: LocalRepository,
    consent_provider: ConsentProvider,
    workspace_by_group: Mapping[str, str],
    paper_bindings: Mapping[str, PaperWorkspaceBinding],
    text_only_search: ResearchSearchBoundary,
    multimodal_search: ResearchSearchBoundary,
    http_client: httpx.AsyncClient | None = None,
    api_key: str | None = None,
    evaluation_store: EvaluationInferenceStore | None = None,
    rate_limits: dict[str, ProviderRateLimit | Sequence[ProviderRateLimit]] | None = None,
    max_quota_wait_seconds: float | None = 120.0,
    dispatch_enabled: bool = False,
    multimodal_requirements: AssemblyRequirements | None = None,
    capacity_limits: CapacityLimits | None = None,
    runtime_limits: RuntimeLimits = RuntimeLimits(),
    supplementary_plan_factory: Callable[[str, TaskProjection], Any | None] | None = None,
    validate_persisted_indexes: bool = True,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = asyncio.sleep,
    utc_now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> ComposedEvaluationRuntime:
    """Compose one shared Qwen registration/scheduler and four group-workspace boundaries."""
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("experiment_id must be a non-empty string")
    if not isinstance(pilot_budget, PilotBudgetConfig):
        raise ValueError("explicit validated PilotBudgetConfig is required; implicit unlimited budgets are disabled")
    if not isinstance(provider_config, EvaluationProviderConfiguration):
        raise ValueError("provider_config must be a validated EvaluationProviderConfiguration")
    if pilot_budget.synthetic != provider_config.synthetic:
        raise ValueError("pilot_budget synthetic classification must match provider_config.synthetic")
    if runtime_limits.top_k_per_paper != provider_config.top_k_per_paper:
        raise ValueError("runtime_limits.top_k_per_paper must match the approved evaluation top_k=5")
    group_map = _validate_workspace_map(workspace_by_group)
    validated_bindings = validate_paper_bindings(
        benchmark=benchmark,
        workspace_by_group=group_map,
        paper_bindings=paper_bindings,
        text_only_search=text_only_search,
        multimodal_search=multimodal_search,
        repository=repository,
        validate_persisted_indexes=validate_persisted_indexes,
    )
    limits = capacity_limits or CapacityLimits(
        max_evidence_objects=32,
        max_representations=64,
        max_content_bytes=2_000_000,
    )
    snapshot_identities = tuple(
        (paper_id, validated_bindings[paper_id].multimodal_binding.snapshot_id)
        for paper_id in sorted(validated_bindings)
    )
    index_identities = tuple(
        item
        for paper_id in sorted(validated_bindings)
        for item in (
            (f"{paper_id}:B", validated_bindings[paper_id].text_only_binding.index_id),
            (f"{paper_id}:C/D", validated_bindings[paper_id].multimodal_binding.index_id),
        )
    )
    experiment_config = provider_config.to_experiment_configuration(
        benchmark=benchmark,
        multimodal_index_config_id=multimodal_search.configuration_identity,
        text_only_index_config_id=text_only_search.configuration_identity,
        embedding_model_runtime_identity=getattr(
            getattr(multimodal_search, "configuration", None), "model_id", None
        ),
        source_snapshot_identities=snapshot_identities,
        index_identities=index_identities,
        limits=limits,
    )
    if evaluation_store is None:
        db_path = repository.database.path
        evaluation_store = EvaluationInferenceStore(
            db_path.with_name(db_path.name + ".evaluation-inference.sqlite3")
        )
    budget_binding = PilotBudgetBinding.build(
        experiment_id=experiment_id,
        benchmark_version=benchmark.version,
        benchmark_fingerprints=benchmark.fingerprints,
        configuration_fingerprint=experiment_config.fingerprint,
        model_id=provider_config.model_id,
        config=pilot_budget,
    )
    persistence = ResearchPersistence(repository)
    budget_enforcer = PilotBudgetEnforcer(
        evaluation_store=evaluation_store,
        binding=budget_binding,
        pilot_workspaces=tuple(group_map.values()),
        case_bindings={case["case_id"]: route_case(case, group_map) for case in benchmark.cases},
    )
    init_now = utc_now().astimezone(timezone.utc)
    budget_enforcer.ensure_bound(persistence, now_utc=init_now)
    budget_enforcer.reconcile(persistence, now_utc=init_now)
    client, registration = build_evaluation_registration(
        provider_config,
        http_client=http_client,
        api_key=api_key,
    )
    scheduler = build_evaluation_scheduler(
        repository=repository,
        consent_provider=consent_provider,
        provider_config=provider_config,
        registration=registration,
        evaluation_store=evaluation_store,
        rate_limits=rate_limits,
        pilot_budget=budget_enforcer,
        max_quota_wait_seconds=max_quota_wait_seconds,
        dispatch_enabled=dispatch_enabled,
        http_client=http_client,
        clock=clock,
        sleep=sleep,
        utc_now=utc_now,
    )
    qa_workflow = GroundedQAWorkflow(
        repository=repository,
        scheduler=scheduler,
        consent=consent_provider,  # type: ignore[arg-type]
        persistence=persistence,
        utc_now=utc_now,
        monotonic=clock,
    )
    analysis_workflow = StructuredAnalysisWorkflow(
        repository=repository,
        scheduler=scheduler,
        consent=consent_provider,  # type: ignore[arg-type]
        persistence=persistence,
        utc_now=utc_now,
        monotonic=clock,
    )
    synthesis_workflow = GroundedSynthesisWorkflow(
        repository=repository,
        scheduler=scheduler,
        consent=consent_provider,  # type: ignore[arg-type]
        persistence=persistence,
        utc_now=utc_now,
        monotonic=clock,
    )
    claim_workflow = ClaimVerificationWorkflow(
        repository=repository,
        scheduler=scheduler,
        consent=consent_provider,  # type: ignore[arg-type]
        persistence=persistence,
        utc_now=utc_now,
        monotonic=clock,
    )
    relationship_workflow = RelationshipVerificationWorkflow(
        repository=repository,
        scheduler=scheduler,
        consent=consent_provider,  # type: ignore[arg-type]
        persistence=persistence,
        utc_now=utc_now,
        monotonic=clock,
    )
    verified_qa = VerifiedQAWorkflow(
        qa=qa_workflow,
        claims=claim_workflow,
        relationships=relationship_workflow,
        persistence=persistence,
    )
    verified_analysis = VerifiedAnalysisWorkflow(
        analysis=analysis_workflow,
        claims=claim_workflow,
        persistence=persistence,
    )
    verified_synthesis = VerifiedSynthesisWorkflow(
        synthesis=synthesis_workflow,
        claims=claim_workflow,
        relationships=relationship_workflow,
        persistence=persistence,
    )

    requirements = multimodal_requirements or AssemblyRequirements()
    expected_fingerprints = {
        paper["paper_id"]: paper["expected_sha256"]
        for paper in benchmark.corpus_manifest.get("papers", ())
    }
    searches: dict[str, Any] = {"B": text_only_search, "C/D": multimodal_search}
    workspace_boundaries: dict[str, ScholarLensRuntimeBoundary] = {}
    for workspace_id in group_map.values():
        ws_bindings = {
            pid: binding
            for pid, binding in validated_bindings.items()
            if binding.workspace_id == workspace_id
        }

        def _make_lookup(local_bindings: dict[str, PaperWorkspaceBinding]):
            def _lookup(papers: tuple[str, ...], configuration: str) -> tuple[ResearchIndexBinding, ...]:
                if any(paper not in local_bindings for paper in papers):
                    return ()
                if configuration == "B":
                    return tuple(local_bindings[paper].text_only_binding for paper in papers)
                return tuple(local_bindings[paper].multimodal_binding for paper in papers)

            return _lookup

        workspace_boundaries[workspace_id] = ScholarLensRuntimeBoundary(
            workspace_id=workspace_id,
            experiment_id=experiment_id,
            repository=repository,
            scheduler=scheduler,
            evaluation_scheduler=scheduler,
            evaluation_registration_identity=registration.configuration_identity,
            generation_configuration_identity=registration.configuration_identity,
            verification_configuration_identity=registration.configuration_identity,
            evaluation_store=evaluation_store,
            searches=searches,
            bindings=_make_lookup(ws_bindings),
            expected_source_fingerprints=expected_fingerprints,
            benchmark_version=benchmark.version,
            benchmark_fingerprint=hashlib.sha256(json.dumps(benchmark.fingerprints, sort_keys=True,
                separators=(",", ":")).encode()).hexdigest(),
            configuration_fingerprint=experiment_config.fingerprint,
            qa_workflow=qa_workflow,
            verified_qa=verified_qa,
            analysis_workflow=analysis_workflow,
            verified_analysis=verified_analysis,
            synthesis_workflow=synthesis_workflow,
            verified_synthesis=verified_synthesis,
            requirements=requirements,
            limits=limits,
            runtime_limits=runtime_limits,
            supplementary_plan_factory=supplementary_plan_factory,
            multimodal_representation_policy=EVALUATION_MULTIMODAL_POLICY,
            clock=clock,
        )

    boundary = MultiWorkspaceRuntimeBoundary(
        benchmark=benchmark,
        workspace_by_group=group_map,
        workspace_boundaries=workspace_boundaries,
    )
    return ComposedEvaluationRuntime(
        experiment_id=experiment_id,
        benchmark=benchmark,
        provider_config=provider_config,
        experiment_configuration=experiment_config,
        client=client,
        registration=registration,
        scheduler=scheduler,
        evaluation_store=evaluation_store,
        repository=repository,
        text_only_search=text_only_search,
        multimodal_search=multimodal_search,
        workspace_by_group=group_map,
        paper_bindings=validated_bindings,
        workspace_boundaries=workspace_boundaries,
        boundary=boundary,
        pilot_budget=pilot_budget,
        budget_binding=budget_binding,
        budget_enforcer=budget_enforcer,
    )
