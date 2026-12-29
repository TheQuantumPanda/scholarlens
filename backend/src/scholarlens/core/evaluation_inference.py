"""Strict, evaluation-only no-evidence inference contracts.

The allowlisted task fields here are the only data accepted by Configuration A.
Evaluator annotations, source evidence and arbitrary prompt objects have no
representation in these contracts.
"""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import Field, model_validator

from scholarlens.core.evidence import StrictRecord
from scholarlens.core.inference import InferenceSettings


def _digest(value: object) -> str:
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


class EvaluationTaskContract(StrictRecord):
    """Positive allowlist for the scientific request visible to the model."""
    kind: Literal["qa", "structured_analysis", "research_synthesis"]
    version: Literal["evaluation-task-v1"] = "evaluation-task-v1"
    task: str = Field(min_length=1, max_length=12000)
    paper_scope: tuple[str, ...] = Field(min_length=1, max_length=5)
    task_scope: str = Field(min_length=1, max_length=2000)

    @model_validator(mode="after")
    def validate_scope(self):
        if len(set(self.paper_scope)) != len(self.paper_scope):
            raise ValueError("paper scope must be unique")
        return self


class EvaluationNoEvidenceRequest(StrictRecord):
    """Exact model-facing no-evidence payload with no evidence-bearing fields."""
    task_contract_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    task: EvaluationTaskContract
    settings: InferenceSettings
    response_schema_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_schema_json: str
    request_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_identity: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_bindings(self):
        schema = json.loads(self.response_schema_json)
        if (not isinstance(schema, dict) or _digest(schema) != self.response_schema_identity or
                schema != evaluation_response_schema(self.task.kind)):
            raise ValueError("response schema identity mismatch")
        if self.task_contract_identity != _digest(self.task.model_dump(mode="json")):
            raise ValueError("task contract identity mismatch")
        payload = evaluation_model_payload(self.task, self.settings, self.response_schema_json)
        if hashlib.sha256(payload).hexdigest() != self.payload_identity:
            raise ValueError("evaluation payload identity mismatch")
        if _digest({"task_contract_identity": self.task_contract_identity,
                    "settings": self.settings.model_dump(mode="json"),
                    "response_schema_identity": self.response_schema_identity,
                    "payload_identity": self.payload_identity}) != self.request_identity:
            raise ValueError("evaluation request identity mismatch")
        return self


def evaluation_model_payload(task: EvaluationTaskContract, settings: InferenceSettings,
                             response_schema_json: str) -> bytes:
    """Build deterministic provider JSON from the explicit task allowlist only."""
    schema = json.loads(response_schema_json)
    system = {
        "qa": "Answer the scientific question. State findings, conditions, limitations, and applicable relationships. If the supplied task and scope are insufficient, abstain explicitly. Do not cite evidence that was not supplied.",
        "structured_analysis": "Return the required structured analysis fields. State uncertainty and limitations; do not invent source evidence.",
        "research_synthesis": "Return the required synthesis aspects and per-paper positions. State uncertainty and limitations; do not invent source evidence.",
    }[task.kind]
    body = {"model": settings.model_id, "messages": [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "text", "text": json.dumps({"task": task.task,
            "paper_scope": task.paper_scope, "task_scope": task.task_scope},
            sort_keys=True, separators=(",", ":"), ensure_ascii=False)}]},
    ], "stream": False, "temperature": settings.temperature,
        "max_completion_tokens": settings.max_completion_tokens,
        "reasoning_effort": settings.reasoning_effort, "tool_choice": "none",
        "response_format": {"type": "json_schema", "json_schema": {"name": "scholarlens_evaluation",
            "strict": settings.structured_output_mode != "compatibility", "schema": schema}}}
    if settings.model_id == "qwen/qwen3.8-27b":
        body["reasoning_format"] = "hidden"
    else:
        body["include_reasoning"] = False
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def evaluation_response_schema(kind: str) -> dict[str, object]:
    """Versioned model-facing response shape; contains no evidence-reference fields."""
    if kind == "qa":
        return {"type": "object", "properties": {
            "findings": {"type": "array", "items": {"type": "string"}},
            "conditions": {"type": "array", "items": {"type": "string"}},
            "limitations": {"type": "array", "items": {"type": "string"}},
            "relationship_propositions": {"type": "array", "items": {"type": "string"}},
            "abstain": {"type": "boolean"}, "abstention_reason": {"type": ["string", "null"]}},
            "required": ["findings", "conditions", "limitations", "relationship_propositions", "abstain", "abstention_reason"],
            "additionalProperties": False}
    if kind == "structured_analysis":
        fields = ("research_problem", "research_question", "research_gap", "contributions", "methodology",
            "dataset", "proposed_method", "evaluation_metrics", "key_results", "limitations", "future_work")
        field_schema = {"type": "object", "properties": {"value": {"type": ["string", "null"]},
            "status": {"type": "string", "enum": ["supported", "insufficient_information", "not_applicable"]},
            "conditions": {"type": "array", "items": {"type": "string"}},
            "limitations": {"type": "array", "items": {"type": "string"}}},
            "required": ["value", "status", "conditions", "limitations"], "additionalProperties": False}
        groups = {"research_framing": fields[:4], "technical_approach": fields[4:7],
                  "evaluation_outcomes": fields[7:]}
        return {"type": "object", "properties": {group: {"type": "object", "properties": {
            name: field_schema for name in names}, "required": list(names), "additionalProperties": False}
            for group, names in groups.items()}, "required": list(groups), "additionalProperties": False}
    if kind == "research_synthesis":
        position = {"type": "object", "properties": {"paper_id": {"type": "string"},
            "position": {"type": ["string", "null"]}, "conditions": {"type": "array", "items": {"type": "string"}},
            "limitations": {"type": "array", "items": {"type": "string"}}},
            "required": ["paper_id", "position", "conditions", "limitations"], "additionalProperties": False}
        aspect = {"type": "object", "properties": {"synthesis": {"type": ["string", "null"]},
            "per_paper_positions": {"type": "array", "items": position}},
            "required": ["synthesis", "per_paper_positions"], "additionalProperties": False}
        names = ("research_problem_contributions", "methodology", "evaluation_results", "limitations",
                 "research_gaps_future_directions")
        return {"type": "object", "properties": {name: aspect for name in names}, "required": list(names),
                "additionalProperties": False}
    raise ValueError("unsupported evaluation task kind")


def make_evaluation_request(task: EvaluationTaskContract, settings: InferenceSettings,
                            response_schema: dict[str, object] | None = None) -> EvaluationNoEvidenceRequest:
    task = EvaluationTaskContract.model_validate(task.model_dump(mode="python"))
    settings = InferenceSettings.model_validate(settings.model_dump(mode="python"))
    response_schema = evaluation_response_schema(task.kind) if response_schema is None else response_schema
    if response_schema != evaluation_response_schema(task.kind):
        raise ValueError("evaluation response schema is fixed by the task contract version")
    schema_json = json.dumps(response_schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    task_id, schema_id = _digest(task.model_dump(mode="json")), _digest(response_schema)
    payload = evaluation_model_payload(task, settings, schema_json)
    payload_id = hashlib.sha256(payload).hexdigest()
    request_id = _digest({"task_contract_identity": task_id, "settings": settings.model_dump(mode="json"),
        "response_schema_identity": schema_id, "payload_identity": payload_id})
    return EvaluationNoEvidenceRequest(task_contract_identity=task_id, task=task, settings=settings,
        response_schema_identity=schema_id, response_schema_json=schema_json,
        request_identity=request_id, payload_identity=payload_id)


class EvaluationNoEvidenceAuthorization(StrictRecord):
    """Explicit consented operation bound to one exact no-evidence request."""
    kind: Literal["evaluation_no_evidence"] = "evaluation_no_evidence"
    purpose: Literal["phase6c5b1a_control"] = "phase6c5b1a_control"
    workspace_id: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    stage: Literal["generation"] = "generation"
    task_contract_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    request_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    client_configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_policy_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    capability_profile_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_request_attempts: int = Field(ge=1, le=1)
    max_reserved_tokens: int = Field(ge=1)
    expires_at: float = Field(gt=0, allow_inf_nan=False)
    experiment_id: str | None = Field(default=None, min_length=1)
    budget_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    evaluation_case_id: str | None = Field(default=None, min_length=1)
    evaluation_configuration: Literal["A"] | None = None
    benchmark_version: str | None = Field(default=None, min_length=1)
    benchmark_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    configuration_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def complete_evaluation_binding(self):
        values = (self.evaluation_case_id, self.evaluation_configuration, self.benchmark_version,
            self.benchmark_fingerprint, self.configuration_fingerprint)
        if any(item is not None for item in values) and any(item is None for item in values):
            raise ValueError("evaluation authorization binding must be complete")
        return self

    @property
    def identity(self) -> str:
        return _digest(self.model_dump(mode="json"))


class EvaluationQAResponse(StrictRecord):
    findings: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    relationship_propositions: tuple[str, ...] = ()
    abstain: bool
    abstention_reason: str | None = None


class EvaluationField(StrictRecord):
    value: str | None
    status: Literal["supported", "insufficient_information", "not_applicable"]
    conditions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class EvaluationAnalysisResponse(StrictRecord):
    research_framing: dict[str, EvaluationField]
    technical_approach: dict[str, EvaluationField]
    evaluation_outcomes: dict[str, EvaluationField]

    @model_validator(mode="after")
    def exact_eleven_fields(self):
        expected = {
            "research_framing": {"research_problem", "research_question", "research_gap", "contributions"},
            "technical_approach": {"methodology", "dataset", "proposed_method"},
            "evaluation_outcomes": {"evaluation_metrics", "key_results", "limitations", "future_work"},
        }
        if any(set(getattr(self, group)) != fields for group, fields in expected.items()):
            raise ValueError("analysis must preserve the three groups and all 11 existing fields")
        return self


class EvaluationPaperPosition(StrictRecord):
    paper_id: str = Field(min_length=1)
    position: str | None
    conditions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class EvaluationAspect(StrictRecord):
    synthesis: str | None
    per_paper_positions: tuple[EvaluationPaperPosition, ...]


class EvaluationSynthesisResponse(StrictRecord):
    research_problem_contributions: EvaluationAspect
    methodology: EvaluationAspect
    evaluation_results: EvaluationAspect
    limitations: EvaluationAspect
    research_gaps_future_directions: EvaluationAspect


class PilotBudgetConflictError(ValueError):
    """Durable cumulative pilot budget identity or configuration mismatch."""


class QuotaError(ValueError):
    """Provider quota window or cumulative budget limit prevents dispatch."""


class PilotBudgetExhaustedError(QuotaError):
    """Durable cumulative pilot request or reserved-token allowance is exhausted."""


class PilotBudgetConfig(StrictRecord):
    """Explicit cumulative pilot request and reserved-token ceilings."""

    max_requests: int = Field(ge=1)
    max_reserved_tokens: int = Field(ge=1)
    synthetic: bool = False
    label: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_label_and_origin(self) -> "PilotBudgetConfig":
        if not self.label.strip():
            raise ValueError("pilot budget label must be non-empty")
        lowered = self.label.lower()
        if not self.synthetic and ("synthetic" in lowered or "fake" in lowered):
            raise ValueError("synthetic pilot budget label cannot be marked non-synthetic")
        return self


def compute_pilot_budget_identity(
    *,
    experiment_id: str,
    benchmark_version: str,
    benchmark_fingerprints_digest: str,
    configuration_fingerprint: str,
    model_id: str,
    max_requests: int,
    max_reserved_tokens: int,
    budget_label: str,
    synthetic: bool,
) -> str:
    return _digest(
        {
            "schema_version": "phase6c5-pilot-budget-v1",
            "experiment_id": experiment_id,
            "benchmark_version": benchmark_version,
            "benchmark_fingerprints_digest": benchmark_fingerprints_digest,
            "configuration_fingerprint": configuration_fingerprint,
            "model_id": model_id,
            "max_requests": max_requests,
            "max_reserved_tokens": max_reserved_tokens,
            "budget_label": budget_label,
            "synthetic": synthetic,
        }
    )


class PilotBudgetBinding(StrictRecord):
    """Immutable durable binding of a cumulative pilot budget to execution and config identities."""

    experiment_id: str = Field(min_length=1)
    benchmark_version: str = Field(min_length=1)
    benchmark_fingerprints_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    configuration_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_id: str = Field(min_length=1)
    max_requests: int = Field(ge=1)
    max_reserved_tokens: int = Field(ge=1)
    budget_label: str = Field(min_length=1)
    synthetic: bool
    budget_identity: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def verify_identity(self) -> "PilotBudgetBinding":
        expected = compute_pilot_budget_identity(
            experiment_id=self.experiment_id,
            benchmark_version=self.benchmark_version,
            benchmark_fingerprints_digest=self.benchmark_fingerprints_digest,
            configuration_fingerprint=self.configuration_fingerprint,
            model_id=self.model_id,
            max_requests=self.max_requests,
            max_reserved_tokens=self.max_reserved_tokens,
            budget_label=self.budget_label,
            synthetic=self.synthetic,
        )
        if self.budget_identity != expected:
            raise PilotBudgetConflictError("pilot budget identity does not match exact bound configuration")
        return self

    @classmethod
    def build(
        cls,
        *,
        experiment_id: str,
        benchmark_version: str,
        benchmark_fingerprints: dict[str, str],
        configuration_fingerprint: str,
        model_id: str,
        config: PilotBudgetConfig,
    ) -> "PilotBudgetBinding":
        config = PilotBudgetConfig.model_validate(config.model_dump(mode="python"))
        bench_digest = _digest(benchmark_fingerprints)
        identity = compute_pilot_budget_identity(
            experiment_id=experiment_id,
            benchmark_version=benchmark_version,
            benchmark_fingerprints_digest=bench_digest,
            configuration_fingerprint=configuration_fingerprint,
            model_id=model_id,
            max_requests=config.max_requests,
            max_reserved_tokens=config.max_reserved_tokens,
            budget_label=config.label,
            synthetic=config.synthetic,
        )
        return cls(
            experiment_id=experiment_id,
            benchmark_version=benchmark_version,
            benchmark_fingerprints_digest=bench_digest,
            configuration_fingerprint=configuration_fingerprint,
            model_id=model_id,
            max_requests=config.max_requests,
            max_reserved_tokens=config.max_reserved_tokens,
            budget_label=config.label,
            synthetic=config.synthetic,
            budget_identity=identity,
        )


class PilotBudgetSnapshot(StrictRecord):
    """Durable pilot-wide cumulative expenditure and remaining allowance."""

    budget_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    experiment_id: str = Field(min_length=1)
    benchmark_version: str = Field(min_length=1)
    benchmark_fingerprints_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    configuration_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_id: str = Field(min_length=1)
    budget_label: str = Field(min_length=1)
    synthetic: bool
    max_requests: int = Field(ge=1)
    max_reserved_tokens: int = Field(ge=1)
    committed_requests: int = Field(ge=0)
    committed_reserved_tokens: int = Field(ge=0)
    remaining_requests: int = Field(ge=0)
    remaining_reserved_tokens: int = Field(ge=0)
    known_actual_input_tokens: int = Field(ge=0)
    known_actual_output_tokens: int = Field(ge=0)
    known_actual_total_tokens: int = Field(ge=0)
    reported_usage_attempts: int = Field(ge=0)
    unavailable_usage_attempts: int = Field(ge=0)
    unknown_outcome_attempts: int = Field(ge=0)
    completed_attempts: int = Field(ge=0)
    failed_attempts: int = Field(ge=0)
    in_flight_attempts: int = Field(ge=0)
