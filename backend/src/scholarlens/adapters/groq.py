"""Async Groq Chat Completions transport; research validation remains in core."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import math
import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from scholarlens.core.inference import (
    CaptionContext,
    EvidenceImage,
    EvidenceTable,
    EvidenceText,
    InferenceMessage,
    InferenceSettings,
    PreparedInferenceRequest,
    PromptText,
    ResearchInferenceResponse,
)
from scholarlens.core.evaluation_inference import EvaluationNoEvidenceRequest, evaluation_model_payload
from scholarlens.core.accounting import (AccountingPolicy, ModelCapabilityProfile, PreparedOutboundPayload,
                                         RequestAccounting, account_payload, accounting_identity, verify_accounting)
from scholarlens.core.research_scheduler import DispatchApproval, ResearchClientRegistration

ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
SUPPORTED_MODELS = frozenset({"openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"})
# Phase 4A exercised Qwen 3.8 27B with original image content; GPT-OSS remains text-only here.
IMAGE_MODELS = frozenset({"qwen/qwen3.8-27b"})


class GroqGenerationError(Exception):
    """Sanitized failure category; never includes provider or research text."""

    def __init__(self, category: str, *, diagnostics: dict[str, object] | None = None,
                 outcome: str | None = None, usage=None, transport=None,
                 cooldown_seconds: float | None = None):
        self.category = category
        self.diagnostics = diagnostics or {}
        self.outcome = outcome
        self.usage = usage
        self.transport = transport
        self.cooldown_seconds = cooldown_seconds
        super().__init__(f"Groq generation {category}.")


def _reject_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _strict_json_loads(value: str):
    return json.loads(value, object_pairs_hook=_reject_duplicate_json_keys,
                      parse_float=_finite_json_float,
                      parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("nonfinite JSON value")))


def _finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("nonfinite JSON number")
    return parsed


def _safe_diagnostics(response: httpx.Response) -> dict[str, object]:
    """Return bounded metadata only; never retain provider error messages/bodies."""
    safe: dict[str, object] = {"http_status": response.status_code}
    for name in ("x-request-id", "request-id"):
        value = response.headers.get(name)
        if value and len(value) <= 128 and all(32 <= ord(ch) < 127 for ch in value):
            safe["request_id"] = value
            break
    headers = {}
    for name in ("x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens",
                 "x-ratelimit-reset-tokens", "retry-after"):
        value = response.headers.get(name)
        if value and len(value) <= 64 and all(32 <= ord(ch) < 127 for ch in value):
            headers[name] = value
    if headers:
        safe["rate_headers"] = headers
    try:
        body = response.json()
    except (ValueError, UnicodeError):
        body = None
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        error = body["error"]
        for field_name in ("code", "type"):
            value = error.get(field_name)
            if isinstance(value, str) and 0 < len(value) <= 96 and all(
                    ch.isalnum() or ch in "._-" for ch in value):
                safe[f"provider_{field_name}"] = value
    return safe


def _safe_transport_metadata(response: httpx.Response, model_id: str):
    from scholarlens.core.inference import InferenceTransportMetadata

    request_id = None
    for name in ("x-request-id", "request-id"):
        value = response.headers.get(name)
        if value and len(value) <= 128 and all(32 <= ord(ch) < 127 for ch in value):
            request_id = value
            break
    safe_headers = []
    for name in ("x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens",
                 "x-ratelimit-reset-tokens", "retry-after"):
        value = response.headers.get(name)
        if value and len(value) <= 64 and all(32 <= ord(ch) < 127 for ch in value):
            safe_headers.append((name, value))
    return InferenceTransportMetadata(provider_id="groq", model_id=model_id,
        http_status=response.status_code, request_id=request_id,
        rate_limit_headers=tuple(safe_headers))


def _canonical_text(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _serialize_typed_message(message: InferenceMessage) -> dict[str, object]:
    content: list[dict[str, object]] = []
    for part in message.content:
        if isinstance(part, PromptText):
            content.append({"type": "text", "text": part.text})
        elif isinstance(part, EvidenceText):
            content.append({"type": "text", "text": _canonical_text({
                "kind": "evidence_text", "alias": part.alias, "original_text": part.text,
                "paper_ref": part.paper_ref,
                "limitations": list(part.limitations), "context": part.context,
            })})
        elif isinstance(part, EvidenceTable):
            content.append({"type": "text", "text": _canonical_text({
                "kind": "table_cells", "alias": part.alias,
                "paper_ref": part.paper_ref,
                "parser_cells_unverified": True,
                "cells": [cell.model_dump(mode="json") for cell in part.cells],
                "limitations": list(part.limitations),
            })})
        elif isinstance(part, EvidenceImage):
            content.append({"type": "text", "text": _canonical_text({
                "kind": "image_evidence", "alias": part.alias, "media_type": part.media_type,
                "paper_ref": part.paper_ref,
                "limitations": list(part.limitations),
            })})
            data_uri = "data:" + part.media_type + ";base64," + base64.b64encode(part.data).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": data_uri}})
        elif isinstance(part, CaptionContext):
            content.append({"type": "text", "text": _canonical_text({
                "kind": "accepted_caption_context", "caption_alias": part.caption_alias,
                "target_alias": part.target_alias,
            })})
        else:
            raise GroqGenerationError("unsupported_content_type")
    return {"role": message.role, "content": content}


def prepare_groq_payload(request: PreparedInferenceRequest | EvaluationNoEvidenceRequest, config: "GroqConfig") -> PreparedOutboundPayload:
    """Build the exact credential-free JSON body used by typed accounting and dispatch."""
    if isinstance(request, EvaluationNoEvidenceRequest):
        request = EvaluationNoEvidenceRequest.model_validate(request.model_dump(mode="python"))
        settings = request.settings
        if (settings.model_id, settings.temperature, settings.max_completion_tokens,
            settings.reasoning_effort, settings.structured_output_mode) != (
            config.model, config.temperature, config.max_completion_tokens,
            config.reasoning_effort, config.structured_output_mode):
            raise GroqGenerationError("prepared_settings_mismatch")
        body = evaluation_model_payload(request.task, settings, request.response_schema_json)
        return PreparedOutboundPayload(payload_version="groq-chat-json-v1", body=body,
            payload_identity=hashlib.sha256(body).hexdigest())
    request = PreparedInferenceRequest.model_validate(request.model_dump(mode="python"))
    settings = request.settings
    if (settings.model_id, settings.temperature, settings.max_completion_tokens,
        settings.reasoning_effort, settings.structured_output_mode) != (
        config.model, config.temperature, config.max_completion_tokens,
        config.reasoning_effort, config.structured_output_mode,
    ):
        raise GroqGenerationError("prepared_settings_mismatch")
    has_image = any(isinstance(part, EvidenceImage)
                    for message in request.messages for part in message.content)
    if has_image and config.model not in IMAGE_MODELS:
        raise GroqGenerationError("unsupported_model_modality")
    payload: dict[str, Any] = {
        "model": config.model,
        "messages": [_serialize_typed_message(message) for message in request.messages],
        "stream": False,
        "temperature": settings.temperature,
        "max_completion_tokens": settings.max_completion_tokens,
        "reasoning_effort": settings.reasoning_effort,
        "tool_choice": "none",
    }
    if config.model == "qwen/qwen3.8-27b":
        payload["reasoning_format"] = "hidden"
    else:
        payload["include_reasoning"] = False
    if request.response_schema_json is not None:
        original_schema = json.loads(request.response_schema_json)
        strict = settings.structured_output_mode != "compatibility"
        omit_pattern = (_is_known_analysis_schema(original_schema)
                        and settings.structured_output_mode != "strict")
        adapted = _adapt_schema(original_schema, strict=strict, omit_known_analysis_pattern=omit_pattern)
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "scholarlens_response", "strict": strict, "schema": adapted,
        }}
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False).encode("utf-8")
    return PreparedOutboundPayload(payload_version="groq-chat-json-v1", body=body,
                                   payload_identity=hashlib.sha256(body).hexdigest())


def account_groq_request(request: PreparedInferenceRequest | EvaluationNoEvidenceRequest, config: "GroqConfig", *,
                         profile: ModelCapabilityProfile, policy: AccountingPolicy) -> RequestAccounting:
    """Account the same exact payload bytes that generate_typed will transmit."""
    prepared = prepare_groq_payload(request, config)
    return account_payload(request_identity=request.request_identity, payload=prepared, profile=profile, policy=policy)


def verify_groq_request_accounting(request: PreparedInferenceRequest | EvaluationNoEvidenceRequest, config: "GroqConfig", *,
                                   profile: ModelCapabilityProfile, policy: AccountingPolicy,
                                   accounting: RequestAccounting) -> RequestAccounting:
    """Rebuild the provider body from the immutable request before authoritative accounting verification."""
    request = (EvaluationNoEvidenceRequest.model_validate(request.model_dump(mode="python"))
               if isinstance(request, EvaluationNoEvidenceRequest)
               else PreparedInferenceRequest.model_validate(request.model_dump(mode="python")))
    expected_payload = prepare_groq_payload(request, config)
    if accounting.payload_identity != expected_payload.payload_identity:
        raise ValueError("accounted payload is not the request's prepared provider payload")
    return verify_accounting(request_identity=request.request_identity, payload=expected_payload,
                             profile=profile, policy=policy, accounting=accounting)


def groq_configuration_identity(config: "GroqConfig") -> str:
    settings = {"provider_id": "groq", "model": config.model, "temperature": config.temperature,
        "max_completion_tokens": config.max_completion_tokens, "reasoning_effort": config.reasoning_effort,
        "structured_output_mode": config.structured_output_mode}
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def groq_research_registration(client: "GroqClient", *, profile: ModelCapabilityProfile,
                               policy: AccountingPolicy) -> ResearchClientRegistration:
    """Bind one explicitly configured test/application client to the shared scheduler."""
    def prepare(request):
        return prepare_groq_payload(request, client.config)

    def verify(request, payload, accounting):
        if payload.payload_identity != accounting.payload_identity or payload.body != accounting.serialized_body:
            raise ValueError("accounting payload differs from prepared outbound bytes")
        return verify_groq_request_accounting(request, client.config, profile=profile,
            policy=policy, accounting=accounting)

    async def dispatch(request, payload, accounting, approval):
        return await client.generate_typed(request, payload=payload, accounting=accounting, approval=approval)

    return ResearchClientRegistration(provider_id="groq", model_id=client.config.model,
        configuration_identity=groq_configuration_identity(client.config), capability_profile=profile,
        inference_settings=InferenceSettings(model_id=client.config.model, temperature=client.config.temperature,
            max_completion_tokens=client.config.max_completion_tokens, reasoning_effort=client.config.reasoning_effort,
            structured_output_mode=client.config.structured_output_mode),
        accounting_policy=policy, prepare_payload=prepare, verify_request_accounting=verify,
        dispatch=dispatch, bind_scheduler=client._bind_research_scheduler)


@dataclass(frozen=True)
class GroqConfig:
    api_key: str = field(repr=False)
    model: str = "openai/gpt-oss-120b"
    temperature: float = 0.2
    max_completion_tokens: int = 4096
    reasoning_effort: str = "low"
    structured_output_mode: str = "schema_aware"  # schema_aware, strict, or compatibility
    timeout_seconds: float = 60.0
    max_retries: int = 2
    max_retry_delay_seconds: float = 2.0
    max_total_retry_delay_seconds: float = 4.0

    def __post_init__(self) -> None:
        if (not isinstance(self.api_key, str) or not self.api_key.strip()
                or any(not 33 <= ord(char) <= 126 for char in self.api_key)):
            raise ValueError("GROQ_API_KEY is required for the generation adapter")
        if not isinstance(self.model, str) or self.model not in SUPPORTED_MODELS:
            raise ValueError("GROQ_MODEL must be a supported model")
        if (isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float))
                or not math.isfinite(self.temperature) or not 0 <= self.temperature <= 2):
            raise ValueError("GROQ_TEMPERATURE must be between 0 and 2")
        if (isinstance(self.max_completion_tokens, bool) or not isinstance(self.max_completion_tokens, int)
                or not 1 <= self.max_completion_tokens <= 65536):
            raise ValueError("GROQ_MAX_COMPLETION_TOKENS must be between 1 and 65536")
        if self.model == "qwen/qwen3.8-27b" and self.max_completion_tokens > 16384:
            raise ValueError("GROQ_MAX_COMPLETION_TOKENS exceeds the documented Qwen maximum")
        efforts = {"none", "default", "low", "medium", "high"} if self.model == "qwen/qwen3.8-27b" else {"low", "medium", "high"}
        if not isinstance(self.reasoning_effort, str) or self.reasoning_effort not in efforts:
            raise ValueError("GROQ_REASONING_EFFORT is unsupported for the configured model")
        if (not isinstance(self.structured_output_mode, str)
                or self.structured_output_mode not in {"schema_aware", "strict", "compatibility"}):
            raise ValueError("GROQ_STRUCTURED_OUTPUT_MODE must be schema_aware, strict, or compatibility")
        if (isinstance(self.timeout_seconds, bool) or not isinstance(self.timeout_seconds, (int, float))
                or not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0):
            raise ValueError("GROQ_TIMEOUT_SECONDS must be positive and finite")
        if not isinstance(self.max_retries, int) or isinstance(self.max_retries, bool) or not 0 <= self.max_retries <= 5:
            raise ValueError("GROQ_MAX_RETRIES must be between 0 and 5")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
               for value in (self.max_retry_delay_seconds, self.max_total_retry_delay_seconds)):
            raise ValueError("Groq retry delays must be nonnegative and finite")

    @classmethod
    def from_env(cls) -> GroqConfig:
        return cls(
            api_key=os.environ.get("GROQ_API_KEY", ""),
            model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=float(os.environ.get("GROQ_TEMPERATURE", "0.2")),
            max_completion_tokens=int(os.environ.get("GROQ_MAX_COMPLETION_TOKENS", "4096")),
            reasoning_effort=os.environ.get("GROQ_REASONING_EFFORT", "low"),
            structured_output_mode=os.environ.get("GROQ_STRUCTURED_OUTPUT_MODE", "schema_aware"),
            timeout_seconds=float(os.environ.get("GROQ_TIMEOUT_SECONDS", "60")),
            max_retries=int(os.environ.get("GROQ_MAX_RETRIES", "2")),
            max_retry_delay_seconds=float(os.environ.get("GROQ_MAX_RETRY_DELAY_SECONDS", "2")),
            max_total_retry_delay_seconds=float(os.environ.get("GROQ_MAX_TOTAL_RETRY_DELAY_SECONDS", "4")),
        )


@dataclass(frozen=True)
class GroqUsage:
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None

    def __post_init__(self):
        for value in (self.prompt_tokens, self.completion_tokens, self.total_tokens):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError("provider usage values must be nonnegative integers")
        if (self.prompt_tokens is not None and self.completion_tokens is not None and
                self.total_tokens is not None and self.total_tokens != self.prompt_tokens + self.completion_tokens):
            raise ValueError("provider total usage is inconsistent")


def _retry_after_seconds(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = (when - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def _is_known_analysis_schema(schema: dict[str, object]) -> bool:
    """Permit the regex omission only for an unchanged V2 analysis schema."""
    if not isinstance(schema, dict):
        return False
    defs = schema.get("$defs")
    if not isinstance(defs, dict) or set(defs) != {"SupportedResponse", "InsufficientResponse"}:
        return False
    from scholarlens.core.analysis import EXTRACTION_GROUPS, get_group_response_model

    return any(schema == get_group_response_model(group).model_json_schema()
               for group in EXTRACTION_GROUPS)


def _adapt_schema(schema: dict[str, object], *, strict: bool,
                  omit_known_analysis_pattern: bool = False) -> dict[str, object]:
    """Adapt only the discriminated unions and literal status values used by V2.

    The known analysis regex may be omitted from the provider copy without
    changing strict object requirements or the original Pydantic validator.
    """
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise GroqGenerationError("unsupported_schema")
    original = copy.deepcopy(schema)
    defs = original.get("$defs", {})
    if not isinstance(defs, dict):
        raise GroqGenerationError("unsupported_schema")
    supported_keywords = {"$defs", "$ref", "type", "properties", "required", "additionalProperties",
                          "items", "anyOf", "oneOf", "discriminator", "const", "enum", "title",
                          "description", "minItems", "maxItems", "minLength", "maxLength", "pattern"}

    def adapt(node: Any, path: tuple[str, ...] = ()) -> Any:
        if isinstance(node, list):
            return [adapt(item, path + (str(index),)) for index, item in enumerate(node)]
        if not isinstance(node, dict):
            return node
        if (not path or path[-1] not in {"$defs", "properties"}) and not set(node) <= supported_keywords:
            raise GroqGenerationError("unsupported_schema")
        if "pattern" in node and (not omit_known_analysis_pattern
                                  or path != ("$defs", "SupportedResponse", "properties", "value")
                                  or not isinstance(node["pattern"], str)):
            raise GroqGenerationError("unsupported_schema")
        if "oneOf" in node:
            discriminator = node.get("discriminator")
            choices = node["oneOf"]
            if (not isinstance(discriminator, dict) or discriminator.get("propertyName") != "status"
                    or not isinstance(choices, list) or len(choices) != 2):
                raise GroqGenerationError("unsupported_schema")
            labels = []
            for choice in choices:
                if not isinstance(choice, dict) or not isinstance(choice.get("$ref"), str):
                    raise GroqGenerationError("unsupported_schema")
                ref = choice["$ref"]
                if not ref.startswith("#/$defs/") or ref[8:] not in defs:
                    raise GroqGenerationError("unsupported_schema")
                definition = defs[ref[8:]]
                if not isinstance(definition, dict) or not isinstance(definition.get("properties"), dict):
                    raise GroqGenerationError("unsupported_schema")
                status = definition["properties"].get("status")
                if not isinstance(status, dict):
                    raise GroqGenerationError("unsupported_schema")
                label = status.get("const")
                if not isinstance(label, str):
                    raise GroqGenerationError("unsupported_schema")
                labels.append(label)
            if len(set(labels)) != len(labels):
                raise GroqGenerationError("unsupported_schema")
        result: dict[str, Any] = {}
        for key, value in node.items():
            if key == "discriminator":
                if "oneOf" not in node:
                    raise GroqGenerationError("unsupported_schema")
                continue
            if key == "pattern":
                continue  # Only the recognized analysis-value regex.
            if key == "const":
                result["enum"] = [adapt(value, path + (key,))]
            elif key == "oneOf":
                result["anyOf"] = adapt(value, path + (key,))
            else:
                result[key] = adapt(value, path + (key,))
        if result.get("type") == "object":
            properties = result.get("properties", {})
            required = result.get("required", [])
            if (not isinstance(properties, dict) or not isinstance(required, list)
                    or any(not isinstance(key, str) for key in required)
                    or len(set(required)) != len(required) or not set(required) <= set(properties)):
                raise GroqGenerationError("unsupported_schema")
            if strict and (set(required) != set(properties) or result.get("additionalProperties") is not False):
                raise GroqGenerationError("unsupported_schema")
        return result

    return adapt(original)


def _usage(payload: dict[str, Any]) -> GroqUsage | None:
    raw = payload.get("usage")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise GroqGenerationError("invalid_response")
    values = []
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = raw.get(key)
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            raise GroqGenerationError("invalid_response")
        values.append(value)
    try:
        return GroqUsage(*values)
    except ValueError:
        raise GroqGenerationError("invalid_response") from None


def _usage_if_available(response: httpx.Response) -> GroqUsage | None:
    try:
        raw = _strict_json_loads(response.text)
        return _usage(raw) if isinstance(raw, dict) else None
    except Exception:
        return None


class GroqClient:
    """LLMClient implementation; close owned HTTPX clients with async with/aclose."""

    def __init__(self, config: GroqConfig | None = None, *, client: httpx.AsyncClient | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 enable_typed_research_transport: bool = False) -> None:
        self.config = config or GroqConfig.from_env()
        self._owned_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(
            timeout=self.config.timeout_seconds, limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        )
        self._sleep = sleep
        self._typed_research_transport_enabled = enable_typed_research_transport
        self._research_scheduler_id: str | None = None
        self._research_scheduler_seal: object | None = None
        self._operation_lock = asyncio.Lock()
        self._closed = False
        self.last_usage: GroqUsage | None = None

    @property
    def provider_id(self) -> str:
        return "groq"

    @property
    def model_id(self) -> str:
        return self.config.model

    @property
    def cache_identity(self) -> str:
        """Separate generation settings while preserving model_id budget semantics."""
        return (f"groq:{self.config.model}:temperature={float(self.config.temperature).hex()}"
                f":max_completion_tokens={self.config.max_completion_tokens}"
                f":reasoning_effort={self.config.reasoning_effort}"
                f":structured_output_mode={self.config.structured_output_mode}")

    async def __aenter__(self) -> GroqClient:
        if self._closed:
            raise RuntimeError("Groq client is closed")
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        async with self._operation_lock:
            if not self._closed and self._owned_client:
                await self._client.aclose()
            self._closed = True

    async def generate(self, messages: Sequence[dict[str, str]], *,
                       response_schema: dict[str, object] | None = None) -> str:
        async with self._operation_lock:
            if self._closed or self._client.is_closed:
                raise GroqGenerationError("closed")
            self.last_usage = None
            if (isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence) or not messages
                    or any(not isinstance(item, dict) or set(item) != {"role", "content"}
                           or not isinstance(item.get("role"), str)
                           or item["role"] not in {"system", "user", "assistant"}
                           or not isinstance(item.get("content"), str) or not item["content"].strip()
                           for item in messages)):
                raise ValueError("Messages require nonempty role/content entries")
            payload: dict[str, Any] = {
                "model": self.config.model,
                "messages": [{"role": item["role"], "content": item["content"]} for item in messages],
                "stream": False,
                "temperature": self.config.temperature,
                "max_completion_tokens": self.config.max_completion_tokens,
                "reasoning_effort": self.config.reasoning_effort,
                "tool_choice": "none",
            }
            if self.config.model == "qwen/qwen3.8-27b":
                payload["reasoning_format"] = "hidden"
            else:
                payload["include_reasoning"] = False
            if response_schema is not None:
                mode = self.config.structured_output_mode
                strict = mode != "compatibility"
                omit_pattern = _is_known_analysis_schema(response_schema)
                if mode == "strict":
                    omit_pattern = False
                adapted = _adapt_schema(
                    response_schema, strict=strict, omit_known_analysis_pattern=omit_pattern,
                )
                payload["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "scholarlens_response", "strict": strict, "schema": adapted,
                }}
            content, usage = await self._request(payload)
            self.last_usage = usage
            return content

    def _bind_research_scheduler(self, scheduler_id: str, approval_seal: object) -> None:
        if not self._typed_research_transport_enabled:
            raise GroqGenerationError("typed_research_dispatch_disabled")
        if self._research_scheduler_id is not None and (
                self._research_scheduler_id != scheduler_id or self._research_scheduler_seal is not approval_seal):
            raise GroqGenerationError("scheduler_already_bound")
        self._research_scheduler_id = scheduler_id
        self._research_scheduler_seal = approval_seal

    async def generate_typed(self, request: PreparedInferenceRequest | EvaluationNoEvidenceRequest, *, payload: PreparedOutboundPayload | None = None,
                             accounting: RequestAccounting | None = None,
                             approval: DispatchApproval | None = None) -> ResearchInferenceResponse:
        """Transmit only a single-use scheduler-approved, pre-accounted research request."""
        async with self._operation_lock:
            if self._closed or self._client.is_closed:
                raise GroqGenerationError("closed")
            if not self._typed_research_transport_enabled:
                raise GroqGenerationError("typed_research_dispatch_disabled")
            if (approval is None or payload is None or accounting is None or self._research_scheduler_id is None):
                raise GroqGenerationError("scheduler_approval_required")
            try:
                request = (EvaluationNoEvidenceRequest.model_validate(request.model_dump(mode="python"))
                           if isinstance(request, EvaluationNoEvidenceRequest)
                           else PreparedInferenceRequest.model_validate(request.model_dump(mode="python")))
            except (AttributeError, TypeError, ValueError) as exc:
                raise GroqGenerationError("invalid_prepared_request") from exc
            settings = request.settings
            if (settings.model_id, settings.temperature, settings.max_completion_tokens,
                settings.reasoning_effort, settings.structured_output_mode) != (
                self.config.model, self.config.temperature, self.config.max_completion_tokens,
                self.config.reasoning_effort, self.config.structured_output_mode,
            ):
                raise GroqGenerationError("prepared_settings_mismatch")
            prepared_payload = prepare_groq_payload(request, self.config)
            if prepared_payload.body != payload.body or prepared_payload.payload_identity != payload.payload_identity:
                raise GroqGenerationError("approved_payload_mismatch")
            try:
                accounting = RequestAccounting.model_validate(accounting.model_dump(mode="python"))
            except (AttributeError, TypeError, ValueError) as exc:
                raise GroqGenerationError("invalid_request_accounting") from exc
            digest = accounting_identity(accounting)
            configuration_id = groq_configuration_identity(self.config)
            if (approval._seal is not self._research_scheduler_seal or approval.operation_id == "" or
                    approval.client_id != configuration_id or
                    not approval.consume(scheduler_id=self._research_scheduler_id, client_id=configuration_id,
                        request_identity=request.request_identity, payload_identity=prepared_payload.payload_identity,
                        accounting_digest=digest, reservation_identity=approval.reservation_identity)):
                raise GroqGenerationError("invalid_scheduler_approval")
            content, usage, metadata = await self._request(payload.body, max_retries=0, include_metadata=True)
            if request.response_schema_json is not None:
                try:
                    structured_content = _strict_json_loads(content)
                except (json.JSONDecodeError, TypeError, ValueError):
                    raise GroqGenerationError("invalid_structured_response", outcome="response_unusable",
                        usage=usage, transport=metadata) from None
                if not isinstance(structured_content, dict):
                    raise GroqGenerationError("invalid_structured_response", outcome="response_unusable",
                        usage=usage, transport=metadata)
            return ResearchInferenceResponse(
                request_identity=request.request_identity,
                content=content,
                usage=None if usage is None else {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                },
                transport=metadata,
            )

    async def _request(self, payload: dict[str, Any] | bytes, *, max_retries: int | None = None,
                       include_metadata: bool = False):
        retries = self.config.max_retries if max_retries is None else max_retries
        total_delay = 0.0
        for attempt in range(retries + 1):
            try:
                headers = {"Authorization": f"Bearer {self.config.api_key}", "Accept": "application/json"}
                if isinstance(payload, bytes):
                    response = await self._client.post(ENDPOINT, content=payload, timeout=self.config.timeout_seconds,
                        follow_redirects=False, headers={**headers, "Content-Type": "application/json"})
                else:
                    response = await self._client.post(ENDPOINT, json=payload, timeout=self.config.timeout_seconds,
                        follow_redirects=False, headers=headers)
            except httpx.TimeoutException:
                category = "timeout"
                delay = 0.25 * 2**attempt
            except httpx.TransportError:
                category = "network_error"
                delay = 0.25 * 2**attempt
            else:
                status = response.status_code
                if status == 200:
                    try:
                        content, usage = self._parse(response, strict=include_metadata)
                    except GroqGenerationError as exc:
                        if include_metadata:
                            exc.outcome = "response_unusable"
                            exc.transport = _safe_transport_metadata(response, self.config.model)
                            exc.usage = _usage_if_available(response)
                        raise
                    if include_metadata:
                        return content, usage, _safe_transport_metadata(response, self.config.model)
                    return content, usage
                if status == 401:
                    raise GroqGenerationError("authentication_failed", outcome="provider_rejected",
                        usage=_usage_if_available(response), transport=_safe_transport_metadata(response, self.config.model))
                if status == 403:
                    raise GroqGenerationError("access_denied", outcome="provider_rejected",
                        usage=_usage_if_available(response), transport=_safe_transport_metadata(response, self.config.model))
                if status == 402:
                    raise GroqGenerationError("insufficient_balance", outcome="provider_rejected",
                        usage=_usage_if_available(response), transport=_safe_transport_metadata(response, self.config.model))
                if status == 404:
                    raise GroqGenerationError("model_unavailable", outcome="provider_rejected",
                        usage=_usage_if_available(response), transport=_safe_transport_metadata(response, self.config.model))
                if status == 429:
                    category = "rate_limited"
                    cooldown = _retry_after_seconds(response.headers.get("Retry-After"))
                    delay = cooldown
                    if delay is None:
                        delay = 0.25 * 2**attempt
                    if include_metadata:
                        raise GroqGenerationError(category, outcome="rate_limited",
                            usage=_usage_if_available(response), transport=_safe_transport_metadata(response, self.config.model),
                            cooldown_seconds=cooldown, diagnostics=_safe_diagnostics(response))
                elif 500 <= status <= 599:
                    category = "server_error"
                    cooldown = _retry_after_seconds(response.headers.get("Retry-After")) if status == 503 else None
                    delay = cooldown
                    if delay is None:
                        delay = 0.25 * 2**attempt
                    if include_metadata and attempt >= retries:
                        raise GroqGenerationError(category, outcome="outcome_unknown",
                            usage=_usage_if_available(response), transport=_safe_transport_metadata(response, self.config.model),
                            cooldown_seconds=cooldown, diagnostics=_safe_diagnostics(response))
                else:
                    raise GroqGenerationError("request_rejected", outcome="provider_rejected",
                        usage=_usage_if_available(response), transport=_safe_transport_metadata(response, self.config.model),
                        diagnostics=_safe_diagnostics(response))
            if (attempt >= retries or delay > self.config.max_retry_delay_seconds
                    or total_delay + delay > self.config.max_total_retry_delay_seconds):
                outcome = "outcome_unknown" if category in {"timeout", "network_error", "server_error"} else None
                raise GroqGenerationError(category, outcome=outcome)
            total_delay += delay
            await self._sleep(delay)
        raise GroqGenerationError("retry_exhausted")

    def _parse(self, response: httpx.Response, *, strict: bool = False) -> tuple[str, GroqUsage | None]:
        try:
            payload = _strict_json_loads(response.text) if strict else response.json()
        except (ValueError, UnicodeError):
            raise GroqGenerationError("invalid_response") from None
        if not isinstance(payload, dict):
            raise GroqGenerationError("invalid_response")
        model = payload.get("model")
        if not isinstance(model, str):
            raise GroqGenerationError("invalid_response")
        if model != self.config.model:
            raise GroqGenerationError("model_mismatch")
        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise GroqGenerationError("invalid_response")
        choice = choices[0]
        if "index" in choice and (not isinstance(choice["index"], int) or isinstance(choice["index"], bool)
                                  or choice["index"] != 0):
            raise GroqGenerationError("invalid_response")
        finish = choice.get("finish_reason")
        if finish == "length":
            raise GroqGenerationError("incomplete_response")
        if finish == "content_filter":
            raise GroqGenerationError("content_filtered")
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise GroqGenerationError("invalid_response")
        if message.get("refusal"):
            raise GroqGenerationError("refused")
        if message.get("tool_calls") or message.get("function_call"):
            raise GroqGenerationError("unexpected_tool_call")
        if finish != "stop":
            raise GroqGenerationError("invalid_response")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise GroqGenerationError("invalid_response")
        return content, _usage(payload)
