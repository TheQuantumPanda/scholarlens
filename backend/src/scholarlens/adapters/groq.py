"""Async Groq Chat Completions transport; research validation remains in core."""

from __future__ import annotations

import asyncio
import copy
import math
import os
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx


ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
SUPPORTED_MODELS = frozenset({"openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"})


class GroqGenerationError(Exception):
    """Sanitized failure category; never includes provider or research text."""

    def __init__(self, category: str, *, diagnostics: dict[str, object] | None = None):
        self.category = category
        self.diagnostics = diagnostics or {}
        super().__init__(f"Groq generation {category}.")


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
    return GroqUsage(*values)


class GroqClient:
    """LLMClient implementation; close owned HTTPX clients with async with/aclose."""

    def __init__(self, config: GroqConfig | None = None, *, client: httpx.AsyncClient | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        self.config = config or GroqConfig.from_env()
        self._owned_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(
            timeout=self.config.timeout_seconds, limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        )
        self._sleep = sleep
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

    async def _request(self, payload: dict[str, Any]) -> tuple[str, GroqUsage | None]:
        total_delay = 0.0
        for attempt in range(self.config.max_retries + 1):
            try:
                response = await self._client.post(
                    ENDPOINT, json=payload, timeout=self.config.timeout_seconds,
                    follow_redirects=False,
                    headers={"Authorization": f"Bearer {self.config.api_key}", "Accept": "application/json"},
                )
            except httpx.TimeoutException:
                category = "timeout"
                delay = 0.25 * 2**attempt
            except httpx.TransportError:
                category = "network_error"
                delay = 0.25 * 2**attempt
            else:
                status = response.status_code
                if status == 200:
                    return self._parse(response)
                if status == 401:
                    raise GroqGenerationError("authentication_failed")
                if status == 403:
                    raise GroqGenerationError("access_denied")
                if status == 402:
                    raise GroqGenerationError("insufficient_balance")
                if status == 404:
                    raise GroqGenerationError("model_unavailable")
                if status == 429:
                    category = "rate_limited"
                    delay = _retry_after_seconds(response.headers.get("Retry-After"))
                    if delay is None:
                        delay = 0.25 * 2**attempt
                elif 500 <= status <= 599:
                    category = "server_error"
                    delay = _retry_after_seconds(response.headers.get("Retry-After")) if status == 503 else None
                    if delay is None:
                        delay = 0.25 * 2**attempt
                else:
                    raise GroqGenerationError("request_rejected", diagnostics=_safe_diagnostics(response))
            if (attempt >= self.config.max_retries or delay > self.config.max_retry_delay_seconds
                    or total_delay + delay > self.config.max_total_retry_delay_seconds):
                raise GroqGenerationError(category)
            total_delay += delay
            await self._sleep(delay)
        raise GroqGenerationError("retry_exhausted")

    def _parse(self, response: httpx.Response) -> tuple[str, GroqUsage | None]:
        try:
            payload = response.json()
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
        if finish != "stop":
            raise GroqGenerationError("invalid_response")
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise GroqGenerationError("invalid_response")
        if message.get("refusal"):
            raise GroqGenerationError("refused")
        if message.get("tool_calls") or message.get("function_call"):
            raise GroqGenerationError("unexpected_tool_call")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise GroqGenerationError("invalid_response")
        return content, _usage(payload)
