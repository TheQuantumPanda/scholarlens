"""Deterministic offline request accounting and explicit capacity profiles."""
from __future__ import annotations

import hashlib
import base64
import json
import re

from pydantic import Field, model_validator

from scholarlens.core.evidence import StrictRecord


class PreparedOutboundPayload(StrictRecord):
    payload_version: str = Field(pattern=r"^groq-chat-json-v1$")
    body: bytes = Field(min_length=2)
    payload_identity: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def verify_payload(self):
        if hashlib.sha256(self.body).hexdigest() != self.payload_identity:
            raise ValueError("payload identity does not match exact body bytes")
        return self


class ModelCapabilityProfile(StrictRecord):
    profile_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    supports_images: bool
    context_tokens: int = Field(ge=1)
    max_completion_tokens: int = Field(ge=1)
    max_payload_bytes: int = Field(ge=1)
    max_images: int = Field(ge=0)
    max_image_bytes: int = Field(ge=0)
    max_encoded_image_bytes: int = Field(ge=0)

    @property
    def identity(self) -> str:
        validated = ModelCapabilityProfile.model_validate(self.model_dump(mode="python"))
        raw = json.dumps(validated.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class AccountingPolicy(StrictRecord):
    policy_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    text_chars_per_token: int = Field(ge=1)
    schema_chars_per_token: int = Field(ge=1)
    visual_tokens_per_image: int = Field(ge=0)
    framing_tokens_per_message: int = Field(ge=1)

    @property
    def identity(self) -> str:
        validated = AccountingPolicy.model_validate(self.model_dump(mode="python"))
        raw = json.dumps(validated.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class CapacityExceeded(StrictRecord):
    reasons: tuple[str, ...]


class RequestAccounting(StrictRecord):
    request_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_policy_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    capability_profile_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    serialized_body: bytes = Field(min_length=2)
    payload_bytes: int = Field(ge=2)
    image_count: int = Field(ge=0)
    original_image_bytes: tuple[int, ...]
    encoded_image_bytes: tuple[int, ...]
    estimated_text_tokens: int = Field(ge=0)
    estimated_schema_tokens: int = Field(ge=0)
    estimated_visual_tokens: int = Field(ge=0)
    estimated_framing_tokens: int = Field(ge=0)
    max_completion_reservation: int = Field(ge=1)
    total_token_reservation: int = Field(ge=1)
    capacity_exceeded: tuple[str, ...] = ()

    @model_validator(mode="after")
    def consistent(self):
        if len(self.serialized_body) != self.payload_bytes:
            raise ValueError("payload byte count does not match serialized body")
        if hashlib.sha256(self.serialized_body).hexdigest() != self.payload_identity:
            raise ValueError("payload digest does not match serialized body")
        if self.image_count != len(self.original_image_bytes) or self.image_count != len(self.encoded_image_bytes):
            raise ValueError("image size records must match image count")
        if any(size <= 0 for size in self.original_image_bytes + self.encoded_image_bytes):
            raise ValueError("image byte sizes must be positive")
        estimate = (self.estimated_text_tokens + self.estimated_schema_tokens + self.estimated_visual_tokens +
                    self.estimated_framing_tokens + self.max_completion_reservation)
        if estimate != self.total_token_reservation:
            raise ValueError("total token reservation does not match components")
        return self


def accounting_identity(value: RequestAccounting) -> str:
    value = RequestAccounting.model_validate(value.model_dump(mode="python"))
    raw = json.dumps(value.model_dump(mode="json"), sort_keys=True, separators=(",", ":"),
                     ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def validate_profile(profile: ModelCapabilityProfile) -> ModelCapabilityProfile:
    return ModelCapabilityProfile.model_validate(profile.model_dump(mode="python"))


def validate_policy(policy: AccountingPolicy) -> AccountingPolicy:
    return AccountingPolicy.model_validate(policy.model_dump(mode="python"))


def validate_payload(payload: PreparedOutboundPayload) -> PreparedOutboundPayload:
    return PreparedOutboundPayload.model_validate(payload.model_dump(mode="python"))


def _payload_measurements(payload: PreparedOutboundPayload, profile: ModelCapabilityProfile):
    payload = validate_payload(payload)
    try:
        body = json.loads(payload.body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ValueError("accounting requires valid UTF-8 JSON") from None
    if not isinstance(body, dict):
        raise ValueError("accounting requires a JSON object")
    required = {"model", "messages", "stream", "temperature", "max_completion_tokens",
                "reasoning_effort", "tool_choice"}
    if not required.issubset(body) or set(body).difference(
            required | {"reasoning_format", "include_reasoning", "response_format"}):
        raise ValueError("serialized Groq request fields are invalid")
    if ("reasoning_format" in body) == ("include_reasoning" in body):
        raise ValueError("serialized Groq reasoning settings are invalid")
    if (("reasoning_format" in body and body["reasoning_format"] != "hidden") or
            ("include_reasoning" in body and body["include_reasoning"] is not False)):
        raise ValueError("serialized Groq reasoning settings are invalid")
    temperature = body.get("temperature")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise ValueError("payload temperature is invalid")
    if (not isinstance(body.get("reasoning_effort"), str) or not body["reasoning_effort"].strip() or
            body.get("tool_choice") != "none"):
        raise ValueError("payload provider settings are invalid")
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
    if payload.body != canonical:
        raise ValueError("outbound payload is not canonical JSON")
    model_id = body.get("model")
    if not isinstance(model_id, str) or model_id != profile.model_id:
        raise ValueError("payload model identity does not match expected capability profile")
    completion = body.get("max_completion_tokens")
    if isinstance(completion, bool) or not isinstance(completion, int) or completion < 1:
        raise ValueError("payload completion reservation is invalid")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("payload messages must be a non-empty array")
    text_values: list[str] = []
    image_bytes: list[bytes] = []
    encoded_sizes: list[int] = []
    for message in messages:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError("payload message shape is invalid")
        if message["role"] not in {"system", "user", "assistant"}:
            raise ValueError("payload message role is invalid")
        content = message["content"]
        if not isinstance(content, list) or not content:
            raise ValueError("payload message content must be a non-empty array")
        for item in content:
            if not isinstance(item, dict) or not isinstance(item.get("type"), str):
                raise ValueError("payload content item is invalid")
            if item["type"] == "text" and set(item) == {"type", "text"} and isinstance(item["text"], str):
                text_values.append(item["text"])
            elif item["type"] == "image_url" and set(item) == {"type", "image_url"}:
                image_url = item["image_url"]
                if not isinstance(image_url, dict) or set(image_url) != {"url"} or not isinstance(image_url["url"], str):
                    raise ValueError("image data URI structure is invalid")
                match = re.fullmatch(r"data:(image/png|image/jpeg);base64,([A-Za-z0-9+/]*={0,2})", image_url["url"])
                if match is None:
                    raise ValueError("image data URI structure is invalid")
                media_type, encoded = match.groups()
                try:
                    decoded = base64.b64decode(encoded, validate=True)
                except (ValueError, base64.binascii.Error):
                    raise ValueError("image data URI base64 is invalid") from None
                if not decoded or base64.b64encode(decoded).decode("ascii") != encoded:
                    raise ValueError("image data URI base64 is not canonical")
                if media_type == "image/png" and not decoded.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("PNG data URI does not contain PNG bytes")
                if media_type == "image/jpeg" and not (decoded.startswith(b"\xff\xd8") and decoded.endswith(b"\xff\xd9")):
                    raise ValueError("JPEG data URI does not contain JPEG bytes")
                image_bytes.append(decoded)
                encoded_sizes.append(len(encoded.encode("ascii")))
            else:
                raise ValueError("payload content modality is unsupported or malformed")
    if not isinstance(body.get("stream"), bool) or body["stream"] is not False:
        raise ValueError("payload stream setting is invalid")
    schema = body.get("response_format")
    if schema is not None and (not isinstance(schema, dict) or schema.get("type") != "json_schema" or
            not isinstance(schema.get("json_schema"), dict) or
            not isinstance(schema["json_schema"].get("schema"), dict)):
        raise ValueError("payload structured schema is invalid")
    schema_chars = 0 if schema is None else len(json.dumps(
        schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False))
    return body, model_id, len(messages), completion, image_bytes, encoded_sizes, sum(map(len, text_values)), schema_chars


def account_payload(*, request_identity: str, payload: PreparedOutboundPayload,
                    profile: ModelCapabilityProfile, policy: AccountingPolicy) -> RequestAccounting:
    """Recompute accounting from authoritative serialized payload data and validated profiles."""
    profile = validate_profile(profile)
    policy = validate_policy(policy)
    if not re.fullmatch(r"[0-9a-f]{64}", request_identity):
        raise ValueError("request identity must be a SHA-256 digest")
    payload = validate_payload(payload)
    _body, _model, message_count, completion, image_bytes, encoded_sizes, text_chars, schema_chars = (
        _payload_measurements(payload, profile))
    image_count = len(image_bytes)
    if image_count and policy.visual_tokens_per_image == 0:
        raise ValueError("visual token estimate must be positive for image payloads")
    reasons: list[str] = []
    if completion > profile.max_completion_tokens:
        reasons.append("completion_limit_exceeded")
    if len(payload.body) > profile.max_payload_bytes:
        reasons.append("payload_size_exceeded")
    if image_count and not profile.supports_images:
        reasons.append("images_unsupported")
    if image_count > profile.max_images:
        reasons.append("image_count_exceeded")
    if any(len(data) > profile.max_image_bytes for data in image_bytes):
        reasons.append("image_size_exceeded")
    if any(size > profile.max_encoded_image_bytes for size in encoded_sizes):
        reasons.append("encoded_image_size_exceeded")
    text_tokens = (text_chars + policy.text_chars_per_token - 1) // policy.text_chars_per_token
    schema_tokens = (schema_chars + policy.schema_chars_per_token - 1) // policy.schema_chars_per_token
    visual_tokens = image_count * policy.visual_tokens_per_image
    framing_tokens = message_count * policy.framing_tokens_per_message
    total = text_tokens + schema_tokens + visual_tokens + framing_tokens + completion
    if total > profile.context_tokens:
        reasons.append("context_capacity_exceeded")
    return RequestAccounting(request_identity=request_identity, payload_identity=payload.payload_identity,
        accounting_policy_identity=policy.identity, capability_profile_identity=profile.identity,
        serialized_body=payload.body, payload_bytes=len(payload.body), image_count=image_count,
        original_image_bytes=tuple(len(data) for data in image_bytes), encoded_image_bytes=tuple(encoded_sizes),
        estimated_text_tokens=text_tokens, estimated_schema_tokens=schema_tokens,
        estimated_visual_tokens=visual_tokens, estimated_framing_tokens=framing_tokens,
        max_completion_reservation=completion, total_token_reservation=total, capacity_exceeded=tuple(reasons))


def verify_accounting(*, request_identity: str, payload: PreparedOutboundPayload,
                      profile: ModelCapabilityProfile, policy: AccountingPolicy,
                      accounting: RequestAccounting) -> RequestAccounting:
    """Recompute every accounting field; stored hashes and self-consistency are insufficient."""
    try:
        accounting = RequestAccounting.model_validate(accounting.model_dump(mode="python"))
        expected = account_payload(request_identity=request_identity, payload=payload, profile=profile, policy=policy)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("request accounting failed authoritative verification") from exc
    if accounting.model_dump(mode="python") != expected.model_dump(mode="python"):
        raise ValueError("request accounting differs from authoritative recomputation")
    return expected
