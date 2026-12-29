"""Additive SQLite persistence contracts for research operations and immutable outputs."""
from __future__ import annotations

import base64
import ctypes
import errno
import hashlib
import json
import math
import os
import sqlite3
import types
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Callable, Literal, Sequence, Union, get_args, get_origin

from pydantic import Field, model_validator
from pydantic import ValidationError as PydanticValidationError

from scholarlens.core.accounting import PreparedOutboundPayload, RequestAccounting, accounting_identity
from scholarlens.core.evaluation_inference import PilotBudgetConflictError
from scholarlens.core.evidence import AssetReference, StrictRecord
from scholarlens.core.inference import (InferenceTransportMetadata, InferenceUsage, PreparedInferenceRequest,
    ResearchInferenceResponse)
from scholarlens.core.research_evidence import PreparedEvidenceManifest, compute_manifest_identity, validate_prepared_manifest
from scholarlens.core.research_scheduler import StagePermission, manifest_permissions
from scholarlens.storage.repository import LocalRepository, NotFoundError, OwnershipError, PersistenceValidationError


class ResearchPersistenceError(RuntimeError):
    """Base error for the durable research storage boundary."""


class ResearchPersistenceConflict(ResearchPersistenceError):
    """An immutable identity already exists with incompatible content."""


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _process_is_alive(process_id: int) -> bool:
    """Return false only when the OS positively reports that a PID is absent."""
    if process_id <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) is not a portable probe on Windows. Query process
        # status without requesting terminate rights; ambiguous failures fail closed.
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel32.OpenProcess
        open_process.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        open_process.restype = wintypes.HANDLE
        get_exit_code = kernel32.GetExitCodeProcess
        get_exit_code.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        get_exit_code.restype = wintypes.BOOL
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = (wintypes.HANDLE,)
        close_handle.restype = wintypes.BOOL
        handle = open_process(0x1000, False, process_id)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() not in {87, 1168}  # INVALID_PARAMETER / NOT_FOUND
        try:
            exit_code = wintypes.DWORD()
            return not get_exit_code(handle, ctypes.byref(exit_code)) or exit_code.value == 259  # STILL_ACTIVE
        finally:
            close_handle(handle)
    try:
        os.kill(process_id, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        # ESRCH is portable; all ambiguous platform errors fail closed.
        return exc.errno != errno.ESRCH


def _check_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("durable timestamps must be timezone-aware UTC values")
    return value.astimezone(timezone.utc)


def _timestamp(value: datetime) -> str:
    return _check_utc(value).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _parse_timestamp(value: str) -> datetime:
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        raise ValueError("persisted timestamp is not ISO-8601") from None
    return _check_utc(result)


def _computed_identity(value: StrictRecord, field: str) -> str:
    payload = value.model_dump(mode="json", exclude={field})
    # Optional workflow bindings were added after v8. Preserve identities of old
    # standalone authorizations whose serialized records have no such bindings.
    if isinstance(value, ResearchAuthorizationContract):
        payload = {key: item for key, item in payload.items()
            if key not in {"workflow_id", "workflow_reservation_id", "workflow_role"} or item is not None}
    return _sha256(_canonical(payload).encode("utf-8"))


def _build_identity_contract(model_type, field: str, values: dict):
    provisional = model_type.model_construct(**(values | {field: "0" * 64}))
    values = {**values, field: _computed_identity(provisional, field)}
    return model_type.model_validate(values)


class ResearchAuthorizationContract(StrictRecord):
    contract_version: Literal["research-authorization-v1"] = "research-authorization-v1"
    workspace_id: str = Field(min_length=1)
    authorization_id: str = Field(min_length=1)
    authorization_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    purpose: str = Field(min_length=1)
    workflow_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    workflow_reservation_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    workflow_role: Literal["grounded_generation", "claim_verification", "relationship_verification"] | None = None
    paper_ids: tuple[str, ...] = Field(min_length=1, max_length=5)
    permitted_evidence_ids: tuple[str, ...] = Field(min_length=1)
    permitted_representations: tuple[str, ...] = Field(min_length=1)
    permitted_caption_relationships: tuple[str, ...] = ()
    stages: tuple[StagePermission, ...] = Field(min_length=1)
    max_request_attempts: int = Field(ge=1)
    max_reserved_tokens: int = Field(ge=1)
    consent_receipt_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    issued_at_utc: datetime
    expires_at_utc: datetime

    @classmethod
    def build(cls, **values):
        return _build_identity_contract(cls, "authorization_identity", values)

    @model_validator(mode="after")
    def validate_contract(self):
        _check_utc(self.issued_at_utc)
        _check_utc(self.expires_at_utc)
        if self.expires_at_utc <= self.issued_at_utc:
            raise ValueError("authorization expiry must follow its issue time")
        if (self.workflow_id is None) != (self.workflow_reservation_id is None) or (self.workflow_id is None) != (self.workflow_role is None):
            raise ValueError("workflow authorization requires a complete ledger binding")
        if self.authorization_identity != _computed_identity(self, "authorization_identity"):
            raise ValueError("authorization contract identity mismatch")
        for values in (self.paper_ids, self.permitted_evidence_ids, self.permitted_representations,
                       self.permitted_caption_relationships):
            if len(values) != len(set(values)):
                raise ValueError("authorization contract contains duplicate permissions")
        return self


class ResearchOperationContract(StrictRecord):
    contract_version: Literal["research-operation-v1"] = "research-operation-v1"
    workspace_id: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    operation_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    authorization_id: str = Field(min_length=1)
    manifest_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    created_at_utc: datetime

    @classmethod
    def build(cls, **values):
        return _build_identity_contract(cls, "operation_identity", values)

    @model_validator(mode="after")
    def validate_contract(self):
        _check_utc(self.created_at_utc)
        if self.operation_identity != _computed_identity(self, "operation_identity"):
            raise ValueError("operation contract identity mismatch")
        return self


class ResearchOperationState(StrictRecord):
    workspace_id: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    state: Literal["authorized", "queued", "in_flight", "cancel_requested", "revocation_requested",
                   "cancelled", "revoked", "expired", "outcome_unknown", "completed", "failed"]
    request_attempts: int = Field(ge=0)
    reserved_tokens: int = Field(ge=0)
    state_version: int = Field(ge=1)
    updated_at_utc: datetime
    cancellation_requested: bool = False
    revocation_requested: bool = False

    @model_validator(mode="after")
    def validate_clock(self):
        _check_utc(self.updated_at_utc)
        return self


class ResearchStageContract(StrictRecord):
    contract_version: Literal["research-stage-v1"] = "research-stage-v1"
    workspace_id: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    stage_id: str = Field(min_length=1)
    stage_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    capability_profile_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_policy_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    stage_permission: StagePermission
    created_at_utc: datetime

    @classmethod
    def build(cls, **values):
        return _build_identity_contract(cls, "stage_identity", values)

    @model_validator(mode="after")
    def validate_contract(self):
        _check_utc(self.created_at_utc)
        if (self.stage_permission.model_configuration_identity != self.configuration_identity or
                self.stage_permission.capability_profile_identity != self.capability_profile_identity or
                self.stage_permission.accounting_policy_identity != self.accounting_policy_identity):
            raise ValueError("stage identities do not match its authorized stage permission")
        if self.stage_identity != _computed_identity(self, "stage_identity"):
            raise ValueError("stage contract identity mismatch")
        return self


class ResearchStageState(StrictRecord):
    workspace_id: str
    operation_id: str
    stage_id: str
    state: Literal["pending", "in_flight", "completed", "failed", "skipped", "outcome_unknown"]
    state_version: int = Field(ge=1)
    updated_at_utc: datetime

    @model_validator(mode="after")
    def validate_clock(self):
        _check_utc(self.updated_at_utc)
        return self


class ResearchAttemptContract(StrictRecord):
    contract_version: Literal["research-attempt-v1"] = "research-attempt-v1"
    workspace_id: str = Field(min_length=1)
    attempt_id: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    stage_id: str = Field(min_length=1)
    attempt_number: int = Field(gt=0)
    request_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    payload_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    accounting_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    estimated_reserved_tokens: int = Field(gt=0)
    started_at_utc: datetime

    @model_validator(mode="after")
    def validate_clock(self):
        _check_utc(self.started_at_utc)
        return self


class ResearchAttemptOutcome(StrictRecord):
    contract_version: Literal["research-attempt-outcome-v1"] = "research-attempt-outcome-v1"
    workspace_id: str = Field(min_length=1)
    attempt_id: str = Field(min_length=1)
    outcome: Literal["provider_rejected", "rate_limited", "response_unusable", "succeeded", "outcome_unknown"]
    provider_usage: InferenceUsage | None = None
    transport: InferenceTransportMetadata | None = None
    failure_category: str | None = None
    completed_at_utc: datetime

    @model_validator(mode="after")
    def validate_clock(self):
        _check_utc(self.completed_at_utc)
        return self


CLAIM_VERIFICATION_PERSISTENCE_FORMAT_VERSION = "claim-verification-persistence-v1"
RELATIONSHIP_VERIFICATION_PERSISTENCE_FORMAT_VERSION = "relationship-verification-persistence-v1"


def _is_claim_verification_result(result: ResearchResultContract) -> bool:
    payload = result.result
    return result.stage_id.startswith("verification_batch_") or (
        isinstance(payload, dict)
        and str(payload.get("contract_version", "")).startswith("claim-verification-verdict-")
    )


def _require_supported_claim_verification_format(result: ResearchResultContract) -> None:
    if (
        not isinstance(result.result, dict)
        or result.result.get("persistence_format_version") != CLAIM_VERIFICATION_PERSISTENCE_FORMAT_VERSION
    ):
        raise PersistenceValidationError(
            "unsupported verification persistence format; incompatible intermediate verification records "
            "cannot qualify as supported premises"
        )


def _is_relationship_verification_result(result: ResearchResultContract) -> bool:
    payload = result.result
    return result.stage_id.startswith("relationship_batch_") or (
        isinstance(payload, dict)
        and str(payload.get("contract_version", "")).startswith("relationship-verification-assessment-")
    )


def _require_supported_relationship_verification_format(result: ResearchResultContract) -> None:
    if (
        not isinstance(result.result, dict)
        or result.result.get("persistence_format_version") != RELATIONSHIP_VERIFICATION_PERSISTENCE_FORMAT_VERSION
        or result.result.get("verdict") != "supported"
        or result.result.get("withheld") is not False
        or result.result.get("eligible_supported") is not True
    ):
        raise PersistenceValidationError(
            "unsupported or withheld relationship verification result cannot qualify for verified finalization"
        )


class ResearchResultContract(StrictRecord):
    contract_version: Literal["research-result-v1"] = "research-result-v1"
    workspace_id: str = Field(min_length=1)
    result_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    operation_id: str = Field(min_length=1)
    stage_id: str = Field(min_length=1)
    manifest_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    transport_outcome: Literal["not_dispatched", "succeeded", "rejected", "unknown"]
    application_validation: Literal["not_started", "valid", "invalid"]
    semantic_verification: Literal["not_requested", "pending", "supported", "unsupported", "insufficient", "unverified"]
    result: object
    created_at_utc: datetime

    @classmethod
    def build(cls, **values):
        return _build_identity_contract(cls, "result_id", values)

    @model_validator(mode="after")
    def validate_identity(self):
        _check_utc(self.created_at_utc)
        if self.result_id != _computed_identity(self, "result_id"):
            raise ValueError("research result identity mismatch")
        return self


class ResearchResultProvenance(StrictRecord):
    contract_version: Literal["research-result-provenance-v1"] = "research-result-provenance-v1"
    workspace_id: str = Field(min_length=1)
    result_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    operation_id: str = Field(min_length=1)
    stage_id: str = Field(min_length=1)
    kind: Literal["local", "inference_attempt"]
    attempt_id: str | None = None
    provenance_identity: str = Field(pattern=r"^[0-9a-f]{64}$")

    @classmethod
    def build(cls, **values):
        identity = _sha256(_canonical({"contract_version": "research-result-provenance-v1",
            **{key: value for key, value in values.items() if key != "provenance_identity"}}).encode("utf-8"))
        return cls.model_validate(values | {"provenance_identity": identity})

    @model_validator(mode="after")
    def validate_provenance(self):
        if (self.kind == "local") != (self.attempt_id is None):
            raise ValueError("result provenance kind and attempt identity disagree")
        expected = _sha256(_canonical({"contract_version": self.contract_version,
            "workspace_id": self.workspace_id, "result_id": self.result_id,
            "operation_id": self.operation_id, "stage_id": self.stage_id,
            "kind": self.kind, "attempt_id": self.attempt_id}).encode("utf-8"))
        if self.provenance_identity != expected:
            raise ValueError("result provenance identity mismatch")
        return self


class ResearchResultDependency(StrictRecord):
    workspace_id: str = Field(min_length=1)
    result_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    dependency_number: int = Field(ge=0)
    dependency_kind: Literal["result", "manifest", "evidence"]
    dependency_role: Literal["prerequisite", "candidate_input", "required_premise", "coverage_record"] = "prerequisite"
    target_result_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    manifest_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    snapshot_id: str | None = None
    evidence_id: str | None = None
    dependency_identity: str = Field(min_length=1)

    @classmethod
    def build(cls, **values):
        provisional = cls.model_construct(**(values | {"dependency_identity": "0"}))
        identity = cls._computed_dependency_identity(provisional)
        return cls.model_validate(values | {"dependency_identity": identity})

    @staticmethod
    def _computed_dependency_identity(value: "ResearchResultDependency") -> str:
        payload = value.model_dump(mode="json", exclude={"dependency_identity"})
        if value.dependency_role == "prerequisite":
            # Keep pre-v9 dependency identities readable without a schema migration.
            payload.pop("dependency_role", None)
        digest = _sha256(_canonical(payload).encode("utf-8"))
        return digest if value.dependency_role == "prerequisite" else f"{value.dependency_role}:{digest}"

    @model_validator(mode="after")
    def validate_target(self):
        expected = {
            "result": (self.target_result_id is not None and self.manifest_id is None and
                       self.snapshot_id is None and self.evidence_id is None),
            "manifest": (self.target_result_id is None and self.manifest_id is not None and
                         self.snapshot_id is None and self.evidence_id is None),
            "evidence": (self.target_result_id is None and self.manifest_id is None and
                         self.snapshot_id is not None and self.evidence_id is not None),
        }
        if not expected[self.dependency_kind]:
            raise ValueError("result dependency target does not match its kind")
        if self.dependency_kind != "result" and self.dependency_role != "prerequisite":
            raise ValueError("semantic dependency roles apply only to result dependencies")
        identity = self._computed_dependency_identity(self)
        if self.dependency_identity != identity:
            raise ValueError("result dependency identity does not bind its target")
        return self


ResearchResultEligibility = Literal["valid", "verification_candidate", "verified_finalization"]


class ResearchCacheContract(StrictRecord):
    contract_version: Literal["research-cache-v1"] = "research-cache-v1"
    workspace_id: str = Field(min_length=1)
    cache_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    configuration_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    cache: object
    created_at_utc: datetime
    expires_at_utc: datetime | None = None
    workflow_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    prompt_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    schema_identity: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    source_snapshot_ids: tuple[str, ...] = ()
    manifest_ids: tuple[str, ...] = ()
    index_ids: tuple[str, ...] = ()
    index_bindings: tuple[tuple[str, str, str], ...] = ()

    @staticmethod
    def _identity_payload(values: dict) -> dict:
        result = {"contract_version": "research-cache-v1",
            "configuration_identity": values["configuration_identity"], "input_identity": values["input_identity"]}
        optional = ("workflow_identity", "prompt_identity", "schema_identity", "source_snapshot_ids", "manifest_ids", "index_ids", "index_bindings")
        extras = {key: values.get(key) for key in optional
            if values.get(key) is not None and values.get(key) != () and values.get(key) != []}
        if extras:
            result["eligibility"] = extras
        return result

    @classmethod
    def build(cls, **values):
        identity = _sha256(_canonical(cls._identity_payload(values)).encode("utf-8"))
        return cls.model_validate({**values, "cache_identity": identity})

    @model_validator(mode="after")
    def validate_cache(self):
        _check_utc(self.created_at_utc)
        if self.expires_at_utc is not None:
            _check_utc(self.expires_at_utc)
            if self.expires_at_utc <= self.created_at_utc:
                raise ValueError("cache expiry must follow creation")
        if any(len(values) != len(set(values)) for values in (self.source_snapshot_ids, self.manifest_ids, self.index_ids,
                                                               self.index_bindings)):
            raise ValueError("cache eligibility identities must be unique")
        if any(len(binding) != 3 for binding in self.index_bindings):
            raise ValueError("cache index bindings must identify index, snapshot and configuration")
        expected = _sha256(_canonical(self._identity_payload(self.model_dump(mode="json"))).encode("utf-8"))
        if self.cache_identity != expected:
            raise ValueError("cache identity does not bind configuration and inputs")
        return self


def _to_binary_safe(value: object) -> object:
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="python")
    if isinstance(value, bytes):
        return {"$research_bytes_v2": base64.b64encode(value).decode("ascii")}
    if isinstance(value, datetime):
        return {"$research_datetime_v2": _timestamp(value)}
    if isinstance(value, dict):
        pairs = [[str(key), _to_binary_safe(item)] for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))]
        return {"$research_object_v2": pairs}
    if isinstance(value, (tuple, list)):
        return [_to_binary_safe(item) for item in value]
    return value


def binary_safe_dumps(value: object) -> str:
    """Deterministic JSON encoding for model records that contain arbitrary bytes."""
    return _canonical({"$research_serialization_v2": _to_binary_safe(value)})


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("persisted JSON contains a duplicate key")
        result[key] = value
    return result


def _finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("persisted JSON contains a nonfinite number")
    return value


def _from_legacy_binary_safe(value: object) -> object:
    if isinstance(value, dict):
        if set(value) == {"$binary_base64"}:
            encoded = value["$binary_base64"]
            if not isinstance(encoded, str):
                raise ValueError("binary marker must contain base64 text")
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError):
                raise ValueError("persisted binary content is malformed base64") from None
            if base64.b64encode(raw).decode("ascii") != encoded:
                raise ValueError("persisted binary content is not canonical base64")
            return raw
        return {key: _from_legacy_binary_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_from_legacy_binary_safe(item) for item in value]
    return value


def _from_binary_v2(value: object) -> object:
    if isinstance(value, dict):
        if set(value) == {"$research_bytes_v2"}:
            encoded = value["$research_bytes_v2"]
            if not isinstance(encoded, str):
                raise ValueError("persisted binary marker is invalid")
            raw = base64.b64decode(encoded, validate=True)
            if base64.b64encode(raw).decode("ascii") != encoded:
                raise ValueError("persisted binary marker is noncanonical")
            return raw
        if set(value) == {"$research_datetime_v2"}:
            return _parse_timestamp(value["$research_datetime_v2"])
        if set(value) == {"$research_object_v2"}:
            pairs = value["$research_object_v2"]
            if not isinstance(pairs, list):
                raise ValueError("persisted object marker is malformed")
            result = {}
            for pair in pairs:
                if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str) or pair[0] in result:
                    raise ValueError("persisted object marker contains invalid keys")
                result[pair[0]] = _from_binary_v2(pair[1])
            return result
        raise ValueError("persisted v2 object is missing its explicit object marker")
    if isinstance(value, list):
        return [_from_binary_v2(item) for item in value]
    return value


def binary_safe_loads(raw: str) -> object:
    try:
        parsed = json.loads(raw, object_pairs_hook=_reject_duplicates, parse_float=_finite_float,
                            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(
                                f"persisted JSON contains {value}")))
    except (json.JSONDecodeError, UnicodeError, TypeError, ValueError) as exc:
        raise PersistenceValidationError("persisted JSON is malformed") from exc
    try:
        if isinstance(parsed, dict) and set(parsed) == {"$research_serialization_v2"}:
            return _from_binary_v2(parsed["$research_serialization_v2"])
        # v1 reader retained for databases written before this correction.
        return _from_legacy_binary_safe(parsed)
    except (ValueError, TypeError) as exc:
        raise PersistenceValidationError("persisted binary content is malformed") from exc


def deserialize_binary_record(raw: str, model_type):
    try:
        return model_type.model_validate(_normalize_for_model(binary_safe_loads(raw), model_type))
    except (PydanticValidationError, TypeError, ValueError) as exc:
        raise PersistenceValidationError("persisted contract is malformed") from exc


def _revalidate_record(value, model_type):
    return deserialize_binary_record(binary_safe_dumps(value), model_type)


def _normalize_for_model(value: object, model_type):
    """Apply strict Python tuple/datetime values according to the contract annotations."""
    if not isinstance(value, dict) or not hasattr(model_type, "model_fields"):
        return value
    normalized = dict(value)
    for name, field in model_type.model_fields.items():
        if name in normalized:
            normalized[name] = _normalize_typed_value(normalized[name], field.annotation)
    return normalized


def _normalize_typed_value(value: object, annotation):
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated and args:
        return _normalize_typed_value(value, args[0])
    if annotation is datetime and isinstance(value, str):
        return _parse_timestamp(value)
    if origin in (types.UnionType, Union):
        if isinstance(value, dict):
            for option in args:
                if isinstance(option, type) and hasattr(option, "model_fields"):
                    for field_name, model_field in option.model_fields.items():
                        if get_origin(model_field.annotation) is Literal and value.get(field_name) in get_args(model_field.annotation):
                            return _normalize_for_model(value, option)
        for option in args:
            if option is type(None) and value is None:
                return None
            if option is not type(None):
                try:
                    return _normalize_typed_value(value, option)
                except (TypeError, ValueError):
                    continue
        return value
    if origin is tuple and isinstance(value, (tuple, list)):
        item_type = args[0] if args else object
        return tuple(_normalize_typed_value(item, item_type) for item in value)
    if origin is list and isinstance(value, list):
        item_type = args[0] if args else object
        return [_normalize_typed_value(item, item_type) for item in value]
    if origin is dict and isinstance(value, dict):
        item_type = args[1] if len(args) > 1 else object
        return {key: _normalize_typed_value(item, item_type) for key, item in value.items()}
    if isinstance(annotation, type) and hasattr(annotation, "model_fields"):
        return _normalize_for_model(value, annotation)
    return value


def _manifest_storage_payload(manifest: PreparedEvidenceManifest) -> str:
    manifest = validate_prepared_manifest(manifest)
    body = manifest.model_dump(mode="python")
    refs = []
    for index, representation in enumerate(body["representations"]):
        if representation["asset_bytes"] is not None:
            refs.append({"index": index, "asset_id": representation["asset_id"],
                "content_sha256": representation["content_sha256"], "media_type": representation["media_type"],
                "evidence_id": representation["evidence_id"]})
            representation["asset_bytes"] = None
    return binary_safe_dumps({"storage_version": "research-manifest-asset-ref-v1",
                              "manifest": body, "asset_refs": refs})


def _request_storage_payload(request: PreparedInferenceRequest, manifest: PreparedEvidenceManifest) -> str:
    request = PreparedInferenceRequest.model_validate(request.model_dump(mode="python"))
    manifest = validate_prepared_manifest(manifest)
    if request.manifest_id != manifest.manifest_id:
        raise ValueError("request does not reference the supplied manifest")
    body = request.model_dump(mode="python")
    aliases = {entry.alias: entry.evidence_id for entry in manifest.aliases}
    reps = {(rep.evidence_id, rep.modality): rep for rep in manifest.representations}
    for message in body["messages"]:
        for part in message["content"]:
            if part["kind"] == "evidence_image":
                evidence_id = aliases.get(part["alias"])
                representation = reps.get((evidence_id, "image"))
                if representation is None or part["data"] != representation.asset_bytes:
                    raise ValueError("request image does not match its canonical manifest representation")
                part["data"] = {"$manifest_asset": representation.asset_id,
                    "content_sha256": representation.content_sha256, "evidence_id": evidence_id}
    return binary_safe_dumps({"storage_version": "prepared-inference-manifest-ref-v1",
                              "request": body})


def _accounting_storage_payload(accounting: RequestAccounting) -> str:
    accounting = RequestAccounting.model_validate(accounting.model_dump(mode="python"))
    body = accounting.model_dump(mode="python")
    body["serialized_body"] = {"$payload_identity": accounting.payload_identity}
    return binary_safe_dumps({"storage_version": "request-accounting-payload-ref-v1",
                              "accounting": body})


class ResearchPersistence:
    """Research records sharing LocalRepository's SQLite and snapshot asset ownership."""

    def __init__(self, repository: LocalRepository) -> None:
        self.repository = repository
        self.database = repository.database

    def create_verified_workflow(self, workflow) -> None:
        """Persist a versioned orchestration identity and its independent budget ceilings."""
        body = workflow.model_dump(mode="json")
        workspace_id, workflow_id = workflow.workspace_id, workflow.workflow_id
        now = _timestamp(datetime.now(timezone.utc))
        with self.database.transaction() as connection:
            self.repository._require_workspace(connection, workspace_id)
            papers = connection.execute("SELECT paper_id FROM documents WHERE workspace_id=?", (workspace_id,)).fetchall()
            owned = {row[0] for row in papers}
            if not set(workflow.paper_ids).issubset(owned):
                raise OwnershipError("verified workflow paper scope is not owned by its workspace")
            try:
                connection.execute("INSERT INTO research_workflows(workspace_id,workflow_id,contract_version,workflow_type,workflow_json,state,token_ceiling,request_ceiling,created_at_utc,updated_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (workspace_id, workflow_id, workflow.contract_version, workflow.workflow_type, _canonical(body),
                     "active", workflow.token_ceiling, workflow.request_ceiling, now, now))
            except sqlite3.IntegrityError as exc:
                row = connection.execute("SELECT workflow_json FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                    (workspace_id, workflow_id)).fetchone()
                if row is None or row["workflow_json"] != _canonical(body):
                    raise ResearchPersistenceConflict("verified workflow identity conflicts with durable content") from exc

    @staticmethod
    def _validate_synthesis_logical_ownership_in_tx(connection: sqlite3.Connection, *,
            workspace_id: str, workflow_id: str, role: str,
            stage_bindings: tuple[dict, ...], exclude_reservation_id: str | None = None) -> None:
        """Reject synthesis reservations that overlap durable, still-protected work.

        The caller owns the transaction. Released reservations are evaluated one
        stage at a time because their attempted stages remain consumed while
        safely released, unattempted stages may be explicitly reserved again.
        """
        workflow = connection.execute(
            "SELECT workflow_type FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
            (workspace_id, workflow_id)).fetchone()
        if workflow is None or workflow["workflow_type"] != "research_synthesis":
            return
        if role == "grounded_generation":
            parent = connection.execute(
                "SELECT 1 FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? AND role='grounded_parent' LIMIT 1",
                (workspace_id, workflow_id)).fetchone()
            if parent is not None:
                raise ResearchPersistenceConflict("synthesis workflow already has a grounded parent")

        reservations = connection.execute(
            "SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND role=? AND association_kind='new_execution' ORDER BY reservation_id",
            (workspace_id, workflow_id, role)).fetchall()
        requested = {}
        for binding in stage_bindings:
            stage_id = binding.get("stage_id")
            ids = binding.get("candidate_ids", ())
            if not isinstance(stage_id, str) or not stage_id or not isinstance(ids, (tuple, list)):
                raise PersistenceValidationError("synthesis ownership stage binding is malformed")
            if role in {"claim_verification", "relationship_verification"} and not ids:
                raise PersistenceValidationError("synthesis verification stage requires candidate membership")
            if role in {"claim_verification", "relationship_verification"}:
                for candidate_id in ids:
                    if (not isinstance(candidate_id, str) or len(candidate_id) != 64 or
                            any(char not in "0123456789abcdef" for char in candidate_id)):
                        raise PersistenceValidationError("synthesis candidate identity is malformed")
                    if candidate_id in requested:
                        raise PersistenceValidationError("synthesis candidate is bound to multiple stages")
                    requested.setdefault(candidate_id, stage_id)
                    if role == "relationship_verification":
                        registered = connection.execute(
                            "SELECT candidate_json FROM research_workflow_relationship_candidates "
                            "WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
                            (workspace_id, workflow_id, candidate_id)).fetchone()
                        if registered is None:
                            raise PersistenceValidationError(
                                "synthesis relationship candidate is not registered to this workflow")
                        try:
                            registered_body = json.loads(registered["candidate_json"])
                        except (TypeError, json.JSONDecodeError) as exc:
                            raise PersistenceValidationError(
                                "synthesis relationship candidate registration is malformed") from exc
                        if (not isinstance(registered_body, dict) or
                                registered_body.get("candidate_id") != candidate_id):
                            raise PersistenceValidationError(
                                "synthesis relationship candidate registration identity disagrees")

        for reservation in reservations:
            if reservation["reservation_id"] == exclude_reservation_id:
                continue
            try:
                bindings = json.loads(reservation["stage_bindings_json"])
                if not isinstance(bindings, list):
                    raise ValueError
                stage_ids = [item["stage_id"] for item in bindings]
                if (len(stage_ids) != len(set(stage_ids)) or
                        any(not isinstance(item, dict) or not isinstance(item.get("stage_id"), str)
                            for item in bindings)):
                    raise ValueError
                attempted_rows = connection.execute(
                    "SELECT wa.stage_id,wa.outcome,a.operation_id,a.stage_id AS attempt_stage_id FROM research_workflow_attempts wa "
                    "JOIN research_attempts a ON a.workspace_id=wa.workspace_id AND a.attempt_id=wa.attempt_id "
                    "WHERE wa.workspace_id=? AND wa.workflow_id=? AND wa.reservation_id=?",
                    (workspace_id, workflow_id, reservation["reservation_id"])).fetchall()
                attempted = {item["stage_id"] for item in attempted_rows}
                if (not attempted.issubset(set(stage_ids)) or any(
                        reservation["operation_id"] != item["operation_id"] or
                        item["stage_id"] != item["attempt_stage_id"] for item in attempted_rows)):
                    raise ValueError
                operation_stages = {}
                if reservation["operation_id"] is not None:
                    operation_stages = {item["stage_id"]: item["state"] for item in connection.execute(
                        "SELECT stage_id,state FROM research_stage_state WHERE workspace_id=? AND operation_id=?",
                        (workspace_id, reservation["operation_id"])).fetchall()}
                    if not set(operation_stages).issubset(set(stage_ids)):
                        raise ValueError
                    if reservation["state"] == "released" and not set(stage_ids).issubset(set(operation_stages)):
                        raise ValueError
                associations = connection.execute(
                    "SELECT wr.role,wr.result_id,wr.operation_id,wr.association_kind,rr.operation_id AS result_operation_id,rr.stage_id "
                    "FROM research_workflow_results wr LEFT JOIN research_results rr "
                    "ON rr.workspace_id=wr.workspace_id AND rr.result_id=wr.result_id "
                    "WHERE wr.workspace_id=? AND wr.workflow_id=? AND wr.reservation_id=?",
                    (workspace_id, workflow_id, reservation["reservation_id"])).fetchall()
                if any(item["operation_id"] != reservation["operation_id"] for item in associations
                        if item["association_kind"] == "new_execution"):
                    raise ValueError
                if any(item["result_operation_id"] != item["operation_id"] for item in associations
                        if item["association_kind"] == "new_execution"):
                    raise ValueError
                associated_stages = {item["stage_id"] for item in associations}
                if None in associated_stages or not associated_stages.issubset(set(stage_ids)):
                    raise ValueError
                if reservation["state"] not in {"reserved", "attached", "released", "completed", "unknown"}:
                    raise ValueError
                if reservation["state"] == "released" and (reservation["operation_id"] is None and attempted):
                    raise ValueError
                if (reservation["state"] == "released" and reservation["operation_id"] is None
                        and (reservation["tokens_charged"] or reservation["requests_charged"])):
                    raise ValueError
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise PersistenceValidationError("synthesis ownership records are insufficient to establish safe release") from exc

            terminal_stage_states = {"completed", "failed", "cancelled", "revoked"}
            safely_released_stages = set()
            relationship_ids: set[str] = set()
            if reservation["state"] in {"released", "completed"}:
                for binding in bindings:
                    stage_id = binding["stage_id"]
                    if stage_id in attempted:
                        continue
                    if reservation["operation_id"] is None and reservation["state"] == "released":
                        safely_released_stages.add(stage_id)
                    elif operation_stages.get(stage_id) in terminal_stage_states | {"skipped"}:
                        safely_released_stages.add(stage_id)
            if role == "grounded_generation":
                stage_protected = (bool(attempted) or bool(associations) or any(
                    binding["stage_id"] not in safely_released_stages
                    for binding in bindings))
                if stage_protected:
                    raise ResearchPersistenceConflict("synthesis grounded generation is already owned or attempted")
                continue

            for binding in bindings:
                stage_id = binding["stage_id"]
                ids = binding.get("candidate_ids", ())
                if (not isinstance(ids, list) or any(not isinstance(item, str) for item in ids) or
                        len(ids) != len(set(ids))):
                    raise PersistenceValidationError("synthesis ownership candidate bindings are malformed")
                if role == "relationship_verification":
                    for candidate_id in ids:
                        if (not isinstance(candidate_id, str) or len(candidate_id) != 64 or
                                any(char not in "0123456789abcdef" for char in candidate_id) or
                                candidate_id in relationship_ids):
                            raise PersistenceValidationError(
                                "synthesis relationship ownership candidate bindings are malformed")
                        registered = connection.execute(
                            "SELECT 1 FROM research_workflow_relationship_candidates "
                            "WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
                            (workspace_id, workflow_id, candidate_id)).fetchone()
                        if registered is None:
                            raise PersistenceValidationError(
                                "synthesis relationship ownership candidate is not registered to this workflow")
                        relationship_ids.add(candidate_id)
                stage_state = operation_stages.get(stage_id)
                safely_released = stage_id in safely_released_stages
                protected = (not safely_released or stage_id in attempted or
                    stage_id in associated_stages or stage_state in {"in_flight", "outcome_unknown"})
                if not protected:
                    continue
                overlap = set(ids).intersection(requested)
                if overlap:
                    raise ResearchPersistenceConflict(
                        f"synthesis {role.removesuffix('_verification')} candidate already has protected ownership")

    def _reserve_verified_workflow_child_in_tx(self, connection: sqlite3.Connection, *, workspace_id: str,
            workflow_id: str, reservation_id: str, role: str, purpose: str, paper_ids: tuple[str, ...],
            papers_json: str, stages_json: str, association_kind: str, historical_result_id: str | None,
            reserved_tokens: int, reserved_requests: int, now: str) -> None:
        workflow = connection.execute("SELECT * FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
            (workspace_id, workflow_id)).fetchone()
        if workflow is None or workflow["state"] not in {"active", "partial"}:
            raise PersistenceValidationError("verified workflow is absent or no longer accepting child work")
        scope = tuple(json.loads(workflow["workflow_json"]).get("paper_ids", ()))
        workflow_body = json.loads(workflow["workflow_json"])
        workflow_type = workflow_body.get("workflow_type")
        expected_contract = {
            ("verified_qa", "grounded_generation"): ("grounded_qa", ("grounded-qa-v1", "grounded-qa-v2")),
            ("verified_analysis", "grounded_generation"): ("structured_analysis", "structured-paper-analysis-v1"),
            ("research_synthesis", "grounded_generation"): ("grounded_synthesis", "grounded-synthesis-v1"),
            ("verified_qa", "claim_verification"): ("claim_verification", "multimodal-claim-verification-v1"),
            ("verified_analysis", "claim_verification"): ("claim_verification", "multimodal-claim-verification-v1"),
            ("research_synthesis", "claim_verification"): ("claim_verification", "multimodal-claim-verification-v1"),
            ("verified_qa", "relationship_verification"): ("relationship_verification", "multimodal-relationship-plan-v2"),
            ("verified_analysis", "relationship_verification"): ("relationship_verification", "multimodal-relationship-plan-v2"),
            ("research_synthesis", "relationship_verification"): ("relationship_verification", "multimodal-relationship-plan-v2"),
        }.get((workflow_type, role))
        expected_purpose_prefix = {
            ("verified_qa", "grounded_generation"): "grounded_qa:v1:",
            ("verified_analysis", "grounded_generation"): "structured_analysis:",
            ("research_synthesis", "grounded_generation"): "grounded_synthesis:v1:",
            ("verified_qa", "claim_verification"): "claim_verification:v1:",
            ("verified_analysis", "claim_verification"): "claim_verification:v1:",
            ("research_synthesis", "claim_verification"): "claim_verification:v1:",
            ("verified_qa", "relationship_verification"): "relationship_verification:v1:",
            ("verified_analysis", "relationship_verification"): "relationship_verification:v1:",
            ("research_synthesis", "relationship_verification"): "relationship_verification:v1:",
        }.get((workflow_type, role))
        actual_contract = {item.get("name"): item.get("version")
            for item in workflow_body.get("contract_versions", ())}
        expected_version = expected_contract[1] if expected_contract else None
        version_matches = (actual_contract.get(expected_contract[0]) in expected_version
            if isinstance(expected_version, tuple) else actual_contract.get(expected_contract[0]) == expected_version
            if expected_contract else False)
        if (expected_contract is None or not version_matches or
                association_kind == "new_execution" and
                (expected_purpose_prefix is None or not purpose.startswith(expected_purpose_prefix))):
            raise PersistenceValidationError("workflow child role is incompatible with its workflow contract identity")
        if not paper_ids or any(paper not in scope for paper in paper_ids) or tuple(p for p in scope if p in paper_ids) != paper_ids:
            raise OwnershipError("child operation paper scope is outside its workflow")
        if association_kind == "historical_reuse":
            if connection.execute("SELECT 1 FROM research_results WHERE workspace_id=? AND result_id=?",
                    (workspace_id, historical_result_id)).fetchone() is None:
                raise PersistenceValidationError("historical workflow reuse result does not exist in this workspace")
            stages_json = _canonical({"historical_result_id": historical_result_id})
        existing = connection.execute("SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND reservation_id=?",
            (workspace_id, reservation_id)).fetchone()
        if existing is not None:
            expected = (workflow_id, role, association_kind, purpose, papers_json, stages_json,
                reserved_tokens, reserved_requests)
            actual = (existing["workflow_id"], existing["role"], existing["association_kind"],
                existing["purpose"], existing["paper_ids_json"], existing["stage_bindings_json"],
                existing["reserved_tokens"], existing["reserved_requests"])
            if actual != expected:
                raise ResearchPersistenceConflict("workflow reservation identity conflicts with durable content")
            return
        if association_kind == "new_execution":
            self._validate_synthesis_logical_ownership_in_tx(connection,
                workspace_id=workspace_id, workflow_id=workflow_id, role=role,
                stage_bindings=tuple(json.loads(stages_json)))
        if reserved_tokens + workflow["tokens_reserved"] + workflow["tokens_consumed"] > workflow["token_ceiling"] or \
                reserved_requests + workflow["requests_reserved"] + workflow["request_attempts"] > workflow["request_ceiling"] or workflow["budget_overrun"]:
            raise PersistenceValidationError("verified workflow cumulative budget ceiling would be exceeded")
        connection.execute("INSERT INTO research_workflow_reservations(workspace_id,workflow_id,reservation_id,role,association_kind,operation_id,purpose,paper_ids_json,stage_bindings_json,reserved_tokens,reserved_requests,state,created_at_utc,updated_at_utc) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (workspace_id, workflow_id, reservation_id, role, association_kind, None, purpose, papers_json,
             stages_json, reserved_tokens, reserved_requests,
             "reserved" if association_kind == "new_execution" else "completed", now, now))
        if association_kind == "new_execution":
            connection.execute("UPDATE research_workflows SET tokens_reserved=tokens_reserved+?,requests_reserved=requests_reserved+?,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=?",
                (reserved_tokens, reserved_requests, now, workspace_id, workflow_id))

    def reserve_verified_workflow_child(self, *, workspace_id: str, workflow_id: str, reservation_id: str,
            role: str, purpose: str, paper_ids: tuple[str, ...], stage_bindings: tuple[dict, ...],
            association_kind: str = "new_execution", historical_result_id: str | None = None,
            now_utc: datetime | None = None) -> None:
        """Atomically reserve workflow capacity before requesting child-operation consent."""
        now = _timestamp(now_utc or datetime.now(timezone.utc))
        stages_json = _canonical(stage_bindings)
        if association_kind == "historical_reuse":
            if historical_result_id is None or stage_bindings or purpose:
                raise PersistenceValidationError("historical reuse must identify only a persisted result")
            reserved_tokens = reserved_requests = 0
            papers_json = _canonical(paper_ids)
        else:
            if historical_result_id is not None or not purpose or not stage_bindings:
                raise PersistenceValidationError("new workflow operation requires exact purpose and stage bindings")
            if len({item.get("stage_id") for item in stage_bindings}) != len(stage_bindings):
                raise PersistenceValidationError("workflow stage bindings must be unique")
            for item in stage_bindings:
                if not {"stage_id", "request_identity", "payload_identity", "accounting_identity", "reserved_tokens"}.issubset(item) or set(item) - {"stage_id", "request_identity", "payload_identity", "accounting_identity", "reserved_tokens", "candidate_ids"}:
                    raise PersistenceValidationError("workflow stage binding is not an exact accounted request")
                for identity_key in ("request_identity", "payload_identity", "accounting_identity"):
                    if not isinstance(item[identity_key], str) or len(item[identity_key]) != 64:
                        raise PersistenceValidationError("workflow stage binding identity is malformed")
                if not isinstance(item["reserved_tokens"], int) or item["reserved_tokens"] < 1:
                    raise PersistenceValidationError("workflow stage reservation must be positive")
                if not isinstance(item.get("candidate_ids", []), (tuple, list)) or len(set(item.get("candidate_ids", []))) != len(item.get("candidate_ids", [])):
                    raise PersistenceValidationError("workflow stage candidate bindings must be unique")
            reserved_tokens, reserved_requests = sum(item["reserved_tokens"] for item in stage_bindings), len(stage_bindings)
            papers_json = _canonical(paper_ids)
        if role not in {"grounded_generation", "claim_verification", "relationship_verification"}:
            raise PersistenceValidationError("unknown verified workflow child role")
        allowed_purpose_prefixes = {
            "grounded_generation": ("grounded_qa:v1:", "structured_analysis:", "grounded_synthesis:v1:"),
            "claim_verification": ("claim_verification:v1:",),
            "relationship_verification": ("relationship_verification:v1:",),
        }
        if association_kind == "new_execution" and not purpose.startswith(allowed_purpose_prefixes[role]):
            raise PersistenceValidationError("workflow child purpose is incompatible with its declared role")
        with self.database.transaction() as connection:
            self._reserve_verified_workflow_child_in_tx(connection, workspace_id=workspace_id,
                workflow_id=workflow_id, reservation_id=reservation_id, role=role, purpose=purpose,
                paper_ids=paper_ids, papers_json=papers_json, stages_json=stages_json,
                association_kind=association_kind, historical_result_id=historical_result_id,
                reserved_tokens=reserved_tokens, reserved_requests=reserved_requests, now=now)

    @staticmethod
    def _validated_workflow_body(row: sqlite3.Row, *, workspace_id: str, workflow_id: str) -> dict:
        try:
            body = json.loads(row["workflow_json"])
            if (not isinstance(body, dict) or body.get("workflow_id") != workflow_id or
                    body.get("workspace_id") != workspace_id or
                    body.get("workflow_type") != row["workflow_type"]):
                raise ValueError
            if body.get("original_input") is not None and _sha256(
                    _canonical(body["original_input"]).encode("utf-8")) != body.get("original_input_identity"):
                raise ValueError
            identity_body = {key: body[key] for key in (
                "contract_version", "workflow_type", "workspace_id", "paper_ids",
                "original_input_identity", "contract_versions")}
            if _sha256(_canonical(identity_body).encode("utf-8")) != workflow_id:
                raise ValueError
            return body
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise PersistenceValidationError("verified workflow record does not match its immutable identity") from exc

    def _attach_workflow_authorization(self, connection: sqlite3.Connection,
            authorization: ResearchAuthorizationContract, operation: ResearchOperationContract) -> None:
        if authorization.workflow_id is None:
            return
        if (operation.workspace_id != authorization.workspace_id or
                operation.authorization_id != authorization.authorization_id):
            raise PersistenceValidationError("workflow operation differs from its durable authorization")
        row = connection.execute("SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND reservation_id=?",
            (authorization.workspace_id, authorization.workflow_id, authorization.workflow_reservation_id)).fetchone()
        if row is None or row["association_kind"] != "new_execution" or row["state"] != "reserved" or row["operation_id"] is not None:
            raise PersistenceValidationError("workflow authorization has no unique live reservation")
        if (row["role"], row["purpose"], tuple(json.loads(row["paper_ids_json"]))) != (
                authorization.workflow_role, authorization.purpose, authorization.paper_ids):
            raise PersistenceValidationError("workflow reservation differs from child authorization scope")
        workflow = connection.execute("SELECT workflow_type,workflow_json,state FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
            (authorization.workspace_id, authorization.workflow_id)).fetchone()
        if workflow is None:
            raise PersistenceValidationError("workflow authorization references a missing workflow")
        workflow_body = self._validated_workflow_body(workflow,
            workspace_id=authorization.workspace_id, workflow_id=authorization.workflow_id)
        if workflow["state"] not in {"active", "partial"}:
            raise PersistenceValidationError("workflow is no longer accepting authorized child work")
        if workflow["workflow_type"] == "research_synthesis":
            role_contract = {
                "grounded_generation": ("grounded_synthesis", "grounded-synthesis-v1", "grounded_synthesis:v1:"),
                "claim_verification": ("claim_verification", "multimodal-claim-verification-v1", "claim_verification:v1:"),
                "relationship_verification": ("relationship_verification", "multimodal-relationship-plan-v2", "relationship_verification:v1:"),
            }.get(authorization.workflow_role)
            versions = {item.get("name"): item.get("version") for item in
                workflow_body.get("contract_versions", ())}
            if (role_contract is None or versions.get(role_contract[0]) != role_contract[1] or
                    not authorization.purpose.startswith(role_contract[2])):
                raise PersistenceValidationError("workflow reservation role is incompatible with synthesis contract")
        bindings = json.loads(row["stage_bindings_json"])
        if not isinstance(bindings, list) or any(not isinstance(item, dict) for item in bindings):
            raise PersistenceValidationError("workflow reservation stage bindings are malformed")
        if workflow["workflow_type"] == "research_synthesis":
            for item in bindings:
                candidates = item.get("candidate_ids", [])
                if (not isinstance(item.get("stage_id"), str) or not item["stage_id"] or
                        any(not isinstance(item.get(key), str) or len(item[key]) != 64 or
                            any(char not in "0123456789abcdef" for char in item[key])
                            for key in ("request_identity", "payload_identity", "accounting_identity")) or
                        not isinstance(item.get("reserved_tokens"), int) or item["reserved_tokens"] < 1 or
                        not isinstance(candidates, list) or
                        any(not isinstance(candidate, str) or len(candidate) != 64 or
                            any(char not in "0123456789abcdef" for char in candidate)
                            for candidate in candidates) or len(candidates) != len(set(candidates)) or
                        authorization.workflow_role == "grounded_generation" and candidates or
                        authorization.workflow_role in {"claim_verification", "relationship_verification"} and
                        not candidates):
                    raise PersistenceValidationError("synthesis reservation stage or candidate binding is malformed")
        expected = {item.get("stage_id"): (item.get("request_identity"), item.get("payload_identity"))
            for item in bindings}
        if len(expected) != len(bindings) or any(not isinstance(item.get("stage_id"), str) or
                not isinstance(item.get("candidate_ids", []), list) or
                len(item.get("candidate_ids", [])) != len(set(item.get("candidate_ids", [])))
                for item in bindings):
            raise PersistenceValidationError("workflow reservation stage bindings are malformed")
        actual = {item.stage: (item.initial_request_identity, item.initial_payload_identity)
            for item in authorization.stages}
        if expected != actual or len(bindings) != authorization.max_request_attempts:
            raise PersistenceValidationError("workflow reservation does not bind the exact authorized request set")
        scope = tuple(workflow_body.get("paper_ids", ()))
        if (not authorization.paper_ids or any(paper not in scope for paper in authorization.paper_ids) or
                tuple(paper for paper in scope if paper in authorization.paper_ids) != authorization.paper_ids):
            raise OwnershipError("child authorization paper scope is outside its workflow")
        self._validate_synthesis_logical_ownership_in_tx(connection,
            workspace_id=authorization.workspace_id, workflow_id=authorization.workflow_id,
            role=authorization.workflow_role, stage_bindings=tuple(bindings),
            exclude_reservation_id=authorization.workflow_reservation_id)
        connection.execute("UPDATE research_workflow_reservations SET operation_id=?,state='attached',updated_at_utc=? WHERE workspace_id=? AND reservation_id=? AND state='reserved' AND operation_id IS NULL",
            (operation.operation_id, _timestamp(datetime.now(timezone.utc)), authorization.workspace_id,
             authorization.workflow_reservation_id))

    def bind_historical_workflow_result(self, *, workspace_id: str, workflow_id: str, reservation_id: str,
            result_id: str, role: str, paper_ids: tuple[str, ...], now_utc: datetime | None = None) -> None:
        reservation_role = {"grounded_parent": "grounded_generation", "analysis_group": "grounded_generation",
            "claim_verification": "claim_verification", "relationship_verification": "relationship_verification"}.get(role)
        if reservation_role is None:
            raise PersistenceValidationError("historical workflow result has an unknown result role")
        if result_id is None:
            raise PersistenceValidationError("historical reuse must identify only a persisted result")
        now = _timestamp(now_utc or datetime.now(timezone.utc))
        papers_json = _canonical(paper_ids)
        with self.database.transaction() as connection:
            workflow_row = connection.execute("SELECT workflow_type FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                (workspace_id, workflow_id)).fetchone()
            if workflow_row is None:
                raise PersistenceValidationError("historical workflow does not exist")
            record = connection.execute("SELECT result_json,operation_id,stage_id,manifest_id,transport_outcome,application_validation,semantic_verification FROM research_results WHERE workspace_id=? AND result_id=?",
                (workspace_id, result_id)).fetchone()
            if record is None:
                raise PersistenceValidationError("historical workflow reuse result does not exist in this workspace")
            result_payload = binary_safe_loads(record["result_json"])
            is_synthesis_result = record["stage_id"] == "grounded_synthesis" or (
                isinstance(result_payload, dict) and result_payload.get("contract_version") == "grounded-synthesis-v1"
            )
            if workflow_row["workflow_type"] == "research_synthesis" and role == "analysis_group":
                raise PersistenceValidationError("research synthesis workflow cannot reuse analysis group parents")
            if workflow_row["workflow_type"] != "research_synthesis" and is_synthesis_result:
                raise PersistenceValidationError("grounded synthesis result can only be reused by a research synthesis workflow")
            if workflow_row["workflow_type"] == "research_synthesis" and role == "grounded_parent":
                if (
                    record["stage_id"] != "grounded_synthesis"
                    or record["semantic_verification"] != "unverified"
                    or not isinstance(result_payload, dict)
                    or result_payload.get("contract_version") != "grounded-synthesis-v1"
                ):
                    raise PersistenceValidationError("historical synthesis parent lacks valid unverified synthesis metadata")
                candidate = result_payload.get("candidate")
                request_input = result_payload.get("request_input")
                if not isinstance(candidate, dict) or not isinstance(request_input, dict):
                    raise PersistenceValidationError("historical synthesis parent lacks candidate or request scope")
                cand_papers = candidate.get("paper_ids")
                req_papers = request_input.get("paper_ids")
                if (
                    not isinstance(cand_papers, (list, tuple))
                    or not isinstance(req_papers, (list, tuple))
                    or not (2 <= len(cand_papers) <= 5)
                    or any(not isinstance(item, str) or not item.strip() for item in cand_papers)
                    or len(set(cand_papers)) != len(cand_papers)
                    or tuple(cand_papers) != tuple(req_papers)
                    or candidate.get("workspace_id") != workspace_id
                    or request_input.get("workspace_id") != workspace_id
                ):
                    raise PersistenceValidationError("historical synthesis parent paper or workspace scope is malformed")
                if not set(cand_papers).issubset(set(paper_ids)):
                    raise OwnershipError("historical result paper scope is outside this workflow")
                if tuple(cand_papers) != tuple(paper_ids):
                    raise PersistenceValidationError("historical synthesis parent paper scope disagrees with workflow scope")
            else:
                declared_scope = result_payload.get("paper_ids", ()) if isinstance(result_payload, dict) else ()
                answer = result_payload.get("answer") if isinstance(result_payload, dict) else None
                if isinstance(answer, dict):
                    declared_scope = answer.get("paper_ids", declared_scope)
                if tuple(declared_scope) and not set(declared_scope).issubset(set(paper_ids)):
                    raise OwnershipError("historical result paper scope is outside this workflow")
            if record["transport_outcome"] != "succeeded" or record["application_validation"] != "valid":
                raise PersistenceValidationError("historical workflow reuse requires a valid completed result")
            self._reserve_verified_workflow_child_in_tx(connection, workspace_id=workspace_id,
                workflow_id=workflow_id, reservation_id=reservation_id, role=reservation_role, purpose="",
                paper_ids=paper_ids, papers_json=papers_json, stages_json=_canonical(()),
                association_kind="historical_reuse", historical_result_id=result_id,
                reserved_tokens=0, reserved_requests=0, now=now)
            reservation = connection.execute("SELECT reservation_id FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND reservation_id=? AND association_kind='historical_reuse'",
                (workspace_id, workflow_id, reservation_id)).fetchone()
            if reservation is None:
                raise PersistenceValidationError("historical result association is not reserved")
            existing = connection.execute("SELECT association_kind,reservation_id FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? AND role=? AND result_id=?",
                (workspace_id, workflow_id, role, result_id)).fetchone()
            if existing is not None:
                if (existing["association_kind"], existing["reservation_id"]) != ("historical_reuse", reservation_id):
                    raise ResearchPersistenceConflict("historical workflow result association conflicts with durable content")
                return
            connection.execute("INSERT INTO research_workflow_results(workspace_id,workflow_id,role,result_id,association_kind,operation_id,reservation_id,created_at_utc) VALUES (?,?,?,?,?,?,?,?)",
                (workspace_id, workflow_id, role, result_id, "historical_reuse", None, reservation_id, now))
            connection.execute("UPDATE research_workflows SET state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=?",
                (now, workspace_id, workflow_id))

    def associate_verified_workflow_result(self, *, workspace_id: str, workflow_id: str,
            reservation_id: str, result_id: str, role: str, operation_id: str,
            now_utc: datetime | None = None) -> None:
        """Link a completed child result to its exact authorized workflow operation."""
        now = _timestamp(now_utc or datetime.now(timezone.utc))
        with self.database.transaction() as connection:
            reservation = connection.execute("SELECT operation_id,state,association_kind FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND reservation_id=?",
                (workspace_id, workflow_id, reservation_id)).fetchone()
            result = connection.execute("SELECT operation_id,transport_outcome,application_validation FROM research_results WHERE workspace_id=? AND result_id=?",
                (workspace_id, result_id)).fetchone()
            if reservation is None or result is None or reservation["association_kind"] != "new_execution" or reservation["operation_id"] != operation_id or result["operation_id"] != operation_id:
                raise PersistenceValidationError("workflow result is not owned by its reserved child operation")
            if result["transport_outcome"] != "succeeded" or result["application_validation"] != "valid":
                raise PersistenceValidationError("only a successfully validated child result can be associated")
            if role not in {"grounded_parent", "analysis_group", "claim_verification", "relationship_verification"}:
                raise PersistenceValidationError("unknown workflow result role")
            existing = connection.execute("SELECT association_kind,operation_id,reservation_id FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? AND role=? AND result_id=?",
                (workspace_id, workflow_id, role, result_id)).fetchone()
            if existing is not None:
                if tuple(existing) != ("new_execution", operation_id, reservation_id):
                    raise ResearchPersistenceConflict("workflow result association conflicts with its existing owner")
                return
            connection.execute("INSERT INTO research_workflow_results(workspace_id,workflow_id,role,result_id,association_kind,operation_id,reservation_id,created_at_utc) VALUES (?,?,?,?,?,?,?,?)",
                (workspace_id, workflow_id, role, result_id, "new_execution", operation_id, reservation_id, now))
            connection.execute("UPDATE research_workflows SET state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=?",
                (now, workspace_id, workflow_id))

    def workflow_results(self, workspace_id: str, workflow_id: str, *, role: str | None = None) -> tuple[dict, ...]:
        with self.database.connection() as connection:
            if role is None:
                rows = connection.execute("SELECT * FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? ORDER BY role,result_id",
                    (workspace_id, workflow_id)).fetchall()
            else:
                rows = connection.execute("SELECT * FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? AND role=? ORDER BY result_id",
                    (workspace_id, workflow_id, role)).fetchall()
            return tuple(dict(row) for row in rows)

    def register_workflow_relationship_candidate(self, *, workspace_id: str, workflow_id: str,
            candidate, now_utc: datetime | None = None) -> None:
        """Persist an explicit relationship proposition after its claim premises exist."""
        body = candidate.model_dump(mode="json")
        now = _timestamp(now_utc or datetime.now(timezone.utc))
        with self.database.transaction() as connection:
            workflow = connection.execute("SELECT workflow_json,state FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                (workspace_id, workflow_id)).fetchone()
            if workflow is None or workflow["state"] not in {"active", "partial"}:
                raise PersistenceValidationError("relationship candidate workflow is absent or terminal")
            workflow_body = json.loads(workflow["workflow_json"])
            if candidate.workspace_id != workspace_id or not set(candidate.paper_ids).issubset(
                    set(workflow_body.get("paper_ids", ()))):
                raise OwnershipError("relationship candidate is outside the verified workflow scope")
            premise_ids = tuple(item.result_id for item in candidate.premises)
            if len(set(premise_ids)) != len(premise_ids):
                raise PersistenceValidationError("relationship premise result identities must be unique")
            for premise in candidate.premises:
                row = connection.execute("SELECT result_json FROM research_results WHERE workspace_id=? AND result_id=?",
                    (workspace_id, premise.result_id)).fetchone()
                assoc = connection.execute("SELECT 1 FROM research_workflow_results WHERE workspace_id=? AND workflow_id=? AND role='claim_verification' AND result_id=?",
                    (workspace_id, workflow_id, premise.result_id)).fetchone()
                if row is None or assoc is None:
                    raise PersistenceValidationError("relationship proposition premise is not an associated claim result")
                payload = binary_safe_loads(row["result_json"])
                if not isinstance(payload, dict) or payload.get("candidate_id") != premise.candidate_id:
                    raise PersistenceValidationError("relationship premise candidate identity differs from claim result")
            if workflow_body.get("workflow_type") == "research_synthesis":
                from scholarlens.core.verified_workflow import (
                    VerifiedWorkflowContract,
                    validate_synthesis_relationship_candidate,
                )
                try:
                    contract = VerifiedWorkflowContract.model_validate_json(json.dumps(workflow_body))
                    checked_candidate = validate_synthesis_relationship_candidate(self, contract, candidate)
                except (OwnershipError, PersistenceValidationError, NotFoundError):
                    raise
                except Exception as exc:
                    raise PersistenceValidationError(str(exc)) from exc
                body = checked_candidate.model_dump(mode="json")
                candidate = checked_candidate
            try:
                connection.execute("INSERT INTO research_workflow_relationship_candidates(workspace_id,workflow_id,candidate_id,candidate_json,created_at_utc) VALUES (?,?,?,?,?)",
                    (workspace_id, workflow_id, candidate.candidate_id, _canonical(body), now))
            except sqlite3.IntegrityError as exc:
                existing = connection.execute("SELECT candidate_json FROM research_workflow_relationship_candidates WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
                    (workspace_id, workflow_id, candidate.candidate_id)).fetchone()
                if existing is None or existing["candidate_json"] != _canonical(body):
                    raise ResearchPersistenceConflict("relationship candidate identity conflicts with stored proposition") from exc
                return
            connection.execute("UPDATE research_workflows SET state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=?",
                (now, workspace_id, workflow_id))

    def workflow_relationship_candidates(self, workspace_id: str, workflow_id: str) -> tuple[dict, ...]:
        with self.database.connection() as connection:
            rows = connection.execute("SELECT candidate_json FROM research_workflow_relationship_candidates WHERE workspace_id=? AND workflow_id=? ORDER BY candidate_id",
                (workspace_id, workflow_id)).fetchall()
            return tuple(json.loads(row["candidate_json"]) for row in rows)

    def workflow_relationship_candidate_records(self, workspace_id: str, workflow_id: str) -> tuple[dict, ...]:
        with self.database.connection() as connection:
            rows = connection.execute("SELECT candidate_id,candidate_json FROM research_workflow_relationship_candidates WHERE workspace_id=? AND workflow_id=? ORDER BY candidate_id",
                (workspace_id, workflow_id)).fetchall()
            return tuple(dict(row) for row in rows)

    @staticmethod
    def _validate_workflow_candidate_outcome_binding(connection: sqlite3.Connection, *, workspace_id: str,
            workflow_id: str, candidate_id: str, execution_state: str,
            operation_id: str | None, stage_id: str | None) -> None:
        if connection.execute("SELECT 1 FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                (workspace_id, workflow_id)).fetchone() is None:
            raise NotFoundError("verified workflow does not exist")
        if (operation_id is None) != (stage_id is None):
            raise PersistenceValidationError("candidate execution outcome must bind both operation and stage")
        pre_dispatch_states = {"not_attempted", "capacity_limited", "authorization_denied_or_unavailable"}
        if operation_id is None:
            if execution_state not in pre_dispatch_states:
                raise PersistenceValidationError("dispatched or terminal outcome requires durable operation and stage evidence")
            relationship_candidate = connection.execute(
                "SELECT 1 FROM research_workflow_relationship_candidates WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
                (workspace_id, workflow_id, candidate_id)).fetchone() is not None
            workflow_body_row = connection.execute("SELECT workflow_json FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                (workspace_id, workflow_id)).fetchone()
            workflow_body = json.loads(workflow_body_row["workflow_json"])
            contract_versions = {item.get("name"): item.get("version")
                for item in workflow_body.get("contract_versions", ())}
            expected_contract = ("relationship_verification", "multimodal-relationship-plan-v2") if relationship_candidate else (
                "claim_verification", "multimodal-claim-verification-v1")
            if contract_versions.get(expected_contract[0]) != expected_contract[1]:
                raise PersistenceValidationError("pre-dispatch outcome role is incompatible with workflow contract")
            return
        reservation = connection.execute(
            "SELECT r.role,r.purpose,r.state,r.reservation_id,r.stage_bindings_json,a.authorization_json "
            "FROM research_workflow_reservations r "
            "JOIN research_operations o ON o.workspace_id=r.workspace_id AND o.operation_id=r.operation_id "
            "JOIN research_authorizations a ON a.workspace_id=o.workspace_id AND a.authorization_id=o.authorization_id "
            "WHERE r.workspace_id=? AND r.workflow_id=? AND r.operation_id=? AND r.association_kind='new_execution'",
            (workspace_id, workflow_id, operation_id)).fetchone()
        if reservation is None:
            raise OwnershipError("candidate execution operation is not owned by this workflow")
        authorization = deserialize_binary_record(reservation["authorization_json"], ResearchAuthorizationContract)
        if (authorization.workflow_id != workflow_id or authorization.workflow_role != reservation["role"]
                or authorization.purpose != reservation["purpose"]):
            raise OwnershipError("candidate execution authorization belongs to a different workflow")
        binding = next((item for item in json.loads(reservation["stage_bindings_json"])
            if item.get("stage_id") == stage_id), None)
        stage = connection.execute("SELECT state FROM research_stage_state WHERE workspace_id=? AND operation_id=? AND stage_id=?",
            (workspace_id, operation_id, stage_id)).fetchone()
        if binding is None or stage is None or stage_id not in {item.stage for item in authorization.stages}:
            raise PersistenceValidationError("candidate execution stage is absent from its durable reservation")
        if candidate_id not in binding.get("candidate_ids", ()):
            raise PersistenceValidationError("candidate execution outcome is outside the exact reserved stage inventory")
        is_relationship = connection.execute(
            "SELECT 1 FROM research_workflow_relationship_candidates WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
            (workspace_id, workflow_id, candidate_id)).fetchone() is not None
        expected_role = "relationship_verification" if is_relationship else "claim_verification"
        if reservation["role"] != expected_role:
            raise PersistenceValidationError("candidate execution outcome role is incompatible with candidate type")
        attempts = connection.execute(
            "SELECT outcome FROM research_workflow_attempts WHERE workspace_id=? AND workflow_id=? AND reservation_id=? AND stage_id=?",
            (workspace_id, workflow_id, reservation["reservation_id"], stage_id)).fetchall()
        operation_state = connection.execute("SELECT state FROM research_operation_state WHERE workspace_id=? AND operation_id=?",
            (workspace_id, operation_id)).fetchone()
        outcomes = {item["outcome"] for item in attempts}
        if execution_state in pre_dispatch_states:
            if attempts or stage["state"] != "pending":
                raise PersistenceValidationError("pre-dispatch outcome conflicts with durable stage execution")
        elif execution_state == "unknown_remote_outcome":
            if stage["state"] != "outcome_unknown" or "outcome_unknown" not in outcomes:
                raise PersistenceValidationError("unknown outcome lacks matching durable dispatched-attempt evidence")
        elif execution_state == "cancelled":
            if operation_state is None or operation_state["state"] not in {"cancelled", "revoked"}:
                raise PersistenceValidationError("cancelled outcome lacks matching durable cancellation evidence")
        elif execution_state == "operational_failure":
            if stage["state"] != "failed" or not outcomes.intersection({"provider_rejected", "response_unusable"}):
                raise PersistenceValidationError("operational failure lacks matching durable failed-attempt evidence")

    def validate_workflow_candidate_outcome_record(self, *, workspace_id: str, workflow_id: str,
            candidate_id: str, execution_state: str, operation_id: str | None,
            stage_id: str | None) -> None:
        with self.database.connection() as connection:
            self._validate_workflow_candidate_outcome_binding(connection, workspace_id=workspace_id,
                workflow_id=workflow_id, candidate_id=candidate_id, execution_state=execution_state,
                operation_id=operation_id, stage_id=stage_id)

    def record_workflow_candidate_outcome(self, *, workspace_id: str, workflow_id: str,
            candidate_id: str, execution_state: str, operation_id: str | None = None,
            stage_id: str | None = None, reason: str | None = None,
            now_utc: datetime | None = None) -> None:
        if execution_state not in {"not_attempted", "capacity_limited", "authorization_denied_or_unavailable",
                "cancelled", "operational_failure", "unknown_remote_outcome"}:
            raise PersistenceValidationError("unknown workflow candidate execution outcome")
        now = _timestamp(now_utc or datetime.now(timezone.utc))
        with self.database.transaction() as connection:
            self._validate_workflow_candidate_outcome_binding(connection, workspace_id=workspace_id,
                workflow_id=workflow_id, candidate_id=candidate_id, execution_state=execution_state,
                operation_id=operation_id, stage_id=stage_id)
            old = connection.execute("SELECT execution_state,operation_id,stage_id,reason FROM research_workflow_candidate_outcomes WHERE workspace_id=? AND workflow_id=? AND candidate_id=?",
                (workspace_id, workflow_id, candidate_id)).fetchone()
            value = (execution_state, operation_id, stage_id, reason)
            if old is not None:
                if tuple(old) != value:
                    raise ResearchPersistenceConflict("candidate execution outcome is immutable and already recorded")
                return
            connection.execute("INSERT INTO research_workflow_candidate_outcomes(workspace_id,workflow_id,candidate_id,execution_state,operation_id,stage_id,reason,created_at_utc) VALUES (?,?,?,?,?,?,?,?)",
                (workspace_id, workflow_id, candidate_id, execution_state, operation_id, stage_id, reason, now))
            connection.execute("UPDATE research_workflows SET state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=?",
                (now, workspace_id, workflow_id))

    def workflow_candidate_outcomes(self, workspace_id: str, workflow_id: str) -> tuple[dict, ...]:
        with self.database.connection() as connection:
            return tuple(dict(row) for row in connection.execute("SELECT * FROM research_workflow_candidate_outcomes WHERE workspace_id=? AND workflow_id=? ORDER BY candidate_id",
                (workspace_id, workflow_id)).fetchall())

    def release_unattached_workflow_reservation(self, workspace_id: str, workflow_id: str,
            reservation_id: str, *, now_utc: datetime | None = None) -> None:
        """Release only a reservation for which no child operation was durably authorized."""
        now = _timestamp(now_utc or datetime.now(timezone.utc))
        with self.database.transaction() as connection:
            row = connection.execute("SELECT reserved_tokens,reserved_requests,state,operation_id,association_kind FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND reservation_id=?",
                (workspace_id, workflow_id, reservation_id)).fetchone()
            if row is None or row["association_kind"] != "new_execution" or row["state"] != "reserved" or row["operation_id"] is not None:
                raise PersistenceValidationError("only an unattached, undispatched reservation can be released")
            workflow_cursor = connection.execute("UPDATE research_workflows SET tokens_reserved=tokens_reserved-?,requests_reserved=requests_reserved-?,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=? AND tokens_reserved>=? AND requests_reserved>=?",
                (row["reserved_tokens"], row["reserved_requests"], now, workspace_id, workflow_id,
                 row["reserved_tokens"], row["reserved_requests"]))
            if workflow_cursor.rowcount != 1:
                raise PersistenceValidationError("workflow reservation accounting does not permit unattached release")
            reservation_cursor = connection.execute("UPDATE research_workflow_reservations SET state='released',updated_at_utc=? WHERE workspace_id=? AND workflow_id=? AND reservation_id=? AND state='reserved' AND operation_id IS NULL",
                (now, workspace_id, workflow_id, reservation_id))
            if reservation_cursor.rowcount != 1:
                raise PersistenceValidationError("workflow reservation changed before unattached release")

    def release_terminal_workflow_reservation(self, workspace_id: str, workflow_id: str,
            reservation_id: str, *, now_utc: datetime | None = None) -> None:
        """Release only never-started stage capacity after durable terminal stage evidence."""
        now = _timestamp(now_utc or datetime.now(timezone.utc))
        with self.database.transaction() as connection:
            row = connection.execute("SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND reservation_id=?",
                (workspace_id, workflow_id, reservation_id)).fetchone()
            if row is None or row["state"] not in {"attached", "unknown"} or row["operation_id"] is None:
                raise PersistenceValidationError("workflow reservation is not attached")
            if row["state"] == "unknown":
                raise PersistenceValidationError("unknown workflow attempt retains its conservative reservation")
            operation_state = connection.execute("SELECT state FROM research_operation_state WHERE workspace_id=? AND operation_id=?",
                (workspace_id, row["operation_id"])).fetchone()
            if operation_state is None or operation_state["state"] not in {
                    "cancelled", "revoked", "expired", "completed", "failed"}:
                raise PersistenceValidationError("operation state does not prove terminal reservation release")
            stages = connection.execute("SELECT stage_id,state FROM research_stage_state WHERE workspace_id=? AND operation_id=?",
                (workspace_id, row["operation_id"])).fetchall()
            try:
                bindings = json.loads(row["stage_bindings_json"])
                if (not isinstance(bindings, list) or any(not isinstance(item, dict) or
                        not isinstance(item.get("stage_id"), str) or not item["stage_id"] or
                        not isinstance(item.get("reserved_tokens"), int) or item["reserved_tokens"] < 0
                        for item in bindings)):
                    raise ValueError
                stage_ids = [item["stage_id"] for item in bindings]
                if len(stage_ids) != len(set(stage_ids)) or set(stage_ids) != {item["stage_id"] for item in stages}:
                    raise ValueError
                if not stages or any(item["state"] not in {"completed", "failed", "skipped"} for item in stages):
                    raise PersistenceValidationError("operation stages do not prove that unused reservation is releasable")
                attempt_rows = connection.execute(
                    "SELECT wa.stage_id,a.attempt_id,a.operation_id,a.stage_id AS attempt_stage_id "
                    "FROM research_workflow_attempts wa LEFT JOIN research_attempts a "
                    "ON a.workspace_id=wa.workspace_id AND a.attempt_id=wa.attempt_id "
                    "WHERE wa.workspace_id=? AND wa.reservation_id=?",
                    (workspace_id, reservation_id)).fetchall()
                if any(item["attempt_id"] is None or item["operation_id"] != row["operation_id"] or
                        item["stage_id"] != item["attempt_stage_id"] or item["stage_id"] not in set(stage_ids)
                        for item in attempt_rows):
                    raise ValueError
                attempted = {item["stage_id"] for item in attempt_rows}
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise PersistenceValidationError("workflow reservation lifecycle evidence is malformed or incomplete") from exc
            unused = [item for item in bindings if item["stage_id"] not in attempted]
            tokens = sum(item["reserved_tokens"] for item in unused)
            requests = len(unused)
            workflow_cursor = connection.execute("UPDATE research_workflows SET tokens_reserved=tokens_reserved-?,requests_reserved=requests_reserved-?,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=? AND tokens_reserved>=? AND requests_reserved>=?",
                (tokens, requests, now, workspace_id, workflow_id, tokens, requests))
            if workflow_cursor.rowcount != 1:
                raise PersistenceValidationError("workflow reservation accounting does not permit terminal release")
            reservation_cursor = connection.execute("UPDATE research_workflow_reservations SET state='completed',updated_at_utc=? WHERE workspace_id=? AND workflow_id=? AND reservation_id=? AND state=?",
                (now, workspace_id, workflow_id, reservation_id, row["state"]))
            if reservation_cursor.rowcount != 1:
                raise PersistenceValidationError("workflow reservation changed before terminal release")

    def advance_verified_workflow_checkpoint(self, workspace_id: str, workflow_id: str,
            checkpoint: str, *, state: str | None = None, expected_version: int | None = None,
            now_utc: datetime | None = None) -> int:
        """Advance a monotonic convenience checkpoint; consumers still revalidate underlying records."""
        order = {name: index for index, name in enumerate(("created", "grounded_parent_available",
            "claim_verification_prepared", "claim_verification_complete", "relationship_verification_prepared",
            "relationship_verification_complete", "finalization_complete"))}
        if checkpoint not in order:
            raise PersistenceValidationError("unknown workflow checkpoint")
        now = _timestamp(now_utc or datetime.now(timezone.utc))
        with self.database.transaction() as connection:
            row = connection.execute("SELECT checkpoint,state,state_version FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                (workspace_id, workflow_id)).fetchone()
            if row is None:
                raise NotFoundError("verified workflow does not exist")
            if order[checkpoint] < order[row["checkpoint"]] or (expected_version is not None and expected_version != row["state_version"]):
                raise PersistenceValidationError("workflow checkpoint cannot move backwards or use a stale version")
            if state is not None and state not in {"active", "partial", "finalized", "abstained", "failed", "cancelled"}:
                raise PersistenceValidationError("unknown workflow execution state")
            connection.execute("UPDATE research_workflows SET checkpoint=?,state=coalesce(?,state),state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=?",
                (checkpoint, state, now, workspace_id, workflow_id))
            return int(row["state_version"]) + 1

    def workflow_record(self, workspace_id: str, workflow_id: str) -> dict:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                (workspace_id, workflow_id)).fetchone()
            if row is None:
                raise NotFoundError("verified workflow does not exist")
            workflow = dict(row)
            workflow["workflow_json"] = json.loads(workflow["workflow_json"])
            workflow["reservations"] = [dict(item) for item in connection.execute(
                "SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? ORDER BY created_at_utc,reservation_id",
                (workspace_id, workflow_id)).fetchall()]
            return workflow

    def save_operation_bundle(self, authorization: ResearchAuthorizationContract,
                              operation: ResearchOperationContract, manifest: PreparedEvidenceManifest,
                              initial_state: ResearchOperationState) -> None:
        authorization = _revalidate_record(authorization, ResearchAuthorizationContract)
        operation = _revalidate_record(operation, ResearchOperationContract)
        initial_state = _revalidate_record(initial_state, ResearchOperationState)
        manifest = validate_prepared_manifest(manifest)
        if (authorization.workspace_id, operation.workspace_id, initial_state.workspace_id,
                manifest.scope.workspace_id) != (operation.workspace_id,) * 4:
            raise OwnershipError("research operation bundle crosses workspace ownership")
        if (operation.authorization_id != authorization.authorization_id or
                operation.manifest_id != manifest.manifest_id or
                initial_state.operation_id != operation.operation_id or
                (authorization.workspace_id, authorization.paper_ids) !=
                (manifest.scope.workspace_id, manifest.scope.paper_ids) or
                initial_state.state != "authorized" or initial_state.request_attempts != 0 or
                initial_state.reserved_tokens != 0 or initial_state.state_version != 1):
            raise PersistenceValidationError("operation bundle identities or scope are inconsistent")
        with self.database.transaction() as connection:
            self.repository._require_workspace(connection, operation.workspace_id)
            connection.execute("INSERT INTO research_authorizations VALUES (?,?,?,?,?,?,?,?)", (
                authorization.workspace_id, authorization.authorization_id, authorization.authorization_identity,
                authorization.contract_version, binary_safe_dumps(authorization),
                authorization.consent_receipt_identity, _timestamp(authorization.issued_at_utc),
                _timestamp(authorization.expires_at_utc)))
            self._insert_manifest(connection, manifest, operation.created_at_utc)
            connection.execute("INSERT INTO research_operations VALUES (?,?,?,?,?,?,?,?)", (
                operation.workspace_id, operation.operation_id, operation.operation_identity,
                operation.contract_version, operation.authorization_id, operation.manifest_id,
                binary_safe_dumps(operation), _timestamp(operation.created_at_utc)))
            connection.execute("INSERT INTO research_operation_state(workspace_id,operation_id,state,request_attempts,reserved_tokens,state_version,updated_at_utc) VALUES (?,?,?,?,?,?,?)", (
                initial_state.workspace_id, initial_state.operation_id, initial_state.state,
                initial_state.request_attempts, initial_state.reserved_tokens, initial_state.state_version,
                _timestamp(initial_state.updated_at_utc)))
            connection.execute("INSERT INTO research_operation_source_status VALUES (?,?,?,?)", (
                operation.workspace_id, operation.operation_id, "available", _timestamp(initial_state.updated_at_utc)))

    def save_authorized_operation(self, authorization: ResearchAuthorizationContract,
                                  operation: ResearchOperationContract,
                                  initial_state: ResearchOperationState,
                                  stages: tuple[tuple[ResearchStageContract, ResearchStageState], ...]) -> None:
        """Persist backend-confirmed authorization and its complete stage set atomically."""
        authorization = _revalidate_record(authorization, ResearchAuthorizationContract)
        operation = _revalidate_record(operation, ResearchOperationContract)
        initial_state = _revalidate_record(initial_state, ResearchOperationState)
        if (operation.manifest_id is not None or operation.authorization_id != authorization.authorization_id or
                operation.workspace_id != authorization.workspace_id or
                (initial_state.workspace_id, initial_state.operation_id, initial_state.state,
                 initial_state.request_attempts, initial_state.reserved_tokens, initial_state.state_version) !=
                (operation.workspace_id, operation.operation_id, "authorized", 0, 0, 1)):
            raise PersistenceValidationError("authorized operation initial contracts are inconsistent")
        checked = []
        for stage, state in stages:
            stage = _revalidate_record(stage, ResearchStageContract)
            state = _revalidate_record(state, ResearchStageState)
            if ((stage.workspace_id, stage.operation_id, stage.stage_id, stage.stage_permission) !=
                    (operation.workspace_id, operation.operation_id, stage.stage_permission.stage,
                     next((p for p in authorization.stages if p.stage == stage.stage_id), None)) or
                    (state.workspace_id, state.operation_id, state.stage_id, state.state, state.state_version) !=
                    (stage.workspace_id, stage.operation_id, stage.stage_id, "pending", 1)):
                raise PersistenceValidationError("initial stage does not match authorization")
            checked.append((stage, state))
        if {stage.stage_id for stage, _ in checked} != {permission.stage for permission in authorization.stages}:
            raise PersistenceValidationError("persisted stage set differs from authorization")
        with self.database.transaction() as connection:
            self.repository._require_workspace(connection, operation.workspace_id)
            connection.execute("INSERT INTO research_authorizations VALUES (?,?,?,?,?,?,?,?)", (
                authorization.workspace_id, authorization.authorization_id, authorization.authorization_identity,
                authorization.contract_version, binary_safe_dumps(authorization), authorization.consent_receipt_identity,
                _timestamp(authorization.issued_at_utc), _timestamp(authorization.expires_at_utc)))
            connection.execute("INSERT INTO research_operations VALUES (?,?,?,?,?,?,?,?)", (
                operation.workspace_id, operation.operation_id, operation.operation_identity,
                operation.contract_version, operation.authorization_id, None, binary_safe_dumps(operation),
                _timestamp(operation.created_at_utc)))
            connection.execute("INSERT INTO research_operation_state(workspace_id,operation_id,state,request_attempts,reserved_tokens,state_version,updated_at_utc) VALUES (?,?,?,?,?,?,?)", (
                initial_state.workspace_id, initial_state.operation_id, initial_state.state,
                initial_state.request_attempts, initial_state.reserved_tokens, initial_state.state_version,
                _timestamp(initial_state.updated_at_utc)))
            connection.execute("INSERT INTO research_operation_source_status VALUES (?,?,?,?)", (
                operation.workspace_id, operation.operation_id, "available", _timestamp(initial_state.updated_at_utc)))
            self._attach_workflow_authorization(connection, authorization, operation)
            for stage, state in checked:
                connection.execute("INSERT INTO research_stages VALUES (?,?,?,?,?,?,?,?,?,?)", (
                    stage.workspace_id, stage.operation_id, stage.stage_id, stage.stage_identity,
                    stage.contract_version, stage.configuration_identity, stage.capability_profile_identity,
                    stage.accounting_policy_identity, binary_safe_dumps(stage), _timestamp(stage.created_at_utc)))
                connection.execute("INSERT INTO research_stage_state VALUES (?,?,?,?,?,?)", (
                    state.workspace_id, state.operation_id, state.stage_id, state.state,
                    state.state_version, _timestamp(state.updated_at_utc)))

    def save_authorized_operations(self, records) -> None:
        """Atomically activate a complete set of independently scoped authorized operations."""
        if not records:
            raise PersistenceValidationError("authorized operation batch is empty")
        checked_records = []
        seen_operations: set[tuple[str, str]] = set()
        seen_receipts: set[tuple[str, str]] = set()
        for authorization, operation, initial_state, stages in records:
            authorization = _revalidate_record(authorization, ResearchAuthorizationContract)
            operation = _revalidate_record(operation, ResearchOperationContract)
            initial_state = _revalidate_record(initial_state, ResearchOperationState)
            if (operation.manifest_id is not None or operation.authorization_id != authorization.authorization_id or
                    operation.workspace_id != authorization.workspace_id or
                    (initial_state.workspace_id, initial_state.operation_id, initial_state.state,
                     initial_state.request_attempts, initial_state.reserved_tokens, initial_state.state_version) !=
                    (operation.workspace_id, operation.operation_id, "authorized", 0, 0, 1)):
                raise PersistenceValidationError("authorized batch operation contracts are inconsistent")
            operation_key = (operation.workspace_id, operation.operation_id)
            receipt_key = (authorization.workspace_id, authorization.consent_receipt_identity)
            if operation_key in seen_operations or receipt_key in seen_receipts:
                raise PersistenceValidationError("authorized batch reuses an operation or receipt")
            seen_operations.add(operation_key)
            seen_receipts.add(receipt_key)
            checked = []
            for stage, state in stages:
                stage = _revalidate_record(stage, ResearchStageContract)
                state = _revalidate_record(state, ResearchStageState)
                permission = next((item for item in authorization.stages if item.stage == stage.stage_id), None)
                if ((stage.workspace_id, stage.operation_id, stage.stage_permission) !=
                        (operation.workspace_id, operation.operation_id, permission) or permission is None or
                        (state.workspace_id, state.operation_id, state.stage_id, state.state, state.state_version) !=
                        (operation.workspace_id, operation.operation_id, stage.stage_id, "pending", 1)):
                    raise PersistenceValidationError("authorized batch stage differs from its paper authorization")
                checked.append((stage, state))
            if {stage.stage_id for stage, _ in checked} != {item.stage for item in authorization.stages}:
                raise PersistenceValidationError("authorized batch stage set is incomplete")
            checked_records.append((authorization, operation, initial_state, tuple(checked)))
        workspace_ids = {operation.workspace_id for _, operation, _, _ in checked_records}
        if len(workspace_ids) != 1:
            raise PersistenceValidationError("authorized batch crosses workspace scope")
        with self.database.transaction() as connection:
            for authorization, operation, initial_state, stages in checked_records:
                self.repository._require_workspace(connection, operation.workspace_id)
                connection.execute("INSERT INTO research_authorizations VALUES (?,?,?,?,?,?,?,?)", (
                    authorization.workspace_id, authorization.authorization_id, authorization.authorization_identity,
                    authorization.contract_version, binary_safe_dumps(authorization), authorization.consent_receipt_identity,
                    _timestamp(authorization.issued_at_utc), _timestamp(authorization.expires_at_utc)))
                connection.execute("INSERT INTO research_operations VALUES (?,?,?,?,?,?,?,?)", (
                    operation.workspace_id, operation.operation_id, operation.operation_identity,
                    operation.contract_version, operation.authorization_id, None, binary_safe_dumps(operation),
                    _timestamp(operation.created_at_utc)))
                connection.execute("INSERT INTO research_operation_state(workspace_id,operation_id,state,request_attempts,reserved_tokens,state_version,updated_at_utc) VALUES (?,?,?,?,?,?,?)", (
                    initial_state.workspace_id, initial_state.operation_id, initial_state.state,
                    initial_state.request_attempts, initial_state.reserved_tokens, initial_state.state_version,
                    _timestamp(initial_state.updated_at_utc)))
                connection.execute("INSERT INTO research_operation_source_status VALUES (?,?,?,?)", (
                    operation.workspace_id, operation.operation_id, "available", _timestamp(initial_state.updated_at_utc)))
                self._attach_workflow_authorization(connection, authorization, operation)
                for stage, state in stages:
                    connection.execute("INSERT INTO research_stages VALUES (?,?,?,?,?,?,?,?,?,?)", (
                        stage.workspace_id, stage.operation_id, stage.stage_id, stage.stage_identity,
                        stage.contract_version, stage.configuration_identity, stage.capability_profile_identity,
                        stage.accounting_policy_identity, binary_safe_dumps(stage), _timestamp(stage.created_at_utc)))
                    connection.execute("INSERT INTO research_stage_state VALUES (?,?,?,?,?,?)", (
                        state.workspace_id, state.operation_id, state.stage_id, state.state,
                        state.state_version, _timestamp(state.updated_at_utc)))

    def checkpoint_dispatch_start(self, *, manifest: PreparedEvidenceManifest, request: PreparedInferenceRequest,
                                  payload: PreparedOutboundPayload, accounting: RequestAccounting,
                                  attempt: ResearchAttemptContract, provider_id: str, now_utc: datetime,
                                  current_utc: Callable[[], datetime] | None = None,
                                  expected_operation_version: int, expected_stage_version: int,
                                  max_attempts: int, max_reserved_tokens: int,
                                  provider_window_seconds: float, provider_max_requests: int,
                                  provider_max_tokens: int,
                                  additional_provider_windows: Sequence[tuple[float, int, int]] = (),
                                  pilot_ownership: tuple[str, str] | None = None) -> tuple[int, int]:
        """Atomically bind exact prepared bytes and reserve a single durable dispatch attempt."""
        manifest = validate_prepared_manifest(manifest)
        request = _revalidate_record(request, PreparedInferenceRequest)
        payload = _revalidate_record(payload, PreparedOutboundPayload)
        accounting = _revalidate_record(accounting, RequestAccounting)
        attempt = _revalidate_record(attempt, ResearchAttemptContract)
        _check_utc(now_utc)
        if (attempt.started_at_utc != now_utc or attempt.estimated_reserved_tokens != accounting.total_token_reservation or
                (attempt.request_identity, attempt.payload_identity, attempt.accounting_identity) !=
                (request.request_identity, payload.payload_identity, accounting_identity(accounting)) or
                request.manifest_id != manifest.manifest_id or accounting.capacity_exceeded):
            raise PersistenceValidationError("dispatch checkpoint identities or reservation disagree")
        from scholarlens.core.research_scheduler import validate_authoritative_manifest, validate_authoritative_request
        manifest = validate_authoritative_manifest(self.repository, manifest)
        request = validate_authoritative_request(manifest, request)
        request_json = _request_storage_payload(request, manifest)
        accounting_json = _accounting_storage_payload(accounting)
        with self.database.transaction() as connection:
            now_utc = _check_utc(current_utc()) if current_utc is not None else _check_utc(now_utc)
            row = connection.execute("SELECT s.state,s.request_attempts,s.reserved_tokens,s.state_version,s.cancellation_requested,s.revocation_requested,a.authorization_json,a.expires_at_utc "
                "FROM research_operation_state s JOIN research_operations o USING(workspace_id,operation_id) "
                "JOIN research_authorizations a ON a.workspace_id=o.workspace_id AND a.authorization_id=o.authorization_id "
                "WHERE s.workspace_id=? AND s.operation_id=?",
                (attempt.workspace_id, attempt.operation_id)).fetchone()
            stage_row = connection.execute("SELECT s.state,s.state_version,c.stage_json FROM research_stage_state s "
                "JOIN research_stages c USING(workspace_id,operation_id,stage_id) WHERE s.workspace_id=? AND s.operation_id=? AND s.stage_id=?",
                (attempt.workspace_id, attempt.operation_id, attempt.stage_id)).fetchone()
            if row is None or stage_row is None:
                raise NotFoundError("dispatch operation or stage was not found")
            authorization = deserialize_binary_record(row["authorization_json"], ResearchAuthorizationContract)
            if (max_attempts, max_reserved_tokens) != (authorization.max_request_attempts,
                    authorization.max_reserved_tokens):
                raise PersistenceValidationError("caller budget ceiling differs from persisted authorization")
            if (row["state"] != "authorized" or row["cancellation_requested"] or row["revocation_requested"] or
                    row["state_version"] != expected_operation_version or _timestamp(now_utc) >= row["expires_at_utc"] or
                    stage_row["state"] != "pending" or stage_row["state_version"] != expected_stage_version or
                    attempt.attempt_number != row["request_attempts"] + 1 or
                    row["request_attempts"] >= authorization.max_request_attempts or
                    accounting.total_token_reservation > authorization.max_reserved_tokens - row["reserved_tokens"]):
                raise PersistenceValidationError("durable operation or stage is not eligible for dispatch")
            permission = next((item for item in authorization.stages if item.stage == attempt.stage_id), None)
            stage_contract = deserialize_binary_record(stage_row["stage_json"], ResearchStageContract)
            if permission is None or stage_contract.stage_permission != permission:
                raise PersistenceValidationError("stage permission differs from durable authorization")
            if (stage_contract.configuration_identity, stage_contract.capability_profile_identity,
                    stage_contract.accounting_policy_identity) != (
                    permission.model_configuration_identity, permission.capability_profile_identity,
                    permission.accounting_policy_identity):
                raise PersistenceValidationError("durable stage configuration binding is inconsistent")
            self.repository._require_workspace(connection, manifest.scope.workspace_id)
            if (manifest.scope.workspace_id, manifest.scope.paper_ids) != (authorization.workspace_id, authorization.paper_ids):
                raise PersistenceValidationError("stage manifest is outside durable authorization scope")
            evidence_ids, representation_ids, caption_ids = manifest_permissions(manifest, request.selected_aliases)
            if (not set(evidence_ids).issubset(authorization.permitted_evidence_ids) or
                    not set(representation_ids).issubset(authorization.permitted_representations) or
                    not set(caption_ids).issubset(authorization.permitted_caption_relationships)):
                raise PersistenceValidationError("stage request exceeds durable evidence permissions")
            if permission.initial_request_identity is not None and (request.request_identity, payload.payload_identity) != (
                    permission.initial_request_identity, permission.initial_payload_identity):
                raise PersistenceValidationError("prepared request differs from durable consent")
            if authorization.workflow_id is not None and authorization.workflow_role in {
                    "grounded_generation", "claim_verification", "relationship_verification"}:
                reservation = connection.execute(
                    "SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND reservation_id=? AND operation_id=? AND state='attached'",
                    (attempt.workspace_id, authorization.workflow_id, authorization.workflow_reservation_id,
                     attempt.operation_id)).fetchone()
                if reservation is None or reservation["association_kind"] != "new_execution":
                    raise PersistenceValidationError("workflow-managed dispatch lacks its durable operation reservation")
                workflow = connection.execute(
                    "SELECT workflow_type,workflow_json,state FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                    (attempt.workspace_id, authorization.workflow_id)).fetchone()
                if workflow is not None and workflow["workflow_type"] == "research_synthesis":
                    if (reservation["role"] != authorization.workflow_role or
                            reservation["purpose"] != authorization.purpose or
                            tuple(json.loads(reservation["paper_ids_json"])) != authorization.paper_ids):
                        raise PersistenceValidationError("synthesis reservation differs from its attached authorization")
                    workflow_body = self._validated_workflow_body(workflow,
                        workspace_id=attempt.workspace_id, workflow_id=authorization.workflow_id)
                    if workflow["state"] not in {"active", "partial"}:
                        raise PersistenceValidationError("synthesis workflow no longer accepts dispatch")
                    workflow_papers = tuple(workflow_body.get("paper_ids", ()))
                    if (not authorization.paper_ids or
                            any(paper not in workflow_papers for paper in authorization.paper_ids) or
                            tuple(paper for paper in workflow_papers if paper in authorization.paper_ids) != authorization.paper_ids):
                        raise PersistenceValidationError("synthesis dispatch paper scope differs from its workflow")
                    role_contract = {
                        "grounded_generation": ("grounded_synthesis", "grounded-synthesis-v1", "grounded_synthesis:v1:"),
                        "claim_verification": ("claim_verification", "multimodal-claim-verification-v1", "claim_verification:v1:"),
                        "relationship_verification": ("relationship_verification", "multimodal-relationship-plan-v2", "relationship_verification:v1:"),
                    }[authorization.workflow_role]
                    versions = {item.get("name"): item.get("version") for item in
                        workflow_body.get("contract_versions", ())}
                    if (versions.get(role_contract[0]) != role_contract[1] or
                            not authorization.purpose.startswith(role_contract[2])):
                        raise PersistenceValidationError("synthesis dispatch role differs from workflow contract")
                    bindings = json.loads(reservation["stage_bindings_json"])
                    if not isinstance(bindings, list) or len(bindings) != authorization.max_request_attempts:
                        raise PersistenceValidationError("synthesis dispatch reservation stage set is malformed")
                    bound_by_stage = {item.get("stage_id"): item for item in bindings if isinstance(item, dict)}
                    auth_by_stage = {item.stage: item for item in authorization.stages}
                    if (len(bound_by_stage) != len(bindings) or set(bound_by_stage) != set(auth_by_stage) or
                            len(bound_by_stage) != len(bindings)):
                        raise PersistenceValidationError("synthesis dispatch stage membership differs from authorization")
                    current_binding = bound_by_stage.get(attempt.stage_id)
                    if current_binding is None:
                        raise PersistenceValidationError("synthesis dispatch stage is outside reserved membership")
                    candidate_ids = current_binding.get("candidate_ids", [])
                    if (not isinstance(candidate_ids, list) or len(candidate_ids) != len(set(candidate_ids)) or
                            any(not isinstance(item, str) or len(item) != 64 or
                                any(char not in "0123456789abcdef" for char in item) for item in candidate_ids) or
                            authorization.workflow_role == "grounded_generation" and candidate_ids or
                            authorization.workflow_role in {"claim_verification", "relationship_verification"} and
                            not candidate_ids):
                        raise PersistenceValidationError("synthesis dispatch candidate membership is malformed")
                    for stage_id, stage_binding in bound_by_stage.items():
                        stage_auth = auth_by_stage[stage_id]
                        if (stage_binding.get("request_identity"), stage_binding.get("payload_identity")) != (
                                stage_auth.initial_request_identity, stage_auth.initial_payload_identity):
                            raise PersistenceValidationError("synthesis dispatch request differs from attached authorization")
                    self._validate_synthesis_logical_ownership_in_tx(connection,
                        workspace_id=attempt.workspace_id, workflow_id=authorization.workflow_id,
                        role=authorization.workflow_role, stage_bindings=tuple(bindings),
                        exclude_reservation_id=authorization.workflow_reservation_id)
            self._insert_manifest(connection, manifest, now_utc)
            existing_payload = connection.execute("SELECT payload_version,payload_body FROM research_payload_blobs WHERE workspace_id=? AND payload_identity=?",
                (manifest.scope.workspace_id, payload.payload_identity)).fetchone()
            if existing_payload is None:
                connection.execute("INSERT INTO research_payload_blobs VALUES (?,?,?,?,?)", (
                    manifest.scope.workspace_id, payload.payload_identity, payload.payload_version, payload.body, _timestamp(now_utc)))
            elif existing_payload["payload_version"] != payload.payload_version or bytes(existing_payload["payload_body"]) != payload.body:
                raise ResearchPersistenceConflict("payload identity conflicts with stored bytes")
            prepared = connection.execute("SELECT request_identity,payload_identity,accounting_identity,manifest_id FROM research_prepared_requests WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                (attempt.workspace_id, attempt.operation_id, attempt.stage_id)).fetchone()
            if prepared is None:
                connection.execute("INSERT INTO research_prepared_requests VALUES (?,?,?,?,?,?,?,?,?,?)", (
                    attempt.workspace_id, attempt.operation_id, attempt.stage_id, manifest.manifest_id,
                    request.request_identity, payload.payload_identity, accounting_identity(accounting),
                    request_json, accounting_json, _timestamp(now_utc)))
            elif (prepared["request_identity"], prepared["payload_identity"], prepared["accounting_identity"], prepared["manifest_id"]) != (
                    request.request_identity, payload.payload_identity, accounting_identity(accounting), manifest.manifest_id):
                raise ResearchPersistenceConflict("stage already has different immutable prepared inputs")
            connection.execute("INSERT INTO research_attempts(workspace_id,attempt_id,operation_id,stage_id,attempt_number,request_identity,payload_identity,accounting_identity,estimated_reserved_tokens,started_at_utc,contract_version) VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                attempt.workspace_id, attempt.attempt_id, attempt.operation_id, attempt.stage_id, attempt.attempt_number,
                attempt.request_identity, attempt.payload_identity, attempt.accounting_identity,
                attempt.estimated_reserved_tokens, _timestamp(now_utc), attempt.contract_version))
            auth_row = connection.execute("SELECT a.authorization_json FROM research_operations o JOIN research_authorizations a USING(workspace_id,authorization_id) WHERE o.workspace_id=? AND o.operation_id=?",
                (attempt.workspace_id, attempt.operation_id)).fetchone()
            if auth_row is None:
                raise PersistenceValidationError("dispatch operation authorization is missing")
            durable_auth = deserialize_binary_record(auth_row["authorization_json"], ResearchAuthorizationContract)
            if durable_auth.workflow_id is not None:
                reservation = connection.execute("SELECT * FROM research_workflow_reservations WHERE workspace_id=? AND workflow_id=? AND reservation_id=? AND operation_id=? AND state='attached'",
                    (attempt.workspace_id, durable_auth.workflow_id, durable_auth.workflow_reservation_id, attempt.operation_id)).fetchone()
                if reservation is None or reservation["association_kind"] != "new_execution":
                    raise PersistenceValidationError("workflow-managed dispatch lacks its durable operation reservation")
                stage_binding = next((item for item in json.loads(reservation["stage_bindings_json"])
                    if item.get("stage_id") == attempt.stage_id), None)
                if stage_binding is None or (stage_binding.get("request_identity"), stage_binding.get("payload_identity"),
                        stage_binding.get("accounting_identity"), stage_binding.get("reserved_tokens")) != (
                        attempt.request_identity, attempt.payload_identity, attempt.accounting_identity,
                        attempt.estimated_reserved_tokens):
                    raise PersistenceValidationError("workflow reservation does not bind this exact stage request")
                if connection.execute("SELECT 1 FROM research_workflow_attempts WHERE workspace_id=? AND reservation_id=? AND stage_id=?",
                        (attempt.workspace_id, durable_auth.workflow_reservation_id, attempt.stage_id)).fetchone() is not None:
                    raise PersistenceValidationError("workflow stage attempt was already consumed")
                workflow = connection.execute("SELECT * FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                    (attempt.workspace_id, durable_auth.workflow_id)).fetchone()
                if workflow is None or workflow["budget_overrun"] or workflow["tokens_reserved"] < attempt.estimated_reserved_tokens or workflow["requests_reserved"] < 1:
                    raise PersistenceValidationError("workflow-wide reserved budget is unavailable")
                if workflow["tokens_consumed"] + workflow["tokens_reserved"] > workflow["token_ceiling"] or \
                        workflow["request_attempts"] + workflow["requests_reserved"] > workflow["request_ceiling"]:
                    raise PersistenceValidationError("workflow-wide budget invariant is already exceeded")
                connection.execute("INSERT INTO research_workflow_attempts(workspace_id,attempt_id,workflow_id,reservation_id,stage_id,request_identity,payload_identity,accounting_identity,estimated_tokens,outcome) VALUES (?,?,?,?,?,?,?,?,?,'in_flight')",
                    (attempt.workspace_id, attempt.attempt_id, durable_auth.workflow_id,
                     durable_auth.workflow_reservation_id, attempt.stage_id, attempt.request_identity,
                     attempt.payload_identity, attempt.accounting_identity, attempt.estimated_reserved_tokens))
                connection.execute("UPDATE research_workflows SET tokens_reserved=tokens_reserved-?,tokens_consumed=tokens_consumed+?,requests_reserved=requests_reserved-1,request_attempts=request_attempts+1,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=?",
                    (attempt.estimated_reserved_tokens, attempt.estimated_reserved_tokens, _timestamp(now_utc),
                     attempt.workspace_id, durable_auth.workflow_id))
                connection.execute("UPDATE research_workflow_reservations SET tokens_charged=tokens_charged+?,requests_charged=requests_charged+1,updated_at_utc=? WHERE workspace_id=? AND reservation_id=?",
                    (attempt.estimated_reserved_tokens, _timestamp(now_utc), attempt.workspace_id,
                     durable_auth.workflow_reservation_id))
            cursor = connection.execute("UPDATE research_operation_state SET state='in_flight',request_attempts=request_attempts+1,reserved_tokens=reserved_tokens+?,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state_version=? AND state='authorized' AND cancellation_requested=0 AND revocation_requested=0",
                (attempt.estimated_reserved_tokens, _timestamp(now_utc), attempt.workspace_id, attempt.operation_id, expected_operation_version))
            stage_cursor = connection.execute("UPDATE research_stage_state SET state='in_flight',state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND stage_id=? AND state='pending' AND state_version=?",
                (_timestamp(now_utc), attempt.workspace_id, attempt.operation_id, attempt.stage_id, expected_stage_version))
            if cursor.rowcount != 1 or stage_cursor.rowcount != 1:
                raise PersistenceValidationError("dispatch checkpoint lost a guarded state transition")
            for win_seconds, win_max_requests, win_max_tokens in (
                (provider_window_seconds, provider_max_requests, provider_max_tokens),
                *additional_provider_windows,
            ):
                quota = connection.execute("SELECT count(*) AS n,coalesce(sum(reserved_tokens),0) AS tokens FROM research_provider_quota_events WHERE provider_id=? AND dispatched_at_utc>?",
                    (provider_id, _timestamp(now_utc - timedelta(seconds=win_seconds)))).fetchone()
                # Count the new attempt along with events already committed in this window.
                if quota["n"] >= win_max_requests or quota["tokens"] + attempt.estimated_reserved_tokens > win_max_tokens:
                    raise PersistenceValidationError("durable provider window quota is exhausted")
            connection.execute("INSERT INTO research_provider_window_events VALUES (?,?,?,?,?)", (
                attempt.workspace_id, provider_id, attempt.attempt_id, _timestamp(now_utc), attempt.estimated_reserved_tokens))
            event_identity = _sha256(f"{provider_id}:{attempt.attempt_id}".encode("utf-8"))
            connection.execute("INSERT INTO research_provider_quota_events VALUES (?,?,?,?,?)", (
                event_identity, provider_id, f"{attempt.workspace_id}:{attempt.attempt_id}",
                _timestamp(now_utc), attempt.estimated_reserved_tokens))
            if pilot_ownership is not None:
                exp_id, bud_id = pilot_ownership
                paired = connection.execute(
                    "SELECT experiment_id,budget_identity,pairing_state FROM evaluation_paired_stores WHERE singleton=1"
                ).fetchone()
                if (
                    paired is None
                    or paired["pairing_state"] != "active"
                    or paired["experiment_id"] != exp_id
                    or paired["budget_identity"] != bud_id
                ):
                    raise PilotBudgetConflictError("active paired pilot store binding is required for dispatch")
                connection.execute(
                    "INSERT INTO evaluation_attempt_ownership VALUES (?,?,?,?,?,?)",
                    (attempt.workspace_id, attempt.attempt_id, attempt.operation_id, exp_id, bud_id, _timestamp(now_utc)),
                )
        return expected_operation_version + 1, expected_stage_version + 1

    def checkpoint_dispatch_completion(self, *, outcome: ResearchAttemptOutcome, response: ResearchInferenceResponse | None,
                                       operation_id: str, stage_id: str, expected_operation_version: int,
                                       expected_stage_version: int, operation_state: str,
                                       now_utc: datetime, provider_id: str | None = None,
                                       cooldown_until_utc: datetime | None = None) -> tuple[int, int, int]:
        outcome = _revalidate_record(outcome, ResearchAttemptOutcome)
        if response is not None:
            response = _revalidate_record(response, ResearchInferenceResponse)
        _check_utc(now_utc)
        with self.database.transaction() as connection:
            attempt = connection.execute("SELECT operation_id,stage_id,estimated_reserved_tokens FROM research_attempts WHERE workspace_id=? AND attempt_id=?",
                (outcome.workspace_id, outcome.attempt_id)).fetchone()
            if attempt is None or (attempt["operation_id"], attempt["stage_id"]) != (operation_id, stage_id):
                raise PersistenceValidationError("completion outcome attempt binding mismatch")
            prior = connection.execute("SELECT outcome,provider_usage_json,transport_metadata_json,failure_category,completed_at_utc FROM research_attempt_outcomes WHERE workspace_id=? AND attempt_id=?",
                (outcome.workspace_id, outcome.attempt_id)).fetchone()
            if prior is not None:
                expected_prior = (outcome.outcome,
                    None if outcome.provider_usage is None else binary_safe_dumps(outcome.provider_usage),
                    None if outcome.transport is None else binary_safe_dumps(outcome.transport),
                    outcome.failure_category, _timestamp(outcome.completed_at_utc))
                actual_prior = tuple(prior[key] for key in ("outcome", "provider_usage_json",
                    "transport_metadata_json", "failure_category", "completed_at_utc"))
                persisted_response = connection.execute("SELECT response_json FROM research_attempt_responses WHERE workspace_id=? AND attempt_id=?",
                    (outcome.workspace_id, outcome.attempt_id)).fetchone()
                expected_response = None if response is None else binary_safe_dumps(response)
                actual_response = None if persisted_response is None else persisted_response["response_json"]
                if actual_prior != expected_prior or actual_response != expected_response:
                    raise PersistenceValidationError("attempt reconciliation conflicts with its durable outcome")
                state_now = connection.execute("SELECT s.state_version,s.reserved_tokens,t.state_version AS stage_version FROM research_operation_state s JOIN research_stage_state t USING(workspace_id,operation_id) WHERE s.workspace_id=? AND s.operation_id=? AND t.stage_id=?",
                    (outcome.workspace_id, operation_id, stage_id)).fetchone()
                if state_now is None:
                    raise PersistenceValidationError("reconciled attempt has no durable operation state")
                return (state_now["state_version"], state_now["stage_version"], state_now["reserved_tokens"])
            if outcome.outcome == "succeeded" and response is None:
                raise PersistenceValidationError("successful durable attempt requires exact response")
            state_row = connection.execute("SELECT state,reserved_tokens,state_version,cancellation_requested,revocation_requested "
                "FROM research_operation_state WHERE workspace_id=? AND operation_id=?",
                (outcome.workspace_id, operation_id)).fetchone()
            if state_row is None or state_row["state_version"] != expected_operation_version or state_row["state"] not in (
                    "in_flight", "cancel_requested", "revocation_requested"):
                raise PersistenceValidationError("completion checkpoint lost its durable operation version")
            if response is not None:
                request_row = connection.execute("SELECT request_identity FROM research_attempts WHERE workspace_id=? AND attempt_id=?",
                    (outcome.workspace_id, outcome.attempt_id)).fetchone()
                if request_row is None or response.request_identity != request_row["request_identity"]:
                    raise PersistenceValidationError("response does not bind durable request")
                response_json = binary_safe_dumps(response)
                connection.execute("INSERT INTO research_attempt_responses VALUES (?,?,?,?,?)", (
                    outcome.workspace_id, outcome.attempt_id, response_json,
                    _sha256(response_json.encode("utf-8")), _timestamp(now_utc)))
            usage = outcome.provider_usage
            usage_complete = usage is not None and all(value is not None for value in (
                usage.prompt_tokens, usage.completion_tokens, usage.total_tokens))
            usage_total = usage.total_tokens if usage_complete else None
            current_balance = int(state_row["reserved_tokens"])
            estimate = int(attempt["estimated_reserved_tokens"])
            if outcome.outcome == "succeeded" and usage_total is not None:
                committed_balance = max(0, current_balance - estimate + usage_total)
            elif usage_total is not None and usage_total > estimate:
                committed_balance = current_balance + usage_total - estimate
            else:
                committed_balance = current_balance
            workflow_attempt = connection.execute("SELECT * FROM research_workflow_attempts WHERE workspace_id=? AND attempt_id=?",
                (outcome.workspace_id, outcome.attempt_id)).fetchone()
            if workflow_attempt is not None:
                # Unknown outcomes retain at least the estimate; reliable reported
                # usage may increase that conservative charge but never reduce it.
                usage_reported = usage_total is not None
                reconcile = usage_reported and outcome.outcome != "outcome_unknown"
                billed = (max(estimate, usage_total) if outcome.outcome == "outcome_unknown"
                    and usage_reported else usage_total if reconcile else estimate)
                delta = billed - estimate
                wf_row = connection.execute("SELECT token_ceiling,tokens_consumed,tokens_reserved FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
                    (outcome.workspace_id, workflow_attempt["workflow_id"])).fetchone()
                new_consumed = int(wf_row["tokens_consumed"]) + delta
                overrun = new_consumed + int(wf_row["tokens_reserved"]) > int(wf_row["token_ceiling"])
                connection.execute("UPDATE research_workflows SET tokens_consumed=?,budget_overrun=CASE WHEN ? THEN 1 ELSE budget_overrun END,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=?",
                    (new_consumed, int(overrun), _timestamp(now_utc), outcome.workspace_id, workflow_attempt["workflow_id"]))
                connection.execute("UPDATE research_workflow_reservations SET tokens_charged=tokens_charged+?,state=?,updated_at_utc=? WHERE workspace_id=? AND reservation_id=?",
                    (delta, "unknown" if outcome.outcome == "outcome_unknown" else "attached",
                     _timestamp(now_utc), outcome.workspace_id, workflow_attempt["reservation_id"]))
                connection.execute("UPDATE research_workflow_attempts SET actual_tokens=?,usage_reliable=?,outcome=? WHERE workspace_id=? AND attempt_id=?",
                    (usage_total if usage_reported else None, int(usage_reported), outcome.outcome,
                     outcome.workspace_id, outcome.attempt_id))
            connection.execute("INSERT INTO research_attempt_outcomes(workspace_id,attempt_id,outcome,provider_usage_json,transport_metadata_json,failure_category,completed_at_utc,contract_version) VALUES (?,?,?,?,?,?,?,?)", (
                outcome.workspace_id, outcome.attempt_id, outcome.outcome,
                None if outcome.provider_usage is None else binary_safe_dumps(outcome.provider_usage),
                None if outcome.transport is None else binary_safe_dumps(outcome.transport), outcome.failure_category,
                _timestamp(outcome.completed_at_utc), outcome.contract_version))
            cursor = connection.execute("UPDATE research_operation_state SET state=CASE WHEN cancellation_requested=1 THEN 'cancelled' WHEN revocation_requested=1 THEN 'revoked' ELSE ? END,reserved_tokens=?,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state_version=? AND state IN ('in_flight','cancel_requested','revocation_requested')",
                (operation_state, committed_balance, _timestamp(now_utc), outcome.workspace_id, operation_id, expected_operation_version))
            target_stage = ("completed" if outcome.outcome == "succeeded" else "pending" if outcome.outcome == "rate_limited"
                            else "outcome_unknown" if outcome.outcome == "outcome_unknown" else "failed")
            stage_cursor = connection.execute("UPDATE research_stage_state SET state=?,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND stage_id=? AND state='in_flight' AND state_version=?",
                (target_stage, _timestamp(now_utc), outcome.workspace_id, operation_id, stage_id, expected_stage_version))
            if cursor.rowcount != 1 or stage_cursor.rowcount != 1:
                raise PersistenceValidationError("completion checkpoint lost a guarded state transition")
            if (operation_state in {"cancelled", "revoked", "expired"} or
                    state_row["cancellation_requested"] or state_row["revocation_requested"]):
                connection.execute("UPDATE research_stage_state SET state='skipped',state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state='pending'",
                    (_timestamp(now_utc), outcome.workspace_id, operation_id))
            if provider_id is not None and cooldown_until_utc is not None:
                _check_utc(cooldown_until_utc)
                connection.execute("INSERT INTO research_provider_cooldowns VALUES (?,?,?) ON CONFLICT(provider_id) DO UPDATE SET cooldown_until_utc=CASE WHEN excluded.cooldown_until_utc>research_provider_cooldowns.cooldown_until_utc THEN excluded.cooldown_until_utc ELSE research_provider_cooldowns.cooldown_until_utc END,updated_at_utc=excluded.updated_at_utc",
                    (provider_id, _timestamp(cooldown_until_utc), _timestamp(now_utc)))
        return expected_operation_version + 1, expected_stage_version + 1, committed_balance

    def abort_unattempted_dispatch(self, *, workspace_id: str, operation_id: str, stage_id: str,
                                   attempt_id: str, expected_operation_version: int,
                                   expected_stage_version: int, now_utc: datetime,
                                   terminal_state: Literal["authorized", "cancelled", "revoked", "expired"]) -> tuple[int, int]:
        """Release a committed reservation only when transport initiation was never permitted."""
        _check_utc(now_utc)
        with self.database.transaction() as connection:
            attempt = connection.execute("SELECT estimated_reserved_tokens,attempt_number FROM research_attempts WHERE workspace_id=? AND attempt_id=? AND operation_id=? AND stage_id=?",
                (workspace_id, attempt_id, operation_id, stage_id)).fetchone()
            if attempt is None or connection.execute("SELECT 1 FROM research_attempt_outcomes WHERE workspace_id=? AND attempt_id=?",
                    (workspace_id, attempt_id)).fetchone() is not None:
                raise PersistenceValidationError("only a definitively unattempted reservation may be refunded")
            workflow_attempt = connection.execute("SELECT workflow_id,reservation_id,estimated_tokens FROM research_workflow_attempts WHERE workspace_id=? AND attempt_id=?",
                (workspace_id, attempt_id)).fetchone()
            if workflow_attempt is not None:
                workflow_cursor = connection.execute("UPDATE research_workflows SET tokens_reserved=tokens_reserved+?,tokens_consumed=tokens_consumed-?,requests_reserved=requests_reserved+1,request_attempts=request_attempts-1,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=? AND tokens_consumed>=? AND request_attempts>=1",
                    (workflow_attempt["estimated_tokens"], workflow_attempt["estimated_tokens"],
                     _timestamp(now_utc), workspace_id, workflow_attempt["workflow_id"],
                     workflow_attempt["estimated_tokens"]))
                if workflow_cursor.rowcount != 1:
                    raise PersistenceValidationError("workflow accounting changed before unattempted dispatch refund")
                reservation_cursor = connection.execute("UPDATE research_workflow_reservations SET tokens_charged=tokens_charged-?,requests_charged=requests_charged-1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=? AND reservation_id=? AND operation_id=? AND state='attached' AND tokens_charged>=? AND requests_charged>=1",
                    (workflow_attempt["estimated_tokens"], _timestamp(now_utc), workspace_id,
                     workflow_attempt["workflow_id"], workflow_attempt["reservation_id"], operation_id,
                     workflow_attempt["estimated_tokens"]))
                if reservation_cursor.rowcount != 1:
                    raise PersistenceValidationError("reservation accounting changed before unattempted dispatch refund")
            cursor = connection.execute("UPDATE research_operation_state SET state=?,request_attempts=request_attempts-1,reserved_tokens=reserved_tokens-?,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state_version=? AND state IN ('in_flight','cancel_requested','revocation_requested') AND request_attempts=? AND reserved_tokens>=?",
                (terminal_state, attempt["estimated_reserved_tokens"], _timestamp(now_utc), workspace_id, operation_id,
                 expected_operation_version, attempt["attempt_number"], attempt["estimated_reserved_tokens"]))
            target_stage = "pending" if terminal_state == "authorized" else "skipped"
            stage_cursor = connection.execute("UPDATE research_stage_state SET state=?,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND stage_id=? AND state='in_flight' AND state_version=?",
                (target_stage, _timestamp(now_utc), workspace_id, operation_id, stage_id, expected_stage_version))
            if cursor.rowcount != 1 or stage_cursor.rowcount != 1:
                raise PersistenceValidationError("unattempted reservation refund lost its guarded transition")
            if terminal_state != "authorized":
                connection.execute("UPDATE research_stage_state SET state='skipped',state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state='pending'",
                    (_timestamp(now_utc), workspace_id, operation_id))
            connection.execute("DELETE FROM research_provider_window_events WHERE workspace_id=? AND attempt_id=?", (workspace_id, attempt_id))
            connection.execute("DELETE FROM research_provider_quota_events WHERE attempt_identity=?", (f"{workspace_id}:{attempt_id}",))
            connection.execute("DELETE FROM research_attempts WHERE workspace_id=? AND attempt_id=?", (workspace_id, attempt_id))
        return expected_operation_version + 1, expected_stage_version + 1

    def load_attempt_response(self, workspace_id: str, attempt_id: str) -> ResearchInferenceResponse:
        with self.database.connection() as connection:
            row = connection.execute("SELECT r.response_json,r.response_sha256,a.request_identity,b.request_identity AS bound_request_identity,p.request_identity AS prepared_request_identity,o.outcome "
                "FROM research_attempt_responses r JOIN research_attempts a USING(workspace_id,attempt_id) "
                "JOIN research_attempt_request_bindings b USING(workspace_id,attempt_id) "
                "JOIN research_prepared_requests p ON p.workspace_id=b.workspace_id AND p.operation_id=b.operation_id AND p.stage_id=b.stage_id "
                "LEFT JOIN research_attempt_outcomes o USING(workspace_id,attempt_id) WHERE r.workspace_id=? AND r.attempt_id=?",
                (workspace_id, attempt_id)).fetchone()
        if row is None:
            raise NotFoundError("attempt response checkpoint was not found")
        if _sha256(row["response_json"].encode("utf-8")) != row["response_sha256"]:
            raise PersistenceValidationError("attempt response digest mismatch")
        response = deserialize_binary_record(row["response_json"], ResearchInferenceResponse)
        if (row["outcome"] != "succeeded" or
                (row["request_identity"], row["bound_request_identity"], row["prepared_request_identity"]) !=
                (response.request_identity,) * 3):
            raise PersistenceValidationError("response checkpoint does not bind a successful exact attempt request")
        return response

    def request_operation_stop(self, workspace_id: str, operation_id: str, *, kind: Literal["cancel", "revoke"],
                               expected_state_version: int, now_utc: datetime) -> int:
        _check_utc(now_utc)
        column = "cancellation_requested" if kind == "cancel" else "revocation_requested"
        target = "cancelled" if kind == "cancel" else "revoked"
        active_target = "cancel_requested" if kind == "cancel" else "revocation_requested"
        with self.database.transaction() as connection:
            cursor = connection.execute(f"UPDATE research_operation_state SET {column}=1,state=CASE WHEN state='authorized' THEN ? WHEN state='in_flight' THEN ? ELSE state END,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state_version=? AND state IN ('authorized','in_flight','cancel_requested','revocation_requested','expired','outcome_unknown','failed','completed')",
                (target, active_target, _timestamp(now_utc), workspace_id, operation_id, expected_state_version))
            if cursor.rowcount != 1:
                raise PersistenceValidationError("operation stop request lost its guarded state transition")
            connection.execute("UPDATE research_stage_state SET state='skipped',state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state='pending'",
                (_timestamp(now_utc), workspace_id, operation_id))
        return expected_state_version + 1

    def mark_operation_expired(self, workspace_id: str, operation_id: str, *, expected_state_version: int,
                               now_utc: datetime) -> int:
        _check_utc(now_utc)
        with self.database.transaction() as connection:
            cursor = connection.execute("UPDATE research_operation_state SET state='expired',state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state_version=? AND state='authorized' AND EXISTS (SELECT 1 FROM research_operations o JOIN research_authorizations a USING(workspace_id,authorization_id) WHERE o.workspace_id=? AND o.operation_id=? AND a.expires_at_utc<=?)",
                (_timestamp(now_utc), workspace_id, operation_id, expected_state_version,
                 workspace_id, operation_id, _timestamp(now_utc)))
            if cursor.rowcount != 1:
                current = connection.execute("SELECT state,state_version FROM research_operation_state WHERE workspace_id=? AND operation_id=?",
                    (workspace_id, operation_id)).fetchone()
                if current is None or current["state"] != "expired":
                    raise PersistenceValidationError("expiry transition failed its durable guard")
                return int(current["state_version"])
            connection.execute("UPDATE research_stage_state SET state='skipped',state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state='pending'",
                (_timestamp(now_utc), workspace_id, operation_id))
        return expected_state_version + 1

    def claim_executor(self, owner_id: str, *, now_utc: datetime) -> None:
        """Claim one local execution owner; a live process is never mistaken for abandoned work."""
        _check_utc(now_utc)
        with self.database.transaction() as connection:
            row = connection.execute("SELECT owner_id,process_id FROM research_executor_lease WHERE singleton=1").fetchone()
            same_live_owner = bool(row is not None and row["owner_id"] == owner_id and
                                   int(row["process_id"]) == os.getpid())
            if not same_live_owner:
                if row is not None and _process_is_alive(int(row["process_id"])):
                    raise ResearchPersistenceConflict("another live local scheduler owns this repository")
                connection.execute("INSERT INTO research_executor_lease VALUES (1,?,?,?) ON CONFLICT(singleton) DO UPDATE SET owner_id=excluded.owner_id,process_id=excluded.process_id,claimed_at_utc=excluded.claimed_at_utc",
                    (owner_id, os.getpid(), _timestamp(now_utc)))
            if same_live_owner:
                # An idempotent claim by the live owner must never reclassify
                # its own active attempt as abandoned.
                return
            interrupted = connection.execute("SELECT a.workspace_id,a.attempt_id,a.operation_id,a.stage_id,o.request_attempts,o.reserved_tokens,o.state_version,o.cancellation_requested,o.revocation_requested "
                "FROM research_attempts a LEFT JOIN research_attempt_outcomes x USING(workspace_id,attempt_id) "
                "JOIN research_operation_state o USING(workspace_id,operation_id) "
                "WHERE x.attempt_id IS NULL AND o.state IN ('in_flight','cancel_requested','revocation_requested')").fetchall()
            for item in interrupted:
                connection.execute("INSERT INTO research_attempt_outcomes(workspace_id,attempt_id,outcome,failure_category,completed_at_utc,contract_version) VALUES (?,?,?,?,?,?)",
                    (item["workspace_id"], item["attempt_id"], "outcome_unknown", "process_interrupted", _timestamp(now_utc), "research-attempt-outcome-v1"))
                connection.execute("UPDATE research_stage_state SET state='outcome_unknown',state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND stage_id=? AND state='in_flight'",
                    (_timestamp(now_utc), item["workspace_id"], item["operation_id"], item["stage_id"]))
                state = "cancelled" if item["cancellation_requested"] else "revoked" if item["revocation_requested"] else "outcome_unknown"
                connection.execute("UPDATE research_operation_state SET state=?,state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state_version=?",
                    (state, _timestamp(now_utc), item["workspace_id"], item["operation_id"], item["state_version"]))
            expired = connection.execute("SELECT s.workspace_id,s.operation_id,s.state_version,a.expires_at_utc FROM research_operation_state s "
                "JOIN research_operations o USING(workspace_id,operation_id) JOIN research_authorizations a USING(workspace_id,authorization_id) "
                "WHERE s.state='authorized' AND a.expires_at_utc<=?", (_timestamp(now_utc),)).fetchall()
            for item in expired:
                cursor = connection.execute("UPDATE research_operation_state SET state='expired',state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state_version=? AND state='authorized'",
                    (_timestamp(now_utc), item["workspace_id"], item["operation_id"], item["state_version"]))
                if cursor.rowcount == 1:
                    connection.execute("UPDATE research_stage_state SET state='skipped',state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND operation_id=? AND state='pending'",
                        (_timestamp(now_utc), item["workspace_id"], item["operation_id"]))

    def release_executor(self, owner_id: str) -> None:
        with self.database.transaction() as connection:
            connection.execute("DELETE FROM research_executor_lease WHERE singleton=1 AND owner_id=?", (owner_id,))

    def list_operation_ids(self, workspace_id: str) -> tuple[str, ...]:
        with self.database.connection() as connection:
            rows = connection.execute("SELECT operation_id FROM research_operations WHERE workspace_id=? ORDER BY created_at_utc,operation_id",
                (workspace_id,)).fetchall()
        return tuple(row["operation_id"] for row in rows)

    def list_operation_attempts(self, workspace_id: str, operation_id: str) -> tuple[tuple[ResearchAttemptContract, ResearchAttemptOutcome | None], ...]:
        with self.database.connection() as connection:
            rows = connection.execute("SELECT a.attempt_id,x.attempt_id AS outcome_id FROM research_attempts a "
                "LEFT JOIN research_attempt_outcomes x USING(workspace_id,attempt_id) WHERE a.workspace_id=? AND a.operation_id=? ORDER BY a.attempt_number",
                (workspace_id, operation_id)).fetchall()
        values = []
        for row in rows:
            # Recovery preserves historical attempt bindings when source assets
            # have since disappeared; live dispatch checks availability.
            attempt = self.load_attempt(workspace_id, row["attempt_id"], validate_sources=False)
            outcome = None if row["outcome_id"] is None else self.load_attempt_outcome(workspace_id, row["attempt_id"])
            values.append((attempt, outcome))
        return tuple(values)

    def list_provider_events(self, provider_id: str) -> tuple[tuple[datetime, int, str], ...]:
        with self.database.connection() as connection:
            rows = connection.execute("SELECT dispatched_at_utc,reserved_tokens,attempt_identity FROM research_provider_quota_events WHERE provider_id=? ORDER BY dispatched_at_utc,event_identity",
                (provider_id,)).fetchall()
        return tuple((_parse_timestamp(row["dispatched_at_utc"]), int(row["reserved_tokens"]), row["attempt_identity"]) for row in rows)

    def list_workspace_attempts_for_reconciliation(
        self,
        workspace_ids: Sequence[str],
        *,
        expected_experiment_id: str | None = None,
        expected_budget_identity: str | None = None,
    ) -> tuple[dict[str, Any], ...]:
        """Return durable attempt and outcome rows for pilot-wide budget reconciliation."""
        unique_workspaces = tuple(dict.fromkeys(workspace_ids))
        if not unique_workspaces:
            return ()
        placeholders = ",".join("?" for _ in unique_workspaces)
        with self.database.connection() as connection:
            rows = connection.execute(
                f"SELECT a.workspace_id,a.attempt_id,a.operation_id,a.stage_id,a.estimated_reserved_tokens,"
                f"o.outcome,o.provider_usage_json,w.experiment_id,w.budget_identity "
                f"FROM research_attempts a "
                f"LEFT JOIN research_attempt_outcomes o USING(workspace_id,attempt_id) "
                f"LEFT JOIN evaluation_attempt_ownership w USING(workspace_id,attempt_id) "
                f"WHERE a.workspace_id IN ({placeholders}) ORDER BY a.started_at_utc,a.attempt_id",
                unique_workspaces,
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            exp_id = None if row["experiment_id"] is None else str(row["experiment_id"])
            bud_id = None if row["budget_identity"] is None else str(row["budget_identity"])
            if expected_experiment_id is not None or expected_budget_identity is not None:
                if exp_id is None or bud_id is None:
                    raise PilotBudgetConflictError(
                        "application workspace contains historical attempt without authoritative experiment ownership"
                    )
                if exp_id != expected_experiment_id or bud_id != expected_budget_identity:
                    raise PilotBudgetConflictError(
                        "application workspace contains attempt belonging to a different experiment or budget"
                    )
            usage = (
                None if row["provider_usage_json"] is None
                else deserialize_binary_record(row["provider_usage_json"], InferenceUsage)
            )
            results.append({
                "workspace_id": str(row["workspace_id"]),
                "attempt_id": str(row["attempt_id"]),
                "operation_id": str(row["operation_id"]),
                "stage_id": str(row["stage_id"]),
                "estimated_reserved_tokens": int(row["estimated_reserved_tokens"]),
                "outcome": None if row["outcome"] is None else str(row["outcome"]),
                "provider_usage": usage,
                "experiment_id": exp_id,
                "budget_identity": bud_id,
            })
        return tuple(results)

    def inspect_paired_store_continuity(self, workspace_ids: Sequence[str]) -> dict[str, Any]:
        """Inspect application-side pairing metadata, Config A mirrors, and pilot workspace state."""
        unique_workspaces = tuple(dict.fromkeys(workspace_ids))
        with self.database.connection() as connection:
            pairing_row = connection.execute("SELECT * FROM evaluation_paired_stores WHERE singleton=1").fetchone()
            checkpoint_rows = connection.execute(
                "SELECT attempt_identity,experiment_id,budget_identity,operation_id,reserved_tokens,a_sequence "
                "FROM evaluation_sidecar_checkpoints ORDER BY a_sequence,attempt_identity"
            ).fetchall()
            eval_quota_rows = connection.execute(
                "SELECT attempt_identity,reserved_tokens FROM research_provider_quota_events "
                "WHERE attempt_identity LIKE 'evaluation:%'"
            ).fetchall()
            if unique_workspaces:
                placeholders = ",".join("?" for _ in unique_workspaces)
                ws_attempt_cnt = int(
                    connection.execute(
                        f"SELECT count(*) FROM research_attempts WHERE workspace_id IN ({placeholders})",
                        unique_workspaces,
                    ).fetchone()[0]
                )
            else:
                ws_attempt_cnt = 0
        pairing = None
        if pairing_row is not None:
            pairing = {
                "experiment_id": str(pairing_row["experiment_id"]),
                "budget_identity": str(pairing_row["budget_identity"]),
                "sidecar_store_identity": str(pairing_row["sidecar_store_identity"]),
                "pilot_workspaces": tuple(json.loads(pairing_row["pilot_workspaces_json"])),
                "pairing_state": str(pairing_row["pairing_state"]),
            }
        return {
            "pairing": pairing,
            "sidecar_checkpoints": tuple(
                {
                    "attempt_identity": str(r["attempt_identity"]),
                    "experiment_id": str(r["experiment_id"]),
                    "budget_identity": str(r["budget_identity"]),
                    "operation_id": str(r["operation_id"]),
                    "reserved_tokens": int(r["reserved_tokens"]),
                    "a_sequence": int(r["a_sequence"]),
                }
                for r in checkpoint_rows
            ),
            "eval_quota_attempt_identities": tuple(
                (str(r["attempt_identity"]).removeprefix("evaluation:"), int(r["reserved_tokens"]))
                for r in eval_quota_rows
            ),
            "workspace_attempt_count": ws_attempt_cnt,
        }

    def begin_paired_store_init(
        self,
        *,
        experiment_id: str,
        budget_identity: str,
        sidecar_store_identity: str,
        pilot_workspaces: Sequence[str],
        now_utc: datetime,
    ) -> None:
        """Record paired-store initialization intent in the application DB before creating the sidecar."""
        _check_utc(now_utc)
        ts = _timestamp(now_utc)
        ws_json = _canonical(sorted(set(pilot_workspaces)))
        with self.database.transaction() as connection:
            if connection.execute("SELECT 1 FROM evaluation_paired_stores").fetchone() is not None:
                raise PilotBudgetConflictError("paired store continuity record already exists")
            connection.execute(
                "INSERT INTO evaluation_paired_stores VALUES (1,?,?,?,?,?,?,?)",
                (experiment_id, budget_identity, sidecar_store_identity, ws_json, "initializing", ts, ts),
            )

    def activate_paired_store(
        self,
        *,
        experiment_id: str,
        budget_identity: str,
        sidecar_store_identity: str,
        now_utc: datetime,
    ) -> None:
        """Mark an initialized paired-store binding active after sidecar initialization succeeded."""
        _check_utc(now_utc)
        ts = _timestamp(now_utc)
        with self.database.transaction() as connection:
            cursor = connection.execute(
                "UPDATE evaluation_paired_stores SET pairing_state='active',updated_at_utc=? "
                "WHERE singleton=1 AND experiment_id=? AND budget_identity=? AND sidecar_store_identity=? AND pairing_state='initializing'",
                (ts, experiment_id, budget_identity, sidecar_store_identity),
            )
            if cursor.rowcount != 1:
                raise PilotBudgetConflictError("paired store activation lost its guarded initializing transition")

    def record_sidecar_checkpoint(
        self,
        *,
        attempt_identity: str,
        experiment_id: str,
        budget_identity: str,
        operation_id: str,
        reserved_tokens: int,
        a_sequence: int,
        now_utc: datetime,
    ) -> None:
        """Idempotently mirror a committed Configuration A attempt into the application DB."""
        _check_utc(now_utc)
        ts = _timestamp(now_utc)
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT experiment_id,budget_identity,operation_id,reserved_tokens,a_sequence "
                "FROM evaluation_sidecar_checkpoints WHERE attempt_identity=?",
                (attempt_identity,),
            ).fetchone()
            if existing is not None:
                if (
                    str(existing["experiment_id"]),
                    str(existing["budget_identity"]),
                    str(existing["operation_id"]),
                    int(existing["reserved_tokens"]),
                    int(existing["a_sequence"]),
                ) != (experiment_id, budget_identity, operation_id, reserved_tokens, a_sequence):
                    raise PilotBudgetConflictError("sidecar checkpoint conflicts with durable application record")
                return
            connection.execute(
                "INSERT INTO evaluation_sidecar_checkpoints VALUES (?,?,?,?,?,?,?)",
                (attempt_identity, experiment_id, budget_identity, operation_id, reserved_tokens, a_sequence, ts),
            )

    def sync_sidecar_checkpoints(
        self,
        *,
        experiment_id: str,
        budget_identity: str,
        attempts: Sequence[dict[str, Any]],
        now_utc: datetime,
    ) -> None:
        """Ensure all committed sidecar Configuration A attempts are mirrored in the application DB."""
        for item in attempts:
            seq = item.get("a_sequence")
            if seq is None:
                continue
            self.record_sidecar_checkpoint(
                attempt_identity=str(item["attempt_identity"]),
                experiment_id=experiment_id,
                budget_identity=budget_identity,
                operation_id=str(item["operation_id"]),
                reserved_tokens=int(item["reserved_tokens"]),
                a_sequence=int(seq),
                now_utc=now_utc,
            )

    def record_external_provider_event(self, *, provider_id: str, attempt_identity: str,
                                       dispatched_at_utc: datetime, reserved_tokens: int) -> None:
        """Idempotently mirror an evaluation attempt into the shared production quota ledger."""
        _check_utc(dispatched_at_utc)
        if not provider_id or not attempt_identity or reserved_tokens < 1:
            raise ValueError("external quota event identity and reservation are required")
        event_identity = _sha256(f"{provider_id}:{attempt_identity}".encode("utf-8"))
        with self.database.transaction() as connection:
            existing = connection.execute("SELECT event_identity,dispatched_at_utc,reserved_tokens FROM research_provider_quota_events WHERE provider_id=? AND attempt_identity=?",
                (provider_id, attempt_identity)).fetchone()
            expected = (event_identity, _timestamp(dispatched_at_utc), reserved_tokens)
            if existing is not None:
                actual = (existing["event_identity"], existing["dispatched_at_utc"], int(existing["reserved_tokens"]))
                if actual != expected:
                    raise PersistenceValidationError("external quota event identity has conflicting durable values")
                return
            connection.execute("INSERT INTO research_provider_quota_events VALUES (?,?,?,?,?)",
                (event_identity, provider_id, attempt_identity, _timestamp(dispatched_at_utc), reserved_tokens))

    def save_provider_cooldown(self, provider_id: str, cooldown_until_utc: datetime, *, now_utc: datetime) -> None:
        _check_utc(cooldown_until_utc); _check_utc(now_utc)
        with self.database.transaction() as connection:
            connection.execute("INSERT INTO research_provider_cooldowns VALUES (?,?,?) ON CONFLICT(provider_id) DO UPDATE SET cooldown_until_utc=CASE WHEN excluded.cooldown_until_utc>research_provider_cooldowns.cooldown_until_utc THEN excluded.cooldown_until_utc ELSE research_provider_cooldowns.cooldown_until_utc END,updated_at_utc=excluded.updated_at_utc",
                (provider_id, _timestamp(cooldown_until_utc), _timestamp(now_utc)))

    def load_provider_cooldowns(self) -> dict[str, datetime]:
        with self.database.connection() as connection:
            rows = connection.execute("SELECT provider_id,cooldown_until_utc FROM research_provider_cooldowns").fetchall()
        return {row["provider_id"]: _parse_timestamp(row["cooldown_until_utc"]) for row in rows}

    def set_operation_source_status(self, workspace_id: str, operation_id: str, status: Literal["available", "missing", "invalidated"], *, now_utc: datetime) -> None:
        _check_utc(now_utc)
        with self.database.transaction() as connection:
            cursor = connection.execute("UPDATE research_operation_source_status SET source_status=?,checked_at_utc=? WHERE workspace_id=? AND operation_id=?",
                (status, _timestamp(now_utc), workspace_id, operation_id))
            if cursor.rowcount != 1:
                raise NotFoundError("operation source status was not found")

    def operation_source_status(self, workspace_id: str, operation_id: str) -> str:
        with self.database.connection() as connection:
            row = connection.execute("SELECT source_status FROM research_operation_source_status WHERE workspace_id=? AND operation_id=?",
                (workspace_id, operation_id)).fetchone()
        return "missing" if row is None else str(row["source_status"])

    def latest_successful_response(self, workspace_id: str, operation_id: str, stage_id: str) -> ResearchInferenceResponse:
        with self.database.connection() as connection:
            row = connection.execute("SELECT a.attempt_id FROM research_attempts a JOIN research_attempt_outcomes o USING(workspace_id,attempt_id) "
                "WHERE a.workspace_id=? AND a.operation_id=? AND a.stage_id=? AND o.outcome='succeeded' ORDER BY a.attempt_number DESC LIMIT 1",
                (workspace_id, operation_id, stage_id)).fetchone()
        if row is None:
            raise NotFoundError("completed stage has no successful attempt")
        return self.load_attempt_response(workspace_id, row["attempt_id"])

    def list_stage_ids(self, workspace_id: str, operation_id: str) -> tuple[str, ...]:
        with self.database.connection() as connection:
            rows = connection.execute("SELECT stage_id FROM research_stages WHERE workspace_id=? AND operation_id=? ORDER BY stage_id",
                (workspace_id, operation_id)).fetchall()
        return tuple(row["stage_id"] for row in rows)

    def load_prepared_manifest_for_stage(self, workspace_id: str, operation_id: str, stage_id: str) -> PreparedEvidenceManifest:
        with self.database.connection() as connection:
            row = connection.execute("SELECT manifest_id FROM research_prepared_requests WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                (workspace_id, operation_id, stage_id)).fetchone()
        if row is None:
            raise NotFoundError("stage has no persisted prepared request")
        return self.load_manifest(workspace_id, row["manifest_id"])

    def _insert_manifest(self, connection: sqlite3.Connection, manifest: PreparedEvidenceManifest,
                         created_at_utc: datetime) -> None:
        payload = _manifest_storage_payload(manifest)
        existing = connection.execute("SELECT manifest_json,content_sha256,manifest_version FROM research_manifests "
            "WHERE workspace_id=? AND manifest_id=?", (manifest.scope.workspace_id, manifest.manifest_id)).fetchone()
        if existing is not None:
            # Reuse is permitted only after revalidating the immutable payload and
            # its relational canonical-source bindings through the public load path.
            stored = self.load_manifest(manifest.scope.workspace_id, manifest.manifest_id)
            if (existing["manifest_version"] != manifest.manifest_version or
                    existing["content_sha256"] != _sha256(existing["manifest_json"].encode("utf-8")) or
                    stored.model_dump(mode="python") != manifest.model_dump(mode="python")):
                raise ResearchPersistenceConflict("manifest identity conflicts with immutable stored content")
            return
        connection.execute("INSERT INTO research_manifests VALUES (?,?,?,?,?,?)", (
            manifest.scope.workspace_id, manifest.manifest_id, manifest.manifest_version,
            _sha256(payload.encode("utf-8")), payload, _timestamp(created_at_utc)))
        for ordinal, binding in enumerate(manifest.candidate_bindings):
            candidate = binding.candidate
            connection.execute("INSERT INTO research_manifest_bindings VALUES (?,?,?,?,?)", (
                manifest.scope.workspace_id, manifest.manifest_id, ordinal,
                candidate.snapshot_id, candidate.evidence_id))

    def save_manifest(self, manifest: PreparedEvidenceManifest, *, created_at_utc: datetime) -> None:
        manifest = validate_prepared_manifest(manifest)
        _check_utc(created_at_utc)
        with self.database.transaction() as connection:
            self.repository._require_workspace(connection, manifest.scope.workspace_id)
            self._insert_manifest(connection, manifest, created_at_utc)

    def load_manifest(self, workspace_id: str, manifest_id: str) -> PreparedEvidenceManifest:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM research_manifests WHERE workspace_id=? AND manifest_id=?",
                (workspace_id, manifest_id)).fetchone()
            stored_bindings = connection.execute(
                "SELECT snapshot_id,evidence_id FROM research_manifest_bindings "
                "WHERE workspace_id=? AND manifest_id=? ORDER BY ordinal",
                (workspace_id, manifest_id)).fetchall()
        if row is None:
            raise NotFoundError("research manifest not found in this workspace")
        raw = row["manifest_json"]
        if _sha256(raw.encode("utf-8")) != row["content_sha256"]:
            raise PersistenceValidationError("persisted manifest digest mismatch")
        envelope = binary_safe_loads(raw)
        if not isinstance(envelope, dict) or set(envelope) != {"storage_version", "manifest", "asset_refs"} or envelope["storage_version"] != "research-manifest-asset-ref-v1":
            raise PersistenceValidationError("persisted manifest envelope is invalid")
        body = envelope["manifest"]
        restored_assets: dict[int, bytes] = {}
        candidates = {item["candidate"]["evidence_id"]: item["candidate"]["snapshot_id"]
                      for item in body["candidate_bindings"]}
        for ref in envelope["asset_refs"]:
            index = ref["index"]
            representation = body["representations"][index]
            if (representation["asset_id"], representation["content_sha256"], representation["media_type"],
                    representation["evidence_id"]) != (ref["asset_id"], ref["content_sha256"],
                    ref["media_type"], ref["evidence_id"]):
                raise PersistenceValidationError("persisted manifest asset reference mismatch")
            snapshot_id = candidates.get(ref["evidence_id"])
            reference = AssetReference(asset_id=ref["asset_id"], content_sha256=ref["content_sha256"],
                                       media_type=ref["media_type"])
            path = self.repository.resolve_snapshot_asset(workspace_id, snapshot_id, reference)
            relative_path = path.relative_to(self.repository.assets.root).as_posix()
            restored_assets[index] = self.repository.assets.read_verified(relative_path,
                                                                           ref["content_sha256"])
        for index, content in restored_assets.items():
            body["representations"][index]["asset_bytes"] = content
        manifest = PreparedEvidenceManifest.model_validate(_normalize_for_model(body, PreparedEvidenceManifest))
        if manifest.manifest_id != manifest_id or manifest.scope.workspace_id != workspace_id:
            raise PersistenceValidationError("persisted manifest identity or ownership mismatch")
        expected_bindings = tuple((item.candidate.snapshot_id, item.candidate.evidence_id)
                                  for item in manifest.candidate_bindings)
        if tuple((item["snapshot_id"], item["evidence_id"]) for item in stored_bindings) != expected_bindings:
            raise PersistenceValidationError("persisted relational source bindings disagree with manifest")
        return validate_prepared_manifest(manifest)

    def load_prepared_manifest(self, workspace_id: str, operation_id: str,
                               stage_id: str) -> PreparedEvidenceManifest:
        """Load the authoritative manifest bound by a durable prepared stage."""
        with self.database.connection() as connection:
            row = connection.execute("SELECT manifest_id FROM research_prepared_requests "
                "WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                (workspace_id, operation_id, stage_id)).fetchone()
        if row is None:
            raise NotFoundError("prepared research manifest was not found for this stage")
        return self.load_manifest(workspace_id, row["manifest_id"])

    def save_stage(self, stage: ResearchStageContract, initial_state: ResearchStageState) -> None:
        stage = _revalidate_record(stage, ResearchStageContract)
        initial_state = _revalidate_record(initial_state, ResearchStageState)
        if (stage.workspace_id, stage.operation_id, stage.stage_id) != (
                initial_state.workspace_id, initial_state.operation_id, initial_state.stage_id) or (
                initial_state.state, initial_state.state_version) != ("pending", 1):
            raise PersistenceValidationError("stage state does not bind its stage contract")
        with self.database.transaction() as connection:
            row = connection.execute("SELECT o.operation_json,o.operation_identity,o.authorization_id,a.authorization_json,"
                "a.authorization_identity,a.contract_version AS authorization_version,a.consent_receipt_identity,"
                "a.issued_at_utc,a.expires_at_utc "
                "FROM research_operations o JOIN research_authorizations a USING(workspace_id,authorization_id) "
                "WHERE o.workspace_id=? AND o.operation_id=?", (stage.workspace_id, stage.operation_id)).fetchone()
            if row is None:
                raise NotFoundError("stage operation was not found")
            operation = deserialize_binary_record(row["operation_json"], ResearchOperationContract)
            authorization = deserialize_binary_record(row["authorization_json"], ResearchAuthorizationContract)
            if (operation.operation_identity != row["operation_identity"] or
                    operation.authorization_id != row["authorization_id"] or
                    authorization.authorization_id != row["authorization_id"] or
                    (authorization.authorization_identity, authorization.contract_version,
                     authorization.consent_receipt_identity, _timestamp(authorization.issued_at_utc),
                     _timestamp(authorization.expires_at_utc)) != (row["authorization_identity"],
                     row["authorization_version"], row["consent_receipt_identity"],
                     row["issued_at_utc"], row["expires_at_utc"]) or
                    authorization.workspace_id != stage.workspace_id or
                    stage.stage_permission.stage != stage.stage_id or
                    stage.stage_permission not in authorization.stages):
                raise PersistenceValidationError("stage permission is not present in its operation authorization")
            connection.execute("INSERT INTO research_stages VALUES (?,?,?,?,?,?,?,?,?,?)", (
                stage.workspace_id, stage.operation_id, stage.stage_id, stage.stage_identity,
                stage.contract_version, stage.configuration_identity, stage.capability_profile_identity,
                stage.accounting_policy_identity, binary_safe_dumps(stage), _timestamp(stage.created_at_utc)))
            connection.execute("INSERT INTO research_stage_state VALUES (?,?,?,?,?,?)", (
                initial_state.workspace_id, initial_state.operation_id, initial_state.stage_id,
                initial_state.state, initial_state.state_version, _timestamp(initial_state.updated_at_utc)))

    def save_attempt(self, attempt: ResearchAttemptContract) -> None:
        attempt = _revalidate_record(attempt, ResearchAttemptContract)
        with self.database.transaction() as connection:
            prepared = connection.execute("SELECT request_identity,payload_identity,accounting_identity FROM research_prepared_requests "
                "WHERE workspace_id=? AND operation_id=? AND stage_id=?",
                (attempt.workspace_id, attempt.operation_id, attempt.stage_id)).fetchone()
            if prepared is None or (prepared["request_identity"], prepared["payload_identity"],
                    prepared["accounting_identity"]) != (attempt.request_identity, attempt.payload_identity,
                    attempt.accounting_identity):
                raise PersistenceValidationError("attempt identities do not match the persisted prepared request")
            connection.execute("INSERT INTO research_attempts(workspace_id,attempt_id,operation_id,stage_id,attempt_number,"
                "request_identity,payload_identity,accounting_identity,estimated_reserved_tokens,started_at_utc,contract_version) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                attempt.workspace_id, attempt.attempt_id, attempt.operation_id, attempt.stage_id,
                attempt.attempt_number, attempt.request_identity, attempt.payload_identity,
                attempt.accounting_identity, attempt.estimated_reserved_tokens, _timestamp(attempt.started_at_utc),
                attempt.contract_version))

    def save_attempt_outcome(self, outcome: ResearchAttemptOutcome) -> None:
        outcome = _revalidate_record(outcome, ResearchAttemptOutcome)
        usage = None if outcome.provider_usage is None else binary_safe_dumps(outcome.provider_usage)
        transport = None if outcome.transport is None else binary_safe_dumps(outcome.transport)
        with self.database.transaction() as connection:
            connection.execute("INSERT INTO research_attempt_outcomes(workspace_id,attempt_id,outcome,provider_usage_json,"
                "transport_metadata_json,failure_category,completed_at_utc,contract_version) VALUES (?,?,?,?,?,?,?,?)", (
                outcome.workspace_id, outcome.attempt_id, outcome.outcome, usage, transport,
                outcome.failure_category, _timestamp(outcome.completed_at_utc), outcome.contract_version))

    def _prepare_result_bundle(
        self,
        result: ResearchResultContract,
        dependencies: tuple[ResearchResultDependency, ...] = (),
        *,
        provenance: ResearchResultProvenance,
    ) -> tuple[
        ResearchResultContract,
        tuple[ResearchResultDependency, ...],
        ResearchResultProvenance,
        str,
    ]:
        result = _revalidate_record(result, ResearchResultContract)
        provenance = _revalidate_record(provenance, ResearchResultProvenance)
        dependencies = tuple(
            ResearchResultDependency.model_validate(item.model_dump(mode="python"))
            for item in dependencies
        )
        if any((item.workspace_id, item.result_id) != (result.workspace_id, result.result_id)
               for item in dependencies):
            raise OwnershipError("result dependency belongs to a different workspace or result")
        if (provenance.workspace_id, provenance.result_id, provenance.operation_id, provenance.stage_id) != (
                result.workspace_id, result.result_id, result.operation_id, result.stage_id):
            raise PersistenceValidationError("result provenance does not bind its result")
        if provenance.kind == "local" and result.transport_outcome != "not_dispatched":
            raise PersistenceValidationError("local result provenance cannot claim a provider outcome")
        payload = binary_safe_dumps(result.result)
        return result, dependencies, provenance, payload

    def _save_result_bundle_in_tx(
        self,
        connection: sqlite3.Connection,
        result: ResearchResultContract,
        dependencies: tuple[ResearchResultDependency, ...],
        provenance: ResearchResultProvenance,
        payload: str,
    ) -> None:
        seen_dependency_numbers = set()
        for dependency in dependencies:
            if dependency.dependency_number in seen_dependency_numbers:
                raise PersistenceValidationError("result dependencies contain duplicate ordering numbers")
            seen_dependency_numbers.add(dependency.dependency_number)
            if dependency.dependency_kind == "result":
                target_id = dependency.target_result_id
                target_row = connection.execute("SELECT 1 FROM research_results WHERE workspace_id=? AND result_id=?",
                    (result.workspace_id, target_id)).fetchone()
                if target_row is None:
                    raise PersistenceValidationError("required result dependency does not exist in this workspace")
                target_result, _ = self.load_result(result.workspace_id, target_id)
                base_valid = (target_result.transport_outcome in {"succeeded", "not_dispatched"} and
                              target_result.application_validation == "valid")
                if dependency.dependency_role == "candidate_input":
                    role_valid = (target_result.transport_outcome == "succeeded" and
                        target_result.semantic_verification in {"unverified", "pending", "not_requested"})
                elif dependency.dependency_role == "required_premise":
                    role_valid = (target_result.transport_outcome == "succeeded" and
                        target_result.semantic_verification == "supported")
                    if role_valid and _is_claim_verification_result(target_result):
                        _require_supported_claim_verification_format(target_result)
                    if role_valid and _is_relationship_verification_result(target_result):
                        _require_supported_relationship_verification_format(target_result)
                elif dependency.dependency_role == "coverage_record":
                    role_valid = (target_result.transport_outcome == "succeeded" and
                        target_result.semantic_verification in {"supported", "unsupported", "insufficient", "unverified"})
                else:
                    role_valid = target_result.semantic_verification in {"supported", "not_requested"}
                if not base_valid or not role_valid:
                    raise PersistenceValidationError("required result dependency is incomplete or ineligible")
                if dependency.dependency_role == "candidate_input":
                    self.validate_prerequisite_results(result.workspace_id, (target_id,),
                        eligibility="verification_candidate")
                elif dependency.dependency_role == "required_premise":
                    self.validate_prerequisite_results(result.workspace_id, (target_id,),
                        eligibility="verified_finalization")
                elif dependency.dependency_role == "coverage_record":
                    self.validate_prerequisite_results(result.workspace_id, (target_id,), eligibility="valid")
                cycle = connection.execute("WITH RECURSIVE reaches(result_id) AS (SELECT ? UNION "
                    "SELECT d.target_result_id FROM research_result_dependencies d JOIN reaches r ON d.result_id=r.result_id "
                    "WHERE d.workspace_id=? AND d.dependency_kind='result') SELECT 1 FROM reaches WHERE result_id=? LIMIT 1",
                    (target_id, result.workspace_id, result.result_id)).fetchone()
                if cycle is not None:
                    raise PersistenceValidationError("result dependency would create a circular relationship")
            elif dependency.dependency_kind == "manifest":
                target_manifest = self.load_manifest(result.workspace_id, dependency.manifest_id)
                from scholarlens.core.research_scheduler import validate_authoritative_manifest
                validate_authoritative_manifest(self.repository, target_manifest)
            else:
                try:
                    extraction = self.repository.completed_snapshot(result.workspace_id, dependency.snapshot_id)
                except Exception:
                    raise PersistenceValidationError("required evidence dependency source is unavailable") from None
                evidence_ids = {item.evidence_id for item in extraction.collection.evidence}
                if dependency.evidence_id not in evidence_ids:
                    raise PersistenceValidationError("required evidence dependency is absent from its snapshot")
                with self.database.connection() as source_connection:
                    assets = source_connection.execute("SELECT asset_id FROM evidence_assets WHERE workspace_id=? AND snapshot_id=? AND evidence_id=?",
                        (result.workspace_id, dependency.snapshot_id, dependency.evidence_id)).fetchall()
                for asset in assets:
                    try:
                        self.repository.get_asset(result.workspace_id, asset["asset_id"])
                    except Exception:
                        raise PersistenceValidationError("required evidence dependency asset is unavailable") from None
        if provenance.kind == "inference_attempt":
            attempt = connection.execute("SELECT a.operation_id,a.stage_id,p.manifest_id,o.outcome "
                "FROM research_attempts a JOIN research_prepared_requests p ON p.workspace_id=a.workspace_id "
                "AND p.operation_id=a.operation_id AND p.stage_id=a.stage_id "
                "LEFT JOIN research_attempt_outcomes o USING(workspace_id,attempt_id) "
                "WHERE a.workspace_id=? AND a.attempt_id=?", (result.workspace_id, provenance.attempt_id)).fetchone()
            if attempt is None or (attempt["operation_id"], attempt["stage_id"], attempt["manifest_id"]) != (
                    result.operation_id, result.stage_id, result.manifest_id):
                raise PersistenceValidationError("result inference attempt does not match its operation stage")
            expected_transport = {"succeeded": "succeeded", "provider_rejected": "rejected",
                "rate_limited": "rejected", "response_unusable": "unknown", "outcome_unknown": "unknown"}.get(attempt["outcome"])
            if expected_transport is None or result.transport_outcome != expected_transport:
                raise PersistenceValidationError("result transport outcome differs from its persisted attempt")
            if result.transport_outcome == "not_dispatched":
                raise PersistenceValidationError("inference-attempt result cannot claim a local transport outcome")
        connection.execute("INSERT INTO research_result_provenance VALUES (?,?,?,?,?,?,?,?,?)", (
            provenance.workspace_id, provenance.result_id, provenance.contract_version,
            provenance.operation_id, provenance.stage_id, provenance.kind, provenance.attempt_id,
            provenance.provenance_identity, binary_safe_dumps(provenance)))
        connection.execute("INSERT INTO research_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
            result.workspace_id, result.result_id, result.operation_id, result.stage_id,
            result.manifest_id, result.contract_version, result.transport_outcome,
            result.application_validation, result.semantic_verification, _sha256(payload.encode("utf-8")),
            payload, _timestamp(result.created_at_utc)))
        for dependency in dependencies:
            connection.execute("INSERT INTO research_result_dependencies VALUES (?,?,?,?,?,?,?,?,?)", (
                dependency.workspace_id, dependency.result_id, dependency.dependency_number,
                dependency.dependency_kind, dependency.target_result_id, dependency.manifest_id,
                dependency.snapshot_id, dependency.evidence_id, dependency.dependency_identity))

    def save_result_bundle(self, result: ResearchResultContract,
                           dependencies: tuple[ResearchResultDependency, ...] = (), *,
                           provenance: ResearchResultProvenance) -> None:
        prepared = self._prepare_result_bundle(result, dependencies, provenance=provenance)
        with self.database.transaction() as connection:
            self._save_result_bundle_in_tx(connection, *prepared)

    def save_verified_finalization(self, *, workspace_id: str, workflow_id: str,
            result: ResearchResultContract, dependencies: tuple[ResearchResultDependency, ...],
            provenance: ResearchResultProvenance, semantic_identity: str,
            final_state: str, workflow, snapshot, expected_state_version: int,
            now_utc: datetime | None = None) -> ResearchResultContract:
        """Validate and commit a revision under one SQLite write lock."""
        with self.database.transaction() as connection:
            return self._save_verified_finalization_in_tx(connection, workspace_id=workspace_id,
                workflow_id=workflow_id, result=result, dependencies=dependencies,
                provenance=provenance, semantic_identity=semantic_identity, final_state=final_state,
                workflow=workflow, snapshot=snapshot, expected_state_version=expected_state_version,
                now_utc=now_utc)

    def _save_verified_finalization_in_tx(self, connection: sqlite3.Connection, *,
            workspace_id: str, workflow_id: str, result: ResearchResultContract,
            dependencies: tuple[ResearchResultDependency, ...], provenance: ResearchResultProvenance,
            semantic_identity: str, final_state: str, workflow, snapshot,
            expected_state_version: int, now_utc: datetime | None) -> ResearchResultContract:
        """Reopen every independent dependency while BEGIN IMMEDIATE excludes concurrent writers."""
        from scholarlens.core.verified_workflow import (VerifiedWorkflowContract,
            build_verified_finalization, finalization_dependencies, finalization_workflow_state)
        if not isinstance(result.result, dict):
            raise PersistenceValidationError("finalization result payload must be an object")
        try:
            workflow = VerifiedWorkflowContract.model_validate_json(json.dumps(workflow.model_dump(mode="json")))
        except (AttributeError, TypeError, ValueError) as exc:
            raise PersistenceValidationError("finalization workflow contract is invalid") from exc
        workflow_before = connection.execute("SELECT workflow_json,state_version FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
            (workspace_id, workflow_id)).fetchone()
        if workflow_before is None:
            raise PersistenceValidationError("finalization workflow does not exist")
        durable_contract = VerifiedWorkflowContract.model_validate_json(json.dumps(json.loads(workflow_before["workflow_json"])))
        from scholarlens.core.verified_workflow import _same_canonical_value
        if (workflow.workflow_id != workflow_id or workflow.workspace_id != workspace_id or
                not _same_canonical_value(workflow, durable_contract)):
            raise PersistenceValidationError("finalization workflow identity or source revision changed")
        authoritative = build_verified_finalization(self, workflow)
        if snapshot != authoritative:
            raise PersistenceValidationError("finalization snapshot is not the authoritative complete result")
        if (result.result.get("snapshot") != authoritative.model_dump(mode="json") or
                result.result.get("semantic_identity") != authoritative.semantic_identity or
                semantic_identity != authoritative.semantic_identity or
                final_state != finalization_workflow_state(authoritative) or
                result.semantic_verification != authoritative.semantic_status or
                provenance.kind != "local"):
            raise PersistenceValidationError("finalization payload or outcome differs from authoritative eligibility")
        expected_dependencies = finalization_dependencies(authoritative, result.result_id)
        if tuple(dependencies) != expected_dependencies:
            raise PersistenceValidationError("finalization dependencies differ from authoritative snapshot bindings")
        if (result.workspace_id != workspace_id or provenance.workspace_id != workspace_id or
                not isinstance(semantic_identity, str) or len(semantic_identity) != 64 or
                final_state not in {"finalized", "partial", "abstained"} or
                result.result.get("semantic_identity") != semantic_identity):
            raise PersistenceValidationError("finalization identity, workspace, or state is invalid")
        prepared = self._prepare_result_bundle(result, dependencies, provenance=provenance)
        now = _timestamp(now_utc or datetime.now(timezone.utc))
        workflow_row = connection.execute("SELECT state,state_version FROM research_workflows WHERE workspace_id=? AND workflow_id=?",
            (workspace_id, workflow_id)).fetchone()
        if workflow_row is None:
            raise PersistenceValidationError("finalization workflow does not exist")
        prior = connection.execute("SELECT result_id,revision FROM research_workflow_finalizations WHERE workspace_id=? AND workflow_id=? AND semantic_identity=?",
            (workspace_id, workflow_id, semantic_identity)).fetchone()
        if prior is not None:
            existing, existing_provenance = self.load_result(workspace_id, prior["result_id"])
            expected = prepared[0]
            if (existing.result != expected.result or existing.operation_id != expected.operation_id or
                    existing.stage_id != expected.stage_id or existing.manifest_id != expected.manifest_id or
                    existing.transport_outcome != expected.transport_outcome or
                    existing.application_validation != expected.application_validation or
                    existing.semantic_verification != expected.semantic_verification or
                    existing_provenance.kind != provenance.kind or
                    existing_provenance.operation_id != provenance.operation_id or
                    existing_provenance.stage_id != provenance.stage_id):
                raise ResearchPersistenceConflict("finalization semantic identity already exists with incompatible content")
            actual_rows = connection.execute("SELECT * FROM research_result_dependencies WHERE workspace_id=? AND result_id=? ORDER BY dependency_number",
                (workspace_id, prior["result_id"])).fetchall()
            actual = []
            for row in actual_rows:
                dep_role = next((role for role in ("candidate_input", "required_premise", "coverage_record")
                    if row["dependency_identity"].startswith(role + ":")), "prerequisite")
                actual.append((row["dependency_number"], row["dependency_kind"], dep_role,
                    row["target_result_id"], row["manifest_id"], row["snapshot_id"], row["evidence_id"]))
            expected_deps = [(item.dependency_number, item.dependency_kind, item.dependency_role,
                item.target_result_id, item.manifest_id, item.snapshot_id, item.evidence_id)
                for item in prepared[1]]
            if actual != expected_deps:
                raise ResearchPersistenceConflict("finalization semantic identity has incompatible dependencies")
            return existing
        if workflow_row["state_version"] != expected_state_version:
            raise PersistenceValidationError("workflow changed between authoritative finalization validation and commit")
        revision = int(connection.execute("SELECT coalesce(max(revision),0)+1 FROM research_workflow_finalizations WHERE workspace_id=? AND workflow_id=?",
            (workspace_id, workflow_id)).fetchone()[0])
        self._save_result_bundle_in_tx(connection, *prepared)
        connection.execute("INSERT INTO research_workflow_finalizations(workspace_id,workflow_id,result_id,revision,semantic_identity) VALUES (?,?,?,?,?)",
            (workspace_id, workflow_id, result.result_id, revision, semantic_identity))
        connection.execute("UPDATE research_workflows SET state=?,checkpoint='finalization_complete',state_version=state_version+1,updated_at_utc=? WHERE workspace_id=? AND workflow_id=?",
            (final_state, now, workspace_id, workflow_id))
        return result

    def save_result_bundles(
        self,
        bundles: tuple[tuple[ResearchResultContract, tuple[ResearchResultDependency, ...], ResearchResultProvenance], ...],
    ) -> None:
        """Persist multiple validated result bundles atomically in one transaction."""
        if not bundles:
            raise PersistenceValidationError("at least one result bundle is required")
        prepared = tuple(
            self._prepare_result_bundle(result, dependencies, provenance=provenance)
            for result, dependencies, provenance in bundles
        )
        result_keys = {(item[0].workspace_id, item[0].result_id) for item in prepared}
        if len(result_keys) != len(prepared):
            raise PersistenceValidationError("result bundles contain duplicate result identities")
        with self.database.transaction() as connection:
            for item in prepared:
                self._save_result_bundle_in_tx(connection, *item)

    def validate_prerequisite_results(self, workspace_id: str, result_ids: tuple[str, ...], *,
                                     eligibility: ResearchResultEligibility = "valid") -> tuple[ResearchResultContract, ...]:
        """Load and validate persisted prerequisite results and their transitive dependencies."""
        allowed_eligibility = {"valid", "verification_candidate", "verified_finalization"}
        if not isinstance(eligibility, str) or eligibility not in allowed_eligibility:
            raise PersistenceValidationError("unknown prerequisite eligibility mode")
        if len(result_ids) != len(set(result_ids)):
            raise PersistenceValidationError("prerequisite result identities must be unique")
        visited: set[tuple[str, str]] = set()
        visiting: set[str] = set()
        loaded: dict[tuple[str, str], ResearchResultContract] = {}

        def visit(result_id: str, requirement: str) -> ResearchResultContract:
            if result_id in visiting:
                raise PersistenceValidationError("persisted result dependencies contain a cycle")
            key = (result_id, requirement)
            if key in visited:
                return loaded[key]
            visiting.add(result_id)
            result, provenance = self.load_result(workspace_id, result_id)
            historical = requirement == "historical_prerequisite"
            allowed_transport = ({"succeeded", "not_dispatched"} if historical else
                {"succeeded", "not_dispatched"} if requirement == "valid" and provenance.kind == "local" else
                {"succeeded"})
            if result.transport_outcome not in allowed_transport or result.application_validation != "valid":
                raise PersistenceValidationError("prerequisite result is not transport-successful and application-valid")
            if requirement == "verification_candidate":
                if result.semantic_verification not in {"unverified", "pending", "not_requested"}:
                    raise PersistenceValidationError("verification candidate is not an unverified result")
            elif requirement in {"verified_finalization", "supported_premise"} and result.semantic_verification != "supported":
                raise PersistenceValidationError("verified finalization requires supported prerequisite findings")
            elif requirement in {"verified_finalization", "supported_premise"}:
                if _is_claim_verification_result(result):
                    _require_supported_claim_verification_format(result)
                if _is_relationship_verification_result(result):
                    _require_supported_relationship_verification_format(result)
            elif historical and result.semantic_verification not in {"supported", "not_requested"}:
                raise PersistenceValidationError("historical prerequisite is unsupported or incomplete")
            operation = self.load_operation_contract(workspace_id, result.operation_id)
            authorization = self.load_authorization(workspace_id, operation.authorization_id)
            stage, stage_state = self.load_stage(workspace_id, result.operation_id, result.stage_id)
            if stage.stage_permission not in authorization.stages or stage_state.state != "completed":
                raise PersistenceValidationError("prerequisite result has no completed authorized stage")
            if result.transport_outcome == "succeeded":
                manifest = self.load_manifest(workspace_id, result.manifest_id)
                from scholarlens.core.research_scheduler import (manifest_permissions,
                    validate_authoritative_manifest)
                validate_authoritative_manifest(self.repository, manifest)
                if not set(manifest.scope.paper_ids).issubset(authorization.paper_ids):
                    raise PersistenceValidationError("prerequisite manifest is outside persisted authorization scope")
                request, payload, accounting = self.load_prepared_request(workspace_id,
                    result.operation_id, result.stage_id, manifest)
                evidence_ids, representation_ids, caption_ids = manifest_permissions(manifest, request.selected_aliases)
                if (not set(evidence_ids).issubset(authorization.permitted_evidence_ids) or
                        not set(representation_ids).issubset(authorization.permitted_representations) or
                        not set(caption_ids).issubset(authorization.permitted_caption_relationships)):
                    raise PersistenceValidationError("prerequisite manifest exceeds persisted evidence authorization")
                if provenance.kind == "inference_attempt":
                    attempt = self.load_attempt(workspace_id, provenance.attempt_id)
                    outcome = self.load_attempt_outcome(workspace_id, provenance.attempt_id)
                    if (attempt.operation_id, attempt.stage_id, outcome.outcome) != (
                            result.operation_id, result.stage_id, "succeeded"):
                        raise PersistenceValidationError("prerequisite result attempt binding is invalid")
                    if (attempt.request_identity, attempt.payload_identity, attempt.accounting_identity) != (
                            request.request_identity, payload.payload_identity, accounting_identity(accounting)):
                        raise PersistenceValidationError("prerequisite result identities differ from its exact prepared attempt")
                    response = self.load_attempt_response(workspace_id, provenance.attempt_id)
                    if response.request_identity != attempt.request_identity:
                        raise PersistenceValidationError("prerequisite response does not match its attempt")
            with self.database.connection() as connection:
                rows = connection.execute("SELECT * FROM research_result_dependencies WHERE workspace_id=? AND result_id=? ORDER BY dependency_number",
                    (workspace_id, result_id)).fetchall()
            for row in rows:
                stored_identity = row["dependency_identity"]
                dependency_role = next((role for role in ("candidate_input", "required_premise", "coverage_record")
                    if stored_identity.startswith(role + ":")), "prerequisite")
                dependency = ResearchResultDependency(workspace_id=row["workspace_id"], result_id=row["result_id"],
                    dependency_number=row["dependency_number"], dependency_kind=row["dependency_kind"],
                    dependency_role=dependency_role,
                    target_result_id=row["target_result_id"], manifest_id=row["manifest_id"],
                    snapshot_id=row["snapshot_id"], evidence_id=row["evidence_id"],
                    dependency_identity=stored_identity)
                if dependency.dependency_kind == "result":
                    requirement = {"candidate_input": "verification_candidate",
                        "required_premise": "supported_premise",
                        "coverage_record": "coverage_record",
                        "prerequisite": "historical_prerequisite"}[dependency.dependency_role]
                    visit(dependency.target_result_id, requirement)
                elif dependency.dependency_kind == "manifest":
                    dependency_manifest = self.load_manifest(workspace_id, dependency.manifest_id)
                    from scholarlens.core.research_scheduler import validate_authoritative_manifest
                    validate_authoritative_manifest(self.repository, dependency_manifest)
                else:
                    extraction = self.repository.completed_snapshot(workspace_id, dependency.snapshot_id)
                    if dependency.evidence_id not in {item.evidence_id for item in extraction.collection.evidence}:
                        raise PersistenceValidationError("prerequisite evidence identity is unavailable")
                    with self.database.connection() as source_connection:
                        assets = source_connection.execute("SELECT asset_id FROM evidence_assets WHERE workspace_id=? AND snapshot_id=? AND evidence_id=?",
                            (workspace_id, dependency.snapshot_id, dependency.evidence_id)).fetchall()
                    for asset in assets:
                        self.repository.get_asset(workspace_id, asset["asset_id"])
            visiting.remove(result_id)
            visited.add(key)
            loaded[key] = result
            return result

        return tuple(visit(result_id, eligibility) for result_id in result_ids)

    def eligible_reusable_result(self, workspace_id: str, result_id: str, *,
                                 eligibility: ResearchResultEligibility = "valid") -> ResearchResultContract:
        """Validate a historical result before a future workflow considers reuse."""
        return self.validate_prerequisite_results(workspace_id, (result_id,), eligibility=eligibility)[0]

    def save_cache(self, cache: ResearchCacheContract) -> None:
        cache = _revalidate_record(cache, ResearchCacheContract)
        with self.database.transaction() as connection:
            self.repository._require_workspace(connection, cache.workspace_id)
            connection.execute("INSERT INTO research_cache_entries VALUES (?,?,?,?,?,?,?,?)", (
                cache.workspace_id, cache.cache_identity, cache.contract_version,
                cache.configuration_identity, cache.input_identity, binary_safe_dumps(cache),
                _timestamp(cache.created_at_utc),
                None if cache.expires_at_utc is None else _timestamp(cache.expires_at_utc)))

    def load_cache(self, workspace_id: str, cache_identity: str) -> ResearchCacheContract:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM research_cache_entries "
                "WHERE workspace_id=? AND cache_identity=?", (workspace_id, cache_identity)).fetchone()
        if row is None:
            raise NotFoundError("research cache entry was not found")
        cache = deserialize_binary_record(row["cache_json"], ResearchCacheContract)
        if (cache.workspace_id, cache.cache_identity, cache.contract_version,
                cache.configuration_identity, cache.input_identity,
                _timestamp(cache.created_at_utc), None if cache.expires_at_utc is None else _timestamp(cache.expires_at_utc)) != (
                workspace_id, cache_identity, row["contract_version"], row["configuration_identity"],
                row["input_identity"], row["created_at_utc"], row["expires_at_utc"]):
            raise PersistenceValidationError("persisted cache contract disagrees with relational identity metadata")
        return cache

    def eligible_cache(self, workspace_id: str, *, configuration_identity: str, input_identity: str,
                       workflow_identity: str, prompt_identity: str, schema_identity: str,
                       source_snapshot_ids: tuple[str, ...], manifest_ids: tuple[str, ...],
                       index_ids: tuple[str, ...], now_utc: datetime,
                       index_bindings: tuple[tuple[str, str, str], ...] = ()) -> ResearchCacheContract | None:
        """Return a cache only when all request and current source identities still match."""
        _check_utc(now_utc)
        identity_values = {"workspace_id": workspace_id, "configuration_identity": configuration_identity,
            "input_identity": input_identity, "workflow_identity": workflow_identity,
            "prompt_identity": prompt_identity, "schema_identity": schema_identity,
            "source_snapshot_ids": source_snapshot_ids, "manifest_ids": manifest_ids, "index_ids": index_ids,
            "index_bindings": index_bindings,
            "cache": None, "created_at_utc": now_utc}
        identity = ResearchCacheContract.build(**identity_values).cache_identity
        try:
            cache = self.load_cache(workspace_id, identity)
        except NotFoundError:
            return None
        if cache.expires_at_utc is not None and now_utc >= cache.expires_at_utc:
            self.invalidate_cache(workspace_id, identity)
            return None
        try:
            for snapshot_id in cache.source_snapshot_ids:
                extraction = self.repository.completed_snapshot(workspace_id, snapshot_id)
                document = self.repository.get_document(workspace_id, extraction.snapshot.document_id)
                if document.pdf_sha256 != extraction.snapshot.pdf_sha256:
                    raise PersistenceValidationError("cache source fingerprint changed")
            from scholarlens.core.research_scheduler import validate_authoritative_manifest
            for manifest_id in cache.manifest_ids:
                validate_authoritative_manifest(self.repository, self.load_manifest(workspace_id, manifest_id))
            with self.database.connection() as connection:
                for index_id in cache.index_ids:
                    row = connection.execute("SELECT state FROM retrieval_indexes WHERE workspace_id=? AND index_id=?",
                        (workspace_id, index_id)).fetchone()
                    if row is None or row["state"] != "ready":
                        raise PersistenceValidationError("cache retrieval index is unavailable or invalidated")
                for index_id, snapshot_id, config_id in cache.index_bindings:
                    row = connection.execute("SELECT snapshot_id,config_id,state FROM retrieval_indexes WHERE workspace_id=? AND index_id=?",
                        (workspace_id, index_id)).fetchone()
                    if row is None or (row["snapshot_id"], row["config_id"], row["state"]) != (snapshot_id, config_id, "ready"):
                        raise PersistenceValidationError("cache retrieval index configuration or source changed")
        except Exception:
            self.invalidate_cache(workspace_id, identity)
            return None
        return cache

    def invalidate_cache(self, workspace_id: str, cache_identity: str) -> None:
        with self.database.transaction() as connection:
            connection.execute("DELETE FROM research_cache_entries WHERE workspace_id=? AND cache_identity=?",
                (workspace_id, cache_identity))

    def load_operation_contract(self, workspace_id: str, operation_id: str) -> ResearchOperationContract:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM research_operations "
                "WHERE workspace_id=? AND operation_id=?", (workspace_id, operation_id)).fetchone()
        if row is None:
            raise NotFoundError("research operation was not found")
        operation = deserialize_binary_record(row["operation_json"], ResearchOperationContract)
        if (operation.workspace_id, operation.operation_id, operation.operation_identity,
                operation.contract_version, operation.authorization_id, operation.manifest_id,
                _timestamp(operation.created_at_utc)) != (workspace_id, operation_id,
                row["operation_identity"], row["contract_version"], row["authorization_id"],
                row["manifest_id"], row["created_at_utc"]):
            raise PersistenceValidationError("persisted operation contract disagrees with relational identity metadata")
        return operation

    def load_authorization(self, workspace_id: str, authorization_id: str) -> ResearchAuthorizationContract:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM research_authorizations WHERE workspace_id=? AND authorization_id=?",
                (workspace_id, authorization_id)).fetchone()
        if row is None:
            raise NotFoundError("research authorization was not found")
        authorization = deserialize_binary_record(row["authorization_json"], ResearchAuthorizationContract)
        if (authorization.workspace_id, authorization.authorization_id, authorization.authorization_identity,
                authorization.contract_version, authorization.consent_receipt_identity,
                _timestamp(authorization.issued_at_utc), _timestamp(authorization.expires_at_utc)) != (
                workspace_id, authorization_id, row["authorization_identity"], row["contract_version"],
                row["consent_receipt_identity"], row["issued_at_utc"], row["expires_at_utc"]):
            raise PersistenceValidationError("persisted authorization disagrees with relational identity metadata")
        return authorization

    def load_stage(self, workspace_id: str, operation_id: str, stage_id: str) -> tuple[ResearchStageContract, ResearchStageState]:
        with self.database.connection() as connection:
            row = connection.execute("SELECT s.*,o.authorization_id,o.operation_json,o.operation_identity,"
                "o.manifest_id AS operation_manifest_id,o.created_at_utc AS operation_created_at_utc,"
                "a.authorization_json,a.authorization_identity,"
                "a.contract_version AS authorization_version,a.consent_receipt_identity,a.issued_at_utc,a.expires_at_utc,"
                "ss.state,ss.state_version,ss.updated_at_utc "
                "FROM research_stages s JOIN research_operations o USING(workspace_id,operation_id) "
                "JOIN research_authorizations a USING(workspace_id,authorization_id) "
                "JOIN research_stage_state ss USING(workspace_id,operation_id,stage_id) "
                "WHERE s.workspace_id=? AND s.operation_id=? AND s.stage_id=?",
                (workspace_id, operation_id, stage_id)).fetchone()
        if row is None:
            raise NotFoundError("research stage was not found")
        stage = deserialize_binary_record(row["stage_json"], ResearchStageContract)
        operation = deserialize_binary_record(row["operation_json"], ResearchOperationContract)
        authorization = deserialize_binary_record(row["authorization_json"], ResearchAuthorizationContract)
        state = ResearchStageState(workspace_id=workspace_id, operation_id=operation_id,
            stage_id=stage_id, state=row["state"], state_version=row["state_version"],
            updated_at_utc=_parse_timestamp(row["updated_at_utc"]))
        if (stage.workspace_id, stage.operation_id, stage.stage_id, stage.stage_identity,
                stage.contract_version, stage.configuration_identity, stage.capability_profile_identity,
                stage.accounting_policy_identity, _timestamp(stage.created_at_utc)) != (
                workspace_id, operation_id, stage_id, row["stage_identity"], row["contract_version"],
                row["configuration_identity"], row["capability_profile_identity"],
                row["accounting_policy_identity"], row["created_at_utc"]):
            raise PersistenceValidationError("persisted stage contract disagrees with relational metadata")
        if (authorization.authorization_identity, authorization.contract_version,
                authorization.consent_receipt_identity, _timestamp(authorization.issued_at_utc),
                _timestamp(authorization.expires_at_utc)) != (row["authorization_identity"],
                row["authorization_version"], row["consent_receipt_identity"],
                row["issued_at_utc"], row["expires_at_utc"]):
            raise PersistenceValidationError("stage authorization contract disagrees with relational metadata")
        if stage.stage_permission not in authorization.stages or stage.stage_permission.stage != stage_id:
            raise PersistenceValidationError("persisted stage permission is absent from its authorization")
        if (operation.workspace_id, operation.operation_id, operation.operation_identity,
                operation.authorization_id, operation.manifest_id, _timestamp(operation.created_at_utc)) != (
                workspace_id, operation_id, row["operation_identity"], row["authorization_id"],
                row["operation_manifest_id"], row["operation_created_at_utc"]):
            raise PersistenceValidationError("stage operation contract disagrees with relational metadata")
        return stage, state

    def load_attempt(self, workspace_id: str, attempt_id: str, *, validate_sources: bool = True) -> ResearchAttemptContract:
        with self.database.connection() as connection:
            row = connection.execute("SELECT a.*,b.operation_id AS bound_operation_id,b.stage_id AS bound_stage_id,"
                "b.request_identity AS bound_request_identity,b.payload_identity AS bound_payload_identity,"
                "b.accounting_identity AS bound_accounting_identity,p.request_identity AS prepared_request_identity,"
                "p.payload_identity AS prepared_payload_identity,p.accounting_identity AS prepared_accounting_identity "
                ",p.manifest_id AS prepared_manifest_id "
                "FROM research_attempts a JOIN research_attempt_request_bindings b USING(workspace_id,attempt_id) "
                "JOIN research_prepared_requests p ON p.workspace_id=b.workspace_id AND p.operation_id=b.operation_id "
                "AND p.stage_id=b.stage_id WHERE a.workspace_id=? AND a.attempt_id=?",
                (workspace_id, attempt_id)).fetchone()
        if row is None:
            raise NotFoundError("research inference attempt was not found")
        attempt = ResearchAttemptContract(workspace_id=workspace_id, attempt_id=attempt_id,
            operation_id=row["operation_id"], stage_id=row["stage_id"], attempt_number=row["attempt_number"],
            request_identity=row["request_identity"], payload_identity=row["payload_identity"],
            accounting_identity=row["accounting_identity"], estimated_reserved_tokens=row["estimated_reserved_tokens"],
            started_at_utc=_parse_timestamp(row["started_at_utc"]))
        if row["contract_version"] != attempt.contract_version:
            raise PersistenceValidationError("attempt contract version disagrees with relational metadata")
        if ((row["bound_operation_id"], row["bound_stage_id"], row["bound_request_identity"],
             row["bound_payload_identity"], row["bound_accounting_identity"]) !=
            (attempt.operation_id, attempt.stage_id, attempt.request_identity, attempt.payload_identity,
             attempt.accounting_identity) or
            (row["prepared_request_identity"], row["prepared_payload_identity"], row["prepared_accounting_identity"]) !=
            (attempt.request_identity, attempt.payload_identity, attempt.accounting_identity)):
            raise PersistenceValidationError("attempt binding disagrees with its prepared request")
        if validate_sources:
            manifest = self.load_manifest(workspace_id, row["prepared_manifest_id"])
            request, payload, accounting = self.load_prepared_request(workspace_id, attempt.operation_id,
                attempt.stage_id, manifest)
            if (request.request_identity, payload.payload_identity, accounting_identity(accounting)) != (
                    attempt.request_identity, attempt.payload_identity, attempt.accounting_identity):
                raise PersistenceValidationError("attempt identities disagree with revalidated prepared payload")
        return attempt

    def load_attempt_outcome(self, workspace_id: str, attempt_id: str) -> ResearchAttemptOutcome:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM research_attempt_outcomes WHERE workspace_id=? AND attempt_id=?",
                (workspace_id, attempt_id)).fetchone()
        if row is None:
            raise NotFoundError("research attempt outcome was not found")
        usage = None if row["provider_usage_json"] is None else deserialize_binary_record(
            row["provider_usage_json"], InferenceUsage)
        transport = None if row["transport_metadata_json"] is None else deserialize_binary_record(
            row["transport_metadata_json"], InferenceTransportMetadata)
        outcome = ResearchAttemptOutcome(workspace_id=workspace_id, attempt_id=attempt_id,
            outcome=row["outcome"], provider_usage=usage, transport=transport,
            failure_category=row["failure_category"], completed_at_utc=_parse_timestamp(row["completed_at_utc"]))
        if row["contract_version"] != outcome.contract_version:
            raise PersistenceValidationError("attempt outcome version disagrees with relational metadata")
        return outcome

    def load_result(self, workspace_id: str, result_id: str) -> tuple[ResearchResultContract, ResearchResultProvenance]:
        with self.database.connection() as connection:
            row = connection.execute("SELECT r.*,p.contract_version AS provenance_version,p.provenance_json,"
                "p.provenance_identity,p.provenance_kind,p.attempt_id "
                "FROM research_results r JOIN research_result_provenance p USING(workspace_id,result_id) "
                "WHERE r.workspace_id=? AND r.result_id=?", (workspace_id, result_id)).fetchone()
        if row is None:
            raise NotFoundError("research result was not found")
        payload = row["result_json"]
        if _sha256(payload.encode("utf-8")) != row["result_sha256"]:
            raise PersistenceValidationError("persisted result digest mismatch")
        result_value = binary_safe_loads(payload)
        result = ResearchResultContract(workspace_id=workspace_id, result_id=result_id,
            operation_id=row["operation_id"], stage_id=row["stage_id"], manifest_id=row["manifest_id"],
            transport_outcome=row["transport_outcome"], application_validation=row["application_validation"],
            semantic_verification=row["semantic_verification"], result=result_value,
            created_at_utc=_parse_timestamp(row["created_at_utc"]))
        if row["contract_version"] != result.contract_version:
            raise PersistenceValidationError("persisted result version disagrees with its contract")
        provenance = deserialize_binary_record(row["provenance_json"], ResearchResultProvenance)
        if (provenance.workspace_id, provenance.result_id, provenance.operation_id, provenance.stage_id,
                provenance.kind, provenance.attempt_id, provenance.provenance_identity,
                provenance.contract_version) != (
                workspace_id, result_id, row["operation_id"], row["stage_id"], row["provenance_kind"],
                row["attempt_id"], row["provenance_identity"], row["provenance_version"]):
            raise PersistenceValidationError("persisted result provenance disagrees with relational metadata")
        return result, provenance

    def result_ids_for_stage(self, workspace_id: str, operation_id: str, stage_id: str) -> tuple[str, ...]:
        """List persisted result references for idempotent stage recovery."""
        with self.database.connection() as connection:
            rows = connection.execute("SELECT result_id FROM research_results "
                "WHERE workspace_id=? AND operation_id=? AND stage_id=? ORDER BY created_at_utc,result_id",
                (workspace_id, operation_id, stage_id)).fetchall()
        return tuple(row["result_id"] for row in rows)

    def load_operation_state(self, workspace_id: str, operation_id: str) -> ResearchOperationState:
        with self.database.connection() as connection:
            row = connection.execute("SELECT * FROM research_operation_state "
                "WHERE workspace_id=? AND operation_id=?", (workspace_id, operation_id)).fetchone()
        if row is None:
            raise NotFoundError("research operation state was not found")
        state = ResearchOperationState(workspace_id=row["workspace_id"], operation_id=row["operation_id"],
            state=row["state"], request_attempts=row["request_attempts"],
            reserved_tokens=row["reserved_tokens"], state_version=row["state_version"],
            updated_at_utc=_parse_timestamp(row["updated_at_utc"]),
            cancellation_requested=bool(row["cancellation_requested"]),
            revocation_requested=bool(row["revocation_requested"]))
        if state.workspace_id != workspace_id or state.operation_id != operation_id:
            raise PersistenceValidationError("persisted operation state ownership mismatch")
        return state

    def save_prepared_request(self, *, operation_id: str, stage_id: str,
                              manifest: PreparedEvidenceManifest, request: PreparedInferenceRequest,
                              payload: PreparedOutboundPayload, accounting: RequestAccounting,
                              created_at_utc: datetime) -> None:
        manifest = validate_prepared_manifest(manifest)
        request = PreparedInferenceRequest.model_validate(request.model_dump(mode="python"))
        payload = PreparedOutboundPayload.model_validate(payload.model_dump(mode="python"))
        accounting = RequestAccounting.model_validate(accounting.model_dump(mode="python"))
        _check_utc(created_at_utc)
        if request.manifest_id != manifest.manifest_id or request.request_identity != accounting.request_identity or (
                payload.payload_identity != accounting.payload_identity or accounting.serialized_body != payload.body):
            raise PersistenceValidationError("prepared request, payload and accounting identities disagree")
        try:
            body = json.loads(payload.body, object_pairs_hook=_reject_duplicates)
        except (ValueError, UnicodeError):
            raise PersistenceValidationError("approved payload is malformed JSON") from None
        if not isinstance(body, dict) or set(body).difference({
            "model", "messages", "stream", "temperature", "max_completion_tokens", "reasoning_effort",
            "tool_choice", "reasoning_format", "include_reasoning", "response_format"
        }):
            raise PersistenceValidationError("approved payload contains non-contract fields")
        request_json = _request_storage_payload(request, manifest)
        accounting_json = _accounting_storage_payload(accounting)
        with self.database.transaction() as connection:
            scope_row = connection.execute("SELECT s.stage_json,a.authorization_json "
                "FROM research_stages s JOIN research_operations o USING(workspace_id,operation_id) "
                "JOIN research_authorizations a USING(workspace_id,authorization_id) "
                "WHERE s.workspace_id=? AND s.operation_id=? AND s.stage_id=?",
                (manifest.scope.workspace_id, operation_id, stage_id)).fetchone()
            if scope_row is None:
                raise NotFoundError("prepared request stage was not found")
            stage = deserialize_binary_record(scope_row["stage_json"], ResearchStageContract)
            authorization = deserialize_binary_record(scope_row["authorization_json"], ResearchAuthorizationContract)
            if stage.stage_permission not in authorization.stages:
                raise PersistenceValidationError("prepared request is outside its authorized stage")
            if (authorization.workspace_id, authorization.paper_ids) != (
                    manifest.scope.workspace_id, manifest.scope.paper_ids):
                raise PersistenceValidationError("prepared request manifest is outside authorization scope")
            if (stage.stage_permission.initial_request_identity is not None and
                    (request.request_identity, payload.payload_identity) != (
                        stage.stage_permission.initial_request_identity,
                        stage.stage_permission.initial_payload_identity)):
                raise PersistenceValidationError("prepared request differs from its consented initial identities")
            evidence_ids, representation_ids, caption_ids = manifest_permissions(manifest, request.selected_aliases)
            if (not set(evidence_ids).issubset(authorization.permitted_evidence_ids) or
                    not set(representation_ids).issubset(authorization.permitted_representations) or
                    not set(caption_ids).issubset(authorization.permitted_caption_relationships)):
                raise PersistenceValidationError("prepared request contains evidence outside operation authorization")
            self._insert_manifest(connection, manifest, created_at_utc)
            existing = connection.execute("SELECT payload_version,payload_body FROM research_payload_blobs "
                "WHERE workspace_id=? AND payload_identity=?", (manifest.scope.workspace_id,
                payload.payload_identity)).fetchone()
            if existing is None:
                connection.execute("INSERT INTO research_payload_blobs VALUES (?,?,?, ?,?)", (
                    manifest.scope.workspace_id, payload.payload_identity, payload.payload_version,
                    payload.body, _timestamp(created_at_utc)))
            elif existing["payload_version"] != payload.payload_version or bytes(existing["payload_body"]) != payload.body:
                raise ResearchPersistenceConflict("payload identity conflicts with stored payload bytes")
            connection.execute("INSERT INTO research_prepared_requests VALUES (?,?,?,?,?,?,?,?,?,?)", (
                manifest.scope.workspace_id, operation_id, stage_id, manifest.manifest_id,
                request.request_identity, payload.payload_identity, accounting_identity(accounting),
                request_json, accounting_json, _timestamp(created_at_utc)))

    def load_prepared_request(self, workspace_id: str, operation_id: str, stage_id: str,
                              manifest: PreparedEvidenceManifest) -> tuple[PreparedInferenceRequest, PreparedOutboundPayload, RequestAccounting]:
        manifest = validate_prepared_manifest(manifest)
        with self.database.connection() as connection:
            row = connection.execute("SELECT r.*,p.payload_version,p.payload_body FROM research_prepared_requests r "
                "JOIN research_payload_blobs p USING(workspace_id,payload_identity) "
                "WHERE r.workspace_id=? AND r.operation_id=? AND r.stage_id=?",
                (workspace_id, operation_id, stage_id)).fetchone()
        if row is None:
            raise NotFoundError("prepared research request was not found")
        if manifest.scope.workspace_id != workspace_id or manifest.manifest_id != row["manifest_id"]:
            raise OwnershipError("prepared request manifest is outside requested ownership scope")
        payload = PreparedOutboundPayload(payload_version=row["payload_version"],
            body=bytes(row["payload_body"]), payload_identity=row["payload_identity"])
        request_envelope = binary_safe_loads(row["request_json"])
        if not isinstance(request_envelope, dict) or request_envelope.get("storage_version") != "prepared-inference-manifest-ref-v1":
            raise PersistenceValidationError("persisted request envelope is invalid")
        body = request_envelope["request"]
        aliases = {entry.alias: entry.evidence_id for entry in manifest.aliases}
        reps = {(rep.evidence_id, rep.modality): rep for rep in manifest.representations}
        for message in body["messages"]:
            for part in message["content"]:
                marker = part.get("data") if isinstance(part, dict) else None
                if isinstance(marker, dict) and set(marker) == {"$manifest_asset", "content_sha256", "evidence_id"}:
                    evidence_id = aliases.get(part["alias"])
                    rep = reps.get((evidence_id, "image"))
                    if rep is None or (rep.asset_id, rep.content_sha256, rep.evidence_id) != (
                            marker["$manifest_asset"], marker["content_sha256"], marker["evidence_id"]):
                        raise PersistenceValidationError("persisted request image reference does not match manifest")
                    part["data"] = rep.asset_bytes
        request = PreparedInferenceRequest.model_validate(_normalize_for_model(body, PreparedInferenceRequest))
        if request.request_identity != row["request_identity"]:
            raise PersistenceValidationError("persisted request identity mismatch")
        accounting_envelope = binary_safe_loads(row["accounting_json"])
        if not isinstance(accounting_envelope, dict) or accounting_envelope.get("storage_version") != "request-accounting-payload-ref-v1":
            raise PersistenceValidationError("persisted accounting envelope is invalid")
        accounting_body = accounting_envelope["accounting"]
        if accounting_body["serialized_body"] != {"$payload_identity": payload.payload_identity}:
            raise PersistenceValidationError("persisted accounting payload reference mismatch")
        accounting_body["serialized_body"] = payload.body
        accounting = RequestAccounting.model_validate(_normalize_for_model(accounting_body, RequestAccounting))
        if accounting_identity(accounting) != row["accounting_identity"]:
            raise PersistenceValidationError("persisted accounting identity mismatch")
        return request, payload, accounting
