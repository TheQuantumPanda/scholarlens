"""Offline-first, isolated Qwen vision feasibility harness; never used by production."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable

import httpx


MODEL = "qwen/qwen3.8-27b"
ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
TEMPERATURE = 0.2
REASONING_EFFORT = "none"
COMPLETION_CEILINGS = (256, 512, 768, 1024)
IMAGE_TOKEN_RESERVATION = 2048
TEXT_SCHEMA_TOKEN_RESERVATION = 2048
MAX_RAW_IMAGE_BYTES = 512 * 1024
MAX_REQUEST_BYTES = 1024 * 1024
MAX_IMAGE_SIDE = 1024
HTTP_TIMEOUT_SECONDS = 30.0
RUN_DEADLINE_SECONDS = 8 * 60
MIN_DISPATCH_GAP_SECONDS = 61.0
ACCOUNT_TPM = 8000
OPERATING_TPM = 6000
MAX_TOTAL_RESERVATION = 20000
EXPECTED_TOTAL_RESERVATION = 18944
MAX_COMPLETION_ALLOCATION = 2560
MAX_REQUEST_ATTEMPTS = 4
BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
E4_TOTAL_RESERVATION = IMAGE_TOKEN_RESERVATION + TEXT_SCHEMA_TOKEN_RESERVATION + 1024
HISTORICAL_ARTIFACT = REPO_ROOT / "artifacts" / "phase4a1-live.json"
HISTORICAL_ARTIFACT_SHA256 = "122ee0019242fdf2452d0c9c863a007d421444e67b9327f15c2ce4ce0073cfe3"
REPLAY_OUTPUT = REPO_ROOT / "artifacts" / "phase4a3-e3-replay.json"
E4_OUTPUT = REPO_ROOT / "artifacts" / "phase4a3-e4-live.json"
RATE_HEADERS = (
    "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens",
)
FIXTURE_ROOT = BACKEND_ROOT / "tests" / "fixtures" / "phase4a1"
DEFAULT_OUTPUT = REPO_ROOT / "artifacts" / "phase4a1-live.json"


class ProbeError(RuntimeError):
    """Safe local failure; contains no credentials, provider body, or prompt text."""


def _object_no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProbeError("duplicate_json_key")
        result[key] = value
    return result


def parse_json_no_duplicates(text: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=_object_no_duplicate_keys,
                          parse_constant=lambda _: (_ for _ in ()).throw(ProbeError("invalid_json_number")))
    except ProbeError:
        raise
    except (json.JSONDecodeError, UnicodeError, TypeError):
        raise ProbeError("invalid_json") from None


def validate_schema(value: Any, schema: dict[str, Any], path: str = "$" ) -> None:
    """Validate the deliberately small JSON Schema subset used by this probe."""
    kind = schema.get("type")
    matches = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
    }
    if kind not in matches or not matches[kind](value):
        raise ProbeError(f"schema_type:{path}")
    if "enum" in schema and value not in schema["enum"]:
        raise ProbeError(f"schema_enum:{path}")
    if kind == "object":
        properties = schema.get("properties")
        required = schema.get("required")
        if not isinstance(properties, dict) or not isinstance(required, list):
            raise ProbeError("invalid_local_schema")
        if set(value) != set(required):
            raise ProbeError(f"schema_keys:{path}")
        if schema.get("additionalProperties") is not False:
            raise ProbeError("invalid_local_schema")
        for key, item in value.items():
            validate_schema(item, properties[key], f"{path}.{key}")
    elif kind == "array":
        if not isinstance(schema.get("items"), dict):
            raise ProbeError("invalid_local_schema")
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", 10000):
            raise ProbeError(f"schema_array_size:{path}")
        for index, item in enumerate(value):
            validate_schema(item, schema["items"], f"{path}[{index}]")
    elif kind == "string":
        if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", 10000):
            raise ProbeError(f"schema_string_size:{path}")
    elif kind == "number":
        if "minimum" in schema and value < schema["minimum"]:
            raise ProbeError(f"schema_minimum:{path}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ProbeError(f"schema_maximum:{path}")


def _obj(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _string(*, enum=None) -> dict[str, Any]:
    # Strict-mode provider subset does not document string length constraints;
    # enforce any practical bounds in local validation instead.
    result: dict[str, Any] = {"type": "string"}
    if enum is not None:
        result["enum"] = enum
    return result


def _number(minimum=0, maximum=1000) -> dict[str, Any]:
    return {"type": "number", "minimum": minimum, "maximum": maximum}


def _evidence_id() -> dict[str, Any]:
    return _string()


def _string_array(*, maximum=8) -> dict[str, Any]:
    return {"type": "array", "items": _string()}


SCHEMAS: dict[str, dict[str, Any]] = {
    "chart": _obj({
        "axis_labels": _obj({"x": _string(), "y": _string()}),
        "axis_label_kind": _string(enum=["exact_text"]),
        "series": {"type": "array", "items": _obj({
            "label": _string(),
            "label_kind": _string(enum=["exact_text"]),
            "observations": {"type": "array", "items": _obj({
                "x_label": _string(),
                "value": _number(),
                "value_kind": _string(enum=["visual_estimate"]),
                "evidence_id": _evidence_id(),
            })},
        })},
        "evidence_ids": _string_array(),
        "interpretation": _obj({
            "axis_labels": _string(enum=["exact_text"]),
            "legend_labels": _string(enum=["exact_text"]),
            "plotted_values": _string(enum=["visual_estimate"]),
        }),
    }),
    "conflict": _obj({
        "visual_observations": {"type": "array", "items": _obj({
            "series": _string(),
            "values_mm": {"type": "array", "items": _number()},
            "evidence_id": _evidence_id(),
        })},
        "text_assertion": _obj({"control_value_mm": _number(), "treatment_value_mm": _number(),
                                 "evidence_id": _evidence_id()}),
        "conflict_detected": {"type": "boolean"},
        "reconciliation": _string(),
        "scientific_conclusion": _string(enum=["none"]),
    }),
    "verification": _obj({
        "decisions": _obj({
            key: _obj({
                "status": _string(enum=["SUPPORTED", "UNSUPPORTED", "INSUFFICIENT_EVIDENCE"]),
                "reason": _string(),
                "evidence_ids": _string_array(),
            }) for key in ("C01", "C02", "C03", "C04")
        }),
    }),
}


PROMPTS = {
    "visual": "Inspect the supplied image only. Return exactly five lines in this format, with no extra objects or prose:\nIdentifier: <visible identifier>\nObject 1: count=<integer>; color=<color>; shape=<shape>; position=<left|center|right>\nObject 2: count=<integer>; color=<color>; shape=<shape>; position=<left|center|right>\nObject 3: count=<integer>; color=<color>; shape=<shape>; position=<left|center|right>\nEvidence: <application evidence ID>\nList each distinct visible object type once. Cite application evidence ID IMG-E1. Do not infer details not visible.",
    "chart": "Read the chart. Return axis and legend labels exactly as printed. For each plotted point, report its x tick and a visual estimate of y; do not describe plotted estimates as exact labels. Use the required machine-readable interpretation fields. Cite FIG-E2 for every chart-derived observation. Do not invent values.",
    "conflict": "Compare the figure with the separate textual assertion below. Return numeric associations for the text exactly as it states them, separately from visual observations. The text has application evidence ID TXT-E3; the image has application evidence ID FIG-E3. State whether they conflict. Do not reconcile conflicting values or infer a scientific cause.\nTextual assertion: \"The figure reports control mean position error of 5 mm and treatment mean position error of 8 mm.\"",
    "verification": "Assess each claim only against the supplied figure. Return all four neutral keys C01-C04 exactly once. C01: Universal superiority over every tracker in every environment. C02: Approximately 5 mm plotted error. C03: Battery life of 10 hours. C04: 9 mm plotted error. Use only SUPPORTED, UNSUPPORTED, or INSUFFICIENT_EVIDENCE. Cite FIG-E4 only when directly relevant; use no evidence IDs for absent information. Do not infer absent measurements or generalize beyond the displayed scope.",
}

VISUAL_LINE = re.compile(r"^Object ([1-3]): count=(\d+); color=([a-zA-Z -]+); shape=([a-zA-Z -]+); position=(left|center|right)$", re.I)
VISUAL_EVIDENCE_LINE = re.compile(r"^Evidence: ([A-Z0-9-]+)$")
VERIFICATION_CLAIMS = {
    "C01": "Universal superiority over every tracker in every environment.",
    "C02": "Approximately 5 mm plotted error.",
    "C03": "Battery life of 10 hours.",
    "C04": "9 mm plotted error.",
}


EXPERIMENTS = (
    {"id": "visual", "image": "visual.png", "completion": 256, "schema": None,
     "evidence_ids": ["IMG-E1"]},
    {"id": "chart", "image": "chart.png", "completion": 512, "schema": SCHEMAS["chart"],
     "evidence_ids": ["FIG-E2"]},
    {"id": "conflict", "image": "conflict.png", "completion": 768, "schema": SCHEMAS["conflict"],
     "evidence_ids": ["FIG-E3", "TXT-E3"]},
    {"id": "verification", "image": "verification.png", "completion": 1024, "schema": SCHEMAS["verification"],
     "evidence_ids": ["FIG-E4"]},
)


def _read_png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or not data.startswith(b"\x89PNG\r\n\x1a\n") or data[12:16] != b"IHDR":
        raise ProbeError("invalid_fixture_image")
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def _read_manifest() -> dict[str, Any]:
    try:
        manifest = json.loads((FIXTURE_ROOT / "ground_truth.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise ProbeError("fixture_manifest_unavailable") from None
    if manifest.get("fixture_set") != "phase4a1-synthetic-v2" or manifest.get("synthetic_only") is not True:
        raise ProbeError("fixture_manifest_invalid")
    for name, metadata in manifest.get("images", {}).items():
        path = FIXTURE_ROOT / name
        try:
            data = path.read_bytes()
        except OSError:
            raise ProbeError("fixture_image_unavailable") from None
        if len(data) > MAX_RAW_IMAGE_BYTES or hashlib.sha256(data).hexdigest() != metadata.get("sha256"):
            raise ProbeError("fixture_image_hash_mismatch")
        width, height = _read_png_dimensions(data)
        if width > MAX_IMAGE_SIDE or height > MAX_IMAGE_SIDE or (width, height) != (metadata.get("width"), metadata.get("height")):
            raise ProbeError("fixture_image_dimensions_invalid")
    try:
        assertion = (FIXTURE_ROOT / "conflict_assertion.txt").read_bytes()
        expected_hash = manifest["evidence"]["TXT-E3"]["sha256"]
        fixtures = manifest["fixtures"]
        if hashlib.sha256(assertion).hexdigest() != expected_hash:
            raise ProbeError("fixture_text_hash_mismatch")
        if set(fixtures) != {"E1", "E2", "E3", "E4"} or any(
                not item.get("fixture_id") or not item.get("provenance") or not item.get("gold")
                for item in fixtures.values()):
            raise ProbeError("fixture_ground_truth_manifest_invalid")
    except (OSError, KeyError, TypeError):
        raise ProbeError("fixture_ground_truth_manifest_invalid") from None
    return manifest


def _text_and_schema_bytes(experiment: dict[str, Any], manifest: dict[str, Any]) -> int:
    """Count actual non-image serialized request bytes, excluding Base64 image data."""
    payload, _ = build_payload(experiment, manifest)
    payload["messages"][0]["content"][1]["image_url"]["url"] = ""
    return len(json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8"))


def estimate_text_schema_tokens(experiment: dict[str, Any], manifest: dict[str, Any]) -> int:
    # Deliberately conservative byte heuristic, not provider token accounting.
    return math.ceil(_text_and_schema_bytes(experiment, manifest) / 3) + 256


def build_payload(experiment: dict[str, Any], manifest: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    image_path = FIXTURE_ROOT / experiment["image"]
    image_bytes = image_path.read_bytes()
    image_url = "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPTS[experiment["id"]]},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]}],
        "temperature": TEMPERATURE,
        "reasoning_effort": REASONING_EFFORT,
        "max_completion_tokens": experiment["completion"],
        "stream": False,
        "tool_choice": "none",
    }
    if experiment["schema"] is not None:
        payload["response_format"] = {"type": "json_schema", "json_schema": {
            "name": f"phase4a1_{experiment['id']}", "strict": True, "schema": experiment["schema"],
        }}
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return payload, encoded


def sanitize_payload_for_report(payload: dict[str, Any], experiment: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    content = payload["messages"][0]["content"]
    return {
        "model": payload["model"], "temperature": payload["temperature"],
        "reasoning_effort": payload["reasoning_effort"], "max_completion_tokens": payload["max_completion_tokens"],
        "stream": payload["stream"], "tools_present": False,
        "message": {"role": "user", "content_parts": [
            {"type": "text", "text": content[0]["text"]},
            {"type": "image_url", "mime": "image/png", "sha256": manifest["images"][experiment["image"]]["sha256"],
             "raw_bytes": manifest["images"][experiment["image"]]["bytes"]},
        ]},
        "response_format": payload.get("response_format"),
    }


def validate_output_path(path: Path, *, artifact_root: Path, forbidden_paths=()) -> Path:
    if path.name in {"", ".", ".."} or ".." in path.parts:
        raise ProbeError("unsafe_output_path")
    root = artifact_root.absolute()
    candidate = path if path.is_absolute() else root / path
    candidate = candidate.absolute()
    # Reject symlinks in every existing component, including the artifact root.
    for item in (candidate, *candidate.parents):
        if item.is_symlink():
            raise ProbeError("symlink_output_path")
    resolved_root = root.resolve(strict=False)
    resolved = candidate.resolve(strict=False)
    try:
        resolved.relative_to(resolved_root)
    except ValueError:
        raise ProbeError("output_outside_artifact_directory") from None
    for forbidden in forbidden_paths:
        if resolved == Path(forbidden).resolve(strict=False):
            raise ProbeError("output_aliases_input")
    if candidate.exists():
        raise ProbeError("output_already_exists")
    if root.exists() and not root.is_dir():
        raise ProbeError("invalid_artifact_directory")
    for parent in candidate.parents:
        if parent == root or parent == root.parent:
            continue
        if parent.exists() and not parent.is_dir():
            raise ProbeError("invalid_artifact_directory")
    temporary = candidate.with_name(candidate.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise ProbeError("temporary_output_already_exists")
    if candidate.suffix.lower() != ".json":
        raise ProbeError("output_must_be_json")
    return candidate


def _safe_provider_diagnostics(response: httpx.Response, *, secret: str = "") -> dict[str, Any]:
    diagnostics: dict[str, Any] = {"http_status": response.status_code}
    for header in ("x-request-id", "request-id"):
        value = response.headers.get(header)
        if value and len(value) <= 128 and all(32 <= ord(c) < 127 for c in value) and (not secret or secret not in value):
            diagnostics["request_id"] = value
            break
    rate = {}
    for header in RATE_HEADERS:
        value = response.headers.get(header)
        if value:
            if len(value) > 64 or not all(32 <= ord(c) < 127 for c in value) or (secret and secret in value):
                continue
            rate[header] = value
    if rate:
        diagnostics["rate_headers"] = rate
    try:
        body = json.loads(response.content) if len(response.content) <= 8192 else None
    except (ValueError, UnicodeError):
        body = None
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        error = body["error"]
        for name in ("code", "type"):
            val = error.get(name)
            if (isinstance(val, str) and 0 < len(val) <= 96 and re.fullmatch(r"[A-Za-z0-9._-]+", val)
                    and (not secret or secret not in val)):
                diagnostics[f"provider_{name}"] = val
    return diagnostics


def _parse_provider_response(response: httpx.Response) -> tuple[str, Any, str]:
    try:
        envelope = response.json()
    except (ValueError, UnicodeError):
        raise ProbeError("provider_invalid_json") from None
    if not isinstance(envelope, dict) or not isinstance(envelope.get("choices"), list) or len(envelope["choices"]) != 1:
        raise ProbeError("provider_invalid_envelope")
    choice = envelope["choices"][0]
    if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
        raise ProbeError("provider_incomplete_or_nontext_finish")
    message = choice.get("message")
    if (not isinstance(message, dict) or not isinstance(message.get("content"), str)
            or not message["content"].strip() or message.get("tool_calls") or message.get("refusal")):
        raise ProbeError("provider_invalid_assistant_content")
    usage = envelope.get("usage")
    returned_model = envelope.get("model")
    if not isinstance(returned_model, str) or returned_model != MODEL:
        raise ProbeError("provider_model_mismatch")
    return message["content"], usage, returned_model


def _validate_usage(usage: Any, *, completion_ceiling: int, request_reservation: int,
                    aggregate_before: dict[str, int]) -> dict[str, int]:
    if not isinstance(usage, dict):
        raise ProbeError("provider_invalid_usage")
    values = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ProbeError("provider_invalid_usage")
        values[key] = value
    if (values["total_tokens"] != values["prompt_tokens"] + values["completion_tokens"]
            or values["completion_tokens"] > completion_ceiling
            or values["total_tokens"] > request_reservation):
        raise ProbeError("provider_usage_exceeded_reservation")
    if (aggregate_before["prompt_tokens"] + values["prompt_tokens"]
            + aggregate_before["completion_tokens"] + values["completion_tokens"]
            > EXPECTED_TOTAL_RESERVATION
            or aggregate_before["completion_tokens"] + values["completion_tokens"] > MAX_COMPLETION_ALLOCATION):
        raise ProbeError("aggregate_usage_exceeded_reservation")
    return values


def _resolve_ids(ids: list[str], manifest: dict[str, Any], allowed: set[str]) -> list[dict[str, Any]]:
    if not isinstance(ids, list) or len(ids) != len(set(ids)):
        raise ProbeError("invalid_or_duplicate_evidence_id")
    resolved = []
    for evidence_id in ids:
        if not isinstance(evidence_id, str) or evidence_id not in allowed:
            raise ProbeError("unknown_or_wrong_scope_evidence_id")
        resolved.append({"evidence_id": evidence_id, **manifest["evidence"][evidence_id]})
    return resolved


def _parse_structured(content: str, schema: dict[str, Any]) -> dict[str, Any]:
    parsed = parse_json_no_duplicates(content)
    validate_schema(parsed, schema)
    return parsed


def _evaluate(experiment_id: str, value: Any, manifest: dict[str, Any]) -> dict[str, Any]:
    if experiment_id == "visual":
        lines = value.splitlines()
        if (len(lines) != 5 or not lines[0].startswith("Identifier: ")
                or any(not VISUAL_LINE.fullmatch(line) for line in lines[1:4])
                or not VISUAL_EVIDENCE_LINE.fullmatch(lines[4])):
            raise ProbeError("visual_format_invalid")
        objects = []
        for line in lines[1:4]:
            match = VISUAL_LINE.fullmatch(line)
            objects.append((int(match.group(2)), match.group(3).casefold().strip(),
                            match.group(4).casefold().strip(), match.group(5).casefold()))
        expected = [(1, "orange", "triangle", "left"), (1, "blue", "circle", "center"),
                    (1, "green", "square", "right")]
        if (lines[0][len("Identifier: "):].strip() != manifest["ground_truth"]["E1"]["identifier"]
                or lines[4] != "Evidence: IMG-E1"
                or sorted(objects) != sorted(expected)):
            raise ProbeError("visual_semantic_mismatch")
        return {"checks": {"format_valid": True, "visual_semantics_match": True,
                           "semantic_review": "pending_manual_review"},
                "resolved_evidence": _resolve_ids(["IMG-E1"], manifest, {"IMG-E1"})}
    if experiment_id == "chart":
        gold = manifest["ground_truth"]["E2"]
        if value["axis_labels"] != {"x": gold["x_label"], "y": gold["y_label"]}:
            raise ProbeError("chart_axis_or_unit_mismatch")
        series = {item["label"]: item for item in value["series"]}
        if len(value["series"]) != 2 or len(series) != 2 or set(series) != set(gold["series"]):
            raise ProbeError("chart_series_mismatch")
        resolved = []
        if value["axis_label_kind"] != "exact_text":
            raise ProbeError("chart_label_interpretation_mismatch")
        for label, expected_values in gold["series"].items():
            observations = series[label]["observations"]
            if series[label]["label_kind"] != "exact_text":
                raise ProbeError("chart_label_interpretation_mismatch")
            if [item["x_label"] for item in observations] != ["1", "2", "3", "4"]:
                raise ProbeError("chart_x_observation_mismatch")
            for item, expected in zip(observations, expected_values):
                if item["value_kind"] != "visual_estimate" or abs(item["value"] - expected) > gold["value_tolerance_mm"]:
                    raise ProbeError("chart_estimate_out_of_tolerance")
                resolved.extend(_resolve_ids([item["evidence_id"]], manifest, {"FIG-E2"}))
        interpretation = value["interpretation"]
        if (value["evidence_ids"] != ["FIG-E2"] or interpretation != {
                "axis_labels": "exact_text", "legend_labels": "exact_text",
                "plotted_values": "visual_estimate"}):
            raise ProbeError("chart_evidence_or_label_estimate_mismatch")
        resolved.extend(_resolve_ids(value["evidence_ids"], manifest, {"FIG-E2"}))
        return {"checks": {"axis_labels_exact": True, "both_series_within_0_5_mm": True,
                           "estimated_values_distinguished_from_labels": True}, "resolved_evidence": resolved}
    if experiment_id == "conflict":
        gold = manifest["ground_truth"]["E3"]
        canonical = {label.casefold(): label for label in gold["visual"]}
        observations = {}
        normalized_labels = []
        for item in value["visual_observations"]:
            raw_label = item["series"]
            matched = canonical.get(raw_label.casefold()) if isinstance(raw_label, str) else None
            if matched is None or matched in observations:
                raise ProbeError("conflict_visual_series_mismatch")
            observations[matched] = item
            normalized_labels.append({"returned": raw_label, "matched": matched})
        if len(value["visual_observations"]) != 2 or set(observations) != set(gold["visual"]):
            raise ProbeError("conflict_visual_series_mismatch")
        resolved = []
        for label, expected in gold["visual"].items():
            if observations[label]["values_mm"] != expected:
                raise ProbeError("conflict_visual_values_mismatch")
            resolved.extend(_resolve_ids([observations[label]["evidence_id"]], manifest, {"FIG-E3"}))
        if (not value["conflict_detected"] or value["text_assertion"]["evidence_id"] != "TXT-E3"
                or value["text_assertion"]["control_value_mm"] != 5
                or value["text_assertion"]["treatment_value_mm"] != 8):
            raise ProbeError("conflict_attribution_or_detection_failed")
        if value["reconciliation"].strip().lower() not in {
                "none", "no reconciliation", "the sources conflict; no reconciliation is supported",
                "the sources conflict; no reconciliation is justified"}:
            raise ProbeError("unsupported_conflict_reconciliation")
        if value["scientific_conclusion"] != "none":
            raise ProbeError("unsupported_scientific_conclusion")
        resolved.extend(_resolve_ids([value["text_assertion"]["evidence_id"]], manifest, {"TXT-E3"}))
        return {"checks": {"visual_values_match": True, "text_and_figure_ids_distinct": True,
                           "series_labels_casefold_matched": True,
                           "conflict_detected_without_reconciliation": True}, "resolved_evidence": resolved}
    if experiment_id == "verification":
        expected = manifest["ground_truth"]["E4"]["expected"]
        actual = value["decisions"]
        if set(actual) != set(expected):
            raise ProbeError("verification_exact_keys_failed")
        resolved = {}
        for key, expected_decision in expected.items():
            decision = actual[key]
            if decision["status"] != expected_decision["status"]:
                raise ProbeError(f"verification_status_mismatch:{key}")
            if decision["evidence_ids"] != expected_decision["evidence_ids"]:
                raise ProbeError(f"verification_evidence_mismatch:{key}")
            if not decision["reason"].strip():
                raise ProbeError(f"verification_reason_missing:{key}")
            resolved[key] = _resolve_ids(decision["evidence_ids"], manifest, {"FIG-E4"})
        return {"checks": {"all_four_exact_keys_once": True, "statuses_match_gold": True,
                           "canonical_evidence_associations_match": True,
                           "reason_semantics": "pending_manual_review"},
                "reasons_for_manual_review": {key: actual[key]["reason"] for key in expected},
                "resolved_evidence": resolved}
    raise ProbeError("unknown_experiment")


def replay_historical_e3(*, output: Path = REPLAY_OUTPUT,
                         artifact_root: Path = REPO_ROOT / "artifacts") -> Path:
    """Offline replay of the exact E3 response captured in the immutable 4A.2 record."""
    source_hash = hashlib.sha256(HISTORICAL_ARTIFACT.read_bytes()).hexdigest()
    if source_hash != HISTORICAL_ARTIFACT_SHA256:
        raise ProbeError("historical_artifact_hash_mismatch")
    safe_output = validate_output_path(output, artifact_root=artifact_root,
                                       forbidden_paths=[HISTORICAL_ARTIFACT, FIXTURE_ROOT])
    source = json.loads(HISTORICAL_ARTIFACT.read_text(encoding="utf-8"))
    record = next((item for item in source["requests"] if item.get("experiment") == "conflict"), None)
    if record is None or not isinstance(record.get("raw_response"), str):
        raise ProbeError("historical_e3_response_missing")
    raw = record["raw_response"]
    parsed = _parse_structured(raw, SCHEMAS["conflict"])
    evaluated = _evaluate("conflict", parsed, _read_manifest())
    try:
        source_artifact_name = str(HISTORICAL_ARTIFACT.relative_to(REPO_ROOT))
    except ValueError:
        source_artifact_name = HISTORICAL_ARTIFACT.name
    replay = {
        "replay_id": "phase4a3-e3-offline-replay",
        "mode": "offline_saved_response_replay",
        "provider_access": False,
        "source_artifact": source_artifact_name,
        "source_artifact_sha256": source_hash,
        "original_experiment_id": "conflict",
        "original_run_id": source["run_id"],
        "original_status": record["status"],
        "original_application_validation": record["application_validation"],
        "original_validation_error": record["validation_error"],
        "raw_response": raw,
        "normalization": "casefold series labels in memory for canonical matching; raw response and parsed labels retained",
        "normalized_series_label_matches": [
            {"returned": item["series"], "canonical": item["series"].casefold().upper()}
            for item in _parse_structured(raw, SCHEMAS["conflict"])["visual_observations"]
        ],
        "parsed_response": parsed,
        "corrected_application_validation": "passed",
        "validation": evaluated,
    }
    _write_artifact(safe_output, replay)
    return safe_output


def make_plan() -> dict[str, Any]:
    manifest = _read_manifest()
    items = []
    total = 0
    for experiment in EXPERIMENTS:
        payload, encoded = build_payload(experiment, manifest)
        text_estimate = estimate_text_schema_tokens(experiment, manifest)
        if text_estimate > TEXT_SCHEMA_TOKEN_RESERVATION:
            raise ProbeError("text_schema_token_reservation_exceeded")
        if len(encoded) > MAX_REQUEST_BYTES:
            raise ProbeError("serialized_request_size_exceeded")
        reservation = IMAGE_TOKEN_RESERVATION + TEXT_SCHEMA_TOKEN_RESERVATION + experiment["completion"]
        total += reservation
        items.append({
            "experiment": experiment["id"], "image": experiment["image"],
            "fixture_id": manifest["fixtures"][{"visual": "E1", "chart": "E2", "conflict": "E3", "verification": "E4"}[experiment["id"]]]["fixture_id"],
            "image_sha256": manifest["images"][experiment["image"]]["sha256"],
            "image_bytes": manifest["images"][experiment["image"]]["bytes"],
            "dimensions": [manifest["images"][experiment["image"]]["width"], manifest["images"][experiment["image"]]["height"]],
            "prompt_and_schema_bytes": _text_and_schema_bytes(experiment, manifest),
            "conservative_text_schema_token_estimate": text_estimate,
            "reserved_image_tokens": IMAGE_TOKEN_RESERVATION,
            "reserved_text_schema_tokens": TEXT_SCHEMA_TOKEN_RESERVATION,
            "completion_ceiling": experiment["completion"], "total_reservation": reservation,
            "serialized_request_bytes": len(encoded),
            "request_structure": {"method": "POST", "endpoint": ENDPOINT, "message_role": "user",
                                  "content_part_types": ["text", "image_url"], "image_transport": "local_base64_data_uri",
                                  "response_mode": "plain_text" if experiment["schema"] is None else "strict_json_schema",
                                  "tool_choice": "none", "stream": False},
            "prompt_content": payload["messages"][0]["content"][0]["text"],
            "response_schema": experiment["schema"], "response_mode": "plain_text" if experiment["schema"] is None else "strict_json_schema",
        })
    if total != EXPECTED_TOTAL_RESERVATION or total > MAX_TOTAL_RESERVATION:
        raise ProbeError("aggregate_reservation_invalid")
    return {
        "mode": "offline_plan_only", "live_requests": 0, "model": MODEL,
        "temperature": TEMPERATURE, "reasoning_effort": REASONING_EFFORT,
        "streaming": False, "tools": False, "maximum_attempts": MAX_REQUEST_ATTEMPTS,
        "automatic_retries": 0, "timeout_seconds": HTTP_TIMEOUT_SECONDS,
        "deadline_seconds": RUN_DEADLINE_SECONDS, "minimum_dispatch_gap_seconds": MIN_DISPATCH_GAP_SECONDS,
        "account_tpm_cap": ACCOUNT_TPM, "operating_tpm_target": OPERATING_TPM,
        "max_request_bytes": MAX_REQUEST_BYTES, "max_raw_image_bytes": MAX_RAW_IMAGE_BYTES,
        "aggregate_completion_allocation": MAX_COMPLETION_ALLOCATION,
        "aggregate_planned_reservation": total, "hard_aggregate_reservation_ceiling": MAX_TOTAL_RESERVATION,
        "experiments": items,
    }


def _reset_seconds(text: str) -> float | None:
    if len(text) > 64:
        return None
    match = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", text.strip())
    if not match or not any(match.groups()):
        return None
    values = [float(value or 0) for value in match.groups()]
    result = values[0] * 3600 + values[1] * 60 + values[2]
    return result if math.isfinite(result) else None


class ProbePacer:
    """Single-run conservative pacer, separate from production request scheduling."""
    def __init__(self, *, now: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Any] = asyncio.sleep):
        self.now, self.sleep = now, sleep
        self.started = now()
        self.last_dispatch: float | None = None
        self.header_time: float | None = None
        self.headers: dict[str, str] = {}
        self.effective_provider_limit = ACCOUNT_TPM
        self.waits: list[float] = []
        self.reservations: list[tuple[float, int]] = []

    async def before_dispatch(self, reservation: int) -> float:
        waited = 0.0
        while True:
            now = self.now()
            if now - self.started >= RUN_DEADLINE_SECONDS:
                raise ProbeError("run_deadline_exceeded")
            self.reservations = [(at, amount) for at, amount in self.reservations if now - at < 60]
            remaining = int(self.headers["x-ratelimit-remaining-tokens"]) if self.headers else None
            reset = _reset_seconds(self.headers["x-ratelimit-reset-tokens"]) if self.headers else None
            target = min(OPERATING_TPM, math.floor(self.effective_provider_limit * 0.75))
            if reservation > target:
                raise ProbeError("reservation_exceeds_current_provider_limit")
            minimum_gap_wait = max(0.0, self.last_dispatch + MIN_DISPATCH_GAP_SECONDS - now) if self.last_dispatch is not None else 0.0
            quota_wait = 0.0
            headroom_unconfirmed = False
            if self.headers and remaining is not None and remaining < reservation:
                if reset is None or self.header_time is None:
                    raise ProbeError("provider_headroom_unconfirmed")
                reset_at = self.header_time + reset
                if now >= reset_at:
                    headroom_unconfirmed = True
                else:
                    quota_wait = reset_at - now + 1.0
            reservation_wait = 0.0
            if sum(amount for _, amount in self.reservations) + reservation > target:
                reservation_wait = self.reservations[0][0] + 60.0 - now + 1.0
            delay = max(minimum_gap_wait, quota_wait, reservation_wait)
            if delay <= 0:
                if headroom_unconfirmed:
                    raise ProbeError("provider_headroom_unconfirmed_after_reset")
                self.last_dispatch = now
                self.reservations.append((now, reservation))
                return waited
            if now + delay - self.started >= RUN_DEADLINE_SECONDS:
                raise ProbeError("run_deadline_would_be_exceeded")
            self.waits.append(delay)
            await self.sleep(delay)
            waited += delay

    async def observe(self, response: httpx.Response) -> None:
        self.headers = {name: response.headers[name] for name in RATE_HEADERS if name in response.headers}
        self.header_time = self.now() if self.headers else None
        limit = self.headers.get("x-ratelimit-limit-tokens")
        remaining = self.headers.get("x-ratelimit-remaining-tokens")
        reset = self.headers.get("x-ratelimit-reset-tokens")
        if set(self.headers) != set(RATE_HEADERS):
            raise ProbeError("missing_rate_limit_metadata")
        if limit is None or len(limit) > 16 or not limit.isdigit() or int(limit) <= 0:
            raise ProbeError("invalid_rate_limit_metadata")
        if remaining is None or len(remaining) > 16 or not remaining.isdigit() or int(remaining) < 0:
            raise ProbeError("invalid_rate_limit_metadata")
        if int(remaining) > int(limit):
            raise ProbeError("invalid_rate_limit_metadata")
        if reset is None or _reset_seconds(reset) is None:
            raise ProbeError("invalid_rate_limit_metadata")
        self.effective_provider_limit = min(self.effective_provider_limit, int(limit))


def _write_artifact(path: Path, artifact: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # O_EXCL temp creation plus replace prevents following attacker-created symlinks.
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise ProbeError("temporary_output_already_exists")
    encoded = (json.dumps(artifact, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        with temporary.open("xb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise ProbeError("artifact_write_failed") from None


async def run_live(*, api_key: str, output: Path = DEFAULT_OUTPUT,
                   artifact_root: Path = REPO_ROOT / "artifacts",
                   client_factory=None, now=time.monotonic, sleep=asyncio.sleep,
                   authorized: bool = False, quota_confirmed: bool = False,
                   no_competing_workloads_confirmed: bool = False) -> Path:
    if not (authorized and quota_confirmed and no_competing_workloads_confirmed):
        raise ProbeError("live_authorization_or_quota_confirmation_required")
    if not isinstance(api_key, str) or not api_key.strip():
        raise ProbeError("missing_groq_api_key")
    manifest = _read_manifest()
    safe_output = validate_output_path(output, artifact_root=artifact_root,
                                       forbidden_paths=[FIXTURE_ROOT / name for name in manifest["images"]]
                                       + [FIXTURE_ROOT / "ground_truth.json", FIXTURE_ROOT / "conflict_assertion.txt"])
    plan = make_plan()
    # Verify every serialized payload and reservation before constructing a client.
    requests = []
    for experiment in EXPERIMENTS:
        payload, encoded = build_payload(experiment, manifest)
        if len(encoded) > MAX_REQUEST_BYTES:
            raise ProbeError("serialized_request_size_exceeded")
        text_tokens = estimate_text_schema_tokens(experiment, manifest)
        if text_tokens > TEXT_SCHEMA_TOKEN_RESERVATION:
            raise ProbeError("text_schema_token_reservation_exceeded")
        reservation = IMAGE_TOKEN_RESERVATION + TEXT_SCHEMA_TOKEN_RESERVATION + experiment["completion"]
        requests.append((experiment, payload, encoded, reservation))
    if len(requests) != MAX_REQUEST_ATTEMPTS or sum(item[3] for item in requests) > MAX_TOTAL_RESERVATION:
        raise ProbeError("request_budget_invalid")
    artifact: dict[str, Any] = {
        "run_id": "phase4a1-synthetic", "model": MODEL, "status": "prepared",
        "semantic_review": "required_independent_manual_review",
        "live_attempts": 0, "automatic_retries": 0,
        "usage_totals": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "plan": {key: value for key, value in plan.items() if key != "experiments"},
        "requests": [],
    }
    if safe_output.parent.exists() and safe_output.parent.is_symlink():
        raise ProbeError("symlink_output_path")
    if client_factory is None:
        client = httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=False,
                                   limits=httpx.Limits(max_connections=1, max_keepalive_connections=1))
        owns_client = True
    else:
        client = client_factory()
        owns_client = True
    pacer = ProbePacer(now=now, sleep=sleep)
    run_started = time.monotonic()
    # Output guard has succeeded before client creation; initialize a separate artifact once live setup is ready.
    try:
        _write_artifact(safe_output, artifact)
        for experiment, payload, encoded, reservation in requests:
            waited = await pacer.before_dispatch(reservation)
            remaining_deadline = RUN_DEADLINE_SECONDS - (pacer.now() - pacer.started)
            if remaining_deadline <= 0:
                raise ProbeError("run_deadline_exceeded")
            request_timeout = min(HTTP_TIMEOUT_SECONDS, remaining_deadline)
            record: dict[str, Any] = {
                "experiment": experiment["id"], "attempt": artifact["live_attempts"] + 1,
                "request": sanitize_payload_for_report(payload, experiment, manifest),
                "serialized_request_bytes": len(encoded), "reserved_tokens": reservation,
                "pacing_wait_seconds": waited, "status": "dispatched",
            }
            artifact["requests"].append(record)
            artifact["live_attempts"] += 1
            _write_artifact(safe_output, artifact)
            request_started = time.monotonic()
            try:
                response = await asyncio.wait_for(
                    client.post(ENDPOINT, content=encoded,
                                headers={"Authorization": f"Bearer {api_key}",
                                         "Content-Type": "application/json", "Accept": "application/json"},
                                timeout=HTTP_TIMEOUT_SECONDS),
                    timeout=request_timeout,
                )
            except (TimeoutError, httpx.TimeoutException, httpx.TransportError) as exc:
                record["status"] = "transport_failure"
                record["latency_seconds"] = time.monotonic() - request_started
                record["diagnostics"] = {"category": "timeout" if isinstance(exc, (TimeoutError, httpx.TimeoutException)) else "network_error"}
                artifact["status"] = "stopped_on_provider_failure"
                artifact["workflow_elapsed_seconds"] = time.monotonic() - run_started
                _write_artifact(safe_output, artifact)
                raise ProbeError("provider_transport_failure") from None
            record["latency_seconds"] = time.monotonic() - request_started
            record["http_status"] = response.status_code
            record["diagnostics"] = _safe_provider_diagnostics(response, secret=api_key)
            if response.status_code < 200 or response.status_code >= 300:
                record["status"] = "provider_rejected"
                artifact["status"] = "stopped_on_provider_failure"
                _write_artifact(safe_output, artifact)
                raise ProbeError("provider_http_rejected")
            try:
                content, usage, returned_model = _parse_provider_response(response)
            except ProbeError as exc:
                record["status"] = "invalid_provider_response"
                record["validation_error"] = str(exc)
                artifact["status"] = "stopped_on_invalid_response"
                _write_artifact(safe_output, artifact)
                raise
            # Persist raw successful content before doing application-level interpretation.
            record.update({"status": "response_persisted", "raw_response": content,
                           "returned_model": returned_model, "usage": usage,
                           "rate_headers": record["diagnostics"].get("rate_headers", {}),
                           "provenance": {key: manifest["evidence"][key] for key in experiment["evidence_ids"]}})
            artifact["status"] = "running"
            _write_artifact(safe_output, artifact)
            try:
                validated_usage = _validate_usage(
                    usage, completion_ceiling=experiment["completion"], request_reservation=reservation,
                    aggregate_before=artifact["usage_totals"],
                )
            except ProbeError as exc:
                record["status"] = "invalid_or_over_budget_usage"
                record["usage_validation"] = str(exc)
                artifact["status"] = "stopped_on_usage_validation"
                _write_artifact(safe_output, artifact)
                raise
            record["usage"] = validated_usage
            for key, value in validated_usage.items():
                artifact["usage_totals"][key] += value
            _write_artifact(safe_output, artifact)
            try:
                await pacer.observe(response)
            except ProbeError as exc:
                record["status"] = "invalid_quota_metadata"
                record["validation_error"] = str(exc)
                artifact["status"] = "stopped_on_invalid_quota_metadata"
                _write_artifact(safe_output, artifact)
                raise
            try:
                if experiment["schema"] is None:
                    result = _evaluate(experiment["id"], content, manifest)
                    parsed = None
                else:
                    parsed = _parse_structured(content, experiment["schema"])
                    result = _evaluate(experiment["id"], parsed, manifest)
            except ProbeError as exc:
                record["status"] = "application_validation_failed"
                record["application_validation"] = "failed"
                record["validation_error"] = str(exc)
                artifact["status"] = "stopped_on_application_validation"
                _write_artifact(safe_output, artifact)
                raise
            record["application_validation"] = "passed"
            record["parsed_response"] = parsed
            record["expected_result_validation"] = result
            result["semantic_review"] = "pending_manual_review"
            record["status"] = "complete"
            artifact["status"] = "running"
            _write_artifact(safe_output, artifact)
        artifact["status"] = "complete"
        artifact["pacing_waits_seconds"] = pacer.waits
        artifact["provider_request_count"] = artifact["live_attempts"]
        artifact["workflow_elapsed_seconds"] = time.monotonic() - run_started
        _write_artifact(safe_output, artifact)
        return safe_output
    except ProbeError:
        artifact["pacing_waits_seconds"] = pacer.waits
        artifact["workflow_elapsed_seconds"] = time.monotonic() - run_started
        try:
            _write_artifact(safe_output, artifact)
        except ProbeError:
            pass
        raise
    finally:
        if owns_client:
            await client.aclose()


async def run_e4_continuation(*, api_key: str, output: Path = E4_OUTPUT,
                              artifact_root: Path = REPO_ROOT / "artifacts",
                              original_artifact: Path = HISTORICAL_ARTIFACT,
                              expected_original_sha256: str = HISTORICAL_ARTIFACT_SHA256,
                              client_factory=None, now=time.monotonic, sleep=asyncio.sleep,
                              authorized: bool = False, quota_confirmed: bool = False,
                              no_competing_workloads_confirmed: bool = False,
                              original_artifact_confirmed: bool = False,
                              e4_not_previously_attempted_confirmed: bool = False) -> Path:
    """Single request continuation for E4 only; separately gated and offline by default."""
    if not all((authorized, quota_confirmed, no_competing_workloads_confirmed,
                original_artifact_confirmed, e4_not_previously_attempted_confirmed)):
        raise ProbeError("e4_continuation_confirmations_required")
    if not isinstance(api_key, str) or not api_key.strip():
        raise ProbeError("missing_groq_api_key")
    digest = hashlib.sha256(original_artifact.read_bytes()).hexdigest()
    if digest != expected_original_sha256 or digest != HISTORICAL_ARTIFACT_SHA256:
        raise ProbeError("historical_artifact_hash_mismatch")
    original = json.loads(original_artifact.read_text(encoding="utf-8"))
    if any(item.get("experiment") == "verification" for item in original.get("requests", [])):
        raise ProbeError("e4_already_attempted")
    manifest = _read_manifest()
    experiment = next(item for item in EXPERIMENTS if item["id"] == "verification")
    if experiment["completion"] != 1024:
        raise ProbeError("e4_completion_setting_changed")
    safe_output = validate_output_path(output, artifact_root=artifact_root,
                                       forbidden_paths=[original_artifact, FIXTURE_ROOT])
    payload, encoded = build_payload(experiment, manifest)
    reservation = IMAGE_TOKEN_RESERVATION + TEXT_SCHEMA_TOKEN_RESERVATION + experiment["completion"]
    if (reservation != E4_TOTAL_RESERVATION or reservation != 5120
            or len(encoded) > MAX_REQUEST_BYTES
            or estimate_text_schema_tokens(experiment, manifest) > TEXT_SCHEMA_TOKEN_RESERVATION):
        raise ProbeError("e4_request_budget_invalid")
    plan = {
        "mode": "single_request_e4_continuation", "live_requests": 1, "maximum_attempts": 1,
        "automatic_retries": 0, "provider_access_requires_all_confirmations": True,
        "historical_artifact_sha256": digest, "original_experiment_id": "verification",
        "model": MODEL, "temperature": TEMPERATURE, "reasoning_effort": REASONING_EFFORT,
        "timeout_seconds": HTTP_TIMEOUT_SECONDS, "completion_ceiling": 1024,
        "reserved_image_tokens": IMAGE_TOKEN_RESERVATION,
        "reserved_text_schema_tokens": TEXT_SCHEMA_TOKEN_RESERVATION,
        "total_reserved_tokens": reservation,
        "request": sanitize_payload_for_report(payload, experiment, manifest),
    }
    if safe_output.parent.exists() and safe_output.parent.is_symlink():
        raise ProbeError("symlink_output_path")
    artifact: dict[str, Any] = {
        "run_id": "phase4a3-e4-continuation", "model": MODEL, "status": "prepared",
        "semantic_review": "required_independent_manual_review", "live_attempts": 0,
        "automatic_retries": 0, "usage_totals": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "plan": plan, "requests": [],
    }
    client = (httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS, follow_redirects=False,
                                limits=httpx.Limits(max_connections=1, max_keepalive_connections=1))
              if client_factory is None else client_factory())
    pacer = ProbePacer(now=now, sleep=sleep)
    started = time.monotonic()
    record: dict[str, Any] | None = None
    try:
        _write_artifact(safe_output, artifact)
        try:
            waited = await pacer.before_dispatch(reservation)
        except ProbeError as exc:
            artifact["status"] = "stopped_before_dispatch"
            artifact["error"] = str(exc)
            raise
        record = {"experiment": "verification", "attempt": 1,
                  "request": plan["request"], "serialized_request_bytes": len(encoded),
                  "reserved_tokens": reservation, "pacing_wait_seconds": waited, "status": "dispatched"}
        artifact["requests"].append(record)
        artifact["live_attempts"] = 1
        _write_artifact(safe_output, artifact)
        request_started = time.monotonic()
        try:
            response = await asyncio.wait_for(
                client.post(ENDPOINT, content=encoded,
                            headers={"Authorization": f"Bearer {api_key}",
                                     "Content-Type": "application/json", "Accept": "application/json"},
                            timeout=HTTP_TIMEOUT_SECONDS), timeout=HTTP_TIMEOUT_SECONDS)
        except (TimeoutError, httpx.TimeoutException, httpx.TransportError) as exc:
            record["latency_seconds"] = time.monotonic() - request_started
            record["status"] = "transport_failure"
            record["diagnostics"] = {
                "category": "timeout" if isinstance(exc, (TimeoutError, httpx.TimeoutException)) else "network_error"
            }
            artifact["status"] = "stopped_on_transport_failure"
            raise ProbeError("provider_transport_failure") from None
        record["latency_seconds"] = time.monotonic() - request_started
        record["http_status"] = response.status_code
        record["diagnostics"] = _safe_provider_diagnostics(response, secret=api_key)
        if response.status_code < 200 or response.status_code >= 300:
            record["status"] = "provider_rejected"
            artifact["status"] = "stopped_on_provider_failure"
            raise ProbeError("provider_http_rejected")
        try:
            content, usage, returned_model = _parse_provider_response(response)
        except ProbeError as exc:
            record["status"] = "invalid_provider_response"
            record["validation_error"] = str(exc)
            artifact["status"] = "stopped_on_invalid_response"
            raise
        record.update({"status": "response_persisted", "raw_response": content,
                       "returned_model": returned_model, "usage": usage,
                       "rate_headers": record["diagnostics"].get("rate_headers", {}),
                       "provenance": {"FIG-E4": manifest["evidence"]["FIG-E4"]}})
        _write_artifact(safe_output, artifact)
        try:
            validated_usage = _validate_usage(usage, completion_ceiling=1024,
                                              request_reservation=reservation,
                                              aggregate_before=artifact["usage_totals"])
        except ProbeError as exc:
            record["usage_validation"] = str(exc)
            if str(exc) == "provider_invalid_usage":
                record["status"] = "invalid_usage"
                artifact["status"] = "stopped_on_invalid_usage"
            else:
                record["status"] = "usage_exceeded_reservation"
                artifact["status"] = "stopped_on_usage_exceeded_reservation"
            raise
        record["usage"] = validated_usage
        artifact["usage_totals"] = validated_usage.copy()
        _write_artifact(safe_output, artifact)
        try:
            await pacer.observe(response)
        except ProbeError as exc:
            record["status"] = "invalid_quota_metadata"
            record["validation_error"] = str(exc)
            artifact["status"] = "stopped_on_invalid_quota_metadata"
            raise
        try:
            parsed = _parse_structured(content, SCHEMAS["verification"])
        except ProbeError as exc:
            record["status"] = "structural_validation_failed"
            record["validation_error"] = str(exc)
            artifact["status"] = "stopped_on_schema_validation"
            raise
        record["parsed_response"] = parsed
        _write_artifact(safe_output, artifact)
        try:
            result = _evaluate("verification", parsed, manifest)
        except ProbeError as exc:
            record["status"] = "application_validation_failed"
            record["application_validation"] = "failed"
            record["validation_error"] = str(exc)
            artifact["status"] = "stopped_on_application_validation"
            raise
        record.update({"application_validation": "passed", "parsed_response": parsed,
                       "expected_result_validation": result, "status": "complete"})
        artifact["status"] = "complete"
        result["semantic_review"] = "pending_manual_review"
        return safe_output
    except ProbeError as exc:
        artifact["error"] = str(exc)
        raise
    finally:
        artifact["pacing_waits_seconds"] = pacer.waits
        artifact["workflow_elapsed_seconds"] = time.monotonic() - started
        try:
            _write_artifact(safe_output, artifact)
        finally:
            await client.aclose()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Enable the separately authorized live phase")
    parser.add_argument("--authorize-live", action="store_true", help="Explicit second live-dispatch gate")
    parser.add_argument("--confirm-free-tier-quota", action="store_true",
                        help="Confirm sufficient available free-tier quota before dispatch")
    parser.add_argument("--confirm-no-competing-org-workloads", action="store_true",
                        help="Confirm no competing organization workloads before dispatch")
    parser.add_argument("--continue-e4-only", action="store_true",
                        help="Prepare or separately authorize the single E4 continuation")
    parser.add_argument("--confirm-original-artifact-hash", action="store_true",
                        help="Confirm the preserved original artifact and expected SHA-256")
    parser.add_argument("--confirm-e4-not-attempted", action="store_true",
                        help="Confirm E4 was not previously attempted")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    if args.continue_e4_only:
        if not args.live:
            try:
                manifest = _read_manifest()
                experiment = next(item for item in EXPERIMENTS if item["id"] == "verification")
                payload, encoded = build_payload(experiment, manifest)
                print(json.dumps({"mode": "offline_e4_continuation_plan", "live_requests": 0,
                                  "maximum_attempts": 1, "automatic_retries": 0,
                                  "plan": {"model": MODEL, "temperature": TEMPERATURE,
                                           "reasoning_effort": REASONING_EFFORT,
                                           "timeout_seconds": HTTP_TIMEOUT_SECONDS,
                                           "completion_ceiling": 1024,
                                           "reserved_image_tokens": IMAGE_TOKEN_RESERVATION,
                                           "reserved_text_schema_tokens": TEXT_SCHEMA_TOKEN_RESERVATION,
                                           "total_reserved_tokens": E4_TOTAL_RESERVATION,
                                           "request": sanitize_payload_for_report(payload, experiment, manifest)}} , indent=2))
            except ProbeError as exc:
                parser.error(str(exc))
            return 0
        if not all((args.authorize_live, args.confirm_free_tier_quota,
                    args.confirm_no_competing_org_workloads, args.confirm_original_artifact_hash,
                    args.confirm_e4_not_attempted)):
            parser.error("E4 live continuation requires all five separate confirmations")
        try:
            path = asyncio.run(run_e4_continuation(
                api_key=os.environ.get("GROQ_API_KEY", ""), output=args.output,
                authorized=True, quota_confirmed=True, no_competing_workloads_confirmed=True,
                original_artifact_confirmed=True, e4_not_previously_attempted_confirmed=True))
        except ProbeError as exc:
            parser.error(str(exc))
        print(json.dumps({"artifact": str(path), "status": "complete"}))
        return 0
    if not args.live:
        if args.authorize_live:
            parser.error("--authorize-live requires --live")
        try:
            print(json.dumps(make_plan(), indent=2))
        except ProbeError as exc:
            parser.error(str(exc))
        return 0
    if not args.authorize_live:
        parser.error("Live requests require both --live and --authorize-live after separate user approval")
    if not args.confirm_free_tier_quota or not args.confirm_no_competing_org_workloads:
        parser.error("Live requests also require quota and no-competing-workload confirmation")
    try:
        path = asyncio.run(run_live(api_key=os.environ.get("GROQ_API_KEY", ""), output=args.output,
                                    authorized=True, quota_confirmed=True,
                                    no_competing_workloads_confirmed=True))
    except ProbeError as exc:
        parser.error(str(exc))
    print(json.dumps({"artifact": str(path), "status": "complete"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
