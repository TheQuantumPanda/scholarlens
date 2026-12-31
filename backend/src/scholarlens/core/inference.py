"""Typed provider-independent inference requests and selected manifest serialization."""
from __future__ import annotations

import base64
import copy
import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Annotated, Literal, Union

from pydantic import Field, TypeAdapter, model_validator

from scholarlens.core.evidence import StrictRecord, TableCell
from scholarlens.core.research_evidence import (PreparedEvidenceManifest, validate_prepared_manifest,
    validate_text_only_manifest)


def constrain_schema_string_enums(
    schema: dict[str, object],
    constraints: Mapping[tuple[str, ...], Iterable[str]],
) -> dict[str, object]:
    """Return a deterministic request-local schema with selected string enums.

    Paths address schema objects directly (including through ``items``). The
    input schema is never mutated. Empty, duplicate-only, malformed, or
    incompatible scopes fail closed instead of producing a permissive schema.
    Callers should omit a constraint when a response array may legitimately be
    empty and the request has no eligible values; local validation remains the
    authority for any emitted items.
    """
    if not isinstance(schema, dict) or not isinstance(constraints, Mapping):
        raise ValueError("response schema constraints are invalid")
    result = copy.deepcopy(schema)
    for path, raw_values in constraints.items():
        if (not isinstance(path, tuple) or not path or
                any(not isinstance(part, str) or not part for part in path)):
            raise ValueError("response schema constraint path is invalid")
        if isinstance(raw_values, (str, bytes)):
            raise ValueError("response schema enum values must be a collection of strings")
        values = tuple(raw_values)
        if (not values or any(not isinstance(value, str) or not value.strip() for value in values) or
                len(set(values)) != len(values)):
            raise ValueError("response schema enum values must be nonempty, unique strings")
        node: object = result
        for part in path:
            if not isinstance(node, dict) or part not in node:
                raise ValueError("response schema constraint target is missing")
            node = node[part]
        if not isinstance(node, dict) or node.get("type") != "string":
            raise ValueError("response schema constraint target is not a string")
        existing = node.get("enum")
        permitted = set(values)
        if existing is not None:
            if (not isinstance(existing, list) or
                    any(not isinstance(value, str) for value in existing)):
                raise ValueError("existing response schema enum is invalid")
            permitted.intersection_update(existing)
        if not permitted:
            raise ValueError("response schema constraint conflicts with existing enum")
        node["enum"] = sorted(permitted)
    return result


class InferenceSettings(StrictRecord):
    model_id: str = Field(min_length=1)
    temperature: float = Field(ge=0.0, le=2.0, allow_inf_nan=False)
    max_completion_tokens: int = Field(ge=1)
    reasoning_effort: str = Field(min_length=1)
    structured_output_mode: Literal["schema_aware", "strict", "compatibility"] = "schema_aware"


class PromptText(StrictRecord):
    kind: Literal["prompt_text"] = "prompt_text"
    text: str = Field(min_length=1)


class EvidenceText(StrictRecord):
    kind: Literal["evidence_text"] = "evidence_text"
    alias: str = Field(min_length=1)
    paper_ref: str = Field(pattern=r"^P[1-5]$")
    text: str
    limitations: tuple[str, ...] = ()
    context: Literal["source", "accepted_caption"] = "source"


class EvidenceTable(StrictRecord):
    kind: Literal["evidence_table"] = "evidence_table"
    alias: str = Field(min_length=1)
    paper_ref: str = Field(pattern=r"^P[1-5]$")
    cells: tuple[TableCell, ...] = Field(min_length=1)
    limitations: tuple[str, ...]

    @model_validator(mode="after")
    def identify_unverified_cells(self) -> "EvidenceTable":
        if "parser_cells_unverified" not in self.limitations:
            raise ValueError("parser-derived table cells must be labeled unverified")
        return self


class EvidenceImage(StrictRecord):
    kind: Literal["evidence_image"] = "evidence_image"
    alias: str = Field(min_length=1)
    paper_ref: str = Field(pattern=r"^P[1-5]$")
    media_type: Literal["image/png", "image/jpeg"]
    data: bytes = Field(min_length=1)
    limitations: tuple[str, ...] = ()


class CaptionContext(StrictRecord):
    kind: Literal["caption_context"] = "caption_context"
    caption_alias: str = Field(min_length=1)
    target_alias: str = Field(min_length=1)


class PaperAttribution(StrictRecord):
    """Local-only mapping from request-local paper token to canonical paper identity."""
    paper_ref: str = Field(pattern=r"^P[1-5]$")
    paper_id: str = Field(min_length=1)


InferenceContent = Annotated[Union[PromptText, EvidenceText, EvidenceTable, EvidenceImage, CaptionContext],
                            Field(discriminator="kind")]


class InferenceMessage(StrictRecord):
    role: Literal["system", "user", "assistant"]
    content: tuple[InferenceContent, ...] = Field(min_length=1)


class InferenceUsage(StrictRecord):
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def consistent_total(self):
        if (self.total_tokens is not None and self.prompt_tokens is not None
                and self.completion_tokens is not None
                and self.total_tokens != self.prompt_tokens + self.completion_tokens):
            raise ValueError("reported total usage must equal prompt plus completion usage")
        return self


class InferenceTransportMetadata(StrictRecord):
    provider_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    http_status: int = Field(ge=100, le=599)
    request_id: str | None = None
    rate_limit_headers: tuple[tuple[str, str], ...] = ()


class ResearchInferenceResponse(StrictRecord):
    request_identity: str = Field(pattern=r"^[0-9a-f]{64}$")
    content: str = Field(min_length=1)
    usage: InferenceUsage | None
    transport: InferenceTransportMetadata


class PreparedInferenceRequest(StrictRecord):
    """Frozen selected outbound payload, schema and settings with deterministic identity."""

    manifest_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    selected_aliases: tuple[str, ...] = Field(min_length=1)
    paper_attributions: tuple[PaperAttribution, ...] = Field(min_length=1)
    settings: InferenceSettings
    messages: tuple[InferenceMessage, ...] = Field(min_length=1)
    response_schema_json: str | None = None
    request_identity: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def verify_request_identity(self) -> "PreparedInferenceRequest":
        if len(set(self.selected_aliases)) != len(self.selected_aliases):
            raise ValueError("selected evidence aliases must be unique")
        serialized_aliases: set[str] = set()
        alias_papers: dict[str, str] = {}
        relationships: list[tuple[str, str]] = []
        for message in self.messages:
            for part in message.content:
                if isinstance(part, (EvidenceText, EvidenceTable, EvidenceImage)):
                    serialized_aliases.add(part.alias)
                    previous = alias_papers.setdefault(part.alias, part.paper_ref)
                    if previous != part.paper_ref:
                        raise ValueError("paper attribution must be consistent across representations")
                elif isinstance(part, CaptionContext):
                    relationships.append((part.caption_alias, part.target_alias))
        if serialized_aliases != set(self.selected_aliases):
            raise ValueError("selected aliases must exactly match serialized evidence representations")
        if any(source not in serialized_aliases or target not in serialized_aliases for source, target in relationships):
            raise ValueError("caption relationship endpoints must resolve to transmitted evidence")
        attribution_map = {item.paper_ref: item.paper_id for item in self.paper_attributions}
        if (len(attribution_map) != len(self.paper_attributions) or
                set(alias_papers.values()) != set(attribution_map)):
            raise ValueError("paper attribution mapping must exactly cover transmitted evidence")
        if self.response_schema_json is not None:
            try:
                schema = json.loads(self.response_schema_json)
            except (json.JSONDecodeError, TypeError):
                raise ValueError("response schema must be canonical JSON") from None
            if not isinstance(schema, dict) or _canonical_json(schema) != self.response_schema_json:
                raise ValueError("response schema must be a canonical JSON object")
        expected = compute_request_identity(self.manifest_id, self.selected_aliases, self.paper_attributions, self.settings,
                                            self.messages, self.response_schema_json)
        if self.request_identity != expected:
            raise ValueError("prepared request identity does not match exact payload and settings")
        return self


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _canonical_payload(messages: tuple[InferenceMessage, ...]) -> list[object]:
    dumped = TypeAdapter(tuple[InferenceMessage, ...]).dump_python(messages, mode="python")
    # Keep binary content intact until the deterministic base64 identity encoding below.
    def encode(value):
        if isinstance(value, bytes):
            return {"$bytes_base64": base64.b64encode(value).decode("ascii")}
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(item) for item in value]
        return value
    return encode(dumped)


def compute_request_identity(
    manifest_id: str,
    selected_aliases: tuple[str, ...],
    paper_attributions: tuple[PaperAttribution, ...],
    settings: InferenceSettings,
    messages: tuple[InferenceMessage, ...],
    response_schema_json: str | None,
) -> str:
    body = {"manifest_id": manifest_id, "selected_aliases": list(selected_aliases),
            "paper_attributions": [item.model_dump(mode="json") for item in paper_attributions],
            "settings": settings.model_dump(mode="json"), "messages": _canonical_payload(messages),
            "response_schema_json": response_schema_json}
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def serialize_manifest_request(
    manifest: PreparedEvidenceManifest,
    *,
    selected_aliases: tuple[str, ...],
    prompt: str,
    settings: InferenceSettings,
    response_schema: dict[str, object] | None = None,
) -> PreparedInferenceRequest:
    """Serialize only explicitly selected, included manifest evidence into immutable typed content."""
    manifest = validate_prepared_manifest(manifest)
    settings = InferenceSettings.model_validate(settings.model_dump(mode="python"))
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("inference prompt must contain non-whitespace text")
    if not selected_aliases or len(set(selected_aliases)) != len(selected_aliases):
        raise ValueError("selected aliases must be non-empty and unique")
    aliases = {item.alias: item.evidence_id for item in manifest.aliases}
    alias_by_id = {item.evidence_id: item.alias for item in manifest.aliases}
    unknown = set(selected_aliases).difference(aliases)
    if unknown:
        raise ValueError("selected alias is absent from prepared manifest")
    if response_schema is not None and not isinstance(response_schema, dict):
        raise ValueError("response schema must be an object")
    schema_json = None if response_schema is None else _canonical_json(response_schema)

    selected_ids = {aliases[alias] for alias in selected_aliases}
    caption_by_target: dict[str, list[tuple[str, str]]] = {}
    relationships: list[tuple[str, str]] = []
    for link in manifest.caption_links:
        target_id = link.target_evidence_id
        if target_id in selected_ids:
            caption_alias = next(item.alias for item in manifest.aliases if item.evidence_id == link.source_evidence_id)
            target_alias = next(item.alias for item in manifest.aliases if item.evidence_id == target_id)
            caption_by_target.setdefault(target_id, []).append((caption_alias, target_alias))
            relationships.append((caption_alias, target_alias))

    # Preserve caller alias order.
    ordered_ids = [aliases[alias] for alias in selected_aliases]
    for target_id in ordered_ids.copy():
        for caption_alias, _ in sorted(caption_by_target.get(target_id, ())):
            caption_id = aliases[caption_alias]
            if caption_id not in ordered_ids:
                ordered_ids.append(caption_id)
    serialized_aliases = tuple(alias_by_id[evidence_id] for evidence_id in ordered_ids)
    reps_by_id: dict[str, list] = {}
    for representation in manifest.representations:
        reps_by_id.setdefault(representation.evidence_id, []).append(representation)

    content: list[InferenceContent] = [PromptText(text=prompt)]
    ownership_by_id = {source.evidence.evidence_id: source.evidence.ownership.paper_id for source in manifest.sources}
    paper_ref_by_id = {paper_id: f"P{index + 1}" for index, paper_id in enumerate(manifest.scope.paper_ids)}
    for evidence_id in ordered_ids:
        alias = next(item.alias for item in manifest.aliases if item.evidence_id == evidence_id)
        applicable_targets = sorted({target for caption, target in relationships if caption == alias})
        paper_ref = paper_ref_by_id[ownership_by_id[evidence_id]]
        for representation in reps_by_id.get(evidence_id, ()):
            if representation.modality == "text":
                content.append(EvidenceText(alias=alias, text=representation.text,
                    limitations=representation.limitations,
                    paper_ref=paper_ref,
                    context="accepted_caption" if applicable_targets else "source"))
            elif representation.modality == "table_cells":
                content.append(EvidenceTable(alias=alias, cells=representation.table_cells,
                                             limitations=representation.limitations, paper_ref=paper_ref))
            elif representation.modality == "image":
                media_type = representation.media_type
                data = representation.asset_bytes
                if media_type not in ("image/png", "image/jpeg") or data is None:
                    raise ValueError("manifest image representation has unsupported media type or missing bytes")
                if media_type == "image/png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("PNG representation bytes are invalid")
                if media_type == "image/jpeg" and not (data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")):
                    raise ValueError("JPEG representation bytes are invalid")
                content.append(EvidenceImage(alias=alias, paper_ref=paper_ref, media_type=media_type, data=data,
                                             limitations=representation.limitations))
    for caption_alias, target_alias in sorted(set(relationships)):
        content.append(CaptionContext(caption_alias=caption_alias, target_alias=target_alias))

    messages = (InferenceMessage(role="user", content=tuple(content)),)
    used_refs = {paper_ref_by_id[ownership_by_id[evidence_id]] for evidence_id in ordered_ids}
    paper_attributions = tuple(PaperAttribution(paper_ref=ref, paper_id=paper_id)
        for paper_id, ref in paper_ref_by_id.items() if ref in used_refs)
    request_identity = compute_request_identity(manifest.manifest_id, serialized_aliases, paper_attributions, settings,
                                                messages, schema_json)
    return PreparedInferenceRequest(manifest_id=manifest.manifest_id, selected_aliases=serialized_aliases,
        paper_attributions=paper_attributions, settings=settings, messages=messages, response_schema_json=schema_json,
        request_identity=request_identity)


def serialize_text_only_manifest_request(
    manifest: PreparedEvidenceManifest,
    *,
    selected_aliases: tuple[str, ...],
    prompt: str,
    settings: InferenceSettings,
    response_schema: dict[str, object] | None = None,
) -> PreparedInferenceRequest:
    """Serialize a text-only experimental manifest after rejecting every visual representation."""
    validate_text_only_manifest(manifest)
    return serialize_manifest_request(manifest, selected_aliases=selected_aliases, prompt=prompt,
        settings=settings, response_schema=response_schema)
