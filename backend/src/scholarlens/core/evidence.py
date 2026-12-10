"""Canonical, application-owned evidence and source provenance contracts."""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationInfo, field_validator, model_validator

_IDENTITY_VALIDATION_TOKEN = object()


def _is_identity_normalization(info: ValidationInfo) -> bool:
    return bool(info.context and info.context.get("_identity_normalization") is _IDENTITY_VALIDATION_TOKEN)


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Ownership(StrictRecord):
    workspace_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)


class BoundingBox(StrictRecord):
    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def valid_box(self):
        if not all(math.isfinite(v) for v in (self.x0, self.y0, self.x1, self.y1)) or self.x0 >= self.x1 or self.y0 >= self.y1:
            raise ValueError("bounding box must be finite and non-inverted")
        return self


class PageGeometry(StrictRecord):
    page_number: int = Field(ge=1)
    width_points: float = Field(gt=0, allow_inf_nan=False)
    height_points: float = Field(gt=0, allow_inf_nan=False)
    rotation_degrees: Literal[0, 90, 180, 270] = 0
    coordinate_convention: Literal["pdf_points_top_left_unrotated_crop_local"] = "pdf_points_top_left_unrotated_crop_local"


class SourceRegion(StrictRecord):
    geometry: PageGeometry | None = None
    bbox: BoundingBox | None = None
    geometry_state: Literal["valid", "invalid", "missing"] = "valid"
    boundary_accuracy: Literal["unknown", "parser_detected", "validated"] = "unknown"

    @model_validator(mode="after")
    def within_page(self):
        if self.geometry_state == "valid":
            if self.geometry is None or self.bbox is None:
                raise ValueError("valid region requires page geometry and a bounding box")
            if self.bbox.x0 < 0 or self.bbox.y0 < 0 or self.bbox.x1 > self.geometry.width_points or self.bbox.y1 > self.geometry.height_points:
                raise ValueError("valid region must be within page bounds")
        elif self.geometry_state == "missing" and (self.geometry is not None or self.bbox is not None):
            raise ValueError("missing region cannot carry geometry or bounds")
        return self


class AssetReference(StrictRecord):
    asset_id: str
    content_sha256: str
    media_type: str = Field(min_length=1)

    @field_validator("asset_id")
    @classmethod
    def safe_id(cls, value):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}", value) or "\\" in value or any(part in ("", ".", "..") for part in value.split("/")):
            raise ValueError("asset identifier must be a safe relative application identifier")
        return value

    @field_validator("content_sha256")
    @classmethod
    def sha256(cls, value):
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("expected lowercase SHA-256")
        return value


class ExtractionIssue(StrictRecord):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)


class ExtractionState(StrictRecord):
    status: Literal["complete", "partial", "failed"]
    issues: tuple[ExtractionIssue, ...] = ()


class CaptionRelationship(StrictRecord):
    """An application-reviewed association from caption text to a visual object."""
    source_evidence_id: str = Field(min_length=1)
    target_evidence_id: str = Field(min_length=1)
    origin: Literal["parser", "human", "provider_suggestion"]
    validation: Literal["unresolved", "accepted", "rejected"] = "unresolved"
    application_confirmed: bool = False
    caption_label: str | None = None

    @model_validator(mode="after")
    def review_state_is_consistent(self):
        if self.validation == "accepted" and not self.application_confirmed:
            raise ValueError("accepted caption association requires application confirmation")
        if self.validation == "unresolved" and self.application_confirmed:
            raise ValueError("unresolved caption association cannot be application-confirmed")
        return self


class LegacyProvenance(StrictRecord):
    chunk_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)


class EvidenceBase(StrictRecord):
    evidence_id: str = Field(min_length=1)
    ownership: Ownership
    pdf_sha256: str
    extraction_revision: str = Field(min_length=1)
    schema_version: str = Field(default="1", min_length=1)
    pipeline_version: str = Field(min_length=1)
    page_number: int | None = Field(default=None, ge=1)
    regions: tuple[SourceRegion, ...] = ()
    extraction: ExtractionState

    @field_validator("pdf_sha256")
    @classmethod
    def fingerprint(cls, value):
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("expected lowercase SHA-256")
        return value

    @model_validator(mode="after")
    def identity_matches_content(self, info: ValidationInfo):
        if _is_identity_normalization(info):
            return self
        payload = self.model_dump(mode="json", exclude={"evidence_id"})
        expected = canonical_evidence_id(self.ownership.document_id, self.pdf_sha256, self.extraction_revision, payload)
        if self.evidence_id != expected:
            raise ValueError("evidence_id does not match canonical content identity")
        return self


class TextEvidence(EvidenceBase):
    modality: Literal["text"]
    original_text: str
    normalized_text: str | None = None
    section: str | None = None
    reading_order: int | None = Field(default=None, ge=0)
    extraction_origin: str = Field(min_length=1)
    legacy_provenance: LegacyProvenance | None = None

    @model_validator(mode="after")
    def completeness(self, info: ValidationInfo):
        if _is_identity_normalization(info):
            return self
        if self.extraction.status == "complete" and (not self.original_text.strip() or self.page_number is None):
            raise ValueError("complete text requires a known page and nonempty original content")
        known_region_pages = {region.geometry.page_number for region in self.regions if region.geometry is not None}
        if self.extraction.status == "complete" and self.page_number is not None and known_region_pages and self.page_number not in known_region_pages:
            raise ValueError("primary text page must match at least one supplied source region")
        if self.extraction.status == "failed" and (self.original_text or self.normalized_text):
            raise ValueError("failed text cannot claim extracted content")
        is_legacy_origin = self.extraction_origin == "legacy_retrieved_passage"
        if is_legacy_origin != (self.legacy_provenance is not None):
            raise ValueError("legacy retrieved origin and provenance must be supplied together")
        if is_legacy_origin and self.extraction.status != "partial":
            raise ValueError("legacy retrieved passages must remain partial evidence")
        if self.extraction_origin.startswith("legacy_") and not is_legacy_origin:
            raise ValueError("legacy origin must be legacy_retrieved_passage")
        if self.legacy_provenance and self.page_number != self.legacy_provenance.page_number:
            raise ValueError("legacy page identity must match canonical page number")
        return self


class TableCell(StrictRecord):
    row: int = Field(ge=0)
    column: int = Field(ge=0)
    text: str
    is_header: bool = False
    row_span: int = Field(default=1, ge=1)
    column_span: int = Field(default=1, ge=1)


class TableEvidence(EvidenceBase):
    modality: Literal["table"]
    crop: AssetReference | None = None
    cells: tuple[TableCell, ...] = ()
    structure_state: Literal["missing", "incomplete", "complete"] = "missing"
    caption_label: str | None = None

    @model_validator(mode="after")
    def table_completeness(self, info: ValidationInfo):
        if _is_identity_normalization(info):
            return self
        if self.structure_state == "missing" and self.cells:
            raise ValueError("missing table structure cannot contain cells")
        if self.structure_state in ("incomplete", "complete") and not self.cells:
            raise ValueError("incomplete or complete table structure requires extracted cells")
        if self._cells_overlap():
            raise ValueError("table cells must not duplicate or overlap grid coordinates")
        if self.extraction.status == "complete" and (self.page_number is None or not self._has_valid_region()):
            raise ValueError("complete table requires a known page and valid in-bounds source region")
        if self.extraction.status == "complete" and not self.cells and self.crop is None:
            raise ValueError("complete table requires usable cells or an original crop")
        if self.structure_state == "complete" and not self.cells:
            raise ValueError("complete table structure requires cells")
        if self.extraction.status == "failed" and (self.cells or self.crop):
            raise ValueError("failed table cannot carry extracted payload")
        return self

    def _has_valid_region(self) -> bool:
        return any(region.geometry_state == "valid" and region.geometry is not None and region.bbox is not None and (self.page_number is None or region.geometry.page_number == self.page_number) for region in self.regions)

    def _cells_overlap(self) -> bool:
        rectangles: list[tuple[int, int, int, int]] = []
        for cell in self.cells:
            row_end, column_end = cell.row + cell.row_span, cell.column + cell.column_span
            for prior_row, prior_column, prior_row_end, prior_column_end in rectangles:
                if cell.row < prior_row_end and prior_row < row_end and cell.column < prior_column_end and prior_column < column_end:
                    return True
            rectangles.append((cell.row, cell.column, row_end, column_end))
        return False


class FigureEvidence(EvidenceBase):
    modality: Literal["figure"]
    crop: AssetReference | None = None
    category: str | None = None
    caption_label: str | None = None

    @model_validator(mode="after")
    def figure_completeness(self, info: ValidationInfo):
        if _is_identity_normalization(info):
            return self
        if self.extraction.status == "complete" and (self.page_number is None or not self._has_valid_region()):
            raise ValueError("complete figure requires a known page and valid in-bounds source region")
        if self.extraction.status == "complete" and self.crop is None and not self._has_valid_region():
            raise ValueError("complete figure requires an original crop or reproducible source region")
        if self.extraction.status == "failed" and self.crop:
            raise ValueError("failed figure cannot carry crop")
        return self

    def _has_valid_region(self) -> bool:
        return any(region.geometry_state == "valid" and region.geometry is not None and region.bbox is not None and (self.page_number is None or region.geometry.page_number == self.page_number) for region in self.regions)


CanonicalEvidence = Annotated[TextEvidence | TableEvidence | FigureEvidence, Field(discriminator="modality")]


def _json_value(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def canonical_evidence_id(document_id: str, pdf_sha256: str, extraction_revision: str, payload: dict) -> str:
    """Hash all evidence and provenance fields, excluding only assigned ID and links.

    The payload is normalized to JSON values so raw constructor dictionaries and
    validated Pydantic records produce the same identity, including defaults.
    """
    if not document_id or not extraction_revision or not re.fullmatch(r"[0-9a-f]{64}", pdf_sha256):
        raise ValueError("document, revision, and lowercase PDF SHA-256 are required")
    stable = _json_value(payload)
    modality = stable.get("modality")
    if modality not in {"text", "table", "figure"}:
        raise ValueError("payload must identify a supported evidence modality")
    stable["evidence_id"] = "canonical-validation-placeholder"
    encoded_input = json.dumps(stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    validated = TypeAdapter(CanonicalEvidence).validate_json(encoded_input, context={"_identity_normalization": _IDENTITY_VALIDATION_TOKEN})
    if (validated.ownership.document_id, validated.pdf_sha256, validated.extraction_revision) != (document_id, pdf_sha256, extraction_revision):
        raise ValueError("identity arguments must match validated evidence provenance")
    stable = validated.model_dump(mode="json", exclude={"evidence_id"})
    body = json.dumps(stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return "ev_" + hashlib.sha256(body).hexdigest()


class EvidenceCollection(StrictRecord):
    evidence: tuple[CanonicalEvidence, ...]
    relationships: tuple[CaptionRelationship, ...] = ()

    @model_validator(mode="after")
    def validate_relationships(self):
        items = {item.evidence_id: item for item in self.evidence}
        if len(items) != len(self.evidence):
            raise ValueError("duplicate evidence identity")
        states_by_pair: dict[tuple[str, str], set[str]] = {}
        for rel in self.relationships:
            pair = (rel.source_evidence_id, rel.target_evidence_id)
            states_by_pair.setdefault(pair, set()).add(rel.validation)
            source, target = items.get(rel.source_evidence_id), items.get(rel.target_evidence_id)
            if source is None or target is None:
                raise ValueError("dangling caption relationship")
            if source.ownership != target.ownership:
                raise ValueError("cross-document/workspace relationship")
            if (source.pdf_sha256, source.extraction_revision, source.pipeline_version, source.schema_version) != (target.pdf_sha256, target.extraction_revision, target.pipeline_version, target.schema_version):
                raise ValueError("caption endpoints must share the same PDF and extraction snapshot")
            if not isinstance(source, TextEvidence) or not isinstance(target, (TableEvidence, FigureEvidence)):
                raise ValueError("caption source must be text and target must be a table or figure")
            if rel.validation == "accepted":
                if not rel.application_confirmed:
                    raise ValueError("accepted caption association requires application confirmation")
                if source.extraction.status == "failed" or target.extraction.status == "failed" or not source.original_text.strip():
                    raise ValueError("accepted caption association requires usable nonfailed evidence")
                if not _has_usable_visual_evidence(target):
                    raise ValueError("accepted caption association requires usable visual target evidence")
                source_label = _caption_label(source.original_text)
                labels = [label for label in (rel.caption_label, source_label, target.caption_label) if label]
                expected_kind = "table" if isinstance(target, TableEvidence) else "figure"
                kinds = {_caption_label_kind(label) for label in labels}
                if any(kind is not None and kind != expected_kind for kind in kinds):
                    raise ValueError("accepted caption label is incompatible with target modality")
                if len({label.casefold() for label in labels}) > 1:
                    raise ValueError("accepted caption labels contradict each other")
        if any(len(states) > 1 for states in states_by_pair.values()):
            raise ValueError("caption-target pair has contradictory current relationship states")
        return self


def _has_usable_visual_evidence(target: TableEvidence | FigureEvidence) -> bool:
    if target.crop is not None or target._has_valid_region():
        return True
    return isinstance(target, TableEvidence) and any(cell.text.strip() for cell in target.cells)


def _caption_label(text: str) -> str | None:
    match = re.match(r"\s*((?:table|figure)\s+[A-Za-z0-9.-]+)\b", text, flags=re.IGNORECASE)
    return match.group(1) if match else None


def _caption_label_kind(label: str) -> str | None:
    match = re.match(r"\s*(table|figure)\b", label, flags=re.IGNORECASE)
    return match.group(1).casefold() if match else None
