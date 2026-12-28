"""Model-independent representation planning over canonical evidence snapshots."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from scholarlens.core.evidence import (
    CanonicalEvidence,
    FigureEvidence,
    TableEvidence,
    TextEvidence,
)
from scholarlens.core.retrieval import (
    EVIDENCE_REPRESENTATION_MULTIMODAL_V1,
    EVIDENCE_REPRESENTATION_TEXT_ONLY_V1,
    EmbeddingInput,
    ExcludedEvidence,
    ExpectedRepresentation,
    IndexCoverage,
    RepresentationProvenance,
)
from scholarlens.embedding.errors import EmbeddingInputValidationError
from scholarlens.storage.repository import CompletedExtraction, LocalRepository

POLICY_VERSION = EVIDENCE_REPRESENTATION_MULTIMODAL_V1
TEXT_ONLY_POLICY_VERSION = EVIDENCE_REPRESENTATION_TEXT_ONLY_V1
SUPPORTED_REPRESENTATION_POLICIES = frozenset({POLICY_VERSION, TEXT_ONLY_POLICY_VERSION})
# Older persisted/test configurations use this multimodal identity. Keep its
# planning semantics intact; only the new text-only identity changes eligibility.
LEGACY_MULTIMODAL_POLICY_VERSION = "canonical-v1"
SUPPORTED_REPRESENTATION_POLICIES = SUPPORTED_REPRESENTATION_POLICIES | {LEGACY_MULTIMODAL_POLICY_VERSION}
DEFAULT_MAX_TEXT_CHARS = 32768


def _evidence_digest(item: CanonicalEvidence) -> str:
    raw = json.dumps(item.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _serialize_table(item: TableEvidence, captions: tuple[TextEvidence, ...]) -> str:
    lines = [f"Table (extraction={item.extraction.status}, structure={item.structure_state}, unverified_parser_cells)"]
    if captions:
        lines.append("Captions:")
        lines.extend(caption.original_text.strip() for caption in captions)
    lines.append("Cells:")
    ordered_cells = sorted(
        item.cells,
        key=lambda c: (c.row, c.column, c.row_span, c.column_span, c.is_header, c.text),
    )
    for cell in ordered_cells:
        lines.append(
            f"[r{cell.row},c{cell.column},rs={cell.row_span},cs={cell.column_span},header={int(cell.is_header)}] {cell.text}"
        )
    return "\n".join(lines)


@dataclass(frozen=True)
class PlannedRepresentation:
    """One embeddable representation paired with its audit provenance."""

    embedding_input: EmbeddingInput
    provenance: RepresentationProvenance


@dataclass(frozen=True)
class RepresentationPlan:
    """Complete coverage inventory and ordered embeddable inputs for one completed snapshot."""

    workspace_id: str
    document_id: str
    snapshot_id: str
    coverage: IndexCoverage
    items: tuple[PlannedRepresentation, ...]


def plan_document_representations(
    repository: LocalRepository,
    completed: CompletedExtraction,
    *,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
    evidence_representation: str = POLICY_VERSION,
) -> RepresentationPlan:
    """Construct an explicit IndexCoverage and ordered EmbeddingInputs for a snapshot."""
    if max_text_chars < 1:
        raise ValueError("max_text_chars must be positive")
    if evidence_representation not in SUPPORTED_REPRESENTATION_POLICIES:
        raise ValueError("unsupported evidence representation policy")
    text_only = evidence_representation == TEXT_ONLY_POLICY_VERSION
    snapshot = completed.snapshot
    collection = completed.collection
    if not collection.evidence:
        raise EmbeddingInputValidationError("snapshot contains no canonical evidence")

    by_id = {item.evidence_id: item for item in collection.evidence}
    accepted_captions: dict[str, list[TextEvidence]] = {}
    caption_targets_by_source: dict[str, list[str]] = {}
    for rel in collection.relationships:
        if rel.validation == "accepted" and rel.application_confirmed:
            source = by_id.get(rel.source_evidence_id)
            if isinstance(source, TextEvidence) and source.extraction.status != "failed" and source.original_text.strip():
                accepted_captions.setdefault(rel.target_evidence_id, []).append(source)
                caption_targets_by_source.setdefault(source.evidence_id, []).append(rel.target_evidence_id)

    for captions in accepted_captions.values():
        captions.sort(
            key=lambda c: (c.page_number or 0, c.reading_order if c.reading_order is not None else -1, c.evidence_id)
        )
    for target_ids in caption_targets_by_source.values():
        target_ids.sort()

    expected: list[ExpectedRepresentation] = []
    excluded: list[ExcludedEvidence] = []
    planned: list[PlannedRepresentation] = []

    for item in collection.evidence:
        if item.extraction.status == "failed":
            excluded.append(ExcludedEvidence(item.evidence_id, "failed_extraction"))
            continue

        captions = tuple(accepted_captions.get(item.evidence_id, ()))
        text: str | None = None
        crop_path: str | None = None
        crop_asset_id: str | None = None
        crop_sha256: str | None = None
        representation_kind: str

        if isinstance(item, TextEvidence):
            if not item.original_text.strip():
                excluded.append(ExcludedEvidence(item.evidence_id, "empty_text"))
                continue
            text = item.original_text
            representation_kind = "text_caption" if text_only and item.evidence_id in caption_targets_by_source else "text_original"

        elif isinstance(item, TableEvidence):
            has_cells = any(cell.text.strip() for cell in item.cells)
            if text_only:
                if not has_cells:
                    excluded.append(ExcludedEvidence(item.evidence_id, "no_eligible_textual_table_cells"))
                    continue
                text = _serialize_table(item, ())
                representation_kind = "table_cells_only"
            else:
                if item.crop is not None:
                    resolved = repository.resolve_snapshot_asset(snapshot.workspace_id, snapshot.snapshot_id, item.crop)
                    crop_path = resolved.as_posix()
                    crop_asset_id = item.crop.asset_id
                    crop_sha256 = item.crop.content_sha256
                if not has_cells and crop_path is None:
                    excluded.append(ExcludedEvidence(item.evidence_id, "unusable_table_no_cells_or_crop"))
                    continue
                if has_cells:
                    text = _serialize_table(item, captions)
                    representation_kind = "table_cells_and_crop" if crop_path is not None else "table_cells_only"
                else:
                    text = "\n".join(c.original_text.strip() for c in captions) if captions else None
                    representation_kind = "table_crop_and_caption" if captions else "table_crop_only"

        elif isinstance(item, FigureEvidence) and text_only:
            excluded.append(ExcludedEvidence(item.evidence_id, "visual_representation_excluded_text_only_policy"))
            continue

        elif isinstance(item, FigureEvidence):
            if item.crop is None:
                excluded.append(ExcludedEvidence(item.evidence_id, "missing_visual_crop"))
                continue
            resolved = repository.resolve_snapshot_asset(snapshot.workspace_id, snapshot.snapshot_id, item.crop)
            crop_path = resolved.as_posix()
            crop_asset_id = item.crop.asset_id
            crop_sha256 = item.crop.content_sha256
            if captions:
                text = "\n".join(c.original_text.strip() for c in captions)
                representation_kind = "figure_crop_and_caption"
            else:
                text = None
                representation_kind = "figure_crop_only"

        else:  # pragma: no cover - exhaustive over CanonicalEvidence union
            excluded.append(ExcludedEvidence(item.evidence_id, f"unsupported_modality:{item.modality}"))
            continue

        if text is not None and len(text) > max_text_chars:
            raise EmbeddingInputValidationError(
                f"evidence {item.evidence_id} exceeds max_text_chars={max_text_chars}"
            )

        caption_ids = () if text_only else tuple(c.evidence_id for c in captions)
        caption_digests = () if text_only else tuple(_evidence_digest(c) for c in captions)
        caption_targets = tuple(caption_targets_by_source.get(item.evidence_id, ())) if text_only else ()
        payload = {
            "policy_version": evidence_representation,
            "evidence_id": item.evidence_id,
            "modality": item.modality,
            "extraction_status": item.extraction.status,
            "representation_kind": representation_kind,
            "text": text,
            "crop_asset_id": crop_asset_id,
            "crop_content_sha256": crop_sha256,
            "caption_evidence_ids": list(caption_ids),
            "caption_digests": list(caption_digests),
            **({"caption_relationship_target_ids": list(caption_targets)} if text_only else {}),
        }
        input_sha256 = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        representation_id = f"{representation_kind}:{input_sha256[:16]}"

        metadata = {
            "policy_version": evidence_representation,
            "extraction_status": item.extraction.status,
            "modality": item.modality,
        }
        if caption_targets:
            metadata["caption_relationship_target_ids"] = caption_targets
        if isinstance(item, TableEvidence):
            metadata["structure_state"] = item.structure_state
            metadata["parser_cells_unverified"] = True

        emb_input = EmbeddingInput(
            evidence_id=item.evidence_id,
            representation_id=representation_id,
            input_sha256=input_sha256,
            text=text,
            image_path=crop_path,
            image_sha256=crop_sha256,
        )
        provenance = RepresentationProvenance(
            evidence_id=item.evidence_id,
            representation_id=representation_id,
            representation_kind=representation_kind,
            input_sha256=input_sha256,
            crop_asset_id=crop_asset_id,
            crop_content_sha256=crop_sha256,
            caption_evidence_ids=caption_ids,
            metadata_json=json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False),
        )
        expected.append(ExpectedRepresentation(item.evidence_id, representation_id))
        planned.append(PlannedRepresentation(emb_input, provenance))

    coverage = IndexCoverage(expected=tuple(expected), excluded=tuple(excluded))
    return RepresentationPlan(
        workspace_id=snapshot.workspace_id,
        document_id=snapshot.document_id,
        snapshot_id=snapshot.snapshot_id,
        coverage=coverage,
        items=tuple(planned),
    )
