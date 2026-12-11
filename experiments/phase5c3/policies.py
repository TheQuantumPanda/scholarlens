"""Experimental T (textual) and V (visual) planners alongside production C planner."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend/src"))

from scholarlens.core.evidence import FigureEvidence, TableEvidence, TextEvidence  # noqa: E402
from scholarlens.core.retrieval import (  # noqa: E402
    EmbeddingInput,
    ExcludedEvidence,
    ExpectedRepresentation,
    IndexCoverage,
    RepresentationProvenance,
)
from scholarlens.embedding.errors import EmbeddingInputValidationError  # noqa: E402
from scholarlens.embedding.planning import (  # noqa: E402
    DEFAULT_MAX_TEXT_CHARS,
    PlannedRepresentation,
    RepresentationPlan,
    _evidence_digest,
    _serialize_table,
    plan_document_representations,
)
from scholarlens.storage.repository import CompletedExtraction, LocalRepository  # noqa: E402

POLICY_VERSIONS = {
    "T": "eval-textual-v1",
    "V": "eval-visual-v1",
    "C": "canonical-multimodal-v1",
}


def _accepted_captions(completed: CompletedExtraction) -> dict[str, list[TextEvidence]]:
    by_id = {item.evidence_id: item for item in completed.collection.evidence}
    accepted: dict[str, list[TextEvidence]] = {}
    for rel in completed.collection.relationships:
        if rel.validation == "accepted" and rel.application_confirmed:
            source = by_id.get(rel.source_evidence_id)
            if isinstance(source, TextEvidence) and source.extraction.status != "failed" and source.original_text.strip():
                accepted.setdefault(rel.target_evidence_id, []).append(source)
    for captions in accepted.values():
        captions.sort(key=lambda c: (c.page_number or 0, c.reading_order if c.reading_order is not None else -1, c.evidence_id))
    return accepted


def plan_policy_representations(
    repository: LocalRepository,
    completed: CompletedExtraction,
    policy: str,
    *,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
) -> RepresentationPlan:
    if policy == "C":
        return plan_document_representations(repository, completed, max_text_chars=max_text_chars)
    if policy not in ("T", "V"):
        raise ValueError(f"unsupported representation policy: {policy}")

    snapshot = completed.snapshot
    collection = completed.collection
    if not collection.evidence:
        raise EmbeddingInputValidationError("snapshot contains no canonical evidence")

    policy_ver = POLICY_VERSIONS[policy]
    accepted_captions = _accepted_captions(completed)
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
            representation_kind = "text_original"

        elif isinstance(item, TableEvidence):
            if policy == "T":
                has_cells = any(cell.text.strip() for cell in item.cells)
                if has_cells:
                    text = _serialize_table(item, captions)
                    representation_kind = "table_cells_only"
                elif captions:
                    text = "\n".join(c.original_text.strip() for c in captions)
                    representation_kind = "table_caption_only"
                else:
                    excluded.append(ExcludedEvidence(item.evidence_id, "unusable_table_no_textual_representation"))
                    continue
            else:
                if item.crop is None:
                    excluded.append(ExcludedEvidence(item.evidence_id, "missing_visual_crop"))
                    continue
                resolved = repository.resolve_snapshot_asset(snapshot.workspace_id, snapshot.snapshot_id, item.crop)
                crop_path = resolved.as_posix()
                crop_asset_id = item.crop.asset_id
                crop_sha256 = item.crop.content_sha256
                representation_kind = "table_crop_only"

        elif isinstance(item, FigureEvidence):
            if policy == "T":
                if not captions:
                    excluded.append(ExcludedEvidence(item.evidence_id, "no_accepted_figure_caption"))
                    continue
                text = "\n".join(c.original_text.strip() for c in captions)
                representation_kind = "figure_caption_only"
            else:
                if item.crop is None:
                    excluded.append(ExcludedEvidence(item.evidence_id, "missing_visual_crop"))
                    continue
                resolved = repository.resolve_snapshot_asset(snapshot.workspace_id, snapshot.snapshot_id, item.crop)
                crop_path = resolved.as_posix()
                crop_asset_id = item.crop.asset_id
                crop_sha256 = item.crop.content_sha256
                representation_kind = "figure_crop_only"
        else:
            excluded.append(ExcludedEvidence(item.evidence_id, f"unsupported_modality:{item.modality}"))
            continue

        if text is not None and len(text) > max_text_chars:
            raise EmbeddingInputValidationError(f"evidence {item.evidence_id} exceeds max_text_chars={max_text_chars}")

        caption_ids = tuple(c.evidence_id for c in captions) if policy == "T" else ()
        caption_digests = tuple(_evidence_digest(c) for c in captions) if policy == "T" else ()
        payload = {
            "policy_version": policy_ver,
            "evidence_id": item.evidence_id,
            "modality": item.modality,
            "extraction_status": item.extraction.status,
            "representation_kind": representation_kind,
            "text": text,
            "crop_asset_id": crop_asset_id,
            "crop_content_sha256": crop_sha256,
            "caption_evidence_ids": list(caption_ids),
            "caption_digests": list(caption_digests),
        }
        input_sha256 = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        representation_id = f"{representation_kind}:{input_sha256[:16]}"
        metadata = {
            "policy_version": policy_ver,
            "extraction_status": item.extraction.status,
            "modality": item.modality,
        }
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

    return RepresentationPlan(
        workspace_id=snapshot.workspace_id,
        document_id=snapshot.document_id,
        snapshot_id=snapshot.snapshot_id,
        coverage=IndexCoverage(expected=tuple(expected), excluded=tuple(excluded)),
        items=tuple(planned),
    )
