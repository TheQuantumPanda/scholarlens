"""Normalize local parser structure into Phase 5A canonical evidence."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Protocol

from scholarlens.core.evidence import (CaptionRelationship, EvidenceCollection, ExtractionIssue,
    ExtractionState, FigureEvidence, Ownership, SourceRegion, TableCell, TableEvidence,
    TextEvidence, canonical_evidence_id)
from scholarlens.core.provenance import SourceDocument
from scholarlens.ingestion.config import ExtractionConfig
from scholarlens.ingestion.docling_adapter import ParserConversion, ParserDiagnostic, ParserFailure
from scholarlens.ingestion.pdf import (InvalidSourceRegion, NativePassage, PageCoverage,
    docling_region, native_passages, open_source, render_source_crop)
from scholarlens.storage.assets import StagedAsset
from scholarlens.storage.repository import ExtractionSnapshot


class AssetStager(Protocol):
    def stage_snapshot_asset(self, workspace_id: str, snapshot_id: str, content: bytes, *, role: str, media_type: str, expected_sha256: str | None = None) -> StagedAsset: ...


class IncompatibleExtractionContext(ValueError):
    pass


@dataclass(frozen=True)
class ExtractionResult:
    collection: EvidenceCollection
    staged_assets: tuple[StagedAsset, ...]
    configuration_fingerprint: str
    coverage: tuple[PageCoverage, ...]
    diagnostics: tuple[str, ...]
    conversion_status: str
    parser_diagnostics: tuple[ParserDiagnostic, ...]


def _evidence(model, payload: dict):
    payload["evidence_id"] = canonical_evidence_id(payload["ownership"]["document_id"], payload["pdf_sha256"], payload["extraction_revision"], payload)
    return model.model_validate(payload)


def _base(document: SourceDocument, config: ExtractionConfig, page: int | None, regions: tuple[SourceRegion, ...], status: str, issues=()) -> dict:
    return dict(ownership=Ownership(workspace_id=document.workspace_id, paper_id=document.paper_id, document_id=document.document_id).model_dump(),
        pdf_sha256=document.pdf_sha256, extraction_revision=config.extraction_revision,
        pipeline_version=config.pipeline_identity, schema_version=config.schema_version,
        page_number=page, regions=regions,
        extraction=ExtractionState(status=status, issues=tuple(ExtractionIssue(code=code, message=message) for code, message in issues)))


def _parser_ref(item) -> str:
    return str(getattr(item, "self_ref", ""))


def _caption_ref(ref) -> str:
    return str(ref.get("$ref", "")) if isinstance(ref, dict) else str(getattr(ref, "cref", ref))


def _label(text: str) -> str | None:
    match = re.match(r"\s*((?:Table|Figure)\s+[A-Za-z0-9.-]+)\b", text, re.IGNORECASE)
    return match.group(1) if match else None


def _regions(item, parser_document, pdf, diagnostics: list[str]) -> tuple[tuple[SourceRegion, ...], int | None, bool]:
    valid = []
    invalid = False
    page_number = None
    for prov in getattr(item, "prov", None) or ():
        try:
            current_page = int(prov.page_no)
            if current_page < 1 or current_page > pdf.page_count:
                page_number = None
                raise InvalidSourceRegion("unresolvable source page")
            if page_number is None:
                page_number = current_page
            elif page_number != current_page:
                invalid = True
                diagnostics.append(f"mixed_source_pages:{_parser_ref(item)}")
            parser_page = parser_document.pages.get(current_page)
            size = getattr(parser_page, "size", None)
            region = docling_region(prov.bbox, str(prov.bbox.coord_origin), float(size.height), pdf[current_page - 1])
            valid.append(region)
        except (InvalidSourceRegion, AttributeError, TypeError, ValueError) as exc:
            invalid = True
            diagnostics.append(f"invalid_region:{_parser_ref(item)}:{exc}")
    return tuple(valid), page_number, invalid or not valid


def _cells(item, diagnostics: list[str]) -> tuple[tuple[TableCell, ...], bool]:
    result = []
    bad = False
    for cell in getattr(getattr(item, "data", None), "table_cells", None) or ():
        try:
            parsed = TableCell(row=int(cell.start_row_offset_idx), column=int(cell.start_col_offset_idx),
                text=str(cell.text or ""), is_header=bool(getattr(cell, "column_header", False) or getattr(cell, "row_header", False)),
                row_span=int(getattr(cell, "row_span", 1)), column_span=int(getattr(cell, "col_span", 1)))
            if any(parsed.row < prior.row + prior.row_span and prior.row < parsed.row + parsed.row_span
                   and parsed.column < prior.column + prior.column_span and prior.column < parsed.column + parsed.column_span
                   for prior in result):
                bad = True
                diagnostics.append(f"overlapping_table_cell:{_parser_ref(item)}:{parsed.row}:{parsed.column}")
                continue
            result.append(parsed)
        except (ValueError, TypeError, AttributeError) as exc:
            bad = True
            diagnostics.append(f"invalid_table_cell:{_parser_ref(item)}:{exc}")
    return tuple(result), bad


def normalize(document: SourceDocument, pdf_bytes: bytes, snapshot: ExtractionSnapshot,
              config: ExtractionConfig, parser_result: ParserConversion, stager: AssetStager) -> ExtractionResult:
    config.verify_pdf_runtime()
    if (snapshot.workspace_id, snapshot.document_id, snapshot.pdf_sha256, snapshot.extraction_revision,
        snapshot.pipeline_version, snapshot.schema_version, snapshot.status) != (
        document.workspace_id, document.document_id, document.pdf_sha256, config.extraction_revision,
        config.pipeline_identity, config.schema_version, "pending"):
        raise IncompatibleExtractionContext("pending snapshot does not match source and extraction configuration")
    if not isinstance(parser_result, ParserConversion) or parser_result.source_sha256 != document.pdf_sha256:
        raise IncompatibleExtractionContext("parser result lacks matching source-byte binding")
    if (parser_result.configuration_fingerprint != config.fingerprint
            or parser_result.runtime_fingerprint != config.runtime_fingerprint):
        raise IncompatibleExtractionContext("parser result configuration or runtime identity does not match")
    # Page attribution can be absent for document and assembly errors. This
    # checkpoint rejects all degraded conversions before any evidence staging.
    if parser_result.status != "success":
        raise ParserFailure(parser_result.status, parser_result.diagnostics)
    parser_doc = parser_result.document
    if parser_doc is None:
        raise ParserFailure("missing_document", parser_result.diagnostics)

    pdf = open_source(document, pdf_bytes)
    staged: list[StagedAsset] = []
    diagnostics = [f"parser_error:{error.message}" for error in parser_result.diagnostics]
    try:
        passages, coverage = native_passages(pdf)
        parser_items = [item for item, _ in parser_doc.iterate_items(with_groups=True)]
        seen = {id(item) for item in parser_items}
        for group in (parser_doc.texts, parser_doc.tables, parser_doc.pictures):
            for item in group:
                if id(item) not in seen:
                    parser_items.append(item)
                    seen.add(id(item))
        sections: dict[tuple[int, int], str] = {}
        for item in parser_items:
            if str(getattr(getattr(item, "label", None), "value", "")).lower() != "section_header":
                continue
            heading = str(getattr(item, "text", "") or "")
            regions, page_no, invalid = _regions(item, parser_doc, pdf, diagnostics)
            if invalid or not heading.strip():
                continue
            for passage in passages:
                if (passage.page_number == page_no and heading.strip() == passage.original_text.strip()
                    and any(_overlap(passage.region, region) for region in regions)):
                    sections[(passage.page_number, passage.reading_order)] = heading
        records = []
        native_by_page: dict[int, list[tuple[NativePassage, TextEvidence]]] = {}
        for passage in passages:
            payload = _base(document, config, passage.page_number, (passage.region,), "complete")
            payload.update(modality="text", original_text=passage.original_text, normalized_text=None,
                section=sections.get((passage.page_number, passage.reading_order)),
                reading_order=passage.reading_order, extraction_origin="pymupdf_native")
            evidence = _evidence(TextEvidence, payload)
            records.append(evidence)
            native_by_page.setdefault(passage.page_number, []).append((passage, evidence))
        ref_to_id: dict[str, str] = {}
        visuals = []
        table_ids = {id(item) for item in parser_doc.tables}
        picture_ids = {id(item) for item in parser_doc.pictures}
        for order, item in enumerate(parser_items):
            label = str(getattr(getattr(item, "label", None), "value", getattr(item, "label", ""))).lower()
            regions, page_no, region_bad = _regions(item, parser_doc, pdf, diagnostics)
            ref = _parser_ref(item)
            if id(item) in table_ids or label == "table":
                kind = "table"
            elif id(item) in picture_ids or label in ("picture", "figure"):
                kind = "figure"
            else:
                kind = "text"
            if kind == "text":
                parser_text = str(getattr(item, "text", "") or "")
                if not parser_text.strip():
                    continue
                candidates = native_by_page.get(page_no, [])
                match = next(((passage, evidence) for passage, evidence in candidates
                    if parser_text.strip() in passage.original_text and regions
                    and any(_overlap(passage.region, region) for region in regions)), None)
                if match:
                    ref_to_id[ref] = match[1].evidence_id
                elif config.ocr_enabled and page_no and not candidates:
                    payload = _base(document, config, page_no, regions, "partial", (("ocr_transcription", "OCR text is not native PDF text"),))
                    payload.update(modality="text", original_text=parser_text, normalized_text=None,
                        section=None, reading_order=order, extraction_origin="docling_rapidocr_transcription")
                    evidence = _evidence(TextEvidence, payload)
                    records.append(evidence)
                    ref_to_id[ref] = evidence.evidence_id
                else:
                    diagnostics.append(f"unmatched_parser_text:{ref}")
                continue
            crop = None
            crop_error = False
            if regions:
                try:
                    image = render_source_crop(pdf[regions[0].geometry.page_number - 1], regions[0], config.render_dpi)
                except Exception as exc:
                    crop_error = True
                    diagnostics.append(f"crop_failure:{ref}:{type(exc).__name__}:{exc}")
                else:
                    asset = stager.stage_snapshot_asset(document.workspace_id, snapshot.snapshot_id, image,
                        role="visual_crop", media_type="image/png", expected_sha256=hashlib.sha256(image).hexdigest())
                    staged.append(asset)
                    crop = asset.reference
            issues = []
            if region_bad:
                issues.append(("invalid_or_missing_region", "Parser source region is missing or invalid"))
            if crop_error:
                issues.append(("crop_failure", "Original source crop could not be staged"))
            status = "partial" if issues else "complete"
            if kind == "table":
                cells, cells_bad = _cells(item, diagnostics)
                if cells_bad:
                    issues.append(("invalid_table_cells", "Some parser table cells are invalid"))
                    status = "partial"
                structure = "incomplete" if cells and cells_bad else "complete" if cells else "missing"
                payload = _base(document, config, page_no, regions, status, issues)
                payload.update(modality="table", crop=crop, cells=cells, structure_state=structure,
                    caption_label=_label(str(getattr(item, "caption_text", "") or "")))
                evidence = _evidence(TableEvidence, payload)
            else:
                payload = _base(document, config, page_no, regions, status, issues)
                payload.update(modality="figure", crop=crop, category=label or None,
                    caption_label=_label(str(getattr(item, "caption_text", "") or "")))
                evidence = _evidence(FigureEvidence, payload)
            records.append(evidence)
            ref_to_id[ref] = evidence.evidence_id
            visuals.append((item, evidence))
        relationships = []
        by_id = {record.evidence_id: record for record in records}
        for item, visual in visuals:
            for raw_ref in getattr(item, "captions", None) or ():
                ref = _caption_ref(raw_ref)
                source_id = ref_to_id.get(ref)
                if source_id:
                    relationships.append(CaptionRelationship(source_evidence_id=source_id,
                        target_evidence_id=visual.evidence_id, origin="parser", validation="unresolved",
                        application_confirmed=False, caption_label=_label(by_id[source_id].original_text)))
                else:
                    diagnostics.append(f"unresolved_caption_ref:{_parser_ref(item)}:{ref}")
        raw = json.dumps({
            "source_sha256": parser_result.source_sha256,
            "configuration_fingerprint": parser_result.configuration_fingerprint,
            "runtime_fingerprint": parser_result.runtime_fingerprint,
            "status": parser_result.status,
            "diagnostics": [asdict(error) for error in parser_result.diagnostics],
            "document": parser_doc.export_to_dict(),
        }, ensure_ascii=False, sort_keys=True, default=str).encode()
        staged.append(stager.stage_snapshot_asset(document.workspace_id, snapshot.snapshot_id, raw,
            role="parser_artifact", media_type="application/json", expected_sha256=hashlib.sha256(raw).hexdigest()))
        collection = EvidenceCollection(evidence=tuple(records), relationships=tuple(relationships))
        collection = EvidenceCollection.model_validate_json(collection.model_dump_json())
        return ExtractionResult(collection, tuple(staged), config.fingerprint, coverage, tuple(diagnostics),
                                parser_result.status, parser_result.diagnostics)
    finally:
        pdf.close()


def _overlap(first: SourceRegion, second: SourceRegion) -> bool:
    a, b = first.bbox, second.bbox
    return bool(a and b and max(a.x0, b.x0) < min(a.x1, b.x1) and max(a.y0, b.y0) < min(a.y1, b.y1))
