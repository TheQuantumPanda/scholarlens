import hashlib
import json

import pytest
from pydantic import ValidationError

from scholarlens.core.evidence import (
    AssetReference,
    BoundingBox,
    CaptionRelationship,
    EvidenceCollection,
    ExtractionState,
    FigureEvidence,
    LegacyProvenance,
    Ownership,
    PageGeometry,
    SourceRegion,
    TableCell,
    TableEvidence,
    TextEvidence,
    canonical_evidence_id,
)
from scholarlens.core.evidence_compat import legacy_text_evidence
from scholarlens.core.models import RetrievalResult
from scholarlens.core.provenance import SourceDocument

PDF = hashlib.sha256(b"pdf").hexdigest()


def record_id(payload, *, document="d", pdf=PDF, revision="r1"):
    return canonical_evidence_id(document, pdf, revision, payload)


def text_record(*, text="source", revision="r1", workspace="w", paper="p", document="d", pdf=PDF, page=1, status="complete", origin="pymupdf", legacy=None, regions=()):
    data = dict(
        modality="text", ownership=Ownership(workspace_id=workspace, paper_id=paper, document_id=document),
        pdf_sha256=pdf, extraction_revision=revision, pipeline_version="pipe", page_number=page,
        regions=regions, extraction=ExtractionState(status=status), original_text=text, extraction_origin=origin,
    )
    if legacy is not None:
        data["legacy_provenance"] = legacy
    return TextEvidence(evidence_id=record_id(data, document=document, pdf=pdf, revision=revision), **data)


def valid_region(page=1):
    return SourceRegion(
        geometry=PageGeometry(page_number=page, width_points=100, height_points=200),
        bbox=BoundingBox(x0=1, y0=2, x1=20, y1=30),
    )


def table_record(*, workspace="w", paper="p", document="d", pdf=PDF, revision="r1", page=1, region=None, cells=None, structure="complete", status="complete", label="Table 2", crop=None):
    data = dict(
        modality="table", ownership=Ownership(workspace_id=workspace, paper_id=paper, document_id=document),
        pdf_sha256=pdf, extraction_revision=revision, pipeline_version="pipe", page_number=page,
        regions=(valid_region(page),) if region is None else tuple(region) if isinstance(region, (tuple, list)) else (region,), extraction=ExtractionState(status=status),
        crop=crop, cells=tuple(cells if cells is not None else [TableCell(row=0, column=0, text="value")]),
        structure_state=structure, caption_label=label,
    )
    return TableEvidence(evidence_id=record_id(data, document=document, pdf=pdf, revision=revision), **data)


def figure_record(*, workspace="w", paper="p", document="d", pdf=PDF, revision="r1", page=1, region=None, label="Figure 4", crop=None, status="complete"):
    data = dict(
        modality="figure", ownership=Ownership(workspace_id=workspace, paper_id=paper, document_id=document),
        pdf_sha256=pdf, extraction_revision=revision, pipeline_version="pipe", page_number=page,
        regions=(valid_region(page) if region is None else region,), extraction=ExtractionState(status=status),
        crop=crop, category=None, caption_label=label,
    )
    return FigureEvidence(evidence_id=record_id(data, document=document, pdf=pdf, revision=revision), **data)


def accepted_caption(source, target, *, label=None):
    return CaptionRelationship(
        source_evidence_id=source.evidence_id, target_evidence_id=target.evidence_id,
        origin="parser", validation="accepted", application_confirmed=True, caption_label=label,
    )


def test_identity_uses_canonical_validated_representation_and_round_trips():
    raw = {
        "modality": "text", "ownership": {"document_id": "d", "paper_id": "p", "workspace_id": "w"},
        "pdf_sha256": PDF, "extraction_revision": "r1", "pipeline_version": "pipe", "page_number": 1,
        "extraction": {"status": "complete"}, "original_text": " exact source ", "extraction_origin": "pymupdf",
    }
    explicit = {**raw, "normalized_text": None, "section": None, "reading_order": None, "regions": [], "schema_version": "1"}
    eid = record_id(raw)
    assert eid == record_id(explicit)
    assert eid == record_id({key: raw[key] for key in reversed(tuple(raw))})
    record = TextEvidence(evidence_id=eid, **raw)
    assert TextEvidence.model_validate_json(record.model_dump_json()) == record
    assert eid == record_id({**raw, "ownership": Ownership(workspace_id="w", paper_id="p", document_id="d")})


def test_identity_normalizes_numeric_geometry_without_losing_source_values():
    base = {
        "modality": "figure", "ownership": {"workspace_id": "w", "paper_id": "p", "document_id": "d"},
        "pdf_sha256": PDF, "extraction_revision": "r1", "pipeline_version": "pipe", "page_number": 1,
        "regions": [{"geometry": {"page_number": 1, "width_points": 100, "height_points": 200}, "bbox": {"x0": 1, "y0": 2, "x1": 20, "y1": 30}}],
        "extraction": {"status": "complete"}, "crop": None, "category": None, "caption_label": "Figure 4",
    }
    floats = {**base, "regions": [{"geometry": {"page_number": 1, "width_points": 100.0, "height_points": 200.0}, "bbox": {"x0": 1.0, "y0": 2.0, "x1": 20.0, "y1": 30.0}}]}
    assert record_id(base) == record_id(floats)
    validated = FigureEvidence.model_validate_json(json.dumps({"evidence_id": record_id(base), **base}))
    assert validated.regions[0].bbox.x0 == 1.0
    assert validated.regions[0].bbox.x1 == 20.0


def test_identity_changes_for_content_ownership_document_pdf_and_revision():
    base = text_record()
    assert base.evidence_id != text_record(text="changed").evidence_id
    assert base.evidence_id != text_record(workspace="elsewhere").evidence_id
    assert base.evidence_id != text_record(paper="other-paper").evidence_id
    assert base.evidence_id != text_record(document="other-doc").evidence_id
    assert base.evidence_id != text_record(pdf=hashlib.sha256(b"other pdf").hexdigest()).evidence_id
    assert base.evidence_id != text_record(revision="r2").evidence_id


def test_text_completeness_requires_page_and_verbatim_content_but_not_bbox():
    assert text_record().regions == ()
    for text, page in (("source", None), ("", 1), ("   ", 1)):
        payload = dict(
            modality="text", ownership=Ownership(workspace_id="w", paper_id="p", document_id="d"),
            pdf_sha256=PDF, extraction_revision="r1", pipeline_version="pipe", page_number=page,
            regions=(), extraction=ExtractionState(status="complete"), original_text=text, extraction_origin="pymupdf",
        )
        with pytest.raises(ValidationError, match="known page and nonempty original content"):
            TextEvidence(evidence_id=record_id(payload), **payload)
    with pytest.raises(ValidationError, match="cannot claim extracted content"):
        text_record(text="unverified success", status="failed")


def test_text_primary_page_must_match_at_least_one_known_region_page():
    later_page_only = (valid_region(page=2),)
    with pytest.raises(ValidationError, match="primary text page must match"):
        text_record(page=1, regions=later_page_only)
    multipage = text_record(page=1, regions=(valid_region(page=1), valid_region(page=2)))
    assert multipage.page_number == 1 and {r.geometry.page_number for r in multipage.regions} == {1, 2}
    assert text_record(page=1, regions=()).regions == ()
    partial_provenance = text_record(page=1, regions=(valid_region(page=2),), status="partial")
    assert partial_provenance.extraction.status == "partial"


def test_legacy_origin_and_provenance_are_model_level_invariants():
    provenance = LegacyProvenance(chunk_id="chunk-1", source_filename="source.pdf", page_number=2)
    with pytest.raises(ValidationError, match="must remain partial"):
        text_record(page=2, origin="legacy_retrieved_passage", legacy=provenance, status="complete")
    with pytest.raises(ValidationError, match="supplied together"):
        text_record(status="partial", origin="legacy_retrieved_passage", legacy=None)
    with pytest.raises(ValidationError, match="supplied together"):
        text_record(status="partial", origin="pymupdf", legacy=provenance)
    accepted_legacy = text_record(text="retrieved", page=2, origin="legacy_retrieved_passage", legacy=provenance, status="partial")
    assert accepted_legacy.legacy_provenance == provenance


def test_region_states_rotation_and_phase4b_coordinates_are_strict():
    assert valid_region().geometry.coordinate_convention == "pdf_points_top_left_unrotated_crop_local"
    assert SourceRegion(geometry_state="missing")
    assert SourceRegion(geometry_state="invalid", geometry=PageGeometry(page_number=1, width_points=100, height_points=100), bbox=BoundingBox(x0=1, y0=1, x1=200, y1=200))
    with pytest.raises(ValidationError, match="missing region cannot carry"):
        SourceRegion(geometry_state="missing", geometry=PageGeometry(page_number=1, width_points=10, height_points=10))
    with pytest.raises(ValidationError):
        PageGeometry(page_number=1, width_points=10, height_points=10, rotation_degrees=45)
    with pytest.raises(ValidationError):
        BoundingBox(x0=2, y0=0, x1=1, y1=2)


def test_complete_table_requires_page_valid_region_and_original_representation():
    crop = AssetReference(asset_id="assets/table.png", content_sha256=PDF, media_type="image/png")
    assert table_record(cells=[], structure="missing", crop=crop)
    assert table_record(cells=[TableCell(row=0, column=0, text="partial")], structure="incomplete", status="partial")
    for page, region in (
        (None, valid_region()),
        (1, SourceRegion(geometry_state="invalid", geometry=PageGeometry(page_number=1, width_points=100, height_points=100), bbox=BoundingBox(x0=1, y0=1, x1=200, y1=200))),
        (1, SourceRegion(geometry_state="missing")),
        (1, valid_region(page=2)),
    ):
        payload = dict(
            modality="table", ownership=Ownership(workspace_id="w", paper_id="p", document_id="d"), pdf_sha256=PDF,
            extraction_revision="r1", pipeline_version="pipe", page_number=page, regions=(region,),
            extraction=ExtractionState(status="complete"), crop=crop, cells=(), structure_state="missing", caption_label="Table 2",
        )
        with pytest.raises(ValidationError, match="known page and valid in-bounds source region"):
            TableEvidence(evidence_id=record_id(payload), **payload)
    failed = table_record(cells=[], structure="missing", status="failed", crop=None)
    assert failed.extraction.status == "failed"


def test_complete_figure_requires_page_and_valid_source_region():
    assert figure_record(crop=None)
    invalid_regions = (
        SourceRegion(geometry_state="invalid", geometry=PageGeometry(page_number=1, width_points=10, height_points=10), bbox=BoundingBox(x0=1, y0=1, x1=20, y1=20)),
        SourceRegion(geometry_state="missing"),
        valid_region(page=2),
    )
    for region in invalid_regions:
        payload = dict(
            modality="figure", ownership=Ownership(workspace_id="w", paper_id="p", document_id="d"), pdf_sha256=PDF,
            extraction_revision="r1", pipeline_version="pipe", page_number=1, regions=(region,),
            extraction=ExtractionState(status="complete"), crop=None, category=None, caption_label="Figure 4",
        )
        with pytest.raises(ValidationError, match="known page and valid in-bounds source region"):
            FigureEvidence(evidence_id=record_id(payload), **payload)


@pytest.mark.parametrize("cells", [
    [TableCell(row=0, column=0, text="first"), TableCell(row=0, column=0, text="duplicate")],
    [TableCell(row=0, column=0, column_span=2, text="wide"), TableCell(row=0, column=1, text="overlap")],
])
def test_table_cells_reject_duplicate_and_span_overlap_but_keep_incomplete_data(cells):
    payload = dict(
        modality="table", ownership=Ownership(workspace_id="w", paper_id="p", document_id="d"), pdf_sha256=PDF,
        extraction_revision="r1", pipeline_version="pipe", page_number=1, regions=(valid_region(),),
        extraction=ExtractionState(status="partial"), crop=None, cells=tuple(cells), structure_state="incomplete", caption_label="Table 2",
    )
    with pytest.raises(ValidationError, match="must not duplicate or overlap"):
        TableEvidence(evidence_id=record_id(payload), **payload)
    incomplete = table_record(cells=[TableCell(row=0, column=0, text="observed")], structure="incomplete", status="partial")
    assert incomplete.cells[0].text == "observed"


def test_legacy_bridge_preserves_all_available_provenance_without_claiming_pdf_extraction():
    source_document = SourceDocument.from_pdf(workspace_id="w", paper_id="app-paper", document_id="d", source_filename="source.pdf", pdf_bytes=b"pdf")

    def result(page, chunk, passage=" exact retrieved passage ", paper="app-paper", filename="source.pdf"):
        return RetrievalResult(1, paper, filename, page, chunk, passage, 0.2)

    one = legacy_text_evidence(result(2, "chunk-a"), source_document=source_document)
    same_page_other_chunk = legacy_text_evidence(result(2, "chunk-b"), source_document=source_document)
    other_page = legacy_text_evidence(result(3, "chunk-a"), source_document=source_document)
    assert one.original_text == " exact retrieved passage "
    assert one.extraction_origin == "legacy_retrieved_passage"
    assert one.ownership == Ownership(workspace_id="w", paper_id="app-paper", document_id="d")
    assert one.page_number == one.legacy_provenance.page_number == 2
    assert one.legacy_provenance == LegacyProvenance(chunk_id="chunk-a", source_filename="source.pdf", page_number=2)
    assert one.section is None and one.regions == () and one.extraction.status == "partial"
    assert len({one.evidence_id, same_page_other_chunk.evidence_id, other_page.evidence_id}) == 3
    with pytest.raises(ValueError, match="authoritative paper identity"):
        legacy_text_evidence(result(2, "chunk-a", paper="wrong-paper"), source_document=source_document)
    with pytest.raises(ValueError, match="authoritative source document"):
        legacy_text_evidence(result(2, "chunk-a", filename="other.pdf"), source_document=source_document)


def test_caption_acceptance_requires_application_confirmation_and_compatible_labels():
    source = text_record(text="Figure 4: results")
    figure = figure_record(label="Figure 4")
    accepted = accepted_caption(source, figure, label="Figure 4")
    assert EvidenceCollection(evidence=(source, figure), relationships=(accepted,))
    with pytest.raises(ValidationError, match="application confirmation"):
        EvidenceCollection(evidence=(source, figure), relationships=(CaptionRelationship(source_evidence_id=source.evidence_id, target_evidence_id=figure.evidence_id, origin="parser", validation="accepted", caption_label="Figure 4"),))
    table = table_record(label="Table 2")
    contradictory = accepted_caption(source, table, label="Figure 4")
    with pytest.raises(ValidationError, match="incompatible"):
        EvidenceCollection(evidence=(source, table), relationships=(contradictory,))
    missing_target_label = table_record(label=None)
    known_incompatible = accepted_caption(source, missing_target_label)
    with pytest.raises(ValidationError, match="incompatible"):
        EvidenceCollection(evidence=(source, missing_target_label), relationships=(known_incompatible,))
    contradictory_label = figure_record(label="Figure 5")
    with pytest.raises(ValidationError, match="contradict"):
        EvidenceCollection(evidence=(source, contradictory_label), relationships=(accepted_caption(source, contradictory_label, label="Figure 4"),))
    unresolved = CaptionRelationship(source_evidence_id=source.evidence_id, target_evidence_id=table.evidence_id, origin="provider_suggestion", caption_label="Figure 4")
    assert EvidenceCollection(evidence=(source, table), relationships=(unresolved,))
    rejected = CaptionRelationship(source_evidence_id=source.evidence_id, target_evidence_id=table.evidence_id, origin="parser", validation="rejected", caption_label="Figure 4")
    assert EvidenceCollection(evidence=(source, table), relationships=(rejected,))
    failed_source = text_record(text="", status="failed")
    with pytest.raises(ValidationError, match="usable nonfailed evidence"):
        EvidenceCollection(evidence=(failed_source, figure), relationships=(accepted_caption(failed_source, figure, label="Figure 4"),))
    failed_target = figure_record(status="failed")
    with pytest.raises(ValidationError, match="usable nonfailed evidence"):
        EvidenceCollection(evidence=(source, failed_target), relationships=(accepted_caption(source, failed_target, label="Figure 4"),))


def test_accepted_caption_requires_usable_partial_visual_target():
    source = text_record(text="Figure 4: results")
    table_source = text_record(text="Table 2: results")
    no_region = SourceRegion(geometry_state="missing")
    unusable_table = table_record(status="partial", cells=[], structure="missing", region=no_region, label="Table 2")
    with pytest.raises(ValidationError, match="usable visual target evidence"):
        EvidenceCollection(evidence=(table_source, unusable_table), relationships=(accepted_caption(table_source, unusable_table, label="Table 2"),))
    usable_partial_cells = table_record(status="partial", cells=[TableCell(row=0, column=0, text="observed")], structure="incomplete", region=no_region)
    assert EvidenceCollection(evidence=(table_source, usable_partial_cells), relationships=(accepted_caption(table_source, usable_partial_cells, label="Table 2"),))
    crop = AssetReference(asset_id="assets/figure.png", content_sha256=PDF, media_type="image/png")
    usable_partial_crop = figure_record(status="partial", crop=crop, region=no_region)
    assert EvidenceCollection(evidence=(source, usable_partial_crop), relationships=(accepted_caption(source, usable_partial_crop, label="Figure 4"),))
    valid_region_only = figure_record(status="partial", crop=None, region=valid_region())
    assert EvidenceCollection(evidence=(source, valid_region_only), relationships=(accepted_caption(source, valid_region_only, label="Figure 4"),))


@pytest.mark.parametrize("change", ["workspace", "paper", "document", "pdf", "revision"])
def test_caption_relationship_rejects_each_incompatible_provenance_axis(change):
    source = text_record(text="Figure 4: results")
    overrides = {"workspace": {"workspace": "other"}, "paper": {"paper": "other"}, "document": {"document": "other"}, "pdf": {"pdf": hashlib.sha256(b"other").hexdigest()}, "revision": {"revision": "r2"}}[change]
    target = figure_record(**overrides)
    rel = accepted_caption(source, target, label="Figure 4")
    with pytest.raises(ValidationError, match="cross-document/workspace|same PDF and extraction snapshot"):
        EvidenceCollection(evidence=(source, target), relationships=(rel,))


def test_caption_collection_rejects_conflicting_current_states_for_same_pair():
    source = text_record(text="Figure 4: results")
    figure = figure_record(label="Figure 4")
    accepted = accepted_caption(source, figure, label="Figure 4")
    rejected = CaptionRelationship(source_evidence_id=source.evidence_id, target_evidence_id=figure.evidence_id, origin="human", validation="rejected", caption_label="Figure 4")
    with pytest.raises(ValidationError, match="contradictory current relationship states"):
        EvidenceCollection(evidence=(source, figure), relationships=(accepted, rejected))


def test_source_document_hash_is_computed_from_pdf_bytes():
    source = SourceDocument.from_pdf(workspace_id="w", paper_id="p", document_id="d", source_filename="paper.pdf", pdf_bytes=b"pdf")
    assert source.pdf_sha256 == PDF
