import pytest
from pathlib import Path

from scholarlens.core.evidence import (CaptionRelationship, EvidenceCollection, ExtractionState, FigureEvidence,
    TableCell, TableEvidence, TextEvidence, canonical_evidence_id)
from scholarlens.core.research_evidence import (AssemblyRequirements, EvidenceCandidate, ResearchScope,
    CapacityLimits, PreparedEvidenceManifest, ResolvedSource, ResolvedSources, assemble_representations,
    compute_manifest_identity, prepare_manifest, resolve_candidates, validate_prepared_manifest)
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.database import SQLiteDatabase
from scholarlens.storage.repository import LocalRepository, NotFoundError


def _source(tmp_path):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "state.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    docs = []
    snapshots = []
    evidence = []
    for paper, text in (("p1", "source one"), ("p2", "source two")):
        pdf = b"%PDF-1.4\n" + paper.encode()
        document = repo.register_pdf("w", paper_id=paper, source_filename=f"{paper}.pdf", pdf_bytes=pdf)
        docs.append(document)
        for rev in ("r1", "r2"):
            snapshot = repo.create_snapshot("w", document.document_id, pdf_sha256=document.pdf_sha256,
                extraction_revision=rev, pipeline_version="pipe", schema_version="schema")
            data = dict(modality="text", ownership=dict(workspace_id="w", paper_id=paper,
                document_id=document.document_id), pdf_sha256=document.pdf_sha256, extraction_revision=rev,
                pipeline_version="pipe", schema_version="schema", page_number=None, regions=(),
                extraction=ExtractionState(status="partial"), original_text=text + rev,
                extraction_origin="synthetic")
            item = TextEvidence(evidence_id=canonical_evidence_id(document.document_id, document.pdf_sha256, rev, data), **data)
            repo.publish_snapshot("w", snapshot.snapshot_id, EvidenceCollection(evidence=(item,)))
            snapshots.append(snapshot)
            evidence.append(item)
    def candidate(index):
        doc, snap, item = docs[index // 2], snapshots[index], evidence[index]
        return EvidenceCandidate(paper_id=doc.paper_id, document_id=doc.document_id, snapshot_id=snap.snapshot_id,
            evidence_id=item.evidence_id, pdf_sha256=doc.pdf_sha256, extraction_revision=snap.extraction_revision,
            pipeline_version=snap.pipeline_version, schema_version=snap.schema_version)
    return repo, docs, snapshots, evidence, candidate


def test_resolves_explicit_candidates_across_papers_and_snapshots(tmp_path):
    repo, _, _, evidence, candidate = _source(tmp_path)
    result = resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
                                (candidate(0), candidate(1), candidate(2)))
    assert [source.evidence.evidence_id for source in result.sources] == [e.evidence_id for e in evidence[:3]]
    assert len({source.evidence.evidence_id for source in result.sources}) == 3


def test_exact_completed_snapshot_lookup_does_not_follow_latest_or_load_pending(tmp_path):
    repo, docs, snapshots, evidence, _ = _source(tmp_path)
    exact = repo.completed_snapshot("w", snapshots[0].snapshot_id)
    assert exact.snapshot.snapshot_id == snapshots[0].snapshot_id
    assert exact.collection.evidence[0].evidence_id == evidence[0].evidence_id
    pending = repo.create_snapshot("w", docs[0].document_id, pdf_sha256=docs[0].pdf_sha256,
        extraction_revision="pending", pipeline_version="pipe", schema_version="schema")
    with pytest.raises(NotFoundError):
        repo.completed_snapshot("w", pending.snapshot_id)


def test_rejects_out_of_scope_paper_and_foreign_workspace(tmp_path):
    repo, _, _, _, candidate = _source(tmp_path)
    with pytest.raises(ValueError, match="outside selected"):
        resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p1",)), (candidate(2),))
    with pytest.raises(Exception):
        resolve_candidates(repo, ResearchScope(workspace_id="elsewhere", paper_ids=("p1",)), (candidate(0),))


@pytest.mark.parametrize("field,value", [("pdf_sha256", "0" * 64), ("pipeline_version", "tampered"),
                                         ("schema_version", "tampered"), ("document_id", "foreign-doc")])
def test_rejects_tampered_source_identities(tmp_path, field, value):
    repo, _, _, _, candidate = _source(tmp_path)
    original = candidate(0).model_dump()
    original[field] = value
    with pytest.raises(ValueError, match="identity"):
        resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p1",)), (EvidenceCandidate(**original),))


def test_rejects_snapshot_and_extraction_mismatch(tmp_path):
    repo, _, snapshots, _, candidate = _source(tmp_path)
    original = candidate(0).model_dump()
    original["snapshot_id"] = snapshots[1].snapshot_id
    with pytest.raises(ValueError, match="identity"):
        resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p1",)), (EvidenceCandidate(**original),))
    original = candidate(0).model_dump()
    original["extraction_revision"] = "r2"
    with pytest.raises(ValueError, match="identity"):
        resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p1",)), (EvidenceCandidate(**original),))


def test_crop_must_belong_to_selected_snapshot(tmp_path):
    repo, docs, snapshots, _, _ = _source(tmp_path)
    snapshot, doc = snapshots[0], docs[0]
    crop_bytes = b"synthetic-png-bytes"
    visual_snapshot = repo.create_snapshot("w", doc.document_id, pdf_sha256=doc.pdf_sha256,
        extraction_revision="visual-r", pipeline_version="pipe", schema_version="schema")
    staged = repo.stage_snapshot_asset("w", visual_snapshot.snapshot_id, crop_bytes, role="visual_crop", media_type="image/png")
    values = dict(modality="figure", ownership=dict(workspace_id="w", paper_id="p1", document_id=doc.document_id),
        pdf_sha256=doc.pdf_sha256, extraction_revision="visual-r", pipeline_version="pipe", schema_version="schema",
        page_number=None, regions=(), extraction=ExtractionState(status="partial"), crop=staged.reference, category="chart")
    item = FigureEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "visual-r", values), **values)
    repo.publish_snapshot("w", visual_snapshot.snapshot_id, EvidenceCollection(evidence=(item,)), staged_assets=(staged,))
    candidate = EvidenceCandidate(paper_id="p1", document_id=doc.document_id, snapshot_id=visual_snapshot.snapshot_id,
        evidence_id=item.evidence_id, pdf_sha256=doc.pdf_sha256, extraction_revision="visual-r",
        pipeline_version="pipe", schema_version="schema")
    # Corrupt the persisted ownership link while retaining the registered asset row.
    with repo.database.transaction() as connection:
        connection.execute("UPDATE assets SET owner_snapshot_id=? WHERE workspace_id='w' AND asset_id=?",
                           (snapshot.snapshot_id, staged.asset_id))
    with pytest.raises(Exception):
        resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p1",)), (candidate,))


def _image_fixture(media_type):
    png = (Path(__file__).parent / "fixtures" / "phase4a1" / "chart.png").read_bytes()
    if media_type == "image/png":
        return png
    import pymupdf
    return pymupdf.Pixmap(png).tobytes("jpeg")


def _assembly_fixture(tmp_path, *, with_crop=True, failed_text=False, caption_validation="accepted",
                      text_content="OCR exact text\n", cell_text="42", image_media_type="image/png",
                      shared_caption=False):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "assembly.sqlite"), AssetStore(tmp_path / "assembly-assets"))
    repo.initialize()
    repo.create_workspace("w")
    pdf = b"%PDF-1.4\nassembly"
    doc = repo.register_pdf("w", paper_id="p", source_filename="p.pdf", pdf_bytes=pdf)
    snap = repo.create_snapshot("w", doc.document_id, pdf_sha256=doc.pdf_sha256,
        extraction_revision="r", pipeline_version="pipe", schema_version="schema")
    image_bytes = _image_fixture(image_media_type)
    staged = repo.stage_snapshot_asset("w", snap.snapshot_id, image_bytes, role="visual_crop", media_type=image_media_type) if with_crop else None
    ownership = dict(workspace_id="w", paper_id="p", document_id=doc.document_id)
    common = dict(ownership=ownership, pdf_sha256=doc.pdf_sha256, extraction_revision="r",
        pipeline_version="pipe", schema_version="schema", page_number=None, regions=())
    status = "failed" if failed_text else "partial"
    text_data = dict(modality="text", **common, extraction=ExtractionState(status=status),
        original_text="" if failed_text else text_content, extraction_origin="ocr")
    text = TextEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "r", text_data), **text_data)
    cell = TableCell(row=2, column=3, text=cell_text, is_header=False, row_span=2, column_span=1)
    table_data = dict(modality="table", **common, extraction=ExtractionState(status="partial"),
        crop=staged.reference if staged else None, cells=(cell,), structure_state="incomplete", caption_label="Table 1")
    table = TableEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "r", table_data), **table_data)
    figure_data = dict(modality="figure", **common, extraction=ExtractionState(status="partial"),
        crop=staged.reference if staged else None, category="chart", caption_label="Figure 1")
    figure = FigureEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "r", figure_data), **figure_data)
    rels = (CaptionRelationship(source_evidence_id=text.evidence_id, target_evidence_id=figure.evidence_id,
        origin="human", validation=caption_validation, application_confirmed=caption_validation == "accepted",
        caption_label="Figure 1"),) if with_crop and not failed_text and text_content.strip() else ()
    if shared_caption and rels:
        rels += (CaptionRelationship(source_evidence_id=text.evidence_id, target_evidence_id=table.evidence_id,
            origin="human", validation=caption_validation, application_confirmed=caption_validation == "accepted",
            caption_label="Table 1"),)
    items = (text, table, figure)
    repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=items, relationships=rels),
        staged_assets=(staged,) if staged else ())
    candidates = tuple(EvidenceCandidate(paper_id="p", document_id=doc.document_id, snapshot_id=snap.snapshot_id,
        evidence_id=item.evidence_id, pdf_sha256=doc.pdf_sha256, extraction_revision="r",
        pipeline_version="pipe", schema_version="schema") for item in items)
    return repo, snap, items, candidates


def test_assembles_exact_ocr_text_tables_figures_and_accepted_caption(tmp_path):
    repo, _, items, candidates = _assembly_fixture(tmp_path)
    resolved = resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p",)), candidates)
    result = assemble_representations(repo, resolved, AssemblyRequirements(table_mode="both"))
    by_id = {item.evidence_id: item for item in result.evidence}
    text = by_id[items[0].evidence_id]
    assert text.representations[0].text == "OCR exact text\n"
    assert text.evidence.extraction_origin == "ocr"
    table = by_id[items[1].evidence_id]
    assert len(table.representations) == 2
    cell_rep = next(rep for rep in table.representations if rep.modality == "table_cells")
    assert (cell_rep.table_cells[0].row, cell_rep.table_cells[0].column, cell_rep.table_cells[0].row_span) == (2, 3, 2)
    assert "parser_cells_unverified" in cell_rep.limitations
    assert "partial_extraction" in cell_rep.limitations
    figure = by_id[items[2].evidence_id]
    assert figure.representations[0].asset_id == items[2].crop.asset_id
    assert figure.representations[0].media_type == "image/png"
    assert figure.representations[0].asset_bytes == (Path(__file__).parent / "fixtures" / "phase4a1" / "chart.png").read_bytes()
    caption = by_id[next(src.accepted_captions[0].evidence_id for src in resolved.sources if src.evidence.evidence_id == items[2].evidence_id)]
    assert caption.evidence_id == items[0].evidence_id
    assert caption.alias == text.alias


def test_reports_missing_required_representations_without_caption_substitution(tmp_path):
    repo, _, items, candidates = _assembly_fixture(tmp_path, with_crop=False)
    resolved = resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p",)), candidates)
    result = assemble_representations(repo, resolved, AssemblyRequirements(table_mode="both"))
    table = next(item for item in result.evidence if item.evidence_id == items[1].evidence_id)
    figure = next(item for item in result.evidence if item.evidence_id == items[2].evidence_id)
    assert "unavailable_required_representation:table_crop" in table.exclusions
    assert "unavailable_required_representation:figure_crop" in figure.exclusions
    assert not figure.representations
    assert any(items[2].evidence_id in exclusion for exclusion in result.exclusions)


def test_failed_extraction_is_explicitly_excluded(tmp_path):
    repo, _, items, candidates = _assembly_fixture(tmp_path, failed_text=True)
    resolved = resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p",)), candidates)
    result = assemble_representations(repo, resolved)
    failed = next(item for item in result.evidence if item.evidence_id == items[0].evidence_id)
    assert failed.exclusions == ("failed_extraction",)
    assert not failed.representations


@pytest.mark.parametrize("state", ["unresolved", "rejected"])
def test_unaccepted_caption_relationship_is_not_assembled_as_context(tmp_path, state):
    repo, snap, items, candidates = _assembly_fixture(tmp_path, caption_validation=state)
    figure = items[2]
    candidate = next(item for item in candidates if item.evidence_id == figure.evidence_id)
    resolved = resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p",)), (candidate,))
    assert resolved.sources[0].accepted_captions == ()
    result = assemble_representations(repo, resolved, AssemblyRequirements(table_mode="crop"))
    assert [entry.evidence_id for entry in result.evidence] == [figure.evidence_id]


@pytest.mark.parametrize("damage", ["missing", "tampered"])
def test_missing_or_tampered_visual_asset_fails_resolution(tmp_path, damage):
    repo, _, items, candidates = _assembly_fixture(tmp_path)
    figure = items[2]
    path = repo.resolve_snapshot_asset("w", candidates[2].snapshot_id, figure.crop)
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"changed-image")
    with pytest.raises(Exception):
        resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p",)), (candidates[2],))


def test_forged_resolved_canonical_evidence_is_rejected_before_assembly(tmp_path):
    repo, _, items, candidates = _assembly_fixture(tmp_path)
    resolved = resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p",)), candidates)
    source = next(source for source in resolved.sources if source.evidence.evidence_id == items[0].evidence_id)
    forged = source.evidence.model_copy(update={"original_text": "forged provider text"})
    forged_source = source.model_copy(update={"evidence": forged})
    forged_sources = resolved.model_copy(update={"sources": tuple(forged_source if current is source else current
        for current in resolved.sources)})
    with pytest.raises(Exception):
        assemble_representations(repo, forged_sources)
    with pytest.raises(Exception):
        prepare_manifest(repo, ResearchScope(workspace_id="w", paper_ids=("p",)), forged_sources,
            assemble_representations(repo, resolved), AssemblyRequirements(),
            CapacityLimits(max_evidence_objects=8, max_representations=8, max_content_bytes=100_000))


def test_authoritative_manifest_preparation_rejects_unpersisted_but_valid_canonical_evidence(tmp_path):
    repo, snap, items, _ = _assembly_fixture(tmp_path, with_crop=False)
    original = items[0]
    payload = original.model_dump(mode="python", exclude={"evidence_id"})
    payload["original_text"] = "fabricated but internally valid"
    forged = TextEvidence(evidence_id=canonical_evidence_id(original.ownership.document_id,
        original.pdf_sha256, original.extraction_revision, payload), **payload)
    candidate = EvidenceCandidate(paper_id="p", document_id=original.ownership.document_id,
        snapshot_id=snap.snapshot_id, evidence_id=forged.evidence_id, pdf_sha256=original.pdf_sha256,
        extraction_revision=snap.extraction_revision, pipeline_version=snap.pipeline_version,
        schema_version=snap.schema_version)
    resolved = ResolvedSources(workspace_id="w", paper_ids=("p",), sources=(ResolvedSource(candidate=candidate,
        evidence=forged, snapshot_id=snap.snapshot_id, modality="text"),))
    assembly = assemble_representations(repo, resolved)
    with pytest.raises(ValueError, match="not present"):
        prepare_manifest(repo, ResearchScope(workspace_id="w", paper_ids=("p",)), resolved, assembly,
            AssemblyRequirements(), CapacityLimits(max_evidence_objects=4, max_representations=4, max_content_bytes=1000))


def test_authoritative_manifest_rejects_forged_accepted_caption_link(tmp_path):
    repo, _, items, candidates = _assembly_fixture(tmp_path, caption_validation="unresolved")
    figure_candidate = candidates[2]
    scope = ResearchScope(workspace_id="w", paper_ids=("p",))
    resolved = resolve_candidates(repo, scope, (figure_candidate,))
    original = resolved.sources[0]
    caption, figure = items[0], items[2]
    relationship = CaptionRelationship(source_evidence_id=caption.evidence_id, target_evidence_id=figure.evidence_id,
        origin="human", validation="accepted", application_confirmed=True, caption_label="Figure 1")
    forged_source = original.model_copy(update={"accepted_captions": (caption,), "caption_relationships": (relationship,)})
    forged = resolved.model_copy(update={"sources": (forged_source,)})
    assembly = assemble_representations(repo, forged)
    with pytest.raises(ValueError, match="differ from persisted"):
        prepare_manifest(repo, scope, forged, assembly, AssemblyRequirements(),
            CapacityLimits(max_evidence_objects=4, max_representations=4, max_content_bytes=100_000))


def test_multi_paper_sources_assemble_without_cross_paper_aliasing(tmp_path):
    repo, _, _, _, candidate = _source(tmp_path)
    resolved = resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p1", "p2")),
                                  (candidate(0), candidate(2)))
    assembly = assemble_representations(repo, resolved)
    assert {entry.evidence.ownership.paper_id for entry in assembly.evidence} == {"p1", "p2"}
    assert len({entry.alias for entry in assembly.evidence}) == 2


def test_whitespace_text_and_empty_table_cells_are_excluded_without_rewriting_canonical_content(tmp_path):
    repo, _, items, candidates = _assembly_fixture(tmp_path, with_crop=False, text_content=" \t\n ", cell_text=" \t")
    resolved = resolve_candidates(repo, ResearchScope(workspace_id="w", paper_ids=("p",)), candidates)
    assembly = assemble_representations(repo, resolved, AssemblyRequirements(table_mode="both"))
    by_id = {item.evidence_id: item for item in assembly.evidence}
    assert by_id[items[0].evidence_id].exclusions == ("unusable_evidence:empty_original_text",)
    assert by_id[items[0].evidence_id].evidence.original_text == " \t\n "
    assert "unavailable_required_representation:table_cells" in by_id[items[1].evidence_id].exclusions
    assert by_id[items[1].evidence_id].evidence.cells[0].text == " \t"
    assert not by_id[items[1].evidence_id].representations


def _manifest_fixture(tmp_path, image_media_type="image/png"):
    repo, _, items, candidates = _assembly_fixture(tmp_path, image_media_type=image_media_type)
    scope = ResearchScope(workspace_id="w", paper_ids=("p",))
    resolved = resolve_candidates(repo, scope, candidates)
    requirements = AssemblyRequirements(table_mode="both")
    assembly = assemble_representations(repo, resolved, requirements)
    return repo, scope, resolved, requirements, assembly


def _content_size(rep):
    if rep.text is not None:
        return len(rep.text.encode("utf-8"))
    if rep.asset_bytes is not None:
        return len(rep.asset_bytes)
    import json
    data = json.dumps({"cells": [cell.model_dump(mode="json") for cell in rep.table_cells]},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return len(data)


@pytest.mark.parametrize("image_media_type", ["image/png", "image/jpeg"])
def test_manifest_identity_is_deterministic_and_tracks_configuration(tmp_path, image_media_type):
    repo, scope, resolved, requirements, assembly = _manifest_fixture(tmp_path, image_media_type)
    limits = CapacityLimits(max_evidence_objects=5, max_representations=8, max_content_bytes=100_000)
    first = prepare_manifest(repo, scope, resolved, assembly, requirements, limits)
    second = prepare_manifest(repo, scope, resolved, assembly, requirements, limits)
    assert first.manifest_id == second.manifest_id
    assert first.manifest_id == compute_manifest_identity(first)
    cells_requirements = AssemblyRequirements(table_mode="cells")
    cells_assembly = assemble_representations(repo, resolved, cells_requirements)
    changed = prepare_manifest(repo, scope, resolved, cells_assembly, cells_requirements, limits)
    assert changed.manifest_id != first.manifest_id
    assert len(first.caption_links) == 1
    assert first.caption_links[0].relationship.validation == "accepted"
    included = {source.evidence.evidence_id for source in first.sources}
    assert first.caption_links[0].source_evidence_id in included
    assert first.caption_links[0].target_evidence_id in included
    round_trip = PreparedEvidenceManifest.model_validate_json(first.model_dump_json())
    checked = validate_prepared_manifest(round_trip)
    assert checked.manifest_id == first.manifest_id
    image = next(rep for rep in checked.representations if rep.modality == "image")
    assert image.media_type == image_media_type
    assert image.asset_bytes == _image_fixture(image_media_type)


def test_capacity_uses_explicit_candidate_priority_not_canonical_identity(tmp_path):
    repo, _, _, _, candidate = _source(tmp_path)
    scope = ResearchScope(workspace_id="w", paper_ids=("p1", "p2"))
    candidates = (candidate(2), candidate(0))
    resolved = resolve_candidates(repo, scope, candidates)
    assembly = assemble_representations(repo, resolved)
    manifest = prepare_manifest(repo, scope, resolved, assembly, AssemblyRequirements(),
        CapacityLimits(max_evidence_objects=1, max_representations=1, max_content_bytes=1000))
    assert manifest.candidate_priority == (candidate(2).evidence_id, candidate(0).evidence_id)
    assert [source.evidence.ownership.paper_id for source in manifest.sources] == ["p2"]
    assert manifest.scope.paper_ids == ("p1", "p2")


def test_scope_and_candidate_bindings_survive_capacity_empty_manifest(tmp_path):
    repo, scope, resolved, requirements, assembly = _manifest_fixture(tmp_path)
    empty = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=1, max_representations=1, max_content_bytes=1))
    assert empty.scope == scope
    assert not empty.sources
    assert set(item.candidate.paper_id for item in empty.candidate_bindings) == {"p"}
    assert empty.capacity_exclusions
    forged_scope = empty.model_copy(update={"scope": ResearchScope(workspace_id="other", paper_ids=("other",)),
                                            "manifest_id": ""})
    forged_scope = forged_scope.model_copy(update={"manifest_id": compute_manifest_identity(forged_scope)})
    with pytest.raises(ValueError, match="outside selected scope"):
        validate_prepared_manifest(forged_scope)


def test_preparation_rejects_assembly_that_exceeds_selected_table_policy(tmp_path):
    repo, scope, resolved, requirements, both_assembly = _manifest_fixture(tmp_path)
    cells_only = AssemblyRequirements(table_mode="cells")
    with pytest.raises(ValueError, match="exactly match"):
        prepare_manifest(repo, scope, resolved, both_assembly, cells_only,
            CapacityLimits(max_evidence_objects=5, max_representations=8, max_content_bytes=100_000))


def test_manifest_is_immutable_and_revalidates_copied_objects(tmp_path):
    repo, scope, resolved, requirements, assembly = _manifest_fixture(tmp_path)
    manifest = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=5, max_representations=8, max_content_bytes=100_000))
    with pytest.raises(Exception):
        manifest.manifest_id = "tampered"
    forged_rep = manifest.representations[0].model_copy(update={"content_sha256": "0" * 64})
    forged = manifest.model_copy(update={"representations": (forged_rep, *manifest.representations[1:])})
    with pytest.raises(ValueError, match="digest"):
        validate_prepared_manifest(forged)


def test_manifest_rejects_rehashed_representation_and_forged_source_binding(tmp_path):
    repo, scope, resolved, requirements, assembly = _manifest_fixture(tmp_path)
    manifest = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=5, max_representations=8, max_content_bytes=100_000))
    text_index = next(index for index, rep in enumerate(manifest.representations) if rep.modality == "text")
    original = manifest.representations[text_index]
    import hashlib
    forged_rep = original.model_copy(update={"text": "forged but freshly hashed",
        "content_sha256": hashlib.sha256(b"forged but freshly hashed").hexdigest()})
    reps = list(manifest.representations)
    reps[text_index] = forged_rep
    forged = manifest.model_copy(update={"representations": tuple(reps), "manifest_id": ""})
    forged = forged.model_copy(update={"manifest_id": compute_manifest_identity(forged)})
    with pytest.raises(ValueError, match="canonical original text"):
        validate_prepared_manifest(forged)

    first = manifest.sources[0]
    binding = first.binding.model_copy(update={"document_id": "forged-document"})
    source = first.model_copy(update={"binding": binding})
    sources = list(manifest.sources)
    sources[0] = source
    forged_source = manifest.model_copy(update={"sources": tuple(sources), "manifest_id": ""})
    forged_source = forged_source.model_copy(update={"manifest_id": compute_manifest_identity(forged_source)})
    with pytest.raises(ValueError, match="source binding"):
        validate_prepared_manifest(forged_source)


def test_manifest_rejects_ambiguous_aliases_and_duplicate_representations(tmp_path):
    repo, scope, resolved, requirements, assembly = _manifest_fixture(tmp_path)
    manifest = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=5, max_representations=8, max_content_bytes=100_000))
    ambiguous = manifest.model_copy(update={"aliases": (manifest.aliases[0], manifest.aliases[0], *manifest.aliases[2:])})
    with pytest.raises(ValueError, match="aliases"):
        validate_prepared_manifest(ambiguous)
    duplicate = manifest.model_copy(update={"representations": (*manifest.representations, manifest.representations[0])})
    with pytest.raises(ValueError, match="capacity|duplicate"):
        validate_prepared_manifest(duplicate)


def test_manifest_accepts_exact_capacity_boundary_and_reports_excess(tmp_path):
    repo, scope, resolved, requirements, assembly = _manifest_fixture(tmp_path)
    exact_bytes = sum(_content_size(rep) for entry in assembly.evidence for rep in entry.representations)
    exact = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=3, max_representations=4, max_content_bytes=exact_bytes))
    assert len(exact.sources) == 3
    assert len(exact.representations) == 4
    assert not exact.capacity_exclusions
    exceeded = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=3, max_representations=3, max_content_bytes=exact_bytes))
    assert exceeded.capacity_exclusions
    assert len(exceeded.representations) <= 3


def test_required_visual_and_caption_context_are_admitted_or_excluded_atomically(tmp_path):
    repo, scope, resolved, requirements, assembly = _manifest_fixture(tmp_path)
    figure_id = next(source.evidence.evidence_id for source in resolved.sources if source.modality == "figure")
    caption_id = next(source.accepted_captions[0].evidence_id for source in resolved.sources if source.modality == "figure")
    constrained = prepare_manifest(repo, scope, resolved, assembly, requirements,
        CapacityLimits(max_evidence_objects=2, max_representations=2, max_content_bytes=100_000))
    kept_ids = {source.evidence.evidence_id for source in constrained.sources}
    assert (figure_id in kept_ids) == (caption_id in kept_ids)
    if figure_id not in kept_ids:
        excluded = " ".join(constrained.capacity_exclusions)
        assert figure_id in excluded and caption_id in excluded
