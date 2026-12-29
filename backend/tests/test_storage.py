"""Real SQLite and filesystem integration tests for the Phase 5B.1 boundary."""
from __future__ import annotations

import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import fitz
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
from scholarlens.storage import (
    AssetIntegrityError,
    AssetStore,
    DocumentLimitExceeded,
    LocalRepository,
    NotFoundError,
    OwnershipError,
    PersistenceValidationError,
    SQLiteDatabase,
    SnapshotStateError,
    UnsupportedSchemaVersion,
)
from scholarlens.storage.database import SCHEMA_VERSION


def make_pdf(text: str = "synthetic research paper") -> bytes:
    document = fitz.open()
    page = document.new_page(width=300, height=400)
    page.insert_text((30, 40), text)
    contents = document.tobytes()
    document.close()
    return contents


@pytest.fixture
def system(tmp_path):
    db_path = tmp_path / "state" / "research.sqlite3"
    root = tmp_path / "application-owned-files"
    database = SQLiteDatabase(db_path)
    assets = AssetStore(root)
    repository = LocalRepository(database, assets)
    repository.initialize()
    repository.create_workspace("workspace-a")
    assert repository.active_workspace() == "workspace-a"
    return repository, database, assets, db_path, root


def add_document(repo, *, workspace="workspace-a", paper="paper-a", filename="paper.pdf", content=None):
    return repo.register_pdf(
        workspace, paper_id=paper, source_filename=filename,
        pdf_bytes=content if content is not None else make_pdf(),
    )


def begin(repo, document, *, revision="rev-1", pipeline="pipeline-1"):
    return repo.create_snapshot(
        document.workspace_id, document.document_id, pdf_sha256=document.pdf_sha256,
        extraction_revision=revision, pipeline_version=pipeline,
    )


def text_evidence(document, snapshot, text="verbatim source", *, status="complete", page=1, legacy=False):
    data = {
        "modality": "text",
        "ownership": Ownership(workspace_id=document.workspace_id, paper_id=document.paper_id, document_id=document.document_id),
        "pdf_sha256": document.pdf_sha256,
        "extraction_revision": snapshot.extraction_revision,
        "pipeline_version": snapshot.pipeline_version,
        "schema_version": snapshot.schema_version,
        "page_number": page,
        "regions": (),
        "extraction": ExtractionState(status=status),
        "original_text": text,
        "extraction_origin": "legacy_retrieved_passage" if legacy else "pymupdf",
        "legacy_provenance": LegacyProvenance(chunk_id="legacy-chunk", source_filename=document.source_filename, page_number=page) if legacy else None,
    }
    identity = canonical_evidence_id(document.document_id, document.pdf_sha256, snapshot.extraction_revision, data)
    return TextEvidence(evidence_id=identity, **data)


def figure_evidence(document, snapshot, crop):
    region = SourceRegion(
        geometry=PageGeometry(page_number=1, width_points=300, height_points=400),
        bbox=BoundingBox(x0=5, y0=5, x1=100, y1=100),
    )
    data = {
        "modality": "figure",
        "ownership": Ownership(workspace_id=document.workspace_id, paper_id=document.paper_id, document_id=document.document_id),
        "pdf_sha256": document.pdf_sha256,
        "extraction_revision": snapshot.extraction_revision,
        "pipeline_version": snapshot.pipeline_version,
        "schema_version": snapshot.schema_version,
        "page_number": 1,
        "regions": (region,),
        "extraction": ExtractionState(status="complete"),
        "crop": crop,
        "category": "chart",
        "caption_label": "Figure 1",
    }
    identity = canonical_evidence_id(document.document_id, document.pdf_sha256, snapshot.extraction_revision, data)
    return FigureEvidence(evidence_id=identity, **data)


def test_database_initializes_repeatedly_enforces_foreign_keys_and_persists(system):
    repo, db, assets, db_path, root = system
    db.initialize()
    with db.connection() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 10
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    content = make_pdf()
    document = add_document(repo, content=content)
    reopened = LocalRepository(SQLiteDatabase(db_path), AssetStore(root))
    reopened.initialize()
    assert reopened.active_workspace() == "workspace-a"
    assert reopened.get_document("workspace-a", document.document_id) == document
    assert reopened.read_source_pdf("workspace-a", document.document_id) == content
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction() as connection:
            connection.execute("INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)", ("missing", "d", "p", "f", document.pdf_sha256, "a", "now"))


def test_unsupported_and_unversioned_schemas_fail_closed(tmp_path):
    newer = SQLiteDatabase(tmp_path / "newer.sqlite")
    with newer.connect() as connection:
        connection.execute("PRAGMA user_version=88")
    with pytest.raises(UnsupportedSchemaVersion):
        newer.initialize()
    unversioned = SQLiteDatabase(tmp_path / "unversioned.sqlite")
    with unversioned.connect() as connection:
        connection.execute("CREATE TABLE mystery(value TEXT)")
    with pytest.raises(UnsupportedSchemaVersion):
        unversioned.initialize()


def test_transaction_rolls_back_validation_failure(system):
    repo, db, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    with pytest.raises(ValidationError):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, {"evidence": (), "unexpected": True})
    with db.connection() as connection:
        assert connection.execute("SELECT count(*) FROM evidence").fetchone()[0] == 0
        assert connection.execute("SELECT status FROM snapshots WHERE snapshot_id=?", (snapshot.snapshot_id,)).fetchone()[0] == "pending"


def test_workspace_document_scope_and_cross_workspace_evidence_rejection(system):
    repo, *_ = system
    document = add_document(repo)
    repo.create_workspace("workspace-b")
    with pytest.raises(NotFoundError):
        repo.get_document("workspace-b", document.document_id)
    snapshot = begin(repo, document)
    record = text_evidence(document, snapshot)
    repo.create_workspace("workspace-c")
    other_doc = add_document(repo, workspace="workspace-c", paper="paper-c", content=make_pdf("different"))
    other_snapshot = begin(repo, other_doc)
    foreign = text_evidence(document, other_snapshot)
    with pytest.raises(OwnershipError):
        repo.publish_snapshot("workspace-c", other_snapshot.snapshot_id, EvidenceCollection(evidence=(foreign,)))
    assert repo.fail_snapshot("workspace-c", other_snapshot.snapshot_id, "rejected").status == "failed"
    assert record.ownership.workspace_id == "workspace-a"


def test_duplicate_registration_same_workspace_reuses_document_and_filename(system):
    repo, *_ = system
    content = make_pdf("same bytes")
    first = add_document(repo, filename="original name.pdf", content=content)
    duplicate = add_document(repo, paper="other-paper-request", filename="renamed input.pdf", content=content)
    assert duplicate == first
    assert duplicate.source_filename == "original name.pdf"
    assert len(repo.list_documents("workspace-a")) == 1


def test_same_filename_with_different_pdf_bytes_stays_distinct(system):
    repo, *_ = system
    one = add_document(repo, filename="same.pdf", content=make_pdf("one"))
    two = add_document(repo, paper="paper-b", filename="same.pdf", content=make_pdf("two"))
    assert one.document_id != two.document_id
    assert one.pdf_sha256 != two.pdf_sha256
    assert one.source_filename == two.source_filename == "same.pdf"


def test_untrusted_filename_is_preserved_as_metadata_and_never_controls_asset_path(system):
    repo, db, assets, *_ = system
    filename = "../../outside folder/paper.pdf"
    document = add_document(repo, filename=filename)
    assert repo.get_document("workspace-a", document.document_id).source_filename == filename
    with db.connection() as connection:
        row = connection.execute("SELECT relative_path FROM assets WHERE owner_document_id=?", (document.document_id,)).fetchone()
    path = assets.resolve_relative(row["relative_path"])
    assert path.is_relative_to(assets.root)
    assert "outside folder" not in row["relative_path"]


def test_identical_pdf_across_workspaces_has_isolated_identity_and_assets(system):
    repo, *_ = system
    content = make_pdf("same cross workspace")
    one = add_document(repo, workspace="workspace-a", paper="paper-a", content=content)
    repo.create_workspace("workspace-b")
    two = add_document(repo, workspace="workspace-b", paper="paper-b", content=content)
    assert one.document_id != two.document_id
    assert one.pdf_sha256 == two.pdf_sha256
    assert repo.read_source_pdf("workspace-a", one.document_id) == content
    assert repo.read_source_pdf("workspace-b", two.document_id) == content
    with pytest.raises(NotFoundError):
        repo.get_document("workspace-b", one.document_id)


def test_five_document_limit_counts_distinct_documents_and_allows_duplicate(system):
    repo, *_ = system
    first_content = make_pdf("doc 0")
    first = add_document(repo, content=first_content)
    for number in range(1, 5):
        add_document(repo, paper=f"paper-{number}", content=make_pdf(f"doc {number}"))
    assert add_document(repo, filename="duplicate.pdf", content=first_content) == first
    with pytest.raises(DocumentLimitExceeded):
        add_document(repo, content=make_pdf("sixth document"))
    assert len(repo.list_documents("workspace-a")) == 5


def test_source_bytes_and_digest_are_verified_on_read(system):
    repo, db, assets, *_ = system
    content = make_pdf("preserve exact bytes")
    document = add_document(repo, content=content)
    assert repo.read_source_pdf("workspace-a", document.document_id) == content
    with db.connection() as connection:
        row = connection.execute("SELECT relative_path, content_sha256 FROM assets WHERE owner_document_id=?", (document.document_id,)).fetchone()
    path = assets.resolve_relative(row["relative_path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["content_sha256"] == document.pdf_sha256
    path.write_bytes(content + b"tampered")
    with pytest.raises(AssetIntegrityError):
        repo.read_source_pdf("workspace-a", document.document_id)


def test_missing_source_asset_fails_closed(system):
    repo, db, assets, *_ = system
    document = add_document(repo)
    with db.connection() as connection:
        row = connection.execute("SELECT relative_path FROM assets WHERE owner_document_id=?", (document.document_id,)).fetchone()
    assets.resolve_relative(row["relative_path"]).unlink()
    with pytest.raises(AssetIntegrityError):
        repo.get_document("workspace-a", document.document_id)


@pytest.mark.parametrize("unsafe", ["../outside", "/absolute/path", "C:/outside", "assets\\outside", "assets/../outside"])
def test_asset_store_rejects_unsafe_paths(system, unsafe):
    _, _, assets, *_ = system
    with pytest.raises(AssetIntegrityError):
        assets.resolve_relative(unsafe)


def test_asset_store_rejects_symlink_escape_where_supported(system, tmp_path):
    _, _, assets, *_ = system
    outside = tmp_path / "outside"
    outside.mkdir()
    link = assets.root / "escape"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not supported")
    with pytest.raises(AssetIntegrityError):
        assets.resolve_relative("escape/file.bin")


def test_asset_store_never_overwrites_incompatible_destination(system):
    _, _, assets, *_ = system
    staged = assets.stage(b"asset bytes", namespace="0" * 32, snapshot_id="snap_" + "0" * 32, role="parser_artifact", media_type="application/octet-stream")
    destination = assets.resolve_relative(staged.relative_path)
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"different bytes")
    with pytest.raises(AssetIntegrityError):
        assets.place(staged)
    assert destination.read_bytes() == b"different bytes"


def test_forged_staged_path_is_rejected(system):
    _, _, assets, *_ = system
    staged = assets.stage(b"safe", namespace="0" * 32, snapshot_id="snap_" + "0" * 32, role="parser_artifact", media_type="application/octet-stream")
    with pytest.raises(AssetIntegrityError, match="destination is not application generated"):
        assets.verify_staged(replace(staged, relative_path="../../outside"), namespace=staged.namespace, snapshot_id=staged.snapshot_id)


def test_text_table_figure_and_legacy_evidence_round_trip(system):
    repo, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    text = text_evidence(document, snapshot, text="legacy original passage", status="partial", legacy=True)
    table_data = {
        "modality": "table", "ownership": text.ownership, "pdf_sha256": document.pdf_sha256,
        "extraction_revision": snapshot.extraction_revision, "pipeline_version": snapshot.pipeline_version,
        "schema_version": snapshot.schema_version, "page_number": 1,
        "regions": (SourceRegion(geometry=PageGeometry(page_number=1, width_points=300, height_points=400), bbox=BoundingBox(x0=5, y0=5, x1=200, y1=200)),),
        "extraction": ExtractionState(status="complete"), "cells": (TableCell(row=0, column=0, text="value"),),
        "structure_state": "complete", "caption_label": "Table 1", "crop": None,
    }
    table = TableEvidence(evidence_id=canonical_evidence_id(document.document_id, document.pdf_sha256, snapshot.extraction_revision, table_data), **table_data)
    figure = figure_evidence(document, snapshot, None)
    relationship = CaptionRelationship(source_evidence_id=text.evidence_id, target_evidence_id=figure.evidence_id, origin="human", validation="unresolved", caption_label="Figure 1")
    collection = EvidenceCollection(evidence=(text, table, figure), relationships=(relationship,))
    repo.publish_snapshot("workspace-a", snapshot.snapshot_id, collection)
    restored = repo.latest_completed("workspace-a", document.document_id).collection
    assert restored == collection
    assert restored.evidence[0].legacy_provenance == text.legacy_provenance
    assert restored.relationships == (relationship,)


def test_crop_asset_is_bound_to_its_snapshot_and_round_trips(system):
    repo, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    staged = repo.stage_snapshot_asset("workspace-a", snapshot.snapshot_id, b"synthetic crop", role="visual_crop", media_type="image/png")
    figure = figure_evidence(document, snapshot, staged.reference)
    repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(figure,)), staged_assets=(staged,))
    restored = repo.latest_completed("workspace-a", document.document_id).collection
    assert restored.evidence[0] == figure
    assert repo.get_asset("workspace-a", staged.asset_id) == b"synthetic crop"


def test_crop_asset_cannot_be_reused_across_extraction_snapshots(system):
    repo, *_ = system
    document = add_document(repo)
    first = begin(repo, document)
    staged = repo.stage_snapshot_asset("workspace-a", first.snapshot_id, b"first run crop", role="visual_crop", media_type="image/png")
    first_figure = figure_evidence(document, first, staged.reference)
    repo.publish_snapshot("workspace-a", first.snapshot_id, EvidenceCollection(evidence=(first_figure,)), staged_assets=(staged,))
    second = begin(repo, document, revision="rev-2")
    foreign = figure_evidence(document, second, staged.reference)
    with pytest.raises(OwnershipError, match="different extraction snapshot"):
        repo.publish_snapshot("workspace-a", second.snapshot_id, EvidenceCollection(evidence=(foreign,)))


def test_invalid_asset_identity_rolls_back_snapshot_publication(system):
    repo, db, assets, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    staged = repo.stage_snapshot_asset("workspace-a", snapshot.snapshot_id, b"real crop", role="visual_crop", media_type="image/png")
    false_reference = AssetReference(
        asset_id=staged.asset_id,
        content_sha256=hashlib.sha256(b"different crop").hexdigest(),
        media_type=staged.media_type,
    )
    figure = figure_evidence(document, snapshot, false_reference)
    with pytest.raises(PersistenceValidationError, match="does not match canonical evidence"):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(figure,)), staged_assets=(staged,))
    with db.connection() as connection:
        assert connection.execute("SELECT status FROM snapshots WHERE snapshot_id=?", (snapshot.snapshot_id,)).fetchone()[0] == "pending"
        assert connection.execute("SELECT count(*) FROM evidence WHERE snapshot_id=?", (snapshot.snapshot_id,)).fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM assets WHERE asset_id=?", (staged.asset_id,)).fetchone()[0] == 0
    assert assets.resolve_relative(staged.staging_path).is_file()


@pytest.mark.parametrize("damage", ["tamper", "remove"])
def test_persisted_crop_asset_tampering_or_removal_fails_on_evidence_read(system, damage):
    repo, db, assets, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    staged = repo.stage_snapshot_asset("workspace-a", snapshot.snapshot_id, b"crop content", role="visual_crop", media_type="image/png")
    figure = figure_evidence(document, snapshot, staged.reference)
    repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(figure,)), staged_assets=(staged,))
    with db.connection() as connection:
        row = connection.execute("SELECT relative_path FROM assets WHERE asset_id=?", (staged.asset_id,)).fetchone()
    path = assets.resolve_relative(row["relative_path"])
    path.write_bytes(b"tampered crop") if damage == "tamper" else path.unlink()
    with pytest.raises(AssetIntegrityError):
        repo.latest_completed("workspace-a", document.document_id)


@pytest.mark.parametrize("axis", ["workspace", "paper", "document", "fingerprint", "revision", "pipeline", "schema"])
def test_publication_rejects_incompatible_evidence_identity(system, axis):
    repo, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    data = text_evidence(document, snapshot).model_dump(mode="python", exclude={"evidence_id"})
    if axis in {"workspace", "paper", "document"}:
        data["ownership"][{"workspace": "workspace_id", "paper": "paper_id", "document": "document_id"}[axis]] = "other-" + axis
    else:
        data[{"fingerprint": "pdf_sha256", "revision": "extraction_revision", "pipeline": "pipeline_version", "schema": "schema_version"}[axis]] = "other-" + axis if axis != "fingerprint" else hashlib.sha256(b"different").hexdigest()
    record = TextEvidence(evidence_id=canonical_evidence_id(data["ownership"]["document_id"], data["pdf_sha256"], data["extraction_revision"], data), **data)
    expected = OwnershipError if axis in {"workspace", "paper", "document", "fingerprint"} else PersistenceValidationError
    with pytest.raises(expected):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(record,)))


def test_snapshot_revision_and_pipeline_are_distinct_and_only_completed_is_readable(system):
    repo, *_ = system
    document = add_document(repo)
    first = begin(repo, document)
    collection = EvidenceCollection(evidence=(text_evidence(document, first),))
    repo.publish_snapshot("workspace-a", first.snapshot_id, collection)
    second = begin(repo, document, revision="rev-2", pipeline="pipeline-2")
    with pytest.raises(NotFoundError):
        repo.latest_completed("workspace-a", "missing")
    assert repo.latest_completed("workspace-a", document.document_id).snapshot.snapshot_id == first.snapshot_id
    repo.publish_snapshot("workspace-a", second.snapshot_id, EvidenceCollection(evidence=(text_evidence(document, second, text="new extraction"),)))
    latest = repo.latest_completed("workspace-a", document.document_id)
    assert latest.snapshot.snapshot_id == second.snapshot_id
    assert latest.collection.evidence[0].extraction_revision == "rev-2"
    assert first.snapshot_id != second.snapshot_id


def test_failed_reextraction_keeps_previous_completed_snapshot(system):
    repo, *_ = system
    document = add_document(repo)
    first = begin(repo, document)
    repo.publish_snapshot("workspace-a", first.snapshot_id, EvidenceCollection(evidence=(text_evidence(document, first),)))
    failed = begin(repo, document, revision="rev-2")
    repo.fail_snapshot("workspace-a", failed.snapshot_id, "parser failure")
    assert repo.latest_completed("workspace-a", document.document_id).snapshot.snapshot_id == first.snapshot_id
    with pytest.raises(SnapshotStateError):
        repo.publish_snapshot("workspace-a", failed.snapshot_id, EvidenceCollection(evidence=(text_evidence(document, failed),)))


def test_repeated_publication_is_idempotent_and_incompatible_republish_fails(system):
    repo, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    collection = EvidenceCollection(evidence=(text_evidence(document, snapshot),))
    first = repo.publish_snapshot("workspace-a", snapshot.snapshot_id, collection)
    second = repo.publish_snapshot("workspace-a", snapshot.snapshot_id, collection)
    assert first == second
    with pytest.raises(SnapshotStateError):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(text_evidence(document, snapshot, text="different"),)))


def test_persisted_json_and_relational_metadata_inconsistency_is_rejected(system):
    repo, db, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(text_evidence(document, snapshot),)))
    with db.transaction() as connection:
        connection.execute("UPDATE evidence SET page_number=9 WHERE snapshot_id=?", (snapshot.snapshot_id,))
    with pytest.raises(PersistenceValidationError, match="conflicts with indexed"):
        repo.latest_completed("workspace-a", document.document_id)


def test_corrupt_persisted_json_is_rejected_without_replacement(system):
    repo, db, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(text_evidence(document, snapshot),)))
    with db.transaction() as connection:
        connection.execute("UPDATE evidence SET canonical_json=? WHERE snapshot_id=?", ("{bad", snapshot.snapshot_id))
    with pytest.raises(PersistenceValidationError, match="persisted canonical evidence is invalid"):
        repo.latest_completed("workspace-a", document.document_id)


def test_caption_relationship_endpoints_are_validated_and_round_trip(system):
    repo, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    source = text_evidence(document, snapshot, text="Figure 1: results", status="complete")
    target = figure_evidence(document, snapshot, None)
    relationship = CaptionRelationship(source_evidence_id=source.evidence_id, target_evidence_id=target.evidence_id, origin="parser", caption_label="Figure 1")
    collection = EvidenceCollection(evidence=(source, target), relationships=(relationship,))
    repo.publish_snapshot("workspace-a", snapshot.snapshot_id, collection)
    assert repo.latest_completed("workspace-a", document.document_id).collection == collection
    dangling = CaptionRelationship(source_evidence_id=source.evidence_id, target_evidence_id="missing", origin="parser")
    with pytest.raises(ValidationError, match="dangling"):
        EvidenceCollection(evidence=(source, target), relationships=(dangling,))


def test_failed_sqlite_publication_leaves_snapshot_pending_and_recovery_keeps_assets(system):
    repo, db, _, *_ = system
    document = add_document(repo)
    previous = begin(repo, document)
    repo.publish_snapshot("workspace-a", previous.snapshot_id, EvidenceCollection(evidence=(text_evidence(document, previous),)))
    snapshot = begin(repo, document, revision="rev-2")
    staged = repo.stage_snapshot_asset("workspace-a", snapshot.snapshot_id, b"crop bytes", role="visual_crop", media_type="image/png")
    figure = figure_evidence(document, snapshot, staged.reference)
    with db.transaction() as connection:
        connection.execute("CREATE TRIGGER reject_evidence BEFORE INSERT ON evidence BEGIN SELECT RAISE(ABORT, 'simulated interrupted publication'); END")
    with pytest.raises(sqlite3.IntegrityError, match="simulated interrupted"):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(figure,)), staged_assets=(staged,))
    with db.transaction() as connection:
        connection.execute("DROP TRIGGER reject_evidence")
        status = connection.execute("SELECT status FROM snapshots WHERE snapshot_id=?", (snapshot.snapshot_id,)).fetchone()[0]
    assert status == "pending"
    report = repo.recover("workspace-a")
    assert any(staged.asset_id in path for path in report.orphaned_files)
    assert repo.latest_completed("workspace-a", document.document_id).snapshot.snapshot_id == previous.snapshot_id


def test_recovery_only_discards_staging_and_retains_referenced_completed_assets(system):
    repo, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    staged = repo.stage_snapshot_asset("workspace-a", snapshot.snapshot_id, b"safe crop", role="visual_crop", media_type="image/png")
    figure = figure_evidence(document, snapshot, staged.reference)
    repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(figure,)), staged_assets=(staged,))
    pending = begin(repo, document, revision="rev-2")
    abandoned = repo.stage_snapshot_asset("workspace-a", pending.snapshot_id, b"abandoned temp", role="parser_artifact", media_type="application/octet-stream")
    before = repo.recover("workspace-a")
    assert any(abandoned.staging_path == path for path in before.staging_files)
    cleanup = repo.recover("workspace-a", discard_staging=True)
    assert abandoned.staging_path in cleanup.removed_staging_files
    assert repo.get_asset("workspace-a", staged.asset_id) == b"safe crop"
    assert repo.latest_completed("workspace-a", document.document_id).collection.evidence[0] == figure


@pytest.mark.parametrize("target_scope", ["same", "other", "outside"])
def test_staging_symlink_never_deletes_published_assets(system, tmp_path, target_scope):
    repo, db, assets, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    crop = repo.stage_snapshot_asset("workspace-a", snapshot.snapshot_id, b"protected crop", role="visual_crop", media_type="image/png")
    repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(figure_evidence(document, snapshot, crop.reference),)), staged_assets=(crop,))
    with db.connection() as connection:
        destination = assets.resolve_relative(connection.execute("SELECT relative_path FROM assets WHERE asset_id=?", (crop.asset_id,)).fetchone()[0])
    if target_scope == "other":
        repo.create_workspace("workspace-b")
        other = add_document(repo, workspace="workspace-b", paper="paper-b", content=make_pdf("other workspace"))
        other_snapshot = begin(repo, other)
        other_crop = repo.stage_snapshot_asset("workspace-b", other_snapshot.snapshot_id, b"other crop", role="visual_crop", media_type="image/png")
        repo.publish_snapshot("workspace-b", other_snapshot.snapshot_id, EvidenceCollection(evidence=(figure_evidence(other, other_snapshot, other_crop.reference),)), staged_assets=(other_crop,))
        with db.connection() as connection:
            target = assets.resolve_relative(connection.execute("SELECT relative_path FROM assets WHERE asset_id=?", (other_crop.asset_id,)).fetchone()[0])
    elif target_scope == "outside":
        target = tmp_path / "outside-crop.png"
        target.write_bytes(b"outside crop")
    else:
        target = destination
    pending = begin(repo, document, revision="rev-2")
    abandoned = repo.stage_snapshot_asset("workspace-a", pending.snapshot_id, b"staging", role="parser_artifact", media_type="application/octet-stream")
    stage_path = assets.resolve_relative(abandoned.staging_path)
    stage_path.unlink()
    try:
        stage_path.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")
    with pytest.raises(AssetIntegrityError):
        assets.discard_staged(abandoned, namespace=abandoned.namespace, snapshot_id=pending.snapshot_id)
    repo.recover("workspace-a", discard_staging=True)
    assert target.is_file()
    assert destination.read_bytes() == b"protected crop"


def test_staged_asset_cannot_cross_snapshots_and_crop_role_is_enforced(system):
    repo, *_ = system
    document = add_document(repo)
    first = begin(repo, document)
    second = begin(repo, document, revision="rev-2")
    crop = repo.stage_snapshot_asset("workspace-a", first.snapshot_id, b"crop", role="visual_crop", media_type="image/png")
    with pytest.raises(PersistenceValidationError, match="snapshot"):
        repo.publish_snapshot("workspace-a", second.snapshot_id, EvidenceCollection(evidence=(figure_evidence(document, second, crop.reference),)), staged_assets=(crop,))
    parser = repo.stage_snapshot_asset("workspace-a", second.snapshot_id, b"parser", role="parser_artifact", media_type="image/png")
    with pytest.raises(PersistenceValidationError, match="visual-crop"):
        repo.publish_snapshot("workspace-a", second.snapshot_id, EvidenceCollection(evidence=(figure_evidence(document, second, parser.reference),)), staged_assets=(parser,))
    with pytest.raises(ValueError, match="image media"):
        repo.stage_snapshot_asset("workspace-a", second.snapshot_id, b"not image", role="visual_crop", media_type="application/octet-stream")


def test_copied_evidence_and_collection_are_revalidated_before_publication(system):
    repo, db, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    valid = text_evidence(document, snapshot)
    stale = valid.model_copy(update={"original_text": "changed without new ID"})
    invalid = EvidenceCollection(evidence=(valid,)).model_copy(update={"evidence": (stale,)})
    with pytest.raises(ValidationError, match="identity"):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, invalid)
    broken_rel = CaptionRelationship(source_evidence_id=valid.evidence_id, target_evidence_id="missing", origin="parser")
    copied = EvidenceCollection(evidence=(valid,)).model_copy(update={"relationships": (broken_rel,)})
    with pytest.raises(ValidationError, match="dangling"):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, copied)
    with db.connection() as connection:
        assert connection.execute("SELECT status FROM snapshots WHERE snapshot_id=?", (snapshot.snapshot_id,)).fetchone()[0] == "pending"
        assert connection.execute("SELECT count(*) FROM evidence WHERE snapshot_id=?", (snapshot.snapshot_id,)).fetchone()[0] == 0


def test_legacy_filename_must_match_authoritative_source_on_write_and_read(system):
    repo, db, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    data = text_evidence(document, snapshot, legacy=True, status="partial").model_dump(mode="python", exclude={"evidence_id"})
    data["legacy_provenance"]["source_filename"] = "wrong.pdf"
    wrong = TextEvidence(evidence_id=canonical_evidence_id(document.document_id, document.pdf_sha256, snapshot.extraction_revision, data), **data)
    with pytest.raises(PersistenceValidationError, match="legacy filename"):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(wrong,)))
    good = text_evidence(document, snapshot, legacy=True, status="partial")
    repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(good,)))
    with db.transaction() as connection:
        connection.execute("UPDATE documents SET source_filename='changed.pdf' WHERE document_id=?", (document.document_id,))
    with pytest.raises(PersistenceValidationError, match="legacy filename"):
        repo.latest_completed("workspace-a", document.document_id)


def test_distinct_documents_require_distinct_paper_ids_per_workspace(system):
    repo, db, assets, *_ = system
    first_content = make_pdf("first")
    first = add_document(repo, content=first_content)
    asset_count = len(list((assets.root / "assets").rglob("*.pdf")))
    with pytest.raises(OwnershipError, match="paper ID"):
        add_document(repo, content=make_pdf("second"))
    assert len(list((assets.root / "assets").rglob("*.pdf"))) == asset_count
    assert add_document(repo, paper="requested-other-paper", content=first_content) == first
    repo.create_workspace("workspace-b")
    assert add_document(repo, workspace="workspace-b", paper=first.paper_id, content=make_pdf("other workspace")).paper_id == first.paper_id
    second = add_document(repo, paper="paper-b", content=make_pdf("second permitted"))
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction() as connection:
            connection.execute("UPDATE documents SET paper_id=? WHERE workspace_id=? AND document_id=?", (first.paper_id, "workspace-a", second.document_id))


def test_source_document_input_validation_precedes_asset_placement(system):
    repo, db, assets, *_ = system
    with pytest.raises(ValidationError):
        repo.register_pdf("workspace-a", paper_id="paper", source_filename=123, pdf_bytes=make_pdf("invalid filename type"))
    with db.connection() as connection:
        assert connection.execute("SELECT count(*) FROM documents").fetchone()[0] == 0
    assert not list((assets.root / "assets").rglob("*.pdf"))


def test_identical_retry_with_crops_artifacts_and_relationship_order(system):
    repo, *_ = system
    document = add_document(repo)
    snapshot = begin(repo, document)
    crop = repo.stage_snapshot_asset("workspace-a", snapshot.snapshot_id, b"crop", role="visual_crop", media_type="image/png")
    artifact = repo.stage_snapshot_asset("workspace-a", snapshot.snapshot_id, b"parser", role="parser_artifact", media_type="application/octet-stream")
    source = text_evidence(document, snapshot, text="Figure 1: result")
    first = figure_evidence(document, snapshot, crop.reference)
    data = first.model_dump(mode="python", exclude={"evidence_id"})
    data["category"] = "second chart"
    second = FigureEvidence(evidence_id=canonical_evidence_id(document.document_id, document.pdf_sha256, snapshot.extraction_revision, data), **data)
    relations = (
        CaptionRelationship(source_evidence_id=source.evidence_id, target_evidence_id=first.evidence_id, origin="parser"),
        CaptionRelationship(source_evidence_id=source.evidence_id, target_evidence_id=second.evidence_id, origin="parser"),
    )
    collection = EvidenceCollection(evidence=(source, first, second), relationships=relations)
    completed = repo.publish_snapshot("workspace-a", snapshot.snapshot_id, collection, staged_assets=(crop, artifact))
    reordered = EvidenceCollection(evidence=collection.evidence, relationships=tuple(reversed(relations)))
    assert repo.publish_snapshot("workspace-a", snapshot.snapshot_id, reordered, staged_assets=(crop, artifact)) == completed
    with pytest.raises(SnapshotStateError):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, EvidenceCollection(evidence=(source, first, second)), staged_assets=(crop, artifact))
    with pytest.raises(SnapshotStateError, match="incompatible asset"):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, collection, staged_assets=(replace(crop, content_sha256=hashlib.sha256(b"other").hexdigest()), artifact))
    new_same_snapshot = repo.assets.stage(b"new artifact", namespace=crop.namespace, snapshot_id=snapshot.snapshot_id, role="parser_artifact", media_type="application/octet-stream")
    with pytest.raises(SnapshotStateError, match="incompatible asset"):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, collection, staged_assets=(new_same_snapshot,))
    extra = repo.stage_snapshot_asset("workspace-a", begin(repo, document, revision="rev-2").snapshot_id, b"new", role="parser_artifact", media_type="application/octet-stream")
    with pytest.raises(OwnershipError):
        repo.publish_snapshot("workspace-a", snapshot.snapshot_id, collection, staged_assets=(extra,))


def test_concurrent_duplicate_registration_and_document_limit(system):
    repo, *_ = system
    for index in range(4):
        add_document(repo, paper=f"paper-{index}", content=make_pdf(f"base-{index}"))
    fifth = make_pdf("fifth")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: add_document(repo, paper="paper-fifth", content=fifth), range(8)))
    assert len({item.document_id for item in results}) == 1
    assert len(repo.list_documents("workspace-a")) == 5
    def attempt(index):
        try:
            add_document(repo, paper=f"extra-{index}", content=make_pdf(f"extra-{index}"))
        except DocumentLimitExceeded:
            return True
        return False
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(attempt, range(8)))
    assert len(repo.list_documents("workspace-a")) == 5
