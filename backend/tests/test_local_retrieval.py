"""Phase 5C.1 retrieval against temporary real SQLite repositories."""
from __future__ import annotations

import sqlite3
from dataclasses import replace
from typing import get_type_hints

import pytest

from scholarlens.core.evidence import (
    CanonicalEvidence,
    EvidenceCollection,
    ExtractionIssue,
    ExtractionState,
    FigureEvidence,
    Ownership,
    TextEvidence,
    canonical_evidence_id,
)
from scholarlens.core.models import ResolvedEvidenceHit, RetrievalResult
from scholarlens.core.retrieval import (
    EmbeddingConfiguration,
    ExcludedEvidence,
    ExpectedRepresentation,
    IndexCoverage,
)
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase, UnsupportedSchemaVersion
from scholarlens.storage.repository import NotFoundError, OwnershipError, PersistenceValidationError
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever
from test_storage import begin, figure_evidence, make_pdf, text_evidence


def config():
    return EmbeddingConfiguration(
        "synthetic",
        "revision-1",
        "fixture",
        "1",
        "cpu",
        "none",
        "float32",
        2,
        True,
        "source-v1",
        "query-v1",
        "unit-pool",
        "original-evidence",
    )


def _drop_research_v5_tables(connection):
    for table in ("evaluation_paired_stores", "evaluation_sidecar_checkpoints", "evaluation_attempt_ownership"):
        connection.execute(f"DROP TABLE IF EXISTS {table}")
    for table in ("research_workflow_finalizations", "research_workflow_results",
                  "research_workflow_attempts", "research_workflow_relationship_candidates",
                  "research_workflow_candidate_outcomes", "research_workflow_reservations",
                  "research_workflows"):
        connection.execute(f"DROP TABLE IF EXISTS {table}")
    for table in ("research_executor_lease", "research_provider_quota_events", "research_provider_cooldowns",
                  "research_operation_source_status", "research_deletion_queue"):
        connection.execute(f"DROP TABLE IF EXISTS {table}")
    connection.execute("DROP TABLE IF EXISTS research_provider_window_events")
    connection.execute("DROP TABLE IF EXISTS research_attempt_responses")
    for table in (
        "research_attempt_request_bindings", "research_result_provenance",
        "research_result_dependencies", "research_results", "research_prepared_requests",
        "research_attempt_outcomes", "research_attempts", "research_stage_state",
        "research_stages", "research_operation_state", "research_operations",
        "research_manifest_bindings", "research_payload_blobs", "research_manifests", "research_authorizations",
        "research_cache_entries",
    ):
        connection.execute(f"DROP TABLE IF EXISTS {table}")


@pytest.fixture
def system(tmp_path):
    path = tmp_path / "state.sqlite"
    root = tmp_path / "assets"
    repo = LocalRepository(SQLiteDatabase(path), AssetStore(root))
    repo.initialize()
    repo.create_workspace("w")
    repo.create_workspace("other")
    return repo, path, root


def published(repo, workspace, paper, *, text="source", modality="text", revision="rev-1"):
    document = repo.register_pdf(workspace, paper_id=paper, source_filename=paper + ".pdf", pdf_bytes=make_pdf(paper))
    snapshot = begin(repo, document, revision=revision)
    item = text_evidence(document, snapshot, text=text) if modality == "text" else figure_evidence(document, snapshot, None)
    repo.publish_snapshot(workspace, snapshot.snapshot_id, EvidenceCollection(evidence=(item,)))
    return document, snapshot, item


def failed_figure(document, snapshot):
    data = {
        "modality": "figure",
        "ownership": Ownership(
            workspace_id=document.workspace_id,
            paper_id=document.paper_id,
            document_id=document.document_id,
        ),
        "pdf_sha256": document.pdf_sha256,
        "extraction_revision": snapshot.extraction_revision,
        "pipeline_version": snapshot.pipeline_version,
        "schema_version": snapshot.schema_version,
        "page_number": 1,
        "regions": (),
        "extraction": ExtractionState(
            status="failed",
            issues=(ExtractionIssue(code="missing_crop", message="no crop rendered"),),
        ),
        "crop": None,
        "category": None,
        "caption_label": None,
    }
    identity = canonical_evidence_id(document.document_id, document.pdf_sha256, snapshot.extraction_revision, data)
    return FigureEvidence(evidence_id=identity, **data)


def single_coverage(evidence_id: str, representation_id: str = "original") -> IndexCoverage:
    return IndexCoverage(expected=(ExpectedRepresentation(evidence_id, representation_id),))


def test_migration_from_populated_v1_and_repeated_initialization(system):
    repo, path, root = system
    document, snapshot, evidence = published(repo, "w", "paper")
    with sqlite3.connect(path) as db:
        _drop_research_v5_tables(db)
        db.execute("DROP TABLE retrieval_representations")
        db.execute("DROP TABLE retrieval_exclusions")
        db.execute("DROP TABLE retrieval_vectors")
        db.execute("DROP TABLE retrieval_indexes")
        db.execute("PRAGMA user_version=1")
    reopened = LocalRepository(SQLiteDatabase(path), AssetStore(root))
    reopened.initialize()
    reopened.initialize()
    assert reopened.latest_completed("w", document.document_id).collection.evidence == (evidence,)
    with reopened.database.connection() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 10
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {
            "retrieval_indexes",
            "retrieval_vectors",
            "retrieval_exclusions",
            "retrieval_representations",
        }.issubset(tables)
        assert (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='index' AND name='retrieval_indexes_active_ready'"
            ).fetchone()
            is not None
        )


def test_migration_from_v2_to_v3(system):
    repo, path, root = system
    document, snapshot, evidence = published(repo, "w", "paper")
    SQLiteEvidenceRetriever(repo).index(
        "w", document.document_id, snapshot.snapshot_id, config(),
        [(evidence.evidence_id, "original", (1, 0))],
        coverage=single_coverage(evidence.evidence_id), index_id="migrated-vector",
    )
    with sqlite3.connect(path) as db:
        _drop_research_v5_tables(db)
        db.execute("DROP TABLE retrieval_representations")
        db.execute("ALTER TABLE retrieval_indexes DROP COLUMN runtime_manifest_json")
        # Restore v2 retrieval_vectors(vector_json) layout for v2 -> v3 -> v4 upgrade test.
        db.execute("ALTER TABLE retrieval_vectors RENAME TO retrieval_vectors_tmp")
        db.execute(
            "CREATE TABLE retrieval_vectors ("
            "workspace_id TEXT NOT NULL, index_id TEXT NOT NULL, evidence_id TEXT NOT NULL, "
            "representation_id TEXT NOT NULL, modality TEXT NOT NULL, "
            "source_content_sha256 TEXT NOT NULL, vector_json TEXT NOT NULL, "
            "PRIMARY KEY(workspace_id,index_id,evidence_id,representation_id), "
            "FOREIGN KEY(workspace_id,index_id) REFERENCES retrieval_indexes(workspace_id,index_id) ON DELETE CASCADE)"
        )
        db.execute(
            "INSERT INTO retrieval_vectors "
            "SELECT workspace_id, index_id, evidence_id, representation_id, modality, source_content_sha256, '[1.0, 0.0]' "
            "FROM retrieval_vectors_tmp"
        )
        db.execute("DROP TABLE retrieval_vectors_tmp")
        db.execute("CREATE INDEX retrieval_vectors_scope ON retrieval_vectors(workspace_id,modality,index_id)")
        db.execute("PRAGMA user_version=2")
    reopened = LocalRepository(SQLiteDatabase(path), AssetStore(root))
    reopened.initialize()
    assert reopened.latest_completed("w", document.document_id).collection.evidence == (evidence,)
    engine = SQLiteEvidenceRetriever(reopened)
    assert engine.query("w", (1, 0), config(), index_id="migrated-vector")[0].evidence == evidence
    with pytest.raises(PersistenceValidationError, match="requires rebuilding"):
        engine.query("w", (1, 0), config(), index_id="migrated-vector", require_runtime_bound=True)
    with reopened.database.connection() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 10
        cols = {row[1] for row in db.execute("PRAGMA table_info(retrieval_indexes)").fetchall()}
        assert "runtime_manifest_json" in cols
        assert (
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_representations'"
            ).fetchone()
            is not None
        )


def test_incomplete_v3_schema_is_rejected(system):
    _, path, root = system
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE retrieval_representations")
    reopened = LocalRepository(SQLiteDatabase(path), AssetStore(root))
    with pytest.raises(UnsupportedSchemaVersion):
        reopened.initialize()


def test_reopen_exact_ranking_ties_and_duplicate_representations(system):
    repo, path, root = system
    a, sa, ea = published(repo, "w", "a")
    b, sb, eb = published(repo, "w", "b")
    c, sc, ec = published(repo, "w", "c")
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()
    cov_a = IndexCoverage(
        expected=(
            ExpectedRepresentation(ea.evidence_id, "image"),
            ExpectedRepresentation(ea.evidence_id, "text"),
        )
    )
    first = engine.index(
        "w",
        a.document_id,
        sa.snapshot_id,
        cfg,
        [(ea.evidence_id, "image", (0, 1)), (ea.evidence_id, "text", (1, 0))],
        coverage=cov_a,
        index_id="a-index",
    )
    # Idempotent retry succeeds even if record order differs.
    assert (
        engine.index(
            "w",
            a.document_id,
            sa.snapshot_id,
            cfg,
            [(ea.evidence_id, "text", (1, 0)), (ea.evidence_id, "image", (0, 1))],
            coverage=cov_a,
            index_id=first,
        )
        == first
    )
    engine.index(
        "w",
        b.document_id,
        sb.snapshot_id,
        cfg,
        [(eb.evidence_id, "text", (0.6, 0.8))],
        coverage=single_coverage(eb.evidence_id, "text"),
    )
    engine.index(
        "w",
        c.document_id,
        sc.snapshot_id,
        cfg,
        [(ec.evidence_id, "text", (0.6, 0.8))],
        coverage=single_coverage(ec.evidence_id, "text"),
    )
    reopened = LocalRepository(SQLiteDatabase(path), AssetStore(root))
    reopened.initialize()
    hits = SQLiteEvidenceRetriever(reopened).query("w", (1, 0), cfg)
    assert [hit.hit.rank for hit in hits] == [1, 2, 3]
    assert [hit.evidence.evidence_id for hit in hits] == [ea.evidence_id, eb.evidence_id, ec.evidence_id]
    assert [hit.hit.cosine_similarity for hit in hits] == pytest.approx([1, 0.6, 0.6])
    assert all(isinstance(hit.evidence, TextEvidence) for hit in hits)
    assert get_type_hints(ResolvedEvidenceHit, include_extras=True)["evidence"] == CanonicalEvidence
    assert len(hits) == 3


def test_query_uses_single_snapshot_consistent_connection(system, monkeypatch):
    repo, _, _ = system
    a, sa, ea = published(repo, "w", "a")
    b, sb, eb = published(repo, "w", "b")
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()
    engine.index("w", a.document_id, sa.snapshot_id, cfg, [(ea.evidence_id, "text", (1, 0))], coverage=single_coverage(ea.evidence_id, "text"))
    engine.index("w", b.document_id, sb.snapshot_id, cfg, [(eb.evidence_id, "text", (0.6, 0.8))], coverage=single_coverage(eb.evidence_id, "text"))

    calls = 0
    original_connect = repo.database.connect

    def counted_connect():
        nonlocal calls
        calls += 1
        return original_connect()

    monkeypatch.setattr(repo.database, "connect", counted_connect)
    hits = engine.query("w", (1, 0), cfg)
    assert len(hits) == 2
    assert calls == 1


def test_scope_before_top_k_and_modality(system):
    repo, _, _ = system
    a, sa, ea = published(repo, "w", "a")
    b, sb, eb = published(repo, "w", "b", modality="figure")
    c, sc, ec = published(repo, "other", "c")
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()
    for doc, snap, item, workspace, vector in (
        (a, sa, ea, "w", (0.6, 0.8)),
        (b, sb, eb, "w", (1, 0)),
        (c, sc, ec, "other", (1, 0)),
    ):
        engine.index(
            workspace,
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(item.evidence_id, "original", vector)],
            coverage=single_coverage(item.evidence_id, "original"),
        )
    assert [h.evidence.evidence_id for h in engine.query("w", (1, 0), cfg, top_k=1, paper_ids=("a",))] == [
        ea.evidence_id
    ]
    assert [h.evidence.evidence_id for h in engine.query("w", (1, 0), cfg, top_k=1, modalities=("text",))] == [
        ea.evidence_id
    ]
    assert len(engine.query("other", (1, 0), cfg)) == 1
    assert engine.query("w", (0, 1), replace(cfg, revision="other")) == ()
    with pytest.raises(OwnershipError):
        engine.query("w", (1, 0), cfg, paper_ids=("c",))


def test_invalid_vectors_config_and_identity(system):
    repo, _, _ = system
    doc, snap, item = published(repo, "w", "a")
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()
    for value in ((0, 0), (float("nan"), 1), (float("inf"), 1), (1,), (0.5, 0.5)):
        with pytest.raises(ValueError):
            engine.index(
                "w",
                doc.document_id,
                snap.snapshot_id,
                cfg,
                [(item.evidence_id, "x", value)],
                coverage=single_coverage(item.evidence_id, "x"),
            )
    engine.index(
        "w",
        doc.document_id,
        snap.snapshot_id,
        cfg,
        [(item.evidence_id, "x", (1, 0))],
        coverage=single_coverage(item.evidence_id, "x"),
        index_id="stable",
    )
    with pytest.raises(PersistenceValidationError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(item.evidence_id, "x", (0, 1))],
            coverage=single_coverage(item.evidence_id, "x"),
            index_id="stable",
        )
    with pytest.raises(ValueError):
        engine.query("w", (0, 0), cfg)
    with pytest.raises(NotFoundError):
        engine.query("w", (1, 0), cfg, index_id="missing")
    with pytest.raises(NotFoundError):
        engine.query("other", (1, 0), cfg, index_id="stable")
    with pytest.raises(PersistenceValidationError):
        engine.query("w", (1, 0), replace(cfg, revision="other"), index_id="stable")
    assert isinstance(RetrievalResult(1, "a", "a.pdf", 1, "chunk", "original", 0.1), RetrievalResult)


def test_coverage_contract_rejects_incomplete_unexpected_and_duplicate(system):
    repo, _, _ = system
    doc = repo.register_pdf("w", paper_id="a", source_filename="a.pdf", pdf_bytes=make_pdf("a"))
    snap = begin(repo, doc)
    e1 = text_evidence(doc, snap, text="first")
    e2 = text_evidence(doc, snap, text="second")
    repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=(e1, e2)))
    other_doc, other_snap, other_item = published(repo, "w", "other-paper")
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()

    # Empty coverage inventory is invalid.
    with pytest.raises(ValueError):
        IndexCoverage()
    # Conflicting / duplicate coverage declarations are rejected.
    with pytest.raises(ValueError):
        IndexCoverage(expected=(ExpectedRepresentation(e1.evidence_id, "text"), ExpectedRepresentation(e1.evidence_id, "text")))
    with pytest.raises(ValueError):
        IndexCoverage(excluded=(ExcludedEvidence(e1.evidence_id, " "),))
    with pytest.raises(ValueError):
        IndexCoverage(
            expected=(ExpectedRepresentation(e1.evidence_id, "text"),),
            excluded=(ExcludedEvidence(e1.evidence_id, "unsuitable"),),
        )
    with pytest.raises(ValueError):
        IndexCoverage(
            expected=(ExpectedRepresentation(e1.evidence_id, "text"),),
            excluded=(ExcludedEvidence(e1.evidence_id, "missing", representation_id="text"),),
        )
    with pytest.raises(ValueError):
        IndexCoverage(
            excluded=(
                ExcludedEvidence(e1.evidence_id, "unsuitable"),
                ExcludedEvidence(e1.evidence_id, "missing_crop", representation_id="image"),
            )
        )

    # Incomplete coverage: e2 is omitted from both expected and excluded.
    with pytest.raises(ValueError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(e1.evidence_id, "text", (1, 0))],
            coverage=single_coverage(e1.evidence_id, "text"),
            index_id="incomplete",
        )

    # Coverage referencing evidence from another document/snapshot is rejected.
    with pytest.raises(OwnershipError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(e1.evidence_id, "text", (1, 0)), (e2.evidence_id, "text", (0, 1))],
            coverage=IndexCoverage(
                expected=(
                    ExpectedRepresentation(e1.evidence_id, "text"),
                    ExpectedRepresentation(e2.evidence_id, "text"),
                    ExpectedRepresentation(other_item.evidence_id, "text"),
                )
            ),
        )

    # Missing expected representation.
    cov_both = IndexCoverage(
        expected=(
            ExpectedRepresentation(e1.evidence_id, "text"),
            ExpectedRepresentation(e2.evidence_id, "text"),
        )
    )
    with pytest.raises(ValueError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(e1.evidence_id, "text", (1, 0))],
            coverage=cov_both,
        )

    # Unexpected representation.
    with pytest.raises(ValueError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(e1.evidence_id, "text", (1, 0)), (e2.evidence_id, "text", (0, 1)), (e1.evidence_id, "image", (1, 0))],
            coverage=cov_both,
        )

    # Duplicate representation.
    with pytest.raises(ValueError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(e1.evidence_id, "text", (1, 0)), (e1.evidence_id, "text", (0, 1))],
            coverage=cov_both,
        )

    with repo.database.connection() as db:
        assert db.execute("SELECT count(*) FROM retrieval_indexes WHERE document_id=?", (doc.document_id,)).fetchone()[0] == 0


def test_legitimate_declared_exclusions_and_retry(system):
    repo, _, _ = system
    doc = repo.register_pdf("w", paper_id="a", source_filename="a.pdf", pdf_bytes=make_pdf("a"))
    snap = begin(repo, doc)
    usable = text_evidence(doc, snap, text="usable text")
    unusable = failed_figure(doc, snap)
    repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=(usable, unusable)))
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()

    # Submitting a vector for an excluded item fails.
    cov = IndexCoverage(
        expected=(ExpectedRepresentation(usable.evidence_id, "text"),),
        excluded=(ExcludedEvidence(unusable.evidence_id, "failed_extraction"),),
    )
    with pytest.raises(ValueError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(usable.evidence_id, "text", (1, 0)), (unusable.evidence_id, "image", (0, 1))],
            coverage=cov,
        )

    # Valid publication with explicit exclusion succeeds.
    idx = engine.index(
        "w",
        doc.document_id,
        snap.snapshot_id,
        cfg,
        [(usable.evidence_id, "text", (1, 0))],
        coverage=cov,
        index_id="with-exclusion",
    )
    assert idx == "with-exclusion"
    hits = engine.query("w", (1, 0), cfg)
    assert [h.evidence.evidence_id for h in hits] == [usable.evidence_id]

    # Identical retry succeeds.
    assert (
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(usable.evidence_id, "text", (1, 0))],
            coverage=cov,
            index_id="with-exclusion",
        )
        == "with-exclusion"
    )

    # Retry with changed exclusion reason conflicts.
    changed_cov = IndexCoverage(
        expected=(ExpectedRepresentation(usable.evidence_id, "text"),),
        excluded=(ExcludedEvidence(unusable.evidence_id, "different_reason"),),
    )
    with pytest.raises(PersistenceValidationError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(usable.evidence_id, "text", (1, 0))],
            coverage=changed_cov,
            index_id="with-exclusion",
        )

    # Representation-level exclusion (e.g. text expected, image excluded) also works.
    rep_cov = IndexCoverage(
        expected=(ExpectedRepresentation(usable.evidence_id, "text"),),
        excluded=(
            ExcludedEvidence(usable.evidence_id, "text_only_modality", representation_id="image"),
            ExcludedEvidence(unusable.evidence_id, "failed_extraction"),
        ),
    )
    engine.index(
        "w",
        doc.document_id,
        snap.snapshot_id,
        cfg,
        [(usable.evidence_id, "text", (1, 0))],
        coverage=rep_cov,
        index_id="rep-exclusion",
    )
    with repo.database.connection() as db:
        exclusions = db.execute(
            "SELECT evidence_id, representation_id, reason FROM retrieval_exclusions WHERE index_id='rep-exclusion' ORDER BY evidence_id, representation_id"
        ).fetchall()
        assert [tuple(r) for r in exclusions] == sorted([
            (usable.evidence_id, "image", "text_only_modality"),
            (unusable.evidence_id, "", "failed_extraction"),
        ])

    # Snapshot with all evidence legitimately excluded publishes with 0 vectors.
    doc_failed = repo.register_pdf("w", paper_id="failed-only", source_filename="f.pdf", pdf_bytes=make_pdf("f"))
    snap_failed = begin(repo, doc_failed)
    only_failed = failed_figure(doc_failed, snap_failed)
    repo.publish_snapshot("w", snap_failed.snapshot_id, EvidenceCollection(evidence=(only_failed,)))
    all_excluded = IndexCoverage(excluded=(ExcludedEvidence(only_failed.evidence_id, "failed_extraction"),))
    engine.index(
        "w",
        doc_failed.document_id,
        snap_failed.snapshot_id,
        cfg,
        (),
        coverage=all_excluded,
        index_id="zero-vectors",
    )
    assert engine.query("w", (1, 0), cfg, index_id="zero-vectors") == ()


def test_replacement_deletion_and_failed_publication(system):
    repo, _, _ = system
    doc, snap, item = published(repo, "w", "a")
    other_doc, other_snap, other_item = published(repo, "w", "b")
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()
    engine.index(
        "w",
        doc.document_id,
        snap.snapshot_id,
        cfg,
        [(item.evidence_id, "original", (1, 0))],
        coverage=single_coverage(item.evidence_id, "original"),
        index_id="old",
    )
    engine.index(
        "w",
        other_doc.document_id,
        other_snap.snapshot_id,
        cfg,
        [(other_item.evidence_id, "original", (0, 1))],
        coverage=single_coverage(other_item.evidence_id, "original"),
        index_id="b-idx",
    )
    # Current index with zero filtered rows returns empty rather than falsely failing stale.
    assert engine.query("w", (1, 0), cfg, modalities=("figure",), index_id="old") == ()

    newer = begin(repo, doc, revision="rev-2")
    new_item = text_evidence(doc, newer, text="replacement")
    repo.publish_snapshot("w", newer.snapshot_id, EvidenceCollection(evidence=(new_item,)))
    assert [h.evidence.evidence_id for h in engine.query("w", (1, 0), cfg)] == [other_item.evidence_id]
    with pytest.raises(PersistenceValidationError):
        engine.query("w", (1, 0), cfg, index_id="old")
    # Explicit stale-index validation still fails when modality or paper filters yield zero rows.
    with pytest.raises(PersistenceValidationError):
        engine.query("w", (1, 0), cfg, modalities=("figure",), index_id="old")
    with pytest.raises(PersistenceValidationError):
        engine.query("w", (1, 0), cfg, paper_ids=("b",), index_id="old")
    with pytest.raises(OwnershipError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(item.evidence_id, "x", (1, 0))],
            coverage=single_coverage(item.evidence_id, "x"),
        )
    engine.index(
        "w",
        doc.document_id,
        newer.snapshot_id,
        cfg,
        [(new_item.evidence_id, "original", (1, 0))],
        coverage=single_coverage(new_item.evidence_id, "original"),
        index_id="new",
    )
    with repo.database.connection() as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("DELETE FROM evidence WHERE workspace_id='w' AND snapshot_id=?", (newer.snapshot_id,))
    with pytest.raises(PersistenceValidationError):
        engine.query("w", (1, 0), cfg, index_id="new")
    engine.invalidate("w", "new")
    with pytest.raises(NotFoundError):
        engine.query("w", (1, 0), cfg, index_id="new")
    assert repo.read_source_pdf("w", doc.document_id)


def test_competing_ready_index_replacement_and_rollback(system):
    repo, _, _ = system
    doc, snap, item = published(repo, "w", "a")
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()
    cov = single_coverage(item.evidence_id, "original")

    first = engine.index(
        "w",
        doc.document_id,
        snap.snapshot_id,
        cfg,
        [(item.evidence_id, "original", (1, 0))],
        coverage=cov,
        index_id="first",
    )
    assert first == "first"

    # Building a new index for the same (document, snapshot, config) atomically replaces the prior ready index.
    second = engine.index(
        "w",
        doc.document_id,
        snap.snapshot_id,
        cfg,
        [(item.evidence_id, "original", (0, 1))],
        coverage=cov,
        index_id="second",
    )
    assert second == "second"
    with repo.database.connection() as db:
        ready = db.execute(
            "SELECT index_id FROM retrieval_indexes WHERE workspace_id='w' AND document_id=? AND state='ready'",
            (doc.document_id,),
        ).fetchall()
        assert [r[0] for r in ready] == ["second"]
    with pytest.raises(NotFoundError):
        engine.query("w", (1, 0), cfg, index_id="first")
    hits = engine.query("w", (0, 1), cfg)
    assert len(hits) == 1
    assert hits[0].hit.cosine_similarity == pytest.approx(1.0)

    # Partial unique index rejects direct SQL insertion of a competing ready build.
    with pytest.raises(sqlite3.IntegrityError):
        with repo.database.transaction() as db:
            db.execute(
                "INSERT INTO retrieval_indexes(workspace_id,index_id,document_id,snapshot_id,config_id,dimension,state,created_at) "
                "VALUES ('w','rogue',?,?,?,2,'ready','2026-01-01T00:00:00+00:00')",
                (doc.document_id, snap.snapshot_id, cfg.identity),
            )

    # Failed replacement publication rolls back cleanly and preserves the prior ready index.
    with repo.database.connection() as db:
        db.execute(
            "CREATE TRIGGER reject_replacement BEFORE UPDATE ON retrieval_indexes "
            "WHEN NEW.index_id='third' BEGIN SELECT RAISE(ABORT,'injected failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(item.evidence_id, "original", (0.6, 0.8))],
            coverage=cov,
            index_id="third",
        )
    with repo.database.connection() as db:
        db.execute("DROP TRIGGER reject_replacement")
        ready = db.execute(
            "SELECT index_id FROM retrieval_indexes WHERE workspace_id='w' AND document_id=? AND state='ready'",
            (doc.document_id,),
        ).fetchall()
        assert [r[0] for r in ready] == ["second"]
        assert db.execute("SELECT count(*) FROM retrieval_indexes WHERE index_id='third'").fetchone()[0] == 0
    preserved_hits = engine.query("w", (0, 1), cfg)
    assert len(preserved_hits) == 1
    assert preserved_hits[0].hit.cosine_similarity == pytest.approx(1.0)

    # Defense-in-depth: if the unique index were absent and competing ready rows existed, query fails closed.
    with repo.database.transaction() as db:
        db.execute("DROP INDEX retrieval_indexes_active_ready")
        db.execute(
            "INSERT INTO retrieval_indexes(workspace_id,index_id,document_id,snapshot_id,config_id,dimension,state,created_at) "
            "VALUES ('w','rogue',?,?,?,2,'ready','2026-01-01T00:00:00+00:00')",
            (doc.document_id, snap.snapshot_id, cfg.identity),
        )
    with pytest.raises(PersistenceValidationError):
        engine.query("w", (0, 1), cfg)


def test_index_transaction_rolls_back_on_failure(system):
    repo, _, _ = system
    doc, snap, item = published(repo, "w", "a")
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()
    with repo.database.connection() as db:
        db.execute(
            "CREATE TRIGGER reject_vector BEFORE INSERT ON retrieval_vectors "
            "BEGIN SELECT RAISE(ABORT,'injected failure'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        engine.index(
            "w",
            doc.document_id,
            snap.snapshot_id,
            cfg,
            [(item.evidence_id, "x", (1, 0))],
            coverage=single_coverage(item.evidence_id, "x"),
            index_id="failed",
        )
    with repo.database.connection() as db:
        assert db.execute("SELECT count(*) FROM retrieval_indexes WHERE index_id='failed'").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM retrieval_vectors WHERE index_id='failed'").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM retrieval_exclusions WHERE index_id='failed'").fetchone()[0] == 0
    assert engine.query("w", (1, 0), cfg) == ()


def test_legacy_index_preserves_evidence_but_requires_rebuild_for_runtime_bound_query(system):
    repo, _, _ = system
    doc, snapshot, evidence = published(repo, "w", "legacy-runtime")
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()
    engine.index("w", doc.document_id, snapshot.snapshot_id, cfg,
                 [(evidence.evidence_id, "text", (1, 0))],
                 coverage=single_coverage(evidence.evidence_id, "text"), index_id="legacy-runtime-index")
    assert engine.query("w", (1, 0), cfg, index_id="legacy-runtime-index")[0].evidence == evidence
    with pytest.raises(PersistenceValidationError, match="requires rebuilding"):
        engine.query("w", (1, 0), cfg, index_id="legacy-runtime-index", require_runtime_bound=True)
    assert engine.query("w", (1, 0), cfg, require_runtime_bound=True) == ()
    with pytest.raises(PersistenceValidationError, match="incompatible"):
        engine.query("w", (1, 0), replace(cfg, runtime="different verified environment"), index_id="legacy-runtime-index")
