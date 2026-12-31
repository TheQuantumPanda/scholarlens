"""Regression tests for Phase 5C.4B migration, binary retrieval, and ranking policies."""
from __future__ import annotations

import json
import sqlite3
import struct
from pathlib import Path

import pytest

from scholarlens.core.evidence import (
    EvidenceCollection,
    ExtractionIssue,
    ExtractionState,
    Ownership,
    TextEvidence,
    canonical_evidence_id,
)
from scholarlens.core.retrieval import (
    EmbeddingConfiguration,
    EmbeddingInput,
    EmbeddingOutput,
    ExcludedEvidence,
    ExpectedRepresentation,
    IndexCoverage,
    RankingPolicy,
    RepresentationProvenance,
)
from scholarlens.embedding import LocalEmbeddingService
from scholarlens.storage import (
    SCHEMA_VERSION,
    AssetStore,
    LocalRepository,
    OwnershipError,
    PersistenceValidationError,
    SQLiteDatabase,
)
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever
from scholarlens.storage.vector_codec import VECTOR_FORMAT_FLOAT32_LE
from test_storage import begin, make_pdf


def _cfg() -> EmbeddingConfiguration:
    return EmbeddingConfiguration(
        model_id="test-model",
        revision="rev1",
        runtime="local-test",
        implementation_version="v1",
        device="cpu",
        quantization="none",
        compute_dtype="float32",
        dimension=2,
        normalized=True,
        preprocessing="raw",
        instruction="none",
        pooling="cls",
        evidence_representation="canonical-multimodal-v1",
    )


def _text_evidence(
    workspace_id: str,
    document_id: str,
    paper_id: str,
    pdf_sha256: str,
    text: str,
    *,
    pipeline_version: str = "pipeline-1",
    schema_version: str = "1",
) -> TextEvidence:
    payload = {
        "ownership": Ownership(workspace_id=workspace_id, document_id=document_id, paper_id=paper_id),
        "pdf_sha256": pdf_sha256,
        "extraction_revision": "rev1",
        "schema_version": schema_version,
        "pipeline_version": pipeline_version,
        "page_number": 1,
        "modality": "text",
        "regions": (),
        "extraction": ExtractionState(status="complete"),
        "original_text": text,
        "normalized_text": text,
        "reading_order": 0,
        "extraction_origin": "pymupdf_native",
    }
    return TextEvidence(evidence_id=canonical_evidence_id(document_id, pdf_sha256, "rev1", payload), **payload)


def _publish_doc(
    repo: LocalRepository,
    workspace_id: str,
    paper_id: str,
    *,
    texts: tuple[str, ...] = ("alpha passage",),
    extra_evidence: tuple = (),
) -> tuple[str, str, tuple]:
    try:
        repo.create_workspace(workspace_id)
    except Exception:
        pass
    doc = repo.register_pdf(workspace_id, paper_id=paper_id, source_filename=f"{paper_id}.pdf", pdf_bytes=make_pdf(paper_id))
    snap = begin(repo, doc, revision="rev1")
    items = tuple(
        _text_evidence(workspace_id, doc.document_id, paper_id, doc.pdf_sha256, t) for t in texts
    ) + extra_evidence
    col = EvidenceCollection(evidence=items, relationships=())
    repo.publish_snapshot(workspace_id, snap.snapshot_id, col)
    return doc.document_id, snap.snapshot_id, items


def _make_v3_db(path: Path, workspace_id: str, doc_id: str, snap_id: str, cfg: EmbeddingConfiguration, ev_id: str, rep_id: str, sha: str, vec_json: str, *, runtime_bound: bool = True) -> None:
    """Downgrade a freshly indexed v4 DB to exact v3 layout (including FKs and indexes) for migration testing."""
    with sqlite3.connect(path) as db:
        db.execute("PRAGMA foreign_keys = OFF")
        for table in ("research_workflow_finalizations", "research_workflow_results",
                      "research_workflow_attempts", "research_workflow_relationship_candidates",
                      "research_workflow_candidate_outcomes", "research_workflow_reservations",
                      "research_workflows"):
            db.execute(f"DROP TABLE IF EXISTS {table}")
        db.execute("DROP TABLE IF EXISTS evaluation_attempt_ownership")
        db.execute("DROP TABLE IF EXISTS evaluation_sidecar_checkpoints")
        db.execute("DROP TABLE IF EXISTS evaluation_paired_stores")
        db.execute("DROP TABLE IF EXISTS research_provider_window_events")
        db.execute("DROP TABLE IF EXISTS research_attempt_responses")
        for table in ("research_executor_lease", "research_provider_quota_events", "research_provider_cooldowns",
                      "research_operation_source_status", "research_deletion_queue"):
            db.execute(f"DROP TABLE IF EXISTS {table}")
        for table in (
            "research_attempt_request_bindings", "research_result_provenance",
            "research_result_dependencies", "research_results", "research_prepared_requests",
            "research_attempt_outcomes", "research_attempts", "research_stage_state",
            "research_stages", "research_operation_state", "research_operations",
            "research_manifest_bindings", "research_payload_blobs", "research_manifests", "research_authorizations",
            "research_cache_entries",
        ):
            db.execute(f"DROP TABLE IF EXISTS {table}")
        db.execute("ALTER TABLE retrieval_representations RENAME TO retrieval_representations_old")
        db.execute("ALTER TABLE retrieval_vectors RENAME TO retrieval_vectors_old")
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
            "SELECT workspace_id, index_id, evidence_id, representation_id, modality, source_content_sha256, ? "
            "FROM retrieval_vectors_old",
            (vec_json,),
        )
        db.execute(
            "CREATE TABLE retrieval_representations ("
            "workspace_id TEXT NOT NULL, index_id TEXT NOT NULL, evidence_id TEXT NOT NULL, "
            "representation_id TEXT NOT NULL, representation_kind TEXT NOT NULL, "
            "input_sha256 TEXT NOT NULL CHECK(length(input_sha256) = 64), "
            "crop_asset_id TEXT, "
            "crop_content_sha256 TEXT CHECK(crop_content_sha256 IS NULL OR length(crop_content_sha256) = 64), "
            "caption_evidence_ids_json TEXT NOT NULL, metadata_json TEXT NOT NULL, "
            "PRIMARY KEY(workspace_id,index_id,evidence_id,representation_id), "
            "FOREIGN KEY(workspace_id,index_id,evidence_id,representation_id) "
            "REFERENCES retrieval_vectors(workspace_id,index_id,evidence_id,representation_id) ON DELETE CASCADE)"
        )
        if runtime_bound:
            db.execute("INSERT INTO retrieval_representations SELECT * FROM retrieval_representations_old")
        else:
            db.execute("UPDATE retrieval_indexes SET runtime_manifest_json = NULL")
        db.execute("DROP TABLE retrieval_representations_old")
        db.execute("DROP TABLE retrieval_vectors_old")
        db.execute("CREATE INDEX retrieval_vectors_scope ON retrieval_vectors(workspace_id,modality,index_id)")
        db.execute("PRAGMA user_version = 3")
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_v3_to_v4_migration_preserves_provenance_exclusions_and_fk_cascade(tmp_path: Path) -> None:
    db_path = tmp_path / "state.sqlite3"
    assets_dir = tmp_path / "assets"
    repo = LocalRepository(SQLiteDatabase(db_path), AssetStore(assets_dir))
    repo.initialize()

    repo.create_workspace("w1")
    doc = repo.register_pdf("w1", paper_id="p1", source_filename="p1.pdf", pdf_bytes=make_pdf("v3-mig"))
    snap = begin(repo, doc, revision="rev1")
    ev1 = _text_evidence("w1", doc.document_id, "p1", doc.pdf_sha256, "kept text")
    ev2_payload = {
        "ownership": Ownership(workspace_id="w1", document_id=doc.document_id, paper_id="p1"),
        "pdf_sha256": doc.pdf_sha256,
        "extraction_revision": "rev1",
        "schema_version": snap.schema_version,
        "pipeline_version": snap.pipeline_version,
        "page_number": 1,
        "modality": "text",
        "regions": (),
        "extraction": ExtractionState(status="failed", issues=(ExtractionIssue(code="empty", message="failed"),)),
        "original_text": "",
        "normalized_text": "",
        "reading_order": 1,
        "extraction_origin": "pymupdf_native",
    }
    ev2 = TextEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "rev1", ev2_payload), **ev2_payload)
    repo.publish_snapshot("w1", snap.snapshot_id, EvidenceCollection(evidence=(ev1, ev2), relationships=()))

    c = _cfg()
    prov = RepresentationProvenance(
        evidence_id=ev1.evidence_id,
        representation_id="rep1",
        representation_kind="text_original",
        input_sha256="b" * 64,
    )
    cov = IndexCoverage(
        expected=(ExpectedRepresentation(ev1.evidence_id, "rep1"),),
        excluded=(ExcludedEvidence(ev2.evidence_id, "failed_extraction"),),
    )
    retriever = SQLiteEvidenceRetriever(repo)
    retriever.index(
        "w1",
        doc.document_id,
        snap.snapshot_id,
        c,
        [(ev1.evidence_id, "rep1", (0.6, 0.8))],
        coverage=cov,
        provenance=(prov,),
        runtime_manifest={"recipe": "test"},
        index_id="idx-v3",
    )
    _make_v3_db(db_path, "w1", doc.document_id, snap.snapshot_id, c, ev1.evidence_id, "rep1", "a" * 64, "[0.6, 0.8]")

    reopened = LocalRepository(SQLiteDatabase(db_path), AssetStore(assets_dir))
    reopened.initialize()
    with reopened.database.connection() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 10
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        vrow = conn.execute("SELECT vector_format, vector_blob FROM retrieval_vectors WHERE index_id='idx-v3'").fetchone()
        assert vrow["vector_format"] == VECTOR_FORMAT_FLOAT32_LE
        assert vrow["vector_blob"] == struct.pack("<2f", 0.6, 0.8)
        assert conn.execute("SELECT count(*) FROM retrieval_representations WHERE index_id='idx-v3'").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM retrieval_exclusions WHERE index_id='idx-v3'").fetchone()[0] == 1

    # Query and idempotent retry work after migration
    ret2 = SQLiteEvidenceRetriever(reopened)
    hits = ret2.query("w1", (0.6, 0.8), c, index_id="idx-v3", require_runtime_bound=True)
    assert len(hits) == 1
    assert hits[0].evidence == ev1
    assert abs(hits[0].hit.cosine_similarity - 1.0) < 1e-5
    assert (
        ret2.index(
            "w1",
            doc.document_id,
            snap.snapshot_id,
            c,
            [(ev1.evidence_id, "rep1", (0.6, 0.8))],
            coverage=cov,
            provenance=(prov,),
            runtime_manifest={"recipe": "test"},
            index_id="idx-v3",
        )
        == "idx-v3"
    )

    # Cascade delete from retrieval_indexes -> retrieval_vectors -> retrieval_representations
    ret2.invalidate("w1", "idx-v3")
    with reopened.database.connection() as conn:
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("SELECT count(*) FROM retrieval_vectors WHERE index_id='idx-v3'").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM retrieval_representations WHERE index_id='idx-v3'").fetchone()[0] == 0


def test_v3_migration_structural_failure_and_post_swap_rollback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scholarlens.storage.database import UnsupportedSchemaVersion

    db_path = tmp_path / "state.sqlite3"
    assets_dir = tmp_path / "assets"
    repo = LocalRepository(SQLiteDatabase(db_path), AssetStore(assets_dir))
    repo.initialize()
    doc_id, snap_id, items = _publish_doc(repo, "w1", "p1")
    c = _cfg()
    SQLiteEvidenceRetriever(repo).index(
        "w1",
        doc_id,
        snap_id,
        c,
        [(items[0].evidence_id, "rep1", (1.0, 0.0))],
        coverage=IndexCoverage(expected=(ExpectedRepresentation(items[0].evidence_id, "rep1"),)),
        index_id="idx-struct",
    )
    _make_v3_db(db_path, "w1", doc_id, snap_id, c, items[0].evidence_id, "rep1", "a" * 64, "[1.0, 0.0]")

    # 1. Missing required index before migration is rejected without upgrading
    with sqlite3.connect(db_path) as conn:
        conn.execute("DROP INDEX retrieval_indexes_active_ready")
    with pytest.raises(UnsupportedSchemaVersion, match="missing required retrieval indexes"):
        LocalRepository(SQLiteDatabase(db_path), AssetStore(assets_dir)).initialize()
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        conn.execute(
            "CREATE UNIQUE INDEX retrieval_indexes_active_ready "
            "ON retrieval_indexes(workspace_id,document_id,snapshot_id,config_id) WHERE state='ready'"
        )

    # 2. Structural validation failure AFTER table replacement rolls back completely
    orig_validate = SQLiteDatabase._validate_schema_structure
    calls = 0

    def _fail_post_swap(connection: sqlite3.Connection, *, expected_vector_cols: set[str]) -> None:
        nonlocal calls
        calls += 1
        orig_validate(connection, expected_vector_cols=expected_vector_cols)
        if calls >= 2:
            raise UnsupportedSchemaVersion("injected post-swap structural failure")

    monkeypatch.setattr(SQLiteDatabase, "_validate_schema_structure", staticmethod(_fail_post_swap))
    with pytest.raises(UnsupportedSchemaVersion, match="injected post-swap structural failure"):
        LocalRepository(SQLiteDatabase(db_path), AssetStore(assets_dir)).initialize()

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        cols = {row[1] for row in conn.execute("PRAGMA table_info(retrieval_vectors)").fetchall()}
        assert "vector_json" in cols
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_v3_migration_rollback_on_malformed_vector_leaves_v3_intact(tmp_path: Path) -> None:
    db_path = tmp_path / "state.sqlite3"
    assets_dir = tmp_path / "assets"
    repo = LocalRepository(SQLiteDatabase(db_path), AssetStore(assets_dir))
    repo.initialize()
    doc_id, snap_id, items = _publish_doc(repo, "w1", "p1")
    c = _cfg()
    SQLiteEvidenceRetriever(repo).index(
        "w1",
        doc_id,
        snap_id,
        c,
        [(items[0].evidence_id, "rep1", (1.0, 0.0))],
        coverage=IndexCoverage(expected=(ExpectedRepresentation(items[0].evidence_id, "rep1"),)),
        index_id="idx-bad",
    )
    _make_v3_db(db_path, "w1", doc_id, snap_id, c, items[0].evidence_id, "rep1", "a" * 64, "[1.0, 0.0, 0.0]")

    reopened = LocalRepository(SQLiteDatabase(db_path), AssetStore(assets_dir))
    with pytest.raises(ValueError, match="dimension mismatch"):
        reopened.initialize()

    with sqlite3.connect(db_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        cols = {row[1] for row in conn.execute("PRAGMA table_info(retrieval_vectors)").fetchall()}
        assert "vector_json" in cols
        assert conn.execute("SELECT vector_json FROM retrieval_vectors WHERE index_id='idx-bad'").fetchone()[0] == "[1.0, 0.0, 0.0]"


def test_corrupted_stored_binary_vector_rejected(tmp_path: Path) -> None:
    repo = LocalRepository(SQLiteDatabase(tmp_path / "state.sqlite3"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    doc_id, snap_id, items = _publish_doc(repo, "w1", "p1")
    c = _cfg()
    ret = SQLiteEvidenceRetriever(repo)
    ret.index(
        "w1",
        doc_id,
        snap_id,
        c,
        [(items[0].evidence_id, "rep1", (1.0, 0.0))],
        coverage=IndexCoverage(expected=(ExpectedRepresentation(items[0].evidence_id, "rep1"),)),
        index_id="idx1",
    )
    with sqlite3.connect(tmp_path / "state.sqlite3") as conn:
        conn.execute("UPDATE retrieval_vectors SET vector_blob=? WHERE index_id='idx1'", (b"\x00\x01\x02",))
    with pytest.raises(PersistenceValidationError, match="stored vector is invalid"):
        ret.query("w1", (1.0, 0.0), c)


def test_ranking_policies_modality_boost_paper_scope_and_service_integration(tmp_path: Path) -> None:
    from scholarlens.core.evidence import BoundingBox, PageGeometry, SourceRegion, TableCell, TableEvidence

    repo = LocalRepository(SQLiteDatabase(tmp_path / "state.sqlite3"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w1")

    # Paper A: high-scoring text (0.90), medium-scoring text (0.85), table (0.87)
    doc_a = repo.register_pdf("w1", paper_id="paper-a", source_filename="a.pdf", pdf_bytes=make_pdf("paperA"))
    snap_a = begin(repo, doc_a, revision="rev1")
    t_a1 = _text_evidence("w1", doc_a.document_id, "paper-a", doc_a.pdf_sha256, "paper A text 1")
    t_a2 = _text_evidence("w1", doc_a.document_id, "paper-a", doc_a.pdf_sha256, "paper A text 2")
    geom = PageGeometry(
        page_number=1,
        width_points=612.0,
        height_points=792.0,
        rotation_degrees=0,
        coordinate_convention="pdf_points_top_left_unrotated_crop_local",
    )
    tbl_payload = {
        "ownership": Ownership(workspace_id="w1", document_id=doc_a.document_id, paper_id="paper-a"),
        "pdf_sha256": doc_a.pdf_sha256,
        "extraction_revision": "rev1",
        "schema_version": snap_a.schema_version,
        "pipeline_version": snap_a.pipeline_version,
        "page_number": 1,
        "modality": "table",
        "regions": (
            SourceRegion(
                geometry=geom,
                bbox=BoundingBox(x0=50.0, y0=100.0, x1=250.0, y1=200.0),
                geometry_state="valid",
                boundary_accuracy="validated",
            ),
        ),
        "extraction": ExtractionState(status="complete"),
        "cells": (TableCell(row=0, column=0, text="mAP"),),
        "structure_state": "complete",
    }
    tbl_a = TableEvidence(evidence_id=canonical_evidence_id(doc_a.document_id, doc_a.pdf_sha256, "rev1", tbl_payload), **tbl_payload)
    repo.publish_snapshot("w1", snap_a.snapshot_id, EvidenceCollection(evidence=(t_a1, t_a2, tbl_a), relationships=()))

    # Paper B: lower raw cosine (0.60)
    doc_b_id, snap_b_id, items_b = _publish_doc(repo, "w1", "paper-b", texts=("paper B text",))
    # Paper C: no eligible evidence (excluded)
    doc_c_id, snap_c_id, items_c = _publish_doc(repo, "w1", "paper-c", texts=("paper C text",))

    c = _cfg()
    ret = SQLiteEvidenceRetriever(repo)

    def _prov(eid: str, rid: str, kind: str) -> RepresentationProvenance:
        return RepresentationProvenance(evidence_id=eid, representation_id=rid, representation_kind=kind, input_sha256="c" * 64)

    # Query vector is (1.0, 0.0):
    # t_a1 -> (0.90, sqrt(1-0.81)), tbl_a -> (0.87, ...), t_a2 -> (0.88, ...), b1 -> (0.60, 0.80)
    ret.index(
        "w1",
        doc_a.document_id,
        snap_a.snapshot_id,
        c,
        [
            (t_a1.evidence_id, "r1", (0.90, (1 - 0.90**2) ** 0.5)),
            (t_a2.evidence_id, "r2", (0.88, (1 - 0.88**2) ** 0.5)),
            (tbl_a.evidence_id, "r3", (0.87, (1 - 0.87**2) ** 0.5)),
        ],
        coverage=IndexCoverage(
            expected=(
                ExpectedRepresentation(t_a1.evidence_id, "r1"),
                ExpectedRepresentation(t_a2.evidence_id, "r2"),
                ExpectedRepresentation(tbl_a.evidence_id, "r3"),
            )
        ),
        provenance=(
            _prov(t_a1.evidence_id, "r1", "text_original"),
            _prov(t_a2.evidence_id, "r2", "text_original"),
            _prov(tbl_a.evidence_id, "r3", "table_cells_only"),
        ),
        runtime_manifest={"recipe": "test"},
    )
    ret.index(
        "w1",
        doc_b_id,
        snap_b_id,
        c,
        [(items_b[0].evidence_id, "rb", (0.60, 0.80))],
        coverage=IndexCoverage(expected=(ExpectedRepresentation(items_b[0].evidence_id, "rb"),)),
        provenance=(_prov(items_b[0].evidence_id, "rb", "text_original"),),
        runtime_manifest={"recipe": "test"},
    )

    q_vec = (1.0, 0.0)
    # 1. raw_cosine: t_a1 (0.90), t_a2 (0.88), tbl_a (0.87)
    raw_hits = ret.query("w1", q_vec, c, top_k=2, ranking_policy=RankingPolicy.RAW_COSINE, query_text="table versus")
    assert [h.evidence.evidence_id for h in raw_hits] == [t_a1.evidence_id, t_a2.evidence_id]

    # 2. query_aware: tbl_a (0.87 + 0.05 = 0.92) promoted into top_k=2 ahead of t_a1 (0.90) and t_a2 (0.88),
    # while preserving raw cosine_similarity (~0.87) on the returned hit!
    qa_hits = ret.query("w1", q_vec, c, top_k=2, ranking_policy=RankingPolicy.QUERY_AWARE, query_text="Compare metrics in the table versus baseline")
    assert [h.evidence.evidence_id for h in qa_hits] == [tbl_a.evidence_id, t_a1.evidence_id]
    assert abs(qa_hits[0].hit.cosine_similarity - 0.87) < 1e-4

    # 3. Single-paper 'versus' query with paper_scoped does NOT diversify across other papers
    sp_single = ret.query(
        "w1",
        q_vec,
        c,
        top_k=2,
        paper_ids=("paper-a",),
        ranking_policy=RankingPolicy.PAPER_SCOPED,
        query_text="paper A table versus baseline",
    )
    assert all(h.evidence.ownership.paper_id == "paper-a" for h in sp_single)

    # 4. Multi-paper paper_scoped allocates across paper-a and paper-b, skips paper-c (no indexed vectors), strict boundary
    sp_multi = ret.query(
        "w1",
        q_vec,
        c,
        top_k=2,
        paper_ids=("paper-a", "paper-b", "paper-c"),
        ranking_policy=RankingPolicy.PAPER_SCOPED,
        query_text="Compare metrics in the table",
    )
    assert [h.evidence.ownership.paper_id for h in sp_multi] == ["paper-a", "paper-b"]
    assert [h.evidence.evidence_id for h in sp_multi] == [tbl_a.evidence_id, items_b[0].evidence_id]

    # 5. Budget smaller than selected paper count (top_k=1)
    sp_k1 = ret.query(
        "w1",
        q_vec,
        c,
        top_k=1,
        paper_ids=("paper-a", "paper-b"),
        ranking_policy=RankingPolicy.PAPER_SCOPED,
        query_text="table",
    )
    assert len(sp_k1) == 1
    assert sp_k1[0].evidence.evidence_id == tbl_a.evidence_id

    # 6. Cross-workspace paper rejection
    with pytest.raises(OwnershipError):
        ret.query("w1", q_vec, c, paper_ids=("outside-paper",), ranking_policy=RankingPolicy.PAPER_SCOPED)

    # 7. LocalEmbeddingService integration reuses query vector flow without changing config identity
    class _FakeEmbedder:
        def __init__(self) -> None:
            self.calls = 0

        @property
        def configuration(self) -> EmbeddingConfiguration:
            return c

        @property
        def runtime_manifest(self) -> dict[str, str]:
            return {"recipe": "test"}

        def embed_inputs(self, inputs):
            return ()

        def embed_query(self, query: str):
            self.calls += 1
            return q_vec

        def close(self) -> None:
            return None

    svc_embedder = _FakeEmbedder()
    svc = LocalEmbeddingService(repo, ret, svc_embedder)
    svc_hits = svc.query("w1", "Show table metrics", top_k=2, ranking_policy=RankingPolicy.QUERY_AWARE)
    assert [h.evidence.evidence_id for h in svc_hits] == [tbl_a.evidence_id, t_a1.evidence_id]
    assert svc_embedder.calls == 1

    # 8. PAPER_SCOPED rejects missing paper_ids on both retriever and service (zero embedder calls!)
    with pytest.raises(ValueError, match="explicit paper_ids"):
        ret.query("w1", q_vec, c, top_k=2, paper_ids=None, ranking_policy=RankingPolicy.PAPER_SCOPED)
    with pytest.raises(ValueError, match="explicit paper_ids"):
        svc.query("w1", "Compare papers", top_k=2, paper_ids=None, ranking_policy=RankingPolicy.PAPER_SCOPED)
    assert svc_embedder.calls == 1
