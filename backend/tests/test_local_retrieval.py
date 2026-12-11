"""Phase 5C.1 retrieval against temporary real SQLite repositories."""
from __future__ import annotations

import sqlite3
from dataclasses import replace

import pytest

from scholarlens.core.evidence import EvidenceCollection
from scholarlens.core.models import RetrievalResult
from scholarlens.core.retrieval import EmbeddingConfiguration
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase
from scholarlens.storage.repository import NotFoundError, OwnershipError, PersistenceValidationError
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever
from test_storage import make_pdf, text_evidence, begin, figure_evidence


def config():
    return EmbeddingConfiguration("synthetic", "revision-1", "fixture", "1", "cpu", "none", "float32", 2,
                                  True, "source-v1", "query-v1", "unit-pool", "original-evidence")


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


def test_migration_from_populated_v1_and_repeated_initialization(system):
    repo, path, root = system
    document, snapshot, evidence = published(repo, "w", "paper")
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE retrieval_vectors")
        db.execute("DROP TABLE retrieval_indexes")
        db.execute("PRAGMA user_version=1")
    reopened = LocalRepository(SQLiteDatabase(path), AssetStore(root))
    reopened.initialize()
    reopened.initialize()
    assert reopened.latest_completed("w", document.document_id).collection.evidence == (evidence,)
    with reopened.database.connection() as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 2


def test_reopen_exact_ranking_ties_and_duplicate_representations(system):
    repo, path, root = system
    a, sa, ea = published(repo, "w", "a")
    b, sb, eb = published(repo, "w", "b")
    c, sc, ec = published(repo, "w", "c")
    engine = SQLiteEvidenceRetriever(repo)
    cfg = config()
    first = engine.index("w", a.document_id, sa.snapshot_id, cfg, [(ea.evidence_id,"image",(0,1)),(ea.evidence_id,"text",(1,0))],index_id="a-index")
    assert engine.index("w", a.document_id, sa.snapshot_id, cfg, [(ea.evidence_id,"image",(0,1)),(ea.evidence_id,"text",(1,0))],index_id=first) == first
    engine.index("w", b.document_id, sb.snapshot_id, cfg, [(eb.evidence_id,"text",(0.6,0.8))])
    engine.index("w", c.document_id, sc.snapshot_id, cfg, [(ec.evidence_id,"text",(0.6,0.8))])
    reopened = LocalRepository(SQLiteDatabase(path), AssetStore(root)); reopened.initialize()
    hits = SQLiteEvidenceRetriever(reopened).query("w",(1,0),cfg)
    assert [hit.hit.rank for hit in hits] == [1,2,3]
    assert [hit.evidence.evidence_id for hit in hits] == [ea.evidence_id,eb.evidence_id,ec.evidence_id]
    assert [hit.hit.cosine_similarity for hit in hits] == pytest.approx([1,.6,.6])
    assert len(hits) == 3


def test_scope_before_top_k_and_modality(system):
    repo, _, _ = system
    a, sa, ea = published(repo,"w","a")
    b, sb, eb = published(repo,"w","b",modality="figure")
    c, sc, ec = published(repo,"other","c")
    engine = SQLiteEvidenceRetriever(repo); cfg = config()
    for doc,snap,item,workspace,vector in ((a,sa,ea,"w",(0.6,0.8)),(b,sb,eb,"w",(1,0)),(c,sc,ec,"other",(1,0))):
        engine.index(workspace,doc.document_id,snap.snapshot_id,cfg,[(item.evidence_id,"original",vector)])
    assert [h.evidence.evidence_id for h in engine.query("w",(1,0),cfg,top_k=1,paper_ids=("a",))] == [ea.evidence_id]
    assert [h.evidence.evidence_id for h in engine.query("w",(1,0),cfg,top_k=1,modalities=("text",))] == [ea.evidence_id]
    assert len(engine.query("other",(1,0),cfg)) == 1
    assert engine.query("w",(0,1),replace(cfg,revision="other")) == ()
    with pytest.raises(OwnershipError): engine.query("w",(1,0),cfg,paper_ids=("c",))


def test_invalid_vectors_config_and_identity(system):
    repo, _, _ = system
    doc,snap,item = published(repo,"w","a")
    engine = SQLiteEvidenceRetriever(repo); cfg=config()
    for value in ((0,0),(float("nan"),1),(float("inf"),1),(1,),(.5,.5)):
        with pytest.raises(ValueError): engine.index("w",doc.document_id,snap.snapshot_id,cfg,[(item.evidence_id,"x",value)])
    engine.index("w",doc.document_id,snap.snapshot_id,cfg,[(item.evidence_id,"x",(1,0))],index_id="stable")
    with pytest.raises(PersistenceValidationError): engine.index("w",doc.document_id,snap.snapshot_id,cfg,[(item.evidence_id,"x",(0,1))],index_id="stable")
    with pytest.raises(ValueError): engine.query("w",(0,0),cfg)
    with pytest.raises(NotFoundError): engine.query("w",(1,0),cfg,index_id="missing")
    with pytest.raises(PersistenceValidationError): engine.query("w",(1,0),replace(cfg,revision="other"),index_id="stable")
    assert isinstance(RetrievalResult(1,"a","a.pdf",1,"chunk","original",.1),RetrievalResult)


def test_replacement_deletion_and_failed_publication(system):
    repo, _, _ = system
    doc,snap,item = published(repo,"w","a")
    engine=SQLiteEvidenceRetriever(repo); cfg=config()
    engine.index("w",doc.document_id,snap.snapshot_id,cfg,[(item.evidence_id,"original",(1,0))],index_id="old")
    newer=begin(repo,doc,revision="rev-2")
    new_item=text_evidence(doc,newer,text="replacement")
    repo.publish_snapshot("w",newer.snapshot_id,EvidenceCollection(evidence=(new_item,)))
    assert engine.query("w",(1,0),cfg) == ()
    with pytest.raises(PersistenceValidationError): engine.query("w",(1,0),cfg,index_id="old")
    with pytest.raises(OwnershipError): engine.index("w",doc.document_id,snap.snapshot_id,cfg,[(item.evidence_id,"x",(1,0))])
    engine.index("w",doc.document_id,newer.snapshot_id,cfg,[(new_item.evidence_id,"original",(1,0))],index_id="new")
    with repo.database.connection() as db:
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("DELETE FROM evidence WHERE workspace_id='w' AND snapshot_id=?",(newer.snapshot_id,))
    with pytest.raises(PersistenceValidationError): engine.query("w",(1,0),cfg,index_id="new")
    engine.invalidate("w","new")
    with pytest.raises(NotFoundError): engine.query("w",(1,0),cfg,index_id="new")
    assert repo.read_source_pdf("w",doc.document_id)


def test_index_transaction_rolls_back_on_failure(system,monkeypatch):
    repo,_,_=system
    doc,snap,item=published(repo,"w","a")
    engine=SQLiteEvidenceRetriever(repo); cfg=config()
    original=repo.database.connect
    class BrokenConnection:
        pass
    with repo.database.connection() as db:
        db.execute("CREATE TRIGGER reject_vector BEFORE INSERT ON retrieval_vectors BEGIN SELECT RAISE(ABORT,'injected failure'); END")
    with pytest.raises(sqlite3.IntegrityError): engine.index("w",doc.document_id,snap.snapshot_id,cfg,[(item.evidence_id,"x",(1,0))],index_id="failed")
    with repo.database.connection() as db:
        assert db.execute("SELECT count(*) FROM retrieval_indexes WHERE index_id='failed'").fetchone()[0] == 0
    assert engine.query("w",(1,0),cfg) == ()
