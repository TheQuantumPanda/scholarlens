import pytest

from scholarlens.core.evidence import EvidenceCollection, ExtractionState, Ownership, TextEvidence, canonical_evidence_id
from scholarlens.core.research_evidence import ResearchScope
from scholarlens.core.research_retrieval import (
    ResearchIndexBinding,
    ResearchRetrievalIntegrityError,
    ResearchRetrievalRequest,
    orchestrate_research_retrieval,
    retrieve_research_candidates,
)
from scholarlens.core.retrieval import EmbeddingConfiguration, EmbeddingOutput
from scholarlens.embedding import LocalEmbeddingService
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever


def _config(model="fake-model"):
    return EmbeddingConfiguration(model_id=model, revision="r1", runtime="fake", implementation_version="v1",
        device="cpu", quantization="none", compute_dtype="float32", dimension=2, normalized=True,
        preprocessing="raw", instruction="none", pooling="cls", evidence_representation="canonical-v1")


class FakeEmbedder:
    def __init__(self, config):
        self.configuration = config
        self.runtime_manifest = {"fake_runtime": "test-v1"}
        self.query_calls = []

    def embed_inputs(self, inputs):
        return tuple(EmbeddingOutput(item.evidence_id, item.representation_id, item.input_sha256, (1.0, 0.0))
                     for item in inputs)

    def embed_query(self, query):
        self.query_calls.append(query)
        return (1.0, 0.0)

    def close(self):
        pass


def _system(tmp_path, papers=("p1", "p2")):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "state.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    retriever = SQLiteEvidenceRetriever(repo)
    config = _config()
    embedder = FakeEmbedder(config)
    service = LocalEmbeddingService(repo, retriever, embedder)
    bindings = []
    for paper in papers:
        doc = repo.register_pdf("w", paper_id=paper, source_filename=f"{paper}.pdf", pdf_bytes=b"%PDF-1.4\n" + paper.encode())
        snapshot = repo.create_snapshot("w", doc.document_id, pdf_sha256=doc.pdf_sha256,
            extraction_revision="r1", pipeline_version="pipe", schema_version="schema")
        values = dict(modality="text", ownership=Ownership(workspace_id="w", paper_id=paper,
            document_id=doc.document_id), pdf_sha256=doc.pdf_sha256, extraction_revision="r1",
            pipeline_version="pipe", schema_version="schema", page_number=None, regions=(),
            extraction=ExtractionState(status="partial"), original_text=f"Exact source content for {paper}",
            extraction_origin="synthetic")
        evidence = TextEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "r1", values), **values)
        repo.publish_snapshot("w", snapshot.snapshot_id, EvidenceCollection(evidence=(evidence,)))
        outcome = service.index_document("w", doc.document_id, index_id=f"idx-{paper}")
        bindings.append(ResearchIndexBinding(workspace_id="w", paper_id=paper, document_id=doc.document_id,
            snapshot_id=snapshot.snapshot_id, index_id=outcome.index_id, config_id=config.identity,
            pdf_sha256=doc.pdf_sha256, extraction_revision="r1", pipeline_version="pipe", schema_version="schema"))
    return repo, service, embedder, tuple(bindings), config


def _request(bindings, *, task="general_qa", papers=None, query="find evidence", top_k=1):
    return ResearchRetrievalRequest(scope=ResearchScope(workspace_id="w",
        paper_ids=papers or tuple(binding.paper_id for binding in bindings)), query_text=query,
        index_bindings=bindings, top_k_per_paper=top_k, task_kind=task)


def test_global_qa_uses_one_query_vector_and_global_top_k(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path)
    result = orchestrate_research_retrieval(repo, service, _request(bindings, top_k=1))
    assert embedder.query_calls == ["find evidence"]
    assert result.query_vector_count == 1
    assert len(result.query_results[0].result.candidates) == 1
    assert sum(item.retrieved_count for item in result.coverage) == 1
    assert len(result.coverage) == 2


def test_structured_queries_reuse_each_vector_across_papers_and_report_coverage(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path)
    result = orchestrate_research_retrieval(repo, service,
        _request(bindings, task="structured_analysis", top_k=1))
    assert len(embedder.query_calls) == 11
    assert result.query_vector_count == 11
    assert len(result.query_results) == 11
    assert len(result.coverage) == 22
    assert all(item.status in ("hits", "empty") for item in result.coverage)
    assert {call for call in embedder.query_calls} == {item.query_text for item in result.query_results}


def test_cross_paper_task_keeps_independent_per_paper_candidate_sets(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path)
    result = orchestrate_research_retrieval(repo, service,
        _request(bindings, task="cross_paper", top_k=1))
    assert embedder.query_calls == ["find evidence"]
    candidates = result.query_results[0].result.candidates
    assert [item.candidate.paper_id for item in candidates] == ["p1", "p2"]
    assert [item.retrieval_rank for item in candidates] == [1, 1]
    assert [item.retrieved_count for item in result.coverage] == [1, 1]


def test_every_index_is_preflighted_before_any_embedding(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path)
    forged = bindings[1].model_copy(update={"index_id": "missing-index"})
    with pytest.raises(ResearchRetrievalIntegrityError, match="persisted ownership"):
        orchestrate_research_retrieval(repo, service, _request((bindings[0], forged)))
    assert embedder.query_calls == []


def test_configuration_identity_isolation_precedes_embedding(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path)
    incompatible = LocalEmbeddingService(repo, service.retriever, FakeEmbedder(_config("other-model")))
    with pytest.raises(ResearchRetrievalIntegrityError, match="configuration"):
        orchestrate_research_retrieval(repo, incompatible, _request(bindings))
    assert incompatible.embedder.query_calls == []


def test_runtime_unbound_index_rejected_before_embedding(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path)
    with repo.database.transaction() as db:
        db.execute("UPDATE retrieval_indexes SET runtime_manifest_json=NULL WHERE workspace_id='w' AND index_id=?",
                   (bindings[0].index_id,))
    with pytest.raises(ResearchRetrievalIntegrityError, match="persisted ownership"):
        orchestrate_research_retrieval(repo, service, _request(bindings))
    assert embedder.query_calls == []


@pytest.mark.parametrize("entrypoint", [orchestrate_research_retrieval, retrieve_research_candidates])
@pytest.mark.parametrize("defect", ["ownership", "readiness", "runtime", "pdf_sha256",
                                    "extraction_revision", "pipeline_version", "schema_version"])
def test_both_entrypoints_preflight_index_integrity_before_embedding(tmp_path, entrypoint, defect):
    repo, service, embedder, bindings, _ = _system(tmp_path, ("p1",))
    class EmptyResultSearch:
        retrieval_calls = 0

        def __getattr__(self, name):
            return getattr(service, name)

        def query_with_vector(self, *args, **kwargs):
            self.retrieval_calls += 1
            return ()

    search = EmptyResultSearch()
    binding = bindings[0]
    if defect == "ownership":
        binding = binding.model_copy(update={"document_id": "foreign-document"})
    elif defect == "pdf_sha256":
        binding = binding.model_copy(update={"pdf_sha256": "0" * 64})
    elif defect == "extraction_revision":
        binding = binding.model_copy(update={"extraction_revision": "forged-revision"})
    elif defect == "pipeline_version":
        binding = binding.model_copy(update={"pipeline_version": "forged-pipeline"})
    elif defect == "schema_version":
        binding = binding.model_copy(update={"schema_version": "forged-schema"})
    elif defect == "readiness":
        with repo.database.transaction() as db:
            db.execute("UPDATE retrieval_indexes SET state='building' WHERE workspace_id='w' AND index_id=?",
                       (binding.index_id,))
    else:
        with repo.database.transaction() as db:
            db.execute("UPDATE retrieval_indexes SET runtime_manifest_json=NULL WHERE workspace_id='w' AND index_id=?",
                       (binding.index_id,))
    with pytest.raises(ResearchRetrievalIntegrityError):
        entrypoint(repo, search, _request((binding,), papers=("p1",)))
    assert embedder.query_calls == []
    assert search.retrieval_calls == 0


def test_prepared_vector_rejects_other_query_and_same_dimension_configuration(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path, ("p1",))
    prepared = service.embed_query_vector("original query")
    with pytest.raises(ValueError, match="different query"):
        service.query_with_vector("w", "different query", prepared, paper_ids=("p1",), index_id=bindings[0].index_id)

    service.embedder.configuration = _config("same-dimension-other-config")
    with pytest.raises(Exception, match="different embedding configuration"):
        service.query_with_vector("w", "original query", prepared, paper_ids=("p1",), index_id=bindings[0].index_id)
    assert len(embedder.query_calls) == 1


def test_prepared_vector_rejects_configuration_change_during_embedding(tmp_path):
    repo, service, embedder, _, _ = _system(tmp_path, ("p1",))

    class ChangingEmbedder(FakeEmbedder):
        def embed_query(self, query):
            self.query_calls.append(query)
            self.configuration = _config("changed-during-embedding")
            return (1.0, 0.0)

    changing = ChangingEmbedder(_config())
    changed_service = LocalEmbeddingService(repo, service.retriever, changing)
    with pytest.raises(Exception, match="changed during query"):
        changed_service.embed_query_vector("query")
    assert changing.query_calls == ["query"]

