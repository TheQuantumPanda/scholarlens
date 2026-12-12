import pytest

from scholarlens.core.evidence import EvidenceCollection, ExtractionState, TextEvidence, canonical_evidence_id
from scholarlens.core.models import EvidenceRetrievalHit, ResolvedEvidenceHit
from scholarlens.core.research_evidence import ResearchScope
from scholarlens.core.research_retrieval import (
    ResearchIndexBinding,
    ResearchRetrievalIntegrityError,
    ResearchRetrievalRequest,
    retrieve_research_candidates,
)
from scholarlens.core.retrieval import PreparedQueryVector, RankingPolicy
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.database import SQLiteDatabase
from scholarlens.storage.repository import LocalRepository


class FakeSearch:
    configuration_identity = "a" * 64

    def __init__(self, hits_by_paper, repository=None):
        self.hits_by_paper = hits_by_paper
        self.repository = repository
        self.calls = []
        self.embed_calls = []

    def validate_index_binding(self, binding):
        if self.repository is not None:
            document = self.repository.get_document(binding.workspace_id, binding.document_id)
            latest = self.repository.latest_completed(binding.workspace_id, binding.document_id)
            if document.paper_id != binding.paper_id or latest.snapshot.snapshot_id != binding.snapshot_id:
                raise ValueError("stale or foreign index binding")

    def embed_query_vector(self, query_text):
        self.embed_calls.append(query_text)
        return PreparedQueryVector(query_text=query_text, configuration_identity=self.configuration_identity,
                                   values=(1.0, 0.0))

    def query_with_vector(self, workspace_id, query_text, query_vector, *, top_k=5, paper_ids=None,
                          index_id=None, index_ids=None, ranking_policy=RankingPolicy.RAW_COSINE):
        assert query_vector.query_text == query_text
        return self.query(workspace_id, query_text, top_k=top_k, paper_ids=paper_ids,
                          index_id=index_id or (index_ids or (None,))[0], ranking_policy=ranking_policy)

    def query(self, workspace_id, query_text, *, top_k=5, paper_ids=None, index_id=None,
              ranking_policy=RankingPolicy.RAW_COSINE):
        self.calls.append((workspace_id, query_text, top_k, tuple(paper_ids or ()), index_id, ranking_policy))
        return self.hits_by_paper.get(paper_ids[0], ())


def _repository(tmp_path, papers=("p1",)):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "state.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    sources = {}
    for paper in papers:
        pdf = b"%PDF-1.4\n" + paper.encode()
        document = repo.register_pdf("w", paper_id=paper, source_filename=f"{paper}.pdf", pdf_bytes=pdf)
        snapshot = repo.create_snapshot("w", document.document_id, pdf_sha256=document.pdf_sha256,
            extraction_revision="r1", pipeline_version="pipe", schema_version="schema")
        data = dict(modality="text", ownership=dict(workspace_id="w", paper_id=paper,
            document_id=document.document_id), pdf_sha256=document.pdf_sha256, extraction_revision="r1",
            pipeline_version="pipe", schema_version="schema", page_number=None, regions=(),
            extraction=ExtractionState(status="partial"), original_text=f"source for {paper}",
            extraction_origin="synthetic")
        evidence = TextEvidence(evidence_id=canonical_evidence_id(document.document_id,
            document.pdf_sha256, "r1", data), **data)
        repo.publish_snapshot("w", snapshot.snapshot_id, EvidenceCollection(evidence=(evidence,)))
        sources[paper] = (document, snapshot, evidence)
    return repo, sources


def _binding(paper, source, *, snapshot=None, config_id=None):
    document, completed, _ = source
    snap = snapshot or completed
    return ResearchIndexBinding(workspace_id="w", paper_id=paper, document_id=document.document_id,
        snapshot_id=snap.snapshot_id, index_id=f"index-{paper}", config_id=config_id or "a" * 64,
        pdf_sha256=document.pdf_sha256, extraction_revision=snap.extraction_revision,
        pipeline_version=snap.pipeline_version, schema_version=snap.schema_version)


def _hit(evidence, rank=1, score=0.75):
    return ResolvedEvidenceHit(EvidenceRetrievalHit(evidence.evidence_id, rank, score), evidence)


def _request(bindings, papers=None):
    selected = papers or tuple(binding.paper_id for binding in bindings)
    return ResearchRetrievalRequest(scope=ResearchScope(workspace_id="w", paper_ids=selected),
        query_text="find evidence", index_bindings=tuple(bindings), top_k_per_paper=3,
        ranking_policy=RankingPolicy.QUERY_AWARE)


def test_adapts_authoritative_hits_preserving_priority_score_and_index_binding(tmp_path):
    repo, sources = _repository(tmp_path)
    binding = _binding("p1", sources["p1"])
    search = FakeSearch({"p1": (_hit(sources["p1"][2], score=0.8),)}, repo)

    result = retrieve_research_candidates(repo, search, _request((binding,)))

    assert result.status == "hits"
    assert result.candidates[0].candidate.evidence_id == sources["p1"][2].evidence_id
    assert result.candidates[0].candidate_priority == 1
    assert result.candidates[0].cosine_similarity == 0.8
    assert result.candidates[0].index_binding.index_id == "index-p1"
    assert search.calls == [("w", "find evidence", 3, ("p1",), "index-p1", RankingPolicy.QUERY_AWARE)]


def test_empty_search_is_distinct_from_integrity_failure(tmp_path):
    repo, sources = _repository(tmp_path)
    search = FakeSearch({}, repo)
    result = retrieve_research_candidates(repo, search, _request((_binding("p1", sources["p1"]),)))
    assert result.status == "empty"
    assert result.candidates == ()


def test_foreign_scope_and_stale_snapshot_rejected_before_search(tmp_path):
    repo, sources = _repository(tmp_path)
    search = FakeSearch({}, repo)
    foreign = _binding("p1", sources["p1"]).model_copy(update={"workspace_id": "other"})
    with pytest.raises(ResearchRetrievalIntegrityError, match="outside selected"):
        retrieve_research_candidates(repo, search, _request((foreign,)))
    assert search.calls == []

    doc, _, _ = sources["p1"]
    stale = _binding("p1", sources["p1"])
    newer = repo.create_snapshot("w", doc.document_id, pdf_sha256=doc.pdf_sha256,
        extraction_revision="r2", pipeline_version="pipe", schema_version="schema")
    repo.publish_snapshot("w", newer.snapshot_id, EvidenceCollection(evidence=()))
    with pytest.raises(ResearchRetrievalIntegrityError, match="snapshot"):
        retrieve_research_candidates(repo, search, _request((stale,)))
    assert search.calls == []
    assert search.embed_calls == []


def test_incompatible_index_config_and_forged_hit_rejected(tmp_path):
    repo, sources = _repository(tmp_path)
    binding = _binding("p1", sources["p1"], config_id="b" * 64)
    search = FakeSearch({}, repo)
    with pytest.raises(ResearchRetrievalIntegrityError, match="configuration"):
        retrieve_research_candidates(repo, search, _request((binding,)))
    assert search.calls == []

    forged = sources["p1"][2].model_copy(update={"original_text": "altered"})
    search = FakeSearch({"p1": (_hit(forged),)}, repo)
    with pytest.raises(ResearchRetrievalIntegrityError, match="invalid or incompatible"):
        retrieve_research_candidates(repo, search, _request((_binding("p1", sources["p1"]),)))


def test_multi_paper_results_keep_caller_paper_priority(tmp_path):
    repo, sources = _repository(tmp_path, ("p1", "p2"))
    bindings = (_binding("p2", sources["p2"]), _binding("p1", sources["p1"]))
    search = FakeSearch({"p1": (_hit(sources["p1"][2]),), "p2": (_hit(sources["p2"][2]),)}, repo)
    result = retrieve_research_candidates(repo, search, _request(bindings, ("p2", "p1")))
    assert [item.candidate.paper_id for item in result.candidates] == ["p2", "p1"]
    assert [item.candidate_priority for item in result.candidates] == [1, 2]

