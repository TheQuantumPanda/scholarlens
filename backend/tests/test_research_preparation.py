from pathlib import Path

import pytest
from pydantic import ValidationError

from scholarlens.core.evidence import (
    EvidenceCollection,
    ExtractionState,
    Ownership,
    TableCell,
    TableEvidence,
    TextEvidence,
    canonical_evidence_id,
)
from scholarlens.core.research_evidence import AssemblyRequirements, CapacityLimits, ResearchScope
from scholarlens.core.research_retrieval import (
    ResearchIndexBinding,
    ResearchRetrievalIntegrityError,
    ResearchRetrievalRequest,
    SupplementaryRetrievalPlan,
    orchestrate_research_retrieval,
    prepare_research_operation,
)
from scholarlens.core.retrieval import EmbeddingConfiguration, EmbeddingOutput, RankingPolicy
from scholarlens.embedding import LocalEmbeddingService
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever

from test_research_orchestration import FakeEmbedder, _config, _request, _system


_LIMITS = CapacityLimits(max_evidence_objects=30, max_representations=60, max_content_bytes=2_000_000)


def test_supplementary_retrieval_is_single_bounded_pass_deduplicated_and_capacity_reported(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path)
    request = _request(bindings, task="general_qa", top_k=1)
    plan = SupplementaryRetrievalPlan(query_key="query", query_text="find evidence", target_paper_ids=("p2",),
        trigger="retrieval_gap", max_candidates=1, ranking_policy=RankingPolicy.PAPER_SCOPED)
    observed_policies = []
    original_query_indexes = service.retriever.query_indexes

    def record_policy(*args, **kwargs):
        observed_policies.append(kwargs["ranking_policy"])
        return original_query_indexes(*args, **kwargs)

    service.retriever.query_indexes = record_policy
    prepared = prepare_research_operation(repo, service, request, AssemblyRequirements(),
        CapacityLimits(max_evidence_objects=1, max_representations=10, max_content_bytes=100_000),
        supplementary_plan=plan)
    assert prepared.supplementary_outcome.status == "performed_hits"
    assert prepared.supplementary_outcome.reasons == ("retrieval_gap:query:p2",)
    assert prepared.supplementary_retrieval.result.status == "hits"
    assert len(prepared.supplementary_outcome.candidate_ids) <= plan.max_candidates
    assert len(prepared.query_candidate_pools) == 3  # both initial papers plus the targeted supplementary paper
    assert observed_policies == [RankingPolicy.QUERY_AWARE, RankingPolicy.PAPER_SCOPED]
    assert len(embedder.query_calls) == 1  # same query vector reused for the supplementary pass
    assert len(prepared.candidate_priority) == 2
    assert len(set(prepared.candidate_priority)) == 2
    assert prepared.manifest.capacity_exclusions
    assert prepared.manifest.candidate_priority == prepared.candidate_priority
    assert [item.paper_id for item in prepared.initial_retrieval.coverage if item.status == "empty"] == ["p2"]


def test_structured_analysis_keeps_eleven_independent_field_pools_and_deduplicates_sources(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path, ("p1",))
    prepared = prepare_research_operation(repo, service, _request(bindings, task="structured_analysis", top_k=1),
        AssemblyRequirements(), _LIMITS)
    assert len(prepared.initial_retrieval.query_results) == 11
    assert len(prepared.query_candidate_pools) == 11
    assert all(len(pool.evidence_ids) == 1 for pool in prepared.query_candidate_pools)
    assert len(prepared.candidate_priority) == 1
    assert prepared.manifest.candidate_priority == prepared.candidate_priority
    assert len(embedder.query_calls) == 11


def test_empty_retrieval_is_not_capacity_or_scientific_insufficiency(tmp_path):
    repo, service, _, bindings, _ = _system(tmp_path, ("p1",))

    class EmptySearch:
        def __getattr__(self, name):
            return getattr(service, name)

        def query_with_vector(self, *args, **kwargs):
            return ()

    prepared = prepare_research_operation(repo, EmptySearch(), _request(bindings),
        AssemblyRequirements(), _LIMITS)
    assert prepared.status == "empty_retrieval"
    assert prepared.manifest is None
    assert prepared.initial_retrieval.query_results[0].result.status == "empty"
    assert prepared.capacity_exclusions == ()


def test_empty_initial_retrieval_representation_gap_does_not_assert_or_supplement(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path, ("p1",))

    class EmptySearch:
        def __getattr__(self, name):
            return getattr(service, name)

        def query_with_vector(self, *args, **kwargs):
            return ()

    plan = SupplementaryRetrievalPlan(query_key="query", query_text="find table", target_paper_ids=("p1",),
        trigger="representation_gap", required_representation="table_cells", max_candidates=1)
    prepared = prepare_research_operation(repo, EmptySearch(), _request(bindings),
        AssemblyRequirements(), _LIMITS, supplementary_plan=plan)
    assert prepared.status == "empty_retrieval"
    assert prepared.supplementary_outcome.status == "not_triggered"
    assert prepared.supplementary_retrieval is None
    assert embedder.query_calls == ["find evidence"]


def test_supplementary_query_key_is_rejected_before_embedding(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path, ("p1",))
    plan = SupplementaryRetrievalPlan(query_key="unknown-field", query_text="find more", target_paper_ids=("p1",),
        trigger="retrieval_gap", max_candidates=1)
    with pytest.raises(ValueError, match="existing initial retrieval query"):
        prepare_research_operation(repo, service, _request(bindings, task="structured_analysis"),
            AssemblyRequirements(), _LIMITS, supplementary_plan=plan)
    assert embedder.query_calls == []


def test_supplementary_preflight_rejects_invalidated_index_before_vector_reuse(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path)

    class InvalidatingSearch:
        def __getattr__(self, name):
            return getattr(service, name)

        def query_with_vector(self, *args, **kwargs):
            hits = service.query_with_vector(*args, **kwargs)
            with repo.database.transaction() as db:
                db.execute("UPDATE retrieval_indexes SET state='building' WHERE workspace_id='w' AND index_id=?",
                           (bindings[1].index_id,))
            return hits

    plan = SupplementaryRetrievalPlan(query_key="query", query_text="find evidence", target_paper_ids=("p2",),
        trigger="retrieval_gap", max_candidates=1)
    with pytest.raises(ResearchRetrievalIntegrityError, match="persisted ownership"):
        prepare_research_operation(repo, InvalidatingSearch(), _request(bindings, top_k=1),
            AssemblyRequirements(), _LIMITS, supplementary_plan=plan)
    assert embedder.query_calls == ["find evidence"]  # no second embed; cached vector was not reused


def test_supplementary_preflight_preserves_operation_configuration_identity(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path)

    class ReconfiguringSearch:
        def __getattr__(self, name):
            return getattr(service, name)

        def query_with_vector(self, *args, **kwargs):
            hits = service.query_with_vector(*args, **kwargs)
            embedder.configuration = _config("changed-after-initial-retrieval")
            return hits

    plan = SupplementaryRetrievalPlan(query_key="query", query_text="new supplement vector", target_paper_ids=("p2",),
        trigger="retrieval_gap", max_candidates=1)
    with pytest.raises(ResearchRetrievalIntegrityError, match="configuration changed"):
        prepare_research_operation(repo, ReconfiguringSearch(), _request(bindings, top_k=1),
            AssemblyRequirements(), _LIMITS, supplementary_plan=plan)
    assert embedder.query_calls == ["find evidence"]


def test_unavailable_representation_plan_uses_only_real_6a1_exclusion_codes():
    with pytest.raises(ValidationError):
        SupplementaryRetrievalPlan(query_key="query", query_text="find text", target_paper_ids=("p1",),
            trigger="representation_gap", required_representation="text")


def test_supplementary_plan_is_recorded_but_not_run_without_matching_gap(tmp_path):
    repo, service, embedder, bindings, _ = _system(tmp_path, ("p1",))
    plan = SupplementaryRetrievalPlan(query_key="query", query_text="different query", target_paper_ids=("p1",),
        trigger="retrieval_gap", max_candidates=1)
    prepared = prepare_research_operation(repo, service, _request(bindings, top_k=1),
        AssemblyRequirements(), _LIMITS, supplementary_plan=plan)
    assert prepared.supplementary_retrieval is None
    assert prepared.supplementary_outcome.status == "not_triggered"
    assert prepared.supplementary_outcome.reasons == ("requested_gap_not_observed",)
    assert embedder.query_calls == ["find evidence"]


def test_representation_gap_supplement_preserves_initial_candidate_and_real_image(tmp_path):
    repo = LocalRepository(SQLiteDatabase(tmp_path / "state.sqlite"), AssetStore(tmp_path / "assets"))
    repo.initialize()
    repo.create_workspace("w")
    doc = repo.register_pdf("w", paper_id="p1", source_filename="p1.pdf", pdf_bytes=b"%PDF-1.4\nvisual")
    snapshot = repo.create_snapshot("w", doc.document_id, pdf_sha256=doc.pdf_sha256,
        extraction_revision="r1", pipeline_version="pipe", schema_version="schema")
    png = (Path(__file__).parent / "fixtures" / "phase4a1" / "chart.png").read_bytes()
    staged = repo.stage_snapshot_asset("w", snapshot.snapshot_id, png, role="visual_crop", media_type="image/png")
    common = dict(ownership=Ownership(workspace_id="w", paper_id="p1", document_id=doc.document_id),
        pdf_sha256=doc.pdf_sha256, extraction_revision="r1", pipeline_version="pipe", schema_version="schema",
        page_number=None, regions=(), extraction=ExtractionState(status="partial"))
    no_crop_data = dict(modality="table", **common, crop=None, cells=(TableCell(row=0, column=0, text="42"),),
        structure_state="incomplete", caption_label="Table 1")
    no_crop = TableEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "r1", no_crop_data), **no_crop_data)
    crop_data = dict(modality="table", **common, crop=staged.reference,
        cells=(TableCell(row=0, column=0, text="43"),), structure_state="incomplete", caption_label="Table 2")
    crop_figure = TableEvidence(evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, "r1", crop_data), **crop_data)
    repo.publish_snapshot("w", snapshot.snapshot_id, EvidenceCollection(evidence=(no_crop, crop_figure)), staged_assets=(staged,))

    class VisualEmbedder(FakeEmbedder):
        def embed_inputs(self, inputs):
            return tuple(EmbeddingOutput(item.evidence_id, item.representation_id, item.input_sha256,
                (1.0, 0.0) if item.evidence_id == no_crop.evidence_id else (0.0, 1.0)) for item in inputs)

        def embed_query(self, query):
            self.query_calls.append(query)
            return (1.0, 0.0) if query == "initial" else (0.0, 1.0)

    cfg = _config()
    embedder = VisualEmbedder(cfg)
    service = LocalEmbeddingService(repo, SQLiteEvidenceRetriever(repo), embedder)
    indexed = service.index_document("w", doc.document_id, index_id="visual-index")
    binding = ResearchIndexBinding(workspace_id="w", paper_id="p1", document_id=doc.document_id,
        snapshot_id=snapshot.snapshot_id, index_id=indexed.index_id, config_id=cfg.identity,
        pdf_sha256=doc.pdf_sha256, extraction_revision="r1", pipeline_version="pipe", schema_version="schema")
    request = ResearchRetrievalRequest(scope=ResearchScope(workspace_id="w", paper_ids=("p1",)),
        query_text="initial", index_bindings=(binding,), top_k_per_paper=1)
    plan = SupplementaryRetrievalPlan(query_key="query", query_text="find figure image", target_paper_ids=("p1",),
        trigger="representation_gap", required_representation="table_crop", max_candidates=1)
    prepared = prepare_research_operation(repo, service, request,
        AssemblyRequirements(table_mode="both"), _LIMITS, supplementary_plan=plan)

    assert prepared.supplementary_outcome.status == "performed_hits"
    assert prepared.supplementary_outcome.reasons[0].startswith("representation_gap:table_crop:p1:")
    assert prepared.manifest.candidate_priority == (no_crop.evidence_id, crop_figure.evidence_id)
    assert any("unavailable_required_representation:table_crop" in reason
               for reason in prepared.representation_exclusions)
    image = next(rep for rep in prepared.manifest.representations if rep.modality == "image")
    assert image.asset_id == staged.asset_id
    assert image.asset_bytes == png
