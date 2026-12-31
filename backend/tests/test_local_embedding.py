"""Offline deterministic tests for Phase 5C.2 representation planning, worker IPC and indexing."""
from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import sys
import time
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scholarlens.core.evidence import (
    AssetReference,
    BoundingBox,
    CaptionRelationship,
    EvidenceCollection,
    ExtractionIssue,
    ExtractionState,
    FigureEvidence,
    Ownership,
    PageGeometry,
    SourceRegion,
    TableCell,
    TableEvidence,
    TextEvidence,
    canonical_evidence_id,
)
from scholarlens.core.models import RetrievalResult
from scholarlens.core.retrieval import EmbeddingConfiguration, EmbeddingInput, EmbeddingOutput
from scholarlens.core.inference import (CaptionContext, EvidenceImage, EvidenceTable, InferenceSettings,
    serialize_text_only_manifest_request)
from scholarlens.core.research_evidence import (AssemblyRequirements, CapacityLimits, EvidenceCandidate, ResearchScope,
    TEXT_ONLY_ASSEMBLY_REQUIREMENTS,
    assemble_representations, prepare_manifest, resolve_candidates)
from scholarlens.embedding import (
    EmbeddingInputValidationError,
    EmbeddingResourceError,
    EmbeddingRuntimeError,
    LocalEmbeddingService,
    QwenEmbeddingAdapter,
    QwenRuntimeConfig,
    TEXT_ONLY_POLICY_VERSION,
    plan_document_representations,
)
from scholarlens.storage import (
    AssetIntegrityError,
    AssetStore,
    LocalRepository,
    OwnershipError,
    PersistenceValidationError,
    SQLiteDatabase,
)
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever
from test_storage import begin, make_pdf, text_evidence


def make_png(width: int = 8, height: int = 8, rgb: tuple[int, int, int] = (200, 120, 40)) -> bytes:
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def stage_crop(repo: LocalRepository, workspace: str, snapshot_id: str, png_bytes: bytes) -> tuple[Any, AssetReference]:
    digest = hashlib.sha256(png_bytes).hexdigest()
    staged = repo.stage_snapshot_asset(
        workspace,
        snapshot_id,
        png_bytes,
        role="visual_crop",
        media_type="image/png",
        expected_sha256=digest,
    )
    return staged, AssetReference(asset_id=staged.asset_id, content_sha256=digest, media_type="image/png")


def make_table(
    document,
    snapshot,
    *,
    crop: AssetReference | None = None,
    cells: tuple[TableCell, ...] = (),
    structure_state: str = "incomplete",
    status: str = "partial",
    caption_label: str | None = "Table 1",
) -> TableEvidence:
    region = SourceRegion(
        geometry=PageGeometry(page_number=1, width_points=300, height_points=400),
        bbox=BoundingBox(x0=10, y0=10, x1=200, y1=180),
        boundary_accuracy="parser_detected",
    )
    data = {
        "modality": "table",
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
        "regions": (region,),
        "extraction": ExtractionState(status=status),
        "crop": crop,
        "cells": cells,
        "structure_state": structure_state,
        "caption_label": caption_label,
    }
    identity = canonical_evidence_id(document.document_id, document.pdf_sha256, snapshot.extraction_revision, data)
    return TableEvidence(evidence_id=identity, **data)


def make_figure(
    document,
    snapshot,
    *,
    crop: AssetReference | None,
    status: str = "complete",
    caption_label: str | None = "Figure 1",
) -> FigureEvidence:
    region = (
        (
            SourceRegion(
                geometry=PageGeometry(page_number=1, width_points=300, height_points=400),
                bbox=BoundingBox(x0=20, y0=20, x1=150, y1=150),
                boundary_accuracy="parser_detected",
            ),
        )
        if status != "failed"
        else ()
    )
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
        "regions": region,
        "extraction": ExtractionState(status=status),
        "crop": crop,
        "category": "chart" if status != "failed" else None,
        "caption_label": caption_label,
    }
    identity = canonical_evidence_id(document.document_id, document.pdf_sha256, snapshot.extraction_revision, data)
    return FigureEvidence(evidence_id=identity, **data)


def fake_config(*, device: str = "cpu", dimension: int = 4, revision: str = "rev-1") -> EmbeddingConfiguration:
    return EmbeddingConfiguration(
        model_id="fake-qwen",
        revision=revision,
        runtime="fake-runtime",
        implementation_version="1",
        device=device,
        quantization="bnb-nf4-double",
        compute_dtype="float32" if device == "cpu" else "bfloat16",
        dimension=dimension,
        normalized=True,
        preprocessing="fake-preproc",
        instruction="doc=Represent.|query=Retrieve.",
        pooling="last-attended-token-fp32-l2",
        evidence_representation="canonical-multimodal-v1",
    )


class FakeMultimodalEmbedder:
    """Deterministic keyword-scoring fake embedder for offline integration tests."""

    def __init__(self, *, cfg: EmbeddingConfiguration | None = None) -> None:
        self._cfg = cfg or fake_config()
        self.embed_calls: list[tuple[EmbeddingInput, ...]] = []
        self.query_calls: list[str] = []
        self.on_embed = None
        self.closed = False

    @property
    def configuration(self) -> EmbeddingConfiguration:
        return self._cfg

    @property
    def runtime_manifest(self) -> dict[str, Any]:
        return {"runtime": "fake", "device": self._cfg.device}

    @staticmethod
    def _encode(text: str | None, has_image: bool, dim: int) -> tuple[float, ...]:
        lower = (text or "").lower()
        scores = [
            2.0 if "accuracy" in lower or "resnet" in lower else 0.1,
            2.0 if "architecture" in lower or "diagram" in lower else 0.1,
            2.0 if has_image else 0.1,
            2.0 if "table" in lower or "loss" in lower else 0.1,
        ]
        vec = (scores + [0.1] * dim)[:dim]
        norm = math.sqrt(sum(v * v for v in vec))
        return tuple(v / norm for v in vec)

    def embed_inputs(self, inputs: tuple[EmbeddingInput, ...] | list[EmbeddingInput]) -> tuple[EmbeddingOutput, ...]:
        self.embed_calls.append(tuple(inputs))
        if self.on_embed is not None:
            self.on_embed(inputs)
        return tuple(
            EmbeddingOutput(
                evidence_id=item.evidence_id,
                representation_id=item.representation_id,
                input_sha256=item.input_sha256,
                vector=self._encode(item.text, item.image_path is not None, self._cfg.dimension),
            )
            for item in inputs
        )

    def embed_query(self, query: str) -> tuple[float, ...]:
        self.query_calls.append(query)
        return self._encode(query, "figure" in query.lower() or "diagram" in query.lower(), self._cfg.dimension)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def env(tmp_path):
    db_path = tmp_path / "state.sqlite3"
    asset_root = tmp_path / "assets"
    repo = LocalRepository(SQLiteDatabase(db_path), AssetStore(asset_root))
    repo.initialize()
    repo.create_workspace("w")
    return repo, SQLiteEvidenceRetriever(repo), db_path, asset_root


def test_app_import_does_not_load_ml_runtime(tmp_path):
    probe = (
        "import json, sys\n"
        "import scholarlens.app\n"
        "import scholarlens.embedding\n"
        "from pathlib import Path\n"
        "from scholarlens.embedding import QwenEmbeddingAdapter, QwenRuntimeConfig\n"
        "cfg = QwenRuntimeConfig(python_executable=Path('/nonexistent/python'), model_dir=Path('/nonexistent/model'))\n"
        "adapter = QwenEmbeddingAdapter(cfg)\n"
        "loaded = sorted(m for m in ('torch', 'transformers', 'bitsandbytes', 'qwen_vl_utils', 'PIL') if m in sys.modules)\n"
        "print(json.dumps({'loaded': loaded, 'identity_len': len(adapter.recorded_configuration.identity)}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    result = json.loads(proc.stdout)
    assert result["loaded"] == []
    assert result["identity_len"] == 64


def test_representation_planning_captions_exclusions_and_distinction(env):
    repo, _, _, _ = env
    doc = repo.register_pdf("w", paper_id="paper-1", source_filename="paper.pdf", pdf_bytes=make_pdf("paper"))
    snap = begin(repo, doc)

    staged_tbl, tbl_crop = stage_crop(repo, "w", snap.snapshot_id, make_png(10, 10, (10, 20, 30)))
    staged_fig, fig_crop = stage_crop(repo, "w", snap.snapshot_id, make_png(12, 12, (40, 50, 60)))

    partial_text = text_evidence(doc, snap, text="Partial note about residual blocks.", status="partial", page=1)
    cap_fig_accepted = text_evidence(doc, snap, text="Figure 1: Residual block diagram.", status="complete", page=1)
    cap_unresolved = text_evidence(doc, snap, text="Figure 4: Contaminated training curve caption.", status="complete", page=1)
    cap_rejected = text_evidence(doc, snap, text="Table 1: Rejected caption candidate.", status="complete", page=1)
    blank_text = text_evidence(doc, snap, text="   ", status="partial", page=1)
    failed_text = text_evidence(doc, snap, text="", status="failed", page=1)

    table = make_table(
        doc,
        snap,
        crop=tbl_crop,
        cells=(
            TableCell(row=0, column=0, text="Model", is_header=True),
            TableCell(row=0, column=1, text="Top-1 Error", is_header=True, column_span=2),
            TableCell(row=1, column=0, text="ResNet-34"),
            TableCell(row=1, column=1, text="25.03", row_span=1),
        ),
        structure_state="incomplete",
        status="partial",
    )
    figure_with_caption = make_figure(doc, snap, crop=fig_crop, status="complete")
    figure_no_crop = make_figure(doc, snap, crop=None, status="partial")
    table_unusable = make_table(doc, snap, crop=None, cells=(), structure_state="missing", status="partial")

    collection = EvidenceCollection(
        evidence=(
            partial_text,
            cap_fig_accepted,
            cap_unresolved,
            cap_rejected,
            blank_text,
            failed_text,
            table,
            figure_with_caption,
            figure_no_crop,
            table_unusable,
        ),
        relationships=(
            CaptionRelationship(
                source_evidence_id=cap_fig_accepted.evidence_id,
                target_evidence_id=figure_with_caption.evidence_id,
                origin="parser",
                validation="accepted",
                application_confirmed=True,
                caption_label="Figure 1",
            ),
            CaptionRelationship(
                source_evidence_id=cap_unresolved.evidence_id,
                target_evidence_id=table.evidence_id,
                origin="parser",
                validation="unresolved",
                application_confirmed=False,
                caption_label="Figure 4",
            ),
            CaptionRelationship(
                source_evidence_id=cap_rejected.evidence_id,
                target_evidence_id=table.evidence_id,
                origin="parser",
                validation="rejected",
                application_confirmed=False,
                caption_label="Table 1",
            ),
        ),
    )
    repo.publish_snapshot("w", snap.snapshot_id, collection, staged_assets=(staged_tbl, staged_fig))
    completed = repo.latest_completed("w", doc.document_id)
    plan = plan_document_representations(repo, completed)

    expected_ids = {item.evidence_id for item in plan.coverage.expected}
    excluded_reasons = {item.evidence_id: item.reason for item in plan.coverage.excluded}
    assert expected_ids == {
        partial_text.evidence_id,
        cap_fig_accepted.evidence_id,
        cap_unresolved.evidence_id,
        cap_rejected.evidence_id,
        table.evidence_id,
        figure_with_caption.evidence_id,
    }
    assert excluded_reasons == {
        blank_text.evidence_id: "empty_text",
        failed_text.evidence_id: "failed_extraction",
        figure_no_crop.evidence_id: "missing_visual_crop",
        table_unusable.evidence_id: "unusable_table_no_cells_or_crop",
    }

    by_eid = {item.embedding_input.evidence_id: item for item in plan.items}
    tbl_item = by_eid[table.evidence_id]
    assert tbl_item.provenance.representation_kind == "table_cells_and_crop"
    assert tbl_item.embedding_input.image_path is not None
    assert tbl_item.embedding_input.image_sha256 == tbl_crop.content_sha256
    assert "unverified_parser_cells" in tbl_item.embedding_input.text
    assert "[r0,c1,rs=1,cs=2,header=1] Top-1 Error" in tbl_item.embedding_input.text
    assert "[r1,c0,rs=1,cs=1,header=0] ResNet-34" in tbl_item.embedding_input.text
    # Unresolved/rejected captions (like contaminated Figure 4) must NEVER appear.
    assert "Figure 4" not in tbl_item.embedding_input.text
    assert "Rejected caption candidate" not in tbl_item.embedding_input.text
    assert tbl_item.provenance.caption_evidence_ids == ()

    fig_item = by_eid[figure_with_caption.evidence_id]
    assert fig_item.provenance.representation_kind == "figure_crop_and_caption"
    assert fig_item.embedding_input.text == "Figure 1: Residual block diagram."
    assert fig_item.provenance.caption_evidence_ids == (cap_fig_accepted.evidence_id,)

    # Representation identity distinguishes table serializations, crops and captions in a new document.
    doc2 = repo.register_pdf("w", paper_id="paper-2", source_filename="p2.pdf", pdf_bytes=make_pdf("paper2"))
    snap2 = begin(repo, doc2)
    table_no_crop = make_table(
        doc2,
        snap2,
        crop=None,
        cells=table.cells,
        structure_state="incomplete",
        status="partial",
    )
    fig_without_caption = make_figure(
        doc2,
        snap2,
        crop=stage_crop(repo, "w", snap2.snapshot_id, make_png(12, 12, (40, 50, 60)))[1],
        status="complete",
    )
    # Stage and publish doc2 properly.
    snap2b = begin(repo, doc2)
    staged_fig2, fig_crop2 = stage_crop(repo, "w", snap2b.snapshot_id, make_png(12, 12, (40, 50, 60)))
    table_no_crop2 = make_table(doc2, snap2b, crop=None, cells=table.cells, structure_state="incomplete", status="partial")
    fig_without_caption2 = make_figure(doc2, snap2b, crop=fig_crop2, status="complete")
    repo.publish_snapshot(
        "w",
        snap2b.snapshot_id,
        EvidenceCollection(evidence=(table_no_crop2, fig_without_caption2)),
        staged_assets=(staged_fig2,),
    )
    plan2 = plan_document_representations(repo, repo.latest_completed("w", doc2.document_id))
    by_eid2 = {item.embedding_input.evidence_id: item for item in plan2.items}
    assert by_eid2[table_no_crop2.evidence_id].provenance.representation_kind == "table_cells_only"
    assert (
        by_eid2[table_no_crop2.evidence_id].embedding_input.representation_id
        != tbl_item.embedding_input.representation_id
    )
    assert by_eid2[fig_without_caption2.evidence_id].provenance.representation_kind == "figure_crop_only"
    assert by_eid2[fig_without_caption2.evidence_id].embedding_input.text is None
    assert (
        by_eid2[fig_without_caption2.evidence_id].embedding_input.representation_id
        != fig_item.embedding_input.representation_id
    )


def test_missing_or_corrupt_crop_fails_closed_unlike_absent_crop(env):
    repo, _, _, _ = env
    doc = repo.register_pdf("w", paper_id="paper-1", source_filename="paper.pdf", pdf_bytes=make_pdf("paper"))
    snap = begin(repo, doc)
    staged_fig, fig_crop = stage_crop(repo, "w", snap.snapshot_id, make_png(8, 8))
    fig = make_figure(doc, snap, crop=fig_crop)
    repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=(fig,)), staged_assets=(staged_fig,))

    asset_path = repo.resolve_snapshot_asset("w", snap.snapshot_id, fig_crop)
    asset_path.write_bytes(b"corrupted")
    with pytest.raises(AssetIntegrityError):
        repo.latest_completed("w", doc.document_id)


def test_oversized_input_rejected_without_truncation(env):
    repo, retriever, _, _ = env
    doc = repo.register_pdf("w", paper_id="paper-1", source_filename="paper.pdf", pdf_bytes=make_pdf("paper"))
    snap = begin(repo, doc)
    item = text_evidence(doc, snap, text="word " * 50)
    repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=(item,)))
    service = LocalEmbeddingService(repo, retriever, FakeMultimodalEmbedder(), max_text_chars=20)
    with pytest.raises(EmbeddingInputValidationError):
        service.index_document("w", doc.document_id)
    with pytest.raises(EmbeddingInputValidationError):
        service.query("w", "x" * 21)
    with pytest.raises(EmbeddingInputValidationError):
        service.query("w", "   ")


def test_runtime_output_mismatches_and_failed_batch_preserve_prior_index(env):
    repo, retriever, _, _ = env
    doc = repo.register_pdf("w", paper_id="paper-1", source_filename="paper.pdf", pdf_bytes=make_pdf("paper"))
    snap = begin(repo, doc)
    e1 = text_evidence(doc, snap, text="accuracy on benchmark A")
    e2 = text_evidence(doc, snap, text="architecture diagram description")
    repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=(e1, e2)))

    good_embedder = FakeMultimodalEmbedder()
    service = LocalEmbeddingService(repo, retriever, good_embedder)
    first = service.index_document("w", doc.document_id, index_id="baseline", batch_size=1)
    assert first.indexed_count == 2
    assert len(good_embedder.embed_calls) == 2

    class BadCountEmbedder(FakeMultimodalEmbedder):
        def embed_inputs(self, inputs):
            return super().embed_inputs(inputs)[:1]

    with pytest.raises(EmbeddingRuntimeError, match="vectors"):
        LocalEmbeddingService(repo, retriever, BadCountEmbedder()).index_document("w", doc.document_id, index_id="bad")

    class SwappedOrderEmbedder(FakeMultimodalEmbedder):
        def embed_inputs(self, inputs):
            res = super().embed_inputs(inputs)
            return (res[1], res[0])

    with pytest.raises(EmbeddingRuntimeError, match="identity or order"):
        LocalEmbeddingService(repo, retriever, SwappedOrderEmbedder()).index_document("w", doc.document_id, index_id="bad")

    class BadNormEmbedder(FakeMultimodalEmbedder):
        def embed_inputs(self, inputs):
            res = super().embed_inputs(inputs)
            return tuple(replace(out, vector=(0.5, 0.5, 0.0, 0.0)) for out in res)

    with pytest.raises(EmbeddingRuntimeError, match="unit normalization"):
        LocalEmbeddingService(repo, retriever, BadNormEmbedder()).index_document("w", doc.document_id, index_id="bad")

    class NonfiniteEmbedder(FakeMultimodalEmbedder):
        def embed_inputs(self, inputs):
            res = super().embed_inputs(inputs)
            return tuple(replace(out, vector=(float("nan"), 1.0, 0.0, 0.0)) for out in res)

    with pytest.raises(EmbeddingRuntimeError, match="nonfinite"):
        LocalEmbeddingService(repo, retriever, NonfiniteEmbedder()).index_document("w", doc.document_id, index_id="bad")

    class FailingSecondBatchEmbedder(FakeMultimodalEmbedder):
        def embed_inputs(self, inputs):
            res = super().embed_inputs(inputs)
            if len(self.embed_calls) == 2:
                raise EmbeddingRuntimeError("worker crashed on batch 2")
            return res

    with pytest.raises(EmbeddingRuntimeError, match="batch 2"):
        LocalEmbeddingService(repo, retriever, FailingSecondBatchEmbedder()).index_document(
            "w", doc.document_id, index_id="replacement", batch_size=1
        )

    # Prior valid index remains intact and queryable after all failed builds.
    hits = service.query("w", "benchmark accuracy")
    assert [h.evidence.evidence_id for h in hits] == [e1.evidence_id, e2.evidence_id]


def test_stale_publication_rejected_when_snapshot_changes_during_inference(env):
    repo, retriever, _, _ = env
    doc = repo.register_pdf("w", paper_id="paper-1", source_filename="paper.pdf", pdf_bytes=make_pdf("paper"))
    snap1 = begin(repo, doc, revision="rev-1")
    e1 = text_evidence(doc, snap1, text="original version")
    repo.publish_snapshot("w", snap1.snapshot_id, EvidenceCollection(evidence=(e1,)))

    embedder = FakeMultimodalEmbedder()

    def advance_snapshot(_inputs):
        # Proves no SQLite write transaction is held open during model inference.
        snap2 = begin(repo, doc, revision="rev-2")
        e2 = text_evidence(doc, snap2, text="newer version")
        repo.publish_snapshot("w", snap2.snapshot_id, EvidenceCollection(evidence=(e2,)))

    embedder.on_embed = advance_snapshot
    service = LocalEmbeddingService(repo, retriever, embedder)
    with pytest.raises(OwnershipError, match="not current"):
        service.index_document("w", doc.document_id, index_id="stale-attempt")

    with repo.database.connection() as db:
        assert db.execute("SELECT count(*) FROM retrieval_indexes WHERE index_id='stale-attempt'").fetchone()[0] == 0


def test_end_to_end_index_reopen_provenance_and_config_separation(env):
    repo, retriever, db_path, asset_root = env
    doc = repo.register_pdf("w", paper_id="paper-1", source_filename="paper.pdf", pdf_bytes=make_pdf("paper"))
    snap = begin(repo, doc)
    staged_fig, fig_crop = stage_crop(repo, "w", snap.snapshot_id, make_png(16, 16, (10, 80, 140)))
    txt = text_evidence(doc, snap, text="Top-1 accuracy of ResNet-34 is 25.03%.")
    fig = make_figure(doc, snap, crop=fig_crop)
    cap = text_evidence(doc, snap, text="Figure 1: ResNet residual architecture diagram.")
    failed = make_figure(doc, snap, crop=None, status="failed")
    collection = EvidenceCollection(
        evidence=(txt, fig, cap, failed),
        relationships=(
            CaptionRelationship(
                source_evidence_id=cap.evidence_id,
                target_evidence_id=fig.evidence_id,
                origin="parser",
                validation="accepted",
                application_confirmed=True,
                caption_label="Figure 1",
            ),
        ),
    )
    repo.publish_snapshot("w", snap.snapshot_id, collection, staged_assets=(staged_fig,))

    cpu_embedder = FakeMultimodalEmbedder(cfg=fake_config(device="cpu"))
    service = LocalEmbeddingService(repo, retriever, cpu_embedder)
    outcome = service.index_document("w", doc.document_id)
    assert outcome.indexed_count == 3
    assert outcome.excluded_count == 1

    # Reopen repository from disk and query.
    reopened = LocalRepository(SQLiteDatabase(db_path), AssetStore(asset_root))
    reopened.initialize()
    reopened_retriever = SQLiteEvidenceRetriever(reopened)
    reopened_service = LocalEmbeddingService(reopened, reopened_retriever, FakeMultimodalEmbedder(cfg=fake_config(device="cpu")))

    hits = reopened_service.query("w", "figure diagram", modalities=("figure",))
    assert len(hits) == 1
    assert hits[0].evidence == fig
    assert hits[0].hit.rank == 1

    # CPU vs CUDA configuration separation.
    cuda_cfg = QwenRuntimeConfig(python_executable=Path(sys.executable), model_dir=db_path.parent, device="cuda")
    cpu_cfg = QwenRuntimeConfig(python_executable=Path(sys.executable), model_dir=db_path.parent, device="cpu")
    assert QwenEmbeddingAdapter(cuda_cfg).recorded_configuration.identity != QwenEmbeddingAdapter(cpu_cfg).recorded_configuration.identity

    cuda_service = LocalEmbeddingService(reopened, reopened_retriever, FakeMultimodalEmbedder(cfg=fake_config(device="cuda")))
    assert cuda_service.query("w", "figure diagram") == ()
    with pytest.raises(PersistenceValidationError):
        cuda_service.query("w", "figure diagram", index_id=outcome.index_id)

    # Verify persisted provenance and runtime manifest.
    with reopened.database.connection() as db:
        idx_row = db.execute(
            "SELECT runtime_manifest_json FROM retrieval_indexes WHERE index_id=?",
            (outcome.index_id,),
        ).fetchone()
        assert json.loads(idx_row["runtime_manifest_json"]) == {"runtime": "fake", "device": "cpu"}
        prov_rows = db.execute(
            "SELECT * FROM retrieval_representations WHERE index_id=? ORDER BY evidence_id",
            (outcome.index_id,),
        ).fetchall()
        assert len(prov_rows) == 3
        fig_prov = next(r for r in prov_rows if r["evidence_id"] == fig.evidence_id)
        assert fig_prov["representation_kind"] == "figure_crop_and_caption"
        assert fig_prov["crop_asset_id"] == fig_crop.asset_id
        assert fig_prov["crop_content_sha256"] == fig_crop.content_sha256
        assert json.loads(fig_prov["caption_evidence_ids_json"]) == [cap.evidence_id]

    assert isinstance(RetrievalResult(1, "p", "p.pdf", 1, "c", "t", 0.1), RetrievalResult)


def test_qwen_adapter_subprocess_ipc_validation_and_timeout(tmp_path):
    model_dir = tmp_path / "qwen-snap"
    model_dir.mkdir()
    img_bytes = make_png(8, 8)
    img_path = tmp_path / "crop.png"
    img_path.write_bytes(img_bytes)
    img_sha = hashlib.sha256(img_bytes).hexdigest()

    fake_worker = tmp_path / "fake_worker.py"
    fake_worker.write_text(
        """
import json, sys, time
mode = sys.argv[-1]
print("noisy library stdout", flush=True)
""",
        encoding="utf-8",
    )
    # Write a real JSON-lines fake worker.
    fake_worker.write_text(
        f"""
import json, math, sys, time
sys.stdout.write(json.dumps({{"ok": True, "ready": True}}) + "\\n")
sys.stdout.flush()
for raw in sys.stdin:
    req = json.loads(raw)
    op = req.get("op")
    if op == "init":
        manifest = {{
            "model_type": "qwen3_vl",
            "hidden_size": 2048,
            "model_safetensors_sha256": "{'a' * 64}",
            "device": "cpu",
            "device_placement": ["cpu"],
            "quantization": "bnb-nf4-double",
            "quantized_linear_modules": 300,
            "ordinary_linear_modules": 0,
            "compute_dtype": "float32",
            "attn_implementation": "sdpa",
            "padding_side": "right",
            "min_pixels": 4096,
            "max_pixels": 262144,
            "max_length": 8192,
            "truncation": False,
            "recipe_id": "qwen3-vl-embedding-2b-nf4-fp32norm-v1",
            "pooling": "last_attention_mask_1_fp32_l2",
            "asset_sha256": {{name: "{'a' * 64}" for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors")}},
            "packages": {{name: "2.14.0+cu130" for name in ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes", "qwen-vl-utils", "numpy", "pillow")}},
        }}
        sys.stdout.write(json.dumps({{"ok": True, "manifest": manifest}}) + "\\n")
        sys.stdout.flush()
    elif op == "embed":
        items = req["items"]
        if any(i.get("text") == "SLEEP" for i in items):
            time.sleep(2.0)
        if any(i.get("text") == "BAD_NORM" for i in items):
            vec = [0.5] + [0.0] * 2047
        else:
            val = 1.0 / math.sqrt(2048)
            vec = [val] * 2048
        sys.stdout.write(json.dumps({{"ok": True, "outputs": [{{"identifier": item["identifier"], "vector": vec}} for item in items], "max_sequence_length": 12}}) + "\\n")
        sys.stdout.flush()
    elif op == "shutdown":
        sys.stdout.write(json.dumps({{"ok": True}}) + "\\n")
        sys.stdout.flush()
        break
""",
        encoding="utf-8",
    )

    cfg = QwenRuntimeConfig(
        python_executable=Path(sys.executable),
        model_dir=model_dir,
        device="cpu",
        model_safetensors_sha256="a" * 64,
        request_timeout_s=0.5,
        startup_timeout_s=5.0,
        expected_packages={"torch": "2.14.0+cu130"},
    )
    with QwenEmbeddingAdapter(cfg, worker_script=fake_worker) as adapter:
        # Lazy: worker has not started yet.
        with pytest.raises(EmbeddingRuntimeError, match="not been initialized"):
            _ = adapter.runtime_manifest

        inp_sha = hashlib.sha256(b"hello").hexdigest()
        outputs = adapter.embed_inputs(
            (
                EmbeddingInput(
                    evidence_id="ev_1",
                    representation_id="text_original:" + inp_sha[:16],
                    input_sha256=inp_sha,
                    text="hello",
                    image_path=img_path.as_posix(),
                    image_sha256=img_sha,
                ),
            )
        )
        assert len(outputs) == 1
        assert len(outputs[0].vector) == 2048
        assert adapter.runtime_manifest["quantized_linear_modules"] == 300

        qvec = adapter.embed_query("find figure")
        assert len(qvec) == 2048

        with pytest.raises(EmbeddingRuntimeError, match="unit length"):
            adapter.embed_query("BAD_NORM")

        with pytest.raises(EmbeddingResourceError, match="timed out"):
            adapter.embed_query("SLEEP")

    # Package mismatch fails closed on init.
    bad_pkg_cfg = replace(cfg, expected_packages={"torch": "9.9.9"})
    with QwenEmbeddingAdapter(bad_pkg_cfg, worker_script=fake_worker) as adapter:
        with pytest.raises(EmbeddingRuntimeError, match="package torch mismatch"):
            adapter.embed_query("hello")


def _controlled_worker(tmp_path: Path, mode: str = "normal") -> tuple[QwenRuntimeConfig, Path, Path]:
    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True)
    (model_dir / "mode.txt").write_text(mode)
    (model_dir / "version.txt").write_text("1")
    (model_dir / "processor.txt").write_text("1")
    script = tmp_path / "controlled_worker.py"
    script.write_text('''
import json, math, subprocess, sys, time
from pathlib import Path
model = Path(sys.argv[sys.argv.index("--model-dir") + 1])
mode = (model / "mode.txt").read_text()
version = (model / "version.txt").read_text()
processor = (model / "processor.txt").read_text()
assets = {name: "a" * 64 for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja", "model.safetensors")}
assets["preprocessor_config.json"] = processor * 64
packages = {name: "1" for name in ("torch", "torchvision", "transformers", "accelerate", "bitsandbytes", "qwen-vl-utils", "numpy", "pillow")}
packages["torch"] = version
manifest = {"recipe_id": "qwen3-vl-embedding-2b-nf4-fp32norm-v1", "pooling": "last_attention_mask_1_fp32_l2", "model_type": "qwen3_vl", "hidden_size": 2048, "model_safetensors_sha256": "a" * 64, "asset_sha256": assets, "packages": packages, "device": "cpu", "device_placement": ["cpu"], "quantization": "bnb-nf4-double", "quantized_linear_modules": 300, "ordinary_linear_modules": 0, "compute_dtype": "float32", "attn_implementation": "sdpa", "padding_side": "right", "min_pixels": 4096, "max_pixels": 262144, "max_length": 8192, "truncation": False}
def send(data):
    sys.stdout.write(json.dumps(data) + "\\n")
    sys.stdout.flush()
send({"ok": True, "ready": True})
while True:
    raw = sys.stdin.buffer.readline()
    if not raw:
        break
    req = json.loads(raw.decode("utf-8"))
    if req["op"] == "init":
        import os
        (model / "hub_kernel_setting.txt").write_text(os.environ.get("USE_HUB_KERNELS", "missing"))
        if (model / "spawn_descendant.txt").exists():
            child = subprocess.Popen(
                [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            (model / "descendant.pid").write_text(str(child.pid))
        send({"ok": True, "manifest": manifest})
        if mode == "nonreading":
            # Stop reading stdin immediately after init so large requests block on the pipe.
            time.sleep(10)
            break
    elif req["op"] == "shutdown":
        send({"ok": True})
        break
    elif req["op"] == "embed":
        (model / "embed_read.txt").write_text("1")
        if mode == "validation" and req["items"][0].get("text") == "INVALID":
            send({"ok": False, "error_type": "ValueError", "error": "invalid synthetic input"})
        elif mode == "huge_stderr":
            chunk = b"E" * (64 * 1024)
            for _ in range(128):
                sys.stderr.buffer.write(chunk)
            sys.stderr.buffer.flush()
            sys.exit(1)
        elif mode == "incomplete":
            sys.stdout.write('{"ok": true')
            sys.stdout.flush()
            break
        elif mode == "oversized":
            sys.stdout.write('{"ok":"' + 'x' * (2 * 1024 * 1024 + 1))
            sys.stdout.flush()
            time.sleep(10)
        elif mode == "malformed":
            sys.stdout.write('not json\\n')
            sys.stdout.flush()
        else:
            ids = [item["identifier"] for item in req["items"]]
            if mode == "reordered":
                ids.reverse()
            if mode == "mismatched":
                ids[0] = "wrong"
            vector = [1.0 / math.sqrt(2048)] * 2048
            send({"ok": True, "outputs": [{"identifier": key, "vector": vector} for key in ids]})
'''.lstrip(), encoding="utf-8")
    cfg = QwenRuntimeConfig(python_executable=Path(sys.executable), model_dir=model_dir,
                            device="cpu", model_safetensors_sha256="a" * 64,
                            request_timeout_s=0.3, startup_timeout_s=3.0, max_text_chars=300000)
    return cfg, script, model_dir


def test_verified_runtime_identity_changes_with_packages_and_processor_assets(tmp_path):
    cfg, script, model = _controlled_worker(tmp_path)
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        with pytest.raises(EmbeddingRuntimeError, match="not verified"):
            _ = adapter.configuration
        adapter.ensure_ready()
        first = adapter.configuration.identity
        assert first == adapter.configuration.identity
        assert adapter.recorded_configuration.identity != first
        (model / "version.txt").write_text("2")
        adapter._process.kill()
        adapter._process.wait(timeout=2)
        with pytest.raises(EmbeddingRuntimeError, match="incompatible runtime identity"):
            adapter.embed_query("again")
    (model / "version.txt").write_text("1")
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        adapter.ensure_ready()
        assert adapter.configuration.identity == first
    (model / "version.txt").write_text("2")
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        adapter.ensure_ready()
        assert adapter.configuration.identity != first
        package_changed = adapter.configuration.identity
    (model / "version.txt").write_text("1")
    (model / "processor.txt").write_text("2")
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        adapter.ensure_ready()
        assert adapter.configuration.identity not in (first, package_changed)


def test_worker_disables_optional_hub_kernels(tmp_path):
    cfg, script, model = _controlled_worker(tmp_path)
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        adapter.ensure_ready()
        assert (model / "hub_kernel_setting.txt").read_text() == "NO"


@pytest.mark.parametrize("mode,expected", [
    ("nonreading", EmbeddingResourceError), ("incomplete", EmbeddingRuntimeError),
    ("oversized", EmbeddingRuntimeError), ("malformed", EmbeddingRuntimeError),
])
def test_worker_protocol_and_timeout_cleanup(tmp_path, mode, expected):
    cfg, script, model_dir = _controlled_worker(tmp_path, mode)
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        adapter.ensure_ready()
        proc = adapter._process
        started = time.monotonic()
        with pytest.raises(expected):
            adapter.embed_query("x" * 250000 if mode == "nonreading" else "query")
        assert time.monotonic() - started < 4
        assert proc.poll() is not None
        if mode == "nonreading":
            assert not (model_dir / "embed_read.txt").exists()


def test_nonreading_worker_blocks_stdin_times_out_and_recovers(tmp_path):
    cfg, script, model_dir = _controlled_worker(tmp_path, "nonreading")
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        adapter.ensure_ready()
        first_proc = adapter._process
        started = time.monotonic()
        with pytest.raises(EmbeddingResourceError, match="timed out"):
            adapter.embed_query("x" * 250000)
        assert time.monotonic() - started < 4
        assert first_proc.poll() is not None
        assert adapter._process is None
        assert not (model_dir / "embed_read.txt").exists()

        # Adapter remains recoverable on a subsequent large request (> pipe capacity) once healthy.
        (model_dir / "mode.txt").write_text("normal")
        vec = adapter.embed_query("y" * 250000)
        assert len(vec) == 2048
        assert adapter._process is not None and adapter._process is not first_proc
        assert adapter._process.poll() is None


def test_worker_stderr_large_unterminated_line_is_bounded(tmp_path):
    cfg, script, _ = _controlled_worker(tmp_path, "huge_stderr")
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        adapter.ensure_ready()
        with pytest.raises(EmbeddingRuntimeError):
            adapter.embed_query("trigger huge stderr")
        assert len(adapter._stderr_lines) <= 1
        assert all(len(line) == 1000 and line == "E" * 1000 for line in adapter._stderr_lines)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux-only process-group cleanup test")
def test_linux_descendant_process_group_cleanup(tmp_path):
    import os
    import threading

    def _is_alive(pid: int) -> bool:
        stat_path = Path(f"/proc/{pid}/stat")
        if not stat_path.exists():
            return False
        try:
            content = stat_path.read_text(encoding="utf-8", errors="ignore")
            rparen = content.rfind(")")
            state = content[rparen + 2 : rparen + 3] if rparen != -1 else ""
            return state != "Z"
        except OSError:
            return False

    def _wait_dead(pid: int) -> bool:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if not _is_alive(pid):
                return True
            time.sleep(0.02)
        return not _is_alive(pid)

    # 1) Graceful close cleans up SIGTERM-ignoring grandchild via process-group SIGKILL.
    cfg, script, model_dir = _controlled_worker(tmp_path / "graceful", "normal")
    (model_dir / "spawn_descendant.txt").write_text("1")
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        adapter.ensure_ready()
        descendant_pid = int((model_dir / "descendant.pid").read_text())
        assert _is_alive(descendant_pid)
    assert _wait_dead(descendant_pid)

    # 2) Timeout cleanup on nonreading worker terminates both worker and SIGTERM-ignoring grandchild.
    cfg_t, script_t, model_t = _controlled_worker(tmp_path / "timeout", "nonreading")
    (model_t / "spawn_descendant.txt").write_text("1")
    with QwenEmbeddingAdapter(cfg_t, worker_script=script_t) as adapter:
        adapter.ensure_ready()
        descendant_pid_t = int((model_t / "descendant.pid").read_text())
        assert _is_alive(descendant_pid_t)
        with pytest.raises(EmbeddingResourceError, match="timed out"):
            adapter.embed_query("x" * 250000)
    assert _wait_dead(descendant_pid_t)

    # 3) Unit check: _pump_stderr caps stored line count and per-line length while draining pipe.
    read_fd, write_fd = os.pipe()
    collected: list[str] = []
    with os.fdopen(read_fd, "rb", buffering=0) as reader:
        t = threading.Thread(target=QwenEmbeddingAdapter._pump_stderr, args=(reader, collected), daemon=True)
        t.start()
        with os.fdopen(write_fd, "wb", buffering=0) as writer:
            writer.write(b"Z" * (512 * 1024) + b"\n")
            for idx in range(250):
                writer.write(f"line-{idx}\n".encode("ascii"))
        t.join(timeout=2.0)
        assert not t.is_alive()
    assert len(collected) == 200
    assert collected[0] == "Z" * 1000
    assert collected[-1] == "line-198"


@pytest.mark.parametrize("mode", ["reordered", "mismatched"])
def test_worker_output_identity_must_match_input_order(tmp_path, mode):
    cfg, script, _ = _controlled_worker(tmp_path, mode)
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        inputs = tuple(EmbeddingInput(f"ev_{i}", f"text:{i}", "a" * 64, text=f"text {i}") for i in range(2))
        with pytest.raises(EmbeddingRuntimeError, match="identity or order"):
            adapter.embed_inputs(inputs)
        assert adapter._process is None


def test_worker_normal_shutdown_is_bounded(tmp_path):
    cfg, script, _ = _controlled_worker(tmp_path)
    adapter = QwenEmbeddingAdapter(cfg, worker_script=script)
    adapter.ensure_ready()
    proc = adapter._process
    adapter.close()
    assert proc.poll() == 0


def test_worker_input_error_keeps_healthy_process(tmp_path):
    cfg, script, _ = _controlled_worker(tmp_path, "validation")
    with QwenEmbeddingAdapter(cfg, worker_script=script) as adapter:
        adapter.ensure_ready()
        proc = adapter._process
        with pytest.raises(EmbeddingInputValidationError, match="invalid synthetic input"):
            adapter.embed_query("INVALID")
        assert adapter._process is proc and proc.poll() is None
        assert len(adapter.embed_query("valid")) == 2048


def test_all_excluded_plan_does_not_publish_an_index(env):
    repo, retriever, _, _ = env
    doc = repo.register_pdf("w", paper_id="excluded", source_filename="excluded.pdf", pdf_bytes=make_pdf("excluded"))
    snap = begin(repo, doc)
    excluded = make_figure(doc, snap, crop=None, status="failed")
    repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=(excluded,)))
    embedder = FakeMultimodalEmbedder()
    with pytest.raises(EmbeddingRuntimeError, match="excludes every representation"):
        LocalEmbeddingService(repo, retriever, embedder).index_document("w", doc.document_id)
    assert embedder.embed_calls == []
    with repo.database.connection() as db:
        assert db.execute("SELECT count(*) FROM retrieval_indexes WHERE document_id=?", (doc.document_id,)).fetchone()[0] == 0


def test_identity_change_between_batches_rejects_publication(env):
    repo, retriever, _, _ = env
    doc = repo.register_pdf("w", paper_id="mixed", source_filename="mixed.pdf", pdf_bytes=make_pdf("mixed"))
    snap = begin(repo, doc)
    first = text_evidence(doc, snap, text="first")
    second = text_evidence(doc, snap, text="second")
    repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=(first, second)))

    class ChangingEmbedder(FakeMultimodalEmbedder):
        def embed_inputs(self, inputs):
            outputs = super().embed_inputs(inputs)
            if len(self.embed_calls) == 2:
                self._cfg = replace(self._cfg, runtime="changed")
            return outputs

    with pytest.raises(EmbeddingRuntimeError, match="across batches"):
        LocalEmbeddingService(repo, retriever, ChangingEmbedder()).index_document("w", doc.document_id, batch_size=1)
    with repo.database.connection() as db:
        assert db.execute("SELECT count(*) FROM retrieval_indexes WHERE document_id=?", (doc.document_id,)).fetchone()[0] == 0


def test_text_only_representation_plan_excludes_visual_inputs_and_keeps_caption_text(env):
    repo, _, _, _ = env
    doc = repo.register_pdf("w", paper_id="text-policy", source_filename="text-policy.pdf",
        pdf_bytes=make_pdf("text-policy"))
    snap = begin(repo, doc)
    staged_table, table_crop = stage_crop(repo, "w", snap.snapshot_id, make_png(8, 8, (20, 30, 40)))
    staged_figure, figure_crop = stage_crop(repo, "w", snap.snapshot_id, make_png(8, 8, (50, 60, 70)))
    caption = text_evidence(doc, snap, text="Figure 1: Network architecture.")
    plain = text_evidence(doc, snap, text="Accuracy improved under the stated conditions.")
    table = make_table(doc, snap, crop=table_crop, cells=(
        TableCell(row=0, column=0, text="Metric", is_header=True),
        TableCell(row=0, column=1, text="Value", is_header=True),
        TableCell(row=1, column=0, text="Top-1 accuracy"),
        TableCell(row=1, column=1, text="91.2%"),
    ))
    crop_only_table = make_table(doc, snap, crop=table_crop, cells=(), structure_state="missing")
    figure = make_figure(doc, snap, crop=figure_crop)
    collection = EvidenceCollection(evidence=(caption, plain, table, crop_only_table, figure), relationships=(
        CaptionRelationship(source_evidence_id=caption.evidence_id, target_evidence_id=figure.evidence_id,
            origin="parser", validation="accepted", application_confirmed=True, caption_label="Figure 1"),
    ))
    repo.publish_snapshot("w", snap.snapshot_id, collection, staged_assets=(staged_table, staged_figure))
    completed = repo.latest_completed("w", doc.document_id)
    first = plan_document_representations(repo, completed, evidence_representation=TEXT_ONLY_POLICY_VERSION)
    second = plan_document_representations(repo, completed, evidence_representation=TEXT_ONLY_POLICY_VERSION)
    assert first == second
    assert all(item.embedding_input.image_path is None and item.embedding_input.image_sha256 is None
        for item in first.items)
    by_id = {item.embedding_input.evidence_id: item for item in first.items}
    assert by_id[table.evidence_id].provenance.representation_kind == "table_cells_only"
    assert "[r1,c1,rs=1,cs=1,header=0] 91.2%" in by_id[table.evidence_id].embedding_input.text
    assert by_id[caption.evidence_id].provenance.representation_kind == "text_caption"
    assert crop_only_table.evidence_id not in by_id and figure.evidence_id not in by_id
    reasons = {entry.evidence_id: entry.reason for entry in first.coverage.excluded}
    assert reasons[crop_only_table.evidence_id] == "no_eligible_textual_table_cells"
    assert reasons[figure.evidence_id] == "visual_representation_excluded_text_only_policy"


def test_text_only_indexes_coexist_and_reject_incompatible_vectors_and_provenance(env):
    repo, retriever, _, _ = env
    doc = repo.register_pdf("w", paper_id="policy-index", source_filename="policy-index.pdf",
        pdf_bytes=make_pdf("policy-index"))
    snap = begin(repo, doc)
    staged, crop = stage_crop(repo, "w", snap.snapshot_id, make_png())
    text_item = text_evidence(doc, snap, text="The study reports accuracy under fixed conditions.")
    table_caption = text_evidence(doc, snap, text="Table 1: Evaluation results.")
    table = make_table(doc, snap, crop=crop, cells=(TableCell(row=0, column=0, text="Accuracy"),))
    figure = make_figure(doc, snap, crop=crop)
    repo.publish_snapshot("w", snap.snapshot_id, EvidenceCollection(evidence=(text_item, table_caption, table, figure),
        relationships=(CaptionRelationship(source_evidence_id=table_caption.evidence_id,
            target_evidence_id=table.evidence_id, origin="parser", validation="accepted",
            application_confirmed=True, caption_label="Table 1"),)),
        staged_assets=(staged,))
    embedder = FakeMultimodalEmbedder()
    multimodal = LocalEmbeddingService(repo, retriever, embedder)
    text_only = LocalEmbeddingService(repo, retriever, embedder,
        evidence_representation=TEXT_ONLY_POLICY_VERSION)
    assert multimodal.configuration_identity != text_only.configuration_identity
    multi_result = multimodal.index_document("w", doc.document_id, index_id="coexisting-multimodal")
    text_result = text_only.index_document("w", doc.document_id, index_id="coexisting-text-only")
    assert multi_result.config.evidence_representation == "canonical-multimodal-v1"
    assert text_result.config.evidence_representation == TEXT_ONLY_POLICY_VERSION
    assert all(item.image_path is None for item in embedder.embed_calls[-1])
    multi_vector = multimodal.embed_query_vector("accuracy table")
    with pytest.raises(EmbeddingRuntimeError, match="different embedding configuration"):
        text_only.query_with_vector("w", "accuracy table", multi_vector, index_id=text_result.index_id)
    hits = text_only.query("w", "accuracy", index_id=text_result.index_id)
    assert figure.evidence_id not in {hit.evidence.evidence_id for hit in hits}
    with repo.database.connection() as db:
        rows = db.execute("SELECT config_id FROM retrieval_indexes WHERE workspace_id='w' AND document_id=? AND state='ready'",
            (doc.document_id,)).fetchall()
    assert {row["config_id"] for row in rows} == {multi_result.config.identity, text_result.config.identity}

    # The authoritative manifest and typed request retain table cells without any image parts.
    table_hit = next(hit for hit in hits if hit.evidence.evidence_id == table.evidence_id)
    candidate = EvidenceCandidate(paper_id=doc.paper_id, document_id=doc.document_id,
        snapshot_id=snap.snapshot_id, evidence_id=table.evidence_id, pdf_sha256=doc.pdf_sha256,
        extraction_revision=snap.extraction_revision, pipeline_version=snap.pipeline_version,
        schema_version=snap.schema_version)
    scope = ResearchScope(workspace_id="w", paper_ids=(doc.paper_id,))
    resolved = resolve_candidates(repo, scope, (candidate,))
    assembly = assemble_representations(repo, resolved, TEXT_ONLY_ASSEMBLY_REQUIREMENTS,
        include_figure_crop=False)
    manifest = prepare_manifest(repo, scope, resolved, assembly, TEXT_ONLY_ASSEMBLY_REQUIREMENTS,
        CapacityLimits(max_evidence_objects=5, max_representations=8, max_content_bytes=100_000),
        include_figure_crop=False)
    assert len(manifest.caption_links) == 1
    assert len([item for item in manifest.sources if item.evidence.evidence_id == table_caption.evidence_id]) == 1
    request = serialize_text_only_manifest_request(manifest,
        selected_aliases=tuple(item.alias for item in manifest.aliases),
        prompt="Summarize the table findings.", settings=InferenceSettings(model_id="model-x",
            temperature=0, max_completion_tokens=50, reasoning_effort="low"))
    assert any(isinstance(part, EvidenceTable) for message in request.messages for part in message.content)
    assert any(isinstance(part, CaptionContext) for message in request.messages for part in message.content)
    assert not any(isinstance(part, EvidenceImage) for message in request.messages for part in message.content)

    figure_candidate = EvidenceCandidate(paper_id=doc.paper_id, document_id=doc.document_id,
        snapshot_id=snap.snapshot_id, evidence_id=figure.evidence_id, pdf_sha256=doc.pdf_sha256,
        extraction_revision=snap.extraction_revision, pipeline_version=snap.pipeline_version,
        schema_version=snap.schema_version)
    figure_resolved = resolve_candidates(repo, scope, (figure_candidate,))
    figure_assembly = assemble_representations(repo, figure_resolved)
    figure_manifest = prepare_manifest(repo, scope, figure_resolved, figure_assembly,
        AssemblyRequirements(), CapacityLimits(max_evidence_objects=5, max_representations=8,
            max_content_bytes=100_000))
    with pytest.raises(ValueError, match="figure evidence"):
        serialize_text_only_manifest_request(figure_manifest,
            selected_aliases=tuple(item.alias for item in figure_manifest.aliases),
            prompt="Describe the figure.", settings=InferenceSettings(model_id="model-x",
                temperature=0, max_completion_tokens=50, reasoning_effort="low"))

    multimodal_plan = plan_document_representations(repo, repo.latest_completed("w", doc.document_id))
    with pytest.raises(PersistenceValidationError, match="text-only"):
        retriever.index("w", doc.document_id, snap.snapshot_id, text_result.config,
            tuple((item.embedding_input.evidence_id, item.embedding_input.representation_id,
                (1.0, 0.0, 0.0, 0.0)) for item in multimodal_plan.items), coverage=multimodal_plan.coverage,
            provenance=tuple(item.provenance for item in multimodal_plan.items),
            runtime_manifest=embedder.runtime_manifest, index_id="forged-text-only")

    rebuilt = text_only.index_document("w", doc.document_id, index_id="rebuilt-text-only")
    assert rebuilt.config.identity == text_result.config.identity
    with repo.database.connection() as db:
        remaining = db.execute("SELECT index_id,config_id FROM retrieval_indexes WHERE workspace_id='w' "
            "AND document_id=? AND state='ready'", (doc.document_id,)).fetchall()
    assert {row["config_id"] for row in remaining} == {multi_result.config.identity, text_result.config.identity}
    assert "coexisting-multimodal" in {row["index_id"] for row in remaining}
    assert "rebuilt-text-only" in {row["index_id"] for row in remaining}
    assert "coexisting-text-only" not in {row["index_id"] for row in remaining}
