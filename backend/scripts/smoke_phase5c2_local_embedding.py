"""Bounded real-model smoke validation for Phase 5C.2 local embedding integration.

Uses temporary SQLite/filesystem repositories, synthetic distinguishable evidence,
and caller-supplied local Python executable and cached Qwen snapshot paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import pymupdf

from scholarlens.core.evidence import (
    AssetReference,
    BoundingBox,
    CaptionRelationship,
    EvidenceCollection,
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
from scholarlens.embedding import LocalEmbeddingService, QwenEmbeddingAdapter, QwenRuntimeConfig
from scholarlens.embedding.qwen import _read_proc_rss_bytes
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever


def _make_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=500)
    page.insert_text((36, 48), text)
    data = doc.tobytes()
    doc.close()
    return data


def _render_synthetic_png(lines: list[str], *, bg: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=360, height=180)
    page.draw_rect(page.rect, color=bg, fill=bg)
    y = 40
    for line in lines:
        page.insert_text((24, y), line, fontsize=14, color=(0.05, 0.05, 0.1))
        y += 28
    pix = page.get_pixmap(dpi=150)
    png_bytes = pix.tobytes("png")
    doc.close()
    return png_bytes


def _text_item(doc, snap, text: str, order: int) -> TextEvidence:
    data = {
        "modality": "text",
        "ownership": Ownership(workspace_id=doc.workspace_id, paper_id=doc.paper_id, document_id=doc.document_id),
        "pdf_sha256": doc.pdf_sha256,
        "extraction_revision": snap.extraction_revision,
        "pipeline_version": snap.pipeline_version,
        "schema_version": snap.schema_version,
        "page_number": 1,
        "regions": (),
        "extraction": ExtractionState(status="complete"),
        "original_text": text,
        "reading_order": order,
        "extraction_origin": "pymupdf",
        "legacy_provenance": None,
    }
    eid = canonical_evidence_id(doc.document_id, doc.pdf_sha256, snap.extraction_revision, data)
    return TextEvidence(evidence_id=eid, **data)


def _gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None
    return None


def _available_ram_bytes() -> int | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return None


def run_smoke(args: argparse.Namespace) -> dict:
    if args.device == "cpu":
        avail = _available_ram_bytes()
        if avail is not None and avail < 12 * 1024**3:
            raise RuntimeError(f"insufficient host RAM for bounded CPU smoke ({avail} < 12 GiB)")

    with tempfile.TemporaryDirectory(prefix="scholarlens-5c2-smoke-") as tmp:
        root = Path(tmp)
        db_path = root / "state.sqlite3"
        asset_root = root / "assets"
        repo = LocalRepository(SQLiteDatabase(db_path), AssetStore(asset_root))
        repo.initialize()
        repo.create_workspace("smoke")

        doc = repo.register_pdf(
            "smoke",
            paper_id="synthetic-climate-ocean",
            source_filename="synthetic.pdf",
            pdf_bytes=_make_pdf("Synthetic multimodal evaluation fixture."),
        )
        snap = repo.create_snapshot(
            "smoke",
            doc.document_id,
            pdf_sha256=doc.pdf_sha256,
            extraction_revision="smoke-rev-1",
            pipeline_version="smoke-pipeline-1",
        )

        text_alpha = _text_item(
            doc,
            snap,
            "Section 1: Deep-ocean salinity sensors measure thermohaline circulation currents using acoustic Doppler profilers.",
            0,
        )
        text_beta = _text_item(
            doc,
            snap,
            "Section 2: Alpine glacier mass-balance telemetry tracks seasonal snowpack albedo and meltwater runoff.",
            1,
        )
        cap_fig = _text_item(
            doc,
            snap,
            "Figure 1: Schematic diagram of a solar photovoltaic inverter connected to a lithium-iron-phosphate battery bank.",
            2,
        )

        tbl_png = _render_synthetic_png(["Table 1: Catalyst Benchmark", "Platinum-Nickel | 94.2% yield | 310 K"])
        tbl_sha = hashlib.sha256(tbl_png).hexdigest()
        staged_tbl = repo.stage_snapshot_asset(
            "smoke", snap.snapshot_id, tbl_png, role="visual_crop", media_type="image/png", expected_sha256=tbl_sha
        )
        tbl_ref = AssetReference(asset_id=staged_tbl.asset_id, content_sha256=tbl_sha, media_type="image/png")
        region = SourceRegion(
            geometry=PageGeometry(page_number=1, width_points=400, height_points=500),
            bbox=BoundingBox(x0=20, y0=20, x1=380, y1=200),
            boundary_accuracy="parser_detected",
        )
        tbl_data = {
            "modality": "table",
            "ownership": Ownership(workspace_id="smoke", paper_id=doc.paper_id, document_id=doc.document_id),
            "pdf_sha256": doc.pdf_sha256,
            "extraction_revision": snap.extraction_revision,
            "pipeline_version": snap.pipeline_version,
            "schema_version": snap.schema_version,
            "page_number": 1,
            "regions": (region,),
            "extraction": ExtractionState(status="partial"),
            "crop": tbl_ref,
            "cells": (
                TableCell(row=0, column=0, text="Catalyst", is_header=True),
                TableCell(row=0, column=1, text="Hydrogen Yield", is_header=True),
                TableCell(row=1, column=0, text="Platinum-Nickel"),
                TableCell(row=1, column=1, text="94.2% at 310 K"),
            ),
            "structure_state": "complete",
            "caption_label": "Table 1",
        }
        table = TableEvidence(
            evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, snap.extraction_revision, tbl_data),
            **tbl_data,
        )

        fig_png = _render_synthetic_png(["Solar PV Array -> MPPT Inverter -> LiFePO4 Battery"], bg=(0.95, 0.98, 1.0))
        fig_sha = hashlib.sha256(fig_png).hexdigest()
        staged_fig = repo.stage_snapshot_asset(
            "smoke", snap.snapshot_id, fig_png, role="visual_crop", media_type="image/png", expected_sha256=fig_sha
        )
        fig_ref = AssetReference(asset_id=staged_fig.asset_id, content_sha256=fig_sha, media_type="image/png")
        fig_data = {
            "modality": "figure",
            "ownership": Ownership(workspace_id="smoke", paper_id=doc.paper_id, document_id=doc.document_id),
            "pdf_sha256": doc.pdf_sha256,
            "extraction_revision": snap.extraction_revision,
            "pipeline_version": snap.pipeline_version,
            "schema_version": snap.schema_version,
            "page_number": 1,
            "regions": (region,),
            "extraction": ExtractionState(status="complete"),
            "crop": fig_ref,
            "category": "diagram",
            "caption_label": "Figure 1",
        }
        figure = FigureEvidence(
            evidence_id=canonical_evidence_id(doc.document_id, doc.pdf_sha256, snap.extraction_revision, fig_data),
            **fig_data,
        )

        collection = EvidenceCollection(
            evidence=(text_alpha, text_beta, cap_fig, table, figure),
            relationships=(
                CaptionRelationship(
                    source_evidence_id=cap_fig.evidence_id,
                    target_evidence_id=figure.evidence_id,
                    origin="parser",
                    validation="accepted",
                    application_confirmed=True,
                    caption_label="Figure 1",
                ),
            ),
        )
        repo.publish_snapshot("smoke", snap.snapshot_id, collection, staged_assets=(staged_tbl, staged_fig))

        cfg = QwenRuntimeConfig(
            python_executable=Path(args.python_executable),
            model_dir=Path(args.model_dir),
            device=args.device,
            max_batch_size=args.batch_size,
            request_timeout_s=300.0,
            startup_timeout_s=120.0,
            max_rss_bytes=10 * 1024**3 if args.device == "cpu" else None,
        )

        gpu_before = _gpu_used_mib() if args.device == "cuda" else None
        peak_worker_rss = 0
        stop_poll = threading.Event()

        with QwenEmbeddingAdapter(cfg) as adapter:
            def _poll_rss() -> None:
                nonlocal peak_worker_rss
                while not stop_poll.wait(0.2):
                    proc = adapter._process
                    if proc is not None and proc.poll() is None:
                        rss = _read_proc_rss_bytes(proc.pid)
                        if rss is not None:
                            peak_worker_rss = max(peak_worker_rss, rss)

            poller = threading.Thread(target=_poll_rss, daemon=True)
            poller.start()
            try:
                t_init = time.perf_counter()
                manifest = adapter.ensure_ready()
                init_s = time.perf_counter() - t_init

                retriever = SQLiteEvidenceRetriever(repo)
                service = LocalEmbeddingService(repo, retriever, adapter)
                t_idx = time.perf_counter()
                outcome = service.index_document("smoke", doc.document_id, batch_size=args.batch_size)
                index_s = time.perf_counter() - t_idx

                # Reopen repository and verify retrieval with real query embeddings.
                reopened = LocalRepository(SQLiteDatabase(db_path), AssetStore(asset_root))
                reopened.initialize()
                reopened_service = LocalEmbeddingService(reopened, SQLiteEvidenceRetriever(reopened), adapter)

                queries = {
                    "text_ocean": ("How are deep-ocean salinity currents measured?", None, text_alpha.evidence_id),
                    "table_catalyst": ("Which catalyst achieved 94.2% hydrogen yield at 310 K?", ("table",), table.evidence_id),
                    "figure_solar": ("Which diagram shows a solar photovoltaic inverter and LiFePO4 battery?", ("figure",), figure.evidence_id),
                }
                query_results = {}
                for name, (qtext, modalities, expected_id) in queries.items():
                    t_q = time.perf_counter()
                    hits = reopened_service.query("smoke", qtext, top_k=5, modalities=modalities)
                    q_s = time.perf_counter() - t_q
                    ranked_ids = [h.evidence.evidence_id for h in hits]
                    query_results[name] = {
                        "query_s": round(q_s, 4),
                        "expected_id": expected_id,
                        "top_hit_id": ranked_ids[0] if ranked_ids else None,
                        "expected_rank": ranked_ids.index(expected_id) + 1 if expected_id in ranked_ids else None,
                        "scores": [round(h.hit.cosine_similarity, 6) for h in hits],
                    }
            finally:
                stop_poll.set()
                poller.join(timeout=2)

        gpu_after = _gpu_used_mib() if args.device == "cuda" else None
        return {
            "device": args.device,
            "config_identity": outcome.config.identity,
            "indexed_count": outcome.indexed_count,
            "excluded_count": outcome.excluded_count,
            "init_s": round(init_s, 3),
            "index_s": round(index_s, 3),
            "peak_worker_rss_bytes": peak_worker_rss,
            "gpu_used_before_mib": gpu_before,
            "gpu_used_after_exit_mib": gpu_after,
            "runtime_manifest": manifest,
            "queries": query_results,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python-executable", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", required=True, choices=("cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(run_smoke(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
