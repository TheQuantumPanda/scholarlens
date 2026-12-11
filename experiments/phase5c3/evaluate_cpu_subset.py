"""Bounded CPU production-path evaluation on one complete paper (control-synthetic)."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend/src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scholarlens.core.evidence import EvidenceCollection  # noqa: E402
from scholarlens.embedding import LocalEmbeddingService, QwenEmbeddingAdapter, QwenRuntimeConfig  # noqa: E402
from scholarlens.embedding.qwen import _read_proc_rss_bytes  # noqa: E402
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase  # noqa: E402
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever  # noqa: E402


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


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--python-executable", required=True)
    parser.add_argument("--model-dir", required=True)
    args = parser.parse_args()

    avail = _available_ram_bytes()
    if avail is not None and avail < 12 * 1024**3:
        raise RuntimeError(f"insufficient host RAM for bounded CPU evaluation ({avail} < 12 GiB)")

    run_dir = ROOT / "artifacts/phase5c3/run-001"
    src_ws = run_dir / "workspace"
    src_repo = LocalRepository(SQLiteDatabase(src_ws / "state.sqlite3"), AssetStore(src_ws / "assets"))
    src_doc = next(d for d in src_repo.list_documents("eval-5paper") if d.paper_id == "control-synthetic")
    src_completed = src_repo.latest_completed("eval-5paper", src_doc.document_id)
    src_pdf = src_repo.read_source_pdf("eval-5paper", src_doc.document_id)

    with tempfile.TemporaryDirectory(prefix="scholarlens-5c3-cpu-") as tmp:
        ws = Path(tmp) / "workspace"
        db_path = ws / "state.sqlite3"
        asset_root = ws / "assets"
        repo = LocalRepository(SQLiteDatabase(db_path), AssetStore(asset_root))
        repo.initialize()
        repo.create_workspace("cpu-eval")
        doc = repo.register_pdf(
            "cpu-eval",
            paper_id=src_doc.paper_id,
            source_filename=src_doc.source_filename,
            pdf_bytes=src_pdf,
        )
        snap = repo.create_snapshot(
            "cpu-eval",
            doc.document_id,
            pdf_sha256=doc.pdf_sha256,
            extraction_revision=src_completed.snapshot.extraction_revision,
            pipeline_version=src_completed.snapshot.pipeline_version,
            schema_version=src_completed.snapshot.schema_version,
        )
        staged = []
        for item in src_completed.collection.evidence:
            crop = getattr(item, "crop", None)
            if crop is not None:
                raw_crop = src_repo.get_asset("eval-5paper", crop.asset_id)
                s = repo.stage_snapshot_asset(
                    "cpu-eval",
                    snap.snapshot_id,
                    raw_crop,
                    role="visual_crop",
                    media_type=crop.media_type,
                    expected_sha256=crop.content_sha256,
                )
                staged.append(s)
        # Rebind crops to newly staged asset IDs while keeping original extraction content.
        from scholarlens.core.evidence import FigureEvidence, TableEvidence, canonical_evidence_id

        staged_by_sha = {s.content_sha256: s.reference for s in staged}
        rebound = []
        for item in src_completed.collection.evidence:
            data = item.model_dump(mode="python")
            data["ownership"] = {
                "workspace_id": "cpu-eval",
                "paper_id": doc.paper_id,
                "document_id": doc.document_id,
            }
            if data.get("crop") is not None:
                ref = staged_by_sha[data["crop"]["content_sha256"]]
                data["crop"] = ref.model_dump(mode="python")
            data.pop("evidence_id")
            eid = canonical_evidence_id(doc.document_id, doc.pdf_sha256, snap.extraction_revision, data)
            data["evidence_id"] = eid
            if item.modality == "table":
                rebound.append(TableEvidence.model_validate(data))
            elif item.modality == "figure":
                rebound.append(FigureEvidence.model_validate(data))
            else:
                from scholarlens.core.evidence import TextEvidence
                rebound.append(TextEvidence.model_validate(data))
        repo.publish_snapshot("cpu-eval", snap.snapshot_id, EvidenceCollection(evidence=tuple(rebound)), staged_assets=tuple(staged))

        cfg = QwenRuntimeConfig(
            python_executable=Path(args.python_executable),
            model_dir=Path(args.model_dir),
            device="cpu",
            max_batch_size=1,
            cpu_threads=4,
            startup_timeout_s=120.0,
            request_timeout_s=300.0,
            max_rss_bytes=10 * 1024**3,
        )

        peak_rss = 0
        stop_poll = threading.Event()
        with QwenEmbeddingAdapter(cfg) as adapter:
            def _poll() -> None:
                nonlocal peak_rss
                while not stop_poll.wait(0.2):
                    proc = adapter._process
                    if proc is not None and proc.poll() is None:
                        rss = _read_proc_rss_bytes(proc.pid)
                        if rss is not None:
                            peak_rss = max(peak_rss, rss)

            poller = threading.Thread(target=_poll, daemon=True)
            poller.start()
            try:
                t0 = time.perf_counter()
                manifest = adapter.ensure_ready()
                init_s = time.perf_counter() - t0

                retriever = SQLiteEvidenceRetriever(repo)
                service = LocalEmbeddingService(repo, retriever, adapter)
                t1 = time.perf_counter()
                outcome = service.index_document("cpu-eval", doc.document_id, batch_size=1)
                index_s = time.perf_counter() - t1

                reopened = LocalRepository(SQLiteDatabase(db_path), AssetStore(asset_root))
                reopened.initialize()
                reopened_service = LocalEmbeddingService(reopened, SQLiteEvidenceRetriever(reopened), adapter)

                queries = [
                    ("TX06", "In the synthetic control document, what measurement is reported for Control passage 05?", "text"),
                    ("CPU_TABLE", "In the synthetic measurement table, what value is listed for condition A?", "table"),
                    ("CPU_FIG", "Two-panel vector control chart.", "figure"),
                ]
                q_results = []
                for qid, qtext, expected_mod in queries:
                    tq = time.perf_counter()
                    hits = reopened_service.query("cpu-eval", qtext, top_k=5)
                    q_s = time.perf_counter() - tq
                    q_results.append({
                        "id": qid,
                        "query_s": round(q_s, 4),
                        "expected_modality": expected_mod,
                        "top_1_modality": hits[0].evidence.modality if hits else None,
                        "top_1_score": round(hits[0].hit.cosine_similarity, 6) if hits else None,
                        "expected_mod_rank": next((h.hit.rank for h in hits if h.evidence.modality == expected_mod), None),
                    })
            finally:
                stop_poll.set()
                poller.join(timeout=2)

    out = {
        "paper_id": "control-synthetic",
        "available_ram_before_bytes": avail,
        "config_identity": outcome.config.identity,
        "indexed_count": outcome.indexed_count,
        "excluded_count": outcome.excluded_count,
        "init_s": round(init_s, 4),
        "index_s": round(index_s, 4),
        "total_cpu_eval_s": round(init_s + index_s + sum(q["query_s"] for q in q_results), 4),
        "peak_worker_rss_bytes": peak_rss,
        "runtime_manifest": manifest,
        "queries": q_results,
    }
    (run_dir / "cpu_subset_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
