"""Run production IngestionService extraction on the frozen 5-paper Phase 5C.3 corpus."""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend/src"))

from scholarlens.ingestion import ExtractionConfig, IngestionService  # noqa: E402
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase  # noqa: E402


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    corpus = json.loads((Path(__file__).resolve().parent / "corpus_manifest.json").read_text(encoding="utf-8"))
    run_dir = ROOT / "artifacts/phase5c3/run-001"
    ws_dir = run_dir / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)

    db_path = ws_dir / "state.sqlite3"
    asset_root = ws_dir / "assets"
    repo = LocalRepository(SQLiteDatabase(db_path), AssetStore(asset_root))
    repo.initialize()
    if "eval-5paper" not in [w.workspace_id if hasattr(w, "workspace_id") else w for w in ()]:
        try:
            repo.create_workspace("eval-5paper")
        except Exception:
            pass

    ext_cfg = ExtractionConfig(model_root=ROOT / "artifacts/phase4b/run-001/models")
    ext_cfg.verify_models()
    ext_cfg.verify_parser_runtime()
    service = IngestionService(repo, ext_cfg)

    docs_report = []
    total_start = time.perf_counter()
    for entry in corpus["documents"]:
        raw_path = Path(entry["source_path"])
        pdf_path = raw_path if raw_path.is_absolute() else ROOT / raw_path
        pdf_bytes = pdf_path.read_bytes()

        t0 = time.perf_counter()
        document = repo.register_pdf(
            "eval-5paper",
            paper_id=entry["paper_id"],
            source_filename=entry["source_filename"],
            pdf_bytes=pdf_bytes,
        )
        import_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        outcome = service.extract("eval-5paper", document.document_id)
        extract_s = time.perf_counter() - t1

        t2 = time.perf_counter()
        restored = service.restore("eval-5paper", document.document_id)
        restore_s = time.perf_counter() - t2
        assert restored is not None and restored.snapshot.snapshot_id == outcome.snapshot.snapshot_id

        mod_counts = dict(Counter(e.modality for e in outcome.collection.evidence))
        state_counts = dict(Counter(e.extraction.status for e in outcome.collection.evidence))
        rel_counts = dict(Counter(r.validation for r in outcome.collection.relationships))
        crop_count = sum(1 for e in outcome.collection.evidence if getattr(e, "crop", None) is not None)

        docs_report.append(
            {
                "paper_id": entry["paper_id"],
                "document_id": document.document_id,
                "snapshot_id": outcome.snapshot.snapshot_id,
                "pages": entry["pages"],
                "pdf_sha256": document.pdf_sha256,
                "import_s": round(import_s, 4),
                "extract_publish_s": round(extract_s, 4),
                "restore_s": round(restore_s, 4),
                "reused": outcome.reused,
                "evidence_count": len(outcome.collection.evidence),
                "modality_counts": mod_counts,
                "state_counts": state_counts,
                "crop_count": crop_count,
                "relationship_validation_counts": rel_counts,
                "diagnostics_count": len(outcome.manifest.diagnostics),
            }
        )
        print(
            f"[ingested] {entry['paper_id']}: import={import_s:.3f}s extract+pub={extract_s:.3f}s "
            f"evidence={mod_counts} crops={crop_count} rels={rel_counts}",
            flush=True,
        )

    total_s = time.perf_counter() - total_start
    peak_rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        "workspace_id": "eval-5paper",
        "pipeline_identity": ext_cfg.pipeline_identity,
        "total_ingestion_s": round(total_s, 4),
        "peak_rss_bytes": int(peak_rss_kb * 1024),
        "sqlite_bytes": db_path.stat().st_size,
        "assets_bytes": _dir_size_bytes(asset_root),
        "documents": docs_report,
    }
    (run_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
