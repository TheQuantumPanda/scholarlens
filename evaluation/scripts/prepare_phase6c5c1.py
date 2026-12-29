"""Sequential local preparation of the approved Phase 6C.5 pilot corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path

import pymupdf

from scholarlens.embedding.qwen import QwenEmbeddingAdapter, QwenRuntimeConfig
from scholarlens.embedding.service import LocalEmbeddingService
from scholarlens.core.evidence import FigureEvidence, TableEvidence, TextEvidence
from scholarlens.ingestion.config import ExtractionConfig
from scholarlens.ingestion.service import IngestionService
from scholarlens.phase6c5_preparation import PAPER_GROUP, route_case
from scholarlens.phase6c5_runner import PILOT_CASE_IDS, load_frozen_benchmark
from scholarlens.storage import AssetStore, LocalRepository, SQLiteDatabase
from scholarlens.storage.retrieval import SQLiteEvidenceRetriever

GROUP_WORKSPACES = {group: f"phase6c5c1-group-{group.lower()}" for group in "ABCD"}
PILOT_PAPERS = ("P01", "P02", "P03", "P04", "P06", "P07", "P08")
POLICIES = ("canonical-v1", "canonical-text-only-v1")


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        dir_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        Path(name).unlink(missing_ok=True)


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _existing_index(connection, workspace: str, document: str, snapshot: str, config_id: str):
    return connection.execute(
        "SELECT index_id,config_id,dimension,state FROM retrieval_indexes "
        "WHERE workspace_id=? AND document_id=? AND snapshot_id=? AND config_id=? AND state='ready'",
        (workspace, document, snapshot, config_id),
    ).fetchone()


def prepare(args: argparse.Namespace) -> dict:
    benchmark = load_frozen_benchmark(args.benchmark_root)
    papers = {paper["paper_id"]: paper for paper in benchmark.corpus_manifest["papers"]}
    selected = tuple(args.paper or PILOT_PAPERS)
    if len(set(selected)) != len(selected) or any(paper not in PILOT_PAPERS for paper in selected):
        raise ValueError("selected papers must be unique approved pilot dependencies; P05 is deferred")
    if os.environ.get("USE_HUB_KERNELS") not in (None, "NO"):
        raise RuntimeError("USE_HUB_KERNELS must be unset or NO before preparation")
    db_path = args.storage_root / "state.sqlite3"
    if db_path.exists():
        probe = SQLiteDatabase(db_path)
        with probe.connection() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version != 9:
            raise RuntimeError(f"existing evaluation database is schema {version}, expected 9; refusing migration")
    database = SQLiteDatabase(db_path)
    repository = LocalRepository(database, AssetStore(args.storage_root / "assets"))
    repository.initialize()
    for workspace_id in GROUP_WORKSPACES.values():
        repository.create_workspace(workspace_id)
    extraction = ExtractionConfig(model_root=args.extraction_models)
    extraction.verify_parser_runtime()
    extraction.verify_models()
    ingestion = IngestionService(repository, extraction)
    retriever = SQLiteEvidenceRetriever(repository)
    runtime = QwenRuntimeConfig(
        python_executable=args.worker_python, model_dir=args.embedding_model,
        device="cuda", quantization="bnb-nf4-double", compute_dtype="bfloat16",
        attn_implementation="sdpa", dimension=2048, normalized=True,
        min_pixels=4096, max_length=8192, evidence_representation="canonical-v1",
    )
    results = []
    with QwenEmbeddingAdapter(runtime) as adapter:
        adapter.ensure_ready()
        manifest = adapter.runtime_manifest
        if (manifest.get("model_type"), manifest.get("device"), manifest.get("quantization"),
                manifest.get("hidden_size"), manifest.get("model_safetensors_sha256")) != (
                "qwen3_vl", "cuda", "bnb-nf4-double", 2048, runtime.model_safetensors_sha256):
            raise RuntimeError("worker runtime differs from the approved local CUDA/NF4 configuration")
        for paper_id in selected:
            paper = papers[paper_id]
            source_path = args.corpus_root / paper["filename"]
            digest = _sha(source_path)
            if digest != paper["expected_sha256"]:
                raise RuntimeError(f"{paper_id}: original PDF fingerprint mismatch")
            with pymupdf.open(source_path) as document:
                pages = len(document)
            if pages != paper["physical_pdf_pages"]:
                raise RuntimeError(f"{paper_id}: physical page count mismatch")
            workspace = GROUP_WORKSPACES[PAPER_GROUP[paper_id]]
            source_bytes = source_path.read_bytes()
            document = repository.register_pdf(workspace, paper_id=paper_id,
                source_filename=paper["filename"], pdf_bytes=source_bytes)
            began = time.perf_counter()
            extracted = ingestion.extract(workspace, document.document_id)
            extraction_seconds = time.perf_counter() - began
            completed = repository.completed_snapshot(workspace, extracted.snapshot.snapshot_id)
            if (completed.snapshot.status != "completed" or completed.snapshot.pdf_sha256 != digest or
                    completed.snapshot.document_id != document.document_id):
                raise RuntimeError(f"{paper_id}: completed snapshot binding failed")
            evidence_counts = {
                "text": sum(isinstance(item, TextEvidence) for item in completed.collection.evidence),
                "table": sum(isinstance(item, TableEvidence) for item in completed.collection.evidence),
                "figure": sum(isinstance(item, FigureEvidence) for item in completed.collection.evidence),
                "table_cells": sum(len(item.cells) for item in completed.collection.evidence
                    if isinstance(item, TableEvidence)),
                "caption_relationships": len(completed.collection.relationships),
            }
            verified_visual_assets = 0
            for item in completed.collection.evidence:
                ref = getattr(item, "crop", None)
                if ref is not None:
                    asset_path = repository.resolve_snapshot_asset(workspace, completed.snapshot.snapshot_id, ref)
                    if _sha(asset_path) != ref.content_sha256:
                        raise RuntimeError(f"{paper_id}: visual asset provenance digest mismatch")
                    verified_visual_assets += 1
            services = {policy: LocalEmbeddingService(repository, retriever, adapter,
                evidence_representation=policy) for policy in POLICIES}
            expected_configs = {service.configuration.identity for service in services.values()}
            with database.connection() as connection:
                ready_configs = {row[0] for row in connection.execute(
                    "SELECT config_id FROM retrieval_indexes WHERE workspace_id=? AND document_id=? "
                    "AND snapshot_id=? AND state='ready'", (workspace, document.document_id,
                    completed.snapshot.snapshot_id))}
            if ready_configs - expected_configs:
                raise RuntimeError(f"{paper_id}: incompatible ready index configuration exists")
            policy_results = {}
            for policy in POLICIES:
                service = services[policy]
                with database.connection() as connection:
                    ready = _existing_index(connection, workspace, document.document_id,
                        completed.snapshot.snapshot_id, service.configuration.identity)
                if ready:
                    index_id = ready["index_id"]
                    built = None
                else:
                    built = service.index_document(workspace, document.document_id,
                        batch_size=args.batch_size)
                    index_id = built.index_id
                with database.connection() as connection:
                    index_row = connection.execute(
                        "SELECT index_id,config_id,dimension,state FROM retrieval_indexes WHERE workspace_id=? AND index_id=?",
                        (workspace, index_id),
                    ).fetchone()
                    row_counts = connection.execute(
                        "SELECT count(*) FROM retrieval_vectors WHERE workspace_id=? AND index_id=?",
                        (workspace, index_id),
                    ).fetchone()[0]
                    kind_rows = connection.execute(
                        "SELECT representation_kind,count(*) FROM retrieval_representations "
                        "WHERE workspace_id=? AND index_id=? GROUP BY representation_kind ORDER BY representation_kind",
                        (workspace, index_id)).fetchall()
                    exclusion_rows = connection.execute(
                        "SELECT reason,count(*) FROM retrieval_exclusions WHERE workspace_id=? AND index_id=? "
                        "GROUP BY reason ORDER BY reason", (workspace, index_id)).fetchall()
                service.retriever.validate_index_binding(workspace, index_id, service.configuration,
                    document_id=document.document_id, snapshot_id=completed.snapshot.snapshot_id,
                    paper_id=paper_id, pdf_sha256=digest,
                    extraction_revision=completed.snapshot.extraction_revision,
                    pipeline_version=completed.snapshot.pipeline_version,
                    schema_version=completed.snapshot.schema_version, require_runtime_bound=True)
                hits = service.query(workspace, "synthetic local diagnostic query about a research paper",
                    top_k=2, paper_ids=[paper_id], index_id=index_id)
                if not hits:
                    raise RuntimeError(f"{paper_id}: local retrieval smoke returned no hits under {policy}")
                policy_results[policy] = {
                    "index_id": index_id, "configuration_identity": service.configuration.identity,
                    "dimension": index_row["dimension"], "state": index_row["state"],
                    "representation_count": row_counts,
                    "representation_kinds": {row[0]: row[1] for row in kind_rows},
                    "exclusions": {row[0]: row[1] for row in exclusion_rows},
                    "execution_batch_size": (args.batch_size or runtime.max_batch_size),
                    "embedding_seconds": (0.0 if built is None else built.embedding_elapsed_seconds),
                    "index_publication_seconds": (0.0 if built is None else built.publication_elapsed_seconds),
                    "construction_seconds": (0.0 if built is None else built.construction_elapsed_seconds),
                    "reused": built is None, "diagnostic_query_hits": len(hits),
                }
                progress = {"benchmark_version": benchmark.version, "benchmark_fingerprints": benchmark.fingerprints,
                    "paper_id": paper_id, "workspace_id": workspace, "document_id": document.document_id,
                    "pdf_sha256": digest, "snapshot_id": completed.snapshot.snapshot_id,
                    "pipeline_version": completed.snapshot.pipeline_version,
                    "schema_version": completed.snapshot.schema_version,
                    "indexes": policy_results, "status": "in_progress"}
                _write_json(args.storage_root / "manifests" / f"{paper_id}.json", progress)
            if len(policy_results) != 2 or len({item["configuration_identity"] for item in policy_results.values()}) != 2:
                raise RuntimeError(f"{paper_id}: dual representation policy identities are not distinct")
            _write_json(args.storage_root / "manifests" / f"{paper_id}.json", {
                "benchmark_version": benchmark.version, "benchmark_fingerprints": benchmark.fingerprints,
                "paper_id": paper_id, "workspace_id": workspace, "document_id": document.document_id,
                "pdf_sha256": digest, "snapshot_id": completed.snapshot.snapshot_id,
                "pipeline_version": completed.snapshot.pipeline_version,
                "schema_version": completed.snapshot.schema_version, "indexes": policy_results,
                "status": "ready"})
            results.append({"paper_id": paper_id, "workspace_id": workspace,
                "document_id": document.document_id, "snapshot_id": completed.snapshot.snapshot_id,
                "source_sha256": digest, "physical_pages": pages, "snapshot_reused": extracted.reused,
                "extraction_seconds": extraction_seconds, "pipeline_version": completed.snapshot.pipeline_version,
                "schema_version": completed.snapshot.schema_version,
                "evidence_counts": evidence_counts, "verified_visual_assets": verified_visual_assets,
                "diagnostic_count": len(extracted.manifest.diagnostics),
                "parser_diagnostic_count": len(extracted.manifest.parser_diagnostics),
                "indexes": policy_results})
    routed = {case["case_id"]: route_case(case, GROUP_WORKSPACES) for case in benchmark.cases}
    if len(routed) != 40:
        raise RuntimeError("not every frozen case routed exactly once")
    pilot = [case for case in benchmark.cases if case["case_id"] in PILOT_CASE_IDS]
    if {case["case_id"] for case in pilot} != set(PILOT_CASE_IDS):
        raise RuntimeError("approved pilot cases are incomplete")
    for case in pilot:
        route_case(case, GROUP_WORKSPACES)
    return {"prepared": results, "routed_case_count": len(routed),
        "pilot_case_ids": list(PILOT_CASE_IDS), "deferred_paper": "P05",
        "runtime": {"model_id": runtime.model_id, "revision": runtime.revision,
                    "worker_python": str(runtime.python_executable), "device": manifest["device"],
                    "quantization": manifest["quantization"], "dimension": manifest["hidden_size"]}}


def status(storage_root: Path) -> dict:
    """Read current local preparation state without initializing application services."""
    db_path = storage_root / "state.sqlite3"
    if not db_path.is_file():
        return {"database_exists": False, "storage_root": str(storage_root)}
    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        workspaces = [row[0] for row in connection.execute(
            "SELECT workspace_id FROM workspaces ORDER BY workspace_id")]
        papers = []
        for document in connection.execute(
                "SELECT workspace_id,document_id,paper_id,pdf_sha256 FROM documents ORDER BY paper_id"):
            snapshot = connection.execute(
                "SELECT snapshot_id,status,pipeline_version,schema_version,pdf_sha256 FROM snapshots "
                "WHERE workspace_id=? AND document_id=? ORDER BY created_at DESC LIMIT 1",
                (document["workspace_id"], document["document_id"])).fetchone()
            indexes = [dict(row) for row in connection.execute(
                "SELECT index_id,config_id,dimension,state FROM retrieval_indexes "
                "WHERE workspace_id=? AND document_id=? ORDER BY config_id",
                (document["workspace_id"], document["document_id"]))]
            papers.append({"paper_id": document["paper_id"], "workspace_id": document["workspace_id"],
                "document_id": document["document_id"], "pdf_sha256": document["pdf_sha256"],
                "snapshot": None if snapshot is None else dict(snapshot), "indexes": indexes})
    finally:
        connection.close()
    return {"database_exists": True, "schema_version": version,
        "storage_root": str(storage_root), "workspaces": workspaces, "papers": papers}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--benchmark-root", type=Path,
        default=Path(__file__).parents[1] / "phase6c5" / "final")
    parser.add_argument("--extraction-models", type=Path)
    parser.add_argument("--worker-python", type=Path)
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument("--paper", action="append", choices=PILOT_PAPERS)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--status", action="store_true", help="inspect persisted preparation state read-only")
    args = parser.parse_args()
    if args.status:
        print(json.dumps(status(args.storage_root), sort_keys=True, indent=2))
        return 0
    if not all((args.corpus_root, args.extraction_models, args.worker_python, args.embedding_model)):
        parser.error("preparation requires --corpus-root, --extraction-models, --worker-python, and --embedding-model")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    print(json.dumps(prepare(args), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
