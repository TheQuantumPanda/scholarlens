"""Deterministic, fail-closed integrity checks for future Phase 5C.3 runs."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


class ProtocolMismatchError(RuntimeError):
    """A protocol input differs from its explicitly frozen post-closeout hash."""


PROTOCOL_FILES = (
    "experiments/phase5c3/corpus_manifest.json",
    "experiments/phase5c3/questions.json",
    "experiments/phase5c3/retrospective_judgments.json",
    "experiments/phase5c3/run_config.json",
    "experiments/phase5c3/metrics.py",
    "experiments/phase5c3/policies.py",
    "experiments/phase5c3/build_mapping.py",
    "experiments/phase5c3/audit_replay.py",
    "experiments/phase5c3/evaluate.py",
    "experiments/phase5c3/run_integrity.py",
    "backend/src/scholarlens/core/evidence.py",
    "backend/src/scholarlens/core/retrieval.py",
    "backend/src/scholarlens/embedding/planning.py",
    "backend/src/scholarlens/embedding/qwen.py",
    "backend/src/scholarlens/embedding/qwen_worker.py",
    "backend/src/scholarlens/storage/repository.py",
    "backend/src/scholarlens/storage/retrieval.py",
    "backend/src/scholarlens/storage/database.py",
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def create_postcloseout_lock(root: Path) -> dict[str, Any]:
    """Capture a new future-run lock; it does not describe pre-run fingerprints."""
    config_path = root / "experiments/phase5c3/run_config.json"
    corpus_path = root / "experiments/phase5c3/corpus_manifest.json"
    summary_path = root / "artifacts/phase5c3/run-001/extraction_summary.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_docs = {item["paper_id"]: item for item in summary["documents"]}
    snapshots = []
    for entry in corpus["documents"]:
        recorded = summary_docs[entry["paper_id"]]
        snapshots.append({
            "paper_id": entry["paper_id"],
            "document_id": recorded["document_id"],
            "snapshot_id": recorded["snapshot_id"],
            "pdf_sha256": entry["sha256"],
        })
    return {
        "lock_version": "phase5c3-postcloseout-lock-v1",
        "created_after_original_rankings_were_inspected": True,
        "independent_or_held_out": False,
        "provenance_note": "These fingerprints were created for future runs during retrospective closeout; they are not represented as having existed before run-001.",
        "input_sha256": {relative: sha256_file(root / relative) for relative in PROTOCOL_FILES},
        "configuration_path": "experiments/phase5c3/run_config.json",
        "configuration": config,
        "corpus_manifest_path": "experiments/phase5c3/corpus_manifest.json",
        "corpus_manifest_id": corpus["manifest_id"],
        "workspace_db_path": "artifacts/phase5c3/run-001/workspace/state.sqlite3",
        "workspace_id": summary["workspace_id"],
        "snapshots": snapshots,
    }


def validate_protocol_files(root: Path, lock: dict[str, Any]) -> None:
    for relative, expected in lock.get("input_sha256", {}).items():
        path = root / relative
        if not path.is_file():
            raise ProtocolMismatchError(f"protocol input missing: {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise ProtocolMismatchError(f"protocol fingerprint mismatch: {relative}")
    config_path = root / lock["configuration_path"]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config != lock["configuration"]:
        raise ProtocolMismatchError("declared configuration differs from frozen protocol configuration")


def validate_declared_parameters(config: dict[str, Any], *, batch_size: int, device: str = "cuda") -> None:
    if config.get("batch_size") != batch_size:
        raise ProtocolMismatchError("batch-size parameter differs from frozen protocol configuration")
    if config.get("device") != device:
        raise ProtocolMismatchError("device parameter differs from frozen protocol configuration")


def validate_corpus_and_snapshots(
    root: Path,
    lock: dict[str, Any],
    *,
    workspace_db: Path | None = None,
) -> None:
    corpus = json.loads((root / lock["corpus_manifest_path"]).read_text(encoding="utf-8"))
    if corpus["manifest_id"] != lock["corpus_manifest_id"]:
        raise ProtocolMismatchError("corpus manifest identity mismatch")

    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover - project dependency in locked env
        raise ProtocolMismatchError("PyMuPDF is required to validate source PDF page counts") from exc

    expected_docs = {item["paper_id"]: item for item in lock["snapshots"]}
    for entry in corpus["documents"]:
        source = Path(entry["source_path"])
        source = source if source.is_absolute() else root / source
        if not source.is_file():
            raise ProtocolMismatchError(f"source PDF missing: {entry['paper_id']}")
        digest = sha256_file(source)
        if digest != entry["sha256"] or digest != expected_docs[entry["paper_id"]]["pdf_sha256"]:
            raise ProtocolMismatchError(f"source PDF fingerprint mismatch: {entry['paper_id']}")
        with pymupdf.open(source) as pdf:
            if pdf.page_count != entry["pages"]:
                raise ProtocolMismatchError(f"source PDF page-count mismatch: {entry['paper_id']}")

    db_path = workspace_db or root / lock["workspace_db_path"]
    if not db_path.is_file():
        raise ProtocolMismatchError("frozen canonical workspace database missing")
    connection = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        for paper_id, expected in expected_docs.items():
            document = connection.execute(
                "SELECT document_id,pdf_sha256 FROM documents WHERE workspace_id=? AND paper_id=?",
                (lock["workspace_id"], paper_id),
            ).fetchone()
            if document is None or document["document_id"] != expected["document_id"] or document["pdf_sha256"] != expected["pdf_sha256"]:
                raise ProtocolMismatchError(f"document identity mismatch: {paper_id}")
            snapshot = connection.execute(
                "SELECT snapshot_id,pdf_sha256,status FROM snapshots WHERE workspace_id=? AND document_id=? AND snapshot_id=?",
                (lock["workspace_id"], expected["document_id"], expected["snapshot_id"]),
            ).fetchone()
            if snapshot is None or snapshot["pdf_sha256"] != expected["pdf_sha256"] or snapshot["status"] != "completed":
                raise ProtocolMismatchError(f"snapshot identity mismatch: {paper_id}")
    finally:
        connection.close()


def validate_run_protocol(root: Path, lock_path: Path, *, workspace_db: Path | None = None) -> dict[str, Any]:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("lock_version") != "phase5c3-postcloseout-lock-v1":
        raise ProtocolMismatchError("unsupported protocol lock version")
    validate_protocol_files(root, lock)
    validate_corpus_and_snapshots(root, lock, workspace_db=workspace_db)
    return lock
