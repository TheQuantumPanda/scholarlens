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
    audit_manifest_path = root / "artifacts/phase5c3/retrospective-audit-001/audit_manifest.json"
    mapping_path = root / "artifacts/phase5c3/retrospective-audit-001/corrected_mapping.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    audit_manifest = json.loads(audit_manifest_path.read_text(encoding="utf-8"))
    mapping_sha = sha256_file(mapping_path)
    if mapping_sha != audit_manifest.get("source_mapping_sha256"):
        raise ProtocolMismatchError("corrected_mapping.json fingerprint does not match audit_manifest.json")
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
        "audit_manifest_path": "artifacts/phase5c3/retrospective-audit-001/audit_manifest.json",
        "audit_manifest_sha256": sha256_file(audit_manifest_path),
        "retrospective_audit_id": audit_manifest["audit_id"],
        "retrospective_judgments_path": "experiments/phase5c3/retrospective_judgments.json",
        "corrected_mapping_path": "artifacts/phase5c3/retrospective-audit-001/corrected_mapping.json",
        "corrected_mapping_sha256": mapping_sha,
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
        doc_rows = connection.execute(
            "SELECT paper_id FROM documents WHERE workspace_id=?",
            (lock["workspace_id"],),
        ).fetchall()
        if {row["paper_id"] for row in doc_rows} != set(expected_docs):
            raise ProtocolMismatchError("workspace document set differs from frozen protocol lock")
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
            latest = connection.execute(
                "SELECT snapshot_id,pdf_sha256,status FROM snapshots "
                "WHERE workspace_id=? AND document_id=? AND status='completed' "
                "ORDER BY completed_at DESC, created_at DESC, snapshot_id DESC LIMIT 1",
                (lock["workspace_id"], expected["document_id"]),
            ).fetchone()
            if latest is None or latest["snapshot_id"] != expected["snapshot_id"] or latest["pdf_sha256"] != expected["pdf_sha256"]:
                raise ProtocolMismatchError(f"latest completed snapshot mismatch: {paper_id}")
    finally:
        connection.close()


def validate_audited_mapping(
    root: Path,
    lock: dict[str, Any],
    *,
    audit_manifest_path: Path | None = None,
    mapping_path: Path | None = None,
    judgments_path: Path | None = None,
    workspace_db: Path | None = None,
) -> dict[str, Any]:
    manifest_rel = lock.get("audit_manifest_path")
    mapping_rel = lock.get("corrected_mapping_path")
    if not manifest_rel or not mapping_rel or "audit_manifest_sha256" not in lock or "corrected_mapping_sha256" not in lock:
        raise ProtocolMismatchError("protocol lock is missing retrospective audit binding fields")

    resolved_manifest = audit_manifest_path or (root / manifest_rel)
    resolved_mapping = mapping_path or (root / mapping_rel)
    judgments_rel = lock.get("retrospective_judgments_path", "experiments/phase5c3/retrospective_judgments.json")
    resolved_judgments = judgments_path or (root / judgments_rel)
    db_path = workspace_db or (root / lock["workspace_db_path"])

    for label, path in (
        ("audit_manifest.json", resolved_manifest),
        ("corrected_mapping.json", resolved_mapping),
        ("retrospective_judgments.json", resolved_judgments),
        ("workspace database", db_path),
    ):
        if not path.is_file():
            raise ProtocolMismatchError(f"required audited evaluation input missing: {label}")

    if sha256_file(resolved_manifest) != lock["audit_manifest_sha256"]:
        raise ProtocolMismatchError("audit_manifest.json fingerprint mismatch against lock")

    audit_manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    expected_audit_id = lock.get("retrospective_audit_id", "phase5c3-retrospective-audit-v1")
    if audit_manifest.get("audit_id") != expected_audit_id:
        raise ProtocolMismatchError("audit_manifest.json audit_id mismatch")

    actual_mapping_sha = sha256_file(resolved_mapping)
    recorded_files = audit_manifest.get("retrospective_files_sha256", {})
    if (
        actual_mapping_sha != audit_manifest.get("source_mapping_sha256")
        or actual_mapping_sha != recorded_files.get("corrected_mapping.json")
        or actual_mapping_sha != lock["corrected_mapping_sha256"]
    ):
        raise ProtocolMismatchError("corrected_mapping.json fingerprint mismatch against audit_manifest.json")

    actual_judgments_sha = sha256_file(resolved_judgments)
    if actual_judgments_sha != audit_manifest.get("retrospective_judgments_sha256"):
        raise ProtocolMismatchError("retrospective_judgments.json fingerprint mismatch against audit_manifest.json")
    locked_judgments_sha = lock.get("input_sha256", {}).get(judgments_rel)
    if locked_judgments_sha is not None and actual_judgments_sha != locked_judgments_sha:
        raise ProtocolMismatchError("retrospective_judgments.json fingerprint mismatch against lock")

    if "source_identity_audit.json" in recorded_files:
        source_identity_path = resolved_manifest.parent / "source_identity_audit.json"
        if not source_identity_path.is_file() or sha256_file(source_identity_path) != recorded_files["source_identity_audit.json"]:
            raise ProtocolMismatchError("source_identity_audit.json fingerprint mismatch against audit_manifest.json")
        source_identity = json.loads(source_identity_path.read_text(encoding="utf-8"))
        audited_docs = {
            (doc["paper_id"], doc["document_id"], doc["snapshot_id"], doc["pdf_sha256"])
            for doc in source_identity.get("documents", [])
        }
        locked_docs = {
            (doc["paper_id"], doc["document_id"], doc["snapshot_id"], doc["pdf_sha256"])
            for doc in lock["snapshots"]
        }
        if source_identity.get("workspace_id") != lock["workspace_id"] or audited_docs != locked_docs:
            raise ProtocolMismatchError("source_identity_audit.json snapshots differ from locked snapshots")

    mapping = json.loads(resolved_mapping.read_text(encoding="utf-8"))
    judgments = json.loads(resolved_judgments.read_text(encoding="utf-8"))
    if mapping.get("audit_id") != expected_audit_id or judgments.get("audit_id") != expected_audit_id:
        raise ProtocolMismatchError("mapping/judgments audit_id mismatch")

    mapped_questions = mapping.get("questions", [])
    judged_questions = judgments.get("questions", [])
    if [q.get("id") for q in mapped_questions] != [q.get("id") for q in judged_questions]:
        raise ProtocolMismatchError("corrected_mapping.json question IDs differ from retrospective_judgments.json")

    referenced_eids: set[str] = set()
    for mq, jq in zip(mapped_questions, judged_questions, strict=True):
        m_groups = mq.get("groups", [])
        j_groups = jq.get("groups", [])
        if len(m_groups) != len(j_groups) or mq.get("required_group_count") != len(j_groups):
            raise ProtocolMismatchError(f"group count mismatch for {mq.get('id')}")
        for mg, jg in zip(m_groups, j_groups, strict=True):
            if mg.get("label") != jg.get("label"):
                raise ProtocolMismatchError(f"group label mismatch for {mq.get('id')}")
            allowed = set(jg.get("alternatives", []))
            mapped_eids = set(mg.get("evidence_ids", []))
            if not mapped_eids.issubset(allowed):
                raise ProtocolMismatchError(f"mapped evidence_ids fall outside judged alternatives for {mq.get('id')}")
            referenced_eids.update(allowed)
            referenced_eids.update(mapped_eids)

        by_rep = mq.get("groups_by_representation")
        if not isinstance(by_rep, dict) or set(by_rep.keys()) != {"T", "V", "C"}:
            raise ProtocolMismatchError(f"missing representation groups for {mq.get('id')}")
        for rep in ("T", "V", "C"):
            rep_groups = by_rep[rep]
            if len(rep_groups) != len(m_groups):
                raise ProtocolMismatchError(f"{rep} group count mismatch for {mq.get('id')}")
            for rg, mg in zip(rep_groups, m_groups, strict=True):
                if rg.get("label") != mg.get("label"):
                    raise ProtocolMismatchError(f"{rep} group label mismatch for {mq.get('id')}")
                rep_eids = set(rg.get("evidence_ids", []))
                if not rep_eids.issubset(set(mg.get("evidence_ids", []))):
                    raise ProtocolMismatchError(f"{rep} evidence_ids mismatch source groups for {mq.get('id')}")
                referenced_eids.update(rep_eids)

    connection = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    try:
        locked_snapshot_eids: set[str] = set()
        for expected in lock["snapshots"]:
            rows = connection.execute(
                "SELECT e.evidence_id FROM evidence e "
                "JOIN snapshots s USING(workspace_id,snapshot_id,document_id) "
                "WHERE e.workspace_id=? AND e.snapshot_id=? AND e.document_id=? "
                "AND s.pdf_sha256=? AND e.pdf_sha256=? AND s.status='completed'",
                (
                    lock["workspace_id"],
                    expected["snapshot_id"],
                    expected["document_id"],
                    expected["pdf_sha256"],
                    expected["pdf_sha256"],
                ),
            ).fetchall()
            locked_snapshot_eids.update(row[0] for row in rows)
    finally:
        connection.close()

    if not referenced_eids.issubset(locked_snapshot_eids):
        missing = sorted(referenced_eids - locked_snapshot_eids)
        raise ProtocolMismatchError(f"corrected_mapping.json references evidence outside locked snapshots: {missing[:3]}")

    return mapping


def select_locked_completed_extraction(repo: Any, lock: dict[str, Any], workspace_id: str, document_id: str) -> Any:
    if workspace_id != lock["workspace_id"]:
        raise ProtocolMismatchError(f"workspace identity mismatch: {workspace_id}")
    expected_by_doc = {item["document_id"]: item for item in lock["snapshots"]}
    expected = expected_by_doc.get(document_id)
    if expected is None:
        raise ProtocolMismatchError(f"unexpected document in workspace: {document_id}")
    completed = repo.latest_completed(workspace_id, document_id)
    if completed.snapshot.snapshot_id != expected["snapshot_id"] or completed.snapshot.pdf_sha256 != expected["pdf_sha256"]:
        raise ProtocolMismatchError(f"selected completed snapshot mismatch for {expected['paper_id']}")
    return completed


def validate_run_protocol(root: Path, lock_path: Path, *, workspace_db: Path | None = None) -> dict[str, Any]:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock.get("lock_version") != "phase5c3-postcloseout-lock-v1":
        raise ProtocolMismatchError("unsupported protocol lock version")
    validate_protocol_files(root, lock)
    validate_corpus_and_snapshots(root, lock, workspace_db=workspace_db)
    validate_audited_mapping(root, lock, workspace_db=workspace_db)
    return lock
