"""Workspace-scoped persistence for source documents and canonical evidence."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from pydantic import TypeAdapter, ValidationError

from scholarlens.core.evidence import (
    AssetReference,
    CaptionRelationship,
    CanonicalEvidence,
    EvidenceCollection,
)
from scholarlens.core.provenance import SourceDocument
from scholarlens.storage.assets import AssetIntegrityError, AssetStore, StagedAsset
from scholarlens.storage.database import SQLiteDatabase


class StorageError(RuntimeError):
    """Base error for scoped persistence operations."""


class NotFoundError(StorageError):
    """A workspace-scoped record does not exist."""


class OwnershipError(StorageError):
    """Persisted ownership or provenance does not match the requested scope."""


class DocumentLimitExceeded(StorageError):
    """A workspace already contains the maximum number of PDFs."""


class SnapshotStateError(StorageError):
    """A snapshot cannot transition from its current lifecycle state."""


class PersistenceValidationError(StorageError):
    """Canonical JSON or indexed metadata failed validation."""


@dataclass(frozen=True)
class ExtractionSnapshot:
    workspace_id: str
    snapshot_id: str
    document_id: str
    pdf_sha256: str
    extraction_revision: str
    pipeline_version: str
    schema_version: str
    status: str
    created_at: str
    completed_at: str | None


@dataclass(frozen=True)
class CompletedExtraction:
    snapshot: ExtractionSnapshot
    collection: EvidenceCollection


@dataclass(frozen=True)
class RegisteredSnapshotAsset:
    asset_id: str
    snapshot_id: str
    relative_path: str
    content_sha256: str
    media_type: str
    role: str


@dataclass(frozen=True)
class RecoveryReport:
    staging_files: tuple[str, ...]
    orphaned_files: tuple[str, ...]
    missing_registered_assets: tuple[str, ...]
    corrupt_registered_assets: tuple[str, ...]
    removed_staging_files: tuple[str, ...] = ()


_EVIDENCE_ADAPTER = TypeAdapter(CanonicalEvidence)
_MAX_DOCUMENTS = 5


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(model: object) -> str:
    return json.dumps(model, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _loads_unique(raw: str) -> object:
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=object_pairs, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid JSON number: {value}")))


class LocalRepository:
    """Local persistence API; every data access carries an explicit workspace ID."""

    def __init__(self, database: SQLiteDatabase, assets: AssetStore) -> None:
        self.database = database
        self.assets = assets

    def initialize(self) -> None:
        self.database.initialize()
        (self.assets.root / "assets").mkdir(exist_ok=True)
        self._drain_deletion_queue()

    def _drain_deletion_queue(self) -> None:
        with self.database.connection() as connection:
            rows = connection.execute("SELECT deletion_id,relative_path FROM research_deletion_queue ORDER BY queued_at_utc,relative_path").fetchall()
        for row in rows:
            path = self.assets.resolve_relative(row["relative_path"])
            path.unlink(missing_ok=True)
            with self.database.transaction() as connection:
                connection.execute("DELETE FROM research_deletion_queue WHERE deletion_id=? AND relative_path=?",
                    (row["deletion_id"], row["relative_path"]))

    def delete_workspace(self, workspace_id: str) -> None:
        """Delete one workspace's records and queue its owned files for restart-safe cleanup."""
        deletion_id = uuid.uuid4().hex
        with self.database.transaction() as connection:
            workspace = self._require_workspace(connection, workspace_id)
            if connection.execute("SELECT 1 FROM research_executor_lease WHERE singleton=1").fetchone() is not None:
                raise PersistenceValidationError("workspace deletion requires the local research executor to be released")
            namespace = workspace["storage_key"]
            asset_paths = [row["relative_path"] for row in connection.execute(
                "SELECT relative_path FROM assets WHERE workspace_id=?", (workspace_id,)).fetchall()]
            asset_root = self.assets.root / "assets" / namespace
            if asset_root.exists() and not asset_root.is_symlink():
                asset_paths.extend(path.relative_to(self.assets.root).as_posix() for path in asset_root.rglob("*")
                    if path.is_file() and not path.is_symlink())
            staging = self.assets.root / "staging" / namespace
            if staging.exists() and not staging.is_symlink():
                asset_paths.extend(path.relative_to(self.assets.root).as_posix() for path in staging.rglob("*")
                    if path.is_file() and not path.is_symlink())
            asset_paths = sorted(set(asset_paths))
            for relative in asset_paths:
                connection.execute("INSERT INTO research_deletion_queue VALUES (?,?,?)", (deletion_id, relative, _now()))
            connection.execute("PRAGMA defer_foreign_keys=ON")
            for table in ("research_result_dependencies", "research_results", "research_attempts",
                          "research_prepared_requests", "research_payload_blobs", "research_stage_state",
                          "research_stages", "research_operation_state", "research_operation_source_status",
                          "research_operations", "research_authorizations", "research_manifest_bindings",
                          "research_manifests", "research_cache_entries"):
                if table == "research_payload_blobs":
                    connection.execute("DELETE FROM research_payload_blobs WHERE workspace_id=?", (workspace_id,))
                else:
                    connection.execute(f"DELETE FROM {table} WHERE workspace_id=?", (workspace_id,))
            connection.execute("DELETE FROM active_workspace WHERE workspace_id=?", (workspace_id,))
            for table in ("caption_relationships", "evidence_assets", "evidence", "retrieval_representations",
                          "retrieval_exclusions", "retrieval_vectors", "retrieval_indexes", "snapshots",
                          "documents", "assets"):
                connection.execute(f"DELETE FROM {table} WHERE workspace_id=?", (workspace_id,))
            connection.execute("DELETE FROM workspaces WHERE workspace_id=?", (workspace_id,))
        # Queue entries survive a crash after the relational commit and are drained on initialize.
        self._drain_deletion_queue()
        for base in (self.assets.root / "assets" / namespace, self.assets.root / "staging" / namespace):
            if base.exists() and not base.is_symlink():
                for path in sorted(base.rglob("*"), reverse=True):
                    if path.is_dir() and not path.is_symlink():
                        path.rmdir()
                base.rmdir()

    @staticmethod
    def _same_collection(left: EvidenceCollection, right: EvidenceCollection) -> bool:
        return left.evidence == right.evidence and sorted(_json(rel.model_dump(mode="json")) for rel in left.relationships) == sorted(_json(rel.model_dump(mode="json")) for rel in right.relationships)

    def create_workspace(self, workspace_id: str, *, activate: bool = False) -> None:
        if not isinstance(workspace_id, str) or not workspace_id:
            raise ValueError("workspace_id is required")
        with self.database.transaction() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO workspaces(workspace_id, storage_key, created_at) VALUES (?, ?, ?)",
                (workspace_id, uuid.uuid4().hex, _now()),
            )
            active = connection.execute("SELECT workspace_id FROM active_workspace WHERE singleton=1").fetchone()
            if activate or active is None:
                connection.execute(
                    "INSERT INTO active_workspace(singleton, workspace_id) VALUES (1, ?) "
                    "ON CONFLICT(singleton) DO UPDATE SET workspace_id=excluded.workspace_id",
                    (workspace_id,),
                )

    def set_active_workspace(self, workspace_id: str) -> None:
        with self.database.transaction() as connection:
            workspace = self._require_workspace(connection, workspace_id)
            connection.execute(
                "INSERT INTO active_workspace(singleton, workspace_id) VALUES (1, ?) "
                "ON CONFLICT(singleton) DO UPDATE SET workspace_id=excluded.workspace_id",
                (workspace_id,),
            )

    def active_workspace(self) -> str | None:
        with self.database.connection() as connection:
            row = connection.execute("SELECT workspace_id FROM active_workspace WHERE singleton=1").fetchone()
            return None if row is None else str(row["workspace_id"])

    def register_pdf(
        self,
        workspace_id: str,
        *,
        paper_id: str,
        source_filename: str,
        pdf_bytes: bytes,
    ) -> SourceDocument:
        """Register immutable bytes; same-workspace duplicate fingerprints reuse identity."""
        if not isinstance(pdf_bytes, bytes) or not pdf_bytes:
            raise ValueError("PDF bytes must be nonempty")
        if b"%PDF-" not in pdf_bytes[:1024]:
            raise ValueError("source bytes do not contain a PDF header")
        if not paper_id or not source_filename:
            raise ValueError("paper_id and the exact source filename are required")
        digest = hashlib.sha256(pdf_bytes).hexdigest()
        with self.database.transaction() as connection:
            workspace = self._require_workspace(connection, workspace_id)
            existing = connection.execute(
                "SELECT * FROM documents WHERE workspace_id=? AND pdf_sha256=?",
                (workspace_id, digest),
            ).fetchone()
            if existing is not None:
                document = self._source_document(existing)
                self._verify_source_asset(connection, document)
                return document
            count = connection.execute(
                "SELECT count(*) FROM documents WHERE workspace_id=?", (workspace_id,)
            ).fetchone()[0]
            if count >= _MAX_DOCUMENTS:
                raise DocumentLimitExceeded("a workspace may contain at most five distinct PDFs")
            if connection.execute("SELECT 1 FROM documents WHERE workspace_id=? AND paper_id=?", (workspace_id, paper_id)).fetchone():
                raise OwnershipError("paper ID already belongs to a different document in this workspace")
            document_id = "doc_" + uuid.uuid4().hex
            source_document = SourceDocument.from_pdf(
                workspace_id=workspace_id, paper_id=paper_id, document_id=document_id,
                source_filename=source_filename, pdf_bytes=pdf_bytes,
            )
            staged = self.assets.stage(
                pdf_bytes, namespace=workspace["storage_key"], role="source_pdf",
                media_type="application/pdf", expected_sha256=source_document.pdf_sha256,
            )
            placed = False
            try:
                relative_path = self.assets.place(staged)
                placed = True
                created_at = _now()
                connection.execute(
                    "INSERT INTO assets(workspace_id, asset_id, content_sha256, media_type, role, relative_path, "
                    "owner_document_id, owner_snapshot_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                    (workspace_id, staged.asset_id, digest, staged.media_type, staged.role, relative_path, document_id, created_at),
                )
                connection.execute(
                    "INSERT INTO documents(workspace_id, document_id, paper_id, source_filename, pdf_sha256, source_asset_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (workspace_id, document_id, paper_id, source_filename, digest, staged.asset_id, created_at),
                )
            except BaseException:
                self.assets.discard_staged(staged, namespace=workspace["storage_key"], snapshot_id=None)
                raise
        return source_document

    def get_document(self, workspace_id: str, document_id: str) -> SourceDocument:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE workspace_id=? AND document_id=?",
                (workspace_id, document_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("document not found in this workspace")
            document = self._source_document(row)
            self._verify_source_asset(connection, document)
            return document

    def read_source_pdf(self, workspace_id: str, document_id: str) -> bytes:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE workspace_id=? AND document_id=?",
                (workspace_id, document_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("document not found in this workspace")
            document = self._source_document(row)
            asset = self._verify_source_asset(connection, document)
            return self.assets.read_verified(asset["relative_path"], asset["content_sha256"])

    def list_documents(self, workspace_id: str) -> tuple[SourceDocument, ...]:
        with self.database.connection() as connection:
            self._require_workspace(connection, workspace_id)
            rows = connection.execute(
                "SELECT * FROM documents WHERE workspace_id=? ORDER BY created_at, document_id",
                (workspace_id,),
            ).fetchall()
            documents = tuple(self._source_document(row) for row in rows)
            for document in documents:
                self._verify_source_asset(connection, document)
            return documents

    def create_snapshot(
        self,
        workspace_id: str,
        document_id: str,
        *,
        pdf_sha256: str,
        extraction_revision: str,
        pipeline_version: str,
        schema_version: str = "1",
    ) -> ExtractionSnapshot:
        if not all((pdf_sha256, extraction_revision, pipeline_version, schema_version)):
            raise ValueError("PDF fingerprint, extraction revision, pipeline and schema versions are required")
        snapshot_id = "snap_" + uuid.uuid4().hex
        created_at = _now()
        with self.database.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE workspace_id=? AND document_id=?",
                (workspace_id, document_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("document not found in this workspace")
            document = self._source_document(row)
            if document.pdf_sha256 != pdf_sha256:
                raise OwnershipError("snapshot PDF fingerprint does not match its source document")
            self._verify_source_asset(connection, document)
            connection.execute(
                "INSERT INTO snapshots(workspace_id, snapshot_id, document_id, pdf_sha256, extraction_revision, "
                "pipeline_version, schema_version, status, failure_reason, created_at, completed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', NULL, ?, NULL)",
                (workspace_id, snapshot_id, document_id, pdf_sha256, extraction_revision, pipeline_version, schema_version, created_at),
            )
            row = connection.execute(
                "SELECT * FROM snapshots WHERE workspace_id=? AND snapshot_id=?",
                (workspace_id, snapshot_id),
            ).fetchone()
            return self._snapshot(row)

    def stage_snapshot_asset(
        self,
        workspace_id: str,
        snapshot_id: str,
        content: bytes,
        *,
        role: str,
        media_type: str,
        expected_sha256: str | None = None,
    ) -> StagedAsset:
        if role not in {"visual_crop", "parser_artifact"}:
            raise ValueError("snapshot assets must be crops or parser artifacts")
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT s.status, w.storage_key FROM snapshots s JOIN workspaces w USING(workspace_id) "
                "WHERE s.workspace_id=? AND s.snapshot_id=?",
                (workspace_id, snapshot_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("snapshot not found in this workspace")
            if row["status"] != "pending":
                raise SnapshotStateError("assets can only be staged for a pending snapshot")
        return self.assets.stage(
            content, namespace=row["storage_key"], snapshot_id=snapshot_id, role=role, media_type=media_type,
            expected_sha256=expected_sha256,
        )

    def publish_snapshot(
        self,
        workspace_id: str,
        snapshot_id: str,
        collection: EvidenceCollection,
        *,
        staged_assets: Iterable[StagedAsset] = (),
    ) -> ExtractionSnapshot:
        """Place validated assets, then commit evidence and completion in one DB transaction."""
        if isinstance(collection, EvidenceCollection):
            collection = EvidenceCollection.model_validate_json(collection.model_dump_json())
        else:
            collection = EvidenceCollection.model_validate_json(json.dumps(collection, ensure_ascii=False))
        staged_assets = tuple(staged_assets)
        by_asset_id = {item.asset_id: item for item in staged_assets}
        if len(by_asset_id) != len(staged_assets):
            raise PersistenceValidationError("duplicate staged asset identity")
        with self.database.transaction() as connection:
            snapshot_row = connection.execute(
                "SELECT * FROM snapshots WHERE workspace_id=? AND snapshot_id=?",
                (workspace_id, snapshot_id),
            ).fetchone()
            if snapshot_row is None:
                raise NotFoundError("snapshot not found in this workspace")
            snapshot = self._snapshot(snapshot_row)
            if snapshot.status == "completed":
                saved = self._load_collection(connection, snapshot)
                if self._same_collection(saved, collection):
                    workspace_row = self._require_workspace(connection, workspace_id)
                    for staged in staged_assets:
                        if staged.namespace != workspace_row["storage_key"] or staged.snapshot_id != snapshot_id:
                            raise OwnershipError("staged asset belongs to a different snapshot")
                        self.assets._validate_staged(staged)
                        row = connection.execute("SELECT * FROM assets WHERE workspace_id=? AND asset_id=? AND owner_snapshot_id=?", (workspace_id, staged.asset_id, snapshot_id)).fetchone()
                        if row is None or any((row["relative_path"] != staged.relative_path, row["content_sha256"] != staged.content_sha256, row["media_type"] != staged.media_type, row["role"] != staged.role)):
                            raise SnapshotStateError("retry includes an unregistered or incompatible asset")
                        self.assets.validate_registered_path(row["relative_path"], namespace=workspace_row["storage_key"], asset_id=row["asset_id"], media_type=row["media_type"])
                        self.assets.read_verified(row["relative_path"], row["content_sha256"])
                    return snapshot
                raise SnapshotStateError("completed snapshot cannot be republished with different content")
            if snapshot.status != "pending":
                raise SnapshotStateError("only pending snapshots can be published")
            workspace_row = self._require_workspace(connection, workspace_id)
            try:
                for staged in staged_assets:
                    self.assets.verify_staged(staged, namespace=workspace_row["storage_key"], snapshot_id=snapshot_id)
            except (AssetIntegrityError, ValueError) as exc:
                raise PersistenceValidationError(str(exc)) from exc
            document_row = connection.execute(
                "SELECT * FROM documents WHERE workspace_id=? AND document_id=?",
                (workspace_id, snapshot.document_id),
            ).fetchone()
            if document_row is None:
                raise OwnershipError("snapshot source document is missing from this workspace")
            document = self._source_document(document_row)
            self._verify_source_asset(connection, document)
            self._validate_collection(collection, snapshot, document)

            referenced: dict[str, AssetReference] = {}
            for item in collection.evidence:
                crop = getattr(item, "crop", None)
                if crop is not None:
                    previous = referenced.get(crop.asset_id)
                    if previous is not None and previous != crop:
                        raise PersistenceValidationError("one asset ID has conflicting evidence references")
                    referenced[crop.asset_id] = crop
            for asset_id, reference in referenced.items():
                staged = by_asset_id.get(asset_id)
                if staged is not None:
                    if staged.role != "visual_crop":
                        raise PersistenceValidationError("canonical crops require visual-crop assets")
                    if (staged.content_sha256, staged.media_type) != (reference.content_sha256, reference.media_type):
                        raise PersistenceValidationError("staged asset does not match canonical evidence reference")
                else:
                    self._verify_snapshot_asset(connection, workspace_id, snapshot_id, reference)
            for staged in staged_assets:
                if staged.asset_id not in referenced:
                    # Parser artifacts may be kept for a later phase; crops must be referenced.
                    if staged.role == "visual_crop":
                        raise PersistenceValidationError("staged visual crop is not referenced by canonical evidence")

            placed: dict[str, str] = {}
            try:
                for staged in staged_assets:
                    placed[staged.asset_id] = self.assets.place(staged)
            except AssetIntegrityError as exc:
                raise PersistenceValidationError(str(exc)) from exc

            created_at = _now()
            for staged in staged_assets:
                connection.execute(
                    "INSERT INTO assets(workspace_id, asset_id, content_sha256, media_type, role, relative_path, "
                    "owner_document_id, owner_snapshot_id, created_at) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                    (workspace_id, staged.asset_id, staged.content_sha256, staged.media_type, staged.role, placed[staged.asset_id], snapshot_id, created_at),
                )
            for ordinal, item in enumerate(collection.evidence):
                canonical = _json(item.model_dump(mode="json"))
                connection.execute(
                    "INSERT INTO evidence(workspace_id, snapshot_id, document_id, evidence_id, ordinal, modality, page_number, "
                    "extraction_revision, pipeline_version, pdf_sha256, canonical_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (workspace_id, snapshot_id, snapshot.document_id, item.evidence_id, ordinal, item.modality, item.page_number, item.extraction_revision, item.pipeline_version, item.pdf_sha256, canonical),
                )
                crop = getattr(item, "crop", None)
                if crop is not None:
                    self._verify_snapshot_asset(connection, workspace_id, snapshot_id, crop)
                    connection.execute(
                        "INSERT INTO evidence_assets(workspace_id, snapshot_id, evidence_id, asset_id, content_sha256) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (workspace_id, snapshot_id, item.evidence_id, crop.asset_id, crop.content_sha256),
                    )
            for relationship in collection.relationships:
                connection.execute(
                    "INSERT INTO caption_relationships(workspace_id, snapshot_id, source_evidence_id, target_evidence_id, canonical_json) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (workspace_id, snapshot_id, relationship.source_evidence_id, relationship.target_evidence_id, _json(relationship.model_dump(mode="json"))),
                )
            completed_at = _now()
            connection.execute(
                "UPDATE snapshots SET status='completed', completed_at=? WHERE workspace_id=? AND snapshot_id=? AND status='pending'",
                (completed_at, workspace_id, snapshot_id),
            )
            row = connection.execute(
                "SELECT * FROM snapshots WHERE workspace_id=? AND snapshot_id=?",
                (workspace_id, snapshot_id),
            ).fetchone()
            return self._snapshot(row)

    def fail_snapshot(self, workspace_id: str, snapshot_id: str, reason: str) -> ExtractionSnapshot:
        if not reason:
            raise ValueError("failure reason is required")
        with self.database.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM snapshots WHERE workspace_id=? AND snapshot_id=?",
                (workspace_id, snapshot_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("snapshot not found in this workspace")
            if row["status"] != "pending":
                raise SnapshotStateError("only pending snapshots can be failed")
            connection.execute(
                "UPDATE snapshots SET status='failed', failure_reason=? WHERE workspace_id=? AND snapshot_id=?",
                (reason, workspace_id, snapshot_id),
            )
            updated = connection.execute(
                "SELECT * FROM snapshots WHERE workspace_id=? AND snapshot_id=?",
                (workspace_id, snapshot_id),
            ).fetchone()
            return self._snapshot(updated)

    def latest_completed_on(self, connection: sqlite3.Connection, workspace_id: str, document_id: str) -> CompletedExtraction:
        """Load and verify the newest completed extraction using an existing connection/snapshot."""
        document_row = connection.execute(
            "SELECT * FROM documents WHERE workspace_id=? AND document_id=?",
            (workspace_id, document_id),
        ).fetchone()
        if document_row is None:
            raise NotFoundError("document not found in this workspace")
        document = self._source_document(document_row)
        self._verify_source_asset(connection, document)
        row = connection.execute(
            "SELECT * FROM snapshots WHERE workspace_id=? AND document_id=? AND status='completed' "
            "ORDER BY completed_at DESC, created_at DESC, snapshot_id DESC LIMIT 1",
            (workspace_id, document_id),
        ).fetchone()
        if row is None:
            raise NotFoundError("no completed extraction exists for this document")
        snapshot = self._snapshot(row)
        return CompletedExtraction(snapshot, self._load_collection(connection, snapshot))

    def latest_completed(self, workspace_id: str, document_id: str) -> CompletedExtraction:
        with self.database.transaction(immediate=False) as connection:
            return self.latest_completed_on(connection, workspace_id, document_id)

    def compatible_completed(self, workspace_id: str, document_id: str, *, pdf_sha256: str,
                             extraction_revision: str, pipeline_version: str,
                             schema_version: str) -> CompletedExtraction | None:
        """Return the newest exact configuration match through canonical integrity checks."""
        with self.database.connection() as connection:
            document = self.get_document(workspace_id, document_id)
            if document.pdf_sha256 != pdf_sha256:
                raise OwnershipError("requested PDF fingerprint differs from the registered source")
            row = connection.execute(
                "SELECT * FROM snapshots WHERE workspace_id=? AND document_id=? AND pdf_sha256=? "
                "AND extraction_revision=? AND pipeline_version=? AND schema_version=? AND status='completed' "
                "ORDER BY completed_at DESC, created_at DESC, snapshot_id DESC LIMIT 1",
                (workspace_id, document_id, pdf_sha256, extraction_revision, pipeline_version, schema_version),
            ).fetchone()
            if row is None:
                return None
            snapshot = self._snapshot(row)
            return CompletedExtraction(snapshot, self._load_collection(connection, snapshot))

    def get_snapshot(self, workspace_id: str, snapshot_id: str) -> ExtractionSnapshot:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM snapshots WHERE workspace_id=? AND snapshot_id=?", (workspace_id, snapshot_id)
            ).fetchone()
            if row is None:
                raise NotFoundError("snapshot not found in this workspace")
            return self._snapshot(row)

    def completed_snapshot(self, workspace_id: str, snapshot_id: str) -> CompletedExtraction:
        """Load one exact completed snapshot and its authoritative canonical evidence."""
        with self.database.transaction(immediate=False) as connection:
            row = connection.execute(
                "SELECT * FROM snapshots WHERE workspace_id=? AND snapshot_id=? AND status='completed'",
                (workspace_id, snapshot_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("completed snapshot not found in this workspace")
            snapshot = self._snapshot(row)
            return CompletedExtraction(snapshot, self._load_collection(connection, snapshot))

    def pending_snapshots(self, workspace_id: str) -> tuple[ExtractionSnapshot, ...]:
        with self.database.connection() as connection:
            self._require_workspace(connection, workspace_id)
            rows = connection.execute(
                "SELECT * FROM snapshots WHERE workspace_id=? AND status='pending' ORDER BY created_at, snapshot_id",
                (workspace_id,),
            ).fetchall()
            return tuple(self._snapshot(row) for row in rows)

    def failed_snapshots(self, workspace_id: str) -> tuple[ExtractionSnapshot, ...]:
        with self.database.connection() as connection:
            self._require_workspace(connection, workspace_id)
            rows = connection.execute(
                "SELECT * FROM snapshots WHERE workspace_id=? AND status='failed' ORDER BY created_at, snapshot_id",
                (workspace_id,),
            ).fetchall()
            return tuple(self._snapshot(row) for row in rows)

    def snapshot_artifact(self, workspace_id: str, snapshot_id: str, role: str) -> tuple[RegisteredSnapshotAsset, bytes]:
        """Read one registered snapshot-owned artifact, checking its stored digest."""
        with self.database.connection() as connection:
            snapshot = self.get_snapshot(workspace_id, snapshot_id)
            if snapshot.status != "completed":
                raise SnapshotStateError("snapshot is not completed")
            rows = connection.execute(
                "SELECT * FROM assets WHERE workspace_id=? AND owner_snapshot_id=? AND role=? AND media_type=?",
                (workspace_id, snapshot_id, "parser_artifact", "application/vnd.scholarlens.extraction+json") if role == "extraction_manifest"
                else (workspace_id, snapshot_id, role, "application/json"),
            ).fetchall()
            if len(rows) != 1:
                raise PersistenceValidationError(f"completed snapshot requires one {role} artifact")
            row = rows[0]
            workspace = self._require_workspace(connection, workspace_id)
            self.assets.validate_registered_path(row["relative_path"], namespace=workspace["storage_key"],
                                                 asset_id=row["asset_id"], media_type=row["media_type"])
            raw = self.assets.read_verified(row["relative_path"], row["content_sha256"])
            asset = RegisteredSnapshotAsset(row["asset_id"], snapshot_id, row["relative_path"],
                                            row["content_sha256"], row["media_type"], row["role"])
            return asset, raw

    def discard_snapshot_staging(self, workspace_id: str, snapshot_id: str) -> tuple[str, ...]:
        """Remove only files staged for a failed attempt after writers have stopped."""
        with self.database.connection() as connection:
            snapshot = self.get_snapshot(workspace_id, snapshot_id)
            if snapshot.status != "failed":
                raise SnapshotStateError("only failed snapshot staging may be discarded")
            workspace = self._require_workspace(connection, workspace_id)
            namespace = workspace["storage_key"]
        stage_dir = self.assets.resolve_relative(f"staging/{namespace}/{snapshot_id}")
        removed = []
        if stage_dir.exists():
            for path in stage_dir.glob("*.stage"):
                relative = path.relative_to(self.assets.root).as_posix()
                if path.is_symlink() or not re.fullmatch(
                    rf"staging/{namespace}/{re.escape(snapshot_id)}/[0-9a-f]{{32}}\.stage", relative
                ):
                    continue
                self.assets.resolve_relative(relative).unlink()
                removed.append(relative)
        return tuple(sorted(removed))

    def get_asset(self, workspace_id: str, asset_id: str) -> bytes:
        with self.database.connection() as connection:
            workspace = self._require_workspace(connection, workspace_id)
            row = connection.execute(
                "SELECT * FROM assets WHERE workspace_id=? AND asset_id=?",
                (workspace_id, asset_id),
            ).fetchone()
            if row is None:
                raise NotFoundError("asset not found in this workspace")
            self.assets.validate_registered_path(row["relative_path"], namespace=workspace["storage_key"], asset_id=row["asset_id"], media_type=row["media_type"])
            return self.assets.read_verified(row["relative_path"], row["content_sha256"])

    def resolve_snapshot_asset(self, workspace_id: str, snapshot_id: str, reference: AssetReference) -> Path:
        """Verify ownership, snapshot binding, path containment and digest, returning the asset path."""
        with self.database.connection() as connection:
            row = self._verify_snapshot_asset(connection, workspace_id, snapshot_id, reference)
            return self.assets.resolve_relative(row["relative_path"])

    def recover(self, workspace_id: str, *, discard_staging: bool = False) -> RecoveryReport:
        """Report interrupted writes; optionally remove only isolated staging files.

        Unregistered destination files are retained as orphans. This is deliberate:
        a crash may have happened after placement but before SQLite commit, and no
        orphan is removed automatically or if another completed record references it.
        Callers must quiesce writers before requesting staging cleanup.
        """
        with self.database.connection() as connection:
            workspace = self._require_workspace(connection, workspace_id)
            namespace = workspace["storage_key"]
            registered_rows = connection.execute(
                "SELECT asset_id, relative_path, content_sha256, media_type FROM assets WHERE workspace_id=?", (workspace_id,)
            ).fetchall()
        for row in registered_rows:
            self.assets.validate_registered_path(row["relative_path"], namespace=namespace, asset_id=row["asset_id"], media_type=row["media_type"])
        registered = {row["relative_path"]: row["content_sha256"] for row in registered_rows}
        stage_root = self.assets.resolve_relative(f"staging/{namespace}")
        staging = sorted(stage_root.glob("*/*.stage")) if stage_root.exists() else []
        removed: list[str] = []
        if discard_staging:
            for path in staging:
                relative = path.relative_to(self.assets.root).as_posix()
                if path.is_symlink():
                    continue
                if not re.fullmatch(rf"staging/{namespace}/(?:source|snap_[0-9a-f]{{32}})/[0-9a-f]{{32}}\.stage", relative):
                    continue
                try:
                    safe = self.assets.resolve_relative(relative)
                except AssetIntegrityError:
                    continue
                if safe.is_file() and safe.name.endswith(".stage"):
                    safe.unlink()
                    removed.append(relative)
            staging = [path for path in staging if path.relative_to(self.assets.root).as_posix() not in removed]
        actual_files = []
        asset_root = self.assets.resolve_relative(f"assets/{namespace}")
        if asset_root.exists():
            for path in asset_root.rglob("*"):
                if path.is_file():
                    relative = path.relative_to(self.assets.root).as_posix()
                    self.assets.resolve_relative(relative)
                    actual_files.append(relative)
        orphaned = sorted(path for path in actual_files if path not in registered)
        missing: list[str] = []
        corrupt: list[str] = []
        for relative, expected in registered.items():
            try:
                actual = self.assets.digest(relative)
            except (OSError, AssetIntegrityError):
                missing.append(relative)
                continue
            if actual != expected:
                corrupt.append(relative)
        return RecoveryReport(
            staging_files=tuple(sorted(path.relative_to(self.assets.root).as_posix() for path in staging)),
            orphaned_files=tuple(orphaned),
            missing_registered_assets=tuple(sorted(missing)),
            corrupt_registered_assets=tuple(sorted(corrupt)),
            removed_staging_files=tuple(sorted(removed)),
        )

    @staticmethod
    def _require_workspace(connection: sqlite3.Connection, workspace_id: str) -> sqlite3.Row:
        row = connection.execute(
            "SELECT workspace_id, storage_key FROM workspaces WHERE workspace_id=?", (workspace_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError("workspace not found")
        return row

    @staticmethod
    def _source_document(row: sqlite3.Row) -> SourceDocument:
        return SourceDocument(
            workspace_id=row["workspace_id"],
            paper_id=row["paper_id"],
            document_id=row["document_id"],
            source_filename=row["source_filename"],
            pdf_sha256=row["pdf_sha256"],
        )

    def _verify_source_asset(self, connection: sqlite3.Connection, document: SourceDocument) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM assets WHERE workspace_id=? AND asset_id=?",
            (document.workspace_id, self._source_asset_id(connection, document)),
        ).fetchone()
        if row is None or row["owner_document_id"] != document.document_id or row["owner_snapshot_id"] is not None:
            raise PersistenceValidationError("source asset ownership is inconsistent with its document")
        if row["role"] != "source_pdf" or row["content_sha256"] != document.pdf_sha256:
            raise PersistenceValidationError("source asset fingerprint is inconsistent with its document")
        workspace = self._require_workspace(connection, document.workspace_id)
        self.assets.validate_registered_path(row["relative_path"], namespace=workspace["storage_key"], asset_id=row["asset_id"], media_type=row["media_type"])
        self.assets.read_verified(row["relative_path"], row["content_sha256"])
        return row

    @staticmethod
    def _source_asset_id(connection: sqlite3.Connection, document: SourceDocument) -> str:
        row = connection.execute(
            "SELECT source_asset_id FROM documents WHERE workspace_id=? AND document_id=?",
            (document.workspace_id, document.document_id),
        ).fetchone()
        if row is None:
            raise NotFoundError("document not found in this workspace")
        return str(row["source_asset_id"])

    @staticmethod
    def _snapshot(row: sqlite3.Row) -> ExtractionSnapshot:
        return ExtractionSnapshot(
            workspace_id=row["workspace_id"], snapshot_id=row["snapshot_id"], document_id=row["document_id"],
            pdf_sha256=row["pdf_sha256"], extraction_revision=row["extraction_revision"],
            pipeline_version=row["pipeline_version"], schema_version=row["schema_version"], status=row["status"],
            created_at=row["created_at"], completed_at=row["completed_at"],
        )

    def _validate_collection(self, collection: EvidenceCollection, snapshot: ExtractionSnapshot, document: SourceDocument) -> None:
        for item in collection.evidence:
            if item.ownership.workspace_id != snapshot.workspace_id or item.ownership.document_id != snapshot.document_id:
                raise OwnershipError("evidence ownership does not match the snapshot workspace and document")
            if item.ownership.paper_id != document.paper_id:
                raise OwnershipError("evidence paper identity does not match the source document")
            if item.pdf_sha256 != snapshot.pdf_sha256 or item.pdf_sha256 != document.pdf_sha256:
                raise OwnershipError("evidence PDF fingerprint does not match the registered source bytes")
            if (item.extraction_revision, item.pipeline_version, item.schema_version) != (
                snapshot.extraction_revision, snapshot.pipeline_version, snapshot.schema_version
            ):
                raise PersistenceValidationError("evidence extraction identity does not match its snapshot")
            if getattr(item, "legacy_provenance", None) is not None and item.legacy_provenance.source_filename != document.source_filename:
                raise PersistenceValidationError("legacy filename does not match the registered source document")

    def _verify_snapshot_asset(
        self,
        connection: sqlite3.Connection,
        workspace_id: str,
        snapshot_id: str,
        reference: AssetReference,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM assets WHERE workspace_id=? AND asset_id=?",
            (workspace_id, reference.asset_id),
        ).fetchone()
        if row is None:
            raise OwnershipError("evidence references an asset absent from this workspace")
        if row["owner_snapshot_id"] != snapshot_id or row["owner_document_id"] is not None:
            raise OwnershipError("evidence references an asset owned by a different extraction snapshot")
        if row["content_sha256"] != reference.content_sha256 or row["media_type"] != reference.media_type:
            raise PersistenceValidationError("asset metadata does not match canonical evidence reference")
        if row["role"] != "visual_crop" or row["media_type"] not in {"image/png", "image/jpeg", "image/webp"}:
            raise PersistenceValidationError("canonical crop requires a supported visual-crop asset")
        workspace = self._require_workspace(connection, workspace_id)
        self.assets.validate_registered_path(row["relative_path"], namespace=workspace["storage_key"], asset_id=row["asset_id"], media_type=row["media_type"])
        self.assets.read_verified(row["relative_path"], row["content_sha256"])
        return row

    def _load_collection(self, connection: sqlite3.Connection, snapshot: ExtractionSnapshot) -> EvidenceCollection:
        rows = connection.execute(
            "SELECT * FROM evidence WHERE workspace_id=? AND snapshot_id=? ORDER BY ordinal",
            (snapshot.workspace_id, snapshot.snapshot_id),
        ).fetchall()
        if [row["ordinal"] for row in rows] != list(range(len(rows))):
            raise PersistenceValidationError("evidence order index is missing or inconsistent")
        records = []
        for row in rows:
            try:
                _loads_unique(row["canonical_json"])
                item = _EVIDENCE_ADAPTER.validate_json(row["canonical_json"])
            except (ValueError, ValidationError, TypeError) as exc:
                raise PersistenceValidationError("persisted canonical evidence is invalid") from exc
            indexed = (
                row["document_id"], row["modality"], row["page_number"], row["extraction_revision"],
                row["pipeline_version"], row["pdf_sha256"],
            )
            canonical = (
                item.ownership.document_id, item.modality, item.page_number, item.extraction_revision,
                item.pipeline_version, item.pdf_sha256,
            )
            if row["evidence_id"] != item.evidence_id or indexed != canonical:
                raise PersistenceValidationError("evidence JSON conflicts with indexed relational metadata")
            if (item.ownership.workspace_id, item.ownership.document_id, item.pdf_sha256,
                item.extraction_revision, item.pipeline_version, item.schema_version) != (
                snapshot.workspace_id, snapshot.document_id, snapshot.pdf_sha256,
                snapshot.extraction_revision, snapshot.pipeline_version, snapshot.schema_version
            ):
                raise PersistenceValidationError("persisted evidence provenance conflicts with its snapshot")
            crop = getattr(item, "crop", None)
            if crop is not None:
                self._verify_snapshot_asset(connection, snapshot.workspace_id, snapshot.snapshot_id, crop)
                link = connection.execute(
                    "SELECT content_sha256 FROM evidence_assets WHERE workspace_id=? AND snapshot_id=? AND evidence_id=? AND asset_id=?",
                    (snapshot.workspace_id, snapshot.snapshot_id, item.evidence_id, crop.asset_id),
                ).fetchone()
                if link is None or link["content_sha256"] != crop.content_sha256:
                    raise PersistenceValidationError("evidence asset index is missing or inconsistent")
            records.append(item)
        relationship_rows = connection.execute(
            "SELECT * FROM caption_relationships WHERE workspace_id=? AND snapshot_id=? "
            "ORDER BY source_evidence_id, target_evidence_id",
            (snapshot.workspace_id, snapshot.snapshot_id),
        ).fetchall()
        relationships = []
        for row in relationship_rows:
            try:
                raw = _loads_unique(row["canonical_json"])
                relationship = CaptionRelationship.model_validate(raw)
            except (ValueError, ValidationError, TypeError) as exc:
                raise PersistenceValidationError("persisted caption relationship is invalid") from exc
            if (row["source_evidence_id"], row["target_evidence_id"]) != (
                relationship.source_evidence_id, relationship.target_evidence_id
            ):
                raise PersistenceValidationError("caption relationship JSON conflicts with indexed metadata")
            relationships.append(relationship)
        indexed_asset_links = connection.execute(
            "SELECT evidence_id, asset_id, content_sha256 FROM evidence_assets "
            "WHERE workspace_id=? AND snapshot_id=?",
            (snapshot.workspace_id, snapshot.snapshot_id),
        ).fetchall()
        expected_asset_links = {
            (item.evidence_id, item.crop.asset_id, item.crop.content_sha256)
            for item in records if getattr(item, "crop", None) is not None
        }
        actual_asset_links = {
            (row["evidence_id"], row["asset_id"], row["content_sha256"])
            for row in indexed_asset_links
        }
        if actual_asset_links != expected_asset_links:
            raise PersistenceValidationError("evidence asset index conflicts with canonical evidence JSON")
        document_row = connection.execute(
            "SELECT * FROM documents WHERE workspace_id=? AND document_id=?",
            (snapshot.workspace_id, snapshot.document_id),
        ).fetchone()
        if document_row is None:
            raise PersistenceValidationError("completed snapshot has no scoped source document")
        document = self._source_document(document_row)
        if document.pdf_sha256 != snapshot.pdf_sha256:
            raise PersistenceValidationError("completed snapshot PDF fingerprint conflicts with its source document")
        self._verify_source_asset(connection, document)
        if any(item.ownership.paper_id != document.paper_id for item in records):
            raise PersistenceValidationError("persisted evidence paper identity conflicts with its source document")
        if any(getattr(item, "legacy_provenance", None) is not None and item.legacy_provenance.source_filename != document.source_filename for item in records):
            raise PersistenceValidationError("persisted legacy filename conflicts with its source document")
        try:
            collection = EvidenceCollection(evidence=tuple(records), relationships=tuple(relationships))
        except ValidationError as exc:
            raise PersistenceValidationError("persisted evidence collection is inconsistent") from exc
        return collection
