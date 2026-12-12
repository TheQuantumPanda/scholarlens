"""Versioned SQLite database for application-owned research persistence."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from scholarlens.storage.vector_codec import VECTOR_FORMAT_FLOAT32_LE, encode_vector_f32le


SCHEMA_VERSION = 4


class UnsupportedSchemaVersion(RuntimeError):
    """The database is newer than, or incompatible with, this application."""


class SQLiteDatabase:
    """An explicitly initialized SQLite database with FK checks on every connection."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
            connection.close()
            raise RuntimeError("SQLite foreign-key enforcement could not be enabled")
        return connection

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        """Open a short-lived read connection and always close it."""
        connection = self.connect()
        try:
            yield connection
        finally:
            connection.close()

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create schema v1 once; never guess how to interpret an unknown database."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = self.connect()
        try:
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            tables = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if version not in (0, 1, 2, 3, SCHEMA_VERSION):
                raise UnsupportedSchemaVersion(
                    f"database schema version {version} is not supported (expected {SCHEMA_VERSION})"
                )
            if version == 0 and tables:
                raise UnsupportedSchemaVersion("unversioned database contains application tables")
            if version == 1:
                connection.executescript("""
                    BEGIN IMMEDIATE;
                    CREATE TABLE retrieval_indexes (
                        workspace_id TEXT NOT NULL, index_id TEXT NOT NULL,
                        document_id TEXT NOT NULL, snapshot_id TEXT NOT NULL,
                        config_id TEXT NOT NULL, dimension INTEGER NOT NULL CHECK(dimension > 0),
                        state TEXT NOT NULL CHECK(state IN ('building','ready','failed')),
                        created_at TEXT NOT NULL,
                        PRIMARY KEY(workspace_id,index_id),
                        FOREIGN KEY(workspace_id,document_id) REFERENCES documents(workspace_id,document_id),
                        FOREIGN KEY(workspace_id,snapshot_id,document_id) REFERENCES snapshots(workspace_id,snapshot_id,document_id)
                    );
                    CREATE UNIQUE INDEX retrieval_indexes_active_ready
                        ON retrieval_indexes(workspace_id,document_id,snapshot_id,config_id)
                        WHERE state='ready';
                    CREATE TABLE retrieval_vectors (
                        workspace_id TEXT NOT NULL,index_id TEXT NOT NULL,evidence_id TEXT NOT NULL,
                        representation_id TEXT NOT NULL, modality TEXT NOT NULL,
                        source_content_sha256 TEXT NOT NULL, vector_json TEXT NOT NULL,
                        PRIMARY KEY(workspace_id,index_id,evidence_id,representation_id),
                        FOREIGN KEY(workspace_id,index_id) REFERENCES retrieval_indexes(workspace_id,index_id) ON DELETE CASCADE
                    );
                    CREATE TABLE retrieval_exclusions (
                        workspace_id TEXT NOT NULL,index_id TEXT NOT NULL,evidence_id TEXT NOT NULL,
                        representation_id TEXT NOT NULL,reason TEXT NOT NULL CHECK(length(trim(reason)) > 0),
                        PRIMARY KEY(workspace_id,index_id,evidence_id,representation_id),
                        FOREIGN KEY(workspace_id,index_id) REFERENCES retrieval_indexes(workspace_id,index_id) ON DELETE CASCADE
                    );
                    CREATE INDEX retrieval_vectors_scope ON retrieval_vectors(workspace_id,modality,index_id);
                    PRAGMA user_version=2;
                    COMMIT;
                """)
                version = 2
                tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            if version == 2:
                connection.executescript("""
                    BEGIN IMMEDIATE;
                    ALTER TABLE retrieval_indexes ADD COLUMN runtime_manifest_json TEXT;
                    CREATE TABLE retrieval_representations (
                        workspace_id TEXT NOT NULL,
                        index_id TEXT NOT NULL,
                        evidence_id TEXT NOT NULL,
                        representation_id TEXT NOT NULL,
                        representation_kind TEXT NOT NULL,
                        input_sha256 TEXT NOT NULL CHECK(length(input_sha256) = 64),
                        crop_asset_id TEXT,
                        crop_content_sha256 TEXT CHECK(crop_content_sha256 IS NULL OR length(crop_content_sha256) = 64),
                        caption_evidence_ids_json TEXT NOT NULL,
                        metadata_json TEXT NOT NULL,
                        PRIMARY KEY(workspace_id,index_id,evidence_id,representation_id),
                        FOREIGN KEY(workspace_id,index_id,evidence_id,representation_id)
                            REFERENCES retrieval_vectors(workspace_id,index_id,evidence_id,representation_id) ON DELETE CASCADE
                    );
                    PRAGMA user_version=3;
                    COMMIT;
                """)
                version = 3
                tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            if version == 3:
                self._migrate_v3_to_v4(connection)
                version = 4
                tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            if version == SCHEMA_VERSION:
                self._validate_schema_structure(connection, expected_vector_cols={"vector_format", "vector_blob"})
                return
            connection.executescript(
                """
                BEGIN IMMEDIATE;
                CREATE TABLE workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    storage_key TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE active_workspace (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    workspace_id TEXT NOT NULL UNIQUE,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(workspace_id)
                );

                CREATE TABLE documents (
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    paper_id TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    pdf_sha256 TEXT NOT NULL CHECK (length(pdf_sha256) = 64),
                    source_asset_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, document_id),
                    UNIQUE (workspace_id, pdf_sha256),
                    UNIQUE (workspace_id, paper_id),
                    UNIQUE (workspace_id, source_asset_id),
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(workspace_id),
                    FOREIGN KEY (workspace_id, source_asset_id)
                        REFERENCES assets(workspace_id, asset_id)
                        DEFERRABLE INITIALLY DEFERRED
                );

                CREATE TABLE snapshots (
                    workspace_id TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    pdf_sha256 TEXT NOT NULL CHECK (length(pdf_sha256) = 64),
                    extraction_revision TEXT NOT NULL,
                    pipeline_version TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'completed', 'failed')),
                    failure_reason TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    PRIMARY KEY (workspace_id, snapshot_id),
                    UNIQUE (workspace_id, snapshot_id, document_id),
                    CHECK ((status = 'pending' AND failure_reason IS NULL AND completed_at IS NULL) OR
                           (status = 'completed' AND failure_reason IS NULL AND completed_at IS NOT NULL) OR
                           (status = 'failed' AND failure_reason IS NOT NULL AND completed_at IS NULL)),
                    FOREIGN KEY (workspace_id, document_id)
                        REFERENCES documents(workspace_id, document_id)
                );

                CREATE TABLE assets (
                    workspace_id TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL CHECK (length(content_sha256) = 64),
                    media_type TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('source_pdf', 'visual_crop', 'parser_artifact')),
                    relative_path TEXT NOT NULL UNIQUE,
                    owner_document_id TEXT,
                    owner_snapshot_id TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, asset_id),
                    CHECK ((role = 'source_pdf' AND owner_document_id IS NOT NULL AND owner_snapshot_id IS NULL) OR
                           (role IN ('visual_crop', 'parser_artifact') AND owner_document_id IS NULL AND owner_snapshot_id IS NOT NULL)),
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(workspace_id),
                    FOREIGN KEY (workspace_id, owner_document_id)
                        REFERENCES documents(workspace_id, document_id)
                        DEFERRABLE INITIALLY DEFERRED,
                    FOREIGN KEY (workspace_id, owner_snapshot_id)
                        REFERENCES snapshots(workspace_id, snapshot_id)
                        DEFERRABLE INITIALLY DEFERRED
                );

                CREATE TABLE evidence (
                    workspace_id TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
                    modality TEXT NOT NULL CHECK (modality IN ('text', 'table', 'figure')),
                    page_number INTEGER,
                    extraction_revision TEXT NOT NULL,
                    pipeline_version TEXT NOT NULL,
                    pdf_sha256 TEXT NOT NULL CHECK (length(pdf_sha256) = 64),
                    canonical_json TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, snapshot_id, evidence_id),
                    UNIQUE (workspace_id, snapshot_id, ordinal),
                    FOREIGN KEY (workspace_id, snapshot_id, document_id)
                        REFERENCES snapshots(workspace_id, snapshot_id, document_id),
                    FOREIGN KEY (workspace_id, document_id)
                        REFERENCES documents(workspace_id, document_id)
                );
                CREATE INDEX evidence_lookup
                    ON evidence(workspace_id, document_id, snapshot_id, modality, page_number);

                CREATE TABLE caption_relationships (
                    workspace_id TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    source_evidence_id TEXT NOT NULL,
                    target_evidence_id TEXT NOT NULL,
                    canonical_json TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, snapshot_id, source_evidence_id, target_evidence_id),
                    FOREIGN KEY (workspace_id, snapshot_id, source_evidence_id)
                        REFERENCES evidence(workspace_id, snapshot_id, evidence_id),
                    FOREIGN KEY (workspace_id, snapshot_id, target_evidence_id)
                        REFERENCES evidence(workspace_id, snapshot_id, evidence_id)
                );

                CREATE TABLE evidence_assets (
                    workspace_id TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    asset_id TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL CHECK (length(content_sha256) = 64),
                    PRIMARY KEY (workspace_id, snapshot_id, evidence_id, asset_id),
                    FOREIGN KEY (workspace_id, snapshot_id, evidence_id)
                        REFERENCES evidence(workspace_id, snapshot_id, evidence_id),
                    FOREIGN KEY (workspace_id, asset_id)
                        REFERENCES assets(workspace_id, asset_id)
                );

                CREATE INDEX snapshots_completed
                    ON snapshots(workspace_id, document_id, status, completed_at DESC);
                CREATE INDEX assets_owner_document
                    ON assets(workspace_id, owner_document_id);
                CREATE INDEX assets_owner_snapshot
                    ON assets(workspace_id, owner_snapshot_id);
                PRAGMA user_version = 1;
                COMMIT;
                """
            )
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()
        # A fresh database uses the original v1 DDL, then the same migration path.
        self.initialize()

    @staticmethod
    def _validate_schema_structure(
        connection: sqlite3.Connection,
        *,
        expected_vector_cols: set[str],
    ) -> None:
        required = {
            "workspaces", "active_workspace", "documents", "snapshots", "assets",
            "evidence", "caption_relationships", "evidence_assets",
            "retrieval_indexes", "retrieval_vectors", "retrieval_exclusions",
            "retrieval_representations",
        }
        present = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        if not required.issubset(present):
            raise UnsupportedSchemaVersion("database is missing tables required by current schema")
        active_index = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='retrieval_indexes_active_ready'"
        ).fetchone()
        scope_index = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='retrieval_vectors_scope'"
        ).fetchone()
        if active_index is None or scope_index is None:
            raise UnsupportedSchemaVersion("database is missing required retrieval indexes")
        idx_columns = {row[1] for row in connection.execute("PRAGMA table_info(retrieval_indexes)").fetchall()}
        if "runtime_manifest_json" not in idx_columns:
            raise UnsupportedSchemaVersion("database is missing required retrieval index columns")
        vec_columns = {row[1] for row in connection.execute("PRAGMA table_info(retrieval_vectors)").fetchall()}
        if not expected_vector_cols.issubset(vec_columns):
            raise UnsupportedSchemaVersion("database is missing required retrieval vector columns")

    @classmethod
    def _migrate_v3_to_v4(cls, connection: sqlite3.Connection) -> None:
        """Atomically migrate retrieval_vectors from vector_json to portable Float32 BLOBs."""
        cls._validate_schema_structure(connection, expected_vector_cols={"vector_json"})
        if connection.execute("PRAGMA foreign_key_check").fetchall():
            raise UnsupportedSchemaVersion("v3 database failed foreign key integrity check before migration")

        connection.execute("BEGIN IMMEDIATE")
        try:
            total_vectors = int(connection.execute("SELECT count(*) FROM retrieval_vectors").fetchone()[0])
            connection.execute(
                f"""
                CREATE TABLE retrieval_vectors_v4 (
                    workspace_id TEXT NOT NULL,
                    index_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    representation_id TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    source_content_sha256 TEXT NOT NULL,
                    vector_format TEXT NOT NULL CHECK(vector_format IN ('{VECTOR_FORMAT_FLOAT32_LE}')),
                    vector_blob BLOB NOT NULL,
                    PRIMARY KEY(workspace_id,index_id,evidence_id,representation_id),
                    FOREIGN KEY(workspace_id,index_id)
                        REFERENCES retrieval_indexes(workspace_id,index_id) ON DELETE CASCADE
                )
                """
            )
            cursor = connection.execute(
                "SELECT v.workspace_id, v.index_id, v.evidence_id, v.representation_id, "
                "v.modality, v.source_content_sha256, v.vector_json, i.dimension "
                "FROM retrieval_vectors v "
                "JOIN retrieval_indexes i USING(workspace_id, index_id)"
            )
            migrated_count = 0
            for row in cursor:
                try:
                    raw_values = json.loads(row["vector_json"])
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"malformed vector_json for index={row['index_id']} evidence={row['evidence_id']}"
                    ) from exc
                if not isinstance(raw_values, list):
                    raise ValueError(
                        f"vector_json must be a JSON array for index={row['index_id']} evidence={row['evidence_id']}"
                    )
                blob = encode_vector_f32le(
                    raw_values,
                    dimension=int(row["dimension"]),
                    normalized=False,
                    vector_format=VECTOR_FORMAT_FLOAT32_LE,
                )
                connection.execute(
                    "INSERT INTO retrieval_vectors_v4 VALUES (?,?,?,?,?,?,?,?)",
                    (
                        row["workspace_id"],
                        row["index_id"],
                        row["evidence_id"],
                        row["representation_id"],
                        row["modality"],
                        row["source_content_sha256"],
                        VECTOR_FORMAT_FLOAT32_LE,
                        blob,
                    ),
                )
                migrated_count += 1

            if migrated_count != total_vectors:
                raise RuntimeError("retrieval_vectors contains orphan rows without a matching retrieval_indexes entry")

            connection.execute(
                """
                CREATE TABLE retrieval_representations_v4 (
                    workspace_id TEXT NOT NULL,
                    index_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    representation_id TEXT NOT NULL,
                    representation_kind TEXT NOT NULL,
                    input_sha256 TEXT NOT NULL CHECK(length(input_sha256) = 64),
                    crop_asset_id TEXT,
                    crop_content_sha256 TEXT CHECK(crop_content_sha256 IS NULL OR length(crop_content_sha256) = 64),
                    caption_evidence_ids_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,index_id,evidence_id,representation_id),
                    FOREIGN KEY(workspace_id,index_id,evidence_id,representation_id)
                        REFERENCES retrieval_vectors_v4(workspace_id,index_id,evidence_id,representation_id)
                        ON DELETE CASCADE
                )
                """
            )
            connection.execute("INSERT INTO retrieval_representations_v4 SELECT * FROM retrieval_representations")
            connection.execute("DROP TABLE retrieval_representations")
            connection.execute("DROP TABLE retrieval_vectors")
            connection.execute("ALTER TABLE retrieval_vectors_v4 RENAME TO retrieval_vectors")
            connection.execute("ALTER TABLE retrieval_representations_v4 RENAME TO retrieval_representations")
            connection.execute(
                "CREATE INDEX retrieval_vectors_scope ON retrieval_vectors(workspace_id,modality,index_id)"
            )
            cls._validate_schema_structure(connection, expected_vector_cols={"vector_format", "vector_blob"})
            fk_issues = connection.execute("PRAGMA foreign_key_check").fetchall()
            if fk_issues:
                raise RuntimeError("foreign key integrity check failed after v4 migration")
            connection.execute("PRAGMA user_version = 4")
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise
