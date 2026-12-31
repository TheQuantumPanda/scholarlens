"""Versioned SQLite database for application-owned research persistence."""
from __future__ import annotations

import json
import hashlib
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from scholarlens.storage.vector_codec import VECTOR_FORMAT_FLOAT32_LE, encode_vector_f32le


SCHEMA_VERSION = 10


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
            if version not in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, SCHEMA_VERSION):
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
            if version == 4:
                self._migrate_v4_to_v5(connection)
                version = 5
                tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            if version == 5:
                self._migrate_v5_to_v6(connection)
                version = 6
                tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            if version == 6:
                self._migrate_v6_to_v7(connection)
                version = 7
                tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            if version == 7:
                self._migrate_v7_to_v8(connection)
                version = 8
                tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            if version == 8:
                self._migrate_v8_to_v9(connection)
                version = 9
                tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            if version == 9:
                self._migrate_v9_to_v10(connection)
                version = 10
                tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            if version == SCHEMA_VERSION:
                self._validate_schema_structure(connection, expected_vector_cols={"vector_format", "vector_blob"})
                self._validate_research_schema_structure(connection)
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

    @staticmethod
    def _validate_research_schema_structure(connection: sqlite3.Connection) -> None:
        required = {
            "research_authorizations", "research_manifests", "research_payload_blobs",
            "research_manifest_bindings",
            "research_operations", "research_operation_state", "research_stages",
            "research_stage_state", "research_attempts", "research_attempt_outcomes",
            "research_prepared_requests", "research_results",
            "research_result_dependencies", "research_cache_entries",
        }
        if int(connection.execute("PRAGMA user_version").fetchone()[0]) >= 6:
            required.update({"research_attempt_request_bindings", "research_result_provenance"})
        if int(connection.execute("PRAGMA user_version").fetchone()[0]) >= 7:
            required.update({"research_provider_window_events", "research_attempt_responses"})
        if int(connection.execute("PRAGMA user_version").fetchone()[0]) >= 8:
            required.update({"research_executor_lease", "research_provider_quota_events",
                "research_provider_cooldowns", "research_operation_source_status", "research_deletion_queue"})
        if int(connection.execute("PRAGMA user_version").fetchone()[0]) >= 9:
            required.update({"research_workflows", "research_workflow_reservations", "research_workflow_attempts",
                "research_workflow_results", "research_workflow_relationship_candidates", "research_workflow_finalizations"})
            required.add("research_workflow_candidate_outcomes")
        if int(connection.execute("PRAGMA user_version").fetchone()[0]) >= 10:
            required.update({
                "evaluation_paired_stores",
                "evaluation_sidecar_checkpoints",
                "evaluation_attempt_ownership",
            })
        present = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()}
        if not required.issubset(present):
            raise UnsupportedSchemaVersion("database is missing required research persistence tables")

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

    @classmethod
    def _migrate_v4_to_v5(cls, connection: sqlite3.Connection) -> None:
        """Add workspace-owned research records without rewriting Phase 5 tables."""
        cls._validate_schema_structure(connection, expected_vector_cols={"vector_format", "vector_blob"})
        if connection.execute("PRAGMA foreign_key_check").fetchall():
            raise UnsupportedSchemaVersion("v4 database failed foreign key integrity check before migration")
        connection.execute("BEGIN IMMEDIATE")
        try:
            statements = (
                """CREATE TABLE research_authorizations (
                    workspace_id TEXT NOT NULL,
                    authorization_id TEXT NOT NULL,
                    authorization_identity TEXT NOT NULL CHECK(length(authorization_identity)=64 AND authorization_identity NOT GLOB '*[^0-9a-f]*'),
                    contract_version TEXT NOT NULL CHECK(contract_version='research-authorization-v1'),
                    authorization_json TEXT NOT NULL CHECK(json_valid(authorization_json)),
                    consent_receipt_identity TEXT NOT NULL CHECK(length(consent_receipt_identity)=64 AND consent_receipt_identity NOT GLOB '*[^0-9a-f]*'),
                    issued_at_utc TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL CHECK(expires_at_utc > issued_at_utc),
                    PRIMARY KEY(workspace_id,authorization_id),
                    UNIQUE(workspace_id,authorization_identity),
                    FOREIGN KEY(workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE
                )""",
                """CREATE TABLE research_manifests (
                    workspace_id TEXT NOT NULL,
                    manifest_id TEXT NOT NULL CHECK(length(manifest_id)=64 AND manifest_id NOT GLOB '*[^0-9a-f]*'),
                    manifest_version TEXT NOT NULL CHECK(manifest_version='prepared-evidence-v1'),
                    content_sha256 TEXT NOT NULL CHECK(length(content_sha256)=64 AND content_sha256 NOT GLOB '*[^0-9a-f]*'),
                    manifest_json TEXT NOT NULL CHECK(json_valid(manifest_json)),
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,manifest_id),
                    FOREIGN KEY(workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE
                )""",
                """CREATE TABLE research_payload_blobs (
                    workspace_id TEXT NOT NULL,
                    payload_identity TEXT NOT NULL CHECK(length(payload_identity)=64 AND payload_identity NOT GLOB '*[^0-9a-f]*'),
                    payload_version TEXT NOT NULL CHECK(payload_version='groq-chat-json-v1'),
                    payload_body BLOB NOT NULL CHECK(length(payload_body)>1),
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,payload_identity),
                    FOREIGN KEY(workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE
                )""",
                """CREATE TABLE research_manifest_bindings (
                    workspace_id TEXT NOT NULL,
                    manifest_id TEXT NOT NULL,
                    ordinal INTEGER NOT NULL CHECK(ordinal>=0),
                    snapshot_id TEXT NOT NULL,
                    evidence_id TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,manifest_id,snapshot_id,evidence_id),
                    UNIQUE(workspace_id,manifest_id,ordinal),
                    FOREIGN KEY(workspace_id,manifest_id) REFERENCES research_manifests(workspace_id,manifest_id) ON DELETE CASCADE,
                    FOREIGN KEY(workspace_id,snapshot_id,evidence_id) REFERENCES evidence(workspace_id,snapshot_id,evidence_id)
                )""",
                """CREATE TABLE research_operations (
                    workspace_id TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    operation_identity TEXT NOT NULL CHECK(length(operation_identity)=64 AND operation_identity NOT GLOB '*[^0-9a-f]*'),
                    contract_version TEXT NOT NULL CHECK(contract_version='research-operation-v1'),
                    authorization_id TEXT NOT NULL,
                    manifest_id TEXT,
                    operation_json TEXT NOT NULL CHECK(json_valid(operation_json)),
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,operation_id),
                    UNIQUE(workspace_id,operation_identity),
                    FOREIGN KEY(workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE,
                    FOREIGN KEY(workspace_id,authorization_id) REFERENCES research_authorizations(workspace_id,authorization_id),
                    FOREIGN KEY(workspace_id,manifest_id) REFERENCES research_manifests(workspace_id,manifest_id)
                )""",
                """CREATE TABLE research_operation_state (
                    workspace_id TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('authorized','queued','in_flight','cancel_requested','revocation_requested','cancelled','revoked','expired','outcome_unknown','completed','failed')),
                    request_attempts INTEGER NOT NULL CHECK(request_attempts>=0),
                    reserved_tokens INTEGER NOT NULL CHECK(reserved_tokens>=0),
                    state_version INTEGER NOT NULL CHECK(state_version>=1),
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,operation_id),
                    FOREIGN KEY(workspace_id,operation_id) REFERENCES research_operations(workspace_id,operation_id) ON DELETE CASCADE
                )""",
                """CREATE TABLE research_stages (
                    workspace_id TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    stage_id TEXT NOT NULL,
                    stage_identity TEXT NOT NULL CHECK(length(stage_identity)=64 AND stage_identity NOT GLOB '*[^0-9a-f]*'),
                    contract_version TEXT NOT NULL CHECK(contract_version='research-stage-v1'),
                    configuration_identity TEXT NOT NULL CHECK(length(configuration_identity)=64 AND configuration_identity NOT GLOB '*[^0-9a-f]*'),
                    capability_profile_identity TEXT NOT NULL CHECK(length(capability_profile_identity)=64 AND capability_profile_identity NOT GLOB '*[^0-9a-f]*'),
                    accounting_policy_identity TEXT NOT NULL CHECK(length(accounting_policy_identity)=64 AND accounting_policy_identity NOT GLOB '*[^0-9a-f]*'),
                    stage_json TEXT NOT NULL CHECK(json_valid(stage_json)),
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,operation_id,stage_id),
                    UNIQUE(workspace_id,operation_id,stage_identity),
                    FOREIGN KEY(workspace_id,operation_id) REFERENCES research_operations(workspace_id,operation_id) ON DELETE CASCADE
                )""",
                """CREATE TABLE research_stage_state (
                    workspace_id TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    stage_id TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('pending','in_flight','completed','failed','skipped','outcome_unknown')),
                    state_version INTEGER NOT NULL CHECK(state_version>=1),
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,operation_id,stage_id),
                    FOREIGN KEY(workspace_id,operation_id,stage_id) REFERENCES research_stages(workspace_id,operation_id,stage_id) ON DELETE CASCADE
                )""",
                """CREATE TABLE research_attempts (
                    workspace_id TEXT NOT NULL,
                    attempt_id TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    stage_id TEXT NOT NULL,
                    attempt_number INTEGER NOT NULL CHECK(attempt_number>0),
                    request_identity TEXT NOT NULL CHECK(length(request_identity)=64 AND request_identity NOT GLOB '*[^0-9a-f]*'),
                    payload_identity TEXT NOT NULL CHECK(length(payload_identity)=64 AND payload_identity NOT GLOB '*[^0-9a-f]*'),
                    accounting_identity TEXT NOT NULL CHECK(length(accounting_identity)=64 AND accounting_identity NOT GLOB '*[^0-9a-f]*'),
                    estimated_reserved_tokens INTEGER NOT NULL CHECK(estimated_reserved_tokens>0),
                    started_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,attempt_id),
                    UNIQUE(workspace_id,operation_id,stage_id,attempt_number),
                    FOREIGN KEY(workspace_id,operation_id) REFERENCES research_operations(workspace_id,operation_id) ON DELETE CASCADE,
                    FOREIGN KEY(workspace_id,operation_id,stage_id) REFERENCES research_stages(workspace_id,operation_id,stage_id) ON DELETE CASCADE
                )""",
                """CREATE TABLE research_attempt_outcomes (
                    workspace_id TEXT NOT NULL,
                    attempt_id TEXT NOT NULL,
                    outcome TEXT NOT NULL CHECK(outcome IN ('provider_rejected','rate_limited','response_unusable','succeeded','outcome_unknown')),
                    provider_usage_json TEXT CHECK(provider_usage_json IS NULL OR json_valid(provider_usage_json)),
                    transport_metadata_json TEXT CHECK(transport_metadata_json IS NULL OR json_valid(transport_metadata_json)),
                    failure_category TEXT,
                    completed_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,attempt_id),
                    FOREIGN KEY(workspace_id,attempt_id) REFERENCES research_attempts(workspace_id,attempt_id) ON DELETE CASCADE
                )""",
                """CREATE TABLE research_prepared_requests (
                    workspace_id TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    stage_id TEXT NOT NULL,
                    manifest_id TEXT NOT NULL,
                    request_identity TEXT NOT NULL CHECK(length(request_identity)=64 AND request_identity NOT GLOB '*[^0-9a-f]*'),
                    payload_identity TEXT NOT NULL,
                    accounting_identity TEXT NOT NULL CHECK(length(accounting_identity)=64 AND accounting_identity NOT GLOB '*[^0-9a-f]*'),
                    request_json TEXT NOT NULL CHECK(json_valid(request_json)),
                    accounting_json TEXT NOT NULL CHECK(json_valid(accounting_json)),
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,operation_id,stage_id),
                    FOREIGN KEY(workspace_id,operation_id,stage_id) REFERENCES research_stages(workspace_id,operation_id,stage_id) ON DELETE CASCADE,
                    FOREIGN KEY(workspace_id,manifest_id) REFERENCES research_manifests(workspace_id,manifest_id),
                    FOREIGN KEY(workspace_id,payload_identity) REFERENCES research_payload_blobs(workspace_id,payload_identity)
                )""",
                """CREATE TABLE research_results (
                    workspace_id TEXT NOT NULL,
                    result_id TEXT NOT NULL CHECK(length(result_id)=64 AND result_id NOT GLOB '*[^0-9a-f]*'),
                    operation_id TEXT NOT NULL,
                    stage_id TEXT NOT NULL,
                    manifest_id TEXT NOT NULL,
                    contract_version TEXT NOT NULL CHECK(contract_version='research-result-v1'),
                    transport_outcome TEXT NOT NULL CHECK(transport_outcome IN ('not_dispatched','succeeded','rejected','unknown')),
                    application_validation TEXT NOT NULL CHECK(application_validation IN ('not_started','valid','invalid')),
                    semantic_verification TEXT NOT NULL CHECK(semantic_verification IN ('not_requested','pending','supported','unsupported','insufficient','unverified')),
                    result_sha256 TEXT NOT NULL CHECK(length(result_sha256)=64 AND result_sha256 NOT GLOB '*[^0-9a-f]*'),
                    result_json TEXT NOT NULL CHECK(json_valid(result_json)),
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,result_id),
                    FOREIGN KEY(workspace_id,operation_id,stage_id) REFERENCES research_stages(workspace_id,operation_id,stage_id),
                    FOREIGN KEY(workspace_id,manifest_id) REFERENCES research_manifests(workspace_id,manifest_id)
                )""",
                """CREATE TABLE research_result_dependencies (
                    workspace_id TEXT NOT NULL,
                    result_id TEXT NOT NULL,
                    dependency_number INTEGER NOT NULL CHECK(dependency_number>=0),
                    dependency_kind TEXT NOT NULL CHECK(dependency_kind IN ('result','manifest','evidence')),
                    target_result_id TEXT,
                    manifest_id TEXT,
                    snapshot_id TEXT,
                    evidence_id TEXT,
                    dependency_identity TEXT NOT NULL,
                    CHECK((dependency_kind='result' AND target_result_id IS NOT NULL AND manifest_id IS NULL AND snapshot_id IS NULL AND evidence_id IS NULL) OR
                          (dependency_kind='manifest' AND target_result_id IS NULL AND manifest_id IS NOT NULL AND snapshot_id IS NULL AND evidence_id IS NULL) OR
                          (dependency_kind='evidence' AND target_result_id IS NULL AND manifest_id IS NULL AND snapshot_id IS NOT NULL AND evidence_id IS NOT NULL)),
                    PRIMARY KEY(workspace_id,result_id,dependency_number),
                    FOREIGN KEY(workspace_id,result_id) REFERENCES research_results(workspace_id,result_id) ON DELETE CASCADE,
                    FOREIGN KEY(workspace_id,target_result_id) REFERENCES research_results(workspace_id,result_id),
                    FOREIGN KEY(workspace_id,manifest_id) REFERENCES research_manifests(workspace_id,manifest_id),
                    FOREIGN KEY(workspace_id,snapshot_id,evidence_id) REFERENCES evidence(workspace_id,snapshot_id,evidence_id)
                )""",
                """CREATE TABLE research_cache_entries (
                    workspace_id TEXT NOT NULL,
                    cache_identity TEXT NOT NULL CHECK(length(cache_identity)=64 AND cache_identity NOT GLOB '*[^0-9a-f]*'),
                    contract_version TEXT NOT NULL CHECK(contract_version='research-cache-v1'),
                    configuration_identity TEXT NOT NULL CHECK(length(configuration_identity)=64 AND configuration_identity NOT GLOB '*[^0-9a-f]*'),
                    input_identity TEXT NOT NULL CHECK(length(input_identity)=64 AND input_identity NOT GLOB '*[^0-9a-f]*'),
                    cache_json TEXT NOT NULL CHECK(json_valid(cache_json)),
                    created_at_utc TEXT NOT NULL,
                    expires_at_utc TEXT,
                    PRIMARY KEY(workspace_id,cache_identity),
                    FOREIGN KEY(workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE
                )""",
            )
            for statement in statements:
                connection.execute(statement)
            immutable_tables = (
                "research_authorizations", "research_manifests", "research_payload_blobs",
                "research_manifest_bindings",
                "research_operations", "research_stages", "research_attempts",
                "research_attempt_outcomes", "research_prepared_requests", "research_results",
                "research_result_dependencies", "research_cache_entries",
            )
            for table in immutable_tables:
                connection.execute(f"CREATE TRIGGER {table}_immutable_update BEFORE UPDATE ON {table} "
                    "BEGIN SELECT RAISE(ABORT,'immutable research record'); END")
            connection.execute("PRAGMA user_version = 5")
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                raise RuntimeError("foreign key integrity check failed after v5 migration")
            cls._validate_schema_structure(connection, expected_vector_cols={"vector_format", "vector_blob"})
            cls._validate_research_schema_structure(connection)
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise

    @classmethod
    def _migrate_v5_to_v6(cls, connection: sqlite3.Connection) -> None:
        """Add relational consent, prepared-attempt and result provenance constraints."""
        cls._validate_schema_structure(connection, expected_vector_cols={"vector_format", "vector_blob"})
        cls._validate_research_schema_structure(connection)
        if connection.execute("PRAGMA foreign_key_check").fetchall():
            raise UnsupportedSchemaVersion("v5 database failed foreign key integrity check before migration")
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute("ALTER TABLE research_attempts ADD COLUMN contract_version TEXT NOT NULL "
                "DEFAULT 'research-attempt-v1' CHECK(contract_version='research-attempt-v1')")
            connection.execute("ALTER TABLE research_attempt_outcomes ADD COLUMN contract_version TEXT NOT NULL "
                "DEFAULT 'research-attempt-outcome-v1' CHECK(contract_version='research-attempt-outcome-v1')")
            connection.execute("CREATE UNIQUE INDEX research_authorization_receipt_unique "
                "ON research_authorizations(consent_receipt_identity)")
            connection.execute("CREATE UNIQUE INDEX research_operation_authorization_unique "
                "ON research_operations(workspace_id,authorization_id)")
            connection.execute("CREATE UNIQUE INDEX research_prepared_request_binding_unique "
                "ON research_prepared_requests(workspace_id,operation_id,stage_id,request_identity,payload_identity,accounting_identity)")
            connection.execute("""CREATE TABLE research_attempt_request_bindings (
                workspace_id TEXT NOT NULL,
                attempt_id TEXT NOT NULL,
                operation_id TEXT NOT NULL,
                stage_id TEXT NOT NULL,
                request_identity TEXT NOT NULL,
                payload_identity TEXT NOT NULL,
                accounting_identity TEXT NOT NULL,
                PRIMARY KEY(workspace_id,attempt_id),
                FOREIGN KEY(workspace_id,attempt_id) REFERENCES research_attempts(workspace_id,attempt_id) ON DELETE CASCADE,
                FOREIGN KEY(workspace_id,operation_id,stage_id,request_identity,payload_identity,accounting_identity)
                    REFERENCES research_prepared_requests(workspace_id,operation_id,stage_id,request_identity,payload_identity,accounting_identity)
            )""")
            orphan_attempt = connection.execute("SELECT a.attempt_id FROM research_attempts a LEFT JOIN research_prepared_requests p "
                "ON p.workspace_id=a.workspace_id AND p.operation_id=a.operation_id AND p.stage_id=a.stage_id "
                "AND p.request_identity=a.request_identity AND p.payload_identity=a.payload_identity "
                "AND p.accounting_identity=a.accounting_identity WHERE p.operation_id IS NULL LIMIT 1").fetchone()
            if orphan_attempt is not None:
                raise UnsupportedSchemaVersion("v5 attempt lacks exact prepared request binding")
            connection.execute("INSERT INTO research_attempt_request_bindings SELECT workspace_id,attempt_id,operation_id,stage_id,"
                "request_identity,payload_identity,accounting_identity FROM research_attempts")
            connection.execute("CREATE TRIGGER research_attempt_prepared_request_guard BEFORE INSERT ON research_attempts "
                "WHEN NOT EXISTS (SELECT 1 FROM research_prepared_requests p WHERE p.workspace_id=NEW.workspace_id "
                "AND p.operation_id=NEW.operation_id AND p.stage_id=NEW.stage_id AND p.request_identity=NEW.request_identity "
                "AND p.payload_identity=NEW.payload_identity AND p.accounting_identity=NEW.accounting_identity) "
                "BEGIN SELECT RAISE(ABORT,'attempt must bind a persisted prepared request'); END")
            connection.execute("CREATE TRIGGER research_attempt_create_request_binding AFTER INSERT ON research_attempts "
                "BEGIN INSERT INTO research_attempt_request_bindings VALUES (NEW.workspace_id,NEW.attempt_id,NEW.operation_id,"
                "NEW.stage_id,NEW.request_identity,NEW.payload_identity,NEW.accounting_identity); END")
            connection.execute("""CREATE TABLE research_result_provenance (
                workspace_id TEXT NOT NULL,
                result_id TEXT NOT NULL,
                contract_version TEXT NOT NULL CHECK(contract_version='research-result-provenance-v1'),
                operation_id TEXT NOT NULL,
                stage_id TEXT NOT NULL,
                provenance_kind TEXT NOT NULL CHECK(provenance_kind IN ('local','inference_attempt')),
                attempt_id TEXT,
                provenance_identity TEXT NOT NULL CHECK(length(provenance_identity)=64 AND provenance_identity NOT GLOB '*[^0-9a-f]*'),
                provenance_json TEXT NOT NULL CHECK(json_valid(provenance_json)),
                CHECK((provenance_kind='local' AND attempt_id IS NULL) OR
                      (provenance_kind='inference_attempt' AND attempt_id IS NOT NULL)),
                PRIMARY KEY(workspace_id,result_id),
                FOREIGN KEY(workspace_id,result_id) REFERENCES research_results(workspace_id,result_id) ON DELETE CASCADE DEFERRABLE INITIALLY DEFERRED,
                FOREIGN KEY(workspace_id,attempt_id) REFERENCES research_attempts(workspace_id,attempt_id)
            )""")
            legacy_results = connection.execute(
                "SELECT workspace_id,result_id,operation_id,stage_id,transport_outcome FROM research_results"
            ).fetchall()
            for row in legacy_results:
                if row["transport_outcome"] != "not_dispatched":
                    raise UnsupportedSchemaVersion("v5 inference result lacks exact attempt provenance; refusing ambiguous migration")
                contract = {"contract_version": "research-result-provenance-v1",
                    "workspace_id": row["workspace_id"], "result_id": row["result_id"],
                    "operation_id": row["operation_id"], "stage_id": row["stage_id"],
                    "kind": "local", "attempt_id": None}
                identity = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":"),
                    ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
                contract["provenance_identity"] = identity
                connection.execute("INSERT INTO research_result_provenance VALUES (?,?,?,?,?,?,?,?,?)", (
                    row["workspace_id"], row["result_id"], "research-result-provenance-v1",
                    row["operation_id"], row["stage_id"], "local", None, identity,
                    json.dumps(contract, sort_keys=True, separators=(",", ":"))))
            connection.execute("CREATE TRIGGER research_result_provenance_attempt_guard BEFORE INSERT ON research_result_provenance "
                "WHEN NEW.provenance_kind='inference_attempt' AND NOT EXISTS (SELECT 1 FROM research_attempts a "
                "WHERE a.workspace_id=NEW.workspace_id AND a.attempt_id=NEW.attempt_id "
                "AND a.operation_id=NEW.operation_id AND a.stage_id=NEW.stage_id) "
                "BEGIN SELECT RAISE(ABORT,'result provenance attempt disagrees with operation stage'); END")
            connection.execute("CREATE TRIGGER research_result_requires_provenance BEFORE INSERT ON research_results "
                "WHEN NOT EXISTS (SELECT 1 FROM research_result_provenance p WHERE p.workspace_id=NEW.workspace_id "
                "AND p.result_id=NEW.result_id AND p.operation_id=NEW.operation_id AND p.stage_id=NEW.stage_id "
                "AND ((NEW.transport_outcome='not_dispatched' AND p.provenance_kind='local' AND p.attempt_id IS NULL) "
                "OR (NEW.transport_outcome!='not_dispatched' AND p.provenance_kind='inference_attempt' AND p.attempt_id IS NOT NULL))) "
                "BEGIN SELECT RAISE(ABORT,'result requires explicit matching provenance'); END")
            connection.execute("CREATE TRIGGER research_attempt_binding_consistency BEFORE INSERT ON research_attempt_request_bindings "
                "WHEN NOT EXISTS (SELECT 1 FROM research_attempts a WHERE a.workspace_id=NEW.workspace_id AND a.attempt_id=NEW.attempt_id "
                "AND a.operation_id=NEW.operation_id AND a.stage_id=NEW.stage_id AND a.request_identity=NEW.request_identity "
                "AND a.payload_identity=NEW.payload_identity AND a.accounting_identity=NEW.accounting_identity) "
                "BEGIN SELECT RAISE(ABORT,'attempt request identities disagree'); END")
            connection.execute("CREATE TRIGGER research_attempt_request_bindings_immutable BEFORE UPDATE ON research_attempt_request_bindings "
                "BEGIN SELECT RAISE(ABORT,'immutable research record'); END")
            connection.execute("CREATE TRIGGER research_attempt_request_binding_required BEFORE DELETE ON research_attempt_request_bindings "
                "WHEN EXISTS (SELECT 1 FROM research_attempts a WHERE a.workspace_id=OLD.workspace_id AND a.attempt_id=OLD.attempt_id) "
                "BEGIN SELECT RAISE(ABORT,'attempt request binding is required'); END")
            connection.execute("CREATE TRIGGER research_result_provenance_immutable BEFORE UPDATE ON research_result_provenance "
                "BEGIN SELECT RAISE(ABORT,'immutable research record'); END")
            connection.execute("CREATE TRIGGER research_result_provenance_required BEFORE DELETE ON research_result_provenance "
                "WHEN EXISTS (SELECT 1 FROM research_results r WHERE r.workspace_id=OLD.workspace_id AND r.result_id=OLD.result_id) "
                "BEGIN SELECT RAISE(ABORT,'result provenance is required'); END")
            connection.execute("PRAGMA user_version=6")
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                raise RuntimeError("foreign key integrity check failed after v6 migration")
            cls._validate_schema_structure(connection, expected_vector_cols={"vector_format", "vector_blob"})
            cls._validate_research_schema_structure(connection)
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise

    @classmethod
    def _migrate_v6_to_v7(cls, connection: sqlite3.Connection) -> None:
        """Add durable stop flags, dispatch-window events, and exact response checkpoints."""
        cls._validate_schema_structure(connection, expected_vector_cols={"vector_format", "vector_blob"})
        cls._validate_research_schema_structure(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute("ALTER TABLE research_operation_state ADD COLUMN cancellation_requested INTEGER NOT NULL DEFAULT 0 CHECK(cancellation_requested IN (0,1))")
            connection.execute("ALTER TABLE research_operation_state ADD COLUMN revocation_requested INTEGER NOT NULL DEFAULT 0 CHECK(revocation_requested IN (0,1))")
            connection.execute("""CREATE TABLE research_provider_window_events (
                workspace_id TEXT NOT NULL, provider_id TEXT NOT NULL, attempt_id TEXT NOT NULL,
                dispatched_at_utc TEXT NOT NULL, reserved_tokens INTEGER NOT NULL CHECK(reserved_tokens>0),
                PRIMARY KEY(workspace_id,provider_id,attempt_id),
                FOREIGN KEY(workspace_id,attempt_id) REFERENCES research_attempts(workspace_id,attempt_id) ON DELETE CASCADE
            )""")
            connection.execute("""CREATE TABLE research_attempt_responses (
                workspace_id TEXT NOT NULL, attempt_id TEXT NOT NULL, response_json TEXT NOT NULL CHECK(json_valid(response_json)),
                response_sha256 TEXT NOT NULL CHECK(length(response_sha256)=64 AND response_sha256 NOT GLOB '*[^0-9a-f]*'),
                created_at_utc TEXT NOT NULL, PRIMARY KEY(workspace_id,attempt_id),
                FOREIGN KEY(workspace_id,attempt_id) REFERENCES research_attempts(workspace_id,attempt_id) ON DELETE CASCADE
            )""")
            connection.execute("PRAGMA user_version=7")
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                raise RuntimeError("foreign key integrity check failed after v7 migration")
            cls._validate_research_schema_structure(connection)
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise

    @classmethod
    def _migrate_v7_to_v8(cls, connection: sqlite3.Connection) -> None:
        """Add local executor ownership, restart-safe provider accounting and source status."""
        cls._validate_research_schema_structure(connection)
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute("""CREATE TABLE research_executor_lease (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), owner_id TEXT NOT NULL,
                process_id INTEGER NOT NULL CHECK(process_id>0), claimed_at_utc TEXT NOT NULL
            )""")
            connection.execute("""CREATE TABLE research_provider_quota_events (
                event_identity TEXT PRIMARY KEY CHECK(length(event_identity)=64 AND event_identity NOT GLOB '*[^0-9a-f]*'),
                provider_id TEXT NOT NULL, attempt_identity TEXT NOT NULL, dispatched_at_utc TEXT NOT NULL,
                reserved_tokens INTEGER NOT NULL CHECK(reserved_tokens>0),
                UNIQUE(provider_id,attempt_identity)
            )""")
            connection.execute("INSERT INTO research_provider_quota_events(event_identity,provider_id,attempt_identity,dispatched_at_utc,reserved_tokens) "
                "SELECT lower(hex(randomblob(32))),provider_id,workspace_id||':'||attempt_id,dispatched_at_utc,reserved_tokens FROM research_provider_window_events")
            connection.execute("""CREATE TABLE research_provider_cooldowns (
                provider_id TEXT PRIMARY KEY, cooldown_until_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL
            )""")
            connection.execute("""CREATE TABLE research_operation_source_status (
                workspace_id TEXT NOT NULL, operation_id TEXT NOT NULL,
                source_status TEXT NOT NULL CHECK(source_status IN ('available','missing','invalidated')),
                checked_at_utc TEXT NOT NULL, PRIMARY KEY(workspace_id,operation_id),
                FOREIGN KEY(workspace_id,operation_id) REFERENCES research_operations(workspace_id,operation_id) ON DELETE CASCADE
            )""")
            connection.execute("INSERT INTO research_operation_source_status SELECT workspace_id,operation_id,'available',created_at_utc FROM research_operations")
            connection.execute("""CREATE TABLE research_deletion_queue (
                deletion_id TEXT NOT NULL, relative_path TEXT NOT NULL, queued_at_utc TEXT NOT NULL,
                PRIMARY KEY(deletion_id,relative_path)
            )""")
            connection.execute("PRAGMA user_version=8")
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                raise RuntimeError("foreign key integrity check failed after v8 migration")
            cls._validate_research_schema_structure(connection)
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise

    @classmethod
    def _migrate_v8_to_v9(cls, connection: sqlite3.Connection) -> None:
        """Add an additive workflow ledger; existing operation and result rows remain authoritative."""
        cls._validate_research_schema_structure(connection)
        workflow_tables = {"research_workflows", "research_workflow_reservations", "research_workflow_attempts",
            "research_workflow_results", "research_workflow_relationship_candidates",
            "research_workflow_candidate_outcomes", "research_workflow_finalizations"}
        existing = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if existing.intersection(workflow_tables):
            raise UnsupportedSchemaVersion("schema-v8 migration found workflow ledger tables before its additive step")
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute("""CREATE TABLE research_workflows (
                workspace_id TEXT NOT NULL, workflow_id TEXT NOT NULL CHECK(length(workflow_id)=64 AND workflow_id NOT GLOB '*[^0-9a-f]*'),
                contract_version TEXT NOT NULL CHECK(contract_version='verified-workflow-v1'), workflow_type TEXT NOT NULL CHECK(workflow_type IN ('verified_qa','verified_analysis','research_synthesis')),
                workflow_json TEXT NOT NULL CHECK(json_valid(workflow_json)), state TEXT NOT NULL CHECK(state IN ('active','partial','finalized','abstained','failed','cancelled')),
                checkpoint TEXT NOT NULL DEFAULT 'created' CHECK(checkpoint IN ('created','grounded_parent_available','claim_verification_prepared','claim_verification_complete','relationship_verification_prepared','relationship_verification_complete','finalization_complete')),
                token_ceiling INTEGER NOT NULL CHECK(token_ceiling>0), request_ceiling INTEGER NOT NULL CHECK(request_ceiling>0),
                tokens_reserved INTEGER NOT NULL DEFAULT 0 CHECK(tokens_reserved>=0), tokens_consumed INTEGER NOT NULL DEFAULT 0 CHECK(tokens_consumed>=0),
                requests_reserved INTEGER NOT NULL DEFAULT 0 CHECK(requests_reserved>=0), request_attempts INTEGER NOT NULL DEFAULT 0 CHECK(request_attempts>=0),
                budget_overrun INTEGER NOT NULL DEFAULT 0 CHECK(budget_overrun IN (0,1)), state_version INTEGER NOT NULL DEFAULT 1 CHECK(state_version>0),
                created_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL, PRIMARY KEY(workspace_id,workflow_id),
                FOREIGN KEY(workspace_id) REFERENCES workspaces(workspace_id) ON DELETE CASCADE
            )""")
            connection.execute("""CREATE TABLE research_workflow_reservations (
                workspace_id TEXT NOT NULL, workflow_id TEXT NOT NULL, reservation_id TEXT NOT NULL CHECK(length(reservation_id)=64 AND reservation_id NOT GLOB '*[^0-9a-f]*'),
                role TEXT NOT NULL CHECK(role IN ('grounded_generation','claim_verification','relationship_verification')),
                association_kind TEXT NOT NULL CHECK(association_kind IN ('new_execution','historical_reuse')),
                operation_id TEXT, purpose TEXT NOT NULL, paper_ids_json TEXT NOT NULL CHECK(json_valid(paper_ids_json)),
                stage_bindings_json TEXT NOT NULL CHECK(json_valid(stage_bindings_json)), reserved_tokens INTEGER NOT NULL CHECK(reserved_tokens>=0),
                reserved_requests INTEGER NOT NULL CHECK(reserved_requests>=0), tokens_charged INTEGER NOT NULL DEFAULT 0 CHECK(tokens_charged>=0),
                requests_charged INTEGER NOT NULL DEFAULT 0 CHECK(requests_charged>=0), state TEXT NOT NULL CHECK(state IN ('reserved','attached','released','completed','unknown')),
                created_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL, PRIMARY KEY(workspace_id,reservation_id),
                UNIQUE(workspace_id,operation_id),
                FOREIGN KEY(workspace_id,workflow_id) REFERENCES research_workflows(workspace_id,workflow_id) ON DELETE CASCADE,
                FOREIGN KEY(workspace_id,operation_id) REFERENCES research_operations(workspace_id,operation_id)
            )""")
            connection.execute("CREATE INDEX research_workflow_reservations_workflow ON research_workflow_reservations(workspace_id,workflow_id,state)")
            connection.execute("""CREATE TABLE research_workflow_results (
                workspace_id TEXT NOT NULL, workflow_id TEXT NOT NULL, role TEXT NOT NULL CHECK(role IN ('grounded_parent','analysis_group','claim_verification','relationship_verification')),
                result_id TEXT NOT NULL, association_kind TEXT NOT NULL CHECK(association_kind IN ('new_execution','historical_reuse')),
                operation_id TEXT, reservation_id TEXT, created_at_utc TEXT NOT NULL,
                PRIMARY KEY(workspace_id,workflow_id,role,result_id),
                FOREIGN KEY(workspace_id,workflow_id) REFERENCES research_workflows(workspace_id,workflow_id) ON DELETE CASCADE,
                FOREIGN KEY(workspace_id,result_id) REFERENCES research_results(workspace_id,result_id),
                FOREIGN KEY(workspace_id,operation_id) REFERENCES research_operations(workspace_id,operation_id),
                FOREIGN KEY(workspace_id,reservation_id) REFERENCES research_workflow_reservations(workspace_id,reservation_id)
            )""")
            connection.execute("""CREATE TABLE research_workflow_relationship_candidates (
                workspace_id TEXT NOT NULL, workflow_id TEXT NOT NULL, candidate_id TEXT NOT NULL CHECK(length(candidate_id)=64 AND candidate_id NOT GLOB '*[^0-9a-f]*'),
                candidate_json TEXT NOT NULL CHECK(json_valid(candidate_json)), created_at_utc TEXT NOT NULL,
                PRIMARY KEY(workspace_id,workflow_id,candidate_id),
                FOREIGN KEY(workspace_id,workflow_id) REFERENCES research_workflows(workspace_id,workflow_id) ON DELETE CASCADE
            )""")
            connection.execute("""CREATE TABLE research_workflow_candidate_outcomes (
                workspace_id TEXT NOT NULL, workflow_id TEXT NOT NULL, candidate_id TEXT NOT NULL CHECK(length(candidate_id)=64 AND candidate_id NOT GLOB '*[^0-9a-f]*'),
                execution_state TEXT NOT NULL CHECK(execution_state IN ('not_attempted','capacity_limited','authorization_denied_or_unavailable','cancelled','operational_failure','unknown_remote_outcome')),
                operation_id TEXT, stage_id TEXT, reason TEXT, created_at_utc TEXT NOT NULL,
                PRIMARY KEY(workspace_id,workflow_id,candidate_id),
                FOREIGN KEY(workspace_id,workflow_id) REFERENCES research_workflows(workspace_id,workflow_id) ON DELETE CASCADE,
                FOREIGN KEY(workspace_id,operation_id) REFERENCES research_operations(workspace_id,operation_id)
            )""")
            connection.execute("""CREATE TABLE research_workflow_attempts (
                workspace_id TEXT NOT NULL, attempt_id TEXT NOT NULL, workflow_id TEXT NOT NULL, reservation_id TEXT NOT NULL,
                stage_id TEXT NOT NULL, request_identity TEXT NOT NULL, payload_identity TEXT NOT NULL, accounting_identity TEXT NOT NULL,
                estimated_tokens INTEGER NOT NULL CHECK(estimated_tokens>0), actual_tokens INTEGER, usage_reliable INTEGER NOT NULL DEFAULT 0 CHECK(usage_reliable IN (0,1)),
                outcome TEXT NOT NULL CHECK(outcome IN ('in_flight','succeeded','provider_rejected','rate_limited','response_unusable','outcome_unknown')),
                PRIMARY KEY(workspace_id,attempt_id), UNIQUE(workspace_id,reservation_id,stage_id),
                FOREIGN KEY(workspace_id,workflow_id) REFERENCES research_workflows(workspace_id,workflow_id) ON DELETE CASCADE,
                FOREIGN KEY(workspace_id,reservation_id) REFERENCES research_workflow_reservations(workspace_id,reservation_id) ON DELETE CASCADE,
                FOREIGN KEY(workspace_id,attempt_id) REFERENCES research_attempts(workspace_id,attempt_id) ON DELETE CASCADE
            )""")
            connection.execute("""CREATE TABLE research_workflow_finalizations (
                workspace_id TEXT NOT NULL, workflow_id TEXT NOT NULL, result_id TEXT NOT NULL, revision INTEGER NOT NULL CHECK(revision>0),
                semantic_identity TEXT NOT NULL CHECK(length(semantic_identity)=64 AND semantic_identity NOT GLOB '*[^0-9a-f]*'),
                PRIMARY KEY(workspace_id,workflow_id,result_id), UNIQUE(workspace_id,workflow_id,revision),
                FOREIGN KEY(workspace_id,workflow_id) REFERENCES research_workflows(workspace_id,workflow_id) ON DELETE CASCADE,
                FOREIGN KEY(workspace_id,result_id) REFERENCES research_results(workspace_id,result_id)
            )""")
            connection.execute("PRAGMA user_version=9")
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                raise RuntimeError("foreign key integrity check failed after v9 migration")
            cls._validate_research_schema_structure(connection)
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise

    @classmethod
    def _migrate_v9_to_v10(cls, connection: sqlite3.Connection) -> None:
        """Add paired-store evaluation continuity and authoritative attempt ownership tables."""
        cls._validate_research_schema_structure(connection)
        v10_tables = {
            "evaluation_paired_stores",
            "evaluation_sidecar_checkpoints",
            "evaluation_attempt_ownership",
        }
        existing = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if existing.intersection(v10_tables):
            raise UnsupportedSchemaVersion("schema-v9 migration found evaluation continuity tables before its additive step")
        connection.execute("BEGIN IMMEDIATE")
        try:
            connection.execute(
                """CREATE TABLE evaluation_paired_stores (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                    experiment_id TEXT NOT NULL CHECK(length(trim(experiment_id))>0),
                    budget_identity TEXT NOT NULL CHECK(length(budget_identity)=64 AND budget_identity NOT GLOB '*[^0-9a-f]*'),
                    sidecar_store_identity TEXT NOT NULL CHECK(length(sidecar_store_identity)=64 AND sidecar_store_identity NOT GLOB '*[^0-9a-f]*'),
                    pilot_workspaces_json TEXT NOT NULL CHECK(json_valid(pilot_workspaces_json)),
                    pairing_state TEXT NOT NULL CHECK(pairing_state IN ('initializing','active')),
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE evaluation_sidecar_checkpoints (
                    attempt_identity TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL CHECK(length(trim(experiment_id))>0),
                    budget_identity TEXT NOT NULL CHECK(length(budget_identity)=64 AND budget_identity NOT GLOB '*[^0-9a-f]*'),
                    operation_id TEXT NOT NULL,
                    reserved_tokens INTEGER NOT NULL CHECK(reserved_tokens>0),
                    a_sequence INTEGER NOT NULL CHECK(a_sequence>0),
                    created_at_utc TEXT NOT NULL,
                    UNIQUE(experiment_id,budget_identity,a_sequence)
                )"""
            )
            connection.execute(
                """CREATE TABLE evaluation_attempt_ownership (
                    workspace_id TEXT NOT NULL,
                    attempt_id TEXT NOT NULL,
                    operation_id TEXT NOT NULL,
                    experiment_id TEXT NOT NULL CHECK(length(trim(experiment_id))>0),
                    budget_identity TEXT NOT NULL CHECK(length(budget_identity)=64 AND budget_identity NOT GLOB '*[^0-9a-f]*'),
                    created_at_utc TEXT NOT NULL,
                    PRIMARY KEY(workspace_id,attempt_id),
                    FOREIGN KEY(workspace_id,attempt_id) REFERENCES research_attempts(workspace_id,attempt_id) ON DELETE CASCADE
                )"""
            )
            connection.execute("PRAGMA user_version=10")
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                raise RuntimeError("foreign key integrity check failed after v10 migration")
            cls._validate_research_schema_structure(connection)
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise
