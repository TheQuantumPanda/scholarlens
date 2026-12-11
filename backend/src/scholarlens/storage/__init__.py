"""Local SQLite and application-owned filesystem persistence."""

from scholarlens.storage.assets import AssetIntegrityError, AssetStore, StagedAsset
from scholarlens.storage.database import SCHEMA_VERSION, SQLiteDatabase, UnsupportedSchemaVersion
from scholarlens.storage.repository import (
    CompletedExtraction,
    DocumentLimitExceeded,
    ExtractionSnapshot,
    LocalRepository,
    NotFoundError,
    OwnershipError,
    PersistenceValidationError,
    RecoveryReport,
    RegisteredSnapshotAsset,
    SnapshotStateError,
    StorageError,
)

__all__ = [
    "AssetIntegrityError",
    "AssetStore",
    "CompletedExtraction",
    "DocumentLimitExceeded",
    "ExtractionSnapshot",
    "LocalRepository",
    "NotFoundError",
    "OwnershipError",
    "PersistenceValidationError",
    "RecoveryReport",
    "RegisteredSnapshotAsset",
    "SCHEMA_VERSION",
    "SnapshotStateError",
    "SQLiteDatabase",
    "StagedAsset",
    "StorageError",
    "UnsupportedSchemaVersion",
]
