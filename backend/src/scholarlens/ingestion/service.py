"""Sequential, workspace-scoped local ingestion and durable snapshot restoration."""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Iterable, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from scholarlens.core.evidence import EvidenceCollection, FigureEvidence, TableEvidence, TextEvidence
from scholarlens.core.provenance import SourceDocument
from scholarlens.ingestion.config import ExtractionConfig
from scholarlens.ingestion.docling_adapter import LocalDoclingAdapter, ParserConversion
from scholarlens.ingestion.normalization import ExtractionResult, normalize
from scholarlens.ingestion.pdf import PageCoverage, open_source
from scholarlens.storage import (CompletedExtraction, ExtractionSnapshot, LocalRepository,
    PersistenceValidationError, RecoveryReport, SnapshotStateError)


class Parser(Protocol):
    def convert(self, pdf_bytes: bytes, filename: str) -> ParserConversion: ...


def _has_usable_evidence(collection: EvidenceCollection) -> bool:
    for item in collection.evidence:
        if item.extraction.status == "failed":
            continue
        if isinstance(item, TextEvidence) and item.original_text.strip():
            return True
        if isinstance(item, TableEvidence):
            if any(cell.text.strip() for cell in item.cells) or _has_visual_source(item):
                return True
        if isinstance(item, FigureEvidence) and _has_visual_source(item):
            return True
    return False


def _has_visual_source(item) -> bool:
    return item.crop is not None or any(
        region.geometry_state == "valid" and region.geometry is not None and region.bbox is not None
        for region in item.regions
    )


class UnusableExtraction(ValueError):
    """Conversion produced no usable canonical evidence."""


class IngestionFailure(RuntimeError):
    def __init__(self, document: SourceDocument, snapshot: ExtractionSnapshot, cause: Exception):
        self.document = document
        self.snapshot = snapshot
        self.category = type(cause).__name__
        self.diagnostics = tuple(getattr(cause, "diagnostics", ()))
        super().__init__(f"{self.category}: {cause}")


class _Coverage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    page_number: int = Field(ge=1)
    native_passages: int = Field(ge=0)
    raster_only: bool
    blank: bool


class ExtractionManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: int = Field(ge=1, le=1)
    workspace_id: str
    document_id: str
    snapshot_id: str
    pdf_sha256: str
    configuration_fingerprint: str
    runtime_fingerprint: str
    runtime_manifest: dict
    conversion_status: str
    coverage: tuple[_Coverage, ...]
    diagnostics: tuple[str, ...]
    parser_diagnostics: tuple[dict, ...]
    modality_counts: dict[str, int]
    state_counts: dict[str, int]
    parser_asset_id: str
    parser_asset_sha256: str


@dataclass(frozen=True)
class IngestionOutcome:
    document: SourceDocument
    snapshot: ExtractionSnapshot
    collection: EvidenceCollection
    manifest: ExtractionManifest
    reused: bool


@dataclass(frozen=True)
class BatchItem:
    source_filename: str
    pdf_bytes: bytes


@dataclass(frozen=True)
class BatchOutcome:
    input: BatchItem
    result: IngestionOutcome | None
    error: Exception | None


@dataclass(frozen=True)
class RestartRecovery:
    failed_snapshots: tuple[str, ...]
    storage: RecoveryReport


class IngestionService:
    """One active writer per service. Callers must serialize writers across processes."""

    def __init__(self, repository: LocalRepository, config: ExtractionConfig, parser: Parser | None = None):
        self.repository = repository
        self.config = config
        self.parser = parser
        self._writer = threading.Lock()

    def import_pdf(self, workspace_id: str, source_filename: str, pdf_bytes: bytes,
                   *, force: bool = False) -> IngestionOutcome:
        if not isinstance(pdf_bytes, bytes):
            raise TypeError("PDF input must be bytes")
        candidate = SourceDocument.from_pdf(workspace_id=workspace_id, paper_id="validation",
            document_id="validation", source_filename=source_filename, pdf_bytes=pdf_bytes)
        with open_source(candidate, pdf_bytes):
            pass
        with self._writer:
            document = self.repository.register_pdf(workspace_id, paper_id="paper_" + uuid.uuid4().hex,
                source_filename=source_filename, pdf_bytes=pdf_bytes)
            return self._extract(document, force=force)

    def extract(self, workspace_id: str, document_id: str, *, force: bool = False) -> IngestionOutcome:
        with self._writer:
            document = self.repository.get_document(workspace_id, document_id)
            return self._extract(document, force=force)

    def restore(self, workspace_id: str, document_id: str) -> IngestionOutcome | None:
        document = self.repository.get_document(workspace_id, document_id)
        completed = self.repository.compatible_completed(workspace_id, document_id,
            pdf_sha256=document.pdf_sha256, extraction_revision=self.config.extraction_revision,
            pipeline_version=self.config.pipeline_identity, schema_version=self.config.schema_version)
        return None if completed is None else self._restore(document, completed)

    def import_many(self, workspace_id: str, inputs: Iterable[BatchItem]) -> tuple[BatchOutcome, ...]:
        outcomes = []
        for item in inputs:
            try:
                outcomes.append(BatchOutcome(item, self.import_pdf(workspace_id, item.source_filename, item.pdf_bytes), None))
            except Exception as exc:
                outcomes.append(BatchOutcome(item, None, exc))
        return tuple(outcomes)

    def recover_interrupted(self, workspace_id: str, *, writers_quiesced: bool) -> RestartRecovery:
        if not writers_quiesced:
            raise SnapshotStateError("restart recovery requires quiesced writers")
        with self._writer:
            failed = []
            for snapshot in self.repository.pending_snapshots(workspace_id):
                self.repository.fail_snapshot(workspace_id, snapshot.snapshot_id, "interrupted ingestion")
                failed.append(snapshot.snapshot_id)
            for snapshot in self.repository.failed_snapshots(workspace_id):
                self.repository.discard_snapshot_staging(workspace_id, snapshot.snapshot_id)
            return RestartRecovery(tuple(failed), self.repository.recover(workspace_id))

    def _extract(self, document: SourceDocument, *, force: bool) -> IngestionOutcome:
        if not force:
            cached = self.restore(document.workspace_id, document.document_id)
            if cached is not None:
                return cached
        source = self.repository.read_source_pdf(document.workspace_id, document.document_id)
        with open_source(document, source):
            pass
        snapshot = self.repository.create_snapshot(document.workspace_id, document.document_id,
            pdf_sha256=document.pdf_sha256, extraction_revision=self.config.extraction_revision,
            pipeline_version=self.config.pipeline_identity, schema_version=self.config.schema_version)
        try:
            parser = self.parser or LocalDoclingAdapter(self.config)
            conversion = parser.convert(source, document.source_filename)
            normalized = normalize(document, source, snapshot, self.config, conversion, self.repository)
            if normalized.conversion_status != "success" or normalized.configuration_fingerprint != self.config.fingerprint:
                raise PersistenceValidationError("normalization disposition or configuration mismatch")
            if not _has_usable_evidence(normalized.collection):
                raise UnusableExtraction("conversion produced no usable canonical evidence")
            parser_assets = [asset for asset in normalized.staged_assets if asset.role == "parser_artifact"]
            if len(parser_assets) != 1:
                raise PersistenceValidationError("normalization requires one parser artifact")
            manifest = self._make_manifest(document, snapshot, normalized, conversion, parser_assets[0])
            raw = manifest.model_dump_json().encode()
            staged_manifest = self.repository.stage_snapshot_asset(document.workspace_id, snapshot.snapshot_id,
                raw, role="parser_artifact", media_type="application/vnd.scholarlens.extraction+json",
                expected_sha256=hashlib.sha256(raw).hexdigest())
            self.repository.publish_snapshot(document.workspace_id, snapshot.snapshot_id, normalized.collection,
                staged_assets=(*normalized.staged_assets, staged_manifest))
            restored = self.restore(document.workspace_id, document.document_id)
            if restored is None or restored.snapshot.snapshot_id != snapshot.snapshot_id:
                raise PersistenceValidationError("published extraction could not be restored")
            return IngestionOutcome(restored.document, restored.snapshot, restored.collection, restored.manifest, False)
        except Exception as exc:
            persisted = self.repository.get_snapshot(document.workspace_id, snapshot.snapshot_id)
            if persisted.status == "completed":
                completed = self.repository.compatible_completed(document.workspace_id, document.document_id,
                    pdf_sha256=document.pdf_sha256, extraction_revision=self.config.extraction_revision,
                    pipeline_version=self.config.pipeline_identity, schema_version=self.config.schema_version)
                if completed is not None and completed.snapshot.snapshot_id == snapshot.snapshot_id:
                    restored = self._restore(document, completed)
                    return IngestionOutcome(restored.document, restored.snapshot, restored.collection, restored.manifest, False)
            if persisted.status == "pending":
                self.repository.fail_snapshot(document.workspace_id, snapshot.snapshot_id, f"{type(exc).__name__}: {exc}")
                self.repository.discard_snapshot_staging(document.workspace_id, snapshot.snapshot_id)
            raise IngestionFailure(document, self.repository.get_snapshot(document.workspace_id, snapshot.snapshot_id), exc) from exc

    def _make_manifest(self, document: SourceDocument, snapshot: ExtractionSnapshot,
                       result: ExtractionResult, conversion: ParserConversion, parser_asset) -> ExtractionManifest:
        if (conversion.source_sha256, conversion.configuration_fingerprint, conversion.runtime_fingerprint) != (
            document.pdf_sha256, self.config.fingerprint, self.config.runtime_fingerprint):
            raise PersistenceValidationError("parser source or runtime identity mismatch")
        return ExtractionManifest(version=1, workspace_id=document.workspace_id, document_id=document.document_id,
            snapshot_id=snapshot.snapshot_id, pdf_sha256=document.pdf_sha256,
            configuration_fingerprint=self.config.fingerprint, runtime_fingerprint=self.config.runtime_fingerprint,
            runtime_manifest=self.config.runtime_manifest, conversion_status=result.conversion_status,
            coverage=tuple(_Coverage(**asdict(page)) for page in result.coverage), diagnostics=result.diagnostics,
            parser_diagnostics=tuple(asdict(diagnostic) for diagnostic in result.parser_diagnostics),
            modality_counts=dict(Counter(item.modality for item in result.collection.evidence)),
            state_counts=dict(Counter(item.extraction.status for item in result.collection.evidence)),
            parser_asset_id=parser_asset.asset_id, parser_asset_sha256=parser_asset.content_sha256)

    def _restore(self, document: SourceDocument, completed: CompletedExtraction) -> IngestionOutcome:
        snapshot, collection = completed.snapshot, completed.collection
        _, raw = self.repository.snapshot_artifact(document.workspace_id, snapshot.snapshot_id,
            "extraction_manifest")
        parser_asset, parser_raw = self.repository.snapshot_artifact(document.workspace_id, snapshot.snapshot_id,
            "parser_artifact")
        try:
            manifest = ExtractionManifest.model_validate_json(raw)
        except (ValidationError, ValueError) as exc:
            raise PersistenceValidationError("invalid extraction manifest") from exc
        if (manifest.workspace_id, manifest.document_id, manifest.snapshot_id, manifest.pdf_sha256,
            manifest.configuration_fingerprint, manifest.runtime_fingerprint, manifest.conversion_status,
            manifest.parser_asset_id, manifest.parser_asset_sha256) != (
            document.workspace_id, document.document_id, snapshot.snapshot_id, document.pdf_sha256,
            self.config.fingerprint, self.config.runtime_fingerprint, "success",
            parser_asset.asset_id, parser_asset.content_sha256):
            raise PersistenceValidationError("extraction manifest identity or parser artifact mismatch")
        try:
            parser_record = json.loads(parser_raw)
        except (ValueError, TypeError) as exc:
            raise PersistenceValidationError("invalid parser artifact") from exc
        if (parser_record.get("source_sha256"), parser_record.get("configuration_fingerprint"),
            parser_record.get("runtime_fingerprint"), parser_record.get("status"),
            parser_record.get("diagnostics")) != (
            document.pdf_sha256, self.config.fingerprint, self.config.runtime_fingerprint,
            manifest.conversion_status, list(manifest.parser_diagnostics)):
            raise PersistenceValidationError("parser artifact conflicts with extraction manifest")
        if not isinstance(parser_record.get("document"), dict):
            raise PersistenceValidationError("parser artifact document is missing")
        if manifest.runtime_manifest != self.config.runtime_manifest:
            raise PersistenceValidationError("extraction runtime manifest mismatch")
        if (manifest.modality_counts != dict(Counter(item.modality for item in collection.evidence)) or
            manifest.state_counts != dict(Counter(item.extraction.status for item in collection.evidence))):
            raise PersistenceValidationError("extraction manifest counts conflict with evidence")
        if not manifest.coverage or [page.page_number for page in manifest.coverage] != list(range(1, len(manifest.coverage) + 1)):
            raise PersistenceValidationError("extraction manifest has invalid page coverage")
        if not _has_usable_evidence(collection):
            raise PersistenceValidationError("completed extraction has no usable evidence")
        return IngestionOutcome(document, snapshot, collection, manifest, True)
