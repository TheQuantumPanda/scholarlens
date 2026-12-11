"""Offline document extraction boundary; Docling imports remain lazy."""

from scholarlens.ingestion.config import ExtractionConfig, LocalRuntimeError, ModelArtifact, ModelIntegrityError, RAPID_OCR_MODELS
from scholarlens.ingestion.docling_adapter import LocalDoclingAdapter, ParserConversion, ParserDiagnostic, ParserFailure
from scholarlens.ingestion.normalization import AssetStager, ExtractionResult, IncompatibleExtractionContext, normalize
from scholarlens.ingestion.pdf import CropRenderingError, InvalidSourceDocument, InvalidSourceRegion, PageCoverage, NativePassage, native_passages, open_source, render_source_crop

__all__ = ["AssetStager", "CropRenderingError", "ExtractionConfig", "ExtractionResult", "IncompatibleExtractionContext",
    "InvalidSourceDocument", "InvalidSourceRegion", "LocalDoclingAdapter", "LocalRuntimeError", "ModelArtifact",
    "ModelIntegrityError", "NativePassage", "PageCoverage", "ParserConversion", "ParserDiagnostic", "ParserFailure", "RAPID_OCR_MODELS", "native_passages",
    "normalize", "open_source", "render_source_crop", "BatchItem", "BatchOutcome",
    "IngestionFailure", "IngestionOutcome", "IngestionService", "RestartRecovery", "UnusableExtraction"]

from scholarlens.ingestion.service import BatchItem, BatchOutcome, IngestionFailure, IngestionOutcome, IngestionService, RestartRecovery, UnusableExtraction
