"""Lazy, CPU-only Docling conversion and its application-owned trust boundary."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from scholarlens.ingestion.config import ExtractionConfig, LocalRuntimeError

if TYPE_CHECKING:
    from docling.datamodel.pipeline_options import RapidOcrOptions
    from docling_core.types.doc import DoclingDocument


@dataclass(frozen=True)
class ParserDiagnostic:
    component: str
    module: str
    message: str
    category: str
    page_number: int | None


@dataclass(frozen=True)
class ParserConversion:
    """In-process result issued by the adapter for the bytes it actually parsed."""

    source_sha256: str
    configuration_fingerprint: str
    runtime_fingerprint: str
    status: str
    diagnostics: tuple[ParserDiagnostic, ...]
    document: DoclingDocument | None


class ParserFailure(ValueError):
    def __init__(self, status: str, diagnostics: tuple[ParserDiagnostic, ...] = ()):
        self.status = status
        self.diagnostics = diagnostics
        super().__init__(f"parser result is not publishable: {status}")


def _rapid_ocr_options(config: ExtractionConfig, root: Path) -> RapidOcrOptions:
    from docling.datamodel.pipeline_options import RapidOcrOptions

    detection, recognition, classification = (
        str(root / artifact.relative_path) for artifact in config.ocr_models
    )
    return RapidOcrOptions(
        lang=["en"], backend="onnxruntime", model_size="small",
        det_model_path=detection, rec_model_path=recognition, cls_model_path=classification,
    )


class LocalDoclingAdapter:
    def __init__(self, config: ExtractionConfig):
        self._config = config
        self._converter = None
        self._model_root = None

    def _get_converter(self, root: Path):
        if self._converter is not None and self._model_root == root:
            return self._converter
        # These flags are process-wide. Ingestion runs sequentially at this checkpoint.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            from docling.backend.docling_parse_backend import ThreadedDoclingParseDocumentBackend
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.object_detection_engine_options import TransformersObjectDetectionEngineOptions
            from docling.datamodel.pipeline_options import (AcceleratorDevice, AcceleratorOptions,
                LayoutObjectDetectionOptions, PdfPipelineOptions, TableFormerMode, TableStructureOptions)
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline

            options = PdfPipelineOptions(
                artifacts_path=root,
                accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CPU, num_threads=self._config.threads),
                layout_options=LayoutObjectDetectionOptions.from_preset(
                    "layout_heron_default", engine_options=TransformersObjectDetectionEngineOptions(compile_model=False),
                ),
                do_ocr=self._config.ocr_enabled,
                do_table_structure=True,
                table_structure_options=TableStructureOptions(
                    mode=TableFormerMode.ACCURATE, do_cell_matching=self._config.cell_matching,
                ),
                enable_remote_services=False,
                allow_external_plugins=False,
                do_picture_classification=False,
                do_picture_description=False,
                do_chart_extraction=False,
                do_code_enrichment=False,
                do_formula_enrichment=False,
            )
            if self._config.ocr_enabled:
                options.ocr_options = _rapid_ocr_options(self._config, root)
            self._converter = DocumentConverter(
                allowed_formats=[InputFormat.PDF],
                format_options={InputFormat.PDF: PdfFormatOption(
                    pipeline_cls=StandardPdfPipeline,
                    backend=ThreadedDoclingParseDocumentBackend,
                    pipeline_options=options,
                )},
            )
            self._model_root = root
        except ImportError as exc:
            raise LocalRuntimeError("Docling Slim local PDF and OCR extras are required for ingestion") from exc
        return self._converter

    def convert(self, pdf_bytes: bytes, filename: str) -> ParserConversion:
        if not isinstance(pdf_bytes, bytes):
            raise TypeError("conversion requires immutable PDF bytes")
        source_sha256 = hashlib.sha256(pdf_bytes).hexdigest()
        root = self._config.verify_models()
        self._config.verify_parser_runtime()
        converter = self._get_converter(root)
        from docling.datamodel.base_models import DocumentStream

        try:
            result = converter.convert(DocumentStream(name=filename, stream=BytesIO(pdf_bytes)), raises_on_error=False)
        except Exception as exc:
            raise ParserFailure("failure", (
                ParserDiagnostic("adapter", type(exc).__name__, str(exc), "exception", None),
            )) from exc
        diagnostics = tuple(ParserDiagnostic(
            error.component_type.value, error.module_name, error.error_message,
            error.category.value, error.page_no,
        ) for error in result.errors)
        return ParserConversion(
            source_sha256, self._config.fingerprint, self._config.runtime_fingerprint,
            result.status.value, diagnostics, result.document,
        )
