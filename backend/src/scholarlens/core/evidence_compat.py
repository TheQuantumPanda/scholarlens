"""Explicit bridge from legacy text retrieval records to canonical text evidence."""
from __future__ import annotations

from scholarlens.core.evidence import ExtractionState, LegacyProvenance, Ownership, TextEvidence, canonical_evidence_id
from scholarlens.core.models import RetrievalResult
from scholarlens.core.provenance import SourceDocument


def legacy_text_evidence(result: RetrievalResult, *, source_document: SourceDocument, extraction_revision: str = "legacy-unknown") -> TextEvidence:
    """Convert only when a validated authoritative source record is supplied."""
    if result.paper_id != source_document.paper_id:
        raise ValueError("retrieved paper does not match authoritative paper identity")
    if result.source_filename != source_document.source_filename:
        raise ValueError("retrieved filename does not match authoritative source document")
    ownership = Ownership(workspace_id=source_document.workspace_id, paper_id=source_document.paper_id, document_id=source_document.document_id)
    provenance = LegacyProvenance(chunk_id=result.chunk_id, source_filename=result.source_filename, page_number=result.page_number)
    provisional = dict(modality="text", ownership=ownership, pdf_sha256=source_document.pdf_sha256,
        extraction_revision=extraction_revision, pipeline_version="legacy-unknown", regions=(),
        page_number=result.page_number, legacy_provenance=provenance,
        extraction=ExtractionState(status="partial"), original_text=result.text,
        normalized_text=None, section=None, reading_order=None, extraction_origin="legacy_retrieved_passage")
    eid = canonical_evidence_id(source_document.document_id, source_document.pdf_sha256, extraction_revision, provisional)
    return TextEvidence(evidence_id=eid, **provisional)
