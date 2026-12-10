"""Application-owned source identity and provenance contracts."""
from __future__ import annotations

import hashlib
from pydantic import Field
from scholarlens.core.evidence import StrictRecord


class SourceDocument(StrictRecord):
    workspace_id: str = Field(min_length=1)
    paper_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    source_filename: str = Field(min_length=1)
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @classmethod
    def from_pdf(cls, *, workspace_id: str, paper_id: str, document_id: str, source_filename: str, pdf_bytes: bytes) -> "SourceDocument":
        return cls(workspace_id=workspace_id, paper_id=paper_id, document_id=document_id, source_filename=source_filename, pdf_sha256=hashlib.sha256(pdf_bytes).hexdigest())
