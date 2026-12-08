from __future__ import annotations

import os
from pathlib import Path

import pymupdf

from scholarlens.models import PageText, PageVisual

DEFAULT_VISUAL_RENDER_DPI = 120
DEFAULT_VISUAL_MAX_DIM = 1400
DEFAULT_VQA_RENDER_DPI = 180
DEFAULT_VQA_MAX_DIM = 1800


def default_paper_id(filename: str) -> str:
    stem = Path(filename).stem.strip()
    return stem or "uploaded-paper"


def visual_render_settings() -> tuple[int, int]:
    """Read configurable visual page rendering DPI and max pixel dimension."""
    dpi = int(os.environ.get("SCHOLARLENS_VISUAL_RENDER_DPI", str(DEFAULT_VISUAL_RENDER_DPI)))
    max_dim = int(os.environ.get("SCHOLARLENS_VISUAL_MAX_DIM", str(DEFAULT_VISUAL_MAX_DIM)))
    if dpi < 36 or max_dim < 128:
        raise ValueError("Visual rendering DPI (>=36) and max dimension (>=128) must be positive")
    return dpi, max_dim


def vqa_render_settings() -> tuple[int, int]:
    """Read higher-resolution rendering settings used only during visual Q&A."""
    dpi = int(os.environ.get("SCHOLARLENS_VQA_RENDER_DPI", str(DEFAULT_VQA_RENDER_DPI)))
    max_dim = int(os.environ.get("SCHOLARLENS_VQA_MAX_DIM", str(DEFAULT_VQA_MAX_DIM)))
    if dpi < 36 or max_dim < 128:
        raise ValueError("VQA rendering DPI (>=36) and max dimension (>=128) must be positive")
    return dpi, max_dim


def render_pdf_page_image(
    pdf_bytes: bytes,
    page_number: int,
    *,
    dpi: int | None = None,
    max_dimension: int | None = None,
) -> bytes:
    """Render a single PDF page to PNG bytes at the requested resolution."""
    default_dpi, default_max_dim = vqa_render_settings()
    target_dpi = dpi if dpi is not None else default_dpi
    target_max_dim = max_dimension if max_dimension is not None else default_max_dim
    if target_dpi < 36 or target_max_dim < 128:
        raise ValueError("VQA rendering DPI (>=36) and max dimension (>=128) must be positive")
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        if page_number < 1 or page_number > len(document):
            raise ValueError(f"Page number {page_number} out of range (1..{len(document)})")
        page = document[page_number - 1]
        rect = page.rect
        scale = target_dpi / 72.0
        longest = max(rect.width * scale, rect.height * scale, 1.0)
        if longest > target_max_dim:
            scale *= target_max_dim / longest
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return pix.tobytes("png")


def extract_pdf_pages(
    pdf_bytes: bytes,
    source_filename: str,
    paper_id: str | None = None,
) -> list[PageText]:
    """Extract text from a PDF while preserving page-level provenance."""
    resolved_paper_id = paper_id or default_paper_id(source_filename)
    pages: list[PageText] = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for page_index, page in enumerate(document, start=1):
            text = page.get_text("text") or ""
            pages.append(
                PageText(
                    paper_id=resolved_paper_id,
                    source_filename=source_filename,
                    page_number=page_index,
                    text=text,
                )
            )

    return pages


def render_pdf_pages(
    pdf_bytes: bytes,
    source_filename: str,
    paper_id: str | None = None,
    *,
    dpi: int | None = None,
    max_dimension: int | None = None,
) -> list[PageVisual]:
    """Render each PDF page as a bounded PNG image while preserving provenance."""
    resolved_paper_id = paper_id or default_paper_id(source_filename)
    default_dpi, default_max_dim = visual_render_settings()
    target_dpi = dpi if dpi is not None else default_dpi
    target_max_dim = max_dimension if max_dimension is not None else default_max_dim
    if target_dpi < 36 or target_max_dim < 128:
        raise ValueError("Visual rendering DPI (>=36) and max dimension (>=128) must be positive")

    visuals: list[PageVisual] = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for page_index, page in enumerate(document, start=1):
            rect = page.rect
            scale = target_dpi / 72.0
            longest = max(rect.width * scale, rect.height * scale, 1.0)
            if longest > target_max_dim:
                scale *= target_max_dim / longest
            matrix = pymupdf.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            png_bytes = pix.tobytes("png")
            width, height = pix.width, pix.height
            del pix
            visuals.append(
                PageVisual(
                    paper_id=resolved_paper_id,
                    source_filename=source_filename,
                    page_number=page_index,
                    visual_id=f"{resolved_paper_id}:visual:p{page_index}",
                    dpi=target_dpi,
                    width=width,
                    height=height,
                    image_bytes=png_bytes,
                    description=(
                        f"Rendered PDF page {page_index} of {source_filename} "
                        f"({width}x{height} px)"
                    ),
                )
            )
    return visuals
