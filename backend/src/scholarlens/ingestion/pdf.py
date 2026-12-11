"""Authoritative PDF validation, native passages and source rendering."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import pymupdf

from scholarlens.core.evidence import BoundingBox, PageGeometry, SourceRegion
from scholarlens.core.provenance import SourceDocument


class InvalidSourceDocument(ValueError):
    pass


class InvalidSourceRegion(ValueError):
    pass


class CropRenderingError(RuntimeError):
    pass


@dataclass(frozen=True)
class NativePassage:
    page_number: int
    reading_order: int
    original_text: str
    region: SourceRegion


@dataclass(frozen=True)
class PageCoverage:
    page_number: int
    native_passages: int
    raster_only: bool
    blank: bool


def open_source(document: SourceDocument, pdf_bytes: bytes) -> pymupdf.Document:
    document = SourceDocument.model_validate_json(document.model_dump_json())
    if not isinstance(pdf_bytes, bytes) or hashlib.sha256(pdf_bytes).hexdigest() != document.pdf_sha256:
        raise InvalidSourceDocument("registered PDF fingerprint mismatch")
    try:
        pdf = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        if pdf.needs_pass or pdf.is_encrypted or pdf.page_count < 1:
            raise InvalidSourceDocument("encrypted, password-protected or empty PDF is unsupported")
        for page in pdf:
            if page.rotation not in (0, 90, 180, 270) or page.cropbox.width <= 0 or page.cropbox.height <= 0:
                raise InvalidSourceDocument("unsupported PDF page geometry")
        return pdf
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError) as exc:
        if "pdf" in locals():
            pdf.close()
        raise InvalidSourceDocument("malformed or unreadable PDF") from exc
    except BaseException:
        if "pdf" in locals():
            pdf.close()
        raise


def page_geometry(page: pymupdf.Page) -> PageGeometry:
    return PageGeometry(page_number=page.number + 1, width_points=float(page.cropbox.width), height_points=float(page.cropbox.height), rotation_degrees=page.rotation)


def native_passages(pdf: pymupdf.Document) -> tuple[tuple[NativePassage, ...], tuple[PageCoverage, ...]]:
    passages: list[NativePassage] = []
    coverage: list[PageCoverage] = []
    for page in pdf:
        geometry = page_geometry(page)
        count = 0
        for block in page.get_text("blocks", sort=False):
            if len(block) < 7 or block[6] != 0 or not str(block[4]).strip():
                continue
            try:
                bbox = BoundingBox(x0=float(block[0]), y0=float(block[1]), x1=float(block[2]), y1=float(block[3]))
                region = SourceRegion(geometry=geometry, bbox=bbox, boundary_accuracy="validated")
            except ValueError:
                continue
            passages.append(NativePassage(geometry.page_number, count, block[4], region))
            count += 1
        has_images = bool(page.get_images(full=True))
        coverage.append(PageCoverage(geometry.page_number, count, not count and has_images, not count and not has_images))
    return tuple(passages), tuple(coverage)


def docling_region(box: object, origin: str, declared_height: float, page: pymupdf.Page) -> SourceRegion:
    """Map a parser display box into unrotated crop-local PDF points."""
    try:
        values = [float(getattr(box, name)) for name in ("l", "t", "r", "b")]
        if not all(math.isfinite(v) for v in (*values, declared_height)) or declared_height <= 0:
            raise ValueError("nonfinite geometry")
        left, top, right, bottom = values
        if origin.upper().endswith("BOTTOMLEFT"):
            top, bottom = declared_height - top, declared_height - bottom
        elif not origin.upper().endswith("TOPLEFT"):
            raise ValueError("unsupported coordinate origin")
        display = pymupdf.Rect(left, top, right, bottom)
        if display.is_empty or display.is_infinite or left >= right or top >= bottom:
            raise ValueError("inverted geometry")
        if declared_height > page.rect.height + 1e-2 or declared_height < page.rect.height - 1e-2:
            raise ValueError("parser page height differs from source")
        source = display * page.derotation_matrix if page.rotation else display
        geometry = page_geometry(page)
        return SourceRegion(geometry=geometry, bbox=BoundingBox(x0=source.x0, y0=source.y0, x1=source.x1, y1=source.y1), boundary_accuracy="parser_detected")
    except (TypeError, AttributeError, ValueError, OverflowError) as exc:
        raise InvalidSourceRegion(str(exc)) from exc


def render_source_crop(page: pymupdf.Page, region: SourceRegion, dpi: int = 200) -> bytes:
    if region.geometry_state != "valid" or region.geometry != page_geometry(page) or region.bbox is None:
        raise InvalidSourceRegion("crop requires valid geometry for this source page")
    box = region.bbox
    source = pymupdf.Rect(box.x0, box.y0, box.x1, box.y1)
    display = source * page.rotation_matrix if page.rotation else source
    try:
        image = page.get_pixmap(matrix=pymupdf.Matrix(dpi / 72, dpi / 72), clip=display, alpha=False).tobytes("png")
        decoded = pymupdf.Pixmap(image)
        if decoded.width < 1 or decoded.height < 1:
            raise CropRenderingError("empty encoded image")
        return image
    except (RuntimeError, ValueError) as exc:
        raise CropRenderingError("source crop rendering failed") from exc
