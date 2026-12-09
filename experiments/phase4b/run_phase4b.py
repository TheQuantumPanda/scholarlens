from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))

import psutil
import pymupdf
from scholarlens.core.pdf import extract_pdf_pages


def fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_evidence_id(paper_id: str, page: int, kind: str, ordinal: int, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"{paper_id}:p{page}:{kind}{ordinal}:{digest}"


def _finite_ordered_rect(rect: list[float]) -> bool:
    return len(rect) == 4 and all(math.isfinite(v) for v in rect) and rect[0] < rect[2] and rect[1] < rect[3]


def bbox_to_display_rect(box: dict, page_height: float, origin: str) -> pymupdf.Rect:
    """Convert Docling's top/bottom coordinates to a top-left display rectangle.

    Docling's saved standard-PDF output uses BOTTOMLEFT coordinates in the
    rotated display page box. The supplied page height is therefore Docling's
    display height, not PyMuPDF's unrotated crop-box height.
    """
    try:
        values = [float(box[k]) for k in ("l", "t", "r", "b")]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("missing_or_invalid_bbox_field") from exc
    if not all(math.isfinite(v) for v in values) or page_height <= 0 or not math.isfinite(page_height):
        raise ValueError("non_finite_or_missing_geometry")
    left, top, right, bottom = values
    normalized_origin = origin.upper()
    if normalized_origin.endswith("BOTTOMLEFT"):
        top, bottom = page_height - top, page_height - bottom
    elif not normalized_origin.endswith("TOPLEFT"):
        raise ValueError(f"unsupported_coordinate_origin:{origin}")
    rect = pymupdf.Rect(left, top, right, bottom)
    if rect.is_empty or rect.is_infinite or rect.width <= 0 or rect.height <= 0:
        raise ValueError("inverted_or_empty_geometry")
    return rect


def display_rect_to_source(rect: pymupdf.Rect, page: pymupdf.Page) -> pymupdf.Rect:
    """Map a display-space box to PyMuPDF crop-local, unrotated page space.

    PyMuPDF text extraction and `get_pixmap(clip=...)` use a zero-origin crop
    coordinate space. Derotation returns this crop-local coordinate space;
    adding `cropbox_position` would shift it twice.
    """
    crop = pymupdf.Rect(0, 0, page.cropbox.width, page.cropbox.height)
    mapped = rect * page.derotation_matrix if page.rotation else pymupdf.Rect(rect)
    if not _finite_ordered_rect([mapped.x0, mapped.y0, mapped.x1, mapped.y1]):
        raise ValueError("invalid_transformed_geometry")
    if mapped.x0 < crop.x0 - 1e-3 or mapped.y0 < crop.y0 - 1e-3 or mapped.x1 > crop.x1 + 1e-3 or mapped.y1 > crop.y1 + 1e-3:
        raise ValueError("transformed_geometry_out_of_bounds")
    return mapped


def crop_rect(rect: list[float], width: float, height: float) -> pymupdf.Rect:
    x0, y0, x1, y1 = rect
    return pymupdf.Rect(max(0, x0), max(0, y0), min(width, x1), min(height, y1))


def result_page_height(doc, page_no: int) -> float:
    page = doc.pages.get(page_no)
    size = getattr(page, "size", None)
    return float(getattr(size, "height", 0.0))


def tree_rss_bytes() -> int:
    proc = psutil.Process()
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss
        except psutil.Error:
            pass
    return total


class TreeRssSampler:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, tree_rss_bytes())
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, tree_rss_bytes())


def build_converter(artifacts: Path, threads: int, ocr: bool = False):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import AcceleratorDevice, AcceleratorOptions, PdfPipelineOptions, RapidOcrOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(artifacts_path=str(artifacts))
    opts.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU, num_threads=threads)
    opts.do_ocr = ocr
    if ocr:
        opts.ocr_options = RapidOcrOptions(lang=["en"], backend="onnxruntime")
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.table_structure_options.do_cell_matching = True
    opts.enable_remote_services = False
    opts.allow_external_plugins = False
    opts.do_picture_classification = False
    opts.do_picture_description = False
    opts.do_chart_extraction = False
    opts.do_code_enrichment = False
    opts.do_formula_enrichment = False
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}), opts


def normalize(result, paper_id: str, filename: str, source: Path, crop_dir: Path):
    source_bytes = source.read_bytes()
    fingerprint_id = fingerprint(source_bytes)
    doc = result.document
    page_meta = {}
    source_doc = pymupdf.open(stream=source_bytes, filetype="pdf")
    for n, page in doc.pages.items():
        size = getattr(page, "size", None)
        page_meta[str(n)] = {
            "page_number": int(n),
            "display_width_pt": getattr(size, "width", None),
            "display_height_pt": getattr(size, "height", None),
            "width_pt": float(source_doc[int(n)-1].cropbox.width) if 1 <= int(n) <= len(source_doc) else None,
            "height_pt": float(source_doc[int(n)-1].cropbox.height) if 1 <= int(n) <= len(source_doc) else None,
            "rotation": source_doc[int(n)-1].rotation if 1 <= int(n) <= len(source_doc) else 0,
            "cropbox_pt": list(source_doc[int(n)-1].cropbox) if 1 <= int(n) <= len(source_doc) else None,
            "coordinate_convention": "region rect_pt uses PyMuPDF crop-local unrotated coordinates accepted by get_pixmap(clip=); cropbox_pt records the source-page offset; Docling display coordinates are retained per region",
        }
    evidence = []
    item_ref_map = {}
    counts = {}
    iterated = [item for item, _level in doc.iterate_items(with_groups=True)]
    seen = {id(item) for item in iterated}
    for collection in (doc.texts, doc.tables, doc.pictures):
        for item in collection:
            if id(item) not in seen:
                iterated.append(item)
                seen.add(id(item))
    evidence_object_ids = {id(item) for collection in (doc.texts, doc.tables, doc.pictures) for item in collection}
    for item in iterated:
        label = getattr(getattr(item, "label", None), "value", None) or str(getattr(item, "label", "unknown"))
        kind = label.lower()
        text = getattr(item, "text", None) or ""
        caption_text = getattr(item, "caption_text", None)
        if not text and isinstance(caption_text, str):
            text = caption_text
        text = str(text)
        provs = getattr(item, "prov", None) or []
        refs = []
        for prov in provs:
            try:
                page_no = int(getattr(prov, "page_no", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                page_no = 0
            bbox = getattr(prov, "bbox", None)
            page = source_doc[page_no - 1] if 1 <= page_no <= len(source_doc) else None
            if bbox is None:
                refs.append({"page_number": page_no or None, "valid": False, "provenance_error": "missing_bbox"})
                continue
            if page is None:
                refs.append({"page_number": page_no or None, "valid": False, "provenance_error": "unresolvable_page"})
                continue
            raw = {"l": bbox.l, "t": bbox.t, "r": bbox.r, "b": bbox.b}
            try:
                display = bbox_to_display_rect(raw, float(result_page_height(doc, page_no)), str(getattr(bbox, "coord_origin", "")))
                rect = display_rect_to_source(display, page)
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                refs.append({"page_number": page_no, "valid": False, "provenance_error": str(exc), "bbox_original": raw})
                continue
            refs.append({"page_number": page_no, "valid": True,
                         "rect_pt": [rect.x0, rect.y0, rect.x1, rect.y1],
                         "docling_display_rect_pt": [display.x0, display.y0, display.x1, display.y1],
                         "coord_origin": "PyMuPDF crop-local unrotated page coordinates", "bbox_original": raw})
        valid_refs = [r for r in refs if r.get("valid")]
        if not text and not refs and id(item) not in evidence_object_ids:
            continue
        ordinal = counts.get((kind, valid_refs[0]["page_number"] if valid_refs else 0), 0) + 1
        key = (kind, valid_refs[0]["page_number"] if valid_refs else 0)
        counts[key] = ordinal
        evidence_id = stable_evidence_id(paper_id, key[1], kind, ordinal, text)
        asset_path = None
        if valid_refs and kind in {"picture", "figure", "table"}:
            page = source_doc[valid_refs[0]["page_number"] - 1]
            rect = pymupdf.Rect(valid_refs[0]["rect_pt"])
            if rect.is_empty or rect.is_infinite or rect.width <= 0 or rect.height <= 0:
                crop_error = "invalid_or_empty_source_region"
            else:
                try:
                    pix = render_region(page, list(rect), 200)
                    target = crop_dir / f"{evidence_id}.png"
                    if target.exists():
                        raise FileExistsError(f"refusing_to_overwrite_existing_asset:{target}")
                    pix.save(target)
                    asset_path = str(target.relative_to(ROOT))
                    crop_error = None
                except Exception as exc:
                    crop_error = f"{type(exc).__name__}: {exc}"
        else:
            crop_error = None
        caption_refs = [_ref_string(ref) for ref in (getattr(item, "captions", None) or [])]
        child_refs = [_ref_string(ref) for ref in (getattr(item, "children", None) or [])]
        reference_refs = [_ref_string(ref) for ref in (getattr(item, "references", None) or [])]
        # One usable region does not make an item complete when another
        # source region is malformed or cannot be resolved.
        provenance_ok = bool(valid_refs) and len(valid_refs) == len(refs)
        evidence.append({"paper_id": paper_id, "evidence_id": evidence_id, "document_sha256": fingerprint_id, "source_filename": filename,
                         "kind": kind, "page_number": valid_refs[0]["page_number"] if valid_refs else None,
                         "section": getattr(item, "text", None) if kind == "section_header" else None,
                         "reading_order": len(evidence), "text": text, "regions": refs, "asset_path": asset_path,
                         "caption_refs": caption_refs, "child_refs": child_refs, "reference_refs": reference_refs,
                         "table_cells": _table_cells(item) if kind == "table" else [],
                         "crop_error": crop_error,
                         "state": "complete" if provenance_ok and not crop_error else ("partial" if text or refs else "failed")})
        item_ref_map[str(getattr(item, "self_ref", ""))] = evidence[-1]
    source_doc.close()
    for normalized in evidence:
        refs = normalized.get("caption_refs", [])
        resolved = [item_ref_map[ref] for ref in refs if ref in item_ref_map]
        normalized["caption_associations"] = [{"evidence_id": e["evidence_id"], "text": e["text"]} for e in resolved]
        normalized["unresolved_caption_refs"] = [ref for ref in refs if ref not in item_ref_map]
    return {"paper_id": paper_id, "source_filename": filename, "document_sha256": fingerprint_id,
            "status": str(getattr(result, "status", "unknown")), "pages": page_meta, "evidence": evidence,
            "errors": [str(e) for e in (getattr(result, "errors", None) or [])]}


def _ref_string(ref) -> str:
    if isinstance(ref, dict):
        return str(ref.get("$ref", ""))
    return str(getattr(ref, "cref", ref))


def _table_cells(item):
    data = getattr(item, "data", None)
    cells = getattr(data, "table_cells", None) or []
    return [{"text": getattr(c, "text", ""), "row": getattr(c, "start_row_offset_idx", None),
             "col": getattr(c, "start_col_offset_idx", None), "row_span": getattr(c, "row_span", 1),
             "col_span": getattr(c, "col_span", 1), "header": bool(getattr(c, "column_header", False) or getattr(c, "row_header", False))}
            for c in cells]


def render_region(page: pymupdf.Page, rect_pt: list[float], dpi: int = 200):
    rect = pymupdf.Rect(rect_pt)
    crop = pymupdf.Rect(0, 0, page.cropbox.width, page.cropbox.height)
    if not _finite_ordered_rect([rect.x0, rect.y0, rect.x1, rect.y1]):
        raise ValueError("invalid_region_rect")
    if rect.x0 < crop.x0 - 1e-3 or rect.y0 < crop.y0 - 1e-3 or rect.x1 > crop.x1 + 1e-3 or rect.y1 > crop.y1 + 1e-3:
        raise ValueError("region_out_of_source_bounds")
    # PyMuPDF's clip argument follows the rotated display page coordinate
    # space, while normalized rect_pt is intentionally crop-local/unrotated.
    render_rect = rect * page.rotation_matrix if page.rotation else rect
    return page.get_pixmap(matrix=pymupdf.Matrix(dpi / 72, dpi / 72), clip=render_rect, alpha=False)


def run(output: Path, input_root: Path | None = None, cold: bool = False, ocr: bool = False, only: set[str] | None = None):
    total_start = time.perf_counter()
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing_to_overwrite_nonempty_run_directory:{output}")
    try:
        output.relative_to((ROOT / "artifacts/phase4b").resolve())
    except ValueError as exc:
        raise ValueError("run_output_must_be_under_artifacts_phase4b") from exc
    input_root = input_root or (ROOT / "artifacts/phase4b/run-001")
    corpus = input_root / "papers"
    models = input_root / "models"
    for d in (output / "measurements",): d.mkdir(parents=True, exist_ok=True)
    threads = int(os.environ.get("DOCLING_NUM_THREADS", "8"))
    t0 = time.perf_counter()
    converter, opts = build_converter(models, threads, ocr)
    init_s = time.perf_counter() - t0
    backend = converter.format_to_options[next(k for k in converter.format_to_options if str(k).endswith("PDF"))].backend
    summary = {"initialization_seconds": init_s, "threads": threads, "accelerator": "CPU", "ocr_enabled": ocr,
               "effective_pipeline": str(opts), "remote_services": opts.enable_remote_services,
               "external_plugins": opts.allow_external_plugins, "pdf_backend": f"{backend.__module__}.{backend.__name__}", "passes": {}}
    sources = sorted(p for p in corpus.glob("*.pdf") if only is None or p.name in only)
    for pass_name in ("cold", "warm"):
        raw = output / pass_name / "raw"; normalized = output / pass_name / "normalized"; crops = output / pass_name / "crops"
        for d in (raw, normalized, crops): d.mkdir(parents=True, exist_ok=True)
        rows = []
        for source in sources:
            data = source.read_bytes(); paper_id = source.stem
            baseline0 = time.perf_counter()
            baseline = extract_pdf_pages(data, source.name, paper_id)
            baseline_s = time.perf_counter() - baseline0
            (raw / f"{paper_id}.pymupdf.json").write_text(json.dumps([p.__dict__ for p in baseline], ensure_ascii=False, indent=2))
            before_rss = tree_rss_bytes()
            conversion0 = time.perf_counter()
            with TreeRssSampler() as sampler:
                result = converter.convert(source)
            conversion_s = time.perf_counter() - conversion0
            post_rss = tree_rss_bytes()
            export0 = time.perf_counter()
            raw_doc = result.document.export_to_dict()
            raw_path = raw / f"{paper_id}.docling.json"
            raw_path.write_text(json.dumps(raw_doc, ensure_ascii=False, indent=2, default=str))
            serialization_s = time.perf_counter() - export0
            norm = normalize(result, paper_id, source.name, source, crops)
            norm_path = normalized / f"{paper_id}.json"
            norm_path.write_text(json.dumps(norm, ensure_ascii=False, indent=2))
            render0 = time.perf_counter()
            source_doc = pymupdf.open(stream=data, filetype="pdf")
            for page in source_doc:
                page.get_pixmap(matrix=pymupdf.Matrix(200 / 72, 200 / 72), alpha=False)
            rendering_s = time.perf_counter() - render0
            rows.append({"filename": source.name, "paper_id": paper_id, "sha256": fingerprint(data), "page_count": len(baseline),
                "baseline_seconds": baseline_s, "conversion_seconds": conversion_s, "render_seconds": rendering_s,
                "serialization_seconds": serialization_s, "docling_status": str(getattr(result, "status", "unknown")),
                "evidence_count": len(norm["evidence"]), "conversion_rss_bytes": post_rss, "peak_tree_rss_bytes": sampler.peak,
                "conversion_rss_delta_bytes": max(0, post_rss-before_rss), "errors": norm["errors"],
                "output_paths": [str(raw_path.relative_to(ROOT)), str(norm_path.relative_to(ROOT))]})
            source_doc.close()
        summary["passes"][pass_name] = rows
    summary["total_elapsed_seconds"] = time.perf_counter() - total_start
    (output / "measurements" / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--only", help="Comma-separated PDF basenames to process")
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    only = set(args.only.split(",")) if args.only else None
    print(json.dumps(run(args.output, input_root=args.input_root, ocr=args.ocr, only=only), indent=2))
