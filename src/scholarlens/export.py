"""Shared, LLM-free export utilities for ScholarLens V1 outputs."""

from __future__ import annotations

import csv
import html
import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pymupdf

from scholarlens.analysis import EXTRACTION_GROUPS
from scholarlens.comparison import ComparisonMatrix
from scholarlens.cross_paper import (
    CrossPaperGenerationResult,
    CrossPaperPool,
    paper_aliases,
)
from scholarlens.evidence_view import (
    ClaimEvidenceView,
    EvidenceViewItem,
    prepare_analysis_claim,
    prepare_cross_paper_claims,
    prepare_synthesis_claims,
)
from scholarlens.generation import GenerationResult
from scholarlens.models import (
    AnalysisEvidence,
    PageText,
    PaperAnalysis,
    RetrievalResult,
    TextChunk,
)
from scholarlens.synthesis import Classification, SynthesisResult
from scholarlens.ui import normalize_markdown_tables, paper_inventory

_WINDOWS_RESERVED_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]+')
_CROSS_PAPER_UNESCAPE = re.compile(r"\\([\\`*_{}\[\]()<>#!|~])")
_INLINE_MD_TOKEN = re.compile(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)")

_SYNTHESIS_LABELS: dict[Classification, str] = {
    Classification.CONSENSUS: "Consensus",
    Classification.POTENTIAL_DISAGREEMENT: "Potential disagreement",
    Classification.INSUFFICIENT_EVIDENCE: "Insufficient evidence",
}

_MAX_PDF_PAGES = 500


@dataclass(frozen=True)
class SessionExportBundle:
    """Snapshot of all currently available outputs in the V1 session."""

    pages: Sequence[PageText] = ()
    chunks: Sequence[TextChunk] = ()
    paper_analyses: Sequence[PaperAnalysis] = ()
    comparison_matrix: ComparisonMatrix | None = None
    qa_result: GenerationResult | None = None
    qa_question: str | None = None
    qa_evidence: Sequence[RetrievalResult] = ()
    cross_paper_result: CrossPaperGenerationResult | None = None
    cross_paper_pool: CrossPaperPool | None = None
    synthesis_result: SynthesisResult | None = None
    paper_names: Mapping[str, str] | None = None

    def has_generated_outputs(self) -> bool:
        """Return True when at least one generated or retrieved output exists."""
        return bool(
            self.paper_analyses
            or self.comparison_matrix is not None
            or self.qa_result is not None
            or self.qa_evidence
            or self.cross_paper_result is not None
            or self.cross_paper_pool is not None
            or self.synthesis_result is not None
        )


def field_display_name(field_name: str) -> str:
    """Convert snake_case field name to readable display name."""
    return field_name.replace("_", " ").capitalize()


def safe_filename(stem: str, extension: str, *, max_length: int = 80) -> str:
    """Create a cross-platform safe filename with a normalized extension."""
    cleaned = _UNSAFE_FILENAME_CHARS.sub("-", " ".join(stem.split()))
    cleaned = re.sub(r"\s+", "-", cleaned)
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip(".-_ ")
    if not cleaned:
        cleaned = "scholarlens-export"
    if cleaned.upper() in _WINDOWS_RESERVED_NAMES:
        cleaned = f"export-{cleaned}"
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip(".-_ ") or "scholarlens-export"
    ext = extension.lstrip(".").lower()
    ext = _UNSAFE_FILENAME_CHARS.sub("", ext) or "txt"
    return f"{cleaned}.{ext}"


def _resolve_analysis_filename(
    analysis: PaperAnalysis,
    source_filename: str | None = None,
) -> str:
    if source_filename:
        return source_filename
    for group in EXTRACTION_GROUPS:
        for definition in group.fields:
            field = getattr(analysis, definition.name)
            for ev in field.evidence:
                if ev.result.source_filename:
                    return ev.result.source_filename
    return analysis.paper_id


def _format_citation_summary(
    evidence: Sequence[AnalysisEvidence | EvidenceViewItem],
) -> str:
    """Build a compact human-readable citation string from resolved evidence."""
    parts: list[str] = []
    for item in evidence:
        result = item.result
        if result is None:
            parts.append(f"{item.evidence_id} (missing reference)")
            continue
        parts.append(
            f"{item.evidence_id} ({result.source_filename}, p. {result.page_number}, {result.chunk_id})"
        )
    return "; ".join(parts)


def _md_blockquote(text: str) -> str:
    """Format multi-line untrusted text as a safe Markdown blockquote."""
    lines = text.splitlines() or [""]
    return "\n".join(f"> {line}" if line else ">" for line in lines)


def _format_provider_model(provider: str | None, model: str | None) -> str:
    return (
        f"{provider or 'No provider call'} · "
        f"{model or 'No model call (no evidence)'}"
    )


def _unescape_cross_paper_markdown(text: str) -> str:
    return _CROSS_PAPER_UNESCAPE.sub(r"\1", text)


def _soft_break_html(text: str, *, max_token_width: int = 32) -> str:
    """HTML-escape text and insert <wbr> inside long unbroken tokens."""
    parts = re.split(rf"(\S{{{max_token_width + 1},}})", text)
    out: list[str] = []
    for part in parts:
        if len(part) > max_token_width and not re.search(r"\s", part):
            chunks = (
                html.escape(part[i:i + max_token_width])
                for i in range(0, len(part), max_token_width)
            )
            out.append("<wbr>".join(chunks))
        else:
            out.append(html.escape(part))
    return "".join(out)


def _format_inline_md_html(text: str) -> str:
    """Convert basic inline Markdown spans to HTML while escaping raw HTML."""
    out: list[str] = []
    pos = 0
    for match in _INLINE_MD_TOKEN.finditer(text):
        if match.start() > pos:
            out.append(_soft_break_html(text[pos:match.start()]))
        token = match.group(0)
        if token.startswith("`") and token.endswith("`"):
            out.append(f"<code>{_soft_break_html(token[1:-1])}</code>")
        elif token.startswith("**") and token.endswith("**"):
            out.append(f"<strong>{_soft_break_html(token[2:-2])}</strong>")
        elif token.startswith("*") and token.endswith("*"):
            out.append(f"<em>{_soft_break_html(token[1:-1])}</em>")
        pos = match.end()
    if pos < len(text):
        out.append(_soft_break_html(text[pos:]))
    return "".join(out)


def _is_md_table_separator(line: str) -> bool:
    stripped = line.strip()
    if "|" not in stripped:
        return False
    cells = [c.strip() for c in stripped.strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def _split_md_table_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _markdown_to_html(md_text: str) -> str:
    """Safely render a subset of Markdown (headings, lists, tables, paragraphs) to HTML."""
    lines = normalize_markdown_tables(md_text).splitlines()
    blocks: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        heading_match = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if heading_match:
            level = min(len(heading_match.group(1)) + 1, 5)
            blocks.append(f"<h{level}>{_format_inline_md_html(heading_match.group(2))}</h{level}>")
            i += 1
            continue

        if (
            "|" in stripped
            and i + 1 < len(lines)
            and _is_md_table_separator(lines[i + 1])
        ):
            headers = _split_md_table_row(stripped)
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_split_md_table_row(lines[i]))
                i += 1
            col_count = max(len(headers), *(len(r) for r in rows)) if rows else len(headers)
            col_width = f"{100 / max(col_count, 1):.2f}%"
            colgroup = "<colgroup>" + "".join(
                f'<col style="width: {col_width};">' for _ in range(col_count)
            ) + "</colgroup>"
            th_html = "".join(f"<th>{_format_inline_md_html(h)}</th>" for h in headers)
            tr_html_list = []
            for row in rows:
                padded = row + [""] * (col_count - len(row))
                tds = "".join(f"<td>{_format_inline_md_html(cell)}</td>" for cell in padded[:col_count])
                tr_html_list.append(f"<tr>{tds}</tr>")
            blocks.append(
                f"<table>{colgroup}<thead><tr>{th_html}</tr></thead>"
                f"<tbody>{''.join(tr_html_list)}</tbody></table>"
            )
            continue

        if re.match(r"^[-*]\s+", stripped):
            items: list[str] = []
            while i < len(lines):
                item_match = re.match(r"^\s*[-*]\s+(.+)$", lines[i])
                if not item_match:
                    break
                items.append(f"<li>{_format_inline_md_html(item_match.group(1))}</li>")
                i += 1
            blocks.append(f"<ul>{''.join(items)}</ul>")
            continue

        if re.match(r"^\d+[.)]\s+", stripped):
            items = []
            while i < len(lines):
                item_match = re.match(r"^\s*\d+[.)]\s+(.+)$", lines[i])
                if not item_match:
                    break
                items.append(f"<li>{_format_inline_md_html(item_match.group(1))}</li>")
                i += 1
            blocks.append(f"<ol>{''.join(items)}</ol>")
            continue

        para_lines: list[str] = []
        while i < len(lines):
            cur = lines[i].strip()
            if (
                not cur
                or re.match(r"^#{1,4}\s+", cur)
                or re.match(r"^[-*]\s+", cur)
                or re.match(r"^\d+[.)]\s+", cur)
                or ("|" in cur and i + 1 < len(lines) and _is_md_table_separator(lines[i + 1]))
            ):
                break
            para_lines.append(_format_inline_md_html(cur))
            i += 1
        if para_lines:
            blocks.append(f"<p>{'<br>'.join(para_lines)}</p>")
    return "\n".join(blocks)


def _paragraphs_html(text: str) -> str:
    """Render plain multi-line untrusted text into HTML paragraphs."""
    parts = [line for line in text.splitlines()]
    if not parts:
        return "<p></p>"
    return "<p>" + "<br>".join(_soft_break_html(line) for line in parts) + "</p>"


def _status_badge_html(status: str) -> str:
    css_class = {
        "SUPPORTED": "badge-ok",
        "CONSENSUS": "badge-ok",
        "UNSUPPORTED": "badge-warn",
        "POTENTIAL_DISAGREEMENT": "badge-warn",
        "INVALID_REFERENCE": "badge-warn",
        "UNVERIFIED": "badge-warn",
        "INSUFFICIENT_EVIDENCE": "badge-muted",
    }.get(status, "badge-muted")
    label = status.replace("_", " ")
    return f'<span class="badge {css_class}">{html.escape(label)}</span>'


def _render_html_to_pdf(
    body_html: str,
    *,
    doc_title: str,
    landscape: bool = False,
) -> bytes:
    """Render structured HTML into a paginated, font-subsetted PDF document."""
    full_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{
    font-family: sans-serif;
    font-size: 9.5pt;
    line-height: 1.45;
    color: #1E293B;
  }}
  h1, h2, h3, h4, h5 {{
    break-after: avoid;
  }}
  h1 {{
    font-size: 15.5pt;
    color: #0F172A;
    border-bottom: 1.5pt solid #2B6CB0;
    padding-bottom: 4pt;
    margin-top: 0;
    margin-bottom: 8pt;
  }}
  h2 {{
    font-size: 12pt;
    color: #1E3A5F;
    border-bottom: 0.75pt solid #CBD5E1;
    padding-bottom: 2pt;
    margin-top: 14pt;
    margin-bottom: 6pt;
  }}
  h3 {{
    font-size: 10.5pt;
    color: #0F172A;
    margin-top: 10pt;
    margin-bottom: 4pt;
  }}
  h4, h5 {{
    font-size: 9.5pt;
    color: #334155;
    margin-top: 8pt;
    margin-bottom: 3pt;
  }}
  p {{
    margin-top: 2pt;
    margin-bottom: 5pt;
  }}
  ul, ol {{
    margin-top: 3pt;
    margin-bottom: 6pt;
    padding-left: 16pt;
  }}
  li {{
    margin-bottom: 2pt;
  }}
  code {{
    font-family: monospace;
    font-size: 8.5pt;
    background-color: #F1F5F9;
    padding: 1pt 3pt;
  }}
  .meta {{
    font-size: 8.5pt;
    color: #475569;
    background-color: #F8FAFC;
    border: 0.75pt solid #CBD5E1;
    padding: 6pt 8pt;
    margin-bottom: 10pt;
  }}
  .card {{
    border: 0.75pt solid #CBD5E1;
    background-color: #FFFFFF;
    padding: 7pt 9pt;
    margin-bottom: 8pt;
  }}
  .evidence-box {{
    border-left: 2pt solid #5B9BD5;
    background-color: #F8FAFC;
    padding: 5pt 8pt;
    margin-top: 4pt;
    margin-bottom: 5pt;
    font-size: 8.5pt;
  }}
  .evidence-meta {{
    color: #334155;
    font-weight: bold;
    margin-bottom: 2pt;
  }}
  .muted {{
    color: #64748B;
    font-style: italic;
  }}
  .badge {{
    display: inline-block;
    font-size: 7.5pt;
    font-weight: bold;
    padding: 1.5pt 5pt;
    border-radius: 3pt;
  }}
  .badge-ok {{
    background-color: #DCFCE7;
    color: #166534;
  }}
  .badge-warn {{
    background-color: #FEF3C7;
    color: #92400E;
  }}
  .badge-muted {{
    background-color: #E2E8F0;
    color: #334155;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
    margin-top: 6pt;
    margin-bottom: 10pt;
  }}
  th, td {{
    border: 0.6pt solid #CBD5E1;
    padding: 4.5pt 5.5pt;
    text-align: left;
    vertical-align: top;
    font-size: 8.5pt;
    line-height: 1.38;
  }}
  th {{
    color: #0F172A;
    font-weight: bold;
    border-bottom: 1.5pt solid #1E3A5F;
  }}
  .field-col {{
    font-weight: bold;
    color: #0F172A;
  }}
</style>
</head>
<body>
{body_html}
</body>
</html>"""

    mediabox = pymupdf.paper_rect("a4-l" if landscape else "a4")
    where = mediabox + (36, 44, -36, -42)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    story = pymupdf.Story(html=full_html)
    more = 1
    page_count = 0
    while more and page_count < _MAX_PDF_PAGES:
        page_count += 1
        dev = writer.begin_page(mediabox)
        more, filled = story.place(where)
        story.draw(dev, None)
        writer.end_page()
        if not filled:
            break
    writer.close()

    doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    total_pages = len(doc)
    header_text = f"ScholarLens · {doc_title}"
    if len(header_text) > 95:
        header_text = header_text[:92] + "..."
    for idx, page in enumerate(doc, start=1):
        rect = page.rect
        page.insert_text(
            pymupdf.Point(36, 26),
            header_text,
            fontsize=8,
            color=(0.39, 0.45, 0.55),
        )
        page.insert_text(
            pymupdf.Point(rect.width - 96, rect.height - 20),
            f"Page {idx} of {total_pages}",
            fontsize=8,
            color=(0.39, 0.45, 0.55),
        )
    doc.subset_fonts()
    return doc.tobytes(garbage=4, deflate=True)


def _render_evidence_items_markdown(
    evidence: Sequence[AnalysisEvidence | EvidenceViewItem],
) -> list[str]:
    if not evidence:
        return ["_No cited evidence._", ""]
    lines: list[str] = []
    for item in evidence:
        result = item.result
        if result is None:
            lines.append(f"- **[{item.evidence_id}]**: Cited evidence is missing or does not belong to this paper.")
            continue
        lines.append(
            f"- **[{item.evidence_id}]** · `{result.source_filename}` · "
            f"Paper `{result.paper_id}` · Page {result.page_number} · "
            f"Chunk `{result.chunk_id}` · Distance `{result.distance:.6f}`"
        )
        lines.append("")
        lines.append(_md_blockquote(result.text))
        lines.append("")
    return lines


def _render_evidence_items_html(
    evidence: Sequence[AnalysisEvidence | EvidenceViewItem],
) -> str:
    if not evidence:
        return '<p class="muted">No cited evidence.</p>'
    blocks: list[str] = []
    for item in evidence:
        result = item.result
        if result is None:
            blocks.append(
                f'<div class="evidence-box"><div class="evidence-meta">'
                f'[{html.escape(item.evidence_id)}] Missing or invalid reference'
                f'</div></div>'
            )
            continue
        meta = (
            f"[{item.evidence_id}] · {result.source_filename} · "
            f"Paper {result.paper_id} · Page {result.page_number} · "
            f"Chunk {result.chunk_id} · Distance {result.distance:.6f}"
        )
        blocks.append(
            f'<div class="evidence-box">'
            f'<div class="evidence-meta">{_soft_break_html(meta)}</div>'
            f'{_paragraphs_html(result.text)}'
            f'</div>'
        )
    return "".join(blocks)


def _render_retrieval_results_markdown(
    results: Sequence[RetrievalResult],
    *,
    heading: str = "## Retrieved evidence",
) -> list[str]:
    lines = [heading, ""]
    if not results:
        lines.extend(["_No evidence passages retained._", ""])
        return lines
    for idx, result in enumerate(results, start=1):
        kind = "Visual page image" if result.content_type == "page_image" else "Text passage"
        lines.append(
            f"### [E{idx}] · Rank {result.rank} · {kind} · {result.source_filename}"
        )
        lines.append(
            f"- **Paper ID**: `{result.paper_id}`  \n"
            f"- **Page**: {result.page_number}  \n"
            f"- **Evidence ID / Chunk**: `{result.chunk_id}`  \n"
            f"- **Content type**: `{result.content_type}`  \n"
            f"- **Cosine distance**: `{result.distance:.6f}`"
        )
        lines.append("")
        lines.append(_md_blockquote(result.text))
        lines.append("")
    return lines


def _render_retrieval_results_html(
    results: Sequence[RetrievalResult],
    *,
    heading: str = "<h2>Retrieved evidence</h2>",
) -> str:
    if not results:
        return f'{heading}<p class="muted">No evidence passages retained.</p>'
    blocks = [heading]
    for idx, result in enumerate(results, start=1):
        kind = "Visual page" if result.content_type == "page_image" else "Text"
        meta = (
            f"[E{idx}] · Rank {result.rank} · {kind} · {result.source_filename} · "
            f"Paper {result.paper_id} · Page {result.page_number} · "
            f"ID {result.chunk_id} · Distance {result.distance:.6f}"
        )
        blocks.append(
            f'<div class="evidence-box">'
            f'<div class="evidence-meta">{_soft_break_html(meta)}</div>'
            f'{_paragraphs_html(result.text)}'
            f'</div>'
        )
    return "".join(blocks)


# ---------------------------------------------------------------------------
# 1. Individual Paper Analysis (Markdown + PDF)
# ---------------------------------------------------------------------------


def _paper_analysis_body_markdown(
    analysis: PaperAnalysis,
    *,
    source_filename: str | None = None,
    heading_level: int = 1,
) -> list[str]:
    filename = _resolve_analysis_filename(analysis, source_filename)
    h1 = "#" * heading_level
    h2 = "#" * min(heading_level + 1, 6)
    h3 = "#" * min(heading_level + 2, 6)
    lines = [
        f"{h1} Paper Analysis: {filename}",
        "",
        f"- **Paper ID**: `{analysis.paper_id}`",
        f"- **Source file**: `{filename}`",
        f"- **Generated by**: {_format_provider_model(analysis.provider, analysis.model)}",
    ]
    if analysis.timing is not None:
        lines.append(
            f"- **Timing**: Retrieval/evidence {analysis.timing.retrieval_seconds:.1f}s · "
            f"Generation {analysis.timing.generation_seconds:.1f}s · "
            f"Total {analysis.timing.total_seconds:.1f}s"
        )
    lines.append("")

    for group in EXTRACTION_GROUPS:
        lines.extend([f"{h2} {group.display_name}", ""])
        for definition in group.fields:
            field = getattr(analysis, definition.name)
            view = prepare_analysis_claim(field)
            lines.append(f"{h3} {field_display_name(definition.name)}")
            lines.append(f"- **Status**: `{view.status}`")
            if view.claim:
                lines.append("")
                lines.append(view.claim)
            else:
                lines.append("- **Value**: _Insufficient evidence — retrieved passages do not establish this field._")
            lines.append("")
            lines.extend(_render_evidence_items_markdown(view.evidence))
    return lines


def _paper_analysis_body_html(
    analysis: PaperAnalysis,
    *,
    source_filename: str | None = None,
    top_tag: str = "h1",
) -> str:
    filename = _resolve_analysis_filename(analysis, source_filename)
    group_tag = "h2" if top_tag == "h1" else "h3"
    field_tag = "h3" if top_tag == "h1" else "h4"
    meta_parts = [
        f"<strong>Paper ID:</strong> {html.escape(analysis.paper_id)}",
        f"<strong>Source file:</strong> {_soft_break_html(filename)}",
        f"<strong>Generated by:</strong> {html.escape(_format_provider_model(analysis.provider, analysis.model))}",
    ]
    if analysis.timing is not None:
        meta_parts.append(
            f"<strong>Timing:</strong> Retrieval {analysis.timing.retrieval_seconds:.1f}s · "
            f"Generation {analysis.timing.generation_seconds:.1f}s · "
            f"Total {analysis.timing.total_seconds:.1f}s"
        )

    parts = [
        f"<{top_tag}>Paper analysis: {_soft_break_html(filename)}</{top_tag}>",
        f'<div class="meta">{"<br>".join(meta_parts)}</div>',
    ]
    for group in EXTRACTION_GROUPS:
        parts.append(f"<{group_tag}>{html.escape(group.display_name)}</{group_tag}>")
        for definition in group.fields:
            field = getattr(analysis, definition.name)
            view = prepare_analysis_claim(field)
            value_html = (
                _paragraphs_html(view.claim)
                if view.claim
                else '<p class="muted">The retrieved passages do not establish this field.</p>'
            )
            parts.append(
                f'<div class="card">'
                f'<{field_tag}>{html.escape(field_display_name(definition.name))} '
                f'{_status_badge_html(view.status)}</{field_tag}>'
                f'{value_html}'
                f'{_render_evidence_items_html(view.evidence)}'
                f'</div>'
            )
    return "\n".join(parts)


def export_paper_analysis_markdown(
    analysis: PaperAnalysis,
    *,
    source_filename: str | None = None,
) -> str:
    """Export an individual 11-field PaperAnalysis to Markdown with citations."""
    return "\n".join(
        _paper_analysis_body_markdown(analysis, source_filename=source_filename)
    ).strip() + "\n"


def export_paper_analysis_pdf(
    analysis: PaperAnalysis,
    *,
    source_filename: str | None = None,
) -> bytes:
    """Export an individual 11-field PaperAnalysis to a paginated PDF report."""
    filename = _resolve_analysis_filename(analysis, source_filename)
    body = _paper_analysis_body_html(analysis, source_filename=filename)
    return _render_html_to_pdf(body, doc_title=f"Paper analysis — {filename}")


# ---------------------------------------------------------------------------
# 2. Comparison Matrix (CSV + XLSX + PDF + Markdown)
# ---------------------------------------------------------------------------


def _matrix_cell_text(value: str | None, is_supported: bool) -> str:
    if is_supported and value is not None:
        return value
    return "Insufficient evidence"


def _csv_safe_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection while preserving finite numbers."""
    if not isinstance(value, str) or not value:
        return value
    stripped = value.lstrip(" \t\r\n")
    trigger_chars = ("=", "+", "-", "@")
    if value[0] in ("\t", "\r") or (stripped and stripped[0] in trigger_chars):
        try:
            parsed = float(stripped)
            if math.isfinite(parsed):
                return value
        except ValueError:
            pass
        return "'" + value
    return value


def _csv_safe_row(row: Sequence[Any]) -> list[Any]:
    return [_csv_safe_cell(cell) for cell in row]


def export_comparison_matrix_csv(matrix: ComparisonMatrix) -> bytes:
    """Export a ComparisonMatrix using structured source data to UTF-8 CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    headers = ["Field"]
    for paper in matrix.papers:
        label = f"{paper.source_filename} ({paper.paper_id})"
        headers.append(label)
        headers.append(f"{label} Citations")
    writer.writerow(_csv_safe_row(headers))

    for field_name in matrix.fields:
        row = [field_display_name(field_name)]
        for paper in matrix.papers:
            cell = matrix.get_cell(paper.paper_id, field_name)
            supported = cell.status.name == "SUPPORTED" and cell.value is not None
            row.append(_matrix_cell_text(cell.value, supported))
            row.append(_format_citation_summary(cell.evidence))
        writer.writerow(_csv_safe_row(row))
    return buf.getvalue().encode("utf-8-sig")


def export_comparison_matrix_xlsx(matrix: ComparisonMatrix) -> bytes:
    """Export a ComparisonMatrix and its evidence provenance to a multi-sheet XLSX workbook."""
    wb = openpyxl.Workbook()

    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    alt_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    field_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    bold_font = Font(bold=True, color="0F172A", size=10)
    body_font = Font(color="1E293B", size=10)
    muted_font = Font(italic=True, color="64748B", size=10)
    top_wrap = Alignment(wrap_text=True, vertical="top", horizontal="left")

    # Sheet 1: Comparison Matrix
    ws_matrix = wb.active
    ws_matrix.title = "Comparison Matrix"
    ws_matrix.freeze_panes = "B2"

    matrix_headers = ["Field", *(f"{p.source_filename} ({p.paper_id})" for p in matrix.papers)]
    for col_idx, header in enumerate(matrix_headers, start=1):
        cell = ws_matrix.cell(row=1, column=col_idx, value=header)
        cell.data_type = "s"
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = top_wrap
    ws_matrix.row_dimensions[1].height = 28

    for row_idx, field_name in enumerate(matrix.fields, start=2):
        field_cell = ws_matrix.cell(row=row_idx, column=1, value=field_display_name(field_name))
        field_cell.data_type = "s"
        field_cell.font = bold_font
        field_cell.fill = field_fill
        field_cell.alignment = top_wrap

        max_lines = 1
        for offset, paper in enumerate(matrix.papers, start=2):
            comp_cell = matrix.get_cell(paper.paper_id, field_name)
            supported = comp_cell.status.name == "SUPPORTED" and comp_cell.value is not None
            text = _matrix_cell_text(comp_cell.value, supported)
            xl_cell = ws_matrix.cell(row=row_idx, column=offset, value=text)
            xl_cell.data_type = "s"
            xl_cell.font = body_font if supported else muted_font
            xl_cell.alignment = top_wrap
            if row_idx % 2 == 1:
                xl_cell.fill = alt_fill
            estimated_lines = max(
                sum((len(line) // 38) + 1 for line in (text.splitlines() or [""])),
                1,
            )
            max_lines = max(max_lines, estimated_lines)
        ws_matrix.row_dimensions[row_idx].height = min(max(22, max_lines * 14.5 + 8), 320)

    ws_matrix.column_dimensions["A"].width = 24
    for col_idx in range(2, len(matrix_headers) + 1):
        ws_matrix.column_dimensions[get_column_letter(col_idx)].width = 44

    # Sheet 2: Evidence & Citations
    ws_ev = wb.create_sheet("Evidence & Citations")
    ws_ev.freeze_panes = "A2"
    ev_headers = [
        "Field", "Paper", "Paper ID", "Status", "Extracted Value",
        "Evidence ID", "Source Filename", "Page Number", "Chunk ID",
        "Cosine Distance", "Source Text",
    ]
    for col_idx, header in enumerate(ev_headers, start=1):
        cell = ws_ev.cell(row=1, column=col_idx, value=header)
        cell.data_type = "s"
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = top_wrap
    ws_ev.row_dimensions[1].height = 26

    ev_row = 2
    for field_name in matrix.fields:
        display = field_display_name(field_name)
        for paper in matrix.papers:
            comp_cell = matrix.get_cell(paper.paper_id, field_name)
            supported = comp_cell.status.name == "SUPPORTED" and comp_cell.value is not None
            val_text = _matrix_cell_text(comp_cell.value, supported)
            if not comp_cell.evidence:
                row_values: list[Any] = [
                    display, paper.source_filename, paper.paper_id,
                    comp_cell.status.name, val_text, "", "", None, "", None, "",
                ]
                _write_xlsx_row(ws_ev, ev_row, row_values, body_font, top_wrap, alt_fill if ev_row % 2 == 1 else None)
                ev_row += 1
                continue
            for item in comp_cell.evidence:
                res = item.result
                row_values = [
                    display, paper.source_filename, paper.paper_id,
                    comp_cell.status.name, val_text,
                    item.evidence_id, res.source_filename, res.page_number,
                    res.chunk_id, round(float(res.distance), 6), res.text,
                ]
                _write_xlsx_row(ws_ev, ev_row, row_values, body_font, top_wrap, alt_fill if ev_row % 2 == 1 else None)
                ev_row += 1

    ev_widths = [22, 26, 20, 20, 42, 12, 26, 12, 22, 15, 56]
    for col_idx, width in enumerate(ev_widths, start=1):
        ws_ev.column_dimensions[get_column_letter(col_idx)].width = width

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _write_xlsx_row(
    ws: Any,
    row_idx: int,
    values: Sequence[Any],
    font: Font,
    alignment: Alignment,
    fill: PatternFill | None,
) -> None:
    max_lines = 1
    for col_idx, value in enumerate(values, start=1):
        cell = ws.cell(row=row_idx, column=col_idx, value=value)
        if isinstance(value, str):
            cell.data_type = "s"
            estimated = sum((len(line) // 46) + 1 for line in (value.splitlines() or [""]))
            max_lines = max(max_lines, estimated)
        cell.font = font
        cell.alignment = alignment
        if fill is not None:
            cell.fill = fill
    ws.row_dimensions[row_idx].height = min(max(20, max_lines * 14 + 6), 320)


def _comparison_matrix_body_markdown(
    matrix: ComparisonMatrix,
    *,
    heading_level: int = 1,
) -> list[str]:
    h1 = "#" * heading_level
    h2 = "#" * min(heading_level + 1, 6)
    h3 = "#" * min(heading_level + 2, 6)
    paper_labels = ", ".join(f"{p.source_filename} ({p.paper_id})" for p in matrix.papers)
    lines = [
        f"{h1} Comparative Synthesis Matrix",
        "",
        f"- **Papers compared ({len(matrix.papers)})**: {paper_labels}",
        "",
        "| Field | " + " | ".join(f"{p.source_filename} ({p.paper_id})" for p in matrix.papers) + " |",
        "| --- | " + " | ".join("---" for _ in matrix.papers) + " |",
    ]
    for field_name in matrix.fields:
        row_cells = []
        for paper in matrix.papers:
            cell = matrix.get_cell(paper.paper_id, field_name)
            supported = cell.status.name == "SUPPORTED" and cell.value is not None
            raw = _matrix_cell_text(cell.value, supported)
            clean = " ".join(raw.split()).replace("|", "\\|")
            if supported and cell.evidence:
                refs = ", ".join(f"{ev.evidence_id} p.{ev.result.page_number}" for ev in cell.evidence)
                clean = f"{clean} [{refs}]"
            row_cells.append(clean)
        lines.append(f"| **{field_display_name(field_name)}** | " + " | ".join(row_cells) + " |")

    lines.extend(["", f"{h2} Field-by-Field Evidence & Citations", ""])
    for field_name in matrix.fields:
        lines.extend([f"{h3} {field_display_name(field_name)}", ""])
        for paper in matrix.papers:
            cell = matrix.get_cell(paper.paper_id, field_name)
            view = prepare_analysis_claim(cell)
            lines.append(f"- **{paper.source_filename} (`{paper.paper_id}`)** · Status: `{view.status}`")
            if view.claim:
                lines.extend(["", view.claim, ""])
            else:
                lines.extend(["", "_Insufficient evidence._", ""])
            lines.extend(_render_evidence_items_markdown(view.evidence))
    return lines


def _comparison_matrix_body_html(
    matrix: ComparisonMatrix,
    *,
    top_tag: str = "h1",
    include_evidence_details: bool = True,
) -> str:
    section_tag = "h2" if top_tag == "h1" else "h3"
    sub_tag = "h3" if top_tag == "h1" else "h4"
    n_papers = len(matrix.papers)
    field_pct = 16.0
    paper_pct = (100.0 - field_pct) / max(n_papers, 1)
    colgroup = (
        f'<colgroup><col style="width: {field_pct:.2f}%;">'
        + "".join(f'<col style="width: {paper_pct:.2f}%;">' for _ in matrix.papers)
        + "</colgroup>"
    )
    ths = "<th>Field</th>" + "".join(
        f"<th>{_soft_break_html(f'{p.source_filename} ({p.paper_id})')}</th>"
        for p in matrix.papers
    )
    trs: list[str] = []
    for idx, field_name in enumerate(matrix.fields):
        row_cls = ' class="alt-row"' if idx % 2 == 1 else ""
        tds = [f'<td class="field-col">{html.escape(field_display_name(field_name))}</td>']
        for paper in matrix.papers:
            cell = matrix.get_cell(paper.paper_id, field_name)
            supported = cell.status.name == "SUPPORTED" and cell.value is not None
            if supported and cell.value is not None:
                cites = ", ".join(f"{ev.evidence_id} p.{ev.result.page_number}" for ev in cell.evidence)
                cite_html = f'<div class="muted" style="margin-top: 3pt;">[{_soft_break_html(cites)}]</div>' if cites else ""
                tds.append(f"<td>{_paragraphs_html(cell.value)}{cite_html}</td>")
            else:
                tds.append('<td><span class="muted">Insufficient evidence</span></td>')
        trs.append(f"<tr{row_cls}>{''.join(tds)}</tr>")

    paper_list = ", ".join(f"{p.source_filename} ({p.paper_id})" for p in matrix.papers)
    parts = [
        f"<{top_tag}>Comparative synthesis matrix</{top_tag}>",
        f'<div class="meta"><strong>Papers compared ({n_papers}):</strong> {_soft_break_html(paper_list)}</div>',
        f"<table>{colgroup}<thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>",
    ]
    if include_evidence_details:
        parts.append(f"<{section_tag}>Field-by-field evidence &amp; citations</{section_tag}>")
        for field_name in matrix.fields:
            parts.append(f"<{sub_tag}>{html.escape(field_display_name(field_name))}</{sub_tag}>")
            for paper in matrix.papers:
                cell = matrix.get_cell(paper.paper_id, field_name)
                view = prepare_analysis_claim(cell)
                value_html = (
                    _paragraphs_html(view.claim)
                    if view.claim
                    else '<p class="muted">Insufficient evidence.</p>'
                )
                parts.append(
                    f'<div class="card">'
                    f'<strong>{_soft_break_html(f"{paper.source_filename} ({paper.paper_id})")}</strong> '
                    f'{_status_badge_html(view.status)}'
                    f'{value_html}'
                    f'{_render_evidence_items_html(view.evidence)}'
                    f'</div>'
                )
    return "\n".join(parts)


def export_comparison_matrix_markdown(matrix: ComparisonMatrix) -> str:
    """Export a ComparisonMatrix with full evidence provenance to Markdown."""
    return "\n".join(_comparison_matrix_body_markdown(matrix)).strip() + "\n"


def export_comparison_matrix_pdf(matrix: ComparisonMatrix) -> bytes:
    """Export a ComparisonMatrix to a landscape A4 PDF report with provenance."""
    body = _comparison_matrix_body_html(matrix, include_evidence_details=True)
    return _render_html_to_pdf(
        body,
        doc_title=f"Comparison matrix ({len(matrix.papers)} papers)",
        landscape=True,
    )


# ---------------------------------------------------------------------------
# 3. Single-Query Q&A & Retrieved Evidence (Markdown + PDF + CSV)
# ---------------------------------------------------------------------------


def _render_visual_evidence_markdown(
    visual_evidence: Sequence[RetrievalResult],
    *,
    heading: str = "## Visual Evidence Sources",
) -> list[str]:
    if not visual_evidence:
        return []
    lines = [heading, ""]
    for idx, result in enumerate(visual_evidence, start=1):
        lines.append(
            f"- **[V{idx}]** · `{result.source_filename}` · Paper `{result.paper_id}` · "
            f"Page {result.page_number} · Visual ID `{result.chunk_id}` · "
            f"Cosine distance `{result.distance:.6f}`"
        )
    lines.append("")
    return lines


def _render_visual_evidence_html(
    visual_evidence: Sequence[RetrievalResult],
    *,
    heading: str = "<h2>Visual evidence sources</h2>",
) -> str:
    if not visual_evidence:
        return ""
    boxes = [heading]
    for idx, result in enumerate(visual_evidence, start=1):
        meta = (
            f"[V{idx}] · Visual page · {result.source_filename} · "
            f"Paper {result.paper_id} · Page {result.page_number} · "
            f"Visual ID {result.chunk_id} · Distance {result.distance:.6f}"
        )
        boxes.append(
            f'<div class="evidence-box">'
            f'<div class="evidence-meta">{_soft_break_html(meta)}</div>'
            f'<p class="muted">{_soft_break_html(result.text)}</p>'
            f'</div>'
        )
    return "".join(boxes)


def _qa_answer_body_markdown(
    result: GenerationResult,
    *,
    heading_level: int = 1,
) -> list[str]:
    h1 = "#" * heading_level
    h2 = "#" * min(heading_level + 1, 6)
    lines = [
        f"{h1} Evidence-Grounded Answer",
        "",
        f"- **Question**: {result.question}",
        f"- **Generated by**: {_format_provider_model(result.provider, result.model)}",
    ]
    used_vision = bool(getattr(result, "used_vision", False))
    fallback_reason = getattr(result, "vision_fallback_reason", None)
    visual_evidence = getattr(result, "visual_evidence", ())
    if used_vision:
        lines.append(
            "- **Visual Q&A status**: Multimodal (Groq vision enabled; up to 2 retrieved page images passed as `[V#]`)"
        )
        lines.append(
            "- **Verification notice**: Claims citing `[V#]` are derived from PDF page images and are **not independently verified** by V1's text-only verifier."
        )
    if fallback_reason:
        lines.append(f"- **Visual Q&A fallback**: {fallback_reason}")
    lines.extend([
        "",
        f"{h2} Answer",
        "",
        result.answer,
        "",
    ])
    lines.extend(_render_visual_evidence_markdown(visual_evidence, heading=f"{h2} Visual Evidence Sources"))
    lines.extend(_render_retrieval_results_markdown(result.evidence, heading=f"{h2} Cited & Snapshot Text Evidence"))
    return lines


def _qa_answer_body_html(
    result: GenerationResult,
    *,
    top_tag: str = "h1",
) -> str:
    sub_tag = "h2" if top_tag == "h1" else "h3"
    meta_lines = [
        f"<strong>Question:</strong> {_soft_break_html(result.question)}",
        f"<strong>Generated by:</strong> {html.escape(_format_provider_model(result.provider, result.model))}",
    ]
    used_vision = bool(getattr(result, "used_vision", False))
    fallback_reason = getattr(result, "vision_fallback_reason", None)
    visual_evidence = getattr(result, "visual_evidence", ())
    if used_vision:
        meta_lines.append(
            "<strong>Visual Q&amp;A:</strong> Multimodal (Groq vision enabled; "
            "claims citing [V#] are not independently verified by V1's text-only verifier)"
        )
    if fallback_reason:
        meta_lines.append(
            f"<strong>Visual Q&amp;A fallback:</strong> {_soft_break_html(fallback_reason)}"
        )
    meta = "<br>".join(meta_lines)
    parts = [
        f"<{top_tag}>Evidence-grounded answer</{top_tag}>",
        f'<div class="meta">{meta}</div>',
        f"<{sub_tag}>Answer</{sub_tag}>",
        f'<div class="card">{_markdown_to_html(result.answer)}</div>',
    ]
    if visual_evidence:
        parts.append(
            _render_visual_evidence_html(
                visual_evidence,
                heading=f"<{sub_tag}>Visual evidence sources</{sub_tag}>",
            )
        )
    parts.append(
        _render_retrieval_results_html(
            result.evidence,
            heading=f"<{sub_tag}>Cited &amp; snapshot text evidence</{sub_tag}>",
        )
    )
    return "\n".join(parts)


def export_qa_answer_markdown(result: GenerationResult) -> str:
    """Export a single-query Q&A GenerationResult with its evidence snapshot to Markdown."""
    return "\n".join(_qa_answer_body_markdown(result)).strip() + "\n"


def export_qa_answer_pdf(result: GenerationResult) -> bytes:
    """Export a single-query Q&A GenerationResult with its evidence snapshot to PDF."""
    return _render_html_to_pdf(
        _qa_answer_body_html(result),
        doc_title=f"Q&A — {result.question}",
    )


def export_evidence_csv(results: Sequence[RetrievalResult]) -> bytes:
    """Export structured RetrievalResult citations and passages to UTF-8 CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([
        "Evidence ID", "Rank", "Content Type", "Paper ID", "Source Filename",
        "Page Number", "Chunk ID", "Cosine Distance", "Text",
    ])
    for idx, result in enumerate(results, start=1):
        writer.writerow(_csv_safe_row([
            f"E{idx}",
            result.rank,
            result.content_type,
            result.paper_id,
            result.source_filename,
            result.page_number,
            result.chunk_id,
            f"{result.distance:.6f}",
            result.text,
        ]))
    return buf.getvalue().encode("utf-8-sig")


def export_evidence_markdown(
    results: Sequence[RetrievalResult],
    *,
    title: str = "Retrieved Evidence",
    question: str | None = None,
) -> str:
    """Export RetrievalResult citations and verbatim passages to Markdown."""
    lines = [f"# {title}", ""]
    if question:
        lines.extend([f"- **Query**: {question}", ""])
    lines.extend(_render_retrieval_results_markdown(results, heading="## Passages"))
    return "\n".join(lines).strip() + "\n"


def export_indexed_passages_csv(chunks: Sequence[TextChunk]) -> bytes:
    """Export indexed TextChunk inventory to UTF-8 CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Paper ID", "Source Filename", "Page Number", "Chunk ID", "Text"])
    for chunk in chunks:
        writer.writerow(_csv_safe_row([
            chunk.paper_id,
            chunk.source_filename,
            chunk.page_number,
            chunk.chunk_id,
            chunk.text,
        ]))
    return buf.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------------------
# 4. Cross-Paper Q&A Synthesis (Markdown + PDF + CSV)
# ---------------------------------------------------------------------------


def _resolve_pool_paper_names(
    pool: CrossPaperPool,
    paper_names: Mapping[str, str] | None = None,
) -> dict[str, str]:
    aliases = paper_aliases(pool)
    resolved: dict[str, str] = {}
    for identity in aliases.values():
        name = (
            (paper_names or {}).get(identity.paper_id)
            or identity.source_filename
            or identity.paper_id
        )
        resolved[identity.paper_id] = name
    return resolved


def _cross_paper_body_markdown(
    result: CrossPaperGenerationResult,
    pool: CrossPaperPool,
    *,
    paper_names: Mapping[str, str] | None = None,
    heading_level: int = 1,
) -> list[str]:
    h1 = "#" * heading_level
    h2 = "#" * min(heading_level + 1, 6)
    h3 = "#" * min(heading_level + 2, 6)
    names = _resolve_pool_paper_names(pool, paper_names)
    selected_labels = ", ".join(f"{names[p.paper_id]} ({p.paper_id})" for p in pool.papers)

    lines = [
        f"{h1} Cross-Paper Synthesis",
        "",
        f"- **Question**: {result.question}",
        f"- **Selected papers ({len(pool.papers)})**: {selected_labels}",
        f"- **Generated by**: {_format_provider_model(result.provider, result.model)}",
        "",
        f"{h2} Evidence-Backed Synthesis",
        "",
        result.answer,
        "",
    ]

    claim_views = prepare_cross_paper_claims(result, pool)
    if claim_views:
        lines.extend([f"{h2} Paper Positions and Verification", ""])
        for view in claim_views:
            paper_label = f"{names.get(view.paper_id or '', view.paper_id)} (`{view.paper_id}`)"
            lines.append(f"{h3} {view.aspect} · {paper_label}")
            lines.append(f"- **Status**: `{view.status}`")
            if view.claim is not None:
                lines.extend(["", view.claim, ""])
            else:
                lines.extend(["", "_Insufficient evidence._", ""])
            lines.extend(_render_evidence_items_markdown(view.evidence))

    lines.extend([f"{h2} Candidate & Evidence Pool Summary", ""])
    for paper in pool.papers:
        retained_count = sum(r.paper_id == paper.paper_id for r in pool.evidence)
        status_note = "retrieval failed" if paper.retrieval_failed else "completed"
        lines.append(
            f"- **{names[paper.paper_id]} (`{paper.paper_id}`)**: "
            f"{status_note}, {len(paper.results)} candidates, "
            f"{paper.filtered_candidate_count} filtered, {retained_count} retained"
        )
    lines.append("")
    lines.extend(_render_retrieval_results_markdown(pool.evidence, heading=f"{h2} All Retained Source Passages"))
    return lines


def _cross_paper_body_html(
    result: CrossPaperGenerationResult,
    pool: CrossPaperPool,
    *,
    paper_names: Mapping[str, str] | None = None,
    top_tag: str = "h1",
) -> str:
    sub_tag = "h2" if top_tag == "h1" else "h3"
    names = _resolve_pool_paper_names(pool, paper_names)
    selected_labels = ", ".join(f"{names[p.paper_id]} ({p.paper_id})" for p in pool.papers)
    meta = (
        f"<strong>Question:</strong> {_soft_break_html(result.question)}<br>"
        f"<strong>Selected papers ({len(pool.papers)}):</strong> {_soft_break_html(selected_labels)}<br>"
        f"<strong>Generated by:</strong> {html.escape(_format_provider_model(result.provider, result.model))}"
    )

    clean_answer = _unescape_cross_paper_markdown(result.answer)
    parts = [
        f"<{top_tag}>Cross-paper synthesis</{top_tag}>",
        f'<div class="meta">{meta}</div>',
        f"<{sub_tag}>Evidence-backed synthesis</{sub_tag}>",
        f'<div class="card">{_markdown_to_html(clean_answer)}</div>',
    ]

    claim_views = prepare_cross_paper_claims(result, pool)
    if claim_views:
        parts.append(f"<{sub_tag}>Paper positions and verification</{sub_tag}>")
        for view in claim_views:
            paper_label = f"{names.get(view.paper_id or '', view.paper_id)} ({view.paper_id})"
            claim_html = (
                _paragraphs_html(view.claim)
                if view.claim is not None
                else '<p class="muted">Insufficient evidence.</p>'
            )
            parts.append(
                f'<div class="card">'
                f'<strong>{_soft_break_html(f"{view.aspect} · {paper_label}")}</strong> '
                f'{_status_badge_html(view.status)}'
                f'{claim_html}'
                f'{_render_evidence_items_html(view.evidence)}'
                f'</div>'
            )

    parts.append(
        _render_retrieval_results_html(
            pool.evidence,
            heading=f"<{sub_tag}>All retained source passages</{sub_tag}>",
        )
    )
    return "\n".join(parts)


def export_cross_paper_markdown(
    result: CrossPaperGenerationResult,
    pool: CrossPaperPool,
    *,
    paper_names: Mapping[str, str] | None = None,
) -> str:
    """Export CrossPaperGenerationResult and pool provenance to Markdown."""
    return "\n".join(
        _cross_paper_body_markdown(result, pool, paper_names=paper_names)
    ).strip() + "\n"


def export_cross_paper_pdf(
    result: CrossPaperGenerationResult,
    pool: CrossPaperPool,
    *,
    paper_names: Mapping[str, str] | None = None,
) -> bytes:
    """Export CrossPaperGenerationResult and pool provenance to PDF."""
    body = _cross_paper_body_html(result, pool, paper_names=paper_names)
    return _render_html_to_pdf(body, doc_title=f"Cross-paper synthesis — {result.question}")


def export_cross_paper_csv(
    result: CrossPaperGenerationResult,
    pool: CrossPaperPool,
    *,
    paper_names: Mapping[str, str] | None = None,
) -> bytes:
    """Export structured cross-paper positions, verification statuses, and citations to CSV."""
    names = _resolve_pool_paper_names(pool, paper_names)
    claim_views = prepare_cross_paper_claims(result, pool)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([
        "Question", "Aspect", "Paper", "Paper ID",
        "Verification Status", "Claim", "Citations",
    ])
    if not claim_views:
        writer.writerow(_csv_safe_row([
            result.question, "", "", "", "INSUFFICIENT_EVIDENCE", result.answer, "",
        ]))
    else:
        for view in claim_views:
            pid = view.paper_id or ""
            writer.writerow(_csv_safe_row([
                result.question,
                view.aspect or "",
                names.get(pid, pid),
                pid,
                view.status,
                view.claim or "",
                _format_citation_summary(view.evidence),
            ]))
    return buf.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------------------
# 5. Consensus & Potential Disagreement Synthesis (Markdown + PDF + CSV)
# ---------------------------------------------------------------------------


def _synthesis_body_markdown(
    result: SynthesisResult,
    *,
    heading_level: int = 1,
) -> list[str]:
    h1 = "#" * heading_level
    h2 = "#" * min(heading_level + 1, 6)
    h3 = "#" * min(heading_level + 2, 6)
    names = _resolve_pool_paper_names(result.pool)
    selected_labels = ", ".join(f"{names[p.paper_id]} ({p.paper_id})" for p in result.pool.papers)

    lines = [
        f"{h1} Consensus & Disagreement Synthesis",
        "",
        f"- **Topic**: {result.pool.question}",
        f"- **Selected papers ({len(result.pool.papers)})**: {selected_labels}",
        f"- **Generated by**: {_format_provider_model(result.provider, result.model)}",
        "",
    ]

    if not result.findings:
        lines.extend(["_The retained evidence did not support a cross-paper finding for this topic._", ""])
    for finding in result.findings:
        label = _SYNTHESIS_LABELS[finding.classification]
        lines.append(f"{h2} {label} · {finding.aspect}")
        lines.append("")
        lines.append(finding.summary)
        if finding.context_note:
            lines.extend(["", f"- **Context**: {finding.context_note}"])
        lines.extend(["", f"{h3} Paper Positions and Verification", ""])
        for position, view in zip(finding.positions, prepare_synthesis_claims(finding, result), strict=True):
            paper_label = f"{position.source_filename or position.paper_id} (`{position.paper_id}`)"
            lines.append(f"- **{paper_label}** · Status: `{view.status}`")
            if view.claim is not None:
                lines.extend(["", view.claim, ""])
            else:
                lines.extend(["", "_Insufficient evidence._", ""])
            lines.extend(_render_evidence_items_markdown(view.evidence))

    lines.extend(_render_retrieval_results_markdown(
        result.pool.evidence,
        heading=f"{h2} All Retained Source Passages",
    ))
    return lines


def _synthesis_body_html(
    result: SynthesisResult,
    *,
    top_tag: str = "h1",
) -> str:
    sub_tag = "h2" if top_tag == "h1" else "h3"
    names = _resolve_pool_paper_names(result.pool)
    selected_labels = ", ".join(f"{names[p.paper_id]} ({p.paper_id})" for p in result.pool.papers)
    meta = (
        f"<strong>Topic:</strong> {_soft_break_html(result.pool.question)}<br>"
        f"<strong>Selected papers ({len(result.pool.papers)}):</strong> {_soft_break_html(selected_labels)}<br>"
        f"<strong>Generated by:</strong> {html.escape(_format_provider_model(result.provider, result.model))}"
    )
    parts = [
        f"<{top_tag}>Consensus &amp; disagreement synthesis</{top_tag}>",
        f'<div class="meta">{meta}</div>',
    ]
    if not result.findings:
        parts.append('<p class="muted">The retained evidence did not support a cross-paper finding for this topic.</p>')
    for finding in result.findings:
        label = _SYNTHESIS_LABELS[finding.classification]
        context_html = (
            f'<p class="muted">Context: {_soft_break_html(finding.context_note)}</p>'
            if finding.context_note
            else ""
        )
        pos_blocks: list[str] = []
        for position, view in zip(finding.positions, prepare_synthesis_claims(finding, result), strict=True):
            paper_label = f"{position.source_filename or position.paper_id} ({position.paper_id})"
            claim_html = (
                _paragraphs_html(view.claim)
                if view.claim is not None
                else '<p class="muted">Insufficient evidence.</p>'
            )
            pos_blocks.append(
                f'<div style="margin-top: 6pt; padding-top: 5pt; border-top: 0.5pt solid #E2E8F0;">'
                f'<strong>{_soft_break_html(paper_label)}</strong> '
                f'{_status_badge_html(view.status)}'
                f'{claim_html}'
                f'{_render_evidence_items_html(view.evidence)}'
                f'</div>'
            )
        parts.append(
            f'<div class="card">'
            f'<{sub_tag}>{_status_badge_html(finding.classification.value)} '
            f'{_soft_break_html(f"{label} · {finding.aspect}")}</{sub_tag}>'
            f'{_paragraphs_html(finding.summary)}'
            f'{context_html}'
            f'{"".join(pos_blocks)}'
            f'</div>'
        )
    parts.append(
        _render_retrieval_results_html(
            result.pool.evidence,
            heading=f"<{sub_tag}>All retained source passages</{sub_tag}>",
        )
    )
    return "\n".join(parts)


def export_synthesis_markdown(result: SynthesisResult) -> str:
    """Export a Consensus & Disagreement SynthesisResult to Markdown."""
    return "\n".join(_synthesis_body_markdown(result)).strip() + "\n"


def export_synthesis_pdf(result: SynthesisResult) -> bytes:
    """Export a Consensus & Disagreement SynthesisResult to PDF."""
    return _render_html_to_pdf(
        _synthesis_body_html(result),
        doc_title=f"Consensus synthesis — {result.pool.question}",
    )


def export_synthesis_csv(result: SynthesisResult) -> bytes:
    """Export structured Consensus & Disagreement findings and paper positions to CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([
        "Topic", "Aspect", "Classification", "Summary", "Context Note",
        "Paper", "Paper ID", "Verification Status", "Claim", "Citations",
    ])
    for finding in result.findings:
        label = _SYNTHESIS_LABELS[finding.classification]
        for position, view in zip(finding.positions, prepare_synthesis_claims(finding, result), strict=True):
            writer.writerow(_csv_safe_row([
                result.pool.question,
                finding.aspect,
                label,
                finding.summary,
                finding.context_note or "",
                position.source_filename or position.paper_id,
                position.paper_id,
                view.status,
                view.claim or "",
                _format_citation_summary(view.evidence),
            ]))
    return buf.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------------------
# 6. Complete Workspace / Session Research Report (Markdown + PDF)
# ---------------------------------------------------------------------------


def export_session_report_markdown(bundle: SessionExportBundle) -> str:
    """Compile all available generated outputs in the V1 workspace into Markdown."""
    if not bundle.has_generated_outputs():
        raise ValueError("No generated outputs available to export.")

    paper_names = dict(bundle.paper_names or {})
    inv = paper_inventory(list(bundle.pages), list(bundle.chunks))
    for pid, (name, _, _) in inv.items():
        paper_names.setdefault(pid, name)

    lines = ["# ScholarLens Session Research Report", ""]
    if inv:
        lines.extend(["## Indexed Papers", ""])
        for pid, (name, page_count, chunk_count) in inv.items():
            lines.append(f"- **{name}** (`{pid}`) — {page_count} pages, {chunk_count} indexed passages")
        lines.append("")

    for analysis in bundle.paper_analyses:
        lines.extend(_paper_analysis_body_markdown(
            analysis,
            source_filename=paper_names.get(analysis.paper_id),
            heading_level=2,
        ))
        lines.append("")

    if bundle.comparison_matrix is not None:
        lines.extend(_comparison_matrix_body_markdown(bundle.comparison_matrix, heading_level=2))
        lines.append("")

    if bundle.qa_result is not None:
        lines.extend(_qa_answer_body_markdown(bundle.qa_result, heading_level=2))
        lines.append("")
    elif bundle.qa_evidence:
        lines.extend(["## Retrieved Evidence", ""])
        if bundle.qa_question:
            lines.extend([f"- **Query**: {bundle.qa_question}", ""])
        lines.extend(_render_retrieval_results_markdown(bundle.qa_evidence, heading="### Passages"))
        lines.append("")

    if bundle.cross_paper_result is not None and bundle.cross_paper_pool is not None:
        lines.extend(_cross_paper_body_markdown(
            bundle.cross_paper_result,
            bundle.cross_paper_pool,
            paper_names=paper_names,
            heading_level=2,
        ))
        lines.append("")
    elif bundle.cross_paper_pool is not None:
        lines.extend(["## Cross-Paper Retained Evidence Pool", ""])
        lines.extend([f"- **Question**: {bundle.cross_paper_pool.question}", ""])
        lines.extend(_render_retrieval_results_markdown(
            bundle.cross_paper_pool.evidence,
            heading="### Passages",
        ))
        lines.append("")

    if bundle.synthesis_result is not None:
        lines.extend(_synthesis_body_markdown(bundle.synthesis_result, heading_level=2))
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def export_session_report_pdf(bundle: SessionExportBundle) -> bytes:
    """Compile all available generated outputs in the V1 workspace into a PDF report."""
    if not bundle.has_generated_outputs():
        raise ValueError("No generated outputs available to export.")

    paper_names = dict(bundle.paper_names or {})
    inv = paper_inventory(list(bundle.pages), list(bundle.chunks))
    for pid, (name, _, _) in inv.items():
        paper_names.setdefault(pid, name)

    parts = ["<h1>ScholarLens session research report</h1>"]
    if inv:
        items = "".join(
            f"<li><strong>{_soft_break_html(name)}</strong> "
            f"({html.escape(pid)}) — {page_count} pages, {chunk_count} indexed passages</li>"
            for pid, (name, page_count, chunk_count) in inv.items()
        )
        parts.append(f"<h2>Indexed papers</h2><ul>{items}</ul>")

    for analysis in bundle.paper_analyses:
        parts.append(_paper_analysis_body_html(
            analysis,
            source_filename=paper_names.get(analysis.paper_id),
            top_tag="h2",
        ))

    if bundle.comparison_matrix is not None:
        parts.append(_comparison_matrix_body_html(
            bundle.comparison_matrix,
            top_tag="h2",
            include_evidence_details=True,
        ))

    if bundle.qa_result is not None:
        parts.append(_qa_answer_body_html(bundle.qa_result, top_tag="h2"))
    elif bundle.qa_evidence:
        q_html = f'<div class="meta"><strong>Query:</strong> {_soft_break_html(bundle.qa_question)}</div>' if bundle.qa_question else ""
        parts.append(q_html + _render_retrieval_results_html(bundle.qa_evidence, heading="<h2>Retrieved evidence</h2>"))

    if bundle.cross_paper_result is not None and bundle.cross_paper_pool is not None:
        parts.append(_cross_paper_body_html(
            bundle.cross_paper_result,
            bundle.cross_paper_pool,
            paper_names=paper_names,
            top_tag="h2",
        ))
    elif bundle.cross_paper_pool is not None:
        parts.append(
            f'<div class="meta"><strong>Cross-paper question:</strong> '
            f'{_soft_break_html(bundle.cross_paper_pool.question)}</div>'
            + _render_retrieval_results_html(
                bundle.cross_paper_pool.evidence,
                heading="<h2>Cross-paper retained evidence</h2>",
            )
        )

    if bundle.synthesis_result is not None:
        parts.append(_synthesis_body_html(bundle.synthesis_result, top_tag="h2"))

    use_landscape = bundle.comparison_matrix is not None
    return _render_html_to_pdf(
        "\n".join(parts),
        doc_title="Session research report",
        landscape=use_landscape,
    )
