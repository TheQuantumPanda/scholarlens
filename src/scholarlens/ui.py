"""Presentation pieces and UI helpers for ScholarLens."""

from __future__ import annotations

from collections import Counter
import re

import streamlit as st

from scholarlens.models import PageText, TextChunk


SECTIONS = (
    "Overview",
    "Paper analysis",
    "Comparison",
    "Ask papers",
    "Consensus & disagreement",
)

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_CURRENCY_DOLLAR_RE = re.compile(r"(?<!\\)\$(?=\s*\d)")
_BR_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SEP_CELL_RE = re.compile(r"^:?-{1,}:?$")


def _split_pipe_cells(line: str) -> list[str]:
    """Split a Markdown pipe-table row while preserving escaped pipes (\\|)."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith(r"\|"):
        stripped = stripped[:-1]
    cells: list[str] = []
    current: list[str] = []
    i = 0
    while i < len(stripped):
        ch = stripped[i]
        if ch == "\\" and i + 1 < len(stripped) and stripped[i + 1] == "|":
            current.append(r"\|")
            i += 2
            continue
        if ch == "|":
            cells.append("".join(current).strip())
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    cells.append("".join(current).strip())
    return cells


def _is_pipe_separator(line: str) -> list[str] | None:
    """Return normalized separator tokens if line is a valid table separator."""
    if "|" not in line:
        return None
    cells = _split_pipe_cells(line)
    if len(cells) < 2 or not all(cell and _SEP_CELL_RE.match(cell) for cell in cells):
        return None
    normalized: list[str] = []
    for cell in cells:
        left = ":" if cell.startswith(":") else ""
        right = ":" if cell.endswith(":") else ""
        normalized.append(f"{left}---{right}")
    return normalized


def _clean_table_cell(cell: str) -> str:
    cleaned = _BR_TAG_RE.sub("; ", cell)
    return " ".join(cleaned.split())


def _format_pipe_row(cells: list[str], col_count: int) -> str:
    padded = [_clean_table_cell(c) for c in cells[:col_count]]
    if len(padded) < col_count:
        padded.extend("" for _ in range(col_count - len(padded)))
    elif len(cells) > col_count:
        extra = " ".join(_clean_table_cell(c) for c in cells[col_count:] if _clean_table_cell(c))
        if extra:
            padded[-1] = f"{padded[-1]} {extra}".strip()
    return "| " + " | ".join(padded) + " |"


def normalize_markdown_tables(text: str) -> str:
    """Normalize valid GFM pipe tables outside code fences and preserve malformed prose."""
    if not text or "|" not in text:
        return text
    lines = text.splitlines()
    out: list[str] = []
    in_fence = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            out.append(line)
            i += 1
            continue
        if in_fence:
            out.append(line)
            i += 1
            continue

        if (
            "|" in line
            and i + 1 < len(lines)
            and (sep := _is_pipe_separator(lines[i + 1])) is not None
        ):
            header_cells = _split_pipe_cells(line)
            if len(header_cells) >= 2 and abs(len(header_cells) - len(sep)) <= 2:
                col_count = len(header_cells)
                sep_cells = (sep + ["---"] * col_count)[:col_count]
                if out and out[-1].strip():
                    out.append("")
                out.append(_format_pipe_row(header_cells, col_count))
                out.append("| " + " | ".join(sep_cells) + " |")
                i += 2
                while i < len(lines) and lines[i].strip() and "|" in lines[i] and not _FENCE_RE.match(lines[i]):
                    row_cells = _split_pipe_cells(lines[i])
                    out.append(_format_pipe_row(row_cells, col_count))
                    i += 1
                if i < len(lines) and lines[i].strip():
                    out.append("")
                continue

        out.append(line)
        i += 1

    result = "\n".join(out)
    return result + ("\n" if text.endswith("\n") else "")


def escape_currency_dollars(text: str) -> str:
    """Escape currency $ before digits outside code fences/spans so KaTeX ignores prices."""
    if not text or "$" not in text:
        return text
    lines = text.splitlines()
    out: list[str] = []
    in_fence = False
    for line in lines:
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        # Preserve inline backtick code spans untouched.
        parts = re.split(r"(`[^`]*`)", line)
        escaped_parts = [
            part if (part.startswith("`") and part.endswith("`")) else _CURRENCY_DOLLAR_RE.sub(r"\\$", part)
            for part in parts
        ]
        out.append("".join(escaped_parts))
    result = "\n".join(out)
    return result + ("\n" if text.endswith("\n") else "")


def normalize_markdown_for_display(text: str) -> str:
    """Prepare generated Markdown (and tables) for clean Streamlit rendering."""
    return escape_currency_dollars(normalize_markdown_tables(text))


def paper_inventory(pages: list[PageText], chunks: list[TextChunk]) -> dict[str, tuple[str, int, int]]:
    """Count indexed page and chunk records without inferring missing documents."""
    names: dict[str, str] = {}
    for record in (*pages, *chunks):
        names.setdefault(record.paper_id, record.source_filename)
    page_counts = Counter(page.paper_id for page in pages)
    chunk_counts = Counter(chunk.paper_id for chunk in chunks)
    return {
        paper_id: (name, page_counts[paper_id], chunk_counts[paper_id])
        for paper_id, name in names.items()
    }


def render_sidebar_brand() -> None:
    """Render the ScholarLens logo/mark and product name at the top of the sidebar."""
    st.html("""
    <div class="sl-brand">
      <div class="sl-brand-icon" aria-hidden="true">🔭</div>
      <div class="sl-brand-text">
        <span class="sl-brand-name">ScholarLens</span>
        <span class="sl-brand-sub">Research intelligence</span>
      </div>
    </div>
    """)


def render_landing_hero() -> None:
    """Render the centered project title and workflow guide for the initial landing state."""
    st.html("""
    <div style="text-align: center; margin-top: 2rem; margin-bottom: 2rem;">
      <div style="display: inline-flex; align-items: center; justify-content: center; width: 64px; height: 64px; background: rgba(91, 155, 213, 0.12); border: 1px solid rgba(91, 155, 213, 0.25); border-radius: 18px; font-size: 32px; margin-bottom: 1.25rem;">🔭</div>
      <h1 style="font-size: 2.5rem; font-weight: 700; color: #E4EBF2; margin: 0 0 0.5rem 0; letter-spacing: -0.035em;">ScholarLens</h1>
      <p style="font-size: 1.05rem; color: #9EB0C2; max-width: 520px; margin: 0 auto 1.5rem auto; line-height: 1.5;">Evidence-grounded multi-paper research synthesis</p>
      <div class="sl-workflow-strip" style="justify-content: center; margin-bottom: 1.5rem;">
        <span class="sl-workflow-step">Upload</span>
        <span class="sl-workflow-arrow">→</span>
        <span class="sl-workflow-step">Index</span>
        <span class="sl-workflow-arrow">→</span>
        <span class="sl-workflow-step">Analyze</span>
        <span class="sl-workflow-arrow">→</span>
        <span class="sl-workflow-step">Compare</span>
      </div>
    </div>
    """)


def render_paper_card(
    paper_id: str, filename: str, pages: int, chunks: int, status: str,
) -> None:
    """Render an individual paper card with filename, page count, and status."""
    with st.container(border=True):
        st.markdown(":material/description: **Research paper**")
        st.text(filename)
        st.caption(f"{paper_id} · {pages} pages · {chunks} passages")
        color = "blue" if status == "Indexed" else (
            "orange" if status in ("Extraction failed", "Index unavailable") else "gray"
        )
        st.badge(status, color=color)


def render_workspace_summary(
    pages: list[PageText], chunks: list[TextChunk], provider: str, model: str,
    *, selected_count: int, ready: bool, has_errors: bool,
) -> None:
    """Render the workspace KPI summary metrics strip."""
    with st.container(horizontal=True):
        st.metric("Papers loaded", selected_count, border=True)
        st.metric("Pages extracted", len(pages), border=True)
        st.metric("Evidence passages indexed", len(chunks), border=True)
    readiness = (
        "Ready with paper errors" if ready and has_errors else
        "Ready for research" if ready else
        "Index unavailable" if chunks else "No searchable passages"
    )
    st.caption(f"{provider.title()} · {model} · {readiness}")


def render_empty_state(section: str) -> None:
    """Render the prompt when papers have not yet been indexed."""
    with st.container(border=True):
        st.subheader("Start with your research papers")
        st.write("Upload and index PDFs in Overview to use " + section.lower() + ".")


def render_overview_metrics(
    pages: list[PageText], chunks: list[TextChunk], completed_analyses: int,
    provider: str, model: str, selected_count: int,
) -> None:
    """Render the overview dashboard KPI metric strip."""
    with st.container(horizontal=True):
        st.metric("Papers loaded", selected_count, border=True)
        st.metric("Evidence passages indexed", len(chunks), border=True)
        st.metric("Analyses completed", completed_analyses, border=True)
    st.caption(f"Current provider / model: {provider.title()} · {model}")


def render_workflow_hint() -> None:
    """Render a subtle horizontal workflow indicator for the workspace empty state."""
    st.html("""
    <div class="sl-workflow-strip">
      <span class="sl-workflow-step">Upload</span>
      <span class="sl-workflow-arrow">→</span>
      <span class="sl-workflow-step">Index</span>
      <span class="sl-workflow-arrow">→</span>
      <span class="sl-workflow-step">Analyze</span>
      <span class="sl-workflow-arrow">→</span>
      <span class="sl-workflow-step">Compare</span>
    </div>
    """)
