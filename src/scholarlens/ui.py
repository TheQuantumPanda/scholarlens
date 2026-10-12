"""Presentation pieces and UI helpers for ScholarLens."""

from __future__ import annotations

from collections import Counter

import streamlit as st

from scholarlens.models import PageText, TextChunk


SECTIONS = (
    "Overview",
    "Paper analysis",
    "Comparison",
    "Ask papers",
    "Consensus & disagreement",
)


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
