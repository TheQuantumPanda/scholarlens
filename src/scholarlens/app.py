from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import streamlit as st

from scholarlens.analysis import AnalysisConfig, EXTRACTION_GROUPS, analyze_paper
from scholarlens.chunking import DEFAULT_CHUNK_WORDS, DEFAULT_OVERLAP_WORDS, chunk_pages
from scholarlens.comparison import (
    ComparisonAnalysisRun,
    ComparisonMatrix,
    PaperAnalysisCacheKey,
    analyze_selected_papers,
    build_comparison_matrix,
    make_analysis_cache_key,
)
from scholarlens.cross_paper import (
    CrossPaperConfig,
    CrossPaperGenerationResult,
    generate_cross_paper_answer,
    retrieve_cross_paper_evidence,
)
from scholarlens.evidence_view import (
    ClaimEvidenceView,
    prepare_analysis_claim,
    prepare_cross_paper_claims,
    prepare_synthesis_claims,
)
from scholarlens.embeddings import (
    DEFAULT_EMBEDDING_BACKEND,
    EmbeddingConfig,
    Qwen3VLEmbedder,
    SentenceTransformerEmbedder,
)
from scholarlens.export import (
    SessionExportBundle,
    export_comparison_matrix_csv,
    export_comparison_matrix_pdf,
    export_comparison_matrix_xlsx,
    export_cross_paper_csv,
    export_cross_paper_markdown,
    export_cross_paper_pdf,
    export_evidence_csv,
    export_evidence_markdown,
    export_indexed_passages_csv,
    export_paper_analysis_markdown,
    export_paper_analysis_pdf,
    export_qa_answer_markdown,
    export_qa_answer_pdf,
    export_session_report_markdown,
    export_session_report_pdf,
    export_synthesis_csv,
    export_synthesis_markdown,
    export_synthesis_pdf,
    safe_filename,
)
from scholarlens.generation import (
    DEFAULT_LLM_PROVIDER,
    GenerationError,
    GenerationResult,
    GroqConfig,
    LLMConfig,
    configured_provider,
    generate_answer,
    generate_multimodal_answer,
    get_llm_config,
)
from scholarlens.models import PageText, PageVisual, PaperAnalysis, RetrievalResult, TextChunk
from scholarlens.pdf import (
    default_paper_id,
    extract_pdf_pages,
    render_pdf_page_image,
    render_pdf_pages,
    visual_render_settings,
    vqa_render_settings,
)
from scholarlens.retrieval import MultimodalRetriever, SemanticRetriever
from scholarlens.synthesis import Classification, SynthesisResult, synthesize
import scholarlens.styles as styles
from scholarlens.ui import (
    SECTIONS,
    normalize_markdown_for_display,
    paper_inventory,
    render_empty_state,
    render_landing_hero,
    render_overview_metrics,
    render_paper_card,
    render_sidebar_brand,
    render_workflow_hint,
    render_workspace_summary,
)


def _paper_id_for_upload(filename: str, index: int) -> str:
    return f"{default_paper_id(filename)}-{index}"


@st.cache_resource(show_spinner=False)
def _load_embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder()


@st.cache_resource(show_spinner=False)
def _load_qwen_embedder(config: EmbeddingConfig) -> Qwen3VLEmbedder:
    return Qwen3VLEmbedder(config)


def _initialize_state() -> None:
    st.session_state.setdefault("workspace_uploads", [])
    st.session_state.setdefault("upload_generation", 0)
    st.session_state.setdefault("processing_failures", set())
    st.session_state.setdefault("pages", [])
    st.session_state.setdefault("chunks", [])
    st.session_state.setdefault("page_visuals", [])
    st.session_state.setdefault("visual_signature", None)
    st.session_state.setdefault("vqa_page_cache", {})
    st.session_state.setdefault("retriever", None)
    st.session_state.setdefault("qwen_retriever", None)
    st.session_state.setdefault("qwen_index_signature", None)
    st.session_state.setdefault("active_embedding_backend", None)
    st.session_state.setdefault("retrieval_results", [])
    st.session_state.setdefault("retrieval_question", None)
    st.session_state.setdefault("generation_result", None)
    st.session_state.setdefault("analysis_result", None)
    st.session_state.setdefault("analysis_result_key", None)
    st.session_state.setdefault("comparison_analysis_cache", {})
    st.session_state.setdefault("comparison_cache_context", None)
    st.session_state.setdefault("comparison_analysis_run", None)
    st.session_state.setdefault("comparison_matrix", None)
    st.session_state.setdefault("comparison_matrix_paper_ids", None)
    st.session_state.setdefault("index_signature", None)
    st.session_state.setdefault("cross_paper_pool", None)
    st.session_state.setdefault("cross_paper_result", None)
    st.session_state.setdefault("cross_paper_context", None)
    st.session_state.setdefault("synthesis_context", None)
    st.session_state.setdefault("synthesis_result", None)
    st.session_state.setdefault("should_index", False)
    st.session_state.setdefault("index_invalidated", False)


def _go_to(section: str) -> None:
    st.session_state["workspace-section"] = section


def _clear_workspace() -> None:
    _store_index([], [], None, None)
    st.session_state.workspace_uploads = []
    st.session_state.processing_failures = set()
    st.session_state.upload_generation += 1
    st.session_state.should_index = False
    st.session_state.index_invalidated = False



def _store_index(
    pages: list[PageText],
    chunks: list[TextChunk],
    retriever: SemanticRetriever | None,
    index_signature: tuple[Any, ...] | None,
) -> None:
    st.session_state.pages = pages
    st.session_state.chunks = chunks
    st.session_state.page_visuals = []
    st.session_state.visual_signature = None
    st.session_state.vqa_page_cache = {}
    st.session_state.retriever = retriever
    st.session_state.qwen_retriever = None
    st.session_state.qwen_index_signature = None
    st.session_state.retrieval_results = []
    st.session_state.retrieval_question = None
    st.session_state.generation_result = None
    st.session_state.analysis_result = None
    st.session_state.analysis_result_key = None
    st.session_state.comparison_analysis_cache = {}
    st.session_state.comparison_cache_context = None
    st.session_state.comparison_analysis_run = None
    st.session_state.comparison_matrix = None
    st.session_state.comparison_matrix_paper_ids = None
    st.session_state.pop("analysis-paper", None)
    st.session_state.pop("comparison-paper-selection", None)
    st.session_state.cross_paper_pool = None
    st.session_state.cross_paper_result = None
    st.session_state.cross_paper_context = None
    st.session_state.synthesis_context = None
    st.session_state.synthesis_result = None
    st.session_state.pop("cross-paper-selection", None)
    st.session_state.index_signature = index_signature


def _index_signature(
    uploaded_files: list[Any],
    max_words: int,
    overlap_words: int,
) -> tuple[Any, ...]:
    uploaded_documents = tuple(
        (uploaded_file.name, sha256(uploaded_file.getvalue()).hexdigest())
        for uploaded_file in uploaded_files
    )
    return (uploaded_documents, max_words, overlap_words)


def _render_export_popover(
    label: str,
    options: list[tuple[str, Callable[[], bytes | str], str, str, str, bool]],
    *,
    key: str,
    disabled: bool = False,
    help_text: str | None = None,
) -> None:
    """Render a compact export menu popover with deferred download buttons."""
    with st.popover(
        label,
        icon=":material/download:",
        key=key,
        disabled=disabled,
        help=help_text,
    ):
        for btn_label, data_fn, file_name, mime, dl_key, item_disabled in options:
            st.download_button(
                btn_label,
                data=(b"" if item_disabled else data_fn),
                file_name=file_name,
                mime=mime,
                key=dl_key,
                on_click="ignore",
                icon=":material/download:",
                disabled=item_disabled,
                width="stretch",
            )


def _session_export_bundle(pages: list[PageText], chunks: list[TextChunk]) -> SessionExportBundle:
    """Build a read-only snapshot of all currently available V1 session outputs."""
    inv = paper_inventory(pages, chunks)
    paper_names = {pid: name for pid, (name, _, _) in inv.items()}
    cache = st.session_state.comparison_analysis_cache or {}
    by_paper: dict[str, PaperAnalysis] = {}
    for analysis in cache.values():
        by_paper.setdefault(analysis.paper_id, analysis)
    current_analysis = st.session_state.analysis_result
    if current_analysis is not None:
        by_paper.setdefault(current_analysis.paper_id, current_analysis)
    ordered_analyses = [
        by_paper[pid] for pid in paper_names if pid in by_paper
    ] + [
        analysis for pid, analysis in by_paper.items() if pid not in paper_names
    ]
    return SessionExportBundle(
        pages=pages,
        chunks=chunks,
        paper_analyses=ordered_analyses,
        comparison_matrix=st.session_state.comparison_matrix,
        qa_result=st.session_state.generation_result,
        qa_question=st.session_state.retrieval_question,
        qa_evidence=st.session_state.retrieval_results or (),
        cross_paper_result=st.session_state.cross_paper_result,
        cross_paper_pool=st.session_state.cross_paper_pool,
        synthesis_result=st.session_state.synthesis_result,
        paper_names=paper_names,
    )


def _render_retrieval_results(
    results: list[RetrievalResult],
    *,
    key_prefix: str = "retrieved",
    export_key_prefix: str | None = None,
    question: str | None = None,
) -> None:
    if export_key_prefix and results:
        col_head, col_exp = st.columns([4, 1], vertical_alignment="center")
        with col_head:
            st.subheader("Retrieved evidence")
        with col_exp:
            stem = safe_filename(f"scholarlens-evidence-{export_key_prefix}", "csv").rsplit(".", 1)[0]
            _render_export_popover(
                "Export evidence",
                [
                    (
                        "Download CSV",
                        lambda r=tuple(results): export_evidence_csv(r),
                        f"{stem}.csv",
                        "text/csv",
                        f"{export_key_prefix}-export-csv",
                        False,
                    ),
                    (
                        "Download Markdown",
                        lambda r=tuple(results), q=question: export_evidence_markdown(r, question=q),
                        f"{stem}.md",
                        "text/markdown",
                        f"{export_key_prefix}-export-md",
                        False,
                    ),
                ],
                key=f"{export_key_prefix}-export-popover",
                help_text="Download retrieved passages and citation metadata",
            )
    else:
        st.subheader("Retrieved evidence")
    has_visuals = any(result.content_type == "page_image" for result in results)
    text_number = 0
    visual_number = 0
    for result in results:
        with st.container(border=True):
            if result.content_type == "page_image":
                visual_number += 1
                st.markdown(f"**[V{visual_number}] · Rank {result.rank} · Visual page**")
                st.badge("Visual · Page image", color="blue")
                st.text(f"Filename: {result.source_filename}")
                st.text(f"Paper: {result.paper_id}")
                st.text(f"Page: {result.page_number}")
                st.text(f"Visual ID: {result.chunk_id}")
                st.text(f"Cosine distance: {result.distance:.6f} (lower is closer)")
                if result.image_bytes is not None:
                    st.image(
                        result.image_bytes,
                        caption=f"[V{visual_number}] {result.source_filename} · Page {result.page_number}",
                    )
                else:
                    st.caption(result.text)
            else:
                text_number += 1
                st.markdown(f"**[E{text_number}] · Rank {result.rank}**")
                if has_visuals:
                    st.badge("Text passage", color="gray")
                st.text(f"Filename: {result.source_filename}")
                st.text(f"Paper: {result.paper_id}")
                st.text(f"Page: {result.page_number}")
                st.text(f"Chunk ID: {result.chunk_id}")
                st.text(f"Cosine distance: {result.distance:.6f} (lower is closer)")
                st.text_area(
                    "Retrieved text",
                    result.text,
                    height=180,
                    disabled=True,
                    key=f"{key_prefix}-{text_number}-{result.paper_id}-{result.chunk_id}",
                )


def _render_claim_evidence(
    view: ClaimEvidenceView, *, insufficient_message: str = "Insufficient evidence",
) -> None:
    """Show claim status and exact cited passages without interpreting paper text."""
    status_labels = {
        "SUPPORTED": ("Supported", "green"),
        "UNSUPPORTED": ("Withheld · unsupported", "orange"),
        "INVALID_REFERENCE": ("Missing reference", "orange"),
        "UNVERIFIED": ("Unverified", "orange"),
        "INSUFFICIENT_EVIDENCE": ("Insufficient evidence", "gray"),
    }
    label, color = status_labels.get(view.status, (view.status, "gray"))
    st.badge(label, color=color)
    st.text(f"Status: {view.status}")
    if view.status == "UNSUPPORTED":
        st.warning("Withheld: the verifier did not find support for this claim.")
    elif view.status == "INVALID_REFERENCE":
        st.warning("Withheld: a cited passage is missing or belongs to another paper.")
    elif view.status == "UNVERIFIED":
        st.warning("Withheld: this claim has no verifier decision.")
    elif view.status == "INSUFFICIENT_EVIDENCE":
        st.info(insufficient_message)
    if view.claim is not None:
        st.text(view.claim)
    if not view.evidence:
        st.caption("No cited evidence.")
        return
    with st.expander("View evidence"):
        for item in view.evidence:
            with st.container(border=True):
                st.text(f"Evidence ID: {item.evidence_id}")
                st.text(f"Claim status: {view.status}")
                result = item.result
                if result is None:
                    st.error("Cited evidence is missing or does not belong to this paper.")
                    continue
                st.text(f"Filename: {result.source_filename}")
                st.text(f"Paper: {result.paper_id}")
                st.text(f"Page: {result.page_number}")
                st.text(f"Chunk ID: {result.chunk_id}")
                section = getattr(result, "section", None)
                if section:
                    st.text(f"Section: {section}")
                st.text(result.text)



def _render_cross_paper_qa(
    retriever: SemanticRetriever,
    chunks: list[TextChunk],
    config: LLMConfig,
    index_signature: tuple[Any, ...],
) -> None:
    st.subheader("Ask across your papers")
    st.caption("Select papers and ask a focused research question. Claims and source passages stay together.")
    papers = {chunk.paper_id: chunk.source_filename for chunk in chunks}
    selected_ids = st.multiselect(
        "Select 2–5 papers for cross-paper Q&A",
        options=list(papers),
        format_func=lambda paper_id: f"{papers[paper_id]} ({paper_id})",
        max_selections=5,
        key="cross-paper-selection",
    )
    question = st.text_input("Research question", key="cross-paper-question",
                             placeholder="How do the selected papers evaluate their methods?")
    st.caption(
        f"Provider/model: {config.provider} · {config.model}. Up to three candidate "
        "passages per selected paper; the final evidence pool is bounded. "
        "Retrieval distance is not confidence, and retained passages may be insufficient."
    )
    try:
        budget = CrossPaperConfig.from_env()
    except ValueError:
        st.session_state.cross_paper_pool = None
        st.session_state.cross_paper_result = None
        st.error("Cross-paper evidence and prompt budgets must be positive integers.")
        return
    context = (index_signature, tuple(selected_ids), question, config.provider, config.model, budget)
    if st.session_state.cross_paper_context != context:
        st.session_state.cross_paper_pool = None
        st.session_state.cross_paper_result = None
        st.session_state.cross_paper_context = context
    valid_selection = (
        2 <= len(selected_ids) <= 5
        and len(set(selected_ids)) == len(selected_ids)
        and all(paper_id in papers for paper_id in selected_ids)
    )
    if not valid_selection:
        st.caption("Choose two to five distinct indexed papers.")
    if st.button(
        "Ask across selected papers", key="ask-cross-paper", type="primary",
        disabled=not valid_selection or not question.strip(),
    ):
        st.session_state.cross_paper_pool = None
        st.session_state.cross_paper_result = None
        # Validate again on submission; widget limits are only UI guardrails.
        if not valid_selection:
            st.error("Choose two to five distinct indexed papers.")
            return
        try:
            with st.status("Reviewing evidence and verifying paper positions…", expanded=True) as progress:
                pool = retrieve_cross_paper_evidence(
                    question, selected_ids, retriever, model=config.model, budget=budget,
                )
                st.session_state.cross_paper_pool = pool
                progress.update(label="Generating and verifying the synthesis…")
                st.session_state.cross_paper_result = generate_cross_paper_answer(
                    pool, config, budget=budget,
                    on_rate_limit=lambda delay: st.toast(
                        f"Groq rate limit reached. Retrying in {delay:.0f} s…", icon="⏳",
                    ),
                )
                progress.update(label="Synthesis ready", state="complete", expanded=False)
        except GenerationError as exc:
            st.error(str(exc))
        except ValueError:
            st.error("Invalid cross-paper question or paper selection.")

    generated = st.session_state.cross_paper_result
    pool = st.session_state.cross_paper_pool
    if generated is not None:
        if pool is not None:
            col_sub, col_exp = st.columns([4, 1], vertical_alignment="center")
            with col_sub:
                st.subheader("Evidence-backed synthesis")
            with col_exp:
                stem = safe_filename(f"scholarlens-cross-paper-{generated.question}", "pdf").rsplit(".", 1)[0]
                _render_export_popover(
                    "Export synthesis",
                    [
                        (
                            "Download PDF",
                            lambda g=generated, p=pool, pn=dict(papers): export_cross_paper_pdf(
                                g, p, paper_names=pn,
                            ),
                            f"{stem}.pdf",
                            "application/pdf",
                            "cross-paper-export-pdf",
                            False,
                        ),
                        (
                            "Download Markdown",
                            lambda g=generated, p=pool, pn=dict(papers): export_cross_paper_markdown(
                                g, p, paper_names=pn,
                            ),
                            f"{stem}.md",
                            "text/markdown",
                            "cross-paper-export-md",
                            False,
                        ),
                        (
                            "Download positions (CSV)",
                            lambda g=generated, p=pool, pn=dict(papers): export_cross_paper_csv(
                                g, p, paper_names=pn,
                            ),
                            f"{stem}-positions.csv",
                            "text/csv",
                            "cross-paper-export-csv",
                            False,
                        ),
                    ],
                    key="cross-paper-export-popover",
                    help_text="Download cross-paper synthesis and verified positions",
                )
        else:
            st.subheader("Evidence-backed synthesis")
        st.text(f"Cross-paper answer for: {generated.question}")
        st.caption(
            f"Generated by: {generated.provider or 'No provider call'} · "
            f"{generated.model or 'No model call (insufficient comparison evidence)'}"
        )
        with st.container(border=True):
            st.markdown(normalize_markdown_for_display(generated.answer))
        if isinstance(generated, CrossPaperGenerationResult) and pool is not None:
            claim_views = prepare_cross_paper_claims(
                generated, pool,
            )
            if claim_views:
                st.markdown("#### Paper positions and verification")
                st.caption("Open each position to inspect its exact cited passages.")
                for view in claim_views:
                    with st.container(border=True):
                        st.text(f"{view.aspect} · Paper {view.paper_id}")
                        _render_claim_evidence(view)
    if pool is not None:
        for paper in pool.papers:
            name = f"{papers[paper.paper_id]} ({paper.paper_id})"
            count = sum(r.paper_id == paper.paper_id for r in pool.evidence)
            if paper.retrieval_failed:
                st.warning(f"Retrieval failed for {name}; other selected papers were processed.")
            elif not paper.results:
                st.info(f"No candidate evidence was retrieved from {name}.")
            elif paper.filtered_candidate_count == len(paper.results):
                st.info(f"All retrieved candidates for {name} were excluded as obvious captions or reference material.")
            elif not count:
                st.info(f"No evidence from {name} was retained within the evidence budget.")
            st.text(
                f"{name}: {len(paper.results)} candidates, "
                f"{paper.filtered_candidate_count} junk passages filtered, {count} retained"
            )
        st.caption(
            "E# IDs apply only to this cross-paper answer. Missing evidence does not "
            "establish that a paper never discusses the topic. Check citations below."
        )
        with st.expander("All retained source passages"):
            _render_retrieval_results(
                list(pool.evidence),
                key_prefix="cross-paper-evidence",
                export_key_prefix="cross-paper-evidence" if pool.evidence else None,
                question=pool.question,
            )



def _field_display_name(field_name: str) -> str:
    """Convert snake_case field name to readable display name."""
    return field_name.replace("_", " ").capitalize()


def _analysis_error_message(reason: str) -> str:
    """Show a useful failure category without surfacing provider or document internals."""
    lower = reason.lower()
    if ("invalid" in lower or "unknown evidence id" in lower
            or "belongs to another paper" in lower):
        return "The provider response failed evidence validation. No analysis was saved."
    if lower.startswith("retrieval:"):
        return "Could not retrieve paper evidence. Check the index and retry."
    if "rate limit" in lower:
        return "The provider is rate limited. Retry after the limit resets."
    return "Could not analyze this paper. Check the provider connection and retry."


def _render_consensus_disagreement(
    retriever: SemanticRetriever,
    chunks: list[TextChunk],
    config: LLMConfig,
    index_signature: tuple[Any, ...],
) -> None:
    st.subheader("Consensus & potential disagreement")
    papers = {chunk.paper_id: chunk.source_filename for chunk in chunks}
    selected = st.multiselect(
        "Select 2–5 papers for synthesis", list(papers),
        format_func=lambda paper_id: f"{papers[paper_id]} ({paper_id})",
        max_selections=5, key="synthesis-paper-selection",
    )
    topic = st.text_input("Topic or finding to compare", key="synthesis-topic")
    st.caption("Findings describe the retained evidence, not the full literature. Different study contexts may limit comparability.")
    try:
        budget = CrossPaperConfig.from_env()
    except ValueError:
        st.error("Cross-paper evidence and prompt budgets must be positive integers.")
        return
    context = (index_signature, tuple(selected), topic, config.provider, config.model, budget)
    if st.session_state.synthesis_context != context:
        st.session_state.synthesis_result = None
        st.session_state.synthesis_context = context
    valid = 2 <= len(selected) <= 5 and len(set(selected)) == len(selected) and all(p in papers for p in selected)
    if st.button("Analyze consensus & disagreement", key="analyze-synthesis", type="primary",
                 disabled=not valid or not topic.strip()):
        st.session_state.synthesis_result = None
        try:
            with st.status("Comparing retained evidence…", expanded=True) as progress:
                pool = retrieve_cross_paper_evidence(topic, selected, retriever,
                                                     model=config.model, budget=budget)
                progress.update(label="Classifying and verifying findings…")
                st.session_state.synthesis_result = synthesize(
                    pool, config, budget=budget,
                    on_rate_limit=lambda delay: st.toast(
                        f"Groq rate limit reached. Retrying in {delay:.0f} s…", icon="⏳",
                    ),
                )
                progress.update(label="Findings ready", state="complete", expanded=False)
        except GenerationError as exc:
            st.error(str(exc))
    result: SynthesisResult | None = st.session_state.synthesis_result
    if result is None:
        return
    labels = {
        Classification.CONSENSUS: "Consensus",
        Classification.POTENTIAL_DISAGREEMENT: "Potential disagreement",
        Classification.INSUFFICIENT_EVIDENCE: "Insufficient evidence",
    }
    col_cap, col_exp = st.columns([4, 1], vertical_alignment="center")
    with col_cap:
        st.caption(f"Generated by: {result.provider or 'No provider call'} · {result.model or 'No model call'}")
    with col_exp:
        stem = safe_filename(f"scholarlens-consensus-{result.pool.question}", "pdf").rsplit(".", 1)[0]
        _render_export_popover(
            "Export synthesis",
            [
                (
                    "Download PDF",
                    lambda r=result: export_synthesis_pdf(r),
                    f"{stem}.pdf",
                    "application/pdf",
                    "synthesis-export-pdf",
                    False,
                ),
                (
                    "Download Markdown",
                    lambda r=result: export_synthesis_markdown(r),
                    f"{stem}.md",
                    "text/markdown",
                    "synthesis-export-md",
                    False,
                ),
                (
                    "Download findings (CSV)",
                    lambda r=result: export_synthesis_csv(r),
                    f"{stem}.csv",
                    "text/csv",
                    "synthesis-export-csv",
                    False,
                ),
            ],
            key="synthesis-export-popover",
            help_text="Download consensus and disagreement synthesis with citations",
        )
    if not result.findings:
        st.info("The retained evidence did not support a cross-paper finding for this topic.")
    for finding in result.findings:
        with st.container(border=True):
            color = {
                Classification.CONSENSUS: "green",
                Classification.POTENTIAL_DISAGREEMENT: "orange",
                Classification.INSUFFICIENT_EVIDENCE: "gray",
            }[finding.classification]
            st.badge(labels[finding.classification], color=color)
            st.text(f"{labels[finding.classification]} · {finding.aspect}")
            st.text(finding.summary)
            if finding.context_note:
                st.caption(f"Context: {finding.context_note}")
            st.markdown("**Paper positions and verification**")
            for position, view in zip(finding.positions, prepare_synthesis_claims(finding, result), strict=True):
                st.text(f"{position.source_filename or position.paper_id} ({position.paper_id})")
                _render_claim_evidence(view)




def _analysis_cache_context(index_signature: tuple[Any, ...], config: LLMConfig) -> tuple[Any, ...]:
    return (index_signature, config.provider, config.model, AnalysisConfig.from_env())


def _analysis_key(
    paper_id: str,
    index_signature: tuple[Any, ...],
    config: LLMConfig,
    analysis_config: AnalysisConfig,
) -> PaperAnalysisCacheKey:
    return make_analysis_cache_key(paper_id, index_signature, config, analysis_config)


def _render_paper_analysis(
    retriever: SemanticRetriever,
    chunks: list[TextChunk],
    config: LLMConfig,
    index_signature: tuple[Any, ...],
) -> None:
    st.subheader("Paper analysis")
    papers = {chunk.paper_id: chunk.source_filename for chunk in chunks}
    selected_paper = st.selectbox(
        "Paper to analyze",
        list(papers),
        format_func=lambda paper_id: f"{papers[paper_id]} ({paper_id})",
        key="analysis-paper",
    )
    if selected_paper not in papers:
        st.session_state.analysis_result = None
        st.session_state.analysis_result_key = None
        st.error("Select an indexed paper.")
        return
    st.text(papers[selected_paper])
    st.caption(f"Paper ID: {selected_paper} · 11 structured fields")
    analysis_config = AnalysisConfig.from_env()
    cache_key = _analysis_key(selected_paper, index_signature, config, analysis_config)
    analysis = st.session_state.analysis_result
    if analysis is not None and (
        analysis.paper_id != selected_paper
        or st.session_state.analysis_result_key != cache_key
    ):
        st.session_state.analysis_result = None
        st.session_state.analysis_result_key = None

    st.caption("Review each extracted value, verification state, and source passage.")
    if st.button("Analyze selected paper", key="analyze-paper", type="primary"):
        st.session_state.analysis_result = None
        st.session_state.analysis_result_key = None
        try:
            with st.status("Analyzing the selected paper…", expanded=True) as progress:
                result = analyze_paper(
                    selected_paper,
                    retriever,
                    config=config,
                    analysis_config=analysis_config,
                )
                progress.update(label="Analysis ready", state="complete", expanded=False)
            st.session_state.analysis_result = result
            st.session_state.analysis_result_key = cache_key
            st.session_state.comparison_analysis_cache[cache_key] = result
        except Exception as exc:
            st.error(_analysis_error_message(str(exc)))

    analysis = st.session_state.analysis_result
    if analysis is None:
        return
    analysis_filename = papers[analysis.paper_id]
    col_meta, col_exp = st.columns([4, 1], vertical_alignment="center")
    with col_meta:
        st.text(f"Analysis for: {analysis_filename} ({analysis.paper_id})")
    with col_exp:
        stem = safe_filename(
            f"scholarlens-paper-analysis-{Path(analysis_filename).stem or analysis.paper_id}",
            "pdf",
        ).rsplit(".", 1)[0]
        _render_export_popover(
            "Export analysis",
            [
                (
                    "Download PDF",
                    lambda a=analysis, fn=analysis_filename: export_paper_analysis_pdf(
                        a, source_filename=fn,
                    ),
                    f"{stem}.pdf",
                    "application/pdf",
                    "analysis-export-pdf",
                    False,
                ),
                (
                    "Download Markdown",
                    lambda a=analysis, fn=analysis_filename: export_paper_analysis_markdown(
                        a, source_filename=fn,
                    ),
                    f"{stem}.md",
                    "text/markdown",
                    "analysis-export-md",
                    False,
                ),
            ],
            key="analysis-export-popover",
            help_text="Download this 11-field paper analysis with evidence citations",
        )
    if analysis.timing is not None:
        group_detail = ""
        if analysis.timing.group_timings:
            parts = [
                f"{gt.group_name}: {gt.generation_seconds:.1f}s"
                for gt in analysis.timing.group_timings
            ]
            group_detail = f"  ·  Group generation: {', '.join(parts)}"
        generation_calls = sum(gt.generation_calls for gt in analysis.timing.group_timings)
        st.caption(
            f"Generated by: {analysis.provider or 'No provider call'} · "
            f"{analysis.model or 'No model call (no evidence)'}  ·  "
            f"Retrieval/evidence: {analysis.timing.retrieval_seconds:.1f}s · "
            f"Generation: {analysis.timing.generation_seconds:.1f}s · "
            f"Total: {analysis.timing.total_seconds:.1f}s · "
            f"{generation_calls} generation call{'s' if generation_calls != 1 else ''}"
            f"{group_detail}"
        )
    else:
        st.caption(
            f"Generated by: {analysis.provider or 'No provider call'} · "
            f"{analysis.model or 'No model call (no evidence)'}"
        )
    st.caption("Evidence IDs are shared across fields within each group, not across groups.")

    for group in EXTRACTION_GROUPS:
        st.markdown(f"#### {group.display_name}")
        for definition in group.fields:
            if definition.name in ("limitations", "future_work"):
                continue
            field = getattr(analysis, definition.name)
            with st.container(border=True):
                st.markdown(f"**{_field_display_name(definition.name)}**")
                _render_claim_evidence(
                    prepare_analysis_claim(field),
                    insufficient_message="The retrieved passages do not establish this field.",
                )
    st.markdown("#### Limitations and future work")
    for field_name in ("limitations", "future_work"):
        with st.container(border=True):
            st.markdown(f"**{_field_display_name(field_name)}**")
            _render_claim_evidence(
                prepare_analysis_claim(getattr(analysis, field_name)),
                insufficient_message="The retrieved passages do not establish this field.",
            )

def _render_matrix_table(matrix: ComparisonMatrix) -> None:
    rows: list[dict[str, str]] = []
    for field_name in matrix.fields:
        row: dict[str, str] = {"Field": _field_display_name(field_name)}
        for paper in matrix.papers:
            cell = matrix.get_cell(paper.paper_id, field_name)
            value = " ".join((cell.value or "").split()).replace("$", r"\$")
            row[f"{paper.source_filename} ({paper.paper_id})"] = (
                value if cell.status.name == "SUPPORTED" else "Insufficient evidence"
            )
        rows.append(row)
    st.table(rows, hide_index=True)


@st.dialog("Comparative synthesis matrix", width="large")
def _render_enlarged_matrix_dialog(matrix: ComparisonMatrix) -> None:
    col_d1, col_d2 = st.columns([4, 1], vertical_alignment="center")
    with col_d1:
        st.caption(
            "Enlarged side-by-side comparison across all selected papers with full sentence wrapping."
        )
    with col_d2:
        if st.button("Close full screen", key="close-enlarged-matrix", icon=":material/close:", width="stretch"):
            st.rerun()
    _render_matrix_table(matrix)


def _render_comparison_matrix(
    retriever: SemanticRetriever,
    chunks: list[TextChunk],
    config: LLMConfig,
    index_signature: tuple[Any, ...],
) -> None:
    st.subheader("Comparison matrix")
    st.caption("Compare structured findings side by side, then inspect complete values and passages by field.")
    paper_names: dict[str, str] = {}
    for chunk in chunks:
        paper_names.setdefault(chunk.paper_id, chunk.source_filename)
    paper_ids = list(paper_names)
    if len(paper_ids) < 2:
        st.info("Index at least two papers to compare their structured analyses.")
        return

    selected_ids = st.multiselect(
        "Select 2–5 papers for comparison",
        options=paper_ids,
        format_func=lambda paper_id: f"{paper_names[paper_id]} ({paper_id})",
        max_selections=5,
        key="comparison-paper-selection",
    )
    if len(selected_ids) > 5:
        st.warning("Select no more than five papers.")
    valid_selection = 2 <= len(selected_ids) <= 5
    if not valid_selection and len(selected_ids) < 2:
        st.caption("Choose at least two indexed papers.")

    analysis_config = AnalysisConfig.from_env()
    cache_keys = {
        paper_id: _analysis_key(paper_id, index_signature, config, analysis_config)
        for paper_id in selected_ids
    }
    run: ComparisonAnalysisRun | None = st.session_state.comparison_analysis_run
    run_matches_selection = run is not None and run.selected_paper_ids == tuple(selected_ids)

    with st.container(horizontal=True):
        analyze_clicked = st.button(
            "Analyze selected papers",
            key="analyze-comparison-papers",
            type="primary",
            disabled=not valid_selection,
        )
        build_clicked = st.button(
            "Build / show comparison matrix",
            key="build-comparison-matrix",
            disabled=not valid_selection,
        )

    if analyze_clicked:
        with st.status("Analyzing selected papers…", expanded=True) as progress:
            result = analyze_selected_papers(
                selected_ids,
                st.session_state.comparison_analysis_cache,
                cache_keys,
                lambda paper_id: analyze_paper(
                    paper_id,
                    retriever,
                    config=config,
                    analysis_config=analysis_config,
                ),
                on_progress=lambda index, count, paper_id: progress.update(
                    label=f"Paper {index} of {count}: {paper_names[paper_id]}"
                ),
            )
            st.session_state.comparison_analysis_run = result
            st.session_state.comparison_matrix = None
            st.session_state.comparison_matrix_paper_ids = None
            progress.update(label="Paper analyses complete", state="complete", expanded=False)
        run = result
        run_matches_selection = True

    if run_matches_selection and run is not None:
        if run.reused_paper_ids:
            st.success("Reused completed analyses: " + ", ".join(
                f"{paper_names[paper_id]} ({paper_id})" for paper_id in run.reused_paper_ids
            ))
        if run.analyzed_paper_ids:
            st.success("Analyzed in this run: " + ", ".join(
                f"{paper_names[paper_id]} ({paper_id})" for paper_id in run.analyzed_paper_ids
            ))
        for failure in run.failures:
            st.error(
                f"Analysis failed for {paper_names[failure.paper_id]} "
                f"({failure.paper_id}): {_analysis_error_message(failure.reason)}"
            )
        if len(run.analyses) < 2:
            st.info("At least two selected papers must analyze successfully before building a matrix.")

    if build_clicked and run_matches_selection and run is not None and len(run.analyses) >= 2:
        st.session_state.comparison_matrix = build_comparison_matrix(
            run.analyses,
            paper_names,
        )
        st.session_state.comparison_matrix_paper_ids = run.selected_paper_ids
    elif build_clicked:
        st.info("Analyze the currently selected papers successfully before building the matrix.")

    matrix: ComparisonMatrix | None = st.session_state.comparison_matrix
    if matrix is None or st.session_state.comparison_matrix_paper_ids != tuple(selected_ids):
        return

    col_cap, col_actions = st.columns([3, 2], vertical_alignment="center")
    with col_cap:
        st.caption(
            "Descriptive comparison of extracted claims. Sentences wrap within each field; "
            "inspect each cell’s original passages below before relying on its value."
        )
    with col_actions:
        with st.container(horizontal=True, horizontal_alignment="right"):
            stem = safe_filename(
                f"scholarlens-comparison-matrix-{len(matrix.papers)}-papers",
                "xlsx",
            ).rsplit(".", 1)[0]
            _render_export_popover(
                "Export matrix",
                [
                    (
                        "Download XLSX",
                        lambda m=matrix: export_comparison_matrix_xlsx(m),
                        f"{stem}.xlsx",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        "comparison-export-xlsx",
                        False,
                    ),
                    (
                        "Download CSV",
                        lambda m=matrix: export_comparison_matrix_csv(m),
                        f"{stem}.csv",
                        "text/csv",
                        "comparison-export-csv",
                        False,
                    ),
                    (
                        "Download PDF",
                        lambda m=matrix: export_comparison_matrix_pdf(m),
                        f"{stem}.pdf",
                        "application/pdf",
                        "comparison-export-pdf",
                        False,
                    ),
                ],
                key="comparison-export-popover",
                help_text="Download comparison matrix and evidence citations",
            )
            if st.button(
                "Enlarge table",
                icon=":material/fullscreen:",
                key="enlarge-comparison-matrix",
                help="Open the comparison matrix in full screen / enlarged modal view",
            ):
                _render_enlarged_matrix_dialog(matrix)

    _render_matrix_table(matrix)
    field_name = st.selectbox(
        "Inspect a comparison field", matrix.fields,
        format_func=_field_display_name, key="comparison-field",
    )
    for paper in matrix.papers:
        cell = matrix.get_cell(paper.paper_id, field_name)
        with st.container(border=True):
            st.text(f"{paper.source_filename} ({paper.paper_id})")
            _render_claim_evidence(prepare_analysis_claim(cell))





def _qwen_index_signature(
    index_signature: tuple[Any, ...] | None,
    qwen_config: EmbeddingConfig,
    dpi: int,
    max_dim: int,
) -> tuple[Any, ...]:
    return (index_signature, qwen_config, dpi, max_dim)


def _build_qwen_index(
    uploaded_files: list[Any],
    chunks: list[TextChunk],
    index_signature: tuple[Any, ...] | None,
    qwen_config: EmbeddingConfig,
) -> MultimodalRetriever | None:
    """Build or update the separate experimental Qwen index non-destructively."""
    dpi, max_dim = visual_render_settings()
    visual_sig = (index_signature, dpi, max_dim)
    if st.session_state.visual_signature == visual_sig and st.session_state.page_visuals:
        visuals: list[PageVisual] = st.session_state.page_visuals
    else:
        visuals = []
        with st.status("Rendering PDF pages for visual indexing…", expanded=True) as progress:
            for index, uploaded_file in enumerate(uploaded_files, start=1):
                paper_id = _paper_id_for_upload(uploaded_file.name, index)
                if paper_id in st.session_state.get("processing_failures", set()):
                    continue
                progress.update(label=f"Rendering {uploaded_file.name}…")
                try:
                    visuals.extend(
                        render_pdf_pages(
                            uploaded_file.getvalue(),
                            source_filename=uploaded_file.name,
                            paper_id=paper_id,
                            dpi=dpi,
                            max_dimension=max_dim,
                        )
                    )
                except Exception:
                    st.warning(f"Could not render visual pages for {uploaded_file.name}.")
            progress.update(label=f"Rendered {len(visuals)} visual pages", state="complete", expanded=False)
        st.session_state.page_visuals = visuals
        st.session_state.visual_signature = visual_sig

    if not chunks and not visuals:
        st.warning("No text passages or rendered pages are available for Qwen indexing.")
        return None

    with st.status("Loading Qwen3-VL-Embedding-2B and indexing multimodal evidence…", expanded=True) as progress:
        try:
            embedder = _load_qwen_embedder(qwen_config)
            retriever = MultimodalRetriever(embedder)
            progress.update(
                label=f"Embedding {len(chunks)} text chunks and {len(visuals)} page images…",
            )
            added_text, added_visual = retriever.index_multimodal(chunks, visuals)
        except Exception as exc:
            progress.update(label="Qwen multimodal indexing failed", state="error")
            st.error(f"Could not build the experimental Qwen index: {exc}")
            return None
        progress.update(
            label=f"Qwen multimodal index ready ({added_text} text, {added_visual} visual)",
            state="complete",
            expanded=False,
        )
    st.session_state.qwen_retriever = retriever
    st.session_state.qwen_index_signature = _qwen_index_signature(
        index_signature, qwen_config, dpi, max_dim,
    )
    return retriever


def _resolve_vqa_page_image(result: RetrievalResult) -> bytes | None:
    """Render a higher-res page image for Groq VQA without regenerating embeddings."""
    dpi, max_dim = vqa_render_settings()
    cache = st.session_state.setdefault("vqa_page_cache", {})
    cache_key = (result.paper_id, result.page_number, dpi, max_dim)
    if cache_key in cache:
        return cache[cache_key]

    for index, uploaded_file in enumerate(st.session_state.get("workspace_uploads", []), start=1):
        if _paper_id_for_upload(uploaded_file.name, index) == result.paper_id:
            try:
                png_bytes = render_pdf_page_image(
                    uploaded_file.getvalue(),
                    result.page_number,
                    dpi=dpi,
                    max_dimension=max_dim,
                )
            except Exception:
                return result.image_bytes
            cache[cache_key] = png_bytes
            return png_bytes
    return result.image_bytes


def _generate_text_or_multimodal_answer(
    query_text: str,
    results: list[RetrievalResult],
    config: LLMConfig,
    *,
    enable_vision: bool,
) -> GenerationResult | None:
    """Run Groq VQA when opted in with visual evidence; otherwise keep text-only grounding."""
    text_results = [r for r in results if r.content_type == "text"]
    visual_results = [r for r in results if r.content_type == "page_image"]
    if enable_vision and isinstance(config, GroqConfig) and visual_results:
        return generate_multimodal_answer(
            query_text,
            text_results,
            visual_results,
            config=config,
            visual_image_resolver=_resolve_vqa_page_image,
            on_rate_limit=lambda delay: st.toast(
                f"Groq rate limit reached. Retrying in {delay:.0f} s…",
                icon="⏳",
            ),
        )
    if not text_results and visual_results:
        return None
    return generate_answer(
        query_text,
        text_results,
        config=config,
        on_rate_limit=lambda delay: st.toast(
            f"Groq rate limit reached. Retrying in {delay:.0f} s…",
            icon="⏳",
        ),
    )


def _render_single_retrieval(
    retriever: SemanticRetriever | MultimodalRetriever,
    chunks: list[TextChunk],
    config: LLMConfig,
) -> None:
    is_multimodal = isinstance(retriever, MultimodalRetriever)
    total_items = retriever.counts()["total"] if is_multimodal else len(chunks)
    max_k = max(1, min(5, total_items))
    st.caption(
        "Ask questions across your research papers with verified evidence citations."
        if not is_multimodal
        else "Experimental multimodal retrieval (Qwen3-VL-2B): retrieves both text passages ([E#]) and rendered PDF page images ([V#])."
    )
    enable_groq_vqa = False
    if is_multimodal:
        if isinstance(config, GroqConfig):
            enable_groq_vqa = st.checkbox(
                "Enable Groq visual Q&A (sends up to 2 retrieved PDF page images to Groq)",
                value=False,
                key="enable-groq-vqa",
                help="Opt-in: transmits up to 2 retrieved page images to Groq's external API.",
            )
            if enable_groq_vqa:
                st.caption(
                    "Privacy & verification notice: Selected PDF page images will be sent to Groq's external API. "
                    "Visually derived claims ([V#]) are not independently verified by V1's text-only verifier."
                )
            else:
                st.caption(
                    "Visual Q&A is off: only text passages are sent to Groq. Toggle above to enable vision interpretation."
                )
        else:
            st.caption(
                "Local Ollama mode: PDF page images stay local and are never transmitted externally. "
                "Switch LLM provider to Groq in the sidebar to opt into visual Q&A."
            )

    with st.form("semantic-query", border=False):
        query_text = st.text_input(
            "Query",
            placeholder="Ask a question across your research papers…",
            key="single-query",
        )
        col_k, col_b1, col_b2 = st.columns([2, 1, 1], vertical_alignment="bottom")
        with col_k:
            top_k = st.number_input(
                "Top-K results",
                min_value=1,
                max_value=max_k,
                value=max_k,
            )
        with col_b1:
            ask_submitted = st.form_submit_button(
                "Ask question", type="primary", icon=":material/send:", width="stretch",
            )
        with col_b2:
            query_submitted = st.form_submit_button(
                "Retrieve evidence", icon=":material/search:", width="stretch",
            )

    if ask_submitted:
        st.session_state.retrieval_results = []
        st.session_state.retrieval_question = None
        st.session_state.generation_result = None
        if not query_text.strip():
            st.warning("Enter a query before asking.")
        else:
            try:
                results = retriever.query(query_text, top_k=int(top_k))
                st.session_state.retrieval_results = results
                st.session_state.retrieval_question = query_text
            except Exception:
                st.error("Could not retrieve evidence. Check the index and try again.")
            else:
                try:
                    with st.spinner("Generating answer from retrieved evidence…"):
                        st.session_state.generation_result = _generate_text_or_multimodal_answer(
                            query_text, results, config, enable_vision=enable_groq_vqa,
                        )
                except GenerationError as exc:
                    st.error(str(exc))
    elif query_submitted:
        st.session_state.retrieval_results = []
        st.session_state.retrieval_question = None
        st.session_state.generation_result = None
        if not query_text.strip():
            st.warning("Enter a query before retrieving evidence.")
        else:
            try:
                st.session_state.retrieval_results = retriever.query(
                    query_text, top_k=int(top_k),
                )
                st.session_state.retrieval_question = query_text
            except Exception:
                st.error("Could not retrieve evidence. Check the index and try again.")

    if st.session_state.retrieval_question is None:
        return

    results = st.session_state.retrieval_results
    visual_results = [r for r in results if r.content_type == "page_image"]
    text_results = [r for r in results if r.content_type == "text"]

    # Answer comes first before retrieved evidence
    st.subheader("Answer from retrieved evidence")
    st.caption(
        f"Provider/model: {config.provider} · {config.model}. Grounded in retrieved passages below. "
        "Check each citation against its source."
    )
    if visual_results and not (enable_groq_vqa and isinstance(config, GroqConfig)):
        if not text_results:
            st.info(
                "Visual retrieval succeeded (matching PDF page images are displayed below), "
                "but visual question answering is not active (requires Groq provider with Visual Q&A enabled)."
            )
        else:
            st.info(
                "Visual retrieval is supported (matching PDF page images are displayed below). "
                "The text-only generation path used retrieved text passages only; enable Groq Visual Q&A above to interpret images."
            )
    if st.button("Generate answer", key="generate-answer"):
        st.session_state.generation_result = None
        try:
            with st.spinner("Generating an answer from retrieved evidence…"):
                st.session_state.generation_result = _generate_text_or_multimodal_answer(
                    st.session_state.retrieval_question,
                    results,
                    config,
                    enable_vision=enable_groq_vqa,
                )
        except GenerationError as exc:
            st.error(str(exc))

    generated = st.session_state.generation_result
    if generated is not None:
        if getattr(generated, "vision_fallback_reason", None):
            st.warning(
                f"Visual Q&A fell back to text-only generation: {generated.vision_fallback_reason}"
            )
        if getattr(generated, "used_vision", False):
            st.warning(
                "Verification notice: Visually derived claims ([V#]) are generated from retrieved PDF page images "
                "and are not independently verified by V1's text-only verifier. Inspect the [V#] page images below."
            )
        col_ans, col_exp = st.columns([4, 1], vertical_alignment="center")
        with col_ans:
            st.text(f"Answer for: {generated.question}")
        with col_exp:
            stem = safe_filename(f"scholarlens-answer-{generated.question}", "pdf").rsplit(".", 1)[0]
            _render_export_popover(
                "Export answer",
                [
                    (
                        "Download PDF",
                        lambda g=generated: export_qa_answer_pdf(g),
                        f"{stem}.pdf",
                        "application/pdf",
                        "qa-export-pdf",
                        False,
                    ),
                    (
                        "Download Markdown",
                        lambda g=generated: export_qa_answer_markdown(g),
                        f"{stem}.md",
                        "text/markdown",
                        "qa-export-md",
                        False,
                    ),
                ],
                key="qa-export-popover",
                help_text="Download this answer with cited evidence passages",
            )
        st.caption(
            f"Generated by: {generated.provider or 'No provider call'} · "
            f"{generated.model or 'No model call (no evidence)'}"
        )
        with st.container(border=True):
            st.markdown(normalize_markdown_for_display(generated.answer))

    # Retrieved evidence comes below the answer
    st.divider()
    st.text(f"Retrieved for: {st.session_state.retrieval_question}")
    if results:
        _render_retrieval_results(
            results,
            export_key_prefix="single-retrieval",
            question=st.session_state.retrieval_question,
        )
    else:
        st.info("No evidence was retrieved for this question.")


def _render_indexed_chunks(chunks: list[TextChunk]) -> None:
    with st.expander("Inspect indexed passages"):
        for chunk in chunks:
            with st.expander(
                f"{chunk.chunk_id} · {chunk.source_filename} · page {chunk.page_number}"
            ):
                st.caption(f"Paper ID: {chunk.paper_id} · Chunk ID: {chunk.chunk_id}")
                st.text(chunk.text)


def _render_overview(
    pages: list[PageText], chunks: list[TextChunk], config: LLMConfig,
) -> None:
    col_t1, col_t2 = st.columns([3, 2], vertical_alignment="center")
    with col_t1:
        st.title("Research overview")
    with col_t2:
        bundle = _session_export_bundle(pages, chunks)
        has_generated = bundle.has_generated_outputs()
        has_chunks = bool(chunks)
        with st.container(horizontal=True, horizontal_alignment="right"):
            _render_export_popover(
                "Export",
                [
                    (
                        "Session report (PDF)",
                        lambda b=bundle: export_session_report_pdf(b),
                        "scholarlens-session-report.pdf",
                        "application/pdf",
                        "overview-export-session-pdf",
                        not has_generated,
                    ),
                    (
                        "Session report (Markdown)",
                        lambda b=bundle: export_session_report_markdown(b),
                        "scholarlens-session-report.md",
                        "text/markdown",
                        "overview-export-session-md",
                        not has_generated,
                    ),
                    (
                        "Indexed passages (CSV)",
                        lambda c=tuple(chunks): export_indexed_passages_csv(c),
                        "scholarlens-indexed-passages.csv",
                        "text/csv",
                        "overview-export-passages-csv",
                        not has_chunks,
                    ),
                ],
                key="overview-export-popover",
                disabled=not (has_generated or has_chunks),
                help_text="Download session research outputs or indexed passages",
            )
            st.button("Clear workspace", on_click=_clear_workspace, key="clear-workspace")

    with st.expander("Manage or add research papers", expanded=False):
        new_uploads = st.file_uploader(
            "Upload research PDFs", type="pdf", accept_multiple_files=True,
            key=f"workspace-uploader-manage-{st.session_state.upload_generation}",
            help="Select up to five papers. Two or more enable cross-paper views.",
        )
        if new_uploads and list(new_uploads) != st.session_state.workspace_uploads:
            st.session_state.workspace_uploads = list(new_uploads)
            st.session_state.should_index = True
            st.rerun()

    cache = st.session_state.comparison_analysis_cache
    completed = len({key.paper_id for key in cache})
    render_overview_metrics(
        pages, chunks, completed, config.provider, config.model,
        len(st.session_state.workspace_uploads),
    )
    st.markdown("#### Continue your research")
    shortcuts = (
        ("Paper analysis", "Extract 11 structured fields with source passages.",
         ":material/article:"),
        ("Comparison", "Compare 2–5 papers field by field.",
         ":material/table_chart:"),
        ("Ask papers", "Synthesize positions across selected papers.",
         ":material/search:"),
        ("Consensus & disagreement", "Examine agreement and potential differences.",
         ":material/compare_arrows:"),
    )
    for left, right in ((shortcuts[0], shortcuts[1]), (shortcuts[2], shortcuts[3])):
        for column, (section, description, icon) in zip(st.columns(2), (left, right)):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{icon} {section}**")
                    st.caption(description)
                    st.button(
                        f"Open {section}", key=f"open-{section}",
                        on_click=_go_to, args=(section,),
                    )
    st.markdown("#### Indexed papers")
    inv = paper_inventory(pages, chunks)
    failures = st.session_state.get("processing_failures", set())
    if st.session_state.workspace_uploads:
        for index, uploaded_file in enumerate(st.session_state.workspace_uploads, start=1):
            paper_id = _paper_id_for_upload(uploaded_file.name, index)
            if paper_id in failures:
                render_paper_card(
                    paper_id, uploaded_file.name, 0, 0,
                    "Extraction failed",
                )
            elif paper_id in inv:
                name, page_count, chunk_count = inv[paper_id]
                render_paper_card(
                    paper_id, name, page_count, chunk_count,
                    "Indexed" if chunk_count else "No extractable passages",
                )
            else:
                render_paper_card(
                    paper_id, uploaded_file.name, 0, 0,
                    "Indexed" if chunks else "No extractable passages",
                )
    else:
        for paper_id, (name, page_count, chunk_count) in inv.items():
            render_paper_card(
                paper_id, name, page_count, chunk_count,
                "Indexed" if chunk_count else "No extractable passages",
            )
    pages_without_text = [page for page in pages if not page.text.split()]
    if pages_without_text:
        with st.expander("Pages without extractable text"):
            for page in pages_without_text:
                st.text(
                    f"{page.source_filename} · {page.paper_id} · page {page.page_number}"
                )
    if pages and not chunks:
        st.warning("No extractable text was found in the uploaded PDFs.")
    if chunks:
        _render_indexed_chunks(chunks)




def main() -> None:
    st.set_page_config(
        page_title="ScholarLens · Research workspace",
        page_icon=":material/auto_stories:", layout="wide",
        initial_sidebar_state="expanded",
    )
    styles.apply()
    _initialize_state()

    try:
        default_provider = configured_provider()
    except GenerationError as exc:
        st.error(str(exc))
        default_provider = DEFAULT_LLM_PROVIDER

    with st.sidebar:
        render_sidebar_brand()
        st.caption("Evidence-grounded research synthesis")
        section = st.radio(
            "Research workspace", SECTIONS, key="workspace-section",
            label_visibility="collapsed",
        )
        st.caption(
            f"{len(paper_inventory(st.session_state.pages, st.session_state.chunks))} "
            "indexed papers"
        )
        with st.expander("Provider and indexing settings"):
            provider_names = ("groq", "ollama")
            selected_provider = st.selectbox(
                "LLM provider",
                provider_names,
                index=provider_names.index(default_provider),
                format_func=str.title,
                key="llm-provider",
            )
            config = get_llm_config(selected_provider)
            st.caption(f"Active model: {config.model}")
            backend_options = ("bge", "qwen")
            default_backend = DEFAULT_EMBEDDING_BACKEND
            try:
                default_backend = EmbeddingConfig.from_env().backend
            except ValueError:
                pass
            selected_backend = st.selectbox(
                "Embedding backend",
                backend_options,
                index=backend_options.index(default_backend),
                format_func=lambda b: (
                    "Default · BGE-small (text)"
                    if b == "bge"
                    else "Experimental · Qwen3-VL-2B (multimodal)"
                ),
                key="embedding-backend",
            )
            embedding_config = EmbeddingConfig.from_env(selected_backend)
            if selected_backend == "qwen":
                st.caption(
                    f"Qwen model: {embedding_config.model_name} · "
                    f"quant={embedding_config.quantization} · "
                    f"max_pixels={embedding_config.max_pixels}"
                )
                qwen_ret = st.session_state.get("qwen_retriever")
                if qwen_ret is not None:
                    counts = qwen_ret.counts()
                    st.caption(
                        f"Qwen index: {counts['text']} text, {counts['page_image']} visual pages"
                    )
            max_words = st.number_input(
                "Words per chunk",
                min_value=25, max_value=1000, value=DEFAULT_CHUNK_WORDS,
            )
            overlap_words = st.number_input(
                "Overlapping words",
                min_value=0, max_value=max_words - 1,
                value=min(DEFAULT_OVERLAP_WORDS, max_words - 1),
            )

    if st.session_state.active_embedding_backend not in (None, selected_backend):
        st.session_state.retrieval_results = []
        st.session_state.retrieval_question = None
        st.session_state.generation_result = None
    st.session_state.active_embedding_backend = selected_backend

    uploaded_files = st.session_state.workspace_uploads
    if not uploaded_files:
        if section == "Overview":
            render_landing_hero()
            col_l, col_m, col_r = st.columns([1, 4, 1])
            with col_m:
                selected_uploads = st.file_uploader(
                    "Upload research PDFs", type="pdf", accept_multiple_files=True,
                    key=f"workspace-uploader-{st.session_state.upload_generation}",
                    help="Select up to five papers. Two or more enable cross-paper views.",
                )
                st.info("Upload research PDFs to extract pages and index source passages.")
            if selected_uploads:
                uploaded_files = list(selected_uploads)
                st.session_state.workspace_uploads = uploaded_files
                st.session_state.should_index = True
            else:
                _store_index([], [], None, None)
                return
        else:
            _store_index([], [], None, None)
            render_empty_state(section)
            return

    if len(uploaded_files) > 5:
        st.warning("Select up to five PDFs for this workspace.")

    current_signature = _index_signature(
        uploaded_files, int(max_words), int(overlap_words),
    )
    should_index = st.session_state.pop("should_index", False)
    signature_invalidated = False
    if st.session_state.index_signature not in (None, current_signature):
        _store_index([], [], None, None)
        st.session_state.processing_failures = set()
        signature_invalidated = True

    # Automatically index directly when new papers are uploaded or index is requested
    if (should_index or not signature_invalidated) and st.session_state.index_signature != current_signature:
        all_pages: list[PageText] = []
        failures: set[str] = set()
        with st.status("Processing research papers…", expanded=True) as progress:
            for index, uploaded_file in enumerate(uploaded_files, start=1):
                paper_id = _paper_id_for_upload(uploaded_file.name, index)
                progress.update(label=f"Extracting {uploaded_file.name}…")
                try:
                    pages = extract_pdf_pages(
                        uploaded_file.getvalue(),
                        source_filename=uploaded_file.name,
                        paper_id=paper_id,
                    )
                except Exception:
                    failures.add(paper_id)
                    st.error(f"Could not extract text from {uploaded_file.name}. Check the PDF and retry.")
                    continue
                all_pages.extend(pages)
            progress.update(label="Chunking and indexing passages…")
            chunks = chunk_pages(
                all_pages, max_words=int(max_words), overlap_words=int(overlap_words),
            )
            if chunks:
                try:
                    retriever = SemanticRetriever(_load_embedder())
                    retriever.index(chunks)
                except Exception:
                    _store_index(all_pages, chunks, None, current_signature)
                    st.error("Could not build the semantic index. Check the embedding model and retry.")
                    progress.update(label="Indexing failed", state="error")
                else:
                    _store_index(all_pages, chunks, retriever, current_signature)
                    progress.update(label="Research workspace ready", state="complete", expanded=False)
                    st.success(f"Indexed {len(chunks)} source passages.")
            else:
                _store_index(all_pages, chunks, None, current_signature)
                progress.update(label="No extractable passages", state="error")
        st.session_state.processing_failures = failures

    pages = st.session_state.pages
    chunks = st.session_state.chunks
    retriever = st.session_state.retriever
    index_signature = st.session_state.index_signature

    dpi, max_dim = visual_render_settings()
    expected_qwen_sig = _qwen_index_signature(index_signature, embedding_config, dpi, max_dim)
    qwen_ready = (
        selected_backend == "qwen"
        and st.session_state.qwen_retriever is not None
        and st.session_state.qwen_index_signature == expected_qwen_sig
    )

    context = _analysis_cache_context(st.session_state.index_signature, config)
    if st.session_state.comparison_cache_context != context:
        st.session_state.comparison_analysis_cache = {}
        st.session_state.comparison_analysis_run = None
        st.session_state.comparison_matrix = None
        st.session_state.comparison_matrix_paper_ids = None
        st.session_state.comparison_cache_context = context

    if selected_backend == "qwen" and not qwen_ready and uploaded_files:
        with st.container(border=True):
            st.markdown("**Experimental multimodal index (Qwen3-VL-Embedding-2B)**")
            st.caption(
                "Build a separate Qwen multimodal index (text chunks + rendered PDF page images) "
                "for your uploaded papers. Your existing BGE text index remains intact."
            )
            if st.button(
                "Build experimental Qwen multimodal index",
                key="build-qwen-index",
                type="primary",
                icon=":material/image_search:",
            ):
                built = _build_qwen_index(uploaded_files, chunks, index_signature, embedding_config)
                qwen_ready = built is not None

    if section == "Overview":
        _render_overview(pages, chunks, config)
        return

    active_retriever = st.session_state.qwen_retriever if selected_backend == "qwen" else retriever

    if selected_backend == "bge" and not pages and not chunks:
        render_empty_state(section)
        return

    if selected_backend == "qwen" and not qwen_ready:
        st.info(
            "Click **Build experimental Qwen multimodal index** above to index your uploaded "
            "papers with Qwen3-VL-Embedding-2B, or switch back to **Default · BGE-small (text)**."
        )
        return

    if active_retriever is None:
        st.error("The index is unavailable. Return to Overview and upload the PDFs again.")
        return

    if section == "Paper analysis":
        _render_paper_analysis(active_retriever, chunks, config, index_signature)
    elif section == "Comparison":
        _render_comparison_matrix(active_retriever, chunks, config, index_signature)
    elif section == "Ask papers":
        st.title("Ask papers")
        _render_single_retrieval(active_retriever, chunks, config)
        with st.expander("Ask across selected papers (structured multi-paper synthesis)", expanded=False):
            _render_cross_paper_qa(active_retriever, chunks, config, index_signature)
    elif section == "Consensus & disagreement":
        st.title("Consensus & potential disagreement")
        _render_consensus_disagreement(active_retriever, chunks, config, index_signature)






if __name__ == "__main__":
    main()
