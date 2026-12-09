# Architecture Guide

ScholarLens is an evidence-grounded, multi-paper research analysis and synthesis system. It processes scientific PDFs locally, indexes page-bounded text chunks (and optionally rendered PDF page images) in transient in-memory ChromaDB collections, and orchestrates single-query Q&A, structured analysis, comparative synthesis, cross-paper Q&A, claim verification, and multi-format exports using configurable LLM providers (Groq or local Ollama).

---

## System Overview

```mermaid
flowchart TD
    subgraph Ingestion["Local Ingestion & Rendering (pdf.py, chunking.py)"]
        PDF["PDF Uploads (1–5)"] --> PyMuPDF["PyMuPDF Text Extraction"]
        PyMuPDF --> Chunker["Page-Bounded Chunking (250w / 30w overlap)"]
        PDF -. "Experimental multimodal" .-> Render["PDF Page Rendering (PNG)"]
    end

    subgraph Indexing["Vector Indexing (embeddings.py, retrieval.py)"]
        Chunker --> BGE["BGE-small (384-d)"]
        BGE --> ChromaText[("SemanticRetriever (ChromaDB)")]
        Chunker -.-> Qwen["Qwen3-VL-Embedding-2B (2048-d)"]
        Render -.-> Qwen
        Qwen -.-> ChromaMM[("MultimodalRetriever (Separate ChromaDB)")]
    end

    subgraph State["Streamlit Session State (app.py)"]
        ChromaText --- Session["st.session_state (Non-Destructive Indexes & Caches)"]
        ChromaMM -.- Session
    end

    subgraph Workflows["Research Workflows"]
        direction TB
        W1["Structured Paper Analysis (analysis.py)"]
        W2["Comparative Matrix (comparison.py)"]
        W3["Cross-Paper Q&A (cross_paper.py)"]
        W4["Consensus & Disagreement (synthesis.py)"]
        W5["Single-Query Q&A / VQA (generation.py)"]
    end

    Session --> Workflows

    subgraph LLM["Inference & Verification Boundary"]
        Router{"LLM Provider Router (generation.py)"}
        Groq["Groq Cloud API (Text + Opt-In VQA)"]
        Ollama["Local Ollama (Text-Only)"]
        Router --> Groq
        Router --> Ollama
        W1 & W3 & W4 & W5 --> Router
        W3 & W4 --> Verifier["Claim Verification (verification.py)"]
        Verifier --> Router
    end

    subgraph UI["Inspection, UI & Export"]
        W1 & W2 & W5 & Verifier --> AppUI["Streamlit Workspace (ui.py, styles.py)"]
        AppUI --> EvidenceView["Evidence Viewer (evidence_view.py)"]
        AppUI --> Export["LLM-Free Exports (export.py)<br/>PDF · Markdown · CSV · XLSX"]
    end
```

---

## Component & Module Responsibilities

The codebase resides in `src/scholarlens/` and follows modular boundaries:

| Module | Responsibility |
| --- | --- |
| [`pdf.py`](../src/scholarlens/pdf.py) | In-memory PDF text extraction (`extract_pdf_pages`), bounded PNG page rendering for multimodal indexing (`render_pdf_pages`), and higher-resolution single-page rendering for Groq VQA (`render_pdf_page_image`) using PyMuPDF. |
| [`chunking.py`](../src/scholarlens/chunking.py) | Page-bounded sliding-window text chunking (default 250 words with 30-word overlap). Never crosses page boundaries. |
| [`models.py`](../src/scholarlens/models.py) | Core domain dataclasses and enums: `PageText`, `PageVisual`, `TextChunk`, `RetrievalResult`, `PaperAnalysis`, `AnalysisField`, and `AnalysisTiming`. |
| [`embeddings.py`](../src/scholarlens/embeddings.py) | `EmbeddingConfig` plus `SentenceTransformerEmbedder` (`BAAI/bge-small-en-v1.5`, 384-d) and optional `Qwen3VLEmbedder` (`Qwen/Qwen3-VL-Embedding-2B`, 2048-d, auto 4-bit NF4 / bf16 / CPU fallback). |
| [`retrieval.py`](../src/scholarlens/retrieval.py) | `SemanticRetriever` (default BGE text collection) and `MultimodalRetriever` (isolated experimental Qwen collection with modality balancing and text-only `query_paper` default). |
| [`candidate_filter.py`](../src/scholarlens/candidate_filter.py) | Filters obvious reference/caption boilerplate (`obvious_junk_reason`) during cross-paper retrieval. |
| [`budget.py`](../src/scholarlens/budget.py) | Token budget heuristics (6 bytes per token estimate with 1.60x safety multiplier) for preflight request planning. |
| [`generation.py`](../src/scholarlens/generation.py) | Provider-neutral LLM client supporting Groq (including opt-in `generate_multimodal_answer` with up to 2 `[V#]` page images and fallback) and Ollama (`/api/chat`, text-only). Enforces JSON evidence payloads, retry on HTTP 429, and safe error sanitization. |
| [`analysis.py`](../src/scholarlens/analysis.py) | Grouped structured extraction of 11 academic research fields across 3 semantic groups using 3 batched LLM calls per paper. |
| [`comparison.py`](../src/scholarlens/comparison.py) | Deterministic matrix construction transposing 2–5 completed `PaperAnalysis` records into an 11-field table without LLM calls. Manages session analysis caching. |
| [`cross_paper.py`](../src/scholarlens/cross_paper.py) | Multi-paper comparative Q&A orchestration. Retrieves Top-3 candidate chunks per paper, balances up to 6 chunks within 2,000 estimated tokens, assigns request aliases (`P1`, `P2`), and invokes `verify_claims`. |
| [`verification.py`](../src/scholarlens/verification.py) | Text claim verification (`verify_claims`) combining secondary LLM verification with deterministic local checks for uncertainty, proposal-vs-implementation, temporal, causality, and scope inflation. |
| [`synthesis.py`](../src/scholarlens/synthesis.py) | Cross-paper consensus and potential disagreement analysis (`CONSENSUS`, `POTENTIAL_DISAGREEMENT`, `INSUFFICIENT_EVIDENCE`) with context difference tags. |
| [`evidence_view.py`](../src/scholarlens/evidence_view.py) | Resolves model-generated evidence references back to application-owned provenance objects for UI rendering and exports. |
| [`export.py`](../src/scholarlens/export.py) | Shared, LLM-free export generators for PDF, Markdown, CSV (formula-injection hardened), and multi-sheet XLSX (`openpyxl`) reports. |
| [`ui.py`](../src/scholarlens/ui.py) | UI presentation components, Markdown table/currency normalization, brand headers, metric displays, and empty states. |
| [`styles.py`](../src/scholarlens/styles.py) | CSS styling for the dark desktop-first Streamlit UI layout. |
| [`app.py`](../src/scholarlens/app.py) | Main application entry point, view routing (`Overview`, `Paper analysis`, `Comparison`, `Ask papers`, `Consensus & disagreement`), non-destructive backend switching, and session lifecycle. |
| [`evaluation.py`](../src/scholarlens/evaluation.py) | Offline evaluation schemas, diagnostic scoring, and aggregation for Phase 5B/6 evaluation runs. |

---

## Data Boundaries & Provenance Ownership

Evidence traceability is enforced by partitioning data ownership between the application and the LLM:

```mermaid
sequenceDiagram
    participant User
    participant App as ScholarLens Core (App)
    participant Retriever as Retriever (Chroma)
    participant LLM as Provider (Groq / Ollama)
    participant Verifier as Claim Verifier

    User->>App: Upload PDFs & Submit Query
    App->>Retriever: query_paper(paper_id)
    Retriever-->>App: List[RetrievalResult] (Original Provenance: File, Page, Chunk, Text)
    Note over App: Assign Request-Local Aliases (P1, P2) & Evidence IDs (E1, E2)
    App->>LLM: JSON Payload with Aliases, IDs & Passages
    LLM-->>App: Structured Output referencing IDs
    App->>Verifier: Validate Claims against Cited Passages
    Verifier-->>App: Verification Decisions (SUPPORTED / UNSUPPORTED)
    Note over App: Map E# and P# back to canonical Paper IDs & original Provenance
    App-->>User: Rendered Answer + Evidence Viewer (File, Page, Chunk ID, Verbatim Text)
```

1. **Application-Owned Provenance**: `source_filename`, `paper_id`, `page_number`, `chunk_id`, `content_type`, raw `text`, optional `image_bytes`, and `distance` remain in Python memory and are never mutated by LLM output.
2. **Model Payload Isolation**: Cross-paper and synthesis prompts assign request-local paper aliases (`P1`, `P2`, ...) and evidence IDs (`E1`, `E2`, ...).
3. **Deterministic Provenance Resolution**: Application code validates that cited IDs exist and belong to the referenced paper, then links UI expanders and exports directly to the original source passages.

---

## Local vs. Remote Processing

- **Local Execution**:
  - PDF text extraction and page rendering (`PyMuPDF`).
  - Page-bounded chunking.
  - Dense embeddings (`BAAI/bge-small-en-v1.5` or optional `Qwen/Qwen3-VL-Embedding-2B`).
  - In-memory ChromaDB indexing, cosine retrieval, and modality balancing.
  - Deterministic comparison matrix transposition, citation mapping, and PDF/MD/CSV/XLSX export rendering.
- **External / Provider Execution**:
  - **Groq**: Receives user query, instructions/schemas, selected text passages (`[E#]`), and—only when explicitly opted in via **Enable Groq visual Q&A**—up to 2 rendered PNG page images (`[V1]`, `[V2]`).
  - **Ollama**: Runs locally (`http://localhost:11434` by default) and strictly uses the text-only workflow.

---

## Streamlit Lifecycle & Session State

1. **Session Scope**: Uploaded PDF bytes, extracted pages, chunks, page renders, and in-memory ChromaDB collections (`retriever` and `qwen_retriever`) reside strictly in `st.session_state`.
2. **Non-Destructive Backend Switching**: Switching between BGE and Qwen in the sidebar clears only transient single-query retrieval/answer display state while preserving both indexes.
3. **Index Invalidation**: Changing uploaded files, chunking parameters, or clicking **Clear workspace** resets both indexes, rendered visuals, comparison caches, and previous answers.
4. **Analysis Caching**: Structured paper analyses are cached under `comparison_analysis_cache` keyed by `(paper_id, index_signature, provider, model, analysis_config)`.
