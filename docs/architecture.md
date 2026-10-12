# Architecture Guide

ScholarLens is an evidence-grounded, multi-paper research analysis and synthesis system. It processes scientific PDFs locally, indexes page-bounded text chunks in a transient vector store, and orchestrates structured analysis, comparative synthesis, cross-paper Q&A, and claim verification using configurable LLM providers (Groq or local Ollama).

---

## System Overview

```mermaid
flowchart TD
    subgraph Ingestion["Local Ingestion & Indexing"]
        PDF["PDF Uploads (up to 5)"] --> PyMuPDF["PyMuPDF Extraction (pdf.py)"]
        PyMuPDF --> Chunker["Page-Bounded Chunking (chunking.py)"]
        Chunker --> BGE["Local BGE-small Embeddings (embeddings.py)"]
        BGE --> Chroma[("Transient In-Memory ChromaDB (retrieval.py)")]
    end

    subgraph State["Streamlit Session State (app.py)"]
        Chroma --- Session["st.session_state (Indexed Chunks, Caches, Results)"]
    end

    subgraph Workflows["Research Workflows"]
        direction TB
        W1["Structured Paper Analysis (11 Fields) (analysis.py)"]
        W2["Comparative Synthesis Matrix (comparison.py)"]
        W3["Paper-Aware Cross-Paper Q&A (cross_paper.py)"]
        W4["Consensus & Disagreement Synthesis (synthesis.py)"]
    end

    Session --> Workflows

    subgraph LLM["Inference & Verification Boundary"]
        Router{"LLM Provider Router (generation.py)"}
        Groq["Groq Hosted API (qwen/qwen3.8-27b)"]
        Ollama["Local Ollama Daemon (qwen3:4b)"]
        Router --> Groq
        Router --> Ollama
        Workflows --> Router
        Router --> Verifier["Claim Verification (verification.py)"]
        Verifier --> Router
    end

    subgraph UI["Inspection & UI Presentation"]
        Verifier --> AppUI["Streamlit Workspace Views (ui.py, styles.py)"]
        Workflows --> AppUI
        AppUI --> EvidenceView["Evidence Viewer & Citation Mapping (evidence_view.py)"]
    end
```

---

## Component & Module Responsibilities

The codebase resides in `src/scholarlens/` and follows strict modular boundaries:

| Module | Responsibility |
| --- | --- |
| [`pdf.py`](../src/scholarlens/pdf.py) | In-memory PDF text extraction using PyMuPDF (`fitz`). Generates page texts and deterministic paper identifiers (`default_paper_id`). |
| [`chunking.py`](../src/scholarlens/chunking.py) | Page-bounded sliding-window text chunking (default 250 words with 30-word overlap). Never crosses page boundaries. |
| [`models.py`](../src/scholarlens/models.py) | Core domain dataclasses and enums: `PageText`, `TextChunk`, `RetrievalResult`, `PaperAnalysis`, `AnalysisField`, and `AnalysisTiming`. |
| [`embeddings.py`](../src/scholarlens/embeddings.py) | Dense vector embedding using `SentenceTransformerEmbedder` wrapping `BAAI/bge-small-en-v1.5` (384 dimensions). |
| [`retrieval.py`](../src/scholarlens/retrieval.py) | `SemanticRetriever` encapsulating an ephemeral, in-memory ChromaDB collection configured for cosine distance. Supports global retrieval and per-paper filtered retrieval (`query_paper`). |
| [`candidate_filter.py`](../src/scholarlens/candidate_filter.py) | Candidate chunk filtering, ordering, and candidate deduplication. |
| [`budget.py`](../src/scholarlens/budget.py) | Token budget heuristics (6 bytes per token estimate with safety multipliers) for preflight request planning. |
| [`generation.py`](../src/scholarlens/generation.py) | Provider-neutral LLM client abstraction supporting Groq (OpenAI-compatible chat completions) and Ollama (`/api/chat`). Enforces JSON-formatted evidence payloads, prompt constraints, and timeout/error handling. |
| [`analysis.py`](../src/scholarlens/analysis.py) | Grouped structured extraction of 11 academic research fields across 3 semantic groups (Research Framing, Technical Approach, Evaluation & Outcomes). Executes 3 batched LLM calls per paper instead of 11. |
| [`comparison.py`](../src/scholarlens/comparison.py) | Deterministic matrix construction transposing 2–5 completed `PaperAnalysis` records into an 11-field comparison table without additional LLM calls. Manages session analysis caching. |
| [`cross_paper.py`](../src/scholarlens/cross_paper.py) | Multi-paper comparative Q&A orchestration. Retrieves up to Top-3 candidate chunks per paper, balances representation across papers, assigns request aliases (`P1`, `P2`), and enforces strict Pydantic response schemas. |
| [`verification.py`](../src/scholarlens/verification.py) | Semantic claim verification (`verify_claims`). Reviews extracted claims against cited passages to classify them as `SUPPORTED`, `UNSUPPORTED`, or `INSUFFICIENT_EVIDENCE`. |
| [`synthesis.py`](../src/scholarlens/synthesis.py) | Cross-paper consensus and potential disagreement analysis. Classifies multi-paper positions into `CONSENSUS`, `POTENTIAL_DISAGREEMENT`, or `INSUFFICIENT_EVIDENCE`, capturing context differences (`dataset`, `setup`, `metric`, etc.). |
| [`evidence_view.py`](../src/scholarlens/evidence_view.py) | Resolves model-generated evidence references back to application-owned provenance objects for UI rendering. |
| [`ui.py`](../src/scholarlens/ui.py) | UI presentation components, brand headers, metric displays, workflow strips, and empty-state placeholders. |
| [`styles.py`](../src/scholarlens/styles.py) | CSS styling for dark desktop-first Streamlit UI layout. |
| [`app.py`](../src/scholarlens/app.py) | Main application entry point, view routing (`Overview`, `Paper analysis`, `Comparison`, `Ask papers`, `Consensus & disagreement`), session state lifecycle, and user event handling. |
| [`evaluation.py`](../src/scholarlens/evaluation.py) | Offline evaluation records, automated diagnostic scoring, and metrics aggregation for Phase 5B retrieval and Phase 6 evaluation runs (using Phase 6A schemas). |

---

## Data Boundaries & Provenance Ownership

Evidence traceability is a core architectural requirement in ScholarLens. To prevent model hallucination or corrupted provenance, data ownership is strictly partitioned:

```mermaid
sequenceDiagram
    participant User
    participant App as ScholarLens Core (App)
    participant Retriever as SemanticRetriever (Chroma)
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

1. **Application-Owned Provenance**:
   - The application retains full provenance: `source_filename`, `paper_id`, `page_number`, `chunk_id`, raw `text`, and retrieval `distance`.
   - These details are stored in Python memory and never modified by LLM outputs.

2. **Model Payload Isolation**:
   - To avoid bloating prompt context with long filenames and arbitrary identifiers, the application assigns request-local aliases (`P1`, `P2`, ...) to papers and query-local evidence IDs (`E1`, `E2`, ...) to chunks.
   - The LLM only receives aliases, IDs, and passage text.

3. **Deterministic Provenance Resolution**:
   - Model outputs cite `[E#]` and reference paper aliases.
   - Application code verifies that cited IDs exist, belong to the referenced paper, and match the original chunks.
   - Model-generated citations are replaced with application-verified UI expanders linking to the exact source page and chunk.

---

## Local vs. Remote Processing

ScholarLens cleanly separates local deterministic execution from remote API calls:

- **Local Execution**:
  - PDF text extraction with PyMuPDF.
  - Page-bounded text chunking.
  - Vector embeddings computed locally using `BAAI/bge-small-en-v1.5` via SentenceTransformers.
  - In-memory vector indexing and cosine distance calculation via ChromaDB.
  - Deterministic comparison matrix transposition.
  - Evidence viewer resolution and citation mapping.
  - Streamlit UI rendering and session state tracking.

- **Remote/External Execution**:
  - LLM text generation via Groq's cloud API (`qwen/qwen3.8-27b`) or an optional local Ollama server (`qwen3:4b`).
  - Claim verification calls using the same configured provider.
  - Only selected evidence passages, prompt instructions, and Pydantic schemas are sent to the provider.

---

## Streamlit Lifecycle & Session State

ScholarLens operates entirely in-memory within the active Streamlit session (`st.session_state`):

1. **Session Scope**:
   - Uploaded PDF bytes, extracted pages, chunks, and the in-memory Chroma client are bound to the active browser session.
   - No external database or disk persistence is used for user documents or embeddings.

2. **Index Invalidation**:
   - Modifying uploaded files, re-indexing, or clicking **Clear workspace** clears the Chroma vector store, extracted chunks, comparison cache, and previous answers.
   - Downstream operations cannot query stale indices.

3. **Analysis Caching**:
   - Structured paper analyses are cached within the session under `comparison_analysis_cache` using a hash of the paper ID, text content, chunking parameters, prompt budget, and model configuration.
   - Switching views or building comparison matrices reuses cached analyses without redundant provider requests.
