# RAG Pipeline Deep Dive

This document details the retrieval-augmented generation (RAG) pipelines in ScholarLens V1, covering both the **default text workflow** (`BAAI/bge-small-en-v1.5`) and the **experimental multimodal workflow** (`Qwen/Qwen3-VL-Embedding-2B` + opt-in Groq VQA).

---

## End-to-End Pipeline

```mermaid
flowchart TD
    A["1. PDF Upload (1–5 files)"] --> B["2. PyMuPDF Page Text Extraction"]
    B --> C["3. Page-Bounded Chunking (250w / 30w overlap)"]
    C --> D["4. Provenance Tagging (paper_id, page, chunk_id)"]
    D --> E["5a. Default: BGE-small Embedding (384-d)"]
    E --> F["6a. In-Memory ChromaDB (SemanticRetriever)"]

    A -. "Optional Qwen build" .-> R["2b. PyMuPDF Page Render (120 DPI, max 1400px)"]
    D -.-> Q["5b. Experimental: Qwen3-VL-2B Text + Image Embedding (2048-d)"]
    R -.-> Q
    Q -.-> M["6b. Separate ChromaDB (MultimodalRetriever)"]
    M -.-> MB["7b. Modality Balancing (up to 2 [V#] slots)"]

    F --> G["7a. Retrieval (Global Top-K or Paper-Scoped)"]
    G --> H["8. Candidate Filtering & Token Budget (2,000 est. tokens)"]
    H --> I["9. Prompt Construction & JSON Schema Formatting"]
    I --> J["10. LLM Generation (Groq / Ollama)"]
    MB -. "Single Q&A only" .-> J
    J --> K["11. Strict Pydantic Validation"]
    K --> L["12. Text Claim Verification (verify_claims)"]
    L --> N["13. Provenance UI & PDF/MD/CSV/XLSX Exports"]
```

---

### 1. PDF Text Extraction & Optional Page Rendering
- Implemented in [`src/scholarlens/pdf.py`](../src/scholarlens/pdf.py).
- `extract_pdf_pages` extracts embedded page text sequentially using PyMuPDF while recording `paper_id`, `source_filename`, and 1-based `page_number`.
- When building the experimental Qwen index, `render_pdf_pages` renders each page to bounded PNG bytes (`SCHOLARLENS_VISUAL_RENDER_DPI=120`, `SCHOLARLENS_VISUAL_MAX_DIM=1400`). During opt-in Groq VQA, `render_pdf_page_image` re-renders up to 2 selected pages at higher resolution (`SCHOLARLENS_VQA_RENDER_DPI=180`, `SCHOLARLENS_VQA_MAX_DIM=1800`).

### 2. Page-Bounded Chunking
- Implemented in [`src/scholarlens/chunking.py`](../src/scholarlens/chunking.py).
- Word-based sliding window: default **250 words per chunk** with **30 words overlap**.
- Chunks never cross page boundaries, ensuring exact page attribution for every chunk.

### 3. Embedding Backends
- Implemented in [`src/scholarlens/embeddings.py`](../src/scholarlens/embeddings.py).
- **Default (`bge`)**: `SentenceTransformerEmbedder` wraps `BAAI/bge-small-en-v1.5` (384 dimensions, normalized embeddings).
- **Experimental (`qwen`)**: `Qwen3VLEmbedder` wraps `Qwen/Qwen3-VL-Embedding-2B` (2048 dimensions, pinned revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`). Runtime selection (`SCHOLARLENS_QWEN_QUANTIZATION=auto`) chooses 4-bit NF4 when free CUDA VRAM < 8 GiB, `bfloat16` when >= 8 GiB, or CPU `float32` when CUDA is unavailable.

### 4. Vector Indexing & Modality Balancing
- Implemented in [`src/scholarlens/retrieval.py`](../src/scholarlens/retrieval.py).
- `SemanticRetriever` and `MultimodalRetriever` use separate `chromadb.EphemeralClient()` collections configured with `hnsw:space: "cosine"`. BGE and Qwen embeddings are never mixed in the same collection.
- **Modality balancing (`MultimodalRetriever._balanced_query`)**: Because text chunks routinely achieve lower cosine distances than full-page images for the same query, `MultimodalRetriever.query(..., balance_modalities=True)` reserves up to `min(2, top_k // 2)` slots for `page_image` hits using a single query embedding so relevant figures and tables are not crowded out.
- **Structured extraction safety**: `MultimodalRetriever.query_paper` defaults to `content_types=("text",)` so structured analysis, comparison, cross-paper Q&A, and consensus workflows stay strictly text-grounded.

### 5. Candidate Filtering & Token Budgeting
- Implemented in [`src/scholarlens/cross_paper.py`](../src/scholarlens/cross_paper.py), [`src/scholarlens/candidate_filter.py`](../src/scholarlens/candidate_filter.py), and [`src/scholarlens/budget.py`](../src/scholarlens/budget.py).
- Cross-paper and consensus workflows retrieve up to **Top 3 candidates per paper**, filter obvious caption/reference boilerplate, merge candidates round-robin by rank (ties broken by cosine distance), and cap the retained pool at **6 chunks** within a **2,000 estimated prompt token** budget (6 bytes/token × 1.60 safety factor).

### 6. LLM Generation & Opt-In Vision
- Implemented in [`src/scholarlens/generation.py`](../src/scholarlens/generation.py).
- **Groq**: OpenAI-compatible chat completions endpoint (`temperature=0.2`, `reasoning_effort="none"`, strict JSON schema adaptation where required, single bounded retry on HTTP 429).
- **Groq Visual Q&A (`generate_multimodal_answer`)**: Active only in single-query Q&A when Groq is selected and the user checks **Enable Groq visual Q&A**. Sends `[E#]` text evidence plus up to 2 base64 PNG page images (`[V1]`, `[V2]`, max 4 MiB each). Falls back cleanly to text-only generation if vision fails and text evidence exists.
- **Ollama**: Local `/api/chat` endpoint with `/no_think` instruction framing; strictly text-only in V1.

### 7. Validation & Claim-to-Evidence Verification
- Implemented in [`src/scholarlens/verification.py`](../src/scholarlens/verification.py).
- Structured outputs are parsed with Pydantic `ConfigDict(extra="forbid", strict=True)`.
- Non-null claims in cross-paper Q&A and consensus synthesis are audited by `verify_claims` against only their cited paper passages, combining a secondary LLM verdict (`SUPPORTED`, `UNSUPPORTED`, `INSUFFICIENT_EVIDENCE`) with deterministic local checks for uncertainty removal, proposal-to-implementation inflation, temporal upgrades, association-to-causation upgrades, and scope broadening.
- Visually derived `[V#]` claims in single-query Groq VQA are **not** passed through `verify_claims` and display a verification notice in the UI and exports.

---

## Workflow Comparison

| Workflow | Retrieval Scope | Candidate Limits | Generation Calls | Verification | Primary Output |
| --- | --- | --- | --- | --- | --- |
| **Single-Query Q&A (BGE)** | Global across papers | Top-K (`1–5`) | 1 text call | Grounding instructions | Answer + `[E#]` passages |
| **Single-Query Q&A / VQA (Qwen)** | Global multimodal | Top-K (`1–5`, up to 2 `[V#]` balanced) | 1 text or opt-in Groq VQA call | Text instructions only (`[V#]` unverified) | Answer + `[E#]` text + `[V#]` page images |
| **Structured Paper Analysis** | Single paper (`text` only) | 5 per field, max 6 unique per group | 3 batched calls | Integrated status validation | 11-field extraction |
| **Comparison Matrix** | Reuses cached analyses | N/A (deterministic transpose) | 0 calls | Reuses analysis statuses | 11-field table + XLSX/CSV/PDF/MD |
| **Cross-Paper Q&A** | 2–5 selected papers (`text` only) | Top 3 per paper, max 6 total | 1 call (aspect claims) | 1 batched `verify_claims` call | Verified comparative synthesis |
| **Consensus & Disagreement** | 2–5 selected papers (`text` only) | Top 3 per paper, max 6 total | 1 call (findings) | 1 batched `verify_claims` call | Consensus / Disagreement findings |
