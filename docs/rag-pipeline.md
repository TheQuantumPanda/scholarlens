# RAG Pipeline Deep Dive

This document details the retrieval-augmented generation (RAG) pipeline in ScholarLens, from PDF ingestion to evidence verification and UI citation rendering.

---

## End-to-End Pipeline Steps

```mermaid
flowchart TD
    A["1. PDF Document Upload"] --> B["2. PyMuPDF Page Text Extraction"]
    B --> C["3. Page-Bounded Chunking (250w / 30w overlap)"]
    C --> D["4. Provenance Metadata Tagging (paper, page, chunk)"]
    D --> E["5. BGE-small Vector Embedding (384-dim)"]
    E --> F["6. In-Memory ChromaDB Cosine Indexing"]
    F --> G["7. Semantic Retrieval (Global or Paper-Scoped)"]
    G --> H["8. Candidate Filtering & Budget Allocation"]
    H --> I["9. Prompt Construction & Schema Formatting"]
    I --> J["10. LLM Generation (Groq / Ollama)"]
    J --> K["11. Strict Pydantic Output Validation"]
    K --> L["12. Claim-to-Evidence Verification"]
    L --> M["13. Application Citation Resolution & UI Rendering"]
```

### 1. PDF Text Extraction
- Implemented in [`src/scholarlens/pdf.py`](../src/scholarlens/pdf.py).
- Extracts clean page text sequentially using PyMuPDF (`fitz`).
- Handles text-based PDFs. Generates canonical `paper_id`s derived from filenames.

### 2. Page-Bounded Chunking
- Implemented in [`src/scholarlens/chunking.py`](../src/scholarlens/chunking.py).
- Uses a word-based sliding window: **250 words per chunk** with **30 words overlap**.
- **Crucial Boundary**: Chunks never cross page boundaries. This preserves unambiguous page attribution for every chunk.

### 3. Provenance Metadata Tagging
- Each `TextChunk` records:
  - `paper_id`: Canonical identifier of the paper.
  - `source_filename`: Original PDF name.
  - `page_number`: 1-based page number.
  - `chunk_id`: Deterministic chunk identifier (e.g., `chunk-0001:p1-c1`).
  - `text`: Verbatim chunk text.

### 4. Embedding Generation
- Implemented in [`src/scholarlens/embeddings.py`](../src/scholarlens/embeddings.py).
- Uses `BAAI/bge-small-en-v1.5` loaded locally via SentenceTransformers.
- Generates 384-dimensional dense vectors normalized for cosine distance.
- Model weights are cached locally in the user's Hugging Face cache.

### 5. In-Memory Vector Indexing
- Implemented in [`src/scholarlens/retrieval.py`](../src/scholarlens/retrieval.py).
- Creates an ephemeral Chroma collection configured with `hnsw:space: "cosine"`.
- All chunks across uploaded papers are indexed with metadata tags enabling both global and paper-filtered searches.

### 6. Semantic Retrieval
- Two retrieval access patterns:
  - **Global Top-K Query**: Searches all indexed papers for interactive exploration.
  - **Scoped Query (`query_paper`)**: Applies a Chroma metadata filter `{"paper_id": paper_id}` prior to nearest-neighbor search, ensuring equal opportunity and isolating individual papers.

### 7. Evidence Filtering & Candidate Selection
- Implemented in [`src/scholarlens/cross_paper.py`](../src/scholarlens/cross_paper.py) and [`src/scholarlens/candidate_filter.py`](../src/scholarlens/candidate_filter.py).
- For multi-paper cross-paper Q&A:
  - Retrieves up to **Top 3 candidates per paper**.
  - Merges candidates using a round-robin priority: rank-1 candidates from each paper compete first, followed by rank-2 and rank-3.
  - Ties are broken by cosine distance.
  - Limits final retained pool to **at most 6 chunks**.
  - A fallback mechanism ensures balanced representation across at least two papers where possible.

### 8. Prompt Construction & Token Budgets
- Implemented in [`src/scholarlens/budget.py`](../src/scholarlens/budget.py).
- Evaluated budget limit: **2,000 estimated prompt tokens**.
- Token estimation heuristic: 6 bytes per token with a conservative 1.60x safety multiplier for structured schemas and framing.
- Chunks that would breach the budget are omitted intact (no mid-sentence chunk truncation).
- Papers are assigned request-local aliases (`P1`, `P2`), and evidence is assigned query-local IDs (`E1`, `E2`, ...).

### 9. LLM Generation
- Implemented in [`src/scholarlens/generation.py`](../src/scholarlens/generation.py).
- Transports:
  - **Groq API**: OpenAI-compatible endpoint with low-variance parameters (`temperature=0.0`, `reasoning_effort="none"`).
  - **Ollama**: Local `/api/chat` endpoint with `/no_think` directive to prevent reasoning leaks.
- Instructions mandate evidence-only synthesis, explicit citation of evidence IDs, and abstention if evidence is insufficient.

### 10. Strict Pydantic Validation
- Responses are received as structured JSON and parsed with Pydantic models configured with `extra="forbid"`.
- Structural checks enforce:
  - Valid paper aliases.
  - Exact verbatim anchor strings (must be exact substrings of cited passages).
  - Valid evidence references.
  - Consistent null claims (a claim cannot be null while citing evidence, or vice versa).

### 11. Claim-to-Evidence Verification
- Implemented in [`src/scholarlens/verification.py`](../src/scholarlens/verification.py).
- A second, dedicated model request reviews all non-null claims against only the cited passages from that paper.
- Each claim is classified as:
  - `SUPPORTED`: Every material assertion is directly backed by the cited text.
  - `UNSUPPORTED`: Material aspects are contradicted or exaggerated (e.g., speculation turned into certainty, proposal turned into implementation).
  - `INSUFFICIENT_EVIDENCE`: Passage lacks evidence to substantiate the claim.
- If claims are unsupported, they are suppressed or flagged in the UI.

### 12. Citation Mapping & UI Rendering
- Implemented in [`src/scholarlens/evidence_view.py`](../src/scholarlens/evidence_view.py).
- Resolves `[E#]` references back to application-owned `RetrievalResult` objects.
- Renders an interactive Evidence Viewer showing source PDF filename, page number, chunk ID, cosine distance, and full passage text.

---

## Workflow Comparison

ScholarLens provides several distinct workflows that reuse pipeline components in different sequences:

| Workflow | Retrieval Scope | Candidate Limits | Generation Calls | Verification Call | Primary Output |
| --- | --- | --- | --- | --- | --- |
| **Interactive Single Q&A** | Global across all papers | Top-K (user-selected) | 1 call (free-form answer) | None (instructed grounding) | Conversational answer + citations |
| **Structured Paper Analysis** | Single paper (`query_paper`) | 5 per field, capped at 6 unique chunks per group | 3 batched calls (1 per group) | Integrated status validation | 11-field academic extraction |
| **Comparison Matrix** | Reuses cached analyses | N/A (deterministic transpose) | 0 calls | N/A | 11-field comparative table |
| **Cross-Paper Q&A** | 2–5 selected papers | Top 3 per paper, max 6 chunks total | 1 call (aspect claims) | 1 batched verification call | Comparative aspects with verified claims |
| **Consensus & Disagreement** | 2–5 selected papers | Top 3 per paper, max 6 chunks total | 1 call (finding classification) | 1 batched verification call | Consensus / Disagreement findings + context differences |

---

## Key Principles & Critical Distinctions

### Retrieval Distance is Not Confidence
Chroma outputs cosine distance between query and chunk vectors. Lower distance indicates geometric proximity in embedding space, but **not semantic relevance or factual accuracy**. Even top-ranked chunks may be completely irrelevant to the user's question. ScholarLens instructs LLM prompts to abstain rather than fabricate answers from off-topic retrieval.

### Citation Validity is Not Semantic Entailment
A model can produce syntactically valid JSON citing `[E1]` while hallucinating or distorting what `[E1]` actually states. Syntactic validation ensures that `E1` exists and points to the correct paper, while the claim verifier performs an additional semantic check. However, because the verifier is itself an LLM call, human inspection of the raw passages via the Evidence Viewer remains essential.
