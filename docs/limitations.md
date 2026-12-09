# Limitations & Trade-offs

This document provides a realistic assessment of the architectural, technical, and methodological limitations of ScholarLens, including their practical consequences for users and researchers.

---

## 1. PDF Ingestion & Document Processing

### Text-Based PDFs Only (No OCR)
- **Limitation**: ScholarLens relies entirely on PyMuPDF's text extraction layer. It does not perform Optical Character Recognition (OCR).
- **Consequence**: Scanned PDF documents, image-based papers, or documents without embedded text layers produce zero extractable text. If uploaded, they appear empty and contribute no searchable passages.

### Layout & Multi-Column Extraction Artifacts
- **Limitation**: Standard academic PDFs feature complex layouts: two-column text, callout boxes, headers, footers, and footnotes.
- **Consequence**: PyMuPDF extracts text streams that occasionally interleave columns or merge footnotes with main-body sentences. This may disrupt sentence flow in retrieved chunks.

### Omission of Tables, Figures, and Math in Default Text Mode
- **Limitation**: In the default BGE text workflow—and across all structured workflows (paper analysis, comparison matrix, cross-paper Q&A, consensus synthesis)—ScholarLens operates strictly on extracted prose passages. Tables, charts, figures, and mathematical equations are flattened or fragmented.
- **Experimental Multimodal Caveats**: When using the optional Qwen3-VL-2B backend with opt-in Groq Visual Q&A in single-query mode:
  - **Visual Claims Are Not Independently Verified**: `[V#]` visual claims bypass V1's text-only `verify_claims` step.
  - **Numerical Table & Chart Errors**: Vision models can still misread dense table cells, small axis labels, or legends.
  - **Imprecise Page-Level Citations**: Full-page visual embeddings index whole PDF pages rather than cropped figure/table regions, which can dilute small visual elements and occasionally produce incorrect `[V#]` page references.
- **Consequence**: Quantitative results embedded in complex tables or figures still require manual verification against the rendered page images or original PDFs.

### Page-Bounded Chunking Trade-offs
- **Limitation**: Chunks are constrained to page boundaries (250 words with 30-word overlap). Chunks never cross pages.
- **Consequence**: If a critical sentence or argument spans across a page break, it is split across two chunks. This guarantees unambiguous page-level provenance, but can occasionally divide essential context.

---

## 2. Retrieval & Vector Search

### Dense Retrieval Misses (The Retrieval Bottleneck)
- **Limitation**: `BAAI/bge-small-en-v1.5` dense embeddings alone are used for retrieval. Lexical/keyword search (e.g., BM25) and reranking models are not currently included.
- **Consequence**: Specific technical terms, exact acronyms, or specialized terminology may fail to achieve high cosine similarity. In Phase 6 diagnostic testing, 75% of question failures stemmed directly from retrieval failing to pull relevant chunks into the Top-3 slots.

### Uncalibrated Cosine Distance
- **Limitation**: Chroma computes cosine distance, but there is no calibrated mathematical threshold separating "relevant" from "irrelevant" text across different query types.
- **Consequence**: Distance serves only to rank candidates. Even if all retrieved passages are off-topic, the top candidates will still be returned to the prompt. Grounding relies on prompt instructions to abstain rather than a mathematical cutoff.

### Embedding Input Length Truncation
- **Limitation**: The embedding model has a maximum token input capacity (512 tokens).
- **Consequence**: While the default chunk size (250 words) typically stays within this limit, unusually dense or wordy chunks could face trailing-token truncation during embedding.

### Token Budget Exclusions
- **Limitation**: Cross-paper Q&A enforces an estimated prompt token budget of 2,000 tokens to prevent provider context exhaustion.
- **Consequence**: Lower-ranked candidate passages that would push the request over budget are discarded intact. Valuable evidence from secondary papers may be dropped if earlier chunks consume the budget.

---

## 3. Generation, Grounding & Verification

### Absence of Model Fine-Tuning
- **Limitation**: ScholarLens uses off-the-shelf instruction-tuned base models (`qwen/qwen3.8-27b` on Groq, `qwen3:4b` on Ollama). No domain-specific fine-tuning has been performed.
- **Consequence**: Model capability depends entirely on the base model's general reasoning and prompt adherence.

### Citation Validity Does Not Guarantee Semantic Entailment
- **Limitation**: Syntactic validation ensures that cited `[E#]` IDs exist and belong to the correct paper, but cannot mathematically prove semantic entailment.
- **Consequence**: An LLM can fabricate a false claim while citing an authentic passage. Users must inspect the verbatim text in the Evidence Viewer before accepting claims.

### Verifier Imperfections (False Approvals and False Rejections)
- **Limitation**: The secondary claim-verification step is performed by an LLM call using strict instructions.
- **Consequence**: The verifier can produce false approvals (allowing subtle unsupported generalizations or causal exaggerations to pass) or false rejections (withholding legitimate supported claims). In Phase 6 audits, 1 out of 3 unsupported claims escaped verification.

### Structured Schema Violations
- **Limitation**: Strict JSON schemas are required for paper analysis, cross-paper Q&A, and consensus synthesis.
- **Consequence**: If a provider generates invalid JSON, omits required keys, or generates unrequested fields, ScholarLens rejects the response and displays an error rather than showing unverified text or attempting speculative repair calls.

### Provider Quotas & Latency
- **Limitation**: Groq hosted inference is subject to free-tier rate limits (HTTP 429). Local Ollama inference is CPU/GPU-bound and can be slow for multi-call operations.
- **Consequence**: Sequential requests (such as 3 extraction groups for individual paper analysis) can encounter rate limits on Groq or take significant execution time on local machines.

---

## 4. Consensus & Disagreement Synthesis

### No Proven Contradiction Detection
- **Limitation**: Scientific contradictions often stem from subtle differences in assumptions, datasets, or evaluation protocols.
- **Consequence**: ScholarLens classifies findings as `POTENTIAL_DISAGREEMENT` based on bounded retrieved evidence, not a formal logical proof of contradiction.

### Limited Live Multi-Domain Validation
- **Limitation**: The consensus and disagreement synthesis view has been verified through structural and mock test suites, but has not yet undergone extensive live multi-domain evaluation across diverse literature fields.
- **Consequence**: Real-world performance on complex or highly nuanced scientific controversies remains an active area of ongoing evaluation.

---

## 5. Evaluation & Empirical Rigor

### Small Diagnostic Benchmark
- **Limitation**: Completed Phase 5B/6A evaluations used a 12-question diagnostic suite across 3 RAG papers.
- **Consequence**: Denominators are small (e.g., 2/8, 4/4, 1/3). These results highlight internal development bottlenecks, but do not constitute a statistically comprehensive benchmark across scientific literature at large.

### Non-Independent Annotations
- **Limitation**: Reference labels and audit annotations were authored with project advisor guidance.
- **Consequence**: They reflect internal project criteria rather than independent, double-blind multi-expert validation.

---

## 6. Architecture & Deployment

### Ephemeral In-Memory State & Single-Turn Q&A
- **Limitation**: ScholarLens uses transient in-memory ChromaDB and Streamlit session state (`st.session_state`), and Q&A interactions are single-turn without persistent multi-turn conversation history.
- **Consequence**: Refreshing the browser, closing the tab, or restarting the server permanently wipes all uploaded PDFs, vector indices, and cached analyses. There is no persistent document storage, conversation history, or user account system.

### Unhosted Architecture
- **Limitation**: ScholarLens is currently designed to run locally on the user's workstation.
- **Consequence**: Production cloud deployment is not yet configured or maintained. Users must clone and run the repository on their own hardware.
