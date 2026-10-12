<p align="center">
  <img src="assets/scholarlens-header.svg" alt="ScholarLens · Evidence-Grounded Multi-Paper Research Synthesis" width="850">
</p>

<p align="center">
  <strong>An evidence-grounded research workspace for analyzing, comparing, and synthesizing scientific papers—with inspectable provenance.</strong>
</p>

# ScholarLens

ScholarLens is an evidence-grounded, multi-paper research analysis and synthesis system. It provides an in-memory research workspace where users can ingest scientific PDFs, perform semantic retrieval across documents, extract structured paper summaries across 11 standard academic fields, generate side-by-side comparative matrices, ask targeted cross-paper research questions, and inspect verified claims against exact source passages.

ScholarLens is not merely a conversational PDF chatbot. It enforces strict evidence provenance, uses dedicated claim verification to detect unsupported statements, and abstains when evidence is insufficient. It does not use fine-tuned language models.

ScholarLens is currently maintained as a functional research prototype; further development is paused while related projects are underway.

---

## Key Features

- **Document Ingestion & Semantic Retrieval**: Extracts clean page text with PyMuPDF, applies page-bounded chunking, embeds passages locally with `BAAI/bge-small-en-v1.5`, and indexes vectors in an ephemeral ChromaDB collection.
- **11-Field Structured Paper Analysis**: Extracts core research components across three logical groups (Research Framing, Technical Approach, Evaluation & Outcomes) using schema-constrained generation.
- **Comparative Synthesis Matrix**: Constructs a deterministic side-by-side comparison across 2–5 analyzed papers without redundant LLM calls.
- **Paper-Aware Cross-Paper Q&A**: Retrieves balanced Top-3 candidate passages per paper and enforces an estimated prompt token budget to generate multi-paper comparative findings.
- **Claim-to-Evidence Verification**: Reviews generated assertions against cited passages in a secondary model call to detect hallucinations and qualifier inflation.
- **Inspectable Citations & Evidence Viewer**: Every claim maps to an interactive viewer showing original PDF filename, canonical paper ID, page number, chunk ID, cosine distance, and verbatim source text.
- **Consensus & Disagreement Analysis**: Identifies areas of empirical consensus and potential disagreement across papers, noting contextual differences in datasets, experimental settings, and evaluation metrics.
- **Explicit Insufficient-Evidence Handling**: Systematically abstains with clear notices when retrieved evidence does not support a comparative claim.
- **Dual Inference Providers**: Supports fast cloud inference via Groq (`qwen/qwen3.8-27b`) or private local inference via Ollama (`qwen3:4b`).

---

## Tech Stack

| Component | Technology | Role in ScholarLens |
| --- | --- | --- |
| **Workspace & UI** | [Streamlit](https://streamlit.io/) (1.64+) | In-memory web workspace, navigation views, and reactive session state. |
| **PDF Extraction** | [PyMuPDF](https://pymupdf.readthedocs.io/) (`fitz`) | Fast local extraction of page text and metadata. |
| **Vector Embeddings** | [SentenceTransformers](https://sbert.net/) (`BAAI/bge-small-en-v1.5`) | Local 384-dimensional dense vector embeddings; runs locally on CPU. |
| **Vector Store** | [ChromaDB](https://www.trychroma.com/) (1.5+) | In-memory ephemeral collection configured for cosine distance and paper filtering. |
| **Cloud Inference** | [Groq](https://groq.com/) | Hosted OpenAI-compatible API transport (`qwen/qwen3.8-27b`) for rapid generation. |
| **Local Inference** | [Ollama](https://ollama.ai/) | Offline private inference (`qwen3:4b`) via local HTTP chat endpoints. |
| **Validation** | [Pydantic](https://docs.pydantic.dev/) (2.13+) | Strict schema validation (`extra="forbid"`) for all structured extraction and verification outputs. |
| **Package Management** | [uv](https://docs.astral.sh/uv/) | Fast Python dependency locking and virtual environment management. |

---

## Architecture Summary

```mermaid
flowchart TD
    subgraph Ingestion["1. Ingestion & Indexing (Local)"]
        PDF["PDFs (1-5)"] --> Parse["PyMuPDF Extraction"]
        Parse --> Chunk["Page-Bounded Chunking (250w / 30w overlap)"]
        Chunk --> Embed["Local BGE-small Embeddings"]
        Embed --> Chroma[("Transient In-Memory ChromaDB")]
    end

    subgraph State["2. Session State"]
        Chroma --- Session["st.session_state (Transient Index & Caches)"]
    end

    subgraph Workflows["3. Research Workflows"]
        direction TB
        W1["Structured Paper Analysis (11 Fields)"]
        W2["Comparative Synthesis Matrix (2-5 Papers)"]
        W3["Cross-Paper Q&A (Balanced Top-3 Candidates)"]
        W4["Consensus & Disagreement Synthesis"]
    end

    Session --> Workflows

    subgraph LLM["4. Provider & Verification Boundary"]
        Router{"LLM Router"}
        Groq["Groq Cloud API"]
        Ollama["Local Ollama"]
        Router --> Groq
        Router --> Ollama
        Workflows --> Router
        Router --> Verifier["Claim Verification (verify_claims)"]
        Verifier --> Router
    end

    subgraph Inspection["5. Evidence Grounding & UI"]
        Verifier --> UI["Streamlit Views (Overview, Analysis, Matrix, Q&A)"]
        UI --> EvidenceView["Evidence Viewer (Filename, Page, Chunk ID, Verbatim Text)"]
    end
```

All PDF parsing, chunking, vector indexing, matrix transposition, and citation mapping run locally in memory. Only selected passages and structured prompts are sent to the configured inference provider. For full architectural details, see the [Architecture Guide](docs/architecture.md).

---

## Quick Start

### Prerequisites
- Python 3.11 (`>=3.11, <3.12`)
- [`uv`](https://docs.astral.sh/uv/) package manager
- Either a [Groq API Key](https://console.groq.com/) (recommended) or a local [Ollama](https://ollama.ai/) instance with `qwen3:4b` installed.

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/TheQuantumPanda/scholarlens.git
cd scholarlens
uv sync
```

### 2. Configure Provider
Copy the example environment configuration:
```bash
cp .env.example .env
```
Edit `.env` to set your credentials (e.g., set `GROQ_API_KEY=gsk_...` or configure `SCHOLARLENS_LLM_PROVIDER=ollama`).

### 3. Launch the Workspace
```bash
uv run streamlit run src/scholarlens/app.py
```
Open `http://localhost:8501`, upload research PDFs in **Workspace**, and click **Process and index PDFs**.

### 4. Run Automated Tests
```bash
uv run python -m unittest discover -s tests
```

For complete setup instructions, troubleshooting, and cross-platform details, see the [Setup & Testing Guide](docs/setup.md).

---

## Project Status

ScholarLens is a functional research prototype whose core pipelines are implemented and verified with automated tests. Active development is currently paused.

| Subsystem / Capability | Current Status | Notes |
| --- | --- | --- |
| **Core RAG Pipeline** | **Implemented** | PyMuPDF text extraction, 250-word page-bounded chunking, BGE-small embeddings, transient Chroma. |
| **Structured Paper Analysis** | **Implemented** | 11 research fields across 3 groups; Pydantic validation; session analysis cache. |
| **Multi-Paper Comparison** | **Implemented** | Deterministic 11-field transpose across 2–5 papers; expandable source passages. |
| **Cross-Paper Q&A** | **Implemented** | Scoped Top-3 retrieval per paper; balanced selection up to 6 chunks; prompt budget preflight. |
| **Evidence Viewer & Citations** | **Implemented** | Interactive citation resolution displaying source filename, paper ID, page, chunk ID, and passage. |
| **Claim Verification** | **Implemented (Known Limitations)** | Secondary model evaluation classifying claims as `SUPPORTED`, `UNSUPPORTED`, or `INSUFFICIENT_EVIDENCE`. Subject to model false approvals/rejections. |
| **Consensus & Disagreement Synthesis** | **Implemented (Limited Validation)** | Classification logic and UI views exist; positive live multi-domain validation remains limited. |
| **Streamlit Workspace UI** | **Initial Interface Designed** | An initial functional workspace exists across 5 views (Overview, Paper analysis, Comparison, Ask papers, Consensus & disagreement); further UI refinements are currently deferred. |
| **Frontend Architecture Choice** | **Undecided** | Whether to continue developing in Streamlit or build a separate custom frontend remains undecided. |
| **Comprehensive Evaluation** | **Pending** | Phase 5B retrieval diagnostic and Phase 6E end-to-end diagnostic evaluations completed on 3-paper / 12-question suite (using the Phase 6A framework); broader capstone benchmark pending. |
| **Production Web Deployment** | **Not Implemented** | Configured and tested strictly for local workstation execution; no cloud deployment is configured. |

---

## Not Yet Implemented

The following features and milestones have not been completed:
- **Production Web Deployment**: No hosted public deployment or container service is currently configured.
- **Persistent Storage**: Vector indices and document uploads remain ephemeral and exist only during the active browser session.
- **Final Broader Evaluation**: A larger-scale empirical evaluation across diverse academic disciplines beyond the initial 12-question diagnostic dataset.
- **Independent Expert Evaluation**: Formal double-blind validation by external domain specialists.
- **Frontend Direction**: A final architectural decision between continuing in Streamlit versus building a separate frontend.

---

## Out of Scope

The following capabilities are deliberately excluded from ScholarLens and are not requirements for the system:
- **Model Fine-Tuning**: No fine-tuning has been performed; ScholarLens uses off-the-shelf instruction-tuned models via standard APIs.
- **Custom Embedding Training**: Uses pre-trained `BAAI/bge-small-en-v1.5` without task-specific tuning.
- **Autonomous Research Agents**: No unconstrained autonomous agents, recursive web-scraping loops, or automated paper discovery.
- **External Literature Scraping**: No direct integration with Google Scholar, arXiv API, or external search engines; users supply local PDFs.
- **Full OCR & Vision**: No multimodal extraction for scanned PDFs, image charts, or complex mathematical formulas.
- **Mathematical Contradiction Proofs**: The system classifies potential disagreement from bounded textual evidence, not formal logical proofs.
- **Distributed Cloud Infrastructure**: No multi-tenant cloud databases, distributed queues, or enterprise authentication layers.

---

## Known Limitations

- **Text-Based PDFs Only**: No OCR for scanned or image-only documents.
- **Prose Focus**: Tables, mathematical formulas, and visual figures are not structured or parsed.
- **Dense Retrieval Bottleneck**: Relevant passages can be missed by dense embedding search; retrieval failures were the primary cause of missed completions in diagnostic tests.
- **Geometric Distance vs. Relevance**: Chroma cosine distance orders candidates but does not provide a calibrated confidence threshold.
- **Verification Heuristics**: Automated claim verification is a model judgment and can produce false approvals or rejections.
- **Ephemeral Session Memory**: Reloading the browser wipes all loaded documents and vector indices.

For an in-depth breakdown of trade-offs and practical impacts, see [docs/limitations.md](docs/limitations.md).

---

## Detailed Documentation

- 📐 [**Architecture Guide**](docs/architecture.md) — System design, component breakdown, provenance ownership, and session lifecycle.
- 🔄 [**RAG Pipeline Deep Dive**](docs/rag-pipeline.md) — Step-by-step pipeline walkthrough, prompt budgeting, and workflow comparisons.
- 🛠️ [**Setup & Testing Guide**](docs/setup.md) — Prerequisites, environment variables, provider setup, and automated testing.
- 📊 [**Evaluation & Diagnostics**](docs/evaluation.md) — Benchmark dataset, diagnostic methodology, Phase 6E results, and error analysis.
- ⚠️ [**Limitations & Trade-offs**](docs/limitations.md) — Technical, architectural, and methodological constraints.
- 🚀 [**Deployment Considerations**](docs/deployment.md) — Resource constraints and considerations for future hosting.
