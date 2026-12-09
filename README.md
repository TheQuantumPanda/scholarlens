<p align="center">
  <img src="assets/scholarlens-header.svg" alt="ScholarLens · Evidence-Grounded Multi-Paper Research Synthesis" width="850">
</p>

<p align="center">
  <strong>An evidence-grounded research workspace for analyzing, comparing, and synthesizing scientific papers—with inspectable provenance.</strong>
</p>

# ScholarLens (V1)

ScholarLens is an evidence-grounded, multi-paper research analysis and synthesis system. It provides an in-memory Streamlit workspace where researchers can ingest scientific PDFs, run semantic or experimental multimodal retrieval across documents, extract 11-field structured paper analyses, construct side-by-side comparative matrices, synthesize cross-paper Q&A and consensus/disagreement findings, inspect verbatim source passages and retrieved page images, and export cited reports.

Unlike conventional conversational PDF chatbots that blend parametric memory with retrieved snippets, ScholarLens enforces **application-owned provenance**, isolates untrusted document text inside structured JSON boundaries, applies **automated claim verification** on structured cross-paper and synthesis workflows, and **abstains explicitly** when retrieved evidence is insufficient.

---

## Implemented Features

- **PDF Ingestion & Page-Bounded Chunking**: Extracts embedded page text locally with PyMuPDF (`fitz`/`pymupdf`) and splits text into page-bounded sliding windows (default 250 words, 30-word overlap) so every chunk maps unambiguously to a single PDF page.
- **Individual Paper Analysis**: Extracts 11 standardized research fields across three logical groups (*Research framing*, *Technical approach*, and *Evaluation & outcomes*) using three batched schema-constrained LLM calls per paper.
- **Deterministic Cross-Paper Comparison**: Transposes 2–5 completed `PaperAnalysis` records into an 11-field side-by-side comparison matrix without redundant LLM calls, backed by an input-keyed session analysis cache.
- **Evidence-Grounded Q&A**:
  - **Single-Query Workspace Q&A**: Retrieves Top-K evidence globally across indexed papers and generates citation-backed answers (`[E#]`).
  - **Cross-Paper Comparative Q&A**: Retrieves up to Top-3 candidate passages per selected paper (2–5 papers), filters obvious captions/references, balances paper representation within a 2,000-token estimated prompt budget (up to 6 chunks), and synthesizes verified paper positions.
- **Consensus & Potential Disagreement Synthesis**: Compares retained evidence across 2–5 selected papers to classify findings as `CONSENSUS`, `POTENTIAL_DISAGREEMENT`, or `INSUFFICIENT_EVIDENCE`, surfacing contextual differences (`dataset`, `experimental setting`, `metric`, `task`, `baseline`, `method or version`, `scope`).
- **Text Claim Verification**: Audits generated cross-paper and synthesis claims against only their cited passages via a secondary LLM verification call (`SUPPORTED`, `UNSUPPORTED`, `INSUFFICIENT_EVIDENCE`) plus deterministic local checks for uncertainty, proposal-vs-implementation, temporal, causality, and scope inflation.
- **BGE Text Embeddings (Default)**: Local 384-dimensional dense text embeddings via `BAAI/bge-small-en-v1.5` (`SentenceTransformers`) and an ephemeral in-memory ChromaDB collection.
- **Experimental Qwen3-VL Multimodal Embeddings**: Optional separate multimodal index powered by `Qwen/Qwen3-VL-Embedding-2B` (2048 dimensions) that indexes both text chunks and rendered PDF page images into an isolated ChromaDB collection with modality-balanced retrieval.
- **Visual Evidence Retrieval**: Renders PDF pages locally as bounded PNG images (`120` DPI / `1400` px default for indexing; `180` DPI / `1800` px for visual Q&A) and renders retrieved `[V#]` page images directly in the **Ask papers** evidence viewer.
- **Opt-In Groq Visual Question Answering (VQA)**: When the experimental Qwen backend and Groq provider are active, users can explicitly opt into sending up to 2 retrieved `[V#]` page images alongside `[E#]` text passages for multimodal answering, with automatic fallback to text-only generation on vision errors or when using Ollama.
- **Inspectable Provenance & Evidence Viewer**: Displays original PDF filename, canonical paper ID, page number, chunk or visual ID, cosine distance, verification status badge, and verbatim text/page image for every claim.
- **Multi-Format Exports**: LLM-free export utilities generating **PDF**, **Markdown**, **CSV** (formula-injection hardened), and multi-sheet **XLSX** (`openpyxl`) outputs for individual analyses, comparison matrices, Q&A answers, retrieved evidence, indexed passages, cross-paper synthesis, consensus synthesis, and complete session reports.

---

## Architecture

ScholarLens separates local deterministic ingestion, indexing, and provenance resolution from external/local LLM inference, and isolates the **default BGE text workflow** from the **experimental Qwen3-VL multimodal workflow**.

```mermaid
flowchart TD
    subgraph Local["1. Local Ingestion & Rendering (PyMuPDF)"]
        PDF["Uploaded PDFs (1–5)"] --> TextExt["Page Text Extraction (pdf.py)"]
        TextExt --> Chunk["Page-Bounded Chunking (chunking.py)<br/>250w / 30w overlap"]
        PDF -. "Experimental multimodal only" .-> PageRender["PDF Page Rendering (pdf.py)<br/>PNG @ 120 DPI / max 1400px"]
    end

    subgraph Indexing["2. Local Vector Indexing (Ephemeral ChromaDB)"]
        direction LR
        subgraph DefaultIndex["Default Text Workflow"]
            Chunk --> BGE["BAAI/bge-small-en-v1.5<br/>(384-d, CPU/GPU)"]
            BGE --> TextDB[("SemanticRetriever<br/>ChromaDB Cosine")]
        end
        subgraph ExpIndex["Experimental Multimodal Workflow"]
            Chunk -.-> Qwen["Qwen3-VL-Embedding-2B<br/>(2048-d, 4-bit / bf16 / CPU)"]
            PageRender -.-> Qwen
            Qwen -.-> MMDB[("MultimodalRetriever<br/>Separate ChromaDB Cosine")]
            MMDB -.-> Balance["Modality Balancing<br/>Reserves up to 2 [V#] slots"]
        end
    end

    subgraph Workflows["3. Research & Synthesis Workflows (Text-Grounded Core)"]
        TextDB --> W1["11-Field Paper Analysis (3 grouped calls)"]
        TextDB --> W2["Comparison Matrix (deterministic transpose)"]
        TextDB --> W3["Cross-Paper Q&A (top-3/paper, 2k token budget)"]
        TextDB --> W4["Consensus & Disagreement Synthesis"]
        TextDB --> W5["Single-Query Q&A ([E#])"]
        MMDB -. "query_paper text-only" .-> W1
        MMDB -. "query_paper text-only" .-> W3
        MMDB -. "query_paper text-only" .-> W4
        Balance -. "Text [E#] + Visual [V#]" .-> W5
    end

    subgraph Providers["4. LLM Provider & Verification Boundary"]
        Router{"LLM Router (generation.py)"}
        Groq["Groq Cloud API<br/>Text + Opt-In VQA (max 2 images)"]
        Ollama["Local Ollama<br/>Text-Only (/api/chat)"]
        Router --> Groq
        Router --> Ollama
        W1 --> Router
        W3 --> Router
        W4 --> Router
        W5 --> Router
        W3 --> Verifier["Text Claim Verifier (verification.py)<br/>LLM audit + local qualifier rules"]
        W4 --> Verifier
        Verifier --> Router
    end

    subgraph Output["5. Provenance UI & Exports"]
        W1 & W2 & W5 & Verifier --> UI["Streamlit Workspace (app.py, ui.py)<br/>+ Evidence Viewer (evidence_view.py)"]
        UI --> Export["LLM-Free Exports (export.py)<br/>PDF · Markdown · CSV · XLSX"]
    end
```

### Default vs. Experimental Workflow Boundary

- **Default Text Workflow (`bge`)**: Uses `SemanticRetriever` with `BAAI/bge-small-en-v1.5`. All five workspace sections (*Overview*, *Paper analysis*, *Comparison*, *Ask papers*, *Consensus & disagreement*) run exclusively over text chunks.
- **Experimental Multimodal Workflow (`qwen`)**: Switching to Qwen in the sidebar preserves your existing BGE index untouched and lets you build a separate `MultimodalRetriever` index (`text` chunks + `page_image` renders).
  - In **Ask papers** (single-query mode), `MultimodalRetriever.query()` balances text (`[E#]`) and visual page (`[V#]`) results. Enabling **Groq visual Q&A** sends up to 2 higher-resolution (`180` DPI) page images to Groq.
  - Structured **Paper analysis**, **Comparison**, **Cross-paper Q&A**, and **Consensus & disagreement** continue to call `query_paper(..., content_types=("text",))` so structured extraction and text verification never receive unverified image inputs.

For deeper module and pipeline details, see [docs/architecture.md](docs/architecture.md) and [docs/rag-pipeline.md](docs/rag-pipeline.md).

---

## Technology Stack

| Component | Technology / Model | Purpose in ScholarLens V1 |
| --- | --- | --- |
| **Workspace UI** | `streamlit >= 1.64.0` | Multi-view web workspace, reactive `st.session_state`, file upload, and download popovers. |
| **PDF Parsing & Rendering** | `pymupdf >= 1.28.2` | Local page text extraction, PNG page rendering for multimodal retrieval/VQA, and HTML-to-PDF export rendering. |
| **Default Text Embeddings** | `sentence-transformers >= 6.1.0` (`BAAI/bge-small-en-v1.5`) | Local 384-dimensional dense passage and query embeddings. |
| **Experimental Multimodal Embeddings** | Optional `[qwen]` extra (`accelerate`, `bitsandbytes`, `qwen-vl-utils`, `torchvision`) + `Qwen/Qwen3-VL-Embedding-2B` | Local 2048-dimensional joint text + PDF page-image embeddings (optional). |
| **Vector Store** | `chromadb >= 1.5.9` | Ephemeral in-memory vector collections (`EphemeralClient`) with cosine distance and metadata filtering. |
| **Schema Validation** | `pydantic >= 2.13.5, <3` | Strict JSON schema validation (`extra="forbid"`, `strict=True`) for analysis, cross-paper Q&A, synthesis, and verification. |
| **Spreadsheet Export** | `openpyxl >= 3.1.5` | Multi-sheet `.xlsx` comparison matrix and evidence provenance workbooks. |
| **Configuration** | `python-dotenv >= 1.1.1, <2` | Loads `.env` defaults without overriding process environment variables. |
| **Cloud LLM Transport** | Groq Chat Completions API (`qwen/qwen3.8-27b` default) | Hosted OpenAI-compatible text and opt-in multimodal VQA transport via Python `urllib`. |
| **Local LLM Transport** | Ollama HTTP API (`qwen3:4b` default) | Local private text-only generation and verification via `/api/chat`. |
| **Environment Management** | `uv` (`uv_build`) | Reproducible Python 3.11 dependency locking (`pyproject.toml` + `uv.lock`). |

---

## Installation

### Prerequisites

- **Python**: `3.11` (`>=3.11, <3.12`)
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **LLM Provider** (at least one):
  - **Groq API key** from [Groq Console](https://console.groq.com/) (default cloud provider; required for Groq VQA), **or**
  - **Local Ollama** from [ollama.com](https://ollama.com/) with a local model such as `qwen3:4b`.

### 1. Install `uv` (if not installed)

**Linux / macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone and Install Dependencies

**Required core installation** (default BGE text pipeline, Streamlit UI, verification, and all export formats):

```bash
git clone https://github.com/<your-username>/scholarlens.git
cd scholarlens
uv sync
```

**Optional multimodal installation** (adds `accelerate`, `bitsandbytes`, `qwen-vl-utils`, and `torchvision` for experimental `Qwen3-VL-Embedding-2B` indexing and benchmarking):

```bash
uv sync --extra qwen
```

### 3. Configure Environment Variables

**Linux / macOS:**
```bash
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

Edit `.env` to configure your provider:

- **Groq (default):** Set `SCHOLARLENS_LLM_PROVIDER=groq` and `GROQ_API_KEY=<your-groq-key>`.
- **Ollama (local/offline):** Install Ollama, pull the model (`ollama pull qwen3:4b`), and set `SCHOLARLENS_LLM_PROVIDER=ollama`.

See [docs/setup.md](docs/setup.md) for the complete environment variable reference.

### 4. Model Downloads

Models are downloaded automatically from Hugging Face on first use (unless pre-cached offline):

- **Required for default workflow**: `BAAI/bge-small-en-v1.5` (~133 MB), downloaded automatically the first time you index PDFs.
- **Optional for experimental multimodal workflow**: `Qwen/Qwen3-VL-Embedding-2B` (pinned revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`), downloaded only when you click **Build experimental Qwen multimodal index** or run `scripts/benchmark_multimodal.py`.

### 5. Hardware Recommendations (CUDA vs. CPU)

- **Default BGE text workflow**: Runs comfortably on a standard CPU without a dedicated GPU.
- **Experimental Qwen3-VL-2B workflow**:
  - `SCHOLARLENS_QWEN_QUANTIZATION=auto` (default) inspects available CUDA memory:
    - `< 8 GiB` free VRAM: selects **4-bit NF4** via `bitsandbytes` (verified on an NVIDIA GeForce RTX 4050 Laptop GPU).
    - `>= 8 GiB` free VRAM: selects **bfloat16** on CUDA.
    - No CUDA / `SCHOLARLENS_QWEN_QUANTIZATION=cpu`: falls back to **CPU `float32`** automatically.
  - CPU `float32` inference for a 2B vision-language model is substantially slower and more memory-intensive than CUDA.
  - **Platform verification note**: `uv.lock` resolves wheels for Linux, Windows (`win_amd64`), and macOS ARM64, and path handling uses `pathlib`; however, runtime execution in this repository was directly verified on **Linux (`x86_64`) with CUDA**, while Windows, macOS, and CPU-only Qwen execution were not directly benchmarked.

### 6. Start the Application

```bash
uv run streamlit run src/scholarlens/app.py
```

Open `http://localhost:8501` in your browser.

---

## Usage

1. **Upload & Index Papers**: In **Overview**, upload 1 to 5 text-based research PDFs. ScholarLens automatically extracts text, builds page-bounded chunks, embeds them with `BAAI/bge-small-en-v1.5`, and creates the in-memory index.
2. **Generate Paper Analyses**: Open **Paper analysis**, choose a paper, and click **Analyze selected paper** to extract 11 structured fields with verification statuses and source passages.
3. **Compare Multiple Papers**: Open **Comparison**, select 2–5 indexed papers, click **Analyze selected papers** (reusing cached analyses), and click **Build / show comparison matrix**. Use **Enlarge table** for a full-width modal view or inspect any field's passages below the matrix.
4. **Ask Research Questions**: Open **Ask papers** to run global single-query Q&A (or retrieve evidence without generating an answer), or expand **Ask across selected papers** for verified multi-paper comparative Q&A across 2–5 selected papers.
5. **Analyze Consensus & Disagreement**: Open **Consensus & disagreement**, select 2–5 papers, enter a topic or finding, and inspect `CONSENSUS` / `POTENTIAL_DISAGREEMENT` / `INSUFFICIENT_EVIDENCE` classifications alongside context notes.
6. **Inspect Supporting Evidence**: Expand **View evidence** under any claim (or inspect the **Retrieved evidence** cards) to check exact filenames, paper IDs, page numbers, chunk/visual IDs, cosine distances, and verbatim passages or page renders.
7. **Switch Embedding Backends & Build Experimental Qwen Index**: In the sidebar **Provider and indexing settings** expander, switch **Embedding backend** to **Experimental · Qwen3-VL-2B (multimodal)** and click **Build experimental Qwen multimodal index**. Your BGE index remains preserved in session state so you can switch back non-destructively.
8. **Enable Groq Visual Q&A (Opt-In)**: With the Qwen backend active and **LLM provider** set to **Groq**, check **Enable Groq visual Q&A** in **Ask papers** before submitting a query to include up to 2 retrieved `[V#]` PDF page images in the request.
9. **Download Generated Outputs**: Use the **Export** / **Export analysis** / **Export matrix** / **Export answer** / **Export synthesis** / **Export evidence** popovers across views to download PDF, Markdown, CSV, or XLSX files (including a combined **Session report** from **Overview**).

---

## Privacy & Data Handling

- **Local Execution**: PDF text extraction, chunking, PDF page image rendering, `BAAI/bge-small-en-v1.5` and `Qwen3-VL-Embedding-2B` embeddings, ChromaDB vector indexing, deterministic comparison matrix construction, citation resolution, and all file exports run **entirely locally** in memory. No persistent vector database or server-side document storage is maintained.
- **What Is Sent to Groq**: When `Groq` is selected as the LLM provider, ScholarLens sends only the user query, structured prompt instructions/schemas, and the selected retrieved text passages (`[E#]`) to `https://api.groq.com/openai/v1/chat/completions`—not entire uploaded PDF files.
- **Explicit Opt-In for Visual Q&A**: PDF page images are **never** sent externally by default. Visual Q&A requires both selecting Groq and explicitly checking **Enable Groq visual Q&A**, which transmits at most 2 retrieved page PNGs (`[V1]`, `[V2]`) per query.
- **Local Ollama Workflow**: When `Ollama` is selected, text prompts and retrieved passages are sent only to your local Ollama server (`http://localhost:11434` by default). The V1 Ollama workflow is strictly text-only: rendered PDF page images stay local and are never transmitted.

---

## Testing and Evaluation

### Automated Regression Suite

Run the full mocked unit and Streamlit `AppTest` suite (no API keys or running Ollama server required):

```bash
uv run python -m unittest discover -s tests
```

- **Verified result**: `379` tests passing (`OK`) after final V1 publication-preparation changes.

### Reproducible Multimodal Benchmark CLI

Compare BGE-small text retrieval against Qwen3-VL-Embedding-2B multimodal retrieval (and optionally Groq VQA) on local PDFs:

```bash
uv run python scripts/benchmark_multimodal.py path/to/paper.pdf \
  --query "What is the Transformer model architecture diagram?" \
  --query "What BLEU scores does the Transformer achieve on WMT 2014 English-to-German?" \
  --top-k 5
```

Pass `--with-groq-vqa` to also evaluate Groq multimodal answer generation on retrieved hits.

### Verified Retrieval & Diagnostic Results

1. **Phase 5B / Phase 6E Text RAG Diagnostic Evaluation** (3 RAG papers, 12-question reference suite in [tests/fixtures/phase6a_end_to_end_reference.json](tests/fixtures/phase6a_end_to_end_reference.json); full details in [docs/evaluation.md](docs/evaluation.md)):
   - **Answerable Question Completion**: `2 / 8` (`25.0%`)
   - **Correct Abstention Rate**: `4 / 4` (`100.0%`)
   - **Expected-Paper Retrieval Coverage**: `9 / 22` (`40.9%`)
   - **Retrieval Failure Rate**: `6 / 8` (`75.0%`)
   - **Unsupported-Claim Escape Rate**: `1 / 3` (`33.3%`)
2. **Verified Multimodal Benchmark CLI Execution** (`scripts/benchmark_multimodal.py` on `1706.03762v7.pdf` — 15 pages, 35 text chunks, 15 rendered pages at 120 DPI; Linux `x86_64`, NVIDIA GeForce RTX 4050 Laptop GPU with automatic 4-bit NF4 quantization):
   - **PDF extraction & rendering**: `0.70s`
   - **BGE-small**: indexed in `5.15s`; query latency `45.7ms` and `8.1ms`
   - **Qwen3-VL-2B**: indexed in `11.34s`; query latency `49.4ms` and `44.0ms`
   - **Observed retrieval behavior**: Text chunk cosine distances (`0.2502–0.3856`) were lower than matching `page_image` distances (`0.3581–0.4359`) for the same relevant pages (`p3` architecture diagram, `p8` BLEU table), illustrating the text-vs-image distance gap that `MultimodalRetriever` modality balancing mitigates.

> [!NOTE]
> Diagnostic evaluations above reflect small-sample development checks rather than comprehensive cross-domain benchmarks. No saved seven-question multimodal benchmark log is stored in this repository; users should evaluate retrieval quality on their own target PDFs with `scripts/benchmark_multimodal.py`.

### Known Experimental Failure Cases

- **Dense retrieval misses on exact terms/acronyms**: Accounted for `6 / 8` (`75.0%`) missed answerable questions in the Phase 6E diagnostic suite because no lexical (BM25) or reranking stage is present.
- **Text-vs-image cosine distance gap**: Without modality balancing (`balance_modalities=True`), text chunks systematically outscore full-page images in cosine space and crowd out relevant figures/tables.
- **Automated verifier escapes**: `1 / 3` audited unsupported claims escaped secondary LLM verification in Phase 6E diagnostics, confirming that human inspection of raw passages remains necessary.

---

## Known Limitations

- **Visual Claims Are Not Independently Verified**: Claims citing `[V#]` page images in Groq VQA bypass V1's text-only claim verifier (`verify_claims`) and are explicitly flagged with a verification warning in the UI and exports.
- **Numerical Table & Chart Interpretation Errors**: VQA on dense tables or small figure labels can misread or miss values, and prose-extracted tables often lose row/column alignment.
- **Visual Citations Can Be Imprecise**: Page-level `[V#]` citations point to an entire PDF page rather than a cropped figure/table bounding box and can occasionally reference the wrong page.
- **Full-Page Visual Embedding Retrieval Limits**: Embedding whole rendered pages dilutes small figures or multi-column tables compared to fine-grained region embeddings.
- **Structured Workflows Remain Text-Based**: Individual paper analysis, comparison matrix generation, cross-paper Q&A, and consensus synthesis operate solely on extracted text chunks (`content_types=("text",)`).
- **Text-Based PDFs Only (No OCR)**: Scanned or image-only PDFs produce zero text chunks in the default text pipeline.
- **Groq API Rate Limits & Hardware Variance**: Groq free-tier quotas can trigger HTTP 429 limits (handled with one bounded retry up to 60 s), and Qwen3-VL-2B indexing latency depends heavily on GPU availability.
- **Ephemeral State & Single-Turn Q&A**: There is no persistent multi-turn conversation history, and refreshing the browser or restarting Streamlit clears all uploaded papers, vector indices, and cached results.

For a complete breakdown, see [docs/limitations.md](docs/limitations.md).

---

## Future Work

- Hybrid lexical (BM25) + dense retrieval and cross-encoder reranking to reduce retrieval misses on specialized terminology.
- Figure-, table-, and region-level visual cropping/indexing instead of whole-page embeddings.
- Independent multimodal claim verification for visually grounded `[V#]` statements.
- Persistent workspace storage and multi-turn conversational follow-ups with provenance tracking.
- Expanded empirical evaluation across broader multi-domain scientific corpora.

---

## Detailed Documentation

- [Architecture Guide](docs/architecture.md) — System design, module boundaries, provenance ownership, and session lifecycle.
- [RAG Pipeline Deep Dive](docs/rag-pipeline.md) — Step-by-step text and experimental multimodal retrieval, budgeting, and verification details.
- [Setup & Testing Guide](docs/setup.md) — Cross-platform installation, environment variables, model setup, and test commands.
- [Evaluation & Diagnostics](docs/evaluation.md) — Phase 5B/6E diagnostic methodology, results, and multimodal benchmark CLI usage.
- [Limitations & Trade-offs](docs/limitations.md) — Technical, retrieval, verification, multimodal, and state constraints.
- [Deployment Considerations](docs/deployment.md) — Resource and security constraints for any future hosted deployment.
