# Setup & Testing Guide

This guide covers local installation, environment configuration, optional multimodal setup, application startup, test execution, and troubleshooting across Linux, macOS, and Windows.

---

## Prerequisites

- **Python**: `3.11` (`>=3.11, <3.12`)
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **Inference Provider**: At least one of:
  - **Groq API Key**: From [Groq Console](https://console.groq.com/) (default cloud provider; required for opt-in Groq visual Q&A).
  - **Ollama**: Running local [Ollama](https://ollama.com/) instance with `qwen3:4b` pulled locally (text-only private local workflow).
- **Git**: For cloning the repository.

---

## 1. Clone & Install Dependencies

### Core Installation (Required)
Installs the default BGE text RAG pipeline, Streamlit UI, Pydantic validation, PyMuPDF PDF parsing/rendering, and PDF/Markdown/CSV/XLSX exports:

```bash
git clone https://github.com/<your-username>/scholarlens.git
cd scholarlens
uv sync
```

### Optional Multimodal Installation (`qwen` Extra)
Adds `accelerate`, `bitsandbytes`, `qwen-vl-utils`, and `torchvision` for experimental `Qwen/Qwen3-VL-Embedding-2B` multimodal indexing and the benchmark CLI:

```bash
uv sync --extra qwen
```

---

## 2. Configure Environment Variables

Copy `.env.example` to `.env`:

**Linux / macOS:**
```bash
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

### Option A: Groq (Hosted Cloud)

```ini
SCHOLARLENS_LLM_PROVIDER=groq
GROQ_API_KEY=<your-groq-api-key>
SCHOLARLENS_GROQ_MODEL=qwen/qwen3.8-27b
SCHOLARLENS_GROQ_TIMEOUT_SECONDS=240
```

### Option B: Ollama (Local & Private, Text-Only)

Pull the local model and start Ollama:

```bash
ollama pull qwen3:4b
```

Configure `.env`:

```ini
SCHOLARLENS_LLM_PROVIDER=ollama
SCHOLARLENS_OLLAMA_BASE_URL=http://localhost:11434
SCHOLARLENS_OLLAMA_MODEL=qwen3:4b
SCHOLARLENS_OLLAMA_TIMEOUT_SECONDS=240
```

### Environment Variable Reference

| Variable | Default | Description |
| --- | --- | --- |
| `SCHOLARLENS_LLM_PROVIDER` | `groq` | Active LLM transport: `groq` or `ollama`. |
| `GROQ_API_KEY` | None | Groq API key (required when using Groq). |
| `SCHOLARLENS_GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq chat completions model identifier. |
| `SCHOLARLENS_GROQ_TIMEOUT_SECONDS` | `240` | Request timeout in seconds for Groq API calls. |
| `SCHOLARLENS_OLLAMA_BASE_URL` | `http://localhost:11434` | Base URL of local Ollama server. |
| `SCHOLARLENS_OLLAMA_MODEL` | `qwen3:4b` | Model tag on local Ollama server. |
| `SCHOLARLENS_OLLAMA_TIMEOUT_SECONDS` | `240` | Request timeout in seconds for Ollama calls. |
| `SCHOLARLENS_EMBEDDING_BACKEND` | `bge` | Default sidebar embedding backend: `bge` or `qwen`. |
| `SCHOLARLENS_BGE_MODEL` | `BAAI/bge-small-en-v1.5` | SentenceTransformers model for default text retrieval. |
| `SCHOLARLENS_QWEN_MODEL` | `Qwen/Qwen3-VL-Embedding-2B` | Optional multimodal embedding model. |
| `SCHOLARLENS_QWEN_REVISION` | `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` | Pinned Hugging Face revision for Qwen3-VL-Embedding-2B. |
| `SCHOLARLENS_QWEN_QUANTIZATION` | `auto` | Qwen runtime mode: `auto`, `4bit`, `bf16`, or `cpu`. |
| `SCHOLARLENS_QWEN_MAX_PIXELS` | `524288` | Maximum pixel budget per image passed to Qwen3-VL (`512 * 32 * 32`). |
| `SCHOLARLENS_VISUAL_RENDER_DPI` | `120` | PDF render DPI for multimodal page indexing. |
| `SCHOLARLENS_VISUAL_MAX_DIM` | `1400` | Maximum pixel edge length for multimodal page indexing. |
| `SCHOLARLENS_VQA_RENDER_DPI` | `180` | PDF render DPI for opt-in Groq VQA page images. |
| `SCHOLARLENS_VQA_MAX_DIM` | `1800` | Maximum pixel edge length for opt-in Groq VQA page images. |
| `SCHOLARLENS_ANALYSIS_MAX_EVIDENCE` | `6` | Maximum unique chunks retained per analysis group. |
| `SCHOLARLENS_ANALYSIS_PROMPT_BUDGET` | `2000` | Estimated token budget for paper analysis requests. |
| `SCHOLARLENS_CROSS_PAPER_MAX_EVIDENCE` | `6` | Maximum total evidence chunks retained for cross-paper Q&A. |
| `SCHOLARLENS_CROSS_PAPER_PROMPT_BUDGET` | `2000` | Estimated token budget for cross-paper Q&A requests. |

---

## 3. Model Downloads & Hardware Notes

- **Default BGE (`BAAI/bge-small-en-v1.5`, ~133 MB)**: Downloaded automatically into your local Hugging Face cache (`~/.cache/huggingface/hub/` on Linux/macOS, `%USERPROFILE%\.cache\huggingface\hub\` on Windows) on first PDF indexing. Runs offline on CPU thereafter.
- **Experimental Qwen (`Qwen/Qwen3-VL-Embedding-2B`)**: Downloaded only when building the experimental Qwen index or running `scripts/benchmark_multimodal.py`.
  - With `SCHOLARLENS_QWEN_QUANTIZATION=auto`: selects 4-bit NF4 on CUDA GPUs with `< 8 GiB` free VRAM, `bfloat16` on CUDA GPUs with `>= 8 GiB` free VRAM, or CPU `float32` when CUDA is unavailable.
  - Platform compatibility note: `uv.lock` resolves wheels for Linux, Windows (`win_amd64`), and macOS ARM64, while runtime verification in this project was performed on Linux (`x86_64`) with an NVIDIA GeForce RTX 4050 Laptop GPU.

---

## 4. Launch the Application

```bash
uv run streamlit run src/scholarlens/app.py
```

Open `http://localhost:8501` in your browser, upload 1–5 research PDFs in **Overview**, and explore **Paper analysis**, **Comparison**, **Ask papers**, and **Consensus & disagreement**.

---

## 5. Automated Testing & Benchmark CLI

### Regression Test Suite
Run all mocked unit and Streamlit `AppTest` tests (no API keys or Ollama daemon required):

```bash
uv run python -m unittest discover -s tests
```

Run individual test modules:

```bash
uv run python -m unittest tests/test_app.py
uv run python -m unittest tests/test_multimodal.py
uv run python -m unittest tests/test_export.py
```

### Multimodal Retrieval Benchmark CLI
Requires `uv sync --extra qwen`:

```bash
uv run python scripts/benchmark_multimodal.py path/to/paper.pdf \
  --query "What is the Transformer model architecture diagram?" \
  --top-k 5
```

Add `--with-groq-vqa` (with `GROQ_API_KEY` set) to also run Groq multimodal VQA on retrieved hits.

---

## Troubleshooting

- **Groq Rate Limits (`HTTP 429`)**: ScholarLens performs one bounded retry using the `Retry-After` header (capped at 60 s). If the limit persists, wait and retry or switch to local Ollama in the sidebar.
- **Missing Experimental Qwen Extras**: If building the Qwen index fails with `Experimental Qwen3-VL dependencies are missing`, run `uv sync --extra qwen` and restart Streamlit.
- **Ollama Model Missing (`HTTP 404`)**: Run `ollama pull qwen3:4b` (or your configured `SCHOLARLENS_OLLAMA_MODEL`).
- **Session Reset on Reload**: All uploaded PDFs, indexes, and caches live in `st.session_state` and reset on page refresh or server restart; export important outputs before closing.
