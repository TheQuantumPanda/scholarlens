# Setup & Testing Guide

This guide covers local environment setup, provider configuration, application launching, test execution, and common troubleshooting across Linux, macOS, and Windows.

---

## Prerequisites

- **Python**: 3.11 (`>=3.11, <3.12`)
- **Package Manager**: [`uv`](https://docs.astral.sh/uv/) (version 0.4+ recommended)
- **Inference Provider**: One of the following:
  - **Groq API Key**: (Default cloud option) Free or paid API key from [Groq Console](https://console.groq.com/).
  - **Ollama**: (Local option) Running [Ollama](https://ollama.ai/) instance with model `qwen3:4b` pulled locally.
- **Git**: For cloning the repository.

---

## 1. Clone & Environment Sync

Clone the repository and synchronize dependencies using `uv`:

### Linux / macOS
```bash
git clone https://github.com/TheQuantumPanda/scholarlens.git
cd scholarlens
uv sync
```

### Windows (PowerShell)
```powershell
git clone https://github.com/TheQuantumPanda/scholarlens.git
cd scholarlens
uv sync
```

`uv sync` creates a virtual environment in `.venv/` and locks all dependencies based on `pyproject.toml` and `uv.lock`.

---

## 2. Configure Environment Variables

Copy the provided template to create a `.env` file in the project root:

### Linux / macOS
```bash
cp .env.example .env
```

### Windows (PowerShell)
```powershell
Copy-Item .env.example .env
```

Edit `.env` to configure your chosen provider.

### Option A: Groq (Hosted Cloud - Recommended for Speed)

```ini
# Choose default LLM transport: groq or ollama
SCHOLARLENS_LLM_PROVIDER=groq

# Groq API configuration
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
SCHOLARLENS_GROQ_MODEL=qwen/qwen3.8-27b
SCHOLARLENS_GROQ_TIMEOUT_SECONDS=240
```

### Option B: Ollama (Fully Local & Private)

Ensure Ollama is installed and running, then pull the target model:

```bash
ollama pull qwen3:4b
```

Then configure `.env`:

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
| `GROQ_API_KEY` | None | Groq API key (required if using Groq). |
| `SCHOLARLENS_GROQ_MODEL` | `qwen/qwen3.8-27b` | Model identifier for Groq API. |
| `SCHOLARLENS_GROQ_TIMEOUT_SECONDS` | `240` | Request timeout in seconds for Groq API calls. |
| `SCHOLARLENS_OLLAMA_BASE_URL` | `http://localhost:11434` | Base URL of local Ollama server. |
| `SCHOLARLENS_OLLAMA_MODEL` | `qwen3:4b` | Model tag on local Ollama server. |
| `SCHOLARLENS_OLLAMA_TIMEOUT_SECONDS` | `240` | Request timeout in seconds for Ollama API calls. |
| `SCHOLARLENS_ANALYSIS_MAX_EVIDENCE` | `6` | Maximum unique chunks retained per analysis group. |
| `SCHOLARLENS_ANALYSIS_PROMPT_BUDGET` | `2000` | Estimated token budget for paper analysis requests. |
| `SCHOLARLENS_CROSS_PAPER_MAX_EVIDENCE` | `6` | Maximum total evidence chunks retained across papers for cross-paper Q&A. |
| `SCHOLARLENS_CROSS_PAPER_PROMPT_BUDGET` | `2000` | Estimated token budget for cross-paper Q&A requests. |

---

## 3. First Embedding Model Download

When indexing PDFs for the first time, SentenceTransformers automatically downloads the embedding model:
`BAAI/bge-small-en-v1.5` (~133MB).

- The model weights are saved in your system's default Hugging Face cache (`~/.cache/huggingface/hub/` on Linux/macOS, `%USERPROFILE%\.cache\huggingface\hub\` on Windows).
- Initial download requires internet connectivity. Once downloaded, all embeddings run completely offline on CPU.

---

## 4. Launch the Streamlit App

Start the application with:

```bash
uv run streamlit run src/scholarlens/app.py
```

The application will open in your default browser at `http://localhost:8501`.

### Workspace Workflow
1. Navigate to **Workspace** in the sidebar.
2. Upload 1 to 5 scientific research PDFs (text-based).
3. Click **Process and index PDFs**.
4. Use the navigation sidebar to explore:
   - **Overview**: Paper metadata, passage counts, and analysis progress.
   - **Paper analysis**: 11-field structured breakdown of individual papers.
   - **Comparison**: Side-by-side comparative matrix of 2–5 papers.
   - **Ask papers**: Single-question retrieval exploration and multi-paper comparative Q&A.
   - **Consensus & disagreement**: Synthesis of alignment or divergent findings across papers.

---

## 5. Running Automated Tests

Run the full test suite using Python's standard `unittest` runner via `uv`:

```bash
uv run python -m unittest discover -s tests
```

To run a specific test module (e.g., testing the application UI or retrieval):

```bash
uv run python -m unittest tests/test_app.py
uv run python -m unittest tests/test_retrieval.py
uv run python -m unittest tests/test_verification.py
```

All automated unit tests mock network calls and provider endpoints, so tests execute quickly and without requiring an API key or running Ollama server.

---

## Troubleshooting & Common Issues

### Groq Rate Limits (HTTP 429)
- **Symptom**: Error indicating rate or token quota exceeded.
- **Cause**: Groq free-tier limits vary by time and model.
- **Fix**: Wait a few minutes and retry, or switch to local Ollama via the sidebar settings expander.

### Ollama Model Missing
- **Symptom**: `404 Not Found` or model not found error when selecting Ollama.
- **Fix**: Run `ollama pull qwen3:4b` in your terminal to ensure the required model is downloaded.

### Ollama Reasoning Leaks
- **Note**: Certain Ollama releases leak internal `<think>` blocks into the response content when `think: false` is set. ScholarLens handles this by using `/no_think` in the system instructions and extracting only clean message content.

### In-Memory Index Reset
- **Symptom**: Previous questions and answers disappeared after browser reload.
- **Behavior**: This is intentional. The ChromaDB vector store and session analyses are kept in memory (`st.session_state`) and are cleared upon page refresh or process restart.
