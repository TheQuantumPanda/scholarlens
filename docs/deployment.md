# Deployment Planning & Considerations

> [!NOTE]
> Production deployment is **NOT implemented**. ScholarLens is currently designed, tested, and configured strictly for local workstation execution. This document outlines architectural constraints and technical considerations for future deployment planning.

---

## Current Architecture Constraints

### 1. Local Embedding Resource Requirements
- **Local BGE-small Embedding Model**:
  ScholarLens runs `BAAI/bge-small-en-v1.5` locally in CPU memory via SentenceTransformers (`PyTorch` runtime).
- **Free-Tier Cloud RAM Limits**:
  Many free or entry-tier hosting platforms (such as Render Free, with a 512 MB RAM ceiling) will encounter Out-Of-Memory (OOM) crashes when attempting to load PyTorch and the SentenceTransformers model into memory alongside ChromaDB and Streamlit.
- **Potential Alternative (Hosted Embeddings)**:
  A future cloud deployment could offload embeddings to an external API (e.g., Jina AI Embeddings, Voyage, or Cohere). However, **no remote embedding service is currently implemented** in ScholarLens.
- **Embedding Model Migration Impact**:
  Switching from local BGE-small to a hosted embedding API would invalidate all existing vector dimensions, distance calibrations, and retrieval diagnostics, requiring a complete re-evaluation of retrieval performance.

### 2. Ephemeral In-Memory Architecture
- **In-Memory Vector Indexing**:
  ChromaDB operates entirely in transient process memory. A multi-instance cloud environment would lack shared state between user requests unless a distributed vector database is introduced (deliberately out of scope for the MVP).
- **Streamlit Session State**:
  Uploaded PDF documents and session analyses reside solely within `st.session_state`. Restarting or scaling containers clears all user data.

### 3. API Key & Secrets Management
- In any future web deployment, LLM provider credentials (`GROQ_API_KEY`) must never be exposed to the client or committed to version control.
- Keys must be injected via secure platform secret management systems (e.g., environment secrets in hosting dashboards) rather than `.env` files.

### 4. Headless Streamlit Configuration
- When deploying Streamlit to cloud environments, configuration flags such as `server.headless = true`, `server.port = 8501`, and CORS settings must be properly specified in `.streamlit/config.toml` or via environment variables.

---

## Current Recommendation

For all development, testing, and evaluation activities, run ScholarLens locally as described in [docs/setup.md](setup.md).
