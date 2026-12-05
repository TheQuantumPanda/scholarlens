# Architecture

## Current implementation (through Phase 2B)

V2 is a standalone monorepo. `backend/src/scholarlens/` is a single installable Python package exposing a FastAPI `/health` endpoint. Its `core/` subpackage has V1-preserving domain records, in-memory PDF page extraction, page-bounded word chunking, deterministic candidate filtering and prompt budgeting, grounded prompt helpers, and async provider Protocols. These primitives are not wired to an API research workflow. `frontend/` is a minimal React, TypeScript, and Vite application. Neither surface uses cloud services yet. The `supabase/` and `evaluation/` directories are placeholders with explanatory READMEs.

### Phase 2B contracts

`Embedder` distinguishes batched passage (`embed_documents`) and query (`embed_queries`) tasks plus a single `embed_query`; it exposes `model_id` for future indexing metadata. `Retriever` requires explicit `workspace_id` for global or paper-scoped queries, ascending cosine distance, pre-Top-K filtering, provenance, and an optional precomputed query vector. `LLMClient.generate` accepts messages and an optional structured-response schema asynchronously, returning raw content. Workflow-owned Pydantic schemas must validate that content and resolve all evidence references before display. These are interfaces, not provider implementations; fake-provider tests cannot certify storage isolation or provider behavior.

`assign_evidence_ids`, `format_evidence`, and `build_messages` are synchronous and preserve V1 evidence ordering and JSON separation of untrusted text. The model-specific `/no_think` directive was removed from core system instructions. The V1 `GenerationResult` and `GenerationError` shapes are retained for later workflow migration; no generation orchestration is implemented yet.

## Agreed target architecture (planned)

- Browser: React, TypeScript, Vite, Tailwind CSS, and shadcn/ui; interactive side-by-side comparison matrix, document management, research history, and provenance-preserving Markdown/JSON/CSV exports. Tailwind and shadcn/ui are deferred to the dedicated frontend phase.
- API: Python 3.11, FastAPI, Pydantic, HTTPX, and uv in one modular-monolith package. HTTPX is presently a development test dependency; Pydantic is installed transitively by FastAPI. Research logic will be framework-independent, with small provider protocols and adapters.
- Data: Supabase PostgreSQL with pgvector, authentication, and private document storage. Every workspace, paper, job, result, and export will be scoped to an authenticated owner. No schema exists yet.
- Processing: PostgreSQL-backed background jobs with frontend polling initially. Jina AI API supplies embeddings; Groq API supplies initial LLM inference. Provider credentials stay server-side.
- Retrieval: exact cosine-distance vector retrieval initially. Topic relevance ranking follows functional parity. Hybrid retrieval and verification changes require evaluation evidence.
- Hosting: Vercel frontend and Render backend, targeting zero-cost operation within then-current free-tier limits. Actual limits, sleeping behavior, quotas, and data retention need verification before deployment.

## Research contracts to preserve during migration

Application-owned paper ID, filename, page, chunk ID, and verbatim source passage must survive retrieval, generation, verification, UI display, and export. A model may reference evidence IDs but cannot create authoritative provenance. Validate structured responses strictly; reject malformed or foreign references. Verification failures and insufficient evidence must be explicit. Tenant and paper filters apply before retrieval and on every persisted read/write path.

## Boundaries and risks

- Phase 2A retains the V1 string `paper_id` and deterministic `chunk_id` format. Future persistence needs separately scoped document/workspace keys and collision-safe database primary keys; the source labels and provenance must remain inspectable. No section field is inferred.
- V1 currently uses local PDF extraction, local embeddings, transient Chroma, Streamlit session state, and provider calls. Its core should be selectively migrated behind new storage/provider boundaries, not copied wholesale.
- Exact vector search may be costly at scale; benchmark on realistic document counts before changing retrieval. Embedding model and vector dimensions must be chosen together, then recorded in migrations.
- The small V1 diagnostic showed retrieval misses and imperfect model verification; citations alone do not prove factual support. Preserve raw passage inspection and measure V2 quality before claiming improvement.
- Cloud free tiers and external provider quotas can change. Job durability, retry semantics, document deletion, and owner isolation need explicit tests before release.

## Phase 1 acceptance

Independent Git metadata with no remote; recorded V1 commit; Python 3.11 lock and passing health smoke test; frontend lock and build; safe ignore rules; no cloud provisioning or heavyweight ML runtime dependencies. Later-phase features above are excluded from this acceptance gate.
