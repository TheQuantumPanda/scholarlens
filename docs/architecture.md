# Architecture

## Current implementation and Phase 3C synthetic checks

V2 is a standalone monorepo. `backend/src/scholarlens/` is a single installable Python package exposing a FastAPI `/health` endpoint. Its `core/` subpackage has V1-preserving domain and ingestion logic, deterministic filtering and budgeting, grounded prompt helpers, async provider Protocols, structured paper analysis, deterministic comparison, cross-paper Q&A, claim verification, synthesis, and evidence resolution. These workflows run with injected providers but are not exposed through the API. `frontend/` remains a minimal React, TypeScript, and Vite shell. Jina and Groq adapters have passed mocked tests and limited synthetic live checks, but neither provider nor a database is connected to the API.

### Phase 4B local document processing disposition

Docling Slim 2.156.0 is provisionally accepted as the local document-structure layer after partial-feasibility CPU testing. PyMuPDF remains the original-source access, baseline extraction and rendering component, subject to redistribution licensing review. This is not production ingestion integration. CPU execution was demonstrated as feasible; optional GPU acceleration remains part of the intended hardware-aware architecture and is untested. Table structure and model-predicted bounding boxes remain imperfect. Production ingestion must preserve original evidence, validate provenance and source coordinates, and represent incomplete evidence explicitly. Phase 4B's retrospective exploratory evaluation is not a rigorous independent accuracy benchmark; comprehensive extraction evaluation is deferred to the formal evaluation phase. See [the Phase 4B report](phase4b-experimental-report.md).

### Phase 4C local embedding disposition

Phase 4C retains **PARTIAL_FEASIBILITY_SUCCESS**. Provisionally adopt `Qwen/Qwen3-VL-Embedding-2B` at revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` as the primary local embedding model. In the isolated experiment, CUDA bitsandbytes NF4 with double quantization, BF16 compute and SDPA completed the 34-object retrieval trial; a separate bounded Linux CPU NF4/Float32 smoke test loaded and encoded one text and one image. These are distinct embedding identities. Neither path is integrated into the production backend, and CPU supervision was sampled rather than a hard memory limit.

All nine tested representation/ranking configurations reached the same 11/12 top-five success; the narrowly judged cross-paper question failed. Combined image-text embedding and text-first balanced ranking remain candidates, not fixed production policies. The frozen ResNet Table 2 record has an incorrect Figure 4 caption association that contaminated its text-only and combined representations; quarantine it from production reuse. Future storage must persist and verify identity with each vector rather than trust caller-supplied strings. Official embedding-specific preprocessing and pooling equivalence, full CPU retrieval throughput and Windows/macOS execution remain unverified. Defer BGE-small plus SigLIP 2 unless a material portability or performance requirement fails. Phase 5C will evaluate query-aware, paper-aware and cross-paper retrieval. Phase 4D desktop packaging feasibility is next. See [the Phase 4C report](phase4c-experimental-report.md).

### Phase 3B generation boundary

`adapters/groq.py` implements `LLMClient` with async HTTPX. It sends the existing ordered core messages, disables tools and streaming, returns only final assistant content, and validates the response envelope before core parsing. The original Pydantic schemas, citation checks and verifier remain authoritative. The default `schema_aware` policy uses plain text without a schema and strict JSON schema mode for all existing structured workflows. For the three grouped-analysis schemas only, it omits the known provider-unsupported regex from a copied schema while core Pydantic still enforces it. `model_id` remains the actual model name for historical prompt accounting. The in-memory paper-analysis cache key separately includes the adapter's generation configuration identity with lossless float formatting. Mocked workflow tests do not establish live Groq acceptance or quality. See [adapter details](groq-generation-adapter.md).

### Phase 3A embedding boundary

`adapters/jina.py` implements the existing `Embedder` Protocol with async HTTPX. Its default text candidate is v5-text-small at 512 dimensions; v3 remains explicitly supported. Passage and query tasks are separate; sequential batches preserve input order through response indices. Its compatibility `model_id` encodes Jina, exact model, dimensions, float format, normalization, no truncation, and the v3-only no-late-chunking field. The current core compares this identity with a retriever's `embedding_model_id` before reusing query vectors. A limited synthetic live check observed normalized 512-dimensional vectors and a relevant-over-unrelated sanity ranking; it is not retrieval-quality evidence. A real retriever and persistence layer must store and enforce the same identity and dimension before cosine search; switching v3 to v5 requires re-embedding and a separate index. See [adapter details](jina-embedding-adapter.md).

### Phase 2E offline evaluation and question answering

`scholarlens.evaluation` holds V1's strict reference/run schemas, hashed fixture loading, observation diagnosis, and numerator/denominator metric aggregation. `scholarlens.retrieval_evaluation` holds the pure Phase 5B judged-window scoring function. Neither is imported by the API or research core. Original reference fixtures live in `evaluation/fixtures/`, and `evaluation/scripts/report_phase6a.py` reports recorded runs. A reference fixture does not itself contain a measured V2 model run.

`core.qa` adapts V1's plain grounded question flow to async ports. Retrieval uses an explicit workspace and optional paper scope, a query-mode embedding, Top-K, and an immutable source snapshot. Generation skips the provider when no evidence exists. V1 returned unverified raw answer text; this path therefore makes no verification or academic-support claim. The V1 form's default query covered the indexed workspace despite its single-query presentation.

The original Phase 5B live retrieval script depended on local BGE, Chroma, a cross encoder, and private PDF access. Its pure judged scoring was recovered, while running that historical strategy comparison requires a future separately approved evaluation environment. Phase 2E adds no production dependency.

### Phase 2D workflow boundary

Cross-paper retrieval embeds a question once, reuses that query vector across selected papers, and calls the async retriever with explicit workspace/paper scope and Top-3. It retains V1 candidate deduplication, junk filtering, rank/distance ordering, intact-chunk budgeting, and two-paper pair fallback. Generation and verification use the async `LLMClient`; pure prompt construction, schema validation, alias/evidence mapping, heuristic checks, and evidence resolution stay synchronous. No Protocol signature changed.

Cross-paper results retain structured response and verification decisions beside V1-compatible Markdown text. The Markdown renderer is a compatibility and regression helper, not an API or frontend surface; the future UI must render from validated structured results and application-owned evidence. A malformed or incomplete verifier response raises a generic error, and no verified answer is returned. Unsupported Q&A claims are withheld from the answer yet remain inspectable with status and original passages in evidence views. Synthesis retains V1's conservative post-verification downgrades. The RAG-specific local scope heuristics remain in `verification.py` for benchmark regression compatibility; broader-domain evaluation is required before changing them.

Phase 3C.2c verification requests use a closed, request-specific strict schema with every application-owned claim key required. The core maps a complete keyed response back into the existing decision contract and retains its own exact-key and fail-closed checks. Live Qwen requests accepted this schema for the saved four-claim cross-paper response and for the explicit verification fixture; all expected decisions passed. An earlier incomplete response remains rejected by offline regression. Synthesis verification in that run was provider-rejected without retained HTTP status or provider cause. A separate fresh synthesis plus dependent verification later passed on the synthetic corpus, but its context note over-listed differences. These checks do not semantically validate context relationships or establish real-paper performance.

The V1 cross-paper and synthesis budget envelope remains distinct from grouped paper analysis: both serialize the two historical provider payload shapes, charge the larger whole payload at 6 UTF-8 bytes/token with 1.60 headroom, and keep their separate response schemas and validation rules. The deterministic payload shapes are isolated in `scholarlens/compat_payload.py`; this module contains no transport or credentials. Revalidate accounting against real adapters before replacing it.

### Phase 2C workflow boundary

`prepare_query_vectors(embedder)` makes one query-mode batch for the 11 ordered field queries. The returned operation-scoped `AnalysisQueryVectors` records the embedding model, ordered query strings, and vectors. `analyze_paper` validates their count, order, shape, finite values, and model identity against the embedder and retriever before making 11 async workspace- and paper-scoped retrieval calls. `analyze_papers_with_providers` lazily prepares the vectors once and reuses them across uncached papers; an all-cached run makes no embedding request. A caller may pass prepared vectors to individual analyses. No persistent cache is created. The retriever adapter must still enforce the requested workspace and paper; fake tests cannot establish database isolation.

Pure evidence selection, prompt assembly, Pydantic parsing, citation resolution, budget estimation, and matrix transposition remain synchronous. `extract_group`, `extract_grouped`, `analyze_paper`, and `analyze_selected_papers` await external I/O. The selected-paper orchestrator preserves completed analyses if another paper fails and reports progress; it builds no matrix until at least two analyses succeed. Cache keys retain the V1 index signature, provider/model, and analysis configuration, and now explicitly include workspace and embedding model to prevent incompatible reuse. These are in-memory keys, not a production database cache.

### Phase 2B contracts

`Embedder` distinguishes batched passage (`embed_documents`) and query (`embed_queries`) tasks plus a single `embed_query`; it exposes `model_id` for indexing metadata. `Retriever` requires explicit `workspace_id` for global or paper-scoped queries, ascending cosine distance, pre-Top-K filtering, provenance, and an optional precomputed query vector. `LLMClient.generate` accepts messages and an optional structured-response schema asynchronously, returning raw content. Workflow-owned Pydantic schemas must validate that content and resolve all evidence references before display. Jina now implements only the embedding side; fake-provider and mocked-HTTP tests cannot certify storage isolation or live provider behavior.

`assign_evidence_ids`, `format_evidence`, and `build_messages` are synchronous and preserve V1 evidence ordering and JSON separation of untrusted text. The model-specific `/no_think` directive was removed from core system instructions. The V1 `GenerationResult` and `GenerationError` shapes remain available; Phase 2C and 2D added workflow orchestration above these contracts.

## Previously proposed cloud-first target (superseded as primary direction)

The following cloud deployment and infrastructure choices record an earlier plan. They are not implemented, and they are no longer the primary product assumptions. Do not remove the existing adapters or create infrastructure as part of this documentation update.

- Browser: React, TypeScript, Vite, Tailwind CSS, and shadcn/ui; interactive side-by-side comparison matrix, document management, research history, and provenance-preserving Markdown/JSON/CSV exports. Tailwind and shadcn/ui are deferred to the dedicated frontend phase.
- API: Python 3.11, FastAPI, Pydantic, HTTPX, and uv in one modular-monolith package. HTTPX and Pydantic are direct production dependencies. Research logic remains framework-independent, with small provider protocols and adapters.
- Data: Supabase PostgreSQL with pgvector, authentication, and private document storage. Every workspace, paper, job, result, and export will be scoped to an authenticated owner. No schema exists yet.
- Processing: PostgreSQL-backed background jobs with frontend polling initially. Jina AI API supplies embeddings; Groq API supplies initial LLM inference. Provider credentials stay server-side.
- Retrieval: exact cosine-distance vector retrieval initially. Topic relevance ranking follows functional parity. Hybrid retrieval and verification changes require evaluation evidence.
- Future research direction, after frontend and downloads/exports: consider multimodal PDF, figure and flowchart embeddings, visual reasoning, v5-omni-small, and possible LangGraph orchestration. None is implemented; no text-vector compatibility with omni is assumed.
- Hosting: Vercel frontend and Render backend, targeting zero-cost operation within then-current free-tier limits. Actual limits, sleeping behavior, quotas, and data retention need verification before deployment.

## Current product direction under review (not implemented)

The primary product direction is local-first: users retain local control of documents, derived data, and workspace storage; document understanding and multimodal embeddings/retrieval run locally; Groq is used only for explicitly authorized selected evidence; and no local generative LLM is required. The intended user experience is an installable cross-platform desktop application. Existing FastAPI, React, research-core contracts, provider ports, Groq adapter, and evaluation tooling should be preserved. The Jina cloud adapter may remain available but inactive in the primary local path. Earlier Supabase, Vercel, and Render assumptions are superseded for the primary product; no existing infrastructure is provisioned or removed here.

Docling alongside the existing PyMuPDF extraction, local ChromaDB with SQLite and filesystem-backed source documents, and Tauri 2 with a managed Python backend remain candidate integration components. Pinned quantized Qwen3-VL-Embedding-2B is provisionally adopted for local embeddings after Phase 4C; BGE-small plus SigLIP 2 is deferred unless a material portability or performance requirement fails. These choices are not implemented production features.

The working workload target remains at most five PDFs, desirable end-to-end analysis in 7–8 minutes, and under ten minutes under normal conditions. These are targets to measure, not guarantees, and must be rebaselined for local multimodal processing. Preserve original provenance, quota-aware external requests, and resumable intermediate state in future design work.

## Research contracts to preserve during migration

Application-owned paper ID, filename, page, chunk ID, and verbatim source passage must survive retrieval, generation, verification, UI display, and export. A model may reference evidence IDs but cannot create authoritative provenance. Validate structured responses strictly; reject malformed or foreign references. Verification failures and insufficient evidence must be explicit. Tenant and paper filters apply before retrieval and on every persisted read/write path.

## Boundaries and risks

- Phase 2A retains the V1 string `paper_id` and deterministic `chunk_id` format. Future persistence needs separately scoped document/workspace keys and collision-safe database primary keys; the source labels and provenance must remain inspectable. No section field is inferred.
- V1 currently uses local PDF extraction, local embeddings, transient Chroma, Streamlit session state, and provider calls. Its core should be selectively migrated behind new storage/provider boundaries, not copied wholesale.
- Exact vector search may be costly at scale; benchmark on realistic document counts before changing retrieval. Embedding model and vector dimensions must be chosen together, then recorded in migrations.
- The small V1 diagnostic showed retrieval misses and imperfect model verification; citations alone do not prove factual support. Preserve raw passage inspection and measure V2 quality before claiming improvement.
- Cloud free tiers and external provider quotas can change. Job durability, retry semantics, document deletion, and owner isolation need explicit tests before release.
- The current GPT-OSS 120B account limit is 8,000 tokens per minute. The Phase 3C.2a synthetic probe reserves estimated input plus completion allocation against a 6,000 TPM operating target and reads provider token-limit headers. This is live-tooling pacing only; production concurrent research workflows need organization-wide quota scheduling in Phase 5. Returned usage is not guaranteed to equal rate-limit accounting.

## Phase 1 acceptance

Phase 1 established independent local Git history with no remote at that time, recorded the V1 commit, locked Python 3.11 dependencies, passed the health smoke test and frontend build, and excluded credentials and heavyweight ML runtimes. The later repository decision intentionally shares one GitHub repository: remote `main` is V1 and remote `v2` is the stable V2 branch. The local histories remain unrelated. Later-phase features above are excluded from the Phase 1 acceptance gate.
