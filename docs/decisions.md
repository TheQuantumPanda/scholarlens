# Decisions and open questions

## Agreed for V2

1. Fresh V2 monorepo with selective V1 migration and one installable Python backend package. V1 and V2 retain separate local directories and Git histories while sharing one GitHub repository under the branch policy below.
2. React/TypeScript/Vite/Tailwind/shadcn frontend; Python 3.11/FastAPI/Pydantic/HTTPX/uv backend.
3. Supabase PostgreSQL, pgvector, authentication, private storage; Vercel frontend and Render backend.
4. Jina API embeddings and Groq API initial inference through framework-independent provider protocols and adapters.
5. PostgreSQL-backed jobs with frontend polling; exact cosine-distance retrieval first.
6. Persistent workspaces, incremental documents, research history, owner isolation, provenance-preserving exports, and interactive comparison.
7. Functional parity before topic relevance ranking; evaluation before hybrid retrieval or verification changes.
8. Target zero-cost infrastructure within free-tier limits, subject to current service terms and capacity.

## Git repository and branch strategy (current)

- V1 and V2 intentionally share `https://github.com/TheQuantumPanda/scholarlens.git`. Configuring this existing repository as V2's `origin` is intentional and authorized; no separate V2 GitHub repository is required. Their local directories and Git histories remain separate and unrelated. This supersedes earlier no-V1-origin and separate-remote guidance in historical phase documents.
- Remote `main` contains original V1 and must remain untouched. Remote `v2` is the stable V2 development branch.
- All future V2 feature branches must originate from `v2`, and every V2 pull request must target `v2`, never `main`. Historical Phase 3A checkpoint: local `feat/v2-jina-embeddings` branch and V2 baseline commit `0c60ca6`.
- Do not remove or modify Git remotes, rename branches, reset history, commit, push, merge, or otherwise change Git metadata without explicit user authorization. Keep V1 read-only.

## Phase 1 implementation choices

- FastAPI and Uvicorn are the direct production Python dependencies needed to define and serve the health endpoint. Pydantic is installed transitively by FastAPI. HTTPX and pytest support the health smoke test as development dependencies.
- React, React DOM, TypeScript, Vite, and the React plugin form a bare shell. Tailwind and shadcn/ui wait for the frontend implementation phase to avoid unused setup.
- No schema, auth, provider adapter, queue, or cloud resource is created. Environment variables are blank templates.

## Phase 2C implementation choices

- Pydantic is now a direct backend production dependency for the migrated strict structured analysis schemas.
- Static field query vectors are batched once per compatible operation, then passed explicitly across paper analyses. The in-memory vector snapshot carries its ordered queries and embedding model identity; no persistence or global cache is introduced.
- The V1 comparison cache key is extended with workspace and embedding model identity while keeping its index signature, inference provider/model, and analysis configuration.

## Phase 2D implementation choices

- Retain cross-paper and synthesis prompt/validation/budget differences. Historical provider payload shapes used for budget accounting live in a separate pure compatibility module; no provider transport is implemented.
- Keep V1's RAG benchmark-specific local verification heuristics unchanged until broader evaluation supports a revision.
- Retain the standalone Markdown renderer only for compatibility regression checks. User-facing surfaces should consume the structured response, verification decisions, and application-resolved evidence.
- Reuse one query vector across selected paper retrieval calls; no global embedding cache or database layer is introduced.

## Phase 2E implementation choices

- Keep offline evaluation schemas and scoring in the existing installable backend package, outside FastAPI imports. Restore original JSON labels byte-for-byte.
- Recover the historical Phase 6A record reporter and pure Phase 5B scoring. Do not restore the Phase 5B executable's local ML, Chroma, or private-PDF requirements.
- Retain V1's unverified raw-answer semantics for the ordinary question flow. Explicit workspace/paper scope and secret-safe async boundaries are V2 adaptations; verification is not implied.
- Keep the Phase 2D provider-independent prompt and its exact three-token Q1/Q2 size-fixture difference. Do not edit reference expectations or reintroduce a model-specific directive to force numeric parity.

## Phase 3A implementation choices

- Use Jina's documented `jina-embeddings-v3` and 512 dimensions as a provisional text-retrieval candidate. Keep the model/dimension configurable; live compatibility and retrieval quality are outstanding gates.
- Keep the existing `Embedder` Protocol unchanged. Encode provider, model, dimensions, float format, normalization, no truncation, and no late chunking in its `model_id` so current query-vector and cache checks fail closed across configuration changes.
- Send sequential batches of 32 by default through one owned or caller-injected HTTPX async client. Bound retries and cumulative delay; do not shorten a server-specified `Retry-After` to force a retry. Fail the whole operation if any batch fails.
- Validate indexed float vectors and expose only sanitized error categories and optional aggregate token usage. Keep credentials out of imports, `/health`, source, and logs.

## Phase 3B implementation choices

- Implement the unchanged `LLMClient` Protocol with an HTTPX Groq adapter. Restrict this initial adapter to the two documented GPT-OSS models so temperature, low/medium/high reasoning effort and strict structured outputs have known documented support. Keep the model provisional until a separately authorized live check.
- Default to a deterministic `schema_aware` policy: plain text without a schema; strict mode for compatible schemas; strict mode after removing only the recognized grouped-analysis supported-value regex from the provider copy. Exact canonical schema matching prevents broader regex removal. The original Pydantic validator remains authoritative. Explicit `strict` and `compatibility` modes remain available; never auto-fallback after a failed call. Live schema acceptance remains unverified.
- Keep `model_id` as the actual requested model for unchanged historical budget semantics. Add a separate generation configuration identity to the in-memory paper-analysis cache key, using a lossless float representation for temperature so nearby values cannot collide. Stored cache records will need the same identity later.
- Bound retries, delays and HTTPX timeouts, and classify malformed/incomplete responses before returning content. Do not mistake an HTTPX per-request timeout for an overall job deadline. The accepted `/no_think` size-fixture difference remains unchanged; live token usage and context fit remain Phase 3C gates.

## To decide before implementation

- Map remaining Phase 0 audit findings and V1 behavioral tests to later migration slices.
- Define upload limits, retention/deletion behavior, storage layout, and transactional document/index updates.
- Define auth token verification and owner predicates; decide database role and row-level security responsibilities.
- Define job claim, retry, timeout, cancellation, and idempotency semantics within free-tier constraints.
- Confirm the provisional Jina model/dimension with a separately authorized synthetic live smoke test and retrieval evaluation before persisting a production vector index.
- Verify current hosting/free-tier limits and deployment behavior when deployment is in scope.
