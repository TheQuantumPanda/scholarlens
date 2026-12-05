# Decisions and open questions

## Agreed for V2

1. Fresh independent monorepo with selective V1 migration and one installable Python backend package.
2. React/TypeScript/Vite/Tailwind/shadcn frontend; Python 3.11/FastAPI/Pydantic/HTTPX/uv backend.
3. Supabase PostgreSQL, pgvector, authentication, private storage; Vercel frontend and Render backend.
4. Jina API embeddings and Groq API initial inference through framework-independent provider protocols and adapters.
5. PostgreSQL-backed jobs with frontend polling; exact cosine-distance retrieval first.
6. Persistent workspaces, incremental documents, research history, owner isolation, provenance-preserving exports, and interactive comparison.
7. Functional parity before topic relevance ranking; evaluation before hybrid retrieval or verification changes.
8. Target zero-cost infrastructure within free-tier limits, subject to current service terms and capacity.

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

## To decide before implementation

- Map remaining Phase 0 audit findings and V1 behavioral tests to later migration slices.
- Define upload limits, retention/deletion behavior, storage layout, and transactional document/index updates.
- Define auth token verification and owner predicates; decide database role and row-level security responsibilities.
- Define job claim, retry, timeout, cancellation, and idempotency semantics within free-tier constraints.
- Select a Jina embedding model and dimension after evaluating quality, price/quota, and migration impact. No model name is hardcoded now.
- Verify current hosting/free-tier limits and deployment behavior when deployment is in scope.
