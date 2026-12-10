# Decisions and open questions

## Current architecture direction (Phase 4D engineering closeout)

**Authority and status:** The local-first product direction agreed during the Phase 3C transition and the Phase 4A decision below govern new development. The original cloud-first decisions and earlier phase-specific choices are retained as historical records, not instructions to implement superseded infrastructure. Earlier phase numbers and open gates describe their original checkpoints unless explicitly carried forward. The new architecture has not yet been implemented; component candidates remain subject to feasibility, licensing and packaging review. Existing adapters and compatibility tests should not be removed indiscriminately.

- Preserve the V2 monorepo and Python/FastAPI/Pydantic/HTTPX/uv backend with React/TypeScript/Vite frontend. The product target is an installable cross-platform desktop application, with Linux-first installer validation and a practical CPU path to evaluate.
- MVP: one active, locally persisted and restorable research session containing 1–5 PDFs. Import performs local parsing, extraction, embedding and indexing. Analysis and Q&A use only necessary selected original evidence through Groq after informed authorization; no automatic cloud transfer on import, silent cloud fallback, or local generative LLM requirement. Cloud-generated answers are not fully offline.
- Candidate components: provisionally adopt pinned Qwen3-VL-Embedding-2B as the primary local multimodal embedding model after Phase 4C partial feasibility; retain Docling with existing PyMuPDF for local document understanding/source rendering, local ChromaDB (or exact NumPy search if justified), and SQLite/filesystem storage as candidates. Provisionally adopt Tauri 2 with a Rust-managed Python/FastAPI sidecar after Phase 4D's bounded Linux `FEASIBILITY_SUCCESS`; this is not production integration or cross-platform validation. Defer BGE-small plus SigLIP 2 unless a material portability or performance requirement fails.
- Keep canonical original evidence, documents, vectors, state and results locally. Preserve application-owned paper and evidence IDs, filenames, pages, sections where available, text, table cells/headers and figure crops/captions, region coordinates and scientific context. Keep vectors as rebuildable indexes; separate parser, embedding, index and generation configuration identities.
- Preserve explicit paper/session scope before retrieval ranking, evidence resolution, bounded quota-aware inference and resumable intermediate results. Use local persistent jobs and progress polling; design cancellation and recovery. No hosted database, authentication, object storage or web deployment is required for the primary path.
- Groq is the only required external inference service. Qwen 3.8 27B is provisionally accepted for multimodal understanding on the tested synthetic fixtures, not as a standalone verifier. GPT-OSS 120B remains the existing configured default; this decision does not authorize changing it. Keep unsupported, insufficiently evidenced and unverified claims distinct; valid schemas and citations do not establish semantic correctness.
- Phase 4 feasibility is complete after integration. Phase 5A canonical evidence architecture is next; Phase 5C must evaluate cross-paper retrieval and query-aware, paper-aware ranking before a production policy is chosen. Preserve the 15-day MVP scope and the unmeasured 7–8 minute / under-ten-minute target for up to five papers. Do not treat local feasibility or dependency downloads as implicitly authorized by this document.

### Phase 4D desktop packaging decision

- The isolated Linux prototype demonstrated Tauri 2 launching, communicating with, supervising, and terminating a standalone PyInstaller FastAPI/Uvicorn sidecar. Provisionally select Tauri 2 with a Rust-owned Python sidecar for the desktop architecture. The tested supervisor is Linux-specific and depends on process groups, `/proc`, and `PR_SET_PDEATHSIG`; it does not establish Linux distribution or Windows/macOS support.
- Keep CPU and CUDA Python runtime variants separately managed, with model assets downloaded only to application-owned storage under pinned revisions and integrity verification. This distribution strategy is proposed; the ML runtime and model assets were not packaged in Phase 4D.
- The targeted Vite 7.3.8 upgrade removed reported advisories; `npm audit` returned zero vulnerabilities. Rust now retains ownership until its process group has no live members, uses bounded cleanup and repeated `/proc` scans, and its private local HTTP clients disable environment proxy use and redirects. A narrow procfs enumeration/fork race remains.
- Tauri custom application commands are available to application windows/webviews by default. Production requires explicit window-scoped command permissions, navigation restrictions, full local API threat review, dependency/license notices, installer signing and a trusted update process. PyMuPDF redistribution terms remain unresolved.
- Phase 5A canonical evidence architecture is next. See the [Phase 4D report](phase4d-experimental-report.md) and [architecture disposition](architecture.md#phase-4d-desktop-packaging-disposition).

## Original V2 decisions (historical cloud-first baseline)

The following list records the original plan. Items involving Supabase, pgvector, hosted authentication/storage, Vercel/Render, required Jina embeddings, PostgreSQL-backed jobs and advanced workspace management are superseded or narrowed by the current direction above. Retained engineering principles still apply where compatible.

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

## Phase 3A implementation choices (historical adapter checkpoint)

Jina remains a compatibility/experimental cloud adapter, not a required component of the local-first path.

- Use Jina's documented `jina-embeddings-v3` and 512 dimensions as a provisional text-retrieval candidate. Keep the model/dimension configurable; live compatibility and retrieval quality are outstanding gates.
- Keep the existing `Embedder` Protocol unchanged. Encode provider, model, dimensions, float format, normalization, no truncation, and no late chunking in its `model_id` so current query-vector and cache checks fail closed across configuration changes.
- Send sequential batches of 32 by default through one owned or caller-injected HTTPX async client. Bound retries and cumulative delay; do not shorten a server-specified `Retry-After` to force a retry. Fail the whole operation if any batch fails.
- Validate indexed float vectors and expose only sanitized error categories and optional aggregate token usage. Keep credentials out of imports, `/health`, source, and logs.

## Phase 3B implementation choices

- Implement the unchanged `LLMClient` Protocol with an HTTPX Groq adapter. Restrict this initial adapter to the two documented GPT-OSS models so temperature, low/medium/high reasoning effort and strict structured outputs have known documented support. Keep the model provisional until a separately authorized live check.
- Default to a deterministic `schema_aware` policy: plain text without a schema; strict mode for compatible schemas; strict mode after removing only the recognized grouped-analysis supported-value regex from the provider copy. Exact canonical schema matching prevents broader regex removal. The original Pydantic validator remains authoritative. Explicit `strict` and `compatibility` modes remain available; never auto-fallback after a failed call. At Phase 3B close, live acceptance remained unverified; later selected synthetic schema checks are recorded in the Phase 3C closeout below.
- Keep `model_id` as the actual requested model for unchanged historical budget semantics. Add a separate generation configuration identity to the in-memory paper-analysis cache key, using a lossless float representation for temperature so nearby values cannot collide. Stored cache records will need the same identity later.
- Bound retries, delays and HTTPX timeouts, and classify malformed/incomplete responses before returning content. Do not mistake an HTTPX per-request timeout for an overall job deadline. The accepted `/no_think` size-fixture difference remains unchanged; live token usage and context fit remain Phase 3C gates.

## Phase 3C.1 offline decision

- Select `jina-embeddings-v5-text-small` with 512-dimensional normalized float output as the primary *cloud text* candidate. Jina's v5 request schema accepts query/passage tasks, dimensions, `normalized`, `truncate`, and float output but has no `late_chunking` field; omit it only for v5. Retain explicit v3 request behavior and tests. A later limited live probe established connectivity for that configuration, not measured retrieval quality; the adapter may remain inactive in the revised local-first primary path.
- Keep v3 and v5 embedding identities distinct, with model-specific vector-affecting fields. A change of model or dimensions requires a new index and re-embedding. Do not mix v5-text-small with v5-omni-small based on unverified compatibility claims.
- The Phase 3C.1 plan deferred multimodal PDF/figure/flowchart processing and visual reasoning; the later local-first direction supersedes that ordering as a product assumption. Components and processing choices remain proposals awaiting benchmarks and user/advisor review; no such runtime is added in this slice.
- Live provider connectivity requires separate explicit authorization. Prepared synthetic probes use zero retries; no research-quality or account-sustainability claim follows from them.

## Phase 3C.2a offline decision

- Phase 3C.2a keeps all evidence-ID, anchor, schema, and fail-closed validators unchanged after one live cross-paper response repeated per-side IDs. Prompt wording now states per-side uniqueness, cross-aspect reuse, atomic findings, and material experimental context. A separate ignored revalidation artifact will preserve the original failed run. No new live call is authorized by this decision.
- The user's GPT-OSS 120B account limit is 8,000 TPM. Target 6,000 TPM for the opt-in revalidation probe with sequential calls, response-header inspection and zero retries. Do not mistake this probe-local pacer for production quota scheduling; defer shared account coordination to Phase 5.

## Phase 3C.2b Qwen comparison decision

- Keep GPT-OSS 120B as the production default. Permit explicit `qwen/qwen3.8-27b` adapter configuration for a controlled comparison using the unchanged synthetic corpus, revised core prompts, strict evidence validation, and original expected outcomes. No model fallback or automatic correction is allowed. Qwen uses the V1 `none` reasoning effort and Groq's `reasoning_format: hidden`; GPT-OSS retains `low` and `include_reasoning: false`. The two inference settings are therefore **not identical**, even at the shared 0.2 temperature and 2,048-token probe ceiling. Cache identities already include model and reasoning effort.
- Groq's current strict-output model table lists Qwen 3.8 27B, but the same guide's comparison text still mentions only GPT-OSS 20B/120B for strict support. At the planning checkpoint, Qwen strict-schema acceptance and account availability were unverified. The authorized four-request synthetic probe accepted all four requested strict schemas, but the verifier omitted three required claim keys. Broader schema acceptance, research correctness, and free-tier performance remain unverified. Do not weaken core schemas or validators to obtain a pass.
- Keep the previously agreed quota-aware processing goal: enforce account-wide token and request limits across concurrent jobs before production workflows. The synthetic probe uses sequential calls, an 8,000 TPM account assumption, a 6,000 TPM operating target, full pre-dispatch completion reservations, header-aware pacing, zero retries, and a 61-second fallback without reliable headers. Successful calls with reported usage may release unused output reservation, retaining at least the conservative input estimate; returned usage may differ from provider quota accounting. Shared scheduling remains Phase 5 work.
- Preserve exact original source passages and application-owned paper, page, filename, chunk, and evidence identities through retrieval, generation, verification, resolution, and eventual exports. Invalid or duplicated citations fail closed. This evidence-preservation requirement takes priority over any model comparison outcome.
- Retain the previously agreed **under-10-minute** target for a typical research processing job as a performance objective to measure with actual providers, quota pacing, persistence, and background jobs. It is not a current service-level guarantee. The 8,000 TPM limit and 2,048-token probe allocations can force waiting; live elapsed time must include pacing and verification. Optimize only after measuring representative workloads without relaxing evidence or quota safeguards.

## Phase 3C.2c verification completeness decision

- Require every application-owned claim key in a closed, request-specific strict verification schema. Convert the keyed response into the existing decision representation and retain exact-key, status, reason, evidence-scope, and fail-closed checks. Do not invent decisions for missing keys or regenerate accepted cross-paper content to repair verification. The legacy complete list representation remains accepted by application validation for existing consumers; incomplete and duplicated results still fail.
- Keep GPT-OSS 120B as the default while Qwen is the preferred experimental candidate pending model-selection review. Documented Groq strict-schema rules permit closed required properties, and offline adapter tests cover both model configurations. Live acceptance of this dynamic-key schema and semantic reliability remain open gates. The [targeted verification plan](phase3c2c-verification-plan.md) requires separate authorization.
- Keep the existing conservative probe token estimator. Four Qwen usage samples show substantial over-reservation but cannot establish a safe model- and workflow-specific replacement, particularly because usage and TPM headers differ. Preserve 8,000 TPM account limit, 6,000 TPM target, sequential dispatch, header checks, zero retries, and stop-on-429 handling. Production quota scheduling remains Phase 5 work.

## Phase 3C synthetic closeout and product-direction transition

- The current live evidence is limited to synthetic inputs. Jina v5 connectivity, normalized 512-dimensional vectors, task modes, and one retrieval sanity ranking succeeded. GPT-OSS 120B connected and accepted structured requests, but its cross-paper outputs in the first two synthetic runs failed the unchanged evidence-uniqueness validator. Qwen 3.8 27B produced valid atomic cross-paper claims; its first follow-up verification omitted required keys and failed closed. The exact-key schema was subsequently accepted for saved cross-paper claims and explicit supported/unsupported/insufficient-evidence verification. Offline fake-provider tests, not the interrupted live run, cover zero-call abstention.
- A synthesis verification request in the Phase 3C.2c artifact was rejected; the artifact records the sanitized category `request_rejected` but lacks HTTP status and exact provider cause. In the later independent fresh run, generation was persisted before dependent verification, synthesis passed application validation, and all four individual claims were supported. Indoor findings were classified `CONSENSUS`; outdoor results were classified `POTENTIAL_DISAGREEMENT` with shade/direct-sunlight claims. The generated context note also listed dataset, metric, task, baseline, method/version, and scope as differences, although the fixture establishes the same Dune dataset and mean-position-error metric. Current claim verification does not validate that context relationship. Preserve this as an evaluation case; do not describe the whole synthesis context as verified or tune prompts again without a reviewed evaluation plan.
- Qwen is the preferred experimental generation candidate, but code and `.env.example` still default to `openai/gpt-oss-120b`; the private `.env` was not inspected or changed during closeout. If Qwen is later approved as the provisional text-generation default, update `GroqConfig.model` and the `GROQ_MODEL` `from_env` fallback in `backend/src/scholarlens/adapters/groq.py` to `qwen/qwen3.8-27b`, make the default reasoning effort model-aware (`none` for Qwen, `low` for GPT-OSS), and set those same two values in `.env.example`. Keep both GPT-OSS models in `SUPPORTED_MODELS` and preserve model-specific cache identity/request handling. Update configuration tests and adapter docs with that change. Apply only after benchmark and explicit model-selection review. No broad model superiority or real-paper accuracy is established.
- Rebaseline the primary product around local-first document ownership, local document understanding and multimodal embeddings/retrieval, Groq for authorized selected evidence only, no local generative LLM, and an installable cross-platform desktop UX. Existing FastAPI, React, core contracts, provider ports, Groq adapter, and evaluation work remain useful and should be preserved. Jina may remain inactive in the primary path. Supabase/Vercel/Render are superseded as primary deployment assumptions, but no infrastructure is removed or provisioned.
- Candidate components awaiting benchmark and user/advisor approval: Docling plus existing PyMuPDF; Qwen3-VL-Embedding-2B at standard precision and a supported quantized variant; BGE-small plus SigLIP 2 comparison; local ChromaDB, SQLite, and filesystem storage; Tauri 2 with a managed Python backend. None is installed or selected as final architecture. Target workload remains at most five PDFs and desirable 7–8 minute / under-ten-minute full analysis under normal conditions; these are unmeasured targets that must be rebaselined for local multimodal processing. Preserve source provenance, quota-aware provider calls, and resumable intermediate state.
- Phase 3C synthetic provider validation is closed for this checkpoint only. Real-paper integration (previously Phase 3C.3) and preliminary evaluation (previously Phase 3C.4) are not complete and must be replanned against the revised architecture. No live experiment, database work, or architecture implementation is authorized by this closeout.

## Phase 4A multimodal feasibility decision

- Phase 4A completed with **PARTIAL_FEASIBILITY_SUCCESS** on synthetic fixtures. E1 visual perception and E2 chart interpretation (including eight correct numerical observations and strict multimodal JSON Schema) were accepted. E3's initial failure was a case-sensitive application comparison; the original response passed a separately preserved offline replay after case-insensitive series matching. The original live artifact remains unchanged and records the failure.
- E4's strict schema was accepted, but semantic claim verification did not meet acceptance criteria: two of four statuses, three of four evidence associations, and two of four full decisions matched. C01 incorrectly treated insufficient evidence as `UNSUPPORTED` and omitted the expected figure reference. C02 observed 5 mm but classified approximately 5 mm as `UNSUPPORTED`, with inconsistent reasoning. C03 and C04 were correct. Do not describe Qwen as a reliable standalone claim verifier.
- Retain Groq as the required external service and provisionally retain Qwen for multimodal understanding. Strict multimodal structured-output feasibility is established only for the synthetic cases tested. No additional provider is required at present. Defer verification improvements to the dedicated verification development phase.
- The primary architecture recommendation remains local-first with locally controlled documents and processing plus explicitly authorized selected-evidence inference through Groq. This is a recommendation, not an implemented V2 architecture. Four synthetic experiments establish neither real-paper reliability nor production throughput. See [the Phase 4A report](phase4a-experimental-report.md) for configuration, metrics, artifacts, and limitations.

## Phase 4B local document processing disposition

- Phase 4B retains **PARTIAL_FEASIBILITY_SUCCESS**. Provisionally accept Docling Slim 2.156.0 as the local document-structure layer; its CPU pipeline was demonstrated feasible on the bounded corpus. This is an experimental architecture disposition, not production integration or a comprehensive accuracy finding.
- Retain PyMuPDF for original-source access, baseline extraction and rendering, subject to a redistribution licensing review before bundling or distributing it. Production ingestion must preserve original evidence, validate source provenance and coordinates, and distinguish complete, partial and failed evidence explicitly.
- Table structure and model-predicted bounding boxes remain imperfect. Optional GPU acceleration remains part of the intended hardware-aware architecture; GPU acceleration was not tested in Phase 4B. Comprehensive extraction evaluation is deferred to the formal evaluation phase. The exploratory retrospective scores in the Phase 4B report are not an independent accuracy benchmark.
- Phase 4C local embedding feasibility is closed as **PARTIAL_FEASIBILITY_SUCCESS**. The pinned Qwen model is provisionally adopted as the primary local embedding candidate; the configuration and unresolved requirements are recorded below.

## Phase 4C local embedding decision

- Provisionally adopt `Qwen/Qwen3-VL-Embedding-2B` revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` for the primary local embedding path. CUDA bitsandbytes NF4 with double quantization, BF16 compute and SDPA completed the bounded GPU experiment. Linux CPU NF4 with Float32 compute completed a one-text, one-image smoke test. The GPU and CPU configurations have distinct vector identities and must not share an index. Neither is integrated into production.
- Retain **PARTIAL_FEASIBILITY_SUCCESS**. All nine tested representation/ranking configurations had the same 11/12 top-five success, and the frozen cross-paper question failed. Combined image-text superiority and a mandatory balanced policy were not established. Retain image-only, text-only, combined, raw, filtered and balanced results as experimental evidence. Phase 5C must assess query-aware and paper-aware retrieval, cross-paper judgments and pre-ranking scope.
- Quarantine the frozen ResNet Table 2 object's incorrect Figure 4 caption association from production evidence reuse. It contaminated the text-only and combined visual representations without changing the original crop. Preserve the historical manifest, vectors, rankings and denominators; source-check caption linkage before any new embedding.
- Production storage must bind model and preprocessing identity to each vector; the harness checks only caller-supplied identity strings. Official embedding-specific preprocessing/pooling equivalence is unverified. CPU smoke resource supervision is sampled, not a hard memory guarantee. Full CPU retrieval performance and Windows/macOS compatibility remain open. Defer BGE-small plus SigLIP 2 unless a material portability or performance requirement fails. Phase 4D desktop packaging feasibility is complete; Phase 5A canonical evidence architecture is next. See the [Phase 4C report](phase4c-experimental-report.md).

## Open implementation decisions (current local-first path)

- Map remaining Phase 0 audit findings and V1 behavioral tests to the revised migration slices.
- Define local import limits, session retention/deletion, file layout, canonical evidence contracts and recoverable document/index updates; preserve original assets independently of the vector index.
- Evaluate desktop sidecar compatibility in Phase 4D using the distinct provisional GPU and CPU embedding identities. Comprehensive extraction evaluation is deferred to the formal evaluation phase; Phase 4B established partial feasibility only. Check dependency/model licenses, including PyMuPDF redistribution obligations, before packaging.
- Define local session and paper isolation, application-controlled paths, loopback-only API access, per-launch session secret, restricted origins, native permissions and secure credential storage. Test negative scope and path cases; hosted auth/RLS is not an MVP prerequisite.
- Define persistent local job state, claim/retry/timeout/cancellation/idempotency, intermediate-result recovery and centralized Groq quota scheduling. Obtain explicit authorization before sending selected evidence; no silent provider fallback.
- In Phase 5C, benchmark scoped local multimodal retrieval against broader judged evidence, including cross-paper relevance, query-aware and paper-aware ranking, pre-ranking filters, persisted per-vector identity, modality coverage and empty results. Do not require a Jina live smoke test for the primary local index.
- Evaluate semantic verification against fresh, representative cases, including status boundaries, numerical consistency and scientific relationship/context claims. Retain the E4 failure as evidence; do not tune away the historical result.
- Validate offline installation/runtime boundaries, pinned model downloads, licensing, resource requirements, release packaging and actual free-tier quota performance before claiming MVP reliability or cross-platform support.

## Original pending decisions (historical, superseded where cloud-specific)

These are retained for traceability only. Use the current list above for new implementation; do not provision hosted infrastructure or make cloud embeddings a prerequisite.

- Map remaining Phase 0 audit findings and V1 behavioral tests to later migration slices.
- Define upload limits, retention/deletion behavior, storage layout, and transactional document/index updates.
- Define auth token verification and owner predicates; decide database role and row-level security responsibilities.
- Define job claim, retry, timeout, cancellation, and idempotency semantics within free-tier constraints.
- Confirm the provisional Jina model/dimension with a separately authorized synthetic live smoke test and retrieval evaluation before persisting a production vector index.
- Verify current hosting/free-tier limits and deployment behavior when deployment is in scope.
