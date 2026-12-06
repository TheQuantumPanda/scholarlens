# Migration from V1

## Source traceability

- Original repository: `git@github.com:TheQuantumPanda/scholarlens.git`
- Exact inspected source commit: `e454866449f76ab5b5cba6726efc519fda12242c`
- V1 working tree at Phase 1 inspection: clean.
- V1 is a read-only reference, and no V1 files or secrets were copied in Phase 1. V1 and V2 retain separate local directories and unrelated Git histories. They now intentionally share `https://github.com/TheQuantumPanda/scholarlens.git`: remote `main` is V1, remote `v2` is the stable V2 branch, and the existing repository is authorized as V2's `origin`.
- The supplied Phase 0 audit is available as `scholarlens-v2-phase0-audit.pdf` in the V2 workspace. It was read for Phase 2A and is ignored by the existing `*.pdf` Git rule.

## Phase 2A completed: domain and ingestion

| V1 source at the recorded commit | V2 destination | Test migration |
| --- | --- | --- |
| `src/scholarlens/models.py` | `backend/src/scholarlens/core/models.py` | Exercised by all three migrated test files |
| `src/scholarlens/pdf.py` | `backend/src/scholarlens/core/pdf.py` | `tests/test_pdf.py` to `backend/tests/test_pdf.py` (1 test) |
| `src/scholarlens/chunking.py` | `backend/src/scholarlens/core/chunking.py` | `tests/test_chunking.py` to `backend/tests/test_chunking.py` (3 tests) |
| `src/scholarlens/candidate_filter.py` | `backend/src/scholarlens/core/candidate_filter.py` | `tests/test_candidate_filter.py` to `backend/tests/test_candidate_filter.py` (13 tests) |

The four source bodies are unchanged except for `scholarlens.core.models` imports in PDF extraction and chunking. A `core/__init__.py` package marker was added. PyMuPDF is the only new direct production dependency. Tests changed imports to the new package. The final candidate-filter test originally invoked V1 `cross_paper.retrieve_cross_paper_evidence`, which is outside this slice. It now applies the same filter predicate directly to the same `RetrievalResult` objects and retains its assertions about filtering, count, text, page, chunk ID, rank, and object identity. The full cross-paper pool behavior must be re-tested when that workflow migrates; Phase 2A does not claim that integration is verified.

Preserved contracts: V1 default/explicit string paper identity, original filename, one-based PDF page numbers, empty pages, 250-word chunks with 30-word overlap, page-bounded deterministic chunk labels, source passages, and the candidate filter's exact thresholds and reason categories. `models.py` retains analysis types because V1 callers use them; no functionality was removed based on apparent current use. No section metadata is invented.

Known limitations remain: PDF text extraction has no OCR or upload limits; whitespace is normalized when forming word chunks; filename stems can collide as paper IDs; chunk IDs are labels, not globally unique database primary keys; candidate filtering can misclassify unusual captions or references. Future persistence must assign owner/workspace/document keys, enforce isolation, retain the original source labels, and handle re-chunking and deletion without stale evidence. These improvements are deferred so this slice preserves tested V1 behavior.

Deliberately excluded: V1's Streamlit UI, local embeddings, Chroma retrieval, cross-paper selection, generation, verification, and other research workflows. They require later provider, storage, and application boundaries and are not dependencies of these four modules. No V1 private PDFs or secrets were copied.

## Phase 2B completed: provider-independent contracts

| V1 source | V2 destination | Treatment |
| --- | --- | --- |
| `src/scholarlens/embeddings.py:Embedder` | `backend/src/scholarlens/core/ports.py:Embedder` | Async protocol; adds batched queries and model identity. Local SentenceTransformer implementation excluded. |
| `src/scholarlens/retrieval.py:SemanticRetriever` | `backend/src/scholarlens/core/ports.py:Retriever` | Contract only: explicit workspace/paper scope, pre-Top-K filtering, cosine distance, optional precomputed query embedding. Chroma implementation excluded. |
| `src/scholarlens/generation.py` evidence helpers and result/error types | `backend/src/scholarlens/core/generation.py` | Preserves evidence IDs, JSON fields, grounded messages, result shape; omits model-specific `/no_think`, environment loading, transport, payload adaptation, and retries. |
| `src/scholarlens/generation.py:generate_chat` | `backend/src/scholarlens/core/ports.py:LLMClient` | Async structured-output contract; callers must validate raw output with strict schemas and resolve references. |
| `src/scholarlens/budget.py` | `backend/src/scholarlens/core/budget.py` | Copied unchanged, including 6 bytes/token for messages, 32 for schema, and 1.25 safety factor. |

Tests: V1 `tests/test_generation.py:EvidencePromptTests` (4 deterministic tests) moved to `backend/tests/test_generation_core.py` with their assertions preserved. Two new budget tests lock the V1 formula, and three fake-provider tests exercise async embedding task distinction, retrieval shape/scope/distance expectations, and caller-side Pydantic validation. All 18 prior V2 tests remain. These tests require no network, database, or credentials; the retrieval fake demonstrates the intended contract but does not verify a production adapter.

The V1 grouped-analysis estimator serializes `{model, messages, stream: false}`, charges message bytes at 6 bytes/token and schema bytes at 32 bytes/token, each with 1.25 headroom. V1 cross-paper and synthesis instead serialize **both** provider-specific transport payloads with their structured schemas, charge each whole payload at 6 bytes/token with 1.60 headroom, and take the maximum. Those functions depend on provider payload adaptation; they are not consolidated or migrated here. Their existing workflow regression tests must accompany any later change.

Deferred tests and functionality: V1 `test_generation.py` transport/configuration/schema-adaptation/429/error-sanitization tests belong with Phase 3 provider adapters. V1 `test_retrieval.py` Chroma tests require replacement by pgvector adapter and database tests. Analysis, cross-paper, synthesis, and verification suites remain with their workflows; their schema, citation, insufficiency, and fail-closed assertions must survive. Restore the original cross-paper candidate-filter integration assertion when that workflow migrates. No new package dependencies were required in Phase 2B.

Risks for subsequent slices: a Protocol cannot enforce tenant isolation or rank ordering by itself; adapter tests must prove filtering before Top-K and reject foreign paper results. Query/passage embeddings must use the chosen provider's distinct tasks and a recorded model/dimension. Provider raw output remains untrusted even when a schema is requested. Async workflow migration must preserve fail-closed verification and avoid silently changing either budget formula.

## Phase 2C completed: structured analysis and comparison

| V1 source | V2 destination | Migration treatment |
| --- | --- | --- |
| `src/scholarlens/analysis.py` | `backend/src/scholarlens/core/analysis.py` | Retained all 11 definitions, three groups, strict Pydantic unions, pure evidence selection and parsing, prompt budgeting, capacity errors, timing, and compatibility helpers. Adapted retrieval and generation to async injected ports. |
| `src/scholarlens/comparison.py` | `backend/src/scholarlens/core/comparison.py` | Retained pure 2–5-paper matrix transposition, provenance checks, cache semantics, partial failures, and progress callback; adapted analysis callback to async and cache key to explicit workspace/embedding identity. Added a thin provider-wired entry point that batches queries once for uncached papers. |
| V1 `tests/test_analysis.py` | `backend/tests/test_analysis_contracts.py` and `test_analysis_workflow.py` | 56 original deterministic tests retain their research assertions; seven offline fake-provider tests replace key I/O-dependent scenarios and add batching, scope, mismatch, invalid-response, capacity, and partial-failure checks. |
| V1 `tests/test_comparison.py` | `backend/tests/test_comparison.py` and `test_comparison_reuse.py` | Six matrix tests ported directly; six cache/orchestration tests adapted to await async analyzers, preserving their success, stale-key, failure, and no-extra-call expectations. |

The V1 11-field text, grouping, strict schemas, selection order, budgets (6/32 bytes per token with 1.25 headroom), citation mapping, no-evidence abstention, and three-call grouping were retained. V1 compatibility alias `GroupedFieldResponse`, first-group defaults in selection/parsing, `parse_field_response`, and `extract_grouped` remain because V1 tests or callers exercise them. `extract_grouped` is now async because it can call an LLM. The model-specific `/no_think` instruction was omitted from the core extraction prompt, consistent with the Phase 2B provider-independent boundary; all other extraction instructions remain. The corresponding V1 prompt test retains its provider-independent safety assertions.

The 21 V1 analysis tests not ported verbatim primarily patch blocking `urlopen`, inspect Ollama/Groq wire payloads, or assert synchronous call signatures. Their contract behavior is partly covered by `test_analysis_workflow.py`; exact provider payload, retry, and error assertions must be adapted with the concrete Phase 3 providers. V1's 11 per-field retrieval calls remain 11 per paper; their query embeddings change from 11 individual calls per paper to one query-mode batch for a compatible multi-paper operation (11 vectors in one request), with ordering and model checks. The provider-wired comparison entry point prepares the batch lazily for uncached papers. The offline two-paper test demonstrates one batch, 22 paper retrievals, six LLM calls, and zero extra LLM calls for matrix construction. This is fake-provider evidence only.

No retrieval threshold, evidence count, or budget formula changed in Phase 2C. At that phase's close, the Phase 2A cross-paper candidate-filter integration assertion and cross-paper schemas, alias/evidence mapping, and fail-closed verification were scheduled for Phase 2D. Workspace ownership and pre-Top-K scoping still require real adapter and database tests; the current Protocol and fakes only express and exercise the intended boundary.

## Phase 2D completed: cross-paper evidence intelligence

| V1 source | V2 destination | Boundary and preserved behavior |
| --- | --- | --- |
| `src/scholarlens/cross_paper.py` | `backend/src/scholarlens/core/cross_paper.py` | Top-3 per paper, rank/distance selection, intact budget and pair fallback, aliases, strict schema, same-paper citations, verification, insufficient-comparison handling, and structured result. Retrieval and generation are async. |
| `src/scholarlens/verification.py` | `backend/src/scholarlens/core/verification.py` | Same local qualification and benchmark RAG scope rules, strict batched verdict schema, missing-citation handling, and fail-closed generic errors. Provider call is async. |
| `src/scholarlens/synthesis.py` | `backend/src/scholarlens/core/synthesis.py` | Consensus/potential-disagreement/insufficient classifications, context differences, strict side/evidence validation, verification, and conservative downgrades. Provider calls are async. |
| `src/scholarlens/evidence_view.py` | `backend/src/scholarlens/core/evidence_view.py` | Application-owned resolution of exact original `RetrievalResult` objects, citation order, status, and invalid-reference handling. Pure synchronous logic. |
| Pure V1 `generation.py` payload-shape helpers | `backend/src/scholarlens/compat_payload.py` | Historical provider payload serialization for exact V1 budget-envelope accounting only; no client, network access, credentials, or configuration. |

The V1 `test_evidence_view.py` seven tests and 35 `test_verification.py` tests run with their original assertions in V2; the latter use a test-only async client bridge. All 17 V1 synthesis tests, 33 of 40 cross-paper contract tests, and seven of nine alias tests also run with original assertions. The remaining retrieval/transport-oriented V1 tests are replaced by deterministic offline selection and workflow tests where possible. The exact disposition of **all 141 V1 test methods** in the six requested files is in [the Phase 2D test inventory](phase2d-test-inventory.md): 99 migrated, 40 replaced, two deferred. The deferred cases require real pre-Top-K pgvector filtering and historical size-fixture parity. Fake tests do not certify either. The Phase 2A candidate-filter integration assertion is restored in `test_cross_paper_workflow.py`; it checks the original junk candidate object, filtered count, preserved provenance, and retained eligible objects through `retrieve_cross_paper_evidence`.

For offline fake-provider evidence, one successful Q&A uses one query embedding call, two scoped retrieval calls, one structured generation call, and one batched verifier call. A one-paper evidence pool skips generation; a generated abstention skips verification. A rejected claim is withheld from the answer while its source remains inspectable. Malformed verifier output raises `VerificationError("Could not verify this answer.")`; raw provider details are not returned. Consensus and contextual potential disagreement produce structured findings with exact source resolution. These checks do not establish live model accuracy, provider compatibility, or academic validity.

V1's `/no_think` directive was removed from the three core prompts because it is model-specific; all other research instructions, thresholds, Top-K defaults, evidence budgets, and classification rules remain. The V1 Markdown renderer remains only as a compatibility helper; no Streamlit UI, React inspector, API DTO, or export implementation was migrated. Inference adapter failures are converted to generic Q&A/synthesis errors; the verifier remains fail-closed. Provider-specific schema adaptation and transport retries remain for Phase 3. The V1 RAG-specific scope rules in `verification.py` are retained unchanged and identified in source comments; they may not generalize to other fields. Wider evaluation must measure false approvals, false rejections, and retrieval misses before altering them.

Remaining parity gates: real owner/workspace and pre-Top-K database enforcement, provider-schema and budget framing against actual adapters, tenant-safe evidence export, UI presentation of verified/withheld claims, complete historical size-fixture checks, and broader-domain academic evaluation. The V1 renderer can display structurally valid claims without semantic verification when called standalone; it must not be used as a user-facing verified answer path. The async workflow path always verifies before returning a supported comparison.

## Phase 2E completed: evaluation and regression reconciliation

| V1 source and commit | V2 destination | Disposition |
| --- | --- | --- |
| `src/scholarlens/evaluation.py` at `e4548664` | `backend/src/scholarlens/evaluation.py` | Copied without research logic changes; record-only schemas, file/hash I/O, diagnosis, metrics. All 13 original tests retain their assertions with a fixture-path update. |
| Three `tests/fixtures/*.json` files at `e4548664` | `evaluation/fixtures/` | Byte-identical copies; SHA-256 hashes match V1. No private PDFs, keys, email addresses, or full paper passages were found. These are manually judged labels and synthetic sizes, not V2 measurements. |
| `scripts/report_phase6a.py` at `a93efa25405d301235de0a1be6ae09659577e970` | `evaluation/scripts/report_phase6a.py` | Original report logic retained; default fixture path adapted. Accepts recorded JSON runs only. |
| `_load_fixture`, `_calculate_metrics` and `Candidate` from historical `scripts/evaluate_phase5b_retrieval.py` at the same commit | `backend/src/scholarlens/retrieval_evaluation.py` | Pure fixture schema gate, judged Top-3, recall, MRR, pool and coverage scoring preserved; fixture and synthetic scoring tests added. |
| Historical `scripts/evaluate_phase5b_retrieval.py` executable | Not restored as a runnable script | It requires private PDFs, cached local BGE/cross-encoder weights and Chroma. Those inputs and dependencies are outside Phase 2; candidate generation, selection-strategy comparison, and live retrieval metrics remain unrun. |
| V1 `generation.generate_answer` and `app._render_single_retrieval` | `backend/src/scholarlens/core/qa.py` | Async Top-K retrieval plus grounded raw-text answer; no-evidence abstention, original snapshot, source JSON, and generic failure boundary. V1's form queried the whole indexed corpus; V2 adds explicit workspace scope and optional paper scope. No V1 verifier was part of this path. Four offline tests added. |

The original 356-test reconciliation is [here](v1-regression-inventory.md) for 215 methods and [in the Phase 2D inventory](phase2d-test-inventory.md) for 141. Across both inventories, 195 methods retain equivalent assertions, 26 are adapted, 42 are replaced by offline tests, and 93 remain deferred. The historical size-fixture test now runs with the original Q1/Q2 labels and selection expectations: the selected per-paper counts match, while each token estimate is exactly three below V1's original expectation because the model-specific `/no_think` prompt line was removed. The original fixture was not edited. Exact live adapter payload accounting remains a Phase 3 gate.

Reproducible offline checks from `backend/`: `uv run --locked pytest` and `uv run --locked pytest tests/test_evaluation.py tests/test_retrieval_evaluation.py tests/test_historical_budget.py`. The historical reporter's usage is `uv run --locked python ../evaluation/scripts/report_phase6a.py --help`; pass actual recorded run JSON to score observations. Reference labels and fake-provider runs must not be reported as model accuracy.

Phase 2 closes the framework-independent migration, not production parity. Remaining gates are real provider/schema/retry/error tests; exact cosine, pre-Top-K workspace/paper filtering and owner isolation in PostgreSQL; durable document/job state; API and React presentation of verified and withheld claims; and provenance-preserving exports. The RAG-specific verifier rules need broader-domain human-labeled evaluation before revision. See [the Phase 3 handoff](phase3-handoff.md).

## Phase 3A completed: Jina embedding adapter, mocked transport

`backend/src/scholarlens/adapters/jina.py` is a new V2 adapter, not a copy of V1's local SentenceTransformer code. It implements the existing async `Embedder` Protocol with Jina's documented v3 query/passage task modes and provisional 512-dimensional float vectors. `model_id` now carries provider/model/dimensions/format/normalization/truncation/late-chunking identity; core Protocol signatures and research thresholds are unchanged. `HTTPX` moved from development-only to a direct production dependency, and `backend/uv.lock` was regenerated. The application health endpoint remains independent of credentials.

MockTransport tests cover endpoint/auth, config, task modes, sequential batching, index reordering, all-or-error response validation, empty input, bounded 429/5xx/network retries, cancellation, usage, client lifecycle, and configuration identity. A two-paper structured-analysis test uses the concrete adapter against mocked HTTP: 11 static field queries in one query-mode request, 22 paper-scoped fake retrievals, six fake LLM calls, and no extra LLM call for the matrix. These checks do not validate live Jina responses, retrieval quality, provider token balance, or database isolation. The opt-in synthetic smoke script is prepared but was not run. Official contract findings, privacy implications, configuration, and remaining gates are in [Jina adapter notes](jina-embedding-adapter.md).

The V1 regression inventory's counts remain unchanged. The Jina adapter contract and offline analysis integration are now covered, while all eight V1 Chroma retrieval tests still need real pgvector replacements and Groq-specific generation tests remain deferred. No PostgreSQL, Supabase, Groq, frontend, or research API work was introduced.

During Phase 3A, V2's `origin` pointer was removed under the now-obsolete separate-GitHub-repository assumption. The later repository decision authorizes V2's `origin` to point to the shared ScholarLens GitHub repository. This historical note does not authorize agents to change Git configuration; remote configuration is user-managed. All future V2 branches originate from `v2`, and V2 pull requests target `v2`, never `main`.

## Phase 3B completed: Groq generation adapter with mocked HTTP

The new `backend/src/scholarlens/adapters/groq.py` adapts the historical V1 `src/scholarlens/generation.py` Groq transport behavior to the existing async `LLMClient` Protocol. It does not copy V1's blocking urllib transport, environment loader, Ollama branch, Streamlit callbacks, or model-specific `/no_think` directive. The existing `compat_payload.py` stays a pure historical budget fixture, not production transport. `PaperAnalysisCacheKey` now carries the concrete client's generation configuration identity so changing temperature, completion ceiling, reasoning effort or structured mode cannot reuse an incompatible in-memory analysis. Existing fake clients retain `model_id` fallback behavior.

`backend/tests/test_groq_adapter.py` replaces applicable V1 `tests/test_generation.py` Groq HTTP/configuration/schema/error/429 assertions with deterministic HTTPX MockTransport checks, and adds 503, malformed envelope, usage, cancellation, client lifetime and configuration-identity cases. `backend/tests/test_groq_workflows.py` exercises the actual V2 analysis, ordinary Q&A, cross-paper generation and batched verification, fail-closed verifier, abstention, and synthesis paths through the adapter. These tests do not establish account availability or live provider behavior. The corresponding V1 inventory rows are reconciled in [the regression inventory](v1-regression-inventory.md); Ollama selection and Streamlit rate-limit callbacks remain excluded from the Groq adapter, while equivalent bounded-wait behavior is tested through injected async sleep.

The three grouped analysis schemas have a `pattern` constraint omitted by V1's Groq payload adapter. The Phase 3B review correction changes the default to `schema_aware`: it recognizes only the exact three current Pydantic analysis schemas, omits `$defs.SupportedResponse.properties.value.pattern` from their provider copies, and sends them in strict mode because the remaining fields are required and objects closed. Cross-paper, verification and synthesis remain strict without that omission; ordinary Q&A has no structured mode. The original Pydantic regex still rejects whitespace-only supported values. Explicit `strict` mode rejects unadapted analysis schemas, and no rejected strict request falls back to best-effort mode. All live schema-keyword acceptance checks remain Phase 3C gates.

`backend/scripts/reconcile_groq_payload.py` compares synthetic actual HTTPX JSON request bytes with the historical Groq compatibility envelope. Rerun under the default schema-aware policy: analysis **4406 vs 4479 bytes**, cross-paper **4240 vs 4297**, verification **2602 vs 2608**, and synthesis **4063 vs 4157**. Every structured request is now marked strict. The differences reflect JSON serialization, provider-field/default changes and schema adaptation; they are not exact token deltas. Existing estimates for these synthetic cases are **629** analysis tokens under its separate formula, **1146** cross-paper tokens and **1109** synthesis tokens; verification has no separate workflow prompt estimator. Actual provider token counts are unknown until Phase 3C. All wire requests allocate at most 4096 completion tokens and request low reasoning effort. The historical Q1/Q2 fixture still differs by exactly three estimated tokens because `/no_think` was removed; neither fixture nor multipliers changed.

The opt-in synthetic smoke test is `backend/scripts/smoke_groq_generation.py --live`; Phase 3B does not execute it. No new dependency, database, API endpoint, frontend or production provider wiring is introduced. V1 remains read-only. The remaining gates are live Groq model/schema/token/latency checks, real Jina and pgvector retrieval quality and isolation, durable jobs, authentication, API/React evidence presentation, exports, and broader-domain verification evaluation.

## Sequence (planned)

1. Inventory V1 modules and behavioral tests against the Phase 0 audit. Record contracts and known limitations without rewriting them.
2. Migrate relevant behavioral tests and safe fixtures before moving core extraction, chunking, evidence mapping, structured validation, and comparison logic.
3. Move framework-independent research logic into the single V2 package. Preserve provenance and abstention contracts; use protocols for embeddings, inference, and persistence.
4. Add the Jina adapter (Phase 3A), then Groq with provider-mocked transport tests and separately approved live checks.
5. Add owner-scoped PostgreSQL/pgvector persistence, private document lifecycle, auth, and durable jobs in staged, separately tested slices; then frontend workflows, exports, and the interactive matrix. Validate end-to-end isolation and provenance.
6. Establish functional parity and evaluation baseline before topic ranking, hybrid retrieval, or verification improvements.

## Migration acceptance criteria

- Existing relevant behavior tests pass against V2, including invalid provider output, foreign evidence IDs, insufficient evidence, paper isolation, and deterministic comparison.
- Provider outputs never become authoritative source metadata; every rendered citation and export resolves to stored evidence.
- Workspace ownership is enforced for documents, retrieval, history, jobs, and exports, including cross-user negative tests.
- Evaluation reports raw counts and limitations; provider-dependent checks are distinguished from offline tests.
- No functionality is dropped merely because its current caller is not obvious.
