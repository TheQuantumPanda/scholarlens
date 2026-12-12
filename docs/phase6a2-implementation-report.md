# Phase 6A.2 implementation report

## Scope and outcome

Phase 6A.2a–c implements the provider-independent retrieval foundation and its integration with the Phase 6A.1 canonical evidence preparation boundary. The implementation follows D3 and the 6A.2 acceptance gate in `phase6-architecture.md`. It does not claim semantic sufficiency or research-answer quality.

## Implemented contracts and module boundaries

- `core/research_retrieval.py` defines strict scoped retrieval requests/results, exact index bindings, per-query/per-paper coverage, independent query candidate pools, supplementary plans/outcomes and integrated preparation results.
- `core/retrieval.py` defines immutable `PreparedQueryVector` values bound to the exact query text and embedding configuration identity. The embedding service validates vector dimension, normalization and finite values when creating and reusing a vector. The cache exists only within one operation.
- `storage/retrieval.py` is the persisted index validation and exact-index ranking boundary. It validates workspace/index ownership, paper/document association, snapshot freshness, configuration, ready state and runtime provenance before query embedding. Existing ranking policies are reused for both single-index and selected-index retrieval.
- `embedding/service.py` exposes preflight, prepared-vector creation and exact-index vector reuse while retaining runtime-bound storage queries.
- Retrieval hits are revalidated and converted to 6A.1 `EvidenceCandidate` records. Integration deduplicates by canonical evidence identity in first-seen retrieval order, checks that duplicate bindings agree, then calls authoritative `resolve_candidates`, `assemble_representations` and `prepare_manifest`.

For structured analysis, each of the eleven existing targeted field queries retains its own paper-specific evidence pool. The final manifest may contain the union of deduplicated candidates, but `ResearchPreparationResult` retains the individual query pools, rankings, index bindings and coverage. General Q&A uses global query-aware ranking. Single-paper, cross-paper and synthesis retrieval retain the selected per-paper behavior defined by their task mode.

## Supplementary retrieval

An operation may supply one `SupplementaryRetrievalPlan` with an explicit query, target papers, trigger kind and candidate bound. It runs only when the requested query/papers show an empty-retrieval gap, or when a selected candidate has the exact requested unavailable representation. It uses existing ranking policy behavior and reuses a prepared vector when query and configuration identities match. Initial candidates remain first in priority order; supplementary candidates are appended only when their canonical identity is new. Results record whether the pass was skipped, empty or returned candidates, together with explicit reasons.

There is no automatic retry, second supplementary pass, coverage balancing or new ranking algorithm. Supplementation cannot claim semantic sufficiency.

## Guarantees and distinctions

- Every selected persisted index is preflighted before any query embedding, through the storage boundary rather than orchestration SQL.
- Workspace, paper, document, PDF fingerprint, snapshot, extraction revision, pipeline, schema, index and embedding identities are checked against persisted records before embedding, including empty-result paths.
- Supplementary retrieval repeats the exact-index preflight before it embeds or reuses a vector, and rejects a changed operation configuration or invalidated index. Its ranking policy and candidate bound come from the explicit supplementary plan.
- Empty retrieval is represented independently from a prepared manifest. Unavailable representations appear as manifest exclusions; capacity exclusions remain separate. Invalid identities and index state raise integrity errors.
- Capacity management remains the authoritative 6A.1 behavior. It can exclude evidence atomically and does not truncate original text or image payloads.
- Genuine PNG crop bytes pass through the integrated manifest path and remain bound to their canonical evidence and asset identity.
- No provider SDK, FastAPI, new dependency, real embedding model or external inference was added or executed for this milestone.

## Verification

- Focused 6A.2 and directly affected 6A.1/Phase 5 retrieval suites: **95 passed**.
- Final focused 6A.2 and directly affected 6A.1/Phase 5 retrieval suites: **108 passed**.
- Full locked offline backend suite, run once after final review corrections: **761 passed, 175 subtests passed**, with one existing Starlette deprecation warning about `httpx` in `starlette.testclient`.
- `git diff --check`: passed.

Tests use fake embedders and disposable local repositories/indexes. The image integration test uses the repository's genuine PNG fixture. These establish deterministic contract and component interaction behavior, not empirical semantic performance.

## Limitations and review readiness

There is no human-annotated research corpus evaluation, token estimation, provider serialization, authorization, quota scheduling, operation persistence or inference integration. A representation gap can prompt one caller-authored supplementary query but cannot ensure that retrieval finds a scientifically relevant replacement. Coverage counts indicate retrieved candidates only. Independent source review is ready; the 6A.2 gate is not evidence of semantic accuracy.
