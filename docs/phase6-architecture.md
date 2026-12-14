# Phase 6 architecture: approved plan

**Status:** Approved architecture and implementation roadmap. Phase 6A.1–6A.3 and 6A.4a–6A.4d are implemented and synthetically verified at their stated boundaries. Phase 6B.1 structured analysis, Phase 6B.2 deterministic comparison and Phase 6B.3 grounded multimodal Q&A preparation/execution are implemented and synthetically verified on schema v8; semantic accuracy remains unmeasured. Production research dispatch remains disabled. See the [Phase 6B.1c closeout report](phase6b1c-implementation-report.md), [Phase 6B.2 implementation report](phase6b2-implementation-report.md), [Phase 6B.3 implementation report](phase6b3-implementation-report.md), [Phase 6A.1 report](phase6a1-implementation-report.md), [Phase 6A.3 report](phase6a3-implementation-report.md), [Phase 6A.4a report](phase6a4a-implementation-report.md), [Phase 6A.4b report](phase6a4b-implementation-report.md), [Phase 6A.4c report](phase6a4c-implementation-report.md) and [Phase 6A.4d report](phase6a4d-implementation-report.md).

Phase 5 is closed. PR #14 is merged into `v2`; the last recorded stable HEAD is `6b638a301268ac437cf89b168b6760aa11f1b72c`. The Phase 5 checkpoint baseline was 693 backend tests and 175 subtests. The final 6A.3 offline closeout suite passed 830 tests and 175 subtests; this is a test result, not a stable-branch claim.

This document is the authoritative record of the approved Phase 6 architecture. It distinguishes the implemented Phase 5 foundations and existing Phase 3 research logic from planned Phase 6 behavior. The roadmap is a sequence of logical milestones, not a required PR breakdown. Phase 6 delivers backend research intelligence; Phase 7 covers API integration, application job management and frontend integration.

## Product and evidence workflow

Indexed canonical evidence is the foundation of research intelligence. Structured paper analysis is optional and is not a prerequisite for Q&A, verification or synthesis. Existing analyses may guide later retrieval but never replace original scientific evidence. The MVP has one active, locally persisted research workspace with one to five papers.

Retrieval and inference workflows must preserve application-owned paper, workspace, document, snapshot and evidence identity. Provider output cannot supply or override provenance. Structural validation, provenance validation and semantic verification are distinct stages. Insufficient evidence is explicit; unsupported claims and relationships cannot become verified conclusions. Capacity or evidence-assembly limits must not be disguised as scientific insufficiency.

## Approved decisions

### D1 — Evidence-first product workflow

Canonical indexed evidence is the primary source for research intelligence. Analysis is optional and may assist retrieval without replacing source evidence. Initial product scope is one locally persisted active workspace containing one to five papers.

### D2 — Adaptive multimodal evidence assembly

Select evidence deterministically according to task requirements, modality, extraction quality and available budgets. Preserve original text, table representations, original image crops and accepted caption relationships. A table may require cells, a crop or both. Generated descriptions cannot replace essential visual evidence. Preserve scientific conditions and extraction limitations.

Each request has an immutable evidence manifest mapping temporary aliases to canonical evidence and to the exact transmitted representations. Multiple representations of one canonical object are not independent scientific evidence. Do not silently truncate essential evidence or report capacity limits as scientific insufficiency.

### D3 — Task-aware retrieval orchestration

Reuse Phase 5 retrieval infrastructure. General questions use global query-aware retrieval; explicit paper scope is enforced before ranking; structured analysis uses field-specific retrieval; cross-paper operations retrieve candidates independently per paper. Support bounded deterministic query decomposition for known research workflows. Reuse query vectors only when existing identity and runtime checks remain satisfied. Permit at most one justified supplementary retrieval pass within operation limits.

Candidate coverage and semantic sufficiency are separate. Do not force irrelevant evidence into final context to balance paper representation. Candidate counts, selection thresholds and supplementary-pass triggers are evaluation parameters, not settled constants. Phase 5 ingestion, embedding, canonical evidence, vector persistence and ranking are frozen except for genuine correctness defects.

### D4 — Groq inference architecture

Groq is the only required external AI inference provider. Qwen 3.8 27B is the provisional primary reasoning candidate based on historical experiments; this is not a current availability or reliability guarantee. Generation and verification roles are independently configurable. Extend and reuse the existing Groq adapter and provider-independent inference boundary with typed text and multimodal messages, strict structured responses and application-owned validation.

Preserve GPT-OSS compatibility and legacy regression coverage. Use non-streaming inference with workflow-level progress. Disable automatic model/provider fallback. Do not change configured models or `.env` files under this architecture decision. Provider capabilities, model availability and semantic reliability need separate validation.

### D5 — Quota management and authorization

Use a centralized, sequential, quota-aware inference scheduler while allowing safe concurrent local preparation. Distinguish model context limits, provider rate limits and user-authorized operation budgets. Conservatively account for text, schemas, image costs and completion reservations; reconcile usage against validated provider information. Historical provider limits are observations, not guaranteed current limits.

Require informed, operation-level authorization enforced by the backend and disclose only necessary selected evidence. A scope or budget overrun requires new authorization. Initially disable automatic retries. Support cancellation and explicit recovery; treat interrupted requests with unknown remote outcomes conservatively. Local ingestion, indexing, retrieval and evidence inspection never dispatch cloud inference.

### D6 — Structured paper analysis and comparison

Retain eleven fields in three independent extraction groups per paper:

| Group | Fields |
|---|---|
| Research framing | Research problem; research question; research gap; contributions |
| Technical approach | Methodology; dataset; proposed method |
| Evaluation and outcomes | Evaluation metrics; key results; limitations; future work |

Introduce adaptive multimodal grounding, group-level persistence and recovery, configuration-aware cache reuse, partial results, mandatory structural and provenance validation, and optional semantic verification. The nominal workload is three generation requests per uncached paper, excluding verification, retries and capacity-driven splitting.

Comparison matrices are deterministic and require no new inference when relevant analyses exist. Numerical differences alone do not establish scientific superiority.

### D7 — Research Q&A

Provide two explicit modes: (1) grounded Q&A with structural and provenance validation; and (2) verified Q&A with additional claim and applicable relationship verification. Grounded Q&A is implemented in Phase 6B.3, including single- and multi-paper questions; text, table and figure evidence; explicit paper scope; structured answers with canonical citations; partial answers and abstention; and locally persisted Q&A history. Verified Q&A remains planned for Phase 6C.

Initial MVP queries are independent operations. Unrestricted conversational memory, external knowledge retrieval and automatic LLM intent classification are excluded. Previously generated answers are never authoritative scientific evidence.

### D8 — Claim and relationship verification

Combine deterministic and semantic verification while keeping structural validation, provenance validation and semantic verification separate. Verify both individual claims and derived relationships. Scientific verdicts are `Supported`, `Unsupported` and `Insufficient evidence`; `Unverified` is a workflow state, not a verdict.

Verification uses original multimodal evidence, application-owned identifiers and strict exact-key contracts. Start with at most fifteen decisions per batch, further bounded by evidence size, dependencies and authorized budget. Explicitly assess applicable context dimensions: task, dataset, metric, baseline, method, experimental conditions and scope. Unknown differences are not established differences.

Reject invalid responses and prevent unsupported premises or relationships from becoming verified conclusions. Do not add automatic self-correction loops. Same-model verification does not guarantee independent judgment or semantic correctness.

### D9 — Research synthesis

Synthesis is evidence-first and analysis-assisted across two to five selected papers, for explicit topics and predefined research aspects. Retain `Consensus`, `Potential disagreement` and `Insufficient evidence`. Verify claims and relationships before finalizing findings.

Represent per-paper positions, applicable experimental conditions, supporting evidence, unresolved aspects and qualified relationships. Consensus is limited to its established scope and participating papers. Different results do not automatically establish direct contradictions. Persist candidate synthesis before dependent verification, then finalize eligible findings deterministically without another unrestricted generation request.

### D10 — Persistence, execution and recovery

Extend existing SQLite storage additively; do not redesign Phase 5 storage. Document conceptual contracts for research operations, authorization records, execution stages, inference attempts, immutable evidence manifests, research results, verification decisions and result dependencies. Prefer versioned Pydantic payloads with relational ownership, identity and status metadata.

Use transactional stage-level checkpoints and persist completed parent stages before dependent inference. Keep historical research results separate from reusable caches. Cache validity accounts for relevant source snapshots, index and embedding identities, retrieval configuration, model settings, prompt versions and schema versions.

Never silently redispatch a request with unknown remote outcome. Preserve completed valid work across restart, cancellation and partial failure. Handle missing source assets and workspace deletion consistently with local data ownership and privacy. Use local asynchronous orchestration; do not add Redis, Celery, distributed workers or a second job-management system.

### D11 — MVP scope and implementation order

Phase 6 delivers the backend research intelligence layer. Phase 7 handles API integration, application job management and frontend integration. Excluded from this MVP are autonomous research agents, unrestricted conversational memory, automated literature review generation, custom extraction schemas, research knowledge graphs, external literature discovery, multi-model verification ensembles, statistical meta-analysis, local generative LLM requirements, cloud embedding fallback and distributed execution infrastructure.

## Workflows and boundaries

The planned operation boundary begins with local scope selection and retrieval. It assembles only relevant canonical evidence into a typed, immutable request manifest; checks evidence coverage, representation identity and capacity; obtains backend-enforced operation authorization; then dispatches through the provider-independent inference boundary to the configured Groq adapter. Application validation resolves returned references against the manifest and canonical source records. Workflows persist checkpoints and results locally. Semantic verification is an explicit later step where required, and final output preserves partiality, abstention and unverified states.

The core remains independent of FastAPI and provider SDKs. Provider adapters sit behind narrow protocols. Existing Phase 5 persistence, ingestion, embedding, evidence and retrieval behavior remains the foundation; new work must not bypass ownership checks or make generated text authoritative evidence.

## Existing code and proposed reuse

These modules exist today and contain useful Phase 3 logic and compatibility behavior. Their existence does not mean the Phase 6 workflows below are implemented or integrated with Phase 5 canonical multimodal retrieval and persistence.

| Existing component | Proposed Phase 6 reuse |
|---|---|
| `core/analysis.py` | Retain the eleven fields, grouped extraction, evidence selection and validation logic; adapt grounding, persistence and recovery to canonical multimodal evidence. |
| `core/comparison.py` | Reuse deterministic analysis-to-matrix construction and cache concepts; ensure comparisons do not imply superiority from numeric differences. |
| `core/qa.py` | Reuse grounded question/answer logic and abstention behavior; add canonical multimodal evidence assembly, explicit scope and local history. |
| `core/cross_paper.py` | Reuse paper-aware candidate and cross-paper claim logic while moving its retrieval inputs to Phase 5 canonical evidence and task-aware orchestration. |
| `core/verification.py` | Preserve strict exact-key validation, deterministic checks and verdict semantics; extend to original multimodal evidence and relationship/context verification. |
| `core/synthesis.py` | Reuse synthesis classifications and candidate-finding logic; add durable pre-verification persistence and verified deterministic finalization. |
| `core/ports.py` | Extend provider-independent boundaries only as needed for typed multimodal requests and results; keep application/provider dependencies out of core. |
| `adapters/groq.py` | Extend the existing adapter for typed text and multimodal messages while retaining strict structured output, GPT-OSS compatibility and tested transport behavior. |

Legacy text-only retrieval contracts remain for compatibility but are not the authoritative foundation for new multimodal workflows. Do not prescribe physical schemas, module layouts or class names before implementation-level investigation.

## Implementation roadmap

### Phase 6A — Research intelligence foundation

1. **6A.1:** Canonical research evidence contracts and adaptive multimodal assembly.
2. **6A.2:** Task-aware retrieval orchestration.
3. **6A.3:** Multimodal inference gateway, authorization and quota scheduling.
4. **6A.4:** Research execution and persistence foundation.
   - **6A.4a implemented:** Additive SQLite contracts and immutable record storage.
   - **6A.4b implemented:** Durable consent, cancellation/revocation, guarded pre-dispatch reservations and atomic attempt completion checkpoints.
   - **6A.4c implemented:** Single-executor restart recovery, conservative interrupted-attempt handling, durable provider windows/cooldowns, dependency and cache eligibility checks, source-status tracking and workspace-owned research deletion.
   - **6A.4d implemented:** Executor ownership safeguards, authoritative prerequisite and reusable-result validation, subprocess recovery and crash-boundary coverage, restart-safe deletion/quota checks, migration/FK verification and full offline regression.

No production inference workflow becomes dispatchable before its required authorization and persistence contracts exist.

### Phase 6B — Core research workflows

1. **6B.1 implemented:** Multimodal structured paper analysis, durable group execution, recovery, cache reuse, and atomic paper-operation authorization. See the 6B.1c closeout report for verified boundaries and limitations.
2. **6B.2 implemented:** Deterministic comparison matrix over revalidated persisted structured-analysis results. See the [Phase 6B.2 report](phase6b2-implementation-report.md).
3. **6B.3 implemented:** Provider-independent grounded multimodal Q&A preparation, exact-request consent, scheduler execution, durable answer reopening and completed-response recovery. See the [Phase 6B.3 report](phase6b3-implementation-report.md).

### Phase 6C — Advanced research intelligence

1. **6C.1:** Multimodal claim verification.
2. **6C.2:** Relationship and scientific-context verification.
3. **6C.3:** Verified research Q&A and analysis.
4. **6C.4:** Research synthesis.
5. **6C.5:** Integration, controlled evaluation, closeout and Phase 7 handoff.

These milestones are logical sequencing, not mandatory individual pull requests.

## Acceptance gates

Each subphase needs its own gate before dependent milestones proceed. Deterministic tests establish contracts and failure handling; synthetic integration tests establish component interaction on controlled inputs; empirical semantic evaluation establishes measured behavior only for its evaluated corpus and protocol. These forms of evidence are complementary and must not be conflated. Preserve the reported Phase 5 baseline (693 backend tests and 175 subtests) and add meaningful failure-mode coverage without weakening legacy regression coverage.

| Subphase | Acceptance gate |
|---|---|
| 6A.1 | Deterministic ownership, identity, exact representation, modality, extraction-quality, table-cell/crop, accepted-caption, budget and immutable-manifest checks; fail closed on missing assets and representation mismatch. Synthetic assembly cases must show essential visual evidence is retained and capacity is reported distinctly from insufficiency. |
| 6A.2 | Deterministic tests for global, explicitly paper-scoped, field-specific and independent per-paper retrieval; query decomposition bounds; query-vector identity; one supplementary pass maximum; coverage/sufficiency distinction; no forced irrelevant balancing. Synthetic cross-paper integration must expose per-paper coverage. Evaluate thresholds empirically before fixing them. |
| 6A.3 | Deterministic authorization, sequential scheduling, conservative accounting, usage reconciliation, no automatic retries/fallback, cancellation and unknown-outcome handling. Synthetic provider tests cover typed text/image/table messages and invalid structured responses. Separate empirical checks are required for model capability, availability, semantic quality, costs and latency; no historical quota limit is a guarantee. |
| 6A.4 | Deterministic transactional checkpoint, dependency, cache identity, ownership, restart, cancellation, partial failure, missing asset and deletion tests. Inject failures around each persistence/dispatch boundary, including a remote request with unknown outcome, and prove no silent redispatch and preservation of completed valid work. |
| 6B.1 implemented | Structural and provenance failures reject; partial field/group recovery works; cache reuse changes when relevant identities change; multimodal synthetic cases preserve conditions and limitations; recovered historical output is distinct from current cache eligibility. Empirical field correctness and cost/latency remain separate measurements. |
| 6B.2 implemented | Deterministic stable matrix from persisted eligible analyses, including missing/partial fields, canonical citations and explicit conditions; no inference or implicit analysis call. Numeric differences do not imply superiority, consensus, contradiction or comparability. |
| 6B.3 implemented | One to five explicitly scoped papers; task-aware retrieval and authoritative multimodal manifests; one typed scheduler request after exact authorization; canonical per-finding citations and local durable history/recovery; semantic status remains unverified. |
| 6C.1–6C.3 | Exact-key, provenance, verdict, claim withholding and workflow-state checks; explicit insufficient evidence; synthetic malformed, incomplete and context-sensitive cases; applicable relationship checks. Human-judged semantic evaluation is required; same-model agreement is not proof. |
| 6C.4 | Deterministic candidate persistence and eligibility/finalization; synthetic scope, consensus, qualified disagreement, unresolved conditions and unsupported relationship cases across two to five papers. Human-annotated relationship judgments assess semantic quality. |
| 6C.5 | End-to-end deterministic and synthetic integration, controlled human-annotated evaluation, regression baseline, recovery evidence, limitations and Phase 7 handoff. Passing tests alone does not establish semantic accuracy. |

### Phase 6A.2 implementation status

The 6A.2a–c retrieval foundation and integration are implemented in the provider-independent research core. Before embedding, storage preflight validates exact index ownership, readiness, configuration, runtime binding, and caller-supplied PDF fingerprint, extraction revision, pipeline, schema and snapshot identities. Supplementary work repeats preflight against the original operation configuration before embedding or reusing a vector. Operation-local vectors bind exact query and configuration identities. The integration preserves per-query/per-paper candidate pools and passes deduplicated canonical candidates through the authoritative 6A.1 preparation boundary. One explicitly planned, bounded supplementary query may run only for an observed supported retrieval or representation gap. Empty retrieval, representation exclusions, capacity exclusions and integrity failures remain distinct. These deterministic and synthetic integration tests establish contract behavior; they do not establish semantic sufficiency or research-answer quality. Supplementary retrieval does not retry automatically or introduce new ranking behavior.

## Evaluation plan

The planned academic comparison has four conditions: **A. Plain LLM; B. Text-only RAG; C. Multimodal RAG without additional verification; D. Full ScholarLens with claim and relationship verification.** Human-annotated reference judgments are the primary evaluation standard. Track correctness, evidence grounding, unsupported claims, relationship classification, completeness, abstention, latency and token consumption. Preserve denominators and failures, separate synthetic integration from real-paper evaluation, and document corpus, prompts, schemas and configuration identities. Do not infer general accuracy from a narrow benchmark or connectivity check.

Historical risk evidence to carry forward:

- Phase 4A synthetic E4 correctly classified only **2 of 4** expected semantic statuses, despite structurally valid output. This is direct evidence that schema validity does not establish verifier quality. See the [Phase 4A report](phase4a-experimental-report.md).
- Phase 5C.4B reported cross-paper Complete@5 and Complete@10 of **0/5** on its five cross-paper benchmark cases under ungrouped Policy C. This motivates orchestration evaluation; it is not a claim that the planned retrieval design has passed. See the [Phase 5C.4B report](phase5c4b-implementation-report.md).
- The historical Cedar/Dune synthesis case supported individual observations but introduced unsupported contextual differences. The source fixture establishes the same Dune dataset and mean-position-error metric; individually supported claims did not establish the generated relationship note. See the [Phase 3 handoff](phase3-handoff.md) and [Phase 3C synthetic plan](phase3c2-live-plan.md).
- Multimodal request cost and practical inference latency remain unknown. Image representation cost, provider accounting and workflow pacing need controlled measurement.
- Synthetic crash-boundary and unknown-remote-outcome tests cover the implemented Phase 6B workflows. Production dispatch remains disabled; semantic accuracy and provider behavior remain unmeasured.
- Passing software tests, strict schemas, valid citations or same-model verification do not by themselves establish semantic accuracy.

## Unresolved implementation parameters

The approved architecture intentionally leaves implementation-level decisions open: candidate counts and ranking/selection thresholds; query decomposition rules and supplementary-pass triggers; token estimator calibration; provider/model availability and role configuration; workflow-specific cache policy; workflow checkpoint granularity; and semantic evaluation thresholds. The current persistence and scheduler boundaries implement stage-level checkpoints, single-executor recovery, cancellation/revocation and conservative unknown-outcome handling; they do not choose actual workflow policies. Resolve remaining parameters through implementation investigation and controlled evaluation.

## Deferred scope

The exclusions in D11 are binding for the MVP. No autonomous agents, unrestricted conversation memory, automatic literature review, custom extraction schemas, research graph, external literature discovery, model ensemble, meta-analysis, local generation model requirement, cloud embedding fallback or distributed execution system is part of Phase 6. API and frontend integration belong to Phase 7.

## Repository status and provenance

The Phase 5 implementation reports and Phase 3/4 experimental reports remain historical records. Their results are evidence about the named checkpoints and experiments, not guarantees of present provider limits or proof of research quality. Phase 5 ingestion, canonical evidence, embedding, SQLite vector persistence and ranking are implemented. Phase 6A.1 and 6A.2 provide authoritative evidence preparation and retrieval-to-manifest integration. Phase 6A.3 provides typed multimodal inference, deterministic payload accounting, authorization, sequential scheduling, attempt classification, usage reconciliation and strict response parsing. Phase 6A.4a–d add durable records, authorization and inference checkpoints, single-executor recovery, source/dependency/cache eligibility, and deletion handling. Phase 6B.1–6B.3 implement structured analysis, deterministic comparison and grounded multimodal Q&A on schema v8. Production research dispatch remains disabled; no live inference is authorized by this architecture document. Verified Q&A, semantic verification and synthesis remain planned for Phase 6C; API and frontend integration remain planned for Phase 7. See the implementation reports for tested boundaries and limitations.
