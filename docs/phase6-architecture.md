# Phase 6 architecture: approved plan

**Status:** Approved architecture and implementation roadmap. Phase 6A.1–6A.3 and 6A.4a–6A.4d are implemented and synthetically verified at their stated boundaries. Phase 6B.1 structured analysis, Phase 6B.2 deterministic comparison, Phase 6B.3 grounded multimodal Q&A, Phase 6C.1 claim verification, and Phase 6C.2 relationship verification are complete at their synthetic implementation boundaries. The finalized multimodal verification persistence format is the first supported format; intermediate unreleased 6C.1 verification records fail closed under the approved compatibility policy, while Phase 6B records and schema-v8 data remain supported. The 6C.1c and 6C.2b reports document exact versions and diagnostics. Pre-closeout full offline backend baseline: 968 passed, 1 pre-existing Starlette warning, and 175 subtests passed; post-closeout focused offline verification (covering `open_supported_relationship_assessment` and post-inference premise validation): 116 passed. Semantic accuracy remains unmeasured. Production research dispatch remains disabled. Phase 6C.3a shared workflow orchestration and deterministic finalization is implemented on schema v9 and passed the corrected-worktree full offline backend regression (1,008 passed, 0 failed, 175 subtests); it is ready for external review at the foundation boundary. Verified Q&A (6C.3b) and verified analysis (6C.3c) remain unimplemented. Synthesis (6C.4) remains planned. See the [Phase 6C.3a implementation report](phase6c3a-implementation-report.md), [Phase 6C.2b report](phase6c2b-implementation-report.md), the [Phase 6C.2a report](phase6c2a-implementation-report.md), [Phase 6C.1c closeout report](phase6c1c-implementation-report.md), [Phase 6C.1b report](phase6c1b-implementation-report.md), [Phase 6C.1a report](phase6c1a-implementation-report.md), [Phase 6B.1c closeout report](phase6b1c-implementation-report.md), [Phase 6B.2 implementation report](phase6b2-implementation-report.md), [Phase 6B.3 implementation report](phase6b3-implementation-report.md), [Phase 6A.1 report](phase6a1-implementation-report.md), [Phase 6A.3 report](phase6a3-implementation-report.md), [Phase 6A.4a report](phase6a4a-implementation-report.md), [Phase 6A.4b report](phase6a4b-implementation-report.md), [Phase 6A.4c report](phase6a4c-implementation-report.md) and [Phase 6A.4d report](phase6a4d-implementation-report.md).

Phase 5 and Phase 6B core workflows are merged into `v2`; PR #17 completed Phase 6C.1 at stable SHA `2e173bab29e942ba96439ce9e8d8957ac7d633e6`. The Phase 5 checkpoint baseline was 693 backend tests and 175 subtests. The final 6A.3 offline closeout suite passed 830 tests and 175 subtests; this is a test result, not a stable-branch claim.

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

### Approved Phase 6C decisions (C1–C5)

These decisions supplement D1–D11 and do not replace or renumber them.

#### C1 — Verification granularity

Verify context-preserving individual findings. Each application-owned candidate binds its persisted parent result, exact finding location and original text, scientific conditions, relevant limitations, paper/workspace ownership and canonical citations. Do not add an LLM claim-decomposition stage. Compound findings are not supported while a material assertion or condition remains unsupported or insufficiently established.

#### C2 — Evidence selection

Start with citation-first verification against original canonical multimodal evidence. Preserve necessary original text, table representations, figure crops and accepted caption relationships. Generated descriptions and previous answers are not scientific evidence. Permit at most one justified, bounded supplementary retrieval pass within the operation authorization; mark supplementary citations separately. Do not introduce an automatic retrieval-verification loop.

#### C3 — Response contract

Use `supported`, `unsupported` and `insufficient_evidence` as provider verdicts; `unverified` is workflow state only. Provider output contains only an application-assigned temporary claim alias, verdict, concise justification and evidence aliases. The application owns identities, provenance, configuration bindings and execution metadata. Require exact decision coverage, strict response validation and claim-specific evidence permission. Do not use confidence scores or rewrite claims.

#### C4 — Relationship verification

Phase 6C.2a implements the local relationship preparation and response-validation boundary in `core/relationship_verification.py`. It prepares explicit versioned relationship propositions from at least two authoritatively reopened supported premises from distinct papers. Candidates bind workspace and paper scope, proposition and scientific scope, ordered persisted result IDs, original finding identities, conditions, limitations, and premise evidence basis. A narrow stage context helper returns the exact revalidated claim batch and claim permission without opening sibling result rows. Preparation reconstructs original and supplementary sources from those permissions, validates historical bindings, resolves canonical source records at exact persisted snapshots, and builds a fresh multimodal manifest. Permissions remain premise-specific after canonical representation deduplication. Generated findings and verification justifications are context only. No relationship discovery or extra retrieval occurs.

The prepared response jointly assesses task, dataset, metric, baseline, method, experimental conditions and scope with `comparable`, `different`, `unknown` or `not_applicable` statuses. Established assessments need concise reasoning and evidence from each participating premise. Immutable batches and plans include deterministic greedy packing, actual Groq payload accounting, relationship-specific permissions, accurate original vs supplementary accepted-caption provenance with retained caption-to-target links, and exact response validation. Deterministic checks withhold otherwise supported verdicts for ineligible superiority, contradiction or contextual-difference claims while preserving the provider assessment. These checks enforce structural and application-owned consistency, not semantic truth. Phase 6C.2b (`core/relationship_workflow.py`) adds whole-plan revalidation (`revalidate_relationship_plan`), independent 2-to-5 paper operation enforcement, exact operation-level consent (`RelationshipConsentGrant`), compact continuation (`"relationship-verification-continuation-v1"`), per-stage premise revalidation, scheduler-only dispatch, post-inference premise validation before newly persisting assessments (`_verify_batch_premises_before_persist`), invalid-response diagnostics, atomic batch persistence on schema v8 with `required_premise` dependencies and `unverified` persisted status for withheld provider-supported assessments, authoritative historical reopening (`open_saved_relationship_assessment`, `open_saved_relationship_batch`, and finalization-gated `open_supported_relationship_assessment` / `RelationshipVerificationWorkflow.open_supported_assessment`), and durable restart recovery. Generic storage eligibility (`ResearchPersistence.validate_prerequisite_results`) does not replay provider response validation and MUST NOT be treated as authoritative semantic verification; future Phase 6C.3 and Phase 6C.4 consumers MUST reopen supported premises via `open_supported_verification_premise` / `ClaimVerificationWorkflow.open_supported_premise` and supported relationships via `open_supported_relationship_assessment` / `RelationshipVerificationWorkflow.open_supported_assessment` before verified finalization. See the [Phase 6C.2b report](phase6c2b-implementation-report.md).

#### C5 — Deterministic finalization (later)

Later assemble eligible supported conclusions separately from withheld and unresolved findings, preserving original candidates and verification records. Do not add an unrestricted post-verification generation request. Not implemented in 6C.1a.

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

1. **6C.1 implemented (Phase 6C.1a–6C.1c closeout):** Multimodal claim verification on SQLite schema v8.
   - **6C.1a.1 implemented:** authoritative historical reopening (`open_saved_analysis_group`, `open_saved_answer`) and verification candidate reconstruction (`candidates_from_persisted_result`, `verify_persisted_candidate`).
   - **6C.1a.2 implemented:** authoritative cross-parent multimodal evidence assembly (`assemble_verification_evidence`, `assemble_verification_evidence_from_parents`, `evaluate_table_policy_compatibility`, `VerificationEvidenceAssembly`, `ClaimEvidencePermission`) over deduplicated exact snapshot bindings with claim-specific alias/caption permissions, exact membership validation, and explicit table-policy/unavailable-representation/capacity/empty-parent outcomes.
   - **6C.1a.3 implemented:** immutable prepared verification batch contracts (`PreparedVerificationBatch`, `prepare_verification_batch`), Groq-compatible response schema without `uniqueItems`, temporary-alias-only verification prompts, deterministic capacity-aware multi-batch greedy planning (`plan_verification_batches`, `plan_verification_batches_from_parents`, `VerificationBatchPlan`, `PlannedCandidateOutcome`), batch-bound response validation (`validate_verification_response`), and self-validating canonical decisions (`ValidatedVerificationDecision`, `DecisionEvidenceReference`).
   - **6C.1b implemented (citation-only verification execution):** hardened `VerificationBatchPlan` uniqueness and bijection invariants, atomic multi-result persistence (`ResearchPersistence.save_result_bundles` on schema v8), exact operation confirmation and scheduler execution (`ClaimVerificationWorkflow`, `VerificationConsentGrant`, `VerificationConsentBoundary`, `VerificationContinuationDescriptor`, `VerificationWorkflowResult`), independently addressable claim verdicts (`supported`, `unsupported`, `insufficient`), selected-finding scope preservation on cross-paper parents, stage-scoped authoritative reopening (`open_saved_verification_claim`, `open_saved_verification_batch`), durable restart recovery (`recover_operation`), and the mandatory supported-premise consumption boundary (`open_supported_verification_premise`, `ClaimVerificationWorkflow.open_supported_premise`) combining authoritative saved-verdict reopening with `verified_finalization` prerequisite checks.
   - **6C.1c implemented (controlled supplementary retrieval & Phase 6C.1 closeout):** citation-only remains default; opt-in `VerificationSupplementaryPlan` performs at most one bounded same-paper, exact-historical-snapshot retrieval pass for one target candidate via Phase 6A.2 storage/index preflight (`_preflight_indexes`, `_validate_prepared_vector`, `_execute_query`) before final cloud authorization, without modifying `VerificationCandidate` or substituting newer snapshots; preserves per-claim `original` vs `supplementary` origin, prevents cross-claim supplementary borrowing, separates `evidence_basis` (`"citation_only"` vs `"expanded_with_supplementary"`) and `original_citation_sufficiency` (`"assessed_via_citation_only"` vs `"not_separately_assessed"`), binds compact `VerificationSupplementaryOutcome` (`"claim-verification-continuation-v2"`) inside durable authorization so reopening/recovery never re-run retrieval or require an active index; stamps finalized verdict payloads and continuation descriptors with `claim-verification-persistence-v1` and rejects unsupported intermediate records with a compatibility diagnostic; and isolates stage-local attempt/response loading failures inside `_validate_and_persist_batch` so independent completed batches still recover. Scientific semantic accuracy remains unmeasured; Phase 6C.2 relationship preparation plus subsequent finalization must consume supported premises exclusively via authoritative saved-verdict reopening (`open_supported_verification_premise` / `ClaimVerificationWorkflow.open_supported_premise`), never solely via generic `ResearchPersistence` semantic status checks.
   See the [6C.1a report](phase6c1a-implementation-report.md), [6C.1b report](phase6c1b-implementation-report.md) and [6C.1c report](phase6c1c-implementation-report.md).
2. **6C.2 implemented (Phase 6C.2a–6C.2b closeout):** Relationship verification on SQLite schema v8 (`core/relationship_verification.py`, `core/relationship_workflow.py`). Preparation reopens supported premises via `open_supported_verification_premise_context`, preserves original/supplementary/overlapping accepted-caption provenance with caption-to-target links, enforces 2-to-5 paper operation scope independently of per-batch limits, validates complete plans before consent and durable authorization (`revalidate_relationship_plan`), executes sequentially through the research scheduler after per-stage premise revalidation, revalidates premises after inference before newly persisting assessments (`_verify_batch_premises_before_persist`), persists assessments atomically with `required_premise` dependencies (`"unverified"` for withheld provider-supported verdicts) and explicit invalid-response diagnostics, and supports authoritative historical reopening without current provider registration or retrieval indexes (`open_saved_relationship_assessment`, `open_supported_relationship_assessment`) plus restart-safe recovery. Future 6C.3 and 6C.4 consumers MUST perform authoritative claim (`open_supported_verification_premise`) and relationship (`open_supported_relationship_assessment`) reopening rather than relying on generic storage eligibility before verified finalization. See the [Phase 6C.2a report](phase6c2a-implementation-report.md) and [Phase 6C.2b implementation report](phase6c2b-implementation-report.md).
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

The Phase 5 implementation reports and Phase 3/4 experimental reports remain historical records. Their results are evidence about the named checkpoints and experiments, not guarantees of present provider limits or proof of research quality. Phase 5 ingestion, canonical evidence, embedding, SQLite vector persistence and ranking are implemented. Phase 6A.1 and 6A.2 provide authoritative evidence preparation and retrieval-to-manifest integration. Phase 6A.3 provides typed multimodal inference, deterministic payload accounting, authorization, sequential scheduling, attempt classification, usage reconciliation and strict response parsing. Phase 6A.4a–d add durable records, authorization and inference checkpoints, single-executor recovery, source/dependency/cache eligibility, and deletion handling. Phase 6B.1–6B.3 implement structured analysis, deterministic comparison and grounded multimodal Q&A on schema v8. Phase 6C.1 claim verification (citation-only default and controlled single-pass supplementary retrieval) and Phase 6C.2 relationship verification are implemented and synthetically verified on schema v8; empirical semantic accuracy remains unmeasured. Production research dispatch remains disabled; no live inference is authorized by this architecture document. 6C.3a shared workflow foundations are implemented; verified Q&A (6C.3b) and verified analysis (6C.3c) remain planned, and research synthesis (6C.4) remains planned; API and frontend integration remain planned for Phase 7. See the implementation reports for tested boundaries and limitations.

## Phase 6C.3 approved architecture decisions

The approved V1–V10 decisions govern the 6C.3 checkpoints. Verified Q&A, structured analysis and future synthesis share durable orchestration and deterministic finalization, while retaining separate entry points and result contracts; existing grounded workflows remain independently usable, and persisted grounded results can be verified without regeneration (V1). Authorization remains progressive and exact for generation, claim verification and applicable relationship verification. Dependent payloads are prepared only after prerequisites exist; workflow ceilings reserve capacity but never authorize unknown future payloads or evidence disclosure (V2).

Individual findings and derived relationships are distinct. Relationships require explicit propositions and exact premise references; no all-pairs comparison, keyword classification or separate relationship-discovery request is authoritative (V3). Finalization preserves original findings, conditions, limitations, canonical citations and verification records. Only findings and relationships reopened through `open_supported_verification_premise` and `open_supported_relationship_assessment` may enter conclusions. Generic storage eligibility is structural only. Finalization performs no inference or rewriting (V4).

Partial results preserve independently supported findings and separately report unsupported, insufficient, withheld, unverified and operationally failed work. Empty eligible output is explicit abstention; coverage fractions are not confidence or accuracy scores (V5). Durable coordination reuses the scheduler, operation records, authorization contracts, persistence and recovery. Completed work is not regenerated, completed verification is not repeated, and requests with unknown remote outcomes are never silently replayed (V6).

Phase 6C.3b will add a versioned Q&A v2 result contract with explicit finding references and optional relationship propositions/premises. Q&A v1 reopening and grounded compatibility remain supported. Schema shape alone does not prove semantic atomicity; compound or disguised cross-paper assertions require defensive verification and adversarial tests (V7). Single-paper Q&A v1 and individual-paper analysis can qualify through claim verification. Legacy cross-paper Q&A v1 findings remain visible with their verification records but are excluded from verified conclusions because relationship dependencies are absent; they are never silently regenerated (V8).

A durable workflow ledger coordinates existing operations; it is not another scheduler or application job framework (V9). Workflow-wide token and dispatched-attempt ceilings account for authorized ceilings, reservations, reconciled use and uncertain consumption. Child capacity is reserved before authorization; only established non-consumption releases a reservation; increases require explicit authorization. Exact stage evidence authorization remains independently mandatory (V10).

Additional safeguards: reconstruct candidate inventory from authoritative parent results; preserve immutable finalized snapshots and create new deterministic revisions for additional verification; separate execution state from scientific outcome; retain original coverage including unavailable work; and fail closed on mismatched or corrupted verification records.

### Phase 6C.3a implementation status

Phase 6C.3a adds a versioned workflow contract and a schema-v9 additive SQLite ledger for workflow identity, scope, reservations, attempts, result associations, explicit relationship candidates, candidate execution outcomes and immutable finalization revisions. Schema v8 had no transactional cross-operation owner, reservation binding or cumulative workflow counters; schema v9 is therefore the minimal additive persistence change. Existing v8 operation and result records remain intact and authoritatively reopened. Workflow-managed dispatch binds scheduler authorization to a reserved child and reconciles dispatch outcomes against workflow accounting. Historical reuse is explicitly recorded with zero current inference consumption. Finalization reconstructs complete candidate inventory from persisted parents and registered explicit relationships; supported claims and relationships pass their authoritative semantic reopeners. Storage repeats this validation while holding a SQLite `BEGIN IMMEDIATE` transaction, then atomically writes the immutable snapshot, dependencies and revision association. This also prevents independently persisted dependency changes between validation and commit; workflow state-version checks reject stale new revisions. Historical reopening validates the exact stored revision and its own dependencies without consulting later workflow progress, current consent, model registrations or retrieval indexes. Identical semantic inputs are idempotent; added verification yields a new revision and leaves earlier snapshots intact. R3 adds scheduler-backed multi-operation accounting tests, synthetic recovery/relation-finalization acceptance, and focused dependency/concurrency tests. The verification scope is explicitly limited to available candidates; requested parent/group completion is left `not_assessed` for 6C.3b/6C.3c integrations.

The shared finalizer reconstructs original candidates through persisted-parent reopening, preserves candidate coverage, checks authoritative claim and relationship consumption boundaries, and persists deterministic immutable revisions with dependencies. Generic structural validation does not substitute for semantic reopening. Audit corrections bind explicit execution outcomes and fallback coverage to exact workflow reservation, authorization, role, stage and candidate membership. `verified-finalization-v2` snapshots carry revision-specific execution evidence, including attempt identities and outcomes; historical reopening validates those immutable bindings without comparing against mutable later stage state. Pre-extension v1 snapshots retain their compatible reopening path. The historical full run with four migration-test failures and the corrected-worktree full offline baseline of **1,008 tests, 0 failures and 175 subtests** (one Starlette deprecation warning) are retained in the implementation report. That full run is the pre-audit-correction baseline; the backend suite was not rerun after the isolated corrections. Targeted post-correction tests cover stage-specific claim and relationship outcomes, continuation, immutable historical coverage, and durable attempt-outcome binding. 6C.3b verified multimodal Q&A and 6C.3c verified structured analysis remain planned and unimplemented. 6C.4 research synthesis remains deferred; API/frontend and application job management remain Phase 7.
