# Phase 6C.2a implementation report

## Status

The initial relationship preparation and response-validation checkpoint (`Phase 6C.2a`) passed focused offline tests and directly affected foundation suites at its local synthetic boundary. Relationship execution, consent, result persistence, and recovery remained out of scope for `6C.2a` and were subsequently completed in Phase 6C.2b; see the [Phase 6C.2b report](phase6c2b-implementation-report.md) for the completed Phase 6C.2 boundary.

## Implemented interfaces

- `core/verification_workflow.py` adds `open_supported_verification_premise_context`. It consumes a premise through `open_supported_verification_premise`, reconstructs the exact verification stage, revalidates the requested claim, and returns its authoritative batch and claim permission without requiring sibling result rows.
- `core/relationship_verification.py` defines `RelationshipCandidateInput`, `RelationshipProposition`, `RelationshipCandidate`, `RelationshipPremise`, `RelationshipPlan`, `PreparedRelationshipBatch`, `RelationshipEvidencePermission`, canonical `RelationshipEvidenceReference` records, and `ValidatedRelationshipBatch` / `ValidatedRelationshipAssessment`.
- `plan_relationship_batches` authoritatively opens each distinct requested result once per planning call, builds relationship candidates only from supported findings in distinct papers, constructs fresh exact-snapshot multimodal manifests, serializes typed requests, prepares real Groq payloads, accounts those payloads, and greedily packs up to fifteen relationship decisions per request.
- `revalidate_relationship_batch` rebuilds a prepared batch from authoritative supported premises before a later consent or dispatch boundary.
- `validate_relationship_response` uses duplicate-key rejecting JSON parsing and JSON-mode Pydantic validation for tuple fields. It checks exact decision coverage, exact seven-dimension coverage, aliases, evidence permission, evidence uniqueness, premise coverage, and context requirements. It produces canonical verdict and context evidence references with historical `EvidenceCandidate` bindings and original, supplementary, or accepted-caption associations.
- Digests recursively normalize Python-mode values and encode raw bytes with base64 before hashing. This supports image-bearing manifests without changing shared Pydantic configuration.

## Evidence and scientific policy

Each selected premise contributes only its authoritative `permitted_evidence_ids` from its verification-stage `ClaimEvidencePermission`. Original citations, supplementary evidence, accepted captions, historical source bindings, extraction limitations, evidence basis, and original-citation sufficiency are retained. Other findings from the same claim batch are excluded. Shared canonical evidence is assembled once, while each relationship and premise retains separate permissions.

Fresh preparation uses canonical `resolve_candidates`, `assemble_representations`, `prepare_manifest`, and `validate_prepared_manifest`. Missing or conflicting bindings, missing assets, required-representation exclusions, incompatible table policies, and capacity limits produce explicit preparation outcomes. No supplementary retrieval runs.

`RelationshipProposition` names material dimensions, and contextual-difference propositions name target dimensions. Deterministic eligibility withholds unqualified supported superiority unless comparable task, dataset, metric, experimental-condition, and scope assessments are established. A baseline is required when the proposition marks it material. Method differences alone do not invalidate comparisons. Direct contradiction requires established comparability for task, dataset, metric, experimental conditions, and scope, plus baseline comparability when declared material. Agreement must establish its declared material dimensions. Contextual difference must be established in the named dimensions. Withheld assessments retain the provider verdict and cannot qualify as eligible supported relationships.

These checks validate application-owned structure and consistency. They do not establish semantic truth or model accuracy.

## Offline verification

The new relationship suite uses persisted SQLite analysis and claim-verification results and the existing mock Groq transport to create genuine supported and unsupported premises. It covers actual text, table-cell, and image request preparation; payload/accounting identity binding; tuple conversion from decoded JSON; malformed and duplicate-key JSON; missing, duplicate, and unexpected context content; alias and permission enforcement; canonical evidence return; supported agreement and contextual difference; superiority and contradiction withholding; supplementary premises from separate operations; unrelated finding exclusion; shared evidence deduplication; table-policy incompatibility; capacity, budget, and request limits; fifteen-decision splitting; and authoritative batch revalidation.

Preparation and validation tests assert zero relationship HTTP calls. The mock transport is used only to create the persisted claim premises.

`cd backend && UV_CACHE_DIR=/tmp/scholarlens-v2-uv-cache uv run --locked --offline pytest -q tests/test_relationship_verification.py tests/test_claim_verification.py tests/test_verification_workflow.py` — **45 passed** in 191.37 seconds. After the final prompt-alias and plan-membership checks, `cd backend && UV_CACHE_DIR=/tmp/scholarlens-v2-uv-cache uv run --locked --offline pytest -q tests/test_relationship_verification.py` — **10 passed** in 92.36 seconds.

The stable full-backend baseline remains **951 tests and 175 subtests**. No full backend rerun is included in this checkpoint.

## Changed files

- `backend/src/scholarlens/core/relationship_verification.py`
- `backend/src/scholarlens/core/verification_workflow.py`
- `backend/tests/test_relationship_verification.py`
- `backend/tests/test_verification_workflow.py` for a reusable table-cell fixture option
- `docs/phase6-architecture.md`
- `docs/phase6c2a-implementation-report.md`

## Remaining boundaries

Within the `Phase 6C.2a` checkpoint itself, no relationship inference dispatch, consent integration, relationship-result persistence, recovery, verified Q&A, synthesis, or deterministic finalization was added. Phase 6C.2b subsequently completed the remaining caption-provenance, whole-plan revalidation, scheduler-backed execution, atomic result persistence, authoritative reopening, and recovery boundaries; see the [Phase 6C.2b implementation report](phase6c2b-implementation-report.md). Verified Q&A/analysis (`6C.3`) and synthesis (`6C.4`) remain future work, and production research dispatch remains disabled. Human-judged evaluation of relationship correctness, context comparability, calibration, and real-paper performance remains future work.
