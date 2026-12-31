# Phase 6C.5b.1a implementation report

## Outcome

Implemented the experimental no-evidence request, explicit authorization, dedicated local persistence, and scheduler/typed Groq transport path. No live provider request was made. Schema v9 and frozen benchmark artifacts were not changed. This report covers only Phase 6C.5b.1a; text-only indexing, runner integration and scoring remain deferred.

## Baseline and changed files

Read-only Git inspection found branch `feat/v2-phase6c-research-synthesis` at `a6c33efcefc55075c9405746ce7d837c2b7a5322` (`docs(v2): close Phase 6C.5a benchmark preparation`). The only pre-existing untracked path was `evaluation/phase6c5/`; it was preserved.

- `backend/src/scholarlens/core/evaluation_inference.py` defines the strict task/request/authorization and response contracts. The request allowlist binds exact task text, permitted paper scope, task scope, registered settings, and a fixed versioned response schema. Q&A has findings, conditions, limitations, relationship propositions and abstention. Analysis has the three existing groups and all 11 existing field names. Synthesis has five fixed aspects with per-paper positions. No response contract accepts evidence references.
- `backend/src/scholarlens/storage/evaluation_inference.py` adds the local SQLite sidecar store. A single guarded attempt row owns attempt state, request/payload/accounting identity, reserved tokens, usage, response/failure and provider association. In-flight attempts become terminal `unknown` on recovery.
- `backend/src/scholarlens/core/research_scheduler.py` adds `authorize_no_evidence` and `dispatch_no_evidence`. The path uses explicit consent, the existing scheduler lock and provider quota admission, existing production executor exclusion, registered client/accounting validation, and the existing single-use `DispatchApproval` boundary.
- `backend/src/scholarlens/adapters/groq.py` narrowly accepts `EvaluationNoEvidenceRequest` in the existing typed Groq registration and transport. Evidence-bound request construction and validation remain unchanged.
- `backend/src/scholarlens/storage/research.py` adds `record_external_provider_event`, an idempotent write to the existing provider quota table. No production research result or manifest row is created.
- `backend/tests/test_evaluation_no_evidence.py` adds synthetic request, authorization, dispatch, durable result, and unknown recovery coverage.
- `docs/phase6-architecture.md` records E8.2 behavior and compatibility boundaries.

## Dispatch, accounting and recovery

The exact typed request serializes only allowlisted task and scope metadata. The registered provider constructs its exact outbound bytes; `RequestAccounting` is computed and revalidated against those bytes. Authorization binds request, payload, task, provider, model, client configuration, accounting profile, accounting result identity, request count, token budget, expiry and consent receipt.

At permit consumption, the scheduler first commits the evaluation attempt. It then writes the same stable provider event identity into the existing production quota ledger. Provider dispatch starts only if both writes succeed. The existing scheduler lock and executor lease exclude competing production/evaluation dispatch in the process. On recovery, quota events from both stores are merged and duplicate stable identities are counted once; conflicting duplicate values fail closed. Rate-limit cooldowns are persisted in the evaluation sidecar and mirrored into the existing production cooldown table.

The two independent SQLite transactions are not atomic together. The evaluation attempt is authoritative. A crash after its write but before the production quota mirror or transport conservatively leaves a consumed/unknown attempt; it cannot auto-dispatch again. A completed response is reopened from the evaluation attempt. Response persistence failure leaves the attempt in-flight for recovery to classify unknown. Actual provider usage is recorded as provider-reported when supplied and unavailable otherwise; unavailable is not zero.

The evaluation sidecar defaults to a file next to the production research database, so scheduler instances on the same local repository restore the same evaluation events. Existing production event rows retain all evaluation quota reservations even if the sidecar becomes inaccessible. No cross-store atomicity is claimed.

## Verification

Focused command:

```bash
cd backend
UV_CACHE_DIR=/tmp/scholarlens-v2-uv-cache uv run --locked --offline pytest -q \
  tests/test_evaluation_no_evidence.py tests/test_research_scheduler.py \
  tests/test_typed_research_inference.py tests/test_research_persistence.py \
  tests/test_groq_adapter.py tests/test_groq_workflows.py
```

The directly affected set passed: **186 passed in 16.77s** (exit 0). Static syntax compilation passed with `uv run --locked --offline python -m compileall -q src tests/test_evaluation_no_evidence.py` (exit 0), and `git diff --check` passed (exit 0). Warnings: none. Failures: none. No full backend suite was run. Tests use synthetic task text and fake HTTP transport only; there is no live network inference.

## Limitations and deferred work

- The store and scheduler boundary are implemented; no benchmark case loader, CLI, B text-only index, experiment manifest, C/D continuation, or Phase 6C.5b.2 scoring is part of this checkpoint.
- Application/runner code must construct each task from the approved task and paper-scope metadata and must not place evaluator references or annotations into task text. The contract rejects extra structured fields and fixes response schemas, but cannot infer whether caller-provided prose itself contains hidden ground truth.
- Cancellation before dispatch is durably terminal; an in-flight cancellation is recorded as requested, while a potentially started provider call remains conservative and is never replayed. Expiry is checked before admission. Provider calls are not forcibly aborted by this evaluation boundary.
- Synthetic validation establishes structural and accounting behavior only. It does not establish live-provider feasibility, accuracy, model behavior, or pilot authorization.
