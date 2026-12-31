# Phase 6C.5b.1c implementation report

## Outcome

Implemented the Phase 6C.5 evaluation validator, selector, plan builder, versioned experiment manifest, atomic per-case/configuration checkpoints, process-exclusion lock, injected orchestration boundary and status/accounting inspection. Added `ScholarLensRuntimeBoundary`, a concrete composition over existing scheduler, persistence, retrieval and workflow APIs. Synthetic fake-outcome CLI mode remains a runner unit-test facility; production-backed offline tests call actual workflows using local synthetic stores and fake provider/embedding transports. No live provider was configured or called.

## Baseline and files

Read-only Git inspection found branch `feat/v2-phase6c-research-synthesis` at `a6c33efcefc55075c9405746ce7d837c2b7a5322`. The existing 6C.5b.1a/1b work and `evaluation/phase6c5/` were preserved. The frozen artifacts passed their expected SHA-256 checks, including the authoritative validation report fingerprint `c1626be228454c7edc1e933832de681ba7999f67028535aa98867724e96c3d2b`.

- `backend/src/scholarlens/phase6c5_runner.py` implements frozen validation, positive task projection, selection, plan counts, configuration fingerprinting, persistence, locking, execution/reconciliation and accounting summarization.
- `backend/src/scholarlens/phase6c5_runtime.py` implements the concrete injected A-D runtime boundary and source/index/parent readiness checks.
- Grounded QA, structured analysis and synthesis preparation accept the explicit text-only request serializer at their existing boundaries.
- `backend/src/scholarlens/storage/evaluation_inference.py` exposes authoritative persisted attempt rows for accounting reconciliation.
- `backend/tests/test_phase6c5_runtime.py` exercises actual A, B, C and D task-family paths through `ExperimentRunner`, with synthetic persistence, embeddings and fake provider transport.
- `evaluation/scripts/run_phase6c5.py` provides the thin CLI entry point.
- `backend/tests/test_phase6c5_runner.py` uses generated synthetic cases and fake boundaries; it does not embed restricted benchmark text or annotations.
- `evaluation/README.md` documents commands, source/runtime layout and local-only artifacts.
- `docs/phase6-architecture.md` records the 1c behavior and the adapter/runtime boundary.

## Validation, mapping and planning

`load_frozen_benchmark` checks the final artifact hashes against both code-pinned expected values and `freeze_metadata.json`, then checks frozen counts, category allocation, case uniqueness, paper scope, and the benchmark's model-facing task allowlist. The complete frozen validation passed. No stale draft archive is read.

The model-facing projection contains only task kind, the explicit task text, permitted paper-scope metadata and fixed task-scope wording. It excludes the case ID, category, answer key, findings, anchors, scoring criteria, absence audits, relationship classifications, and the full benchmark object. The same projection is supplied to A, B, C and D. Q&A categories map to grounded Q&A v2 for B/C/D; cross-paper scope is retained. Structured analysis and synthesis task kinds map to their existing workflow contract families.

The full selection plans **160 configuration outcomes and 120 initial case-level generation paths**. The approved seven-case pilot plans **28 outcomes and 21 paths**. D-only selection records the required C parent and does not dispatch C. These are case-level generation paths, not provider API request estimates.

## Execution boundary, recovery and accounting

`ScholarLensRuntimeBoundary` implements `WorkflowExecutionBoundary`. A builds the strict `EvaluationTaskContract` request and fixed task response schema, then calls `ResearchInferenceScheduler.authorize_no_evidence` and `dispatch_no_evidence`; `EvaluationInferenceStore` is authoritative for its operation and attempt. B/C call the existing `GroundedQAWorkflow`, `StructuredAnalysisWorkflow`, or `GroundedSynthesisWorkflow` preparation and execution APIs. B uses `canonical-text-only-v1`, cells-only/no-figure assembly and `serialize_text_only_manifest_request` for all three task families. C saves the original unverified result. D opens C's exact result/group IDs using the corresponding `Verified*Workflow.start_existing` and calls `verify_existing`. QA and analysis use deterministic finalization; synthesis uses its existing finalization builder/persistence when the continuation is finalizable. The runner passes only the task projection and internal case/configuration identity; A receives no evidence argument.

Preflight checks the injected frozen-corpus SHA-256 for each paper, document ownership, source PDF SHA-256, latest canonical snapshot, exact index binding and expected text-only/multimodal policy. Missing frozen fingerprints are `unknown` and block execution. D reopens and validates the exact C parent, including each saved analysis group. Missing, stale, incompatible and ready conditions are reported separately. The adapter does not create indexes or ingest documents. Prerequisite identities are checkpointed and compared on resume. Durable handles are checkpointed before dispatch; reconciliation uses the evaluation store and production workflow recovery. Unknown A outcomes remain blocked by the scheduler. D's parent identity is retained independently.

Checkpoints preserve operation/workflow/result/parent identities, prerequisites, stages, raw response, accounting, latency fields and limitations. A usage and reservation data come from persisted evaluation attempt rows; B/C/D usage comes from scheduler attempts. Provider-reported and unknown/unavailable usage are labeled distinctly. Stable operation and attempt identities support shared C/D attribution: C generation is one actual experiment event and can be attributed to both configurations. End-to-end wall time is measured; active workflow time and quota wait remain unavailable because the current scheduler/workflow attempt contracts do not persist those durations. They are left null rather than conflated.

The JSON manifest is versioned and fingerprints benchmark artifacts and the complete experiment configuration. Reopening an experiment with changed identities fails. Atomic replacement and `fsync` are used for JSON checkpoints; an exclusive lock directory prevents concurrent execution. A crash may leave the lock directory for manual inspection/removal after confirming no runner is active.

## CLI and layout

From the repository root:

```bash
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py validate
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py plan
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py plan \
  --case TXT-01,TBL-03,FIG-04,ANA-01,XQA-01,SYN-03,UNA-03 --configurations A,B,C,D
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py status \
  --experiment-id phase6c5-plan --run-dir evaluation/runs/phase6c5-plan
```

Source is tracked outside the private benchmark directory. Runtime manifests, checkpoints, local databases, source bindings and outputs belong under `evaluation/runs/<experiment-id>/` or another local path selected by the owner. Frozen case data, annotations, PDFs and run outputs were not copied into fixtures or tracked by this checkpoint.

## Verification

Concrete adapter and runner tests:

```bash
uv run --project backend --locked --offline pytest -q \
  backend/tests/test_phase6c5_runner.py backend/tests/test_phase6c5_runtime.py
```

Result after the runtime additions and compatibility fix: **25 passed in 45.32s**. Coverage includes an `ExperimentRunner` A dispatch and completed-result reopen; A no-evidence QA/analysis/synthesis contracts; B text-only QA, structured analysis and synthesis execution; C grounded QA, analysis and synthesis persistence; D exact-parent continuation for QA, analysis and synthesis; image-free B payloads; source/index/parent readiness; and no duplicate initial generation on D. The category mapping test in `test_phase6c5_runner.py` covers all seven benchmark categories.

The broad directly affected selection below was run before the runner fake-boundary signature was updated. It completed with **182 passed and 6 failed in 668.34s**; all six failures were existing test `FakeBoundary.preflight` methods using the old three-argument interface after runner preflight added the optional C-parent identity. Updating that synthetic boundary fixed the compatibility failures, and the runner/runtime selection above then passed. Other tests in that broad run passed, including evaluation inference, local embedding/retrieval, typed inference, verified QA, verified analysis and grounded synthesis.

Focused runner tests:

```bash
uv run --project backend --locked --offline pytest -q backend/tests/test_phase6c5_runner.py
```

Historical foundation-only result: **13 passed in 0.13s**; this predates the concrete adapter and is retained only as prior evidence.

Combined runner and directly affected 1a/1b workflow selection:

```bash
uv run --project backend --locked --offline pytest -q \
  backend/tests/test_phase6c5_runner.py \
  backend/tests/test_evaluation_no_evidence.py \
  backend/tests/test_local_embedding.py \
  backend/tests/test_research_evidence_sources.py \
  backend/tests/test_research_preparation.py \
  backend/tests/test_research_retrieval.py \
  backend/tests/test_typed_research_inference.py
```

Historical foundation and 1a/1b result: **125 passed in 11.01s**; this predates the concrete adapter and is not reported as a current integration result.

CLI `validate` passed against the frozen `phase6c5-v1` fingerprints and inventory; full plan returned 40 cases, 160 outcomes and 120 initial generation paths, and the approved pilot plan returned 7 cases, 28 outcomes and 21 initial generation paths. Both reported live dispatch disabled. Syntax compilation and `git diff --check` passed. `ruff check` could not run because Ruff is not installed in the existing environment; dependencies were not installed. No full backend suite was run.

## Concrete integration verification and limitations

- New production-backed offline integration covers A no-evidence Q&A, analysis and synthesis contracts with durable response handling; B text-only Q&A, structured analysis and synthesis with image-free payloads; C grounded persistence for all three workflow families; and D exact-parent verified continuation/finalization for Q&A, analysis and synthesis. C parents reopen unchanged after D.
- `ScholarLensRuntimeBoundary` is a programmatic injected composition. CLI execution remains planning/status plus the explicitly synthetic fake-outcome mode; it does not load credentials, configure live providers or enable live inference.
- Preflight tests use local synthetic sources/indexes. No actual benchmark PDFs were opened and no benchmark ingestion, embedding or index construction ran.
- The experiment defaults leave unapproved model, token ceilings, accounting, source snapshot and index identities unset. Those values must be supplied and fingerprinted in a synthetic or separately authorized run configuration before execution.
- The composition caller supplies exact index bindings, workflow instances, client identities, scheduler, consent and persistence. The representative synthesis D test exercises verification/finalization; a dedicated adapter scenario that triggers supplementary retrieval and broader shared quota recovery remains acceptance work.
- The production attempt contracts expose token usage/outcomes but not quota-wait or active workflow durations. The adapter reports end-to-end elapsed time and leaves the other timing fields unavailable.
- Phase 6C.5b.2 scoring, blinded exports, aggregate metrics, full backend regression and independent consolidated acceptance are not included.

The concrete runtime adapter and representative A-D task-family integration are ready to enter **Phase 6C.5b.2 consolidated offline acceptance**, not the live pilot. Full frozen-case execution coverage, full regression, supplementary-retrieval acceptance and independent review remain required.
