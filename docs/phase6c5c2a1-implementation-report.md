# Phase 6C.5c.2 Task 2A.1 implementation report

## Status

**Task 2A.1 implementation and focused offline verification are complete.** Task 2A as a whole and Phase 6C.5c.2 remain incomplete pending Task 2A.2 (durable pilot-wide cumulative budget enforcement and recovery), Task 2A.3 (case-scoped authorization and persisted TXT-01 smoke gate), and Task 2A.4 (integrated offline acceptance and documentation). Live dispatch remains disabled, and no live Groq inference, real-corpus retrieval, or provider capability probe occurred.

## Baseline

Read-only Git verification before implementation observed:

- Branch: `feat/v2-phase6c-research-synthesis`
- HEAD: `f49c224cca02f18a8e6a89f3ce42ac2a5c1fca45`
- Working tree: intentionally untracked `evaluation/phase6c5/` directory preserved; no Git write operations performed.
- SQLite schema version: 9 (unchanged).

## Implemented provider configuration and registration composition

`backend/src/scholarlens/phase6c5_composition.py` introduces the narrow evaluation-specific configuration and registration builders:

- `EvaluationProviderConfiguration` enforces the approved model (`qwen/qwen3.8-27b`) identically across generation (`A`, `B`, `C`) and verification (`D`), temperature `0.2`, `max_completion_tokens=4096`, `top_k_per_paper=5`, `sequential=True`, `automatic_retries=False`, `provider_fallback=False`, and `max_retries=0`.
- `EvaluationProviderConfiguration` does not call `GroqConfig.from_env()` or inspect `.env` / environment variables; explicit `reasoning_effort`, `structured_output_mode`, `ModelCapabilityProfile`, and `AccountingPolicy` inputs are required without defaults.
- Supplied owner documentation bounds are enforced as fail-closed upper ceilings (`context_tokens <= 131,072`, `4,096 <= max_completion_tokens <= 16,384`, `max_image_bytes <= 20 MiB`, `max_payload_bytes <= 20 MiB`), alongside multimodal readiness (`supports_images=True`, `max_images >= 1`, `max_encoded_image_bytes >= 1`, `visual_tokens_per_image >= 1`).
- `build_evaluation_registration` creates a single `GroqClient` (with `enable_typed_research_transport=True`, `max_retries=0`, and zero retry delays) and `groq_research_registration`.
- `build_evaluation_scheduler` registers only that single `groq` / `qwen/qwen3.8-27b` registration and `groq` rate limit (`ProviderRateLimit(window_seconds=60.0, max_requests=9, max_reserved_tokens=7_200)` by default from `APPROVED_LOCAL_QUOTA_CEILINGS`), with no model or provider fallback.

## Multi-workspace routing and exact binding validation

- `select_pilot_cases` resolves the seven approved pilot cases from `FrozenBenchmark` in the approved order (`TXT-01`, `UNA-03`, `TBL-03`, `FIG-04`, `ANA-01`, `XQA-01`, `SYN-03`).
- `PaperWorkspaceBinding` and `validate_paper_bindings` bind each prepared paper to its routed group workspace via `scholarlens.phase6c5_preparation.route_case`, enforce the existing five-paper workspace ceiling, require distinct `canonical-text-only-v1` (B) and `canonical-v1` (C/D) index and search configuration identities, check frozen `corpus_manifest` SHA-256 source fingerprints, and validate persisted source PDFs, completed snapshots, and indexes through `LocalRepository` and `validate_index_binding`.
- `MultiWorkspaceRuntimeBoundary` implements `WorkflowExecutionBoundary` over the four group-workspace `ScholarLensRuntimeBoundary` instances, enforcing `route_case` and `paper_scope` agreement on `preflight`, `prepare`, `dispatch`, and `reconcile`.
- `ScholarLensRuntimeBoundary` (`backend/src/scholarlens/phase6c5_runtime.py`) now also checks `binding.workspace_id != self.workspace_id` in `preflight` and accepts explicit `multimodal_representation_policy` (`"canonical-multimodal-v1"` default for existing callers/tests, `"canonical-v1"` in Task 2A.1 composition).

## Shared scheduler behavior

- All four group-workspace `ScholarLensRuntimeBoundary` instances share one `ResearchInferenceScheduler`, one `GroqClient` / `ResearchClientRegistration`, one `EvaluationInferenceStore`, one `LocalRepository`, and one set of workflow coordinators.
- `ResearchInferenceScheduler` (`backend/src/scholarlens/core/research_scheduler.py`) now tracks `_recovered_workspaces` so a single shared scheduler recovering persisted operations across multiple workspaces restores each workspace's operations once without re-restoring already recovered workspaces or resetting `_executor_claimed`.

## Synthetic versus real-provider configuration

- `EvaluationProviderConfiguration` distinguishes `synthetic=True` (for offline tests using `make_synthetic_qwen_configuration` and clearly labeled `synthetic-*` profile/policy identities) from `synthetic=False`.
- Synthetic configurations and profiles (`synthetic`/`fake` markers) cannot set `allow_live_dispatch=True`, cannot use `synthetic=False`, and fail closed in `build_evaluation_registration` / `build_evaluation_scheduler` unless an injected fake `httpx.AsyncClient` transport (non-`AsyncHTTPTransport`) is provided.
- `allow_live_dispatch=True` is rejected unconditionally in Task 2A.1, and `dispatch_enabled=True` without a synthetic profile and injected fake transport is rejected.

## Capability-profile and accounting-policy fields requiring confirmation

The owner-supplied Qwen 3.8 27B documentation (131,072-token context window, 16,384 max completion tokens, 20 MB max file size, Preview classification) does not establish the following provider behavior and accounting fields, which remain unconfirmed and are not inferred by code:

| Contract | Unconfirmed fields | Notes |
| --- | --- | --- |
| `EvaluationProviderConfiguration` / `GroqConfig` | `reasoning_effort`, `structured_output_mode` | Supported Qwen effort set (`none`/`default`/`low`/`medium`/`high`) and Groq `json_schema` `strict`/`compatibility` behavior on live Qwen 3.8 27B responses are unverified. |
| `ModelCapabilityProfile` | `max_images`, `max_image_bytes` (vs total payload), `max_encoded_image_bytes`, `max_payload_bytes` | Per-request image count limit, base64 encoded image size limit, and exact request JSON byte limit on live Groq Qwen 3.8 27B are unconfirmed. |
| `AccountingPolicy` | `text_chars_per_token`, `schema_chars_per_token`, `visual_tokens_per_image`, `framing_tokens_per_message` | Conservative local estimator ratios and Groq's actual multimodal image token billing are uncalibrated. |

Note on observed quota math: under `max_completion_tokens=4096` and `tokens_per_minute=7,200`, multi-paper multimodal `SYN-03` C synthesis payloads with `visual_tokens_per_image=256` and `text_chars_per_token=4` exceeded `7,200` reserved tokens in a single request (`QuotaError`), whereas synthetic accounting parameters (`visual_tokens_per_image=64`, `text_chars_per_token=6`, `schema_chars_per_token=6`) fit under `7,200` tokens/minute. Real-provider payload feasibility against the 7,200 tokens/minute ceiling depends on actual calibrated accounting and real prompt/image sizes.

## Interface available to Task 2A.2

`compose_multi_workspace_runtime(...)` returns `ComposedEvaluationRuntime`, exposing:

- `provider_config: EvaluationProviderConfiguration` with `quota_ceilings: EvaluationQuotaWindowCeilings` (`9` rpm, `90` rpd, `7,200` tpm, `180,000` tpd; minute window wired to `ResearchInferenceScheduler` via `minute_rate_limit()`, daily window and cumulative pilot limits deferred to Task 2A.2).
- `scheduler: ResearchInferenceScheduler` (single shared scheduler across all workspaces) and `evaluation_store: EvaluationInferenceStore`.
- `boundary: MultiWorkspaceRuntimeBoundary` (single `WorkflowExecutionBoundary` entry point for `ExperimentRunner` across all four workspaces) plus `workspace_boundaries` and `boundary_for_case(case_id)`.
- `experiment_configuration: ExperimentConfiguration` populated with exact Qwen model, `0.2` temperature, `4096` limits, `canonical-v1`/`canonical-text-only-v1` policies, capability/accounting profile identities, and snapshot/index identities.

## Remaining limitations and deferred functionality

- Durable pilot-wide cumulative budget enforcement, daily (`90` rpd / `180,000` tpd) quota enforcement, and restart budget recovery (Task 2A.2).
- Case-scoped authorization and persisted TXT-01 smoke gate (Task 2A.3).
- Integrated offline acceptance and full backend regression (Task 2A.4).
- Live provider dispatch remains disabled; real-corpus scientific accuracy, retrieval quality, and live Qwen 3.8 27B capability behavior remain unverified.
- In the synthetic 28-outcome pilot composition test, `SYN-03` D completed claim verification, relationship verification, and deterministic finalization (`semantic_status="supported"`) with `state="partial"` because synthetic generation emitted `no_extracted_findings` on four of five synthesis aspects.

## Verification

- `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_composition.py` — **8 passed** in 606.53s (0:10:06), zero failures, zero warnings.
- `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_preparation.py backend/tests/test_phase6c5_runner.py backend/tests/test_evaluation_no_evidence.py backend/tests/test_research_scheduler.py` — **77 passed** in 9.27s, zero failures, zero warnings.
- `uv run --project backend --no-sync pytest -q backend/tests/test_phase6c5_runtime.py backend/tests/test_typed_research_inference.py` — **55 passed** in 287.88s (0:04:47), zero failures, zero warnings.
- `uv run --project backend --no-sync python -m compileall -q backend/src/scholarlens backend/tests` — passed (exit 0).
- `git diff --check` — passed (exit 0).
- `uv run --project backend --no-sync python evaluation/scripts/run_phase6c5.py validate` — passed (`phase6c5-v1`, unchanged SHA-256 fingerprints and inventory: 8 papers, 4 groups, 187 pages, 40 cases, 138 findings, 140 anchors, 44 structured-analysis annotations, 10 relationship annotations, 6 absence audits).
- `uv run --project backend --no-sync python evaluation/scripts/run_phase6c5.py plan --case TXT-01,UNA-03,TBL-03,FIG-04,ANA-01,XQA-01,SYN-03 --configurations A,B,C,D` — passed (`selected_cases=7`, `configuration_outcomes=28`, `initial_case_level_generation_paths=21`, `live_dispatch_enabled=false`).

## Formal closeout addendum — 2026-12-30

Task 2A.1 is formally accepted and closed together with Task 2A.2. Its implementation and historical verification results above are preserved as recorded; Task 2A.2 corrective verification and the final F01 correction are documented in the [Task 2A.2 corrective report](phase6c5c2a2-corrective-report.md). Task 2A.3 is the next development task. Live provider inference remains disabled, and the full backend regression remains deferred to Task 2A.4.
