# Evaluation

Reserved for migrated behavioral fixtures and reproducible V2 evaluation. No V1 dataset or private paper is copied in Phase 1.

## Phase 6C.5a benchmark

The locally frozen, independently approved `phase6c5-v1` artifacts are in [`phase6c5/final/`](phase6c5/final/); approval verdict: **APPROVED WITH NON-BLOCKING LIMITATIONS**. The freeze covers annotations and scoring definitions, not experimental execution. Corpus redistribution rights and external-processing authorization remain unresolved. Keep the case JSON, validation report and original PDFs local until rights are clarified. See the [Phase 6C.5a closeout report](../docs/phase6c5a-closeout-report.md).

## Phase 6C.5b.1c runner

Reusable runner source is `backend/src/scholarlens/phase6c5_runner.py`; the repository-convention CLI wrapper is `evaluation/scripts/run_phase6c5.py`. Run from the repository root:

```bash
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py validate
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py plan
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py plan \
  --case TXT-01,TBL-03,FIG-04,ANA-01,XQA-01,SYN-03,UNA-03 --configurations A,B,C,D
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py run --synthetic \
  --case TXT-01,TBL-03,FIG-04,ANA-01,XQA-01,SYN-03,UNA-03 --configurations A,B,C,D \
  --experiment-id phase6c5-synthetic --run-dir /tmp/phase6c5-synthetic
uv run --project backend --locked --offline python evaluation/scripts/run_phase6c5.py status \
  --experiment-id phase6c5-plan --run-dir evaluation/runs/phase6c5-plan
```

The runner validates all final artifact hashes against both the source constants and `freeze_metadata.json`, then checks version, case uniqueness, paper scope, category allocation and frozen inventory. Planning is offline and does not open source PDFs, a local research database, embedding runtime or provider. `TaskProjection` contains only the frozen model-facing task text, paper-scope metadata and the fixed task-scope contract; the benchmark case and its evaluator annotations are not passed to execution adapters.

Runtime manifests and atomic case/configuration checkpoints belong under `evaluation/runs/<experiment-id>/` (or another owner-selected local directory). They record benchmark/configuration fingerprints, durable workflow/operation/result references, stage outcomes, accounting and prerequisite identities. The local lock prevents concurrent runner use. A durable handle is checkpointed before dispatch; resumed handles go through adapter reconciliation. Completed and unknown outcomes are not dispatched again. C-to-D reuse is based on C's persisted result identity; D selection without that completed/partial persisted parent records an explicit blocked outcome and does not start C.

The CLI does not configure providers or dispatch live inference. `run --synthetic` uses a deterministic fake-outcome lifecycle marked `provider_called=false`; it is only a runner unit-test facility. Production-backed offline integration is available programmatically through `scholarlens.phase6c5_runtime.ScholarLensRuntimeBoundary`, composed with synthetic source/index stores, fake embedding runtimes, and fake provider transport behind the existing scheduler. The concrete adapter calls the A evaluation scheduler/store, B/C grounded QA/analysis/synthesis workflows, and D verified continuation APIs. Preflight checks source bytes and fingerprints, canonical snapshots, policy-compatible indexes and persisted C parents. Live inference still requires the existing explicit authorization and owner-supplied runtime composition; no CLI flag enables it.

The initial experiment configuration leaves live model, provider, accounting, index and snapshot identities unset instead of guessing them. It records the approved zero-temperature, top-k-five, sequential, one-repetition, no-retry/no-fallback policy, contract versions and the text-only/multimodal policies. The configuration fingerprint is immutable for a run directory; resuming with changed configuration or frozen benchmark fingerprints fails closed. Actual cases, annotations, PDFs, databases, manifests and run outputs remain local and are not copied into synthetic fixtures or reusable source.

## Phase 6C.5c.1 local preparation

The evaluation-only preparation entry point composes the existing schema-v9 repository, ingestion, CUDA worker, embedding, and SQLite retrieval services. The storage root, original corpus directory, extraction model directory, worker Python interpreter, and cached embedding model directory are explicit arguments. Use `--no-sync` so `uv` does not synchronize or replace either runtime:

```bash
uv run --project backend --no-sync python evaluation/scripts/prepare_phase6c5c1.py \
  --storage-root /home/mash/.local/share/scholarlens/phase6c5c1 \
  --corpus-root /home/mash/Projects/Scholarlens_Research \
  --extraction-models /home/mash/Projects/scholarlens-v2/artifacts/phase4b/run-001/models \
  --worker-python /home/mash/.local/share/scholarlens/embedding-worker/venv/bin/python \
  --embedding-model /home/mash/.cache/huggingface/hub/models--Qwen--Qwen3-VL-Embedding-2B/snapshots/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda \
  --paper P02
```

`--paper` can be repeated for selected approved pilot dependencies. P05 is excluded from pilot preparation. The run is sequential and records per-paper local manifests under `<storage-root>/manifests/`. It validates the exact source hash and page count, reuses a compatible completed snapshot and ready indexes, checks both configuration identities and index/source bindings, and runs local retrieval checks. `route_case` validates the frozen case scope without dispatching inference.

Inspect persisted state without initializing application services or opening the database for writes:

```bash
uv run --project backend --no-sync python evaluation/scripts/prepare_phase6c5c1.py \
  --storage-root /home/mash/.local/share/scholarlens/phase6c5c1 --status
```

The mandatory P02 gate and current partial pilot preparation are documented in the [Phase 6C.5c.1 preparation report](../docs/phase6c5c1-preparation-report.md). The run stopped on a CUDA memory allocation failure while indexing P07. Do not resume preparation with a changed model, device, pixel limit, quantization, or representation policy; the runtime capacity blocker requires owner review. P07's completed snapshot and earlier ready indexes remain local, while P07 indexes and P08 remain unready. No live inference was run.

Production-backed offline integration covers A-D across Q&A, structured analysis and synthesis. It exercises B's text-only index and payload boundary, C's grounded persistence, and D's exact persisted-parent continuation and finalization. Recovery, shared accounting, bounded supplementary retrieval, scoring projection and all seven benchmark category mappings have focused synthetic coverage. These checks do not establish benchmark execution, live-provider feasibility, retrieval quality or scientific accuracy. See the [Phase 6C.5b closeout report](../docs/phase6c5b-closeout-report.md).

## Phase 6C.5b.2 Task 1: supplementary retrieval and human review

Task 1 adds an applied and no-additional-evidence supplementary retrieval integration scenario for D synthesis continuation. The accepted same-paper candidates are capped at the explicit `VerificationSupplementaryPlan.max_candidates`; source/snapshot ownership and workflow cumulative budgets continue through existing production contracts. The synthetic test does not establish real-corpus retrieval quality.

Create local partially blinded artifacts from a completed run directory:

```bash
uv run --project backend --locked --offline python evaluation/scripts/score_phase6c5.py packet \
  --run-dir evaluation/runs/<experiment-id> \
  --output-dir evaluation/runs/<experiment-id>/review --seed 20261227
```

This writes `review_packet.json`, `review_mapping.json` (owner-only file mode), and a blank `scores.csv`. Give reviewers the packet and worksheet; retain the mapping privately until assessments are locked. The packet includes the task/scope, answer, frozen reference findings, anchors and applicable relationship/abstention information. It omits configuration labels, model identities, workflow IDs, production verification verdicts, and operational metrics. Blinding is partial: structure, citations and modality-sensitive content may reveal a condition.

After human scoring, calculate metrics:

```bash
uv run --project backend --locked --offline python evaluation/scripts/score_phase6c5.py score \
  --run-dir evaluation/runs/<experiment-id> \
  --packet evaluation/runs/<experiment-id>/review/review_packet.json \
  --mapping evaluation/runs/<experiment-id>/review/review_mapping.json \
  --scores evaluation/runs/<experiment-id>/review/scores.csv \
  --output-dir evaluation/runs/<experiment-id>/scored
```

Add `--require-complete` only when finalizing an assessment set. Incomplete progress reports preserve missing units; blank scores are never converted to zero. Each scored row requires a reviewer identity and supporting rationale. Reviewers can add a distinct unsupported-claim row using the assertion text and its stable digest-based unit identity; the validator checks that text against the blinded output. Grounding and citation accuracy are separate per-claim judgments. `metrics.json`, `summary.csv` and `evaluation_report.md` are deterministic for identical inputs. Finding correctness, completeness, evidence grounding, citation accuracy, unsupported claim rate, relationship accuracy, abstention accuracy and visual diagnostics remain separate. Unsupported generated claims are distinct from required findings and semantically duplicate generated claims share one scoring unit. Zero claims yield N/A (0/0). Operational failures remain counted and are not silently excluded. Aggregation uses unweighted means over applicable scored units and includes numerators, denominators, sample counts and missing counts; it does not calculate a composite score.

The full-size fake-outcome runner can validate checkpoint and packet scale without provider calls. It is not production workflow execution or a scientific result. B versus C measures the combined change in retrieval and evidence modality. C versus D compares verification against the same persisted initial candidate. Synthetic execution does not establish real-corpus scientific accuracy. Phase 6C.5b is complete following independent acceptance and the final passing full backend regression; the result and limitations are summarized in the [closeout report](../docs/phase6c5b-closeout-report.md). Phase 6C.5c preparation is next, subject to owner approval of an execution plan. Its approved pilot remains 7 cases, 28 configuration outcomes and 21 initial case-level generation paths, not provider request estimates. Live execution remains unauthorized.

