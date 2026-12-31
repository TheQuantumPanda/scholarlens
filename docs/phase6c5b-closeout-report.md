# Phase 6C.5b closeout report

## Status

**Phase 6C.5b is complete.** The cumulative implementation received independent acceptance as **APPROVED WITH NON-BLOCKING LIMITATIONS**, the owner's final full backend regression passed, and the frozen benchmark remains unchanged. This closes the offline implementation and acceptance checkpoint. It does not authorize benchmark execution or live inference.

The repository baseline verified for this closeout is branch `feat/v2-phase6c-research-synthesis` at `a6c33efcefc55075c9405746ce7d837c2b7a5322`. Existing cumulative uncommitted implementation changes and the intentionally untracked local `evaluation/phase6c5/` benchmark directory were preserved. No Git write operation was performed.

## Implemented evaluation path

The minimal runner in `backend/src/scholarlens/phase6c5_runner.py`, its concrete `ScholarLensRuntimeBoundary` in `backend/src/scholarlens/phase6c5_runtime.py`, and the CLI wrapper `evaluation/scripts/run_phase6c5.py` support offline validation, planning, selection, local experiment identity, atomic checkpoints, status inspection and safe resumption. Model-facing task projections use a positive allowlist and keep evaluator annotations outside execution inputs. Synthetic fake-outcome mode is distinct from production-backed offline integration and does not call a provider.

The four configurations reuse ScholarLens workflow infrastructure:

- **A — plain LLM:** A strict no-evidence task/request contract and evaluation-only SQLite store integrate with `ResearchInferenceScheduler`, registered typed Groq transport and single-use dispatch permits. The request carries no evidence or evaluator annotations.
- **B — text-only RAG:** `canonical-text-only-v1` selects original text, canonical caption text and usable structured table cells. It excludes image inputs before embedding and validates policy-specific index/query compatibility, prepared manifests and serialized payloads.
- **C — multimodal RAG:** Existing grounded QA, structured analysis and synthesis workflows execute and persist the original unverified candidate.
- **D — verified ScholarLens:** Existing verified continuations reopen C's exact persisted parent, perform applicable verification and deterministic finalization, and preserve C's immutable initial result.

The runner covers seven benchmark task categories: text QA, table QA, figure QA, cross-paper QA, unanswerable QA, structured analysis and research synthesis. B/C/D use grounded QA v2, the existing three-group/11-field analysis contract and five-aspect synthesis contract. C/D share one initial candidate per case when that dependency succeeds. Actual generation consumption is counted once in experiment totals and attributed to both C and D for configuration comparisons; D's verification/finalization consumption is separate. Operational records distinguish provider-reported, estimated, unavailable and unknown usage.

The evaluator-side scoring module creates partially blinded review packets, a separate private result mapping and editable CSV assessments. Its canonical scientific projection preserves answer content, citations and scientific context while excluding evidence text and internal verification judgments from generated-claim inventories. It supports required findings and generated claims as separate assessment units, validates manual claim additions against answer content, and produces deterministic per-case/category/configuration/experiment metrics without a composite score or automated judge.

## Independent findings and corrections

The independent acceptance review's findings F-01 through F-08 were resolved and accepted:

| Finding | Resolution recorded in the implementation |
| --- | --- |
| **F-01 — Recovery binding** | Recovery reopens exact durable operation/workflow bindings, including read-only B/C recovery after execution authorization expiry. Missing or ambiguous bindings fail closed; completed work is reused and unknown remote outcomes are not redispatched. D reuses its persisted workflow identity and continues only eligible stages under existing authorization. |
| **F-02 — D synthesis** | D synthesis verifies eligible relationships after claim verification, enforces cumulative budgets, performs deterministic finalization, and exposes the persisted finalized result while preserving the original C candidate. |
| **F-03 — Scientific projection** | Explicit response-contract projections support A-D QA, analysis and synthesis. The final correction includes `FinalizedRelationship.proposition_ids` in relationship identity matching: the concrete D synthesis fixture has three unique generated claims (previously four), while a distinct conclusion remains a fourth claim. |
| **F-04 — Supplementary retrieval** | Bounded D supplementary retrieval is covered for novel eligible evidence, duplicates, no additional evidence and over-returning adapters. The production `max_candidates` bound remains enforced. |
| **F-05 — Identity and blinding** | Claim identity preserves case-sensitive wording, normalized whitespace, paper attribution and scientific context. Citation-bearing scientific answer projections are retained; blinding is explicitly partial and internal verifier judgments are excluded. |
| **F-06 — Manual scoring** | Packet generation, score validation and metric calculation use the same canonical assessment inventory and claim identity. A grounding/citation remain not applicable; blank assessments remain unassessed; source-only manual claims are rejected. |
| **F-07 — Expiry and quota recovery** | Authorization expiry is checked before consent, after cooldown/wait and at permit consumption. Cross-store quota event identities deduplicate, conflicts fail closed, and recovery is conservative across independent stores. |
| **F-08 — Representation readiness** | B/C preflight requires an authoritative, policy-compatible index identity and fails closed when a custom search boundary cannot establish the required representation policy. |

## Full regression evidence

The first owner-run full backend regression failed: **1,278 passed, 28 failed, 175 subtests passed, one warning, 4899.59s, exit 1**. Inspection of the complete log showed two demonstrated root-cause clusters:

1. **25 verified QA/finalization and verified-analysis compatibility failures:** `VerifiedQAWorkflow.prepare_new` looked up a workflow using an undefined `workspace_id`; after the lookup fix, an identical workflow reopening also returned a bare contract instead of the required `VerifiedQAPreparation`. The correction uses the workflow's authoritative workspace identity and preserves the preparation return contract.
2. **3 structured-analysis cache/recovery failures:** a new operation-purpose filter derived from the changing full plan identity and discarded valid historical stage operations when cache state or accounting profile changed. The correction retains stable execution-binding checks for runner-bound operations while preserving existing unbound production cache matching and accounting eligibility behavior.

The exact 28 previously failing tests and all four directly affected modules passed after correction. The final owner-run full backend regression log, `/home/mash/.local/state/scholarlens/phase6c5b-final-regression-r2.log`, records **1,306 passed, 0 failed, 175 subtests passed, one existing `StarletteDeprecationWarning`, 6330.99s, exit 0**. The warning is non-blocking. This report records the owner's result; the full suite was not rerun for this documentation-only closeout.

## Frozen benchmark integrity and plans

The frozen validator accepted `phase6c5-v1` against the approved fingerprints and `freeze_metadata.json`:

| Artifact | SHA-256 |
| --- | --- |
| `corpus_manifest.json` | `bda4874cba39cc7dab96fa29795d62945d19e87f25a69ef78f4946419ce7cfeb` |
| `benchmark_cases.json` | `c9677d5567ff5f10ecc663315a17f388e0bc0f07fe98ca61358ed0ac78103a43` |
| `validation_report.md` | `c1626be228454c7edc1e933832de681ba7999f67028535aa98867724e96c3d2b` |

Validated inventory: **8 papers, 4 groups, 187 physical pages, 40 cases, 138 findings, 140 anchors, 44 structured-analysis field annotations, 10 relationship annotations and 6 absence audits**. Full offline planning reports **40 cases, 160 configuration outcomes and 120 initial case-level generation paths**. The approved pilot plan reports **7 cases, 28 outcomes and 21 initial case-level generation paths**. These are not provider request estimates. Validation and planning do not imply source processing or dispatch.

## Accepted limitations and remaining prerequisites

The following limitations remain accepted:

- Scoring review is partially blinded, not fully blinded; answer structure, citations or content may reveal configuration.
- Reliable active-workflow and quota-wait timing decomposition is unavailable; unavailable timing values remain null.
- Evaluation and production quota SQLite stores are separate and not jointly atomic. Durable attempt recording, stable event identities and conservative recovery prevent the implementation from claiming cross-store atomicity.
- Offline synthetic execution does not establish real-corpus scientific accuracy, retrieval quality or live-provider feasibility.
- Actual benchmark corpus ingestion, embedding execution and text-only/multimodal index readiness have not been performed or verified.
- External-processing authorization and corpus redistribution rights remain unresolved.
- Live execution remains unauthorized.
- The existing `StarletteDeprecationWarning` is non-blocking.

**Phase 6C.5c preparation** is the next task, subject to owner approval of its execution plan. Before any pilot execution, that plan must resolve the applicable rights and external-processing authorization, specify authorized source/index preparation and validate actual source snapshots and index readiness. The approved pilot selection remains the seven cases listed in `evaluation/README.md`; its 7/28/21 plan counts are case/configuration and generation-path counts, not API request estimates. No corpus processing, actual index construction, live inference or pilot execution is part of this closeout.

## Documentation and scope

This report is the consolidated closeout record. The [Phase 6 architecture](phase6-architecture.md) and [evaluation README](../evaluation/README.md) now record Phase 6C.5b completion and link here. The earlier 6C.5b implementation and offline acceptance reports remain historical checkpoint records.

Only documentation was changed for this closeout. No production source or test files, frozen benchmark artifacts, schemas, dependencies, credentials or environment settings were modified. No real embeddings, ingestion, live inference, upload or Graphify operation was performed.
