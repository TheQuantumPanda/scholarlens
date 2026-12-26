# Phase 6C.5a implementation and closeout

**Status:** Complete and locally frozen as `phase6c5-v1`. Antigravity final independent verdict: **APPROVED WITH NON-BLOCKING LIMITATIONS**. The approved reference benchmark is frozen; experimental execution is not authorized by this status.

## Baseline and frozen artifacts

At closeout, read-only checks confirmed `/home/mash/Projects/scholarlens-v2`, branch `feat/v2-phase6c-research-synthesis`, HEAD `929d43cd2368214040f577e221ec64c361cac313`. Git metadata was not changed. The finalized local artifacts are in [`evaluation/phase6c5/final/`](../evaluation/phase6c5/final/):

- [`corpus_manifest.json`](../evaluation/phase6c5/final/corpus_manifest.json)
- [`benchmark_cases.json`](../evaluation/phase6c5/final/benchmark_cases.json)
- [`validation_report.md`](../evaluation/phase6c5/final/validation_report.md)
- [`freeze_metadata.json`](../evaluation/phase6c5/final/freeze_metadata.json)

The final manifest and case JSON were copied byte-for-byte from the approved local drafts. Their SHA-256 values, along with the finalized validation report, are recorded in `freeze_metadata.json`. No questions, findings, answers, anchors, relationships or scoring criteria changed during freezing. SYN-01-E6 remains anchored to P02 physical p.8 and bound to SYN-01-F2 and P02 evaluation-results.

## Approved inventory

| Item | Count |
|---|---:|
| Corpus papers | 8 |
| Research groups | 4 |
| Physical PDF pages | 187 |
| Cases | 40 |
| Atomic findings | 138 |
| Evidence anchors | 140 |
| Structured-analysis field annotations | 44 |
| Relationship annotations | 10 |
| Absence audits | 6 |

Category allocation is text QA 8, table QA 6, figure QA 6, structured analysis 4, cross-paper QA 6, research synthesis 4 and unanswerable 6.

## Evaluation protocol and score semantics

The frozen protocol retains four configurations: **A**, plain LLM without retrieval; **B**, text-only RAG without verification; **C**, multimodal RAG without verification; **D**, full ScholarLens with multimodal retrieval and verification. A–D share the same primary required-finding denominator for each question. Visual-specific diagnostics are separate and do not exempt any configuration from primary findings.

Correctness, required-finding completeness, grounding, citation accuracy, unsupported-claim rate, relationship accuracy, abstention accuracy, latency and token consumption remain separate metrics; there is no composite score. Grounding and citation accuracy are N/A for A. Corpus factual support is distinct from grounding in the evidence supplied to a configuration. Unsupported-claim rate counts unique substantive assertions after deduplicating equivalent claims; formatting and non-substantive meta-statements are excluded. Zero substantive assertions are N/A (0/0), and abstention correctness is scored separately. Evaluator-only reference material is excluded from model-facing task inputs.

Any post-freeze benchmark change requires an explicitly versioned revision and documented justification. Frozen judgments must not be tuned using observed experimental model outputs.

## Preserved review history and accepted limitations

The draft directory retains the earlier review/correction materials. The stale `draft/evaluation.zip` contains older benchmark and report snapshots; it was **retained** because it preserves earlier annotation and review history. It is not a source of truth for `phase6c5-v1`. No replacement archive was created.

The independent approval accepts ANA-04-E10 locator wording and the minor FIG-05 paraphrase. Source limitations remain: P03 does not establish identical Table II/IV experiment runs; P04 does not document every proposed preprocessing option as executed; P05 is a survey whose cited findings are not original experiments; P06 has an inconsistent statistical statement; the supplied P07 file omits referenced online appendices; P08 uses a novelty proxy and one organization. These limitations were not reopened or changed during freeze.

## Rights and repository inclusion

Redistribution rights remain unresolved for the corpus and annotations, and external-processing authorization remains a separate unresolved gate. The original PDFs remain outside Git. The final case JSON contains copied excerpts and visual transcriptions; the validation report contains source-specific observations and values. Keep both local pending rights clarification. The metadata-only manifest and freeze metadata are possible repository-inclusion candidates, subject to owner rights review. No artifact is published by this closeout; `.gitignore` and Git metadata were not changed.

## Phase 6C.5b deferred requirements

No 6C.5b implementation began. The next architecture discussion should address: equivalent no-retrieval response contract for A; text-only evidence filtering before B manifest assembly; generation-contract parity for C/D; consistent structured-analysis/synthesis task mapping; complete workflow latency and token accounting; capacity exclusions distinct from scientific insufficiency; fixed execution configuration and reproducibility metadata; persistent progress and safe resumption; a controlled pilot before full evaluation; and explicit authorization and quota limits before external inference.

## Verification and scope

Verified: all eight source PDF fingerprints and page counts; 40 cases, 138 findings, 140 anchors, 44 fields, 10 relationships and 6 absence audits; approved category allocation; valid JSON; no broken or duplicate finding-to-anchor bindings; both SYN-01-E6 bindings; model-facing/ground-truth separation; exact byte identity of final manifest and case JSON against approved drafts; and freeze metadata hashes matching finalized artifacts. No full regression, production changes, installs, inference, uploads or Git writes were performed.

**Closeout:** Phase 6C.5a is complete and locally frozen. Rights and external-processing authorization remain unresolved; no experimental execution is dispatched. Phase 6C.5b has not started.
