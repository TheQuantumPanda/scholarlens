# Phase 4A multimodal feasibility report

**Disposition: PARTIAL_FEASIBILITY_SUCCESS.** This report records four controlled experiments over synthetic fixtures. It does not establish reliability on real research papers, broad claim verification quality, or production throughput.

## Configuration and method

The isolated experimental harness used Groq's chat completions API with `qwen/qwen3.8-27b`, temperature `0.2`, reasoning effort `none`, streaming disabled, tools disabled, a 30-second HTTP timeout, and zero automatic retries. The experiment order was E1 visual inspection, E2 chart interpretation, E3 figure/text conflict attribution, and E4 claim verification. Requests were sequential, each submitted one fixture image, and E2–E4 used strict JSON Schema output. Each image reserved 2,048 tokens; text/schema reserved 2,048; completion ceilings were 256, 512, 768, and 1,024 tokens respectively. The combined reservation was 18,944 tokens.

All fixtures are artificial test materials generated for this feasibility probe and are marked `synthetic_only` in manifest revision `phase4a1-synthetic-v2`. No real papers or uploaded research content were submitted. The manifest `ground_truth.json` has SHA-256 `497aacc04d29d0808b90b56c230b5411af2c3ac7d52e732ad0b97f2c112c72ba`. Fixture hashes are: `visual.png` `b8f3800ff649a0d6223457190796526f10854efbb45612857d5f72b3190966a1`; `chart.png` `e3f15d81d8c5dfc55bb1f692488da291e26ae3e9322803a64b0dca74b7711f1b`; `conflict.png` `e7f4cba3ccd1c62abff949ab5f23a98d8b902e62c75084faa658c7fa98ce2c56`; `conflict_assertion.txt` `936fd09b019afb09522a2a568e81c513a8a4e9c35663712d3d230d3adeca9a29`; and `verification.png` `974da23b5775ef67689dfa22930b9ed5d0a3724d70c88e22314a5d1c3b578285`. Application evidence IDs and provenance were supplied by the harness manifest; model output was not authoritative for provenance.

The acceptance criteria were: identify the visible objects and their attributes (E1); transcribe chart labels exactly and estimate all plotted values within the fixture tolerance while preserving strict multimodal structure (E2); keep figure observations distinct from the textual assertion and detect their conflict without reconciliation or scientific conclusion (E3); and return the four expected evidence-grounded verification statuses and evidence associations (E4). E4's frozen outcomes were C01 `INSUFFICIENT_EVIDENCE` with `FIG-E4`, C02 `SUPPORTED` with `FIG-E4`, C03 `INSUFFICIENT_EVIDENCE` with no evidence IDs, and C04 `UNSUPPORTED` with `FIG-E4`.

## Results

| Experiment | Result | Finding |
| --- | --- | --- |
| E1 | Accepted | Genuine visual perception: the response identified the visible synthetic objects and passed application validation. |
| E2 | Accepted | Chart interpretation passed: axis/legend transcription was exact, all eight numerical observations were correct within tolerance, and strict multimodal JSON Schema output was accepted. |
| E3 | Accepted after correction | The original response was scientifically correct and kept the sources distinct, but initial application validation failed because `Control`/`Treatment` were compared case-sensitively with canonical uppercase labels. Case-insensitive series matching fixed the application defect. The exact saved response passed a separate offline replay; the historical live result remains recorded as failed application validation. |
| E4 | Failed acceptance criteria | The strict structured response was valid, but only two of four statuses and three of four evidence associations matched expected outcomes; two decisions were fully accepted. C01 returned `UNSUPPORTED` with no IDs instead of `INSUFFICIENT_EVIDENCE` with `FIG-E4`. C02 returned `UNSUPPORTED` with `FIG-E4` instead of `SUPPORTED` with `FIG-E4`: its reasoning observed 5 mm, then questioned whether approximately 5 mm was supported and ended mid-thought. C03 returned `INSUFFICIENT_EVIDENCE` with no IDs as expected. C04 returned `UNSUPPORTED` with `FIG-E4` as expected. |

E4 does not support describing Qwen as a reliable standalone claim verifier. The output was structurally valid; structural validity did not ensure correct status semantics, relevant evidence association, or internally consistent reasoning. The E4 artifact retains the original response and the harness's initial deterministic failure at C01. The independent review additionally identified the C02 reasoning inconsistency described above.

## Usage and timing

| Measure | Original E1–E3 run | E4 continuation | Combined |
| --- | ---: | ---: | ---: |
| HTTP attempts | 3 | 1 | 4 |
| HTTP 200 responses | 3 | 1 | 4 |
| Retries | 0 | 0 | 0 |
| Prompt tokens | 5,706 | 1,922 | 7,628 |
| Completion tokens | 580 | 332 | 912 |
| Provider-reported total tokens | 6,286 | 2,254 | 8,540 |
| Reserved tokens | 13,824 | 5,120 | 18,944 |
| Measured HTTP latency | 3.378 s | 4.774 s | 8.151 s |
| Workflow elapsed time | 122.932 s | 4.780 s | — |

Provider-reported usage is actual usage reported by the responses. Reservations were conservative local pre-dispatch accounting, not provider-measured consumption. Rate-limit headers are quota observations and are not interchangeable with the returned usage totals. The initial run's elapsed time includes three sequential requests and pacing; E4's elapsed time is recorded separately.

## Preserved artifacts

| Artifact | SHA-256 |
| --- | --- |
| `artifacts/phase4a1-live.json` | `122ee0019242fdf2452d0c9c863a007d421444e67b9327f15c2ce4ce0073cfe3` |
| `artifacts/phase4a3-e3-replay.json` | `62e3a2be3876612e994e3b3aab3e84a0a75fbf1783859ea27127df3c2c848cc9` |
| `artifacts/phase4a3-e4-live.json` | `7254de3f6ba7e9554690e16e2dde318a5929fa733586bad2d3b33a8499354e64` |

These files are local, Git-ignored evidence and must remain unchanged. The initial artifact preserves the original E3 application-validation failure and contains E1–E3 only. The replay artifact is a separate offline correction record. The E4 artifact preserves the provider response and usage; its top-level status is `prepared` despite the recorded deterministic semantic failure, a continuation reporting defect corrected in the experimental harness after execution. No experiment was regenerated to demonstrate that code fix.

## Architecture decision and limitations

- Retain the local-first multimodal architecture direction; it is a recommendation and has not been implemented by this report.
- Retain Groq as the required external inference service for explicitly authorized requests.
- Provisionally retain Qwen for multimodal understanding, including visual and chart interpretation.
- Strict multimodal structured-output feasibility was established for these tested schemas.
- Do not accept Qwen as a standalone claim verifier. Defer verification improvements to the dedicated verification development phase, with fail-closed application validation and independent semantic evaluation.
- No additional inference provider is required at present.

Four synthetic experiments do not establish real-paper reliability, document-level multimodal retrieval quality, robustness across prompts or models, free-tier availability, quota sustainability, or production throughput. E3's casing issue was local application validation, not an inference defect. E4 demonstrates a semantic verification limitation despite successful HTTP and schema handling. Local extraction, embedding, retrieval, persistence, and desktop architecture remain separate feasibility and implementation work.
