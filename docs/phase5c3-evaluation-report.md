# Phase 5C.3 local multimodal retrieval evaluation report

**Milestone classification:** `PARTIAL_SUCCESS`

The original run remains `PARTIAL_SUCCESS` as an experimental feasibility result. Its reported scores are preserved below as historical measurements; the source judgments and mappings were not sufficiently strict for those scores to establish retrieval validity. The corrected work is a retrospective replay because original rankings had already been inspected. It is not independently preregistered or held out, and it does not change production retrieval.

**Retrospective result:** Source review covered all 24 questions and 39 original source-anchor instances against the five source PDFs and saved canonical snapshots/crops. It confirms 27 anchors with correctly extracted answer-bearing content, 5 verified source objects whose structured extraction is incomplete, and 7 page/modality candidate matches that do not support the corrected judgment. The corrected judgment set contains 32 conjunctive required groups. C and V index all 32 groups; T indexes 20/32 and has 9/21 answerable questions with at least one missing-index group. For C+R3, macro group Recall@5 is `0.7619` across 21 fully indexed questions, micro group Recall@5 is `19/32 = 0.5938`, end-to-end Complete@5 and Complete@10 are both `15/21 = 0.7143`, and MRR@10 is `0.6139`. The original C+R3 report had group Recall@5 `0.8333` and Complete@5/10 `0.7619/0.8571`; the denominators and judgments differ, so these are not a like-for-like quality improvement.

The complete corrected metrics, per-question deltas, anchor audit, and historical run hashes are in the separate [retrospective audit](../artifacts/phase5c3/retrospective-audit-001/audit_manifest.json). The audit uses saved rankings, query vectors, snapshots, and index rows only: no new embeddings, inference, or extraction was run.

## 1. Frozen evaluation protocol and corpus

The original evaluation protocol (`phase5c3-frozen-protocol-v1`) and original question set remain unchanged. The original manifest records only its listed hashes and does not retroactively include the new closeout fingerprints. The new [future-run lock](../experiments/phase5c3/future_run_lock.json) was created during this retrospective closeout after rankings had been inspected; it must not be read as a pre-run fingerprint:

- **Corpus manifest** ([corpus_manifest.json](../experiments/phase5c3/corpus_manifest.json), SHA-256 `65b3c897ab656272e535be14f66a5756875643a4c3108c120247a2d9e164e943`): 5 locally cached PDFs, 45 pages total:
  - `attention-v7` (*Attention Is All You Need*, `1706.03762v7.pdf` from sibling V1 `papers/`): `15` pages, `2,215,244 B`, SHA-256 `bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697`.
  - `resnet-cvpr2016` (*Deep Residual Learning for Image Recognition*, `resnet-cvpr2016.pdf`): `9` pages, `603,123 B`, SHA-256 `51b5de45eb0b558b19c3affe49503cff50cb170a32de602983d6e2ec286942a7`.
  - `unet-v1` (*U-Net: Convolutional Networks for Biomedical Image Segmentation*, `unet-v1.pdf`): `8` pages, `1,648,684 B`, SHA-256 `a3172b2124f38e260dc2c7ed968d87c31bc94dbc19a42a7ab3dcbd7534319c44`.
  - `control-synthetic` (*Synthetic Control: Known Geometry*, `control-synthetic.pdf`): `4` pages, `22,572 B`, SHA-256 `76eb8b80a100eff84e02816e03b330de06b41431fffde2a2d37f0977233dbb94`.
  - `docling-techreport-v5` (*Docling Technical Report*, `docling-techreport-v5.pdf`): `9` pages, `5,566,575 B`, SHA-256 `82dd470712ce8389f19f20eb9330475e2166a281f8c7990a9f1d0763d73b4d22`.
- **Question set** ([questions.json](../experiments/phase5c3/questions.json), SHA-256 `2ed8bbc567923c7d08d01829a15f73940c27c54ed71543001d6279a690bf068b`): `24` frozen development questions established from source PDF inspection (`6` text `TX01..TX06`, `5` table `TB01..TB05`, `5` figure `FG01..FG05`, `5` cross-paper `CP01..CP05`, and `3` unanswerable `UN01..UN03`).
- **Metrics and ranking harness** ([metrics.py](../experiments/phase5c3/metrics.py), SHA-256 `46120706dd6e8628dd2e7c60da3d39abc8afdd9944b118126706718ec80efcfe`).
- **Development-set disclosure:** the five-paper set overlaps with Phase 4B/4C engineering papers. Because run-001 rankings were inspected, this retrospective judgment replay is neither independent nor held out. The corrections below use source PDFs and canonical objects, not candidate rank or score.

## 2. Production extraction and canonical evidence mapping

Executed [ingest_corpus.py](../experiments/phase5c3/ingest_corpus.py) under network-isolated Bubblewrap (`bwrap --unshare-net`) using `IngestionService` and `LocalRepository` (`local-docling-slim-2.156.0:5aa63905f0db8391a9bef48f12ca7c0e8443b496b84d5404fe89fe13c942fb65`, OCR disabled, `render_dpi=200`, `threads=8`):

| Document | Pages | Text | Table | Figure | Extracted | Crops | Unresolved Captions | Import + Extract + Publish + Restore (s) |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `attention-v7` | 15 | 539 | 4 | 6 | 549 complete | 10 | 1 | `0.022 + 28.041 + 0.374` |
| `resnet-cvpr2016` | 9 | 476 | 9 | 8 | 492 complete, 1 partial | 17 | 1 | `0.015 + 17.275 + 0.348` |
| `unet-v1` | 8 | 128 | 2 | 4 | 134 complete | 6 | 1 | `0.023 + 8.365 + 0.101` |
| `control-synthetic` | 4 | 16 | 1 | 2 | 19 complete | 3 | 0 | `0.103 + 3.742 + 0.019` |
| `docling-techreport-v5` | 9 | 359 | 3 | 5 | 367 complete | 8 | 0 | `0.040 + 9.685 + 0.262` |
| **Total** | **45** | **1,518** | **19** | **25** | **1,561 complete, 1 partial** | **44** | **3** | **`68.422 s` total (`3,151,167,488 B` peak RSS)** |

- **Original evidence mapping:** the original run-001 mapper marked all 21 answerable questions `extracted_correct`, but that result was not supported by its page-only figure and concatenated-cell table checks. The retrospective anchor audit covers all 24 questions and 39 source-anchor instances. It records 27 `extracted_correct`, 5 `verified_source_object` with incomplete structured extraction, and 7 `candidate_page_object_match` results excluded from the corrected judgments. The corrected mapping separates candidate match, source-object identity, extracted content, incomplete extraction, missing evidence, and unverified mapping. T's representation-specific missing coverage is reported separately from retrieval misses.
- **Quarantined caption links:** In `resnet-cvpr2016`, `attention-v7`, and `unet-v1`, parser caption relationships remain marked `validation="unresolved"` / `application_confirmed=False`. None were auto-promoted; specifically, ResNet parser caption links were verified non-accepted (`resnet_relationships_verified_unresolved` in the ignored run artifact).

## 3. Representation coverage and runtime configuration

All three representation policies ran against the same CUDA `Qwen/Qwen3-VL-Embedding-2B@9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` worker runtime (`qwen3-vl-embedding-2b-nf4-fp32norm-v1`, `bnb-nf4-double`, `bfloat16`, `sdpa`, `300/300` quantized linear modules, `max_pixels=524288`, `model.safetensors` SHA-256 `c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1`):

| Policy | Config Identity | Indexed Vectors (by modality) | Representation Kinds | Declared Exclusions | Vector Reuse from `C` |
|---|---|---:|---|---|---|
| **C (production)** | `385c198b9820943d...1034a4713` | `1,562` (`1,518` text, `19` table, `25` fig) | `1,518` `text_original`, `18` `table_cells_and_crop`, `1` `table_crop_only`, `25` `figure_crop_only` | `0` | `0` (`1,562` freshly embedded) |
| **T (textual)** | `e64dbc285a21fcb2...1208328f56` | `1,536` (`1,518` text, `18` table, `0` fig) | `1,518` `text_original`, `18` `table_cells_only` | `25` `no_accepted_figure_caption`, `1` `unusable_table_no_textual_representation` | `1,518` text + `24` queries (`18` tables freshly embedded) |
| **V (visual)** | `319945d4f5bfacb2...9266da8` | `1,562` (`1,518` text, `19` table, `25` fig) | `1,518` `text_original`, `19` `table_crop_only`, `25` `figure_crop_only` | `0` | `1,544` (`1,518` text + `25` fig + `1` crop-only table) + `24` queries (`18` crop-only tables freshly embedded) |

Reuse occurred strictly where both the exact verified numerical configuration (runtime manifest + normalization + preprocessing + instruction) and exact canonical representation input payload matched. Each policy uses its own provenance-bound SQLite index config identity.

## 4. Original run-001 retrieval scores (historical; superseded for validity)

The original results below are retained exactly as reported. They use the original mapping and judgment definitions and must not be read as validated retrieval-quality estimates. In particular, the original C+R3 score does not establish superiority over T or V.

### End-to-end and conditional aggregate results (`n = 21` answerable questions)

Policies tested without oracle modality or paper hints (`R1` raw cosine, `R2` fixed up to 2 reserved visual slots at `top_k` placing text first, `R3` deterministic `+0.05` surface keyword boost for table/figure cues, `R4` paper-aware round-robin allocation on surface comparative/multi-paper cues):

| Policy + Rank | Hit@1 | Hit@5 | Hit@10 | MRR (Full) | MRR@10 | Group Recall@5 | Group Recall@10 | Complete@5 | Complete@10 | Cond. Group Recall@5 | Cond. Complete@5 / @10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **T + R1** | 0.3810 | 0.6190 | 0.7143 | 0.5051 | 0.5040 | 0.5476 | 0.6667 | 0.4762 | 0.6190 | 0.7667 (n=15) | 0.6667 / 0.8667 |
| **T + R2** | 0.3810 | 0.6667 | 0.7143 | 0.4109* | 0.4366 | 0.6667 | 0.6905 | 0.6667 | 0.6667 | 0.9333 (n=15) | 0.9333 / 0.9333 |
| **T + R3** | 0.4762 | 0.6667 | 0.7143 | 0.5642 | 0.5631 | 0.6190 | 0.6667 | 0.5714 | 0.6190 | 0.8667 (n=15) | 0.8000 / 0.8667 |
| **T + R4** | 0.3810 | 0.5714 | 0.6667 | 0.4773 | 0.4722 | 0.4762 | 0.6429 | 0.3810 | 0.6190 | 0.6667 (n=15) | 0.5333 / 0.8667 |
| **V + R1** | 0.4286 | 0.8095 | 0.9048 | 0.5943 | 0.5874 | 0.7381 | 0.8571 | 0.6667 | 0.8095 | 0.7381 (n=21) | 0.6667 / 0.8095 |
| **V + R2** | 0.3810 | **0.9524** | **1.0000** | 0.4111* | 0.4679 | **0.9048** | **0.9524** | **0.8571** | **0.9048** | **0.9048** (n=21) | **0.8571** / **0.9048** |
| **V + R3** | **0.6190** | 0.9048 | **1.0000** | **0.7485** | **0.7485** | 0.8333 | **0.9524** | 0.7619 | **0.9048** | 0.8333 (n=21) | 0.7619 / **0.9048** |
| **V + R4** | 0.4286 | 0.7143 | 0.9048 | 0.5595 | 0.5525 | 0.6190 | 0.8810 | 0.5238 | 0.8571 | 0.6190 (n=21) | 0.5238 / 0.8571 |
| **C + R1** | 0.4286 | 0.8571 | 0.9524 | 0.5956 | 0.5929 | 0.7857 | 0.9048 | 0.7143 | 0.8571 | 0.7857 (n=21) | 0.7143 / 0.8571 |
| **C + R2** | 0.3810 | **0.9524** | **1.0000** | 0.4111* | 0.4679 | 0.8810 | 0.9048 | 0.8095 | 0.8095 | 0.8810 (n=21) | 0.8095 / 0.8095 |
| **C + R3** | 0.5238 | 0.9048 | **1.0000** | 0.7151 | 0.7151 | 0.8333 | 0.9286 | 0.7619 | 0.8571 | 0.8333 (n=21) | 0.7619 / 0.8571 |
| **C + R4** | 0.4286 | 0.7619 | 0.9524 | 0.5638 | 0.5612 | 0.6667 | 0.9286 | 0.5714 | 0.9048 | 0.6667 (n=21) | 0.5714 / **0.9048** |

`R2` is budget-dependent and selects a different order for each requested `top_k`. Its full-depth MRR is not directly comparable with consistent ranking policies. The original full-depth values above are retained as run-001 reported measurements; the corrected replay reports MRR@10 for R2 and omits its full-depth MRR from policy comparisons.

## 4A. Corrected retrospective replay

The corrected metrics use the 32 source-justified conjunctive groups (alternatives remain within each group). Group Recall@5 is reported as the macro average of per-question recall over fully indexed questions, followed by micro recall over indexed groups and end-to-end recall over all required groups. Complete@5/@10 use the end-to-end answerable-question denominator (21, where missing-index groups count against completeness), whereas conditional MRR@10 is computed only over fully indexed questions (`12` for `T` and `21` for `V` and `C`); missing-index questions are excluded from conditional recall and conditional MRR@10 rather than counted as retrieval failures, while end-to-end recall and Complete@5/@10 keep all 21 answerable questions in the denominator. These results are retrospective, not held out.

| Representation + policy | Indexed groups | Fully indexed / 21 | Macro group Recall@5 | Micro group Recall@5 | End-to-end group Recall@5 | Complete@5 / @10 (n=21) | MRR@10 (fully indexed) |
|---|---:|---:|---:|---:|---:|---:|---:|
| T + R1 | 20/32 | 12/21 | 0.7500 | 0.6000 | 0.3750 | 0.4286 / 0.4762 | 0.5882 |
| T + R2 | 20/32 | 12/21 | 0.9167 | 0.7500 | 0.4688 | 0.5238 / 0.5238 | 0.5037 |
| T + R3 | 20/32 | 12/21 | 0.9167 | 0.7500 | 0.4688 | 0.5238 / 0.5238 | 0.6833 |
| T + R4 | 20/32 | 12/21 | 0.7083 | 0.6000 | 0.3750 | 0.3810 / 0.4286 | 0.5708 |
| V + R1 | 32/32 | 21/21 | 0.6667 | 0.5313 | 0.5313 | 0.6190 / 0.6667 | 0.4862 |
| V + R2 | 32/32 | 21/21 | 0.8373 | 0.7188 | 0.7188 | 0.7619 / 0.7619 | 0.3767 |
| V + R3 | 32/32 | 21/21 | 0.7619 | 0.5938 | 0.5938 | 0.7143 / 0.7143 | 0.6552 |
| V + R4 | 32/32 | 21/21 | 0.5476 | 0.4688 | 0.4688 | 0.4762 / 0.6667 | 0.4573 |
| C + R1 | 32/32 | 21/21 | 0.7143 | 0.5625 | 0.5625 | 0.6667 / 0.7143 | 0.4917 |
| C + R2 | 32/32 | 21/21 | 0.8214 | 0.6875 | 0.6875 | 0.7619 / 0.7619 | 0.3720 |
| C + R3 | 32/32 | 21/21 | 0.7619 | 0.5938 | 0.5938 | 0.7143 / 0.7143 | 0.6139 |
| C + R4 | 32/32 | 21/21 | 0.5952 | 0.5000 | 0.5000 | 0.5238 / 0.7143 | 0.4659 |

Exact per-question/configuration deltas and group denominators are in `corrected_evaluation.json` and `per_question_delta.json`; source-anchor decisions and unresolved extraction are in `mapping_audit.json`. A missing-index group is reported as coverage unavailable, not as a measured zero retrieval result. Five source objects have incomplete structured extraction and seven are only candidate page/object matches; those do not receive corrected success credit. No ranking-driven judgment changes were made. R2 changes order with requested depth, so its MRR@10 is shown but its full-depth MRR is omitted. The combined R3 plus strictly scoped R4 policy remains a proposed candidate for a later evaluation, not a measured winning configuration.

### Per-category performance (`Complete@5 / Complete@10`, `MRR Full`, `Group Recall@5`)

| Policy + Rank | Text (`n=6`) | Table (`n=5`) | Figure (`n=5`) | Cross-paper (`n=5`) |
|---|---|---|---|---|
| **T + R1** | 1.00 / 1.00 (`0.917`, gr5 `1.00`) | 0.80 / 1.00 (`0.392`, gr5 `0.80`) | 0.00 / 0.00 (`0.000`) | 0.00 / 0.40 (`0.630`, gr5 `0.30`) |
| **V + R1** | 1.00 / 1.00 (`0.917`, gr5 `1.00`) | 0.80 / 0.80 (`0.351`, gr5 `0.80`) | 0.80 / 1.00 (`0.409`, gr5 `0.80`) | 0.00 / 0.40 (`0.636`, gr5 `0.30`) |
| **C + R1** | 1.00 / 1.00 (`0.917`, gr5 `1.00`) | **1.00 / 1.00** (`0.357`, gr5 `1.00`) | 0.80 / 1.00 (`0.409`, gr5 `0.80`) | 0.00 / 0.40 (`0.636`, gr5 `0.30`) |
| **C + R2** | 1.00 / 1.00 (`0.917`, gr5 `1.00`) | **1.00 / 1.00** (mrr10 `0.200`) | **1.00 / 1.00** (mrr10 `0.200`) | 0.20 / 0.20 (`0.625`, gr5 `0.50`) |
| **C + R3** | 1.00 / 1.00 (`0.917`, gr5 `1.00`) | **1.00 / 1.00** (`0.600`, gr5 `1.00`) | **1.00 / 1.00** (`0.650`, gr5 `1.00`) | 0.00 / 0.40 (`0.654`, gr5 `0.30`) |
| **C + R4** | 1.00 / 1.00 (`0.917`, gr5 `1.00`) | 0.40 / 1.00 (`0.198`, gr5 `0.40`) | 0.80 / 1.00 (`0.409`, gr5 `0.80`) | 0.00 / **0.60** (`0.661`, gr5 `0.40`) |

- **Separate oracle modality-filter diagnostic (`diagnostic_modality_filter`):** When explicitly given `modalities=("table",)` or `modalities=("figure",)`, `C` achieves `5/5` (`1.0`) Complete@1 and `5/5` (`1.0`) Complete@5 on tables, and `4/5` (`0.8`) Complete@1 (`FG04` rank 2) and `5/5` (`1.0`) Complete@5 on figures (`V` identical; `T` `4/5` Complete@1, `5/5` Complete@5 on tables, `0/5` on figures).
- **Unanswerable queries (`UN01..UN03`):** Under `C + R1`, answerable top-1 cosine scores spanned `0.6125` (min) / `0.7206` (median) / `0.8601` (max), while unanswerable top-1 distractors scored `UN01: 0.5733` (`attention-v7` text, top-5 `[0.5733, 0.5412, 0.5070, 0.5049, 0.5045]`), `UN02: 0.5281` (`attention-v7` text, top-5 `[0.5281, 0.4963, 0.4917, 0.4857, 0.4710]`), and `UN03: 0.5681` (`attention-v7` text, top-5 `[0.5681, 0.5132, 0.5055, 0.5046, 0.4877]`). Nearest-neighbor similarity never establishes answerability or safe abstention on out-of-scope questions.

## 5. Original performance, resources, and CPU baseline (reported measurements)

### Main 5-paper CUDA evaluation (`bwrap --unshare-net`, `batch_size=4`)

- **Instrumented stage sum:** `135.72 s` is the sum of reported `68.42 s` ingestion and `67.30 s` Policy `C` indexing stages. It is not a continuous end-to-end wall-clock measurement. Process invocation/setup and work outside these timers are not included; query-vector embedding/retrieval and correctness diagnostics are separate. The later T/V indexing stages reused matching C vectors and are not included in the sum.
- **Stage timings (`C`):** Model init + SHA-256 asset verification `9.0709 s`; representation planning `0.0509 s`; GPU batch embedding (`1,562` inputs) `55.2282 s`; SQLite transactional publication `2.9476 s`; repository reopen `0.0006 s`.
- **Policy incremental runs (`T`, `V`):** Planning `0.0295 s` / `0.0497 s`; delta GPU embedding (`18` uncached tables each) `5.6506 s` / `2.3306 s`; SQLite publication `2.8695 s` / `2.9082 s`.
- **Query latency (`C`, warm GPU query + CPU SQLite):** Query embedding (`n=24`) `p50 = 0.0395 s`, `p95 = 0.0502 s`, `max = 0.0505 s`. SQLite retrieval (`top_k=5`, `1,562` vectors) `p50 = 2.3104 s`, `p95 = 2.3579 s`, `max = 2.4395 s` (`top_k=10` `p50 = 2.3053 s`; full `1,562` sort `p50 = 2.3240 s`).
- **Peak memory & disk:** Worker peak RSS `5,198,258,176 B` (`4.84 GiB`); sampled GPU worker VRAM peak `4,440 MiB` (`nvidia-smi` free before/after worker exit: `4,896 MiB` / `5,001 MiB`); the three-index SQLite database measured `247,865,344 B` (`~236.4 MiB`) after indexing. This is persistent database size, not a per-query vector payload. One 2,048-dimensional float32 query vector is `8,192 B` before JSON encoding; retrieval scans indexed evidence vectors. Asset directory `14,534,318 B` (`13.86 MiB`).

### Bounded single-paper CPU production-path run (`control-synthetic`, `4 threads`, `batch_size=1`)

Executed [evaluate_cpu_subset.py](../experiments/phase5c3/evaluate_cpu_subset.py) offline against the full canonical snapshot of `control-synthetic` (`19` evidence records: `16` text, `1` table, `2` figures; `available_ram_before = 16,381,845,504 B`, verified config identity `3e7184407db55ea120ac713f341bdaac1fca64f7bf16a68846f1dd34cc30529c`):

- **Timings & memory:** Model init `20.2376 s`; index embedding + publish (`19` items) `38.8314 s` (`~2.04 s/item`); total CPU run `62.7358 s`; peak worker RSS `6,134,259,712 B` (`5.71 GiB` < `10 GiB` limit).
- **Queries (`top_k=5`):** `TX06` (`1.2369 s`, top-1 `text` `0.632288`, expected modality rank `1`); `CPU_TABLE` (`1.2579 s`, top-1 `table` `0.607474`, expected rank `1`); `CPU_FIG` (`1.1720 s`, top-1 `text` `0.869397`, expected `figure` rank `3`).
- These CPU checks report expected-modality positions, not retrieval of audited relevant evidence. They do not establish CPU retrieval quality.
- A simple linear extrapolation of this one 19-item, single-paper CPU run to 1,562 records exceeds 50 minutes. This is an unvalidated extrapolation, not a measured five-paper CPU workload.

## 6. Correctness diagnostics and failure analysis

### Integrated storage & security checks (`9/9` passed)

The original `correctness_diagnostics` reported all nine checks passed, including reopen/canonical resolution, paper and modality filtering, cross-workspace rejection, incompatible configuration rejection, and stale-snapshot rejection. Its `provenance_integrity = 1.0` applies to these storage/index checks; it does not establish source-object mapping accuracy, correct extraction, or retrieval answer validity. The source audit below is separate.

### Original run-001 failure interpretation (historical; mapping validity limits conclusions)

The interpretations below describe why the original rankings behaved as recorded. They are not source-validated proof that the retrieval system successfully found the requested scientific facts; corrected judgments and source audit results above govern that assessment.

1. **Modality score imbalance (visual vs. text):** Cross-modal image-only queries score lower (`0.48–0.65` on relevant figures, `0.64–0.72` on `C` tables) than lexical/semantic matches on short descriptive prose chunks (`0.64–0.80`). Without modality-aware scoring, `C + R1` misses `FG04` at `@5` (`rank 7`, `0.5397`, behind 5 `unet-v1` text chunks `0.6656..0.5420` and 1 `resnet` figure `0.5730`). Applying `R3` (`+0.05`) moves `FG04` to `rank 4` (`5/5` figure@5) while preserving `1.0` text@5. Conversely, `R2` harms cross-paper text recall when top-8 texts cannot hold both sides: on `CP05`, reserving slots `9–10` for visuals displaces `docling-techreport-v5` text (originally `rank 10`, `0.5008`) off the list cleanly (`C + R2` `CP05@10` fails!).
2. **Cross-paper ranking imbalance (`CP01`, `CP03`, `CP04`):**
   - `CP01`: `resnet-cvpr2016` text dominates ranks `1–8` (`0.7084..0.6211`), pushing `attention-v7`'s originally mapped residual-connection passage to `rank 13` (`0.6068`) in `C + R1` and `C + R3`. `R4` (paper-aware round-robin) brings both originally mapped sides into top-10 (`g0@4`, `g1@10`); this shows a ranking effect under the original mapping, not verified success on the corrected scientific comparison.
   - `CP03`: Requires tables/quantitative mAP comparisons across `resnet-cvpr2016` and `docling-techreport-v5`. `C + R1` returns `docling` prose (`g1@1`, `0.6686`) plus 3 ResNet architectural text chunks (`0.5935..0.5732`), while ResNet's ImageNet table sits at `rank 49` (`0.4867`) and misses both `R3` (no explicit `"table"` keyword in `"validation error rates"`) and `R4` (round-robin pulls top-1 ResNet text, not tables).
   - `CP04`: Combines U-Net microscopy figure (`rank 18`, `0.4886`) with `control-synthetic` vector chart (`rank 774`, `0.2757`) and table (`rank 62`, `0.3911`), swamped by `unet-v1` prose (`rank 1–9`, `0.6399..0.5347`). `C + R4` over-allocates 5 papers (`tb` / `fig` pushed past rank 10), scoring `0` groups inside top 10.
3. **Why `R4` regressed single-paper tables (`TB01`, `TB03`, `TB05`):** Queries containing `"versus"` (`TB01`, `TB03`) or `"compare"` (`TB05`) matched `_COMPARATIVE_CUE_RE` with `< 2` named papers, triggering 1-per-paper round-robin across all 5 documents in slots `1–5` and pushing the target paper's table from rank `2–4` down to `6–8`. Paper diversification must gate strictly on multi-paper cues (e.g., `>= 2` referenced papers or explicit corpus-wide synthesis mode), not single-paper comparative phrasing.
4. **Canonical text fragmentation:** The original run counted `1,518` text evidence records; that is `97.2%` of `1,562` indexed evidence records, not a token share. It reported `1,003 / 1,518` (`66.1%`) under 50 characters and `1,159 / 1,518` under 100. Short records may increase vector count and compete with visual candidates; this benchmark did not measure a causal reduction from passage grouping.
5. **Reported `~2.31 s` SQLite query profile (not independently reproducible from retained files):** The report gives a `TX01` profile (`2.2266 s` total, `1,562` rows) and this breakdown:
   - `latest_completed_on` across `5` matched docs: **`1.0123 s` (`45.5%`)**, attributed to canonical record validation and asset hashing.
   - `json.loads(vector_json) + _vector()` per row: **`0.9570 s` (`43.0%`)** — parses ~`240 MB` of stored text-JSON floats across all `1,562` vectors per query.
   - SQL `JOIN` fetch `0.0269 s`, linear `evidence_id` lookup `0.0333 s`, `_digest()` `0.0340 s`, and pure-Python dot product `0.1263 s`.

   The profiling script and raw per-operation output are not present in retained run-001 files, so this detailed breakdown is reported but not independently reproducible. A sub-100-ms result from packed vectors or caching remains an unverified optimization projection, not a measurement.

## 7. Original provisional gate summary (historical only)

| Provisional Gate | Target | `C + R1` | `C + R2` | `C + R3` | `C + R4` | Gate Status (Best `C`) |
|---|---|---:|---:|---:|---:|---|
| Known-answer group Recall@5 | `>= 0.80` | 0.7857 (fail) | **0.8810** (pass) | **0.8333** (pass) | 0.6667 (fail) | **PASS** (`R2`/`R3`) |
| Table Complete@5 | `>= 4/5` (`0.80`) | **5/5** (pass) | **5/5** (pass) | **5/5** (pass) | 2/5 (fail) | **PASS** (`R1`/`R2`/`R3`) |
| Figure Complete@5 | `>= 4/5` (`0.80`) | **4/5** (pass) | **5/5** (pass) | **5/5** (pass) | 4/5 (pass) | **PASS** (`R1`/`R2`/`R3`/`R4`) |
| Cross-paper Complete@10 | `>= 4/5` (`0.80`) | 2/5 (fail) | 1/5 (fail) | 2/5 (fail) | 3/5 (fail) | **FAIL** (max `3/5` under `R4`) |
| Provenance integrity | `100%` | **100%** (pass) | **100%** (pass) | **100%** (pass) | **100%** (pass) | **PASS** |
| Cross-workspace leakage | `0` | **0** (pass) | **0** (pass) | **0** (pass) | **0** (pass) | **PASS** |
| 5-paper prep (`<= 10 min`) | `<= 600 s` | `135.72 s` | `135.72 s` | `135.72 s` | `135.72 s` | **PASS** (local prep only) |

- The original gates and recommendation above are historical and depend on the invalidated original mapping. The corrected replay does not establish a winning representation or ranking policy. `C + R3` and the combined R3 plus strictly multi-paper-scoped R4 remain candidates for a separate future evaluation. No production retrieval choice is made here.
- **Suggested follow-up experiments (deferred, not implemented):** (1) Source-preserving paragraph/heading grouping retaining exact child `evidence_id` and bounding regions (`1,003` fragments `< 50 chars`); the proposed ~3–4x index-size reduction is an unverified projection, and retrieval effects are unmeasured; (2) packed IEEE-754 float32 vector BLOB storage + validated snapshot read caching in `SQLiteEvidenceRetriever`; (3) sub-query decomposition per target paper for `CP03`/`CP04`-style multi-paper multimodal comparisons.

## 8. Deterministic harness & backend verification

- Focused offline command `UV_OFFLINE=1 uv run --locked --no-sync --project backend pytest -q experiments/phase5c3/test_eval.py backend/tests/test_retrieval_evaluation.py backend/tests/test_storage.py backend/tests/test_local_retrieval.py backend/tests/test_local_embedding.py`: **101 passed**.
- Full locked offline command `UV_OFFLINE=1 uv run --locked --no-sync --project backend pytest -q backend/tests`: **677 passed, 1 warning, 175 subtests passed** (Starlette `httpx` deprecation warning).
- `git diff --check`: passed (exit code `0`).
- Run-001 remains immutable: 66 original files were SHA-256 recorded and rechecked. The separate `artifacts/phase5c3/retrospective-audit-001/` bundle binds those hashes, the corrected mapping, source audit, saved ranking replay and per-question deltas. Future-run hashes and configuration are in [future_run_lock.json](../experiments/phase5c3/future_run_lock.json); the lock was created after rankings were inspected and is not retroactive.
- No inference or parser rerun occurred. The future evaluation harness was not executed; `validate_run_protocol` verified the updated lock, `audit_manifest.json` / `corrected_mapping.json` / `retrospective_judgments.json` bindings, source PDFs, and exact latest-completed canonical snapshot identities.
