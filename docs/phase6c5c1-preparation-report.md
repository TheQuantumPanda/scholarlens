# Phase 6C.5c.1 Task 2 preparation report

## Outcome

The P02 gate passed. The initial P07 indexing OOM at configured batch four was recovered under P15 using batch size one and a fresh worker. P16 synthetic individual-versus-batch consistency passed the stated tolerance. P17 P08 preparation also passed with a fresh worker and batch size one. All seven pilot papers now have completed snapshots and fourteen ready indexes. P05 remains deferred. This establishes corpus/index readiness only; live pilot execution remains outside this report.

No provider inference, research upload, model download, benchmark modification, production schema change, system package change, or Git write operation occurred. The accepted P12–P14 report and architecture record remain intact. `uv run --project backend --no-sync` was used, preserving the existing backend environment and lockfile.

## Baseline and frozen benchmark

Read-only Git verification found branch `feat/v2-phase6c-research-synthesis`, HEAD `b47f943a9617238a5800e20c062e7f355e0909cd`, and commit message `feat(v2): implement and validate Phase 6C.5 evaluation infrastructure`. The working tree contains the intentionally untracked `evaluation/phase6c5/` benchmark artifacts, preserved runtime provisioning documentation, and the Task 2 changes listed below. No Git metadata was changed.

The existing validator passed again. It confirmed the frozen fingerprints:

| Artifact | SHA-256 |
|---|---|
| `corpus_manifest.json` | `bda4874cba39cc7dab96fa29795d62945d19e87f25a69ef78f4946419ce7cfeb` |
| `benchmark_cases.json` | `c9677d5567ff5f10ecc663315a17f388e0bc0f07fe98ca61358ed0ac78103a43` |
| `validation_report.md` | `c1626be228454c7edc1e933832de681ba7999f67028535aa98867724e96c3d2b` |

Inventory remains 8 papers, 4 groups, 187 physical pages, 40 cases, 138 findings, 140 anchors, 44 structured-analysis field annotations, 10 relationship annotations, and 6 absence audits.

## Runtime and worker launch

The repository backend remains on Torch `2.9.1+cpu` and torchvision `0.24.1+cpu`; `torch.version.cuda` is `None`, and backend CUDA is unavailable. `backend/pyproject.toml` SHA-256 remains `6de639e2baa9698e6240660aabf25373c83351f2b32cf481214840a878909abe`; `backend/uv.lock` remains `b806d19b82c6f304f2e59f45015d9ce7d5a77e77670775e4eee8fed04bb38e6f`.

The preparation runner configured `QwenRuntimeConfig.python_executable` directly to `/home/mash/.local/share/scholarlens/embedding-worker/venv/bin/python`. The adapter's child-process environment now explicitly sets `USE_HUB_KERNELS=NO` together with its existing Hugging Face offline flags. A focused worker test observes that exact setting inside the launched child. The actual preparation worker reported the approved model `Qwen/Qwen3-VL-Embedding-2B`, revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`, CUDA device `cuda:0`, bfloat16 compute, NF4 double quantization, SDPA, 2,048 dimensions, and `last_attention_mask_1_fp32_l2` pooling. The model weight digest matched `c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1`. The environment was not synchronized or modified.

## Dedicated storage and ownership

Storage root: `/home/mash/.local/share/scholarlens/phase6c5c1`. Its database is schema v9 and was initialized as a new evaluation database; no historical application database was opened for write or migrated. The database was 27,365,376 bytes and the whole evaluation root was 44,194,957 bytes at inspection. Four group workspaces exist: `phase6c5c1-group-a` (P01, P02), `phase6c5c1-group-b` (P03, P04), `phase6c5c1-group-c` (empty, P05 deferred), and `phase6c5c1-group-d` (P06, P07). All current workspace counts are within the five-document limit. P08 was not registered.

Each persisted paper/document is owned by its group workspace. Source bytes, canonical evidence, snapshot visual assets, vectors, indexes, and local per-paper manifests remain under the external local storage root. Both indexes for a paper share its exact canonical snapshot, document, source SHA-256, extraction revision, pipeline identity, and schema version.

| Paper | Document | Snapshot | `canonical-v1` index | `canonical-text-only-v1` index |
|---|---|---|---|---|
| P01 | `doc_70415e9b78da471c9f2470938d906913` | `snap_c13aeffa9edd478280a0887ee01718a7` | `idx_6d82b8e50cf44a67a0a38a7b77e5989a` | `idx_bdeab2e017474f40adf1477987b15ff3` |
| P02 | `doc_68a4b526990343fface4f080bc9c92ba` | `snap_58946954784a444b86137ffc18a4f493` | `idx_ac8c68f9c782432eb12651129240ef4f` | `idx_ccd1befffc624d428a5b4c187412670b` |
| P03 | `doc_c1904c6f6c1e4d2ea6a9331092f1f981` | `snap_5f4c1a3716414b58adfe8cc294b5ca21` | `idx_a66c45cfbc4b4973a964d99c715c66f3` | `idx_ef1a83f6c79749948c70bbe1455ae519` |
| P04 | `doc_0487807de74c441ca23ce17651747ede` | `snap_5048cdf4ec344966a7a45385acef7a65` | `idx_a9a4d1188d77462db836ea8ed41e81c5` | `idx_d0efc611a3e74347bcf2634dd9a60846` |
| P06 | `doc_ba3099265c1b42d69ca2140dbf807512` | `snap_c80d3fdffdd34f51ad4eb3339489dca9` | `idx_6f4ee6340aca4388a6da6d978c20c197` | `idx_6f751061375f4dd0b49c4e3f7a389af4` |
| P07 | `doc_984b89fa79134c00befffcae83a1169b` | `snap_1ebabf7f5e164c74b5f3e672cbd8eb4f` | `idx_4ce9b78d42734cac88e6a1d122646adc` | `idx_450b6a5a4b5b42c4b4be7d911d996a8c` |
| P08 | `doc_d0dabf5983834d2c87d02af3d3963a97` | `snap_8ee184bfde19478699f6f8deaa7441a2` | `idx_403cf9318dbe41bdbf0452e23fe40cb3` | `idx_ee0b3c3ff4cf4f59ae71f81b9cc14d2d` |

## Original source integrity and preparation matrix

All eight approved source PDFs were available locally and rechecked against the frozen manifest after the stopped run. File sizes and physical page counts below are observed; the hash column is the manifest SHA-256 and each comparison matched. P05's file was checked for integrity but was not ingested.

| Paper | Original filename | Bytes | Pages | SHA-256 | Preparation state |
|---|---|---:|---:|---|---|
| P01 | `1706.03762v7.pdf` | 2,215,244 | 15 | `bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697` | Snapshot complete; both indexes ready |
| P02 | `so19a.pdf` | 502,186 | 10 | `6cf2013936e99f40b789b35a4ae0c717b5ff52ea1dd668ff3cc12c2c66fedefd` | P02 gate passed; both indexes ready |
| P03 | `Conf_Text_Communication_and_Malicious_Text_Detection_Using_Blockchain (10).pdf` | 1,498,609 | 6 | `fd3eb7b6ef0e4740114022f4e62050c7b5a746ba6b856970d57139ec07a29e79` | Snapshot complete; both indexes ready |
| P04 | `Conf_DETECTION_OF_BRAIN_TUMOR_USING_EEG_SIGNAL_THROUGH_DEEP_LEARNING.pdf` | 629,199 | 6 | `322a2bd1bf424c41b1d44c1088d623ca1c2b0f8e7090a44cd050b363444a7dc3` | Snapshot complete; both indexes ready |
| P05 | `A Comprehensive Survey of Retrieval-Augmented Generation (RAG) Evolution, Current Landscape and Future Directions.pdf` | 523,247 | 18 | `0e0ea3430c2cba9a8f5dd06e17581e7cdaa42184130b69ff733a5ff9fc6a37db` | Deferred to full-benchmark preparation; no application record |
| P06 | `telecommuting.pdf` | 238,377 | 7 | `b66e30221e14d1ad175aa22bbf29a175f0db8b1f40ac3c074fc0865afcc39616` | Snapshot complete; both indexes ready |
| P07 | `mang-anwar-2026-does-working-from-home-improve-employees-productivity-empirical-evidence-from-a-meta-analysis.pdf` | 2,434,301 | 39 | `6e721342f8f05238cb62b5559ac4ff1f89599f6421c7419257fa9fccfb63e7a4` | Snapshot reused; both indexes ready at batch one |
| P08 | `22-063_639195cc-e7b5-47d3-9281-62d192c5b916.pdf` | 5,694,722 | 86 | `f703161fe83c64878a2067f61cfd2f0137a4749a11362be5f95f9695acbbb570` | Snapshot and both indexes ready at batch one |

The actual extraction identity for prepared snapshots is pipeline `local-docling-slim-2.156.0:5aa63905f0db8391a9bef48f12ca7c0e8443b496b84d5404fe89fe13c942fb65`, extraction revision `local-v1`, schema `1`. The pinned local Docling model assets and parser runtime were verified before extraction.

| Paper | Text / table / figure evidence | Accepted caption relationships | Multimodal vectors | Text-only vectors | Text-only exclusions |
|---|---:|---:|---:|---:|---:|
| P01 | 539 / 4 / 6 | 1 | 549 | 543 | 6 figures |
| P02 | 304 / 4 / 4 | 0 | 312 | 308 | 4 figures |
| P03 | 106 / 5 / 8 | 8 | 119 | 111 | 8 figures |
| P04 | 110 / 1 / 9 | 9 | 120 | 111 | 9 figures |
| P06 | 103 / 0 / 2 | 0 | 105 | 103 | 2 figures |
| P07 | 431 / 6 / 5 | 6 | 442 | 437 | 5 figures |
| P08 | 1487 / 30 / 15 | 33 | 1532 | 1515 | 15 figures; 2 tables without eligible cells |
| P05 | Not extracted | — | Not ready | Not ready | Not indexed |

Table representations were cells-only in the text-only policy and cells plus crop in the multimodal policy for these ready papers. Multimodal representations included each extracted figure crop. Source/index validation used existing ownership, provenance, crop-digest, index configuration, snapshot, and runtime-binding contracts. P02 additionally had eight extracted table/figure visual assets re-resolved and SHA-256 checked. Its canonical collection had 196 table cells. P02 reported 115 canonicalization diagnostics, zero parser diagnostics, and no accepted caption relationships; multiple caption references were unresolved. The extraction completed without substituting a pipeline or inventing relationships. No source excerpts are reproduced here.

## Mandatory P02 gate evidence

P02 source fingerprint and 10-page count matched before ingestion. A new completed snapshot `snap_58946954784a444b86137ffc18a4f493` belongs to document `doc_68a4b526990343fface4f080bc9c92ba` in workspace `phase6c5c1-group-a`. It contains 304 text, 4 table, and 4 figure evidence records. Both indexes bind that exact snapshot and source:

| Policy | Configuration identity | Index ID | Ready representations | Exclusions |
|---|---|---|---:|---|
| `canonical-v1` | `626021c1f8289411180cdc9fa44f6282e701dbc2afd05702b92bf5d3ca74e549` | `idx_ac8c68f9c782432eb12651129240ef4f` | 312 | 0 |
| `canonical-text-only-v1` | `56f8ee4522e40cb776301481cbe6d2c6ff4f2467feb7083c415b4627aaad7c1f` | `idx_ccd1befffc624d428a5b4c187412670b` | 308 | 4 figure exclusions |

Both indexes remained ready together. The text-only index contains 304 original-text and 4 table-cells-only representations and no visual or image-conditioned representation. The multimodal index contains 304 original-text, 4 table-cells-and-crop, and 4 figure-crop representations. The multimodal representation planner and text-only exclusion validator re-derived these inventories from the same snapshot. Runtime-bound source/index validation passed, and local fixed diagnostic retrieval returned hits under each policy. The first P02 run returned 3 hits per general query and 3 for a figure-modality query; the resumability check returned 2 hits per policy. No Groq or external inference ran.

Measured P02 wall times from the first actual preparation: extraction 21.905 s; `canonical-v1` build (embedding plus persistence) 52.702 s; text-only build 10.265 s; complete preparation through both retrieval checks 94.036 s. A later command reopened and reused the same snapshot and both indexes; extraction restore took 0.215 s and no embeddings or index writes were repeated.

## Pilot paper dependencies and readiness

The exact paper scopes were read from the frozen benchmark. `route_case` validated that all 40 cases route once to one group workspace and that each pilot case resolves to one workspace without changing its exact paper scope.

| Pilot case | Frozen paper dependencies | Readiness |
|---|---|---|
| TXT-01 | P01 | Ready |
| TBL-03 | P03 | Ready |
| FIG-04 | P04 | Ready |
| ANA-01 | P02 | Ready |
| XQA-01 | P01, P02 | Ready |
| SYN-03 | P06, P07, P08 | Blocked: P07 indexes missing; P08 not prepared |
| UNA-03 | P04 | Ready |

P05 is not a pilot dependency and remains deferred to full-benchmark preparation. The seven-case pilot as a whole is not ready because SYN-03 requires P07 and P08.

## P15–P17 recovery and resource observations

P16 used three synthetic, non-sensitive inputs: text-only, image-only, and combined text/image. Individual calls and one three-item batch used the same adapter, runtime, input objects, preprocessing and configuration identity. The numerical acceptance gate was cosine similarity >=0.998 per input; this permits small batch-shape floating-point differences while requiring near-collinearity. All vectors were finite, 2,048D, and unit-normalized. Results:

| Input | Cosine | Max absolute component difference | L2 difference | Individual / batch norm |
|---|---:|---:|---:|---:|
| Text | 0.999806 | 0.002056 | 0.019713 | 1.000000026 / 1.000000001 |
| Image | 0.998875 | 0.005151 | 0.047432 | 0.999999993 / 1.000000007 |
| Text + image | 0.999395 | 0.004212 | 0.034771 | 0.999999993 / 0.999999993 |

All passed. Total diagnostic elapsed time was 23.130 s, including runtime startup and all calls. This is synthetic consistency evidence only; it does not prove identical real-corpus rankings. The diagnostic worker was closed before P07 recovery.

P07 reused snapshot `snap_1ebabf7f5e164c74b5f3e672cbd8eb4f`. With a fresh worker and `batch_size=1`, the multimodal index built 442 representations in 138.811 s (137.500 s embedding, 0.726 s publication); the text-only index built 437 in 28.257 s (26.999 s embedding, 0.684 s publication). The text-only index excluded 5 figures; the multimodal index retained 5 figure crops and 6 table-cell-plus-crop representations. Both were ready and each local retrieval check returned two hits. Eleven visual assets were resolved and digest-checked.

P08 source hash and 86-page count matched. Its new completed snapshot is `snap_8ee184bfde19478699f6f8deaa7441a2`. Extraction took 180.656 s. It contains 1,487 text, 30 table, and 15 figure records, with 33 caption relationships and 1,723 table cells. A Docling warning reported the predicted table structure on physical page 44 hit the decode limit; the table text was retained as one cell. Forty-five visual assets were verified. With a fresh worker and batch size one, the multimodal index built 1,532 representations in 624.000 s (619.764 s embedding, 2.241 s publication); text-only built 1,515 in 88.507 s (84.316 s embedding, 2.271 s publication). Text-only excluded 15 figures and two tables without eligible text cells. Both indexes are ready; each diagnostic retrieval returned two hits.

Before P07, an `nvidia-smi` point sample showed 4,851 MiB free. During P07, samples were about 1.8–1.9 GiB free; no OOM occurred. Before P08, 4,893 MiB was free; during its run, samples ranged around 2.2–3.2 GiB free. These are point samples, not peaks. The original batch-four OOM record remains as historical evidence: 319.12 MiB available, 3.36 GiB allocated, 795.77 MiB reserved but unused, and a failed 296 MiB allocation. The successful batch-one runs show that one-at-a-time execution was sufficient for P07 and P08; they do not establish that every possible individual input is safe under all host conditions.

## Implementation and verification

The scoped changes add `USE_HUB_KERNELS=NO` to the existing worker subprocess environment and a focused assertion for the child process; add separate embedding/publication timing fields to `IndexBuildOutcome`; add minimal deterministic group routing and synthetic validation; and add an evaluation-only sequential preparation CLI with explicit local paths, source/page checks, schema-v9 workspace setup, local progress manifests, compatible snapshot/index reuse, dual-policy index checks, local retrieval, and case-routing validation. No production schema or dependency changes were made.

Focused verification passed: 129 tests across ingestion, embedding, retrieval, research preparation, the Phase 6C.5 runner, and new preparation-routing tests. Syntax compilation passed for the changed/new Python files. `git diff --check`, frozen benchmark validation, and `uv pip check` for the worker environment passed. The full backend suite was not run. The worker environment remained the provisioned CUDA environment; the backend remains CPU-only with unchanged dependency manifest hashes.

Changed tracked source/doc inventory: `backend/src/scholarlens/embedding/qwen.py`, `backend/src/scholarlens/embedding/service.py`, `backend/tests/test_local_embedding.py`, `backend/src/scholarlens/phase6c5_preparation.py`, `backend/tests/test_phase6c5_preparation.py`, `evaluation/scripts/prepare_phase6c5c1.py`, `evaluation/README.md`, and `docs/phase6-architecture.md`. `docs/phase6c5c1-runtime-provisioning-report.md` remains the previously accepted untracked P12–P14 report. `docs/phase6c5c1-preparation-report.md` is new. Frozen `evaluation/phase6c5/` artifacts remain intentionally untracked and untouched.

## Readiness verdict

P02 passed its mandatory gate, and the P15–P17 recovery completed P07 and P08. Read-only consolidated checks confirmed seven pilot papers, fourteen ready policy-specific indexes, matching completed snapshot/source bindings, distinct policy identities, 2,048 dimensions, and all 40 case routes. SYN-03 resolves P06/P07/P08 in group D. The original P07 OOM is resolved for this corpus under batch size one. P05 remains deferred; no live pilot inference ran and Phase 6C.5c.2 was not started.
