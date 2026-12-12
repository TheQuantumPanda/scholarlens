# Phase 5C.4A: Targeted Retrieval Optimization Report

**Status:** Experimental checkpoint closed out (PR #13 reviewed at `cb83b1dcff40011a139ded3a7e1f7504afcff23c`; no production contracts or databases modified)
**Protocol ID:** `phase5c4a-optimization-protocol-v1`  
**Development-set disclosure:** All measurements use the 5-paper Phase 5C.3 corpus (`45` pages, `1,562` canonical evidence records) and the retrospective `32`-group judgments ([retrospective_judgments.json](../experiments/phase5c3/retrospective_judgments.json)). This is development-set optimization, **not** an independent or held-out research benchmark (`independent_or_held_out = false`).

---

## 1. Preflight & Historical Integrity

- Verified Phase 5C.3 `future_run_lock.json` and `artifacts/phase5c3/run-001/workspace/state.sqlite3` via `validate_run_protocol` (`5` snapshots verified).
- Preserved `artifacts/phase5c3/run-001/`, `artifacts/phase5c3/retrospective-audit-001/`, and [future_run_lock.json](../experiments/phase5c3/future_run_lock.json) untouched.
- Verified across all `24` questions (`32` groups) that [retrospective_judgments.json](../experiments/phase5c3/retrospective_judgments.json) `alternatives` and `artifacts/phase5c3/retrospective-audit-001/corrected_mapping.json` (`groups_by_representation["C"]`) are **100% equivalent** (`0` differences).
- Froze Phase 5C.4A policies, parameters, and resource bounds in [protocol.py](../experiments/phase5c4/protocol.py) and persisted `artifacts/phase5c4/protocol_lock.json` (SHA-256 `0e2f36297716dfae5fa8cefb66ca10c2e2cd028e91b6ca32d5d116ca86eed258`) prior to running experiments. **Qualification:** protocol parameters were frozen as reported, but are not automatically enforced by the experimental entry points.

---

## 2. Scoped Ranking Replay

Replayed over saved Policy `C` full rankings (`artifacts/phase5c3/run-001/full_rankings.json`, `0` new embeddings) in [ranking_replay.py](../experiments/phase5c4/ranking_replay.py).

- **`D_SCOPED_*` / `E_SCOPED_R3_*` allocation rule:** Triggers multi-paper round-robin (`rounds = 2`, one global `top_k` budget, deduplication by `evidence_id`, deterministic tie-break `(-effective_score, paper_id, evidence_id, representation_id)`, deterministic backfill) **only** when `len(selected_papers) >= 2`. Never triggers on single-paper `"compare"` or `"versus"` cues.
- **`surface_explicit` vs `workflow_scoped`:** `surface_explicit` uses `detect_mentioned_papers(question)` without corpus filtering; `workflow_scoped` uses explicit `scope_papers` supplied by [questions.json](../experiments/phase5c3/questions.json) (benchmark-supplied workflow scope, **not** automatically discovered).

| Policy | Paper Selection | Micro Group Recall@5 | Complete@5 (`n=21`) | Complete@10 (`n=21`) | MRR@10 | Table@5 | Figure@5 | Cross-Paper@5 / @10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A (`C+R1`)** | None | `18/32` (`0.5625`) | `14/21` (`0.6667`) | `15/21` (`0.7143`) | `0.4917` | `1.00` | `0.60` | `0.00` / `0.00` |
| **B (`C+R3`)** | None | `19/32` (`0.5938`) | `15/21` (`0.7143`) | `15/21` (`0.7143`) | `0.6139` | `1.00` | `0.80` | `0.00` / `0.00` |
| **C (`C+R2` diag.)** | None | `22/32` (`0.6875`) | `16/21` (`0.7619`) | `16/21` (`0.7619`) | `0.3720` | `1.00` | `0.80` | `0.20` / `0.20` |
| **D (`Scoped`)** | `surface_explicit` | `19/32` (`0.5938`) | `14/21` (`0.6667`) | `15/21` (`0.7143`) | `0.5036` | `1.00` | `0.60` | `0.00` / `0.00` |
| **D (`Scoped`)** | `workflow_scoped` | `19/32` (`0.5938`) | `14/21` (`0.6667`) | `15/21` (`0.7143`) | `0.5048` | `1.00` | `0.60` | `0.00` / `0.00` |
| **E (`Scoped + R3`)** | `surface_explicit` | **`20/32` (`0.6250`)** | `15/21` (`0.7143`) | `15/21` (`0.7143`) | `0.6243` | **`1.00`** | **`0.80`** | `0.00` / `0.00` |
| **E (`Scoped + R3`)** | `workflow_scoped` | **`20/32` (`0.6250`)** | `15/21` (`0.7143`) | `15/21` (`0.7143`) | **`0.6283`** | **`1.00`** | **`0.80`** | `0.00` / `0.00` |

**Key findings:**
1. Gating paper diversification strictly on `len(selected_papers) >= 2` eliminates `R4`'s single-paper table regressions (`TB@5 = 1.00` vs `R4`'s `0.40`).
2. `E_SCOPED_R3` improves Micro Group Recall@5 by **one required group** (`20/32` vs `19/32` for `C+R3`) and MRR@10 (`0.6243`/`0.6283` vs `0.6139`) with zero table/figure regression, **but achieves zero complete cross-paper successes out of five (`0/5`)**.
3. **No winning universal ranking policy has been established.** Cross-paper `Complete@10` remains `0/5` under ungrouped Policy `C` because relevant visual/text items in the second paper still sit below `top_k` within that paper's own candidate list.

---

## 3. Source-Preserving Contextual Passage Grouping (Deferred from MVP)

### 3.1 Corpus Fragmentation & Grouping Prototype

Canonical `TextEvidence` inspection across the 5 papers (`1,518` text records, all `pymupdf_native`) showed `1,006` records under 50 characters (`1,161` under 100 characters), including two-column layout jumps (e.g., `resnet-cvpr2016` `x0=50 -> 309`), figure diagram labels, section headings, and page-number footers.

Implemented [grouping.py](../experiments/phase5c4/grouping.py) with two deterministic, page-local, non-overlapping policies that preserve `100%` of canonical `evidence_id`s (`0` dropped short fragments, `0` cross-paper/snapshot merges, breaking on non-text evidence, captions, relationship sources, section headings, page-number footers, and spatial column/y-jumps):

- **`G1_conservative` (primary, 150–250 words):** `1,518 -> 461` text vectors (`69.6%` text vector reduction; `505` total vectors including `44` unchanged visual vectors; `1,518/1,518` exact unique child coverage; `word_count` min=`1`, p50=`16`, mean=`50.3`, max=`301`; `4.14 MB` packed float32).
- **`G2_compact` (variant, 100–150 words):** `1,518 -> 517` text vectors (`65.9%` text vector reduction; `561` total vectors; `1,518/1,518` exact unique child coverage; `word_count` min=`1`, p50=`20`, mean=`44.8`, max=`301`; `4.60 MB` packed float32).

### 3.2 Offline CUDA Evaluation (`bwrap --unshare-net`)

Executed [evaluate_grouping.py](../experiments/phase5c4/evaluate_grouping.py) under `bwrap --dev-bind / / --unshare-net` using the CUDA `Qwen/Qwen3-VL-Embedding-2B@9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` worker (`batch_size=4`), reusing all `44` Policy `C` visual vectors and `24` query vectors:
- **Execution resources:** Total wall `55.31 s` (`init = 10.88 s`, `G1` embed `21.44 s`, `G2` embed `20.04 s`), worker peak RSS `5.20 GiB`, `0` grouping errors.
- **Runtime configuration identity qualification:** Retained `artifacts/phase5c4/grouping-001/grouping_results.json` records only `{'device': 'cuda', 'init_seconds': 10.882688851000012, 'quantization': 'bnb-nf4-double', 'recipe_id': 'qwen3-vl-embedding-2b-nf4-fp32norm-v1'}` and does not persist the resolved `EmbeddingConfiguration.identity` or `asset_sha256` / `packages` digest. Because an exact resolved configuration identity match against the reused Policy `C` query and visual vectors cannot be established from retained artifacts, **the comparison is marked unverified in that respect**.
- **Baseline `C+R3` exposed context:** `5.0` units / `1,782.1` text chars at `@5`; `10.0` units / `3,618.0` text chars at `@10`.

| Grouping + Ranking | Fixed@5 MicroR | Fixed Comp@5 / @10 | Fixed TB@5 / FG@5 / CP@10 | Exposed Units@5 / Chars@5 | Approx. Diag. `OrigEq@5` | Approx. Diag. `CharEq@5` |
|---|---:|---:|---|---|---:|---:|
| **Baseline `C+R3` (ungrouped)** | `19/32` (`0.5938`) | `15/21` / `15/21` | `1.00` / `0.80` / `0.00` | `5.0` / `1,782.1` | `19/32` | `19/32` |
| **`G1_conservative` + `A_C_R1`** | `19/32` (`0.5938`) | `14/21` / `15/21` | `1.00` / `0.60` / `0.00` | `12.71` / `3,179.4` | `13/32` | `14/32` |
| **`G1_conservative` + `B_C_R3`** | `20/32` (`0.6250`) | `15/21` / `16/21` | `1.00` / `0.80` / `0.00` | `12.24` / `3,041.2` | `16/32` | `17/32` |
| **`G1_conservative` + `E_SCOPED_R3_SURFACE`** | **`21/32` (`0.6562`)** | **`16/21` / `17/21`** | **`1.00` / `0.80` / `0.20`** | `12.38` / `3,126.3` | `16/32` | `17/32` |
| **`G1_conservative` + `E_SCOPED_R3_WORKFLOW`** | **`21/32` (`0.6562`)** | **`16/21` / `17/21`** | **`1.00` / `0.80` / `0.20`** | `11.43` / `3,134.1` | `16/32` | `17/32` |
| **`G2_compact` + `E_SCOPED_R3_SURFACE`** | `19/32` (`0.5938`) | `15/21` / `16/21` | `1.00` / `0.80` / `0.00` | `10.14` / `2,259.0` | `16/32` | `18/32` |

**Approximate budget diagnostic qualification:** Both `OrigEq@5` and `CharEq@5` are **approximate budget diagnostics, not strict matched-budget results**: (1) both budget caps permit an oversized first group (`if kept and ... > max: break`), and (2) `CharEq@5` uses the mean baseline text-character count (`1,782.1` chars) and excludes visual/table payload costs. Under these approximate diagnostics, `G1` (`16/32` / `17/32`) trails ungrouped `C+R3` (`19/32`).

### 3.3 Production Contract Analysis for One-to-Many Evidence (Deferred)

Current production contracts ([retrieval.py](../backend/src/scholarlens/core/retrieval.py) and [storage/retrieval.py](../backend/src/scholarlens/storage/retrieval.py)) enforce a strict 1-to-1 invariant between `retrieval_vectors` and a single `evidence_id`. Supporting grouped passages later would require a `representation_members` table, updating `IndexCoverage` to check the union of child IDs, and extending `ResolvedEvidenceHit` to resolve all verified canonical child records.

---

## 4. Reproducible SQLite Retrieval Profiling

Executed [profile_retrieval.py](../experiments/phase5c4/profile_retrieval.py) over the saved 5-paper Policy `C` index (`1,562` vectors, `24` queries × `3` repeats = `72` warm queries after `5` warmup queries; `numpy` is not installed in `backend/.venv`, so pure Python 3.11 stdlib `array('f')` and `map(operator.mul, ...)` were used). **Qualification:** `artifacts/phase5c4/profiling-001/profiling_results.json` persists aggregate percentiles (`p50`, `p95`, `max`, `min`, `mean`) rather than per-query raw timing samples.

### 4.1 Baseline 7-Stage Breakdown (`p50 = 2.2417 s`, `p95 = 2.3483 s`, `max = 2.3746 s`)

| Stage | `p50` (s) | Share |
|---|---:|---:|
| `canonical_collection_restoration` (`_load_collection` + Pydantic validation) | `1.0280` | `46.1%` |
| `vector_decode_and_validate` (`json.loads(vector_json)` + `_vector`) | `0.9551` | `42.8%` |
| `cosine_computation` (pure-Python `sum(a*b for a,b in zip(...))`) | `0.1297` | `5.8%` |
| `evidence_lookup_and_digest` (linear `next(...)` + `_digest`) | `0.0692` | `3.1%` |
| `sql_row_fetch` | `0.0285` | `1.3%` |
| `asset_integrity_validation` (`_verify_source_asset`) | `0.0070` | `0.3%` |
| `result_sort_and_resolution` | `0.0019` | `0.1%` |
| **Total instrumented** | **`2.2307`** | **100%** |

### 4.2 Isolated Optimization Measurements (`top_k = 5`, `72` warm queries)

| Mode | `p50` (s) | `p95` (s) | `max` (s) | Top-5 Parity | Max `|Δscore|` |
|---|---:|---:|---:|---|---|
| **Production `SQLiteEvidenceRetriever.query`** | `2.2417` | `2.3483` | `2.3746` | baseline | `0.00e+00` |
| **Dict lookup only (full validation)** | `2.1952` | `2.2143` | `2.2609` | `True` | `0.00e+00` |
| **Packed Float32 + Dict lookup (isolated optimization; partial validation)** | **`1.2310`** | **`1.2713`** | **`1.3116`** | `True` | `0.00e+00` |
| **Computational lower-bound (NO validation/restoration; NOT production latency)** | `0.0731` | `0.0738` | `0.0912` | `True` | `0.00e+00` |

**Qualification on `1.2310 s`:** The `packed_f32_dict_lookup_full_validation` prototype restores canonical collections (`latest_completed_on`), **but** preloads vector rows outside query timing and does **not** compare the computed evidence digest (`_digest`) against the stored `source_content_sha256` or enforce all production snapshot, modality, and ownership checks (`index_id` compatibility, competing-index checks, `item.modality`, `item.ownership.paper_id`). Accordingly, `1.2310 s` is an **isolated optimization measurement**, **not** fully validated production latency. Any projected sub-second latency from persistent validation caching remains an **unverified performance projection** (deferred from the MVP).

---

## 5. Recommendations

1. **Integrate explicit paper-scoped and deterministic modality-aware ranking (`E_SCOPED_R3`):** Gate multi-paper allocation strictly on `len(selected_papers) >= 2` (or explicit workflow scope) combined with the deterministic `+0.05` modality boost for surface table/figure cues.
2. **Integrate portable packed Float32 storage and dictionary lookup while preserving all production validation:** Replace `vector_json` parsing with packed IEEE-754 float32 (`array('f')` / BLOB) and replace linear evidence scans with `dict[evidence_id, CanonicalEvidence]` lookup inside `SQLiteEvidenceRetriever`, keeping all canonical restoration, digest, snapshot, modality, and ownership checks intact.
3. **Defer passage grouping, one-to-many provenance changes, and persistent validation caching** from the MVP.
4. **Evaluate per-paper evidence retrieval and query decomposition in Phase 6** to address multi-paper multimodal comparisons (`CP01..CP05`, currently `0/5` complete under ungrouped Policy `C`).

---

## 6. Verification

- **Focused offline suite:** `UV_OFFLINE=1 uv run --locked --no-sync --project backend pytest -q experiments/phase5c4/test_phase5c4.py experiments/phase5c3/test_eval.py backend/tests/test_retrieval_evaluation.py backend/tests/test_storage.py backend/tests/test_local_retrieval.py backend/tests/test_local_embedding.py` — **107 passed**.
- **`git diff --check`:** passed (exit code `0`).
