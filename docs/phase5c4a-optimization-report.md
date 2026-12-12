# Phase 5C.4A: Targeted Retrieval Optimization Report

**Status:** Experimental checkpoint complete (no production contracts or databases modified)  
**Protocol ID:** `phase5c4a-optimization-protocol-v1`  
**Development-set disclosure:** All measurements use the 5-paper Phase 5C.3 corpus (`45` pages, `1,562` canonical evidence records) and the retrospective `32`-group judgments (`experiments/phase5c3/retrospective_judgments.json`). This is development-set optimization, **not** an independent or held-out research benchmark (`independent_or_held_out = false`).

---

## 1. Preflight & Historical Integrity

- Verified Git `HEAD` (`37ec80772e9cddb2bc3f58b3e05405d7564369ca` on branch `v2`), clean working tree aside from `graphify-out/`.
- Validated Phase 5C.3 `future_run_lock.json` and `artifacts/phase5c3/run-001/workspace/state.sqlite3` via `validate_run_protocol` (`5` snapshots verified).
- Preserved `artifacts/phase5c3/run-001/`, `artifacts/phase5c3/retrospective-audit-001/`, and `experiments/phase5c3/future_run_lock.json` untouched.
- Froze all Phase 5C.4A policies, parameters, and resource bounds in [protocol.py](file:///home/mash/Projects/scholarlens-v2/experiments/phase5c4/protocol.py) and persisted `artifacts/phase5c4/protocol_lock.json` (SHA-256 `0e2f36297716dfae5fa8cefb66ca10c2e2cd028e91b6ca32d5d116ca86eed258`) prior to running experiments.

---

## 2. Scoped Ranking Replay

Replayed over saved Policy `C` full rankings (`artifacts/phase5c3/run-001/full_rankings.json`, `0` new embeddings) in [ranking_replay.py](file:///home/mash/Projects/scholarlens-v2/experiments/phase5c4/ranking_replay.py).

- **`D_SCOPED_*` / `E_SCOPED_R3_*` allocation rule:** Triggers multi-paper round-robin (`rounds = 2`, one global `top_k` budget, deduplication by `evidence_id`, deterministic tie-break `(-effective_score, paper_id, evidence_id, representation_id)`, deterministic backfill) **only** when `len(selected_papers) >= 2`. Never triggers on single-paper `"compare"` or `"versus"` cues.
- **`surface_explicit` vs `workflow_scoped`:** `surface_explicit` uses `detect_mentioned_papers(question)` without corpus filtering; `workflow_scoped` uses explicit `questions.json` `scope_papers` (reported separately as explicit workflow/oracle-assisted paper selection).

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
1. Gating paper diversification strictly on `len(selected_papers) >= 2` completely eliminates `R4`'s single-paper table regressions (`TB@5 = 1.00` vs `R4`'s `0.40`).
2. `E_SCOPED_R3` improves Micro Group Recall@5 (`20/32` vs `19/32` for `C+R3`) and MRR@10 (`0.6243`/`0.6283` vs `0.6139`) with zero table/figure regression.
3. Cross-paper `Complete@10` remains `0/5` without passage grouping or per-paper visual/table sub-queries because relevant visual/text items in the second paper still sit below `top_k` within that paper's own candidate list.

---

## 3. Source-Preserving Contextual Passage Grouping

### 3.1 Corpus Fragmentation & Grouping Prototype

Canonical `TextEvidence` inspection across the 5 papers (`1,518` text records, all `pymupdf_native`) showed `1,006` records under 50 characters (`1,161` under 100 characters), including two-column layout jumps (e.g., `resnet-cvpr2016` `x0=50 -> 309`), figure diagram labels, section headings, and page-number footers.

Implemented [grouping.py](file:///home/mash/Projects/scholarlens-v2/experiments/phase5c4/grouping.py) with two deterministic, page-local, non-overlapping policies that preserve `100%` of canonical `evidence_id`s (`0` dropped short fragments, `0` cross-paper/snapshot merges, breaking on non-text evidence, captions, relationship sources, section headings, page-number footers, and spatial column/y-jumps):

- **`G1_conservative` (primary, 150–250 words):** `1,518 -> 461` text vectors (`69.6%` text vector reduction; `505` total vectors including `44` unchanged visual vectors; `1,518/1,518` exact unique child coverage; `word_count` min=`1`, p50=`16`, mean=`50.3`, max=`301`; `4.14 MB` packed float32).
- **`G2_compact` (variant, 100–150 words):** `1,518 -> 517` text vectors (`65.9%` text vector reduction; `561` total vectors; `1,518/1,518` exact unique child coverage; `word_count` min=`1`, p50=`20`, mean=`44.8`, max=`301`; `4.60 MB` packed float32).

### 3.2 Offline CUDA Evaluation (`bwrap --unshare-net`)

Executed [evaluate_grouping.py](file:///home/mash/Projects/scholarlens-v2/experiments/phase5c4/evaluate_grouping.py) under `bwrap --dev-bind / / --unshare-net` using the pinned CUDA `Qwen/Qwen3-VL-Embedding-2B@9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` worker (`batch_size=4`, `qwen3-vl-embedding-2b-nf4-fp32norm-v1`), reusing all `44` Policy `C` visual vectors and `24` query vectors:
- **Execution resources:** Total wall `55.31 s` (`init = 10.88 s`, `G1` embed `21.44 s`, `G2` embed `20.04 s` — well under the `900 s` bound), worker peak RSS `5.20 GiB`, `0` grouping errors.
- **Baseline `C+R3` exposed context:** `5.0` units / `1,782.1` chars at `@5`; `10.0` units / `3,618.0` chars at `@10`.

| Grouping + Ranking | Fixed@5 MicroR | Fixed Comp@5 / @10 | Fixed TB@5 / FG@5 / CP@10 | Exposed Units@5 / Chars@5 | OrigEq@5 MicroR (`<=5` units) | CharEq@5 MicroR (`<=1782` ch) |
|---|---:|---:|---|---|---:|---:|
| **Baseline `C+R3` (ungrouped)** | `19/32` (`0.5938`) | `15/21` / `15/21` | `1.00` / `0.80` / `0.00` | `5.0` / `1,782.1` | `19/32` | `19/32` |
| **`G1_conservative` + `A_C_R1`** | `19/32` (`0.5938`) | `14/21` / `15/21` | `1.00` / `0.60` / `0.00` | `12.71` / `3,179.4` | `13/32` | `14/32` |
| **`G1_conservative` + `B_C_R3`** | `20/32` (`0.6250`) | `15/21` / `16/21` | `1.00` / `0.80` / `0.00` | `12.24` / `3,041.2` | `16/32` | `17/32` |
| **`G1_conservative` + `E_SCOPED_R3_SURFACE`** | **`21/32` (`0.6562`)** | **`16/21` / `17/21`** | **`1.00` / `0.80` / `0.20`** | `12.38` / `3,126.3` | `16/32` | `17/32` |
| **`G1_conservative` + `E_SCOPED_R3_WORKFLOW`** | **`21/32` (`0.6562`)** | **`16/21` / `17/21`** | **`1.00` / `0.80` / `0.20`** | `11.43` / `3,134.1` | `16/32` | `17/32` |
| **`G2_compact` + `E_SCOPED_R3_SURFACE`** | `19/32` (`0.5938`) | `15/21` / `16/21` | `1.00` / `0.80` / `0.00` | `10.14` / `2,259.0` | `16/32` | `18/32` |

**Fair budget interpretation:** At a fixed `top_k=5/10` unit budget, `G1_conservative + E_SCOPED_R3` improves Micro Recall@5 (`21/32` vs `19/32`), Complete@5 (`16/21` vs `15/21`), Complete@10 (`17/21` vs `15/21`), and Cross-Paper@10 (`1/5` vs `0/5`) with zero table/figure regression and `69.6%` fewer text vectors. However, each `G1` unit exposes `~12.3` child units / `~3,126` chars at `@5` (`~1.75x` baseline chars). When strictly capped to baseline's character or original-unit budget (`CharEq@5` = `17/32`, `OrigEq@5` = `16/32`), `G1` trails ungrouped `C+R3` (`19/32`) because multi-child groups consume multiple unit slots at once and dilute narrow fact matching.

### 3.3 Production Contract Analysis for One-to-Many Evidence

Current production contracts (`backend/src/scholarlens/core/retrieval.py` and `backend/src/scholarlens/storage/retrieval.py`) enforce a strict 1-to-1 invariant between `retrieval_vectors` and a single `evidence_id`:
1. `ExpectedRepresentation(evidence_id, representation_id)` and `RepresentationProvenance(evidence_id, representation_id, ...)` accept only one `evidence_id`.
2. `SQLiteEvidenceRetriever.index()` verifies `covered_ids == set(evidence)` and stores one `evidence_id` and one `source_content_sha256` per vector row.
3. `SQLiteEvidenceRetriever.query()` resolves each vector row to one `CanonicalEvidence` via `ResolvedEvidenceHit(EvidenceRetrievalHit(evidence_id, rank, cosine_similarity), evidence)`.

To support grouped passages in Phase 5C.4B without weakening ownership, coverage, or citation guarantees:
- Introduce a `representation_members(workspace_id, index_id, representation_id, ordinal, evidence_id, source_content_sha256)` table (or `child_evidence_ids` + `child_content_sha256s` on `RepresentationProvenance` / `ExpectedRepresentation`).
- Keep `IndexCoverage` checking that the union of `child_evidence_ids` across `expected` plus `excluded` equals `set(snapshot.evidence)`.
- Extend `ResolvedEvidenceHit` (or add `child_evidence: tuple[CanonicalEvidence, ...]`) so citations always resolve to verified canonical child records, never a single substitute `evidence_id`.

---

## 4. Reproducible SQLite Retrieval Profiling

Executed [profile_retrieval.py](file:///home/mash/Projects/scholarlens-v2/experiments/phase5c4/profile_retrieval.py) over the saved 5-paper Policy `C` index (`1,562` vectors, `24` queries × `3` repeats = `72` warm queries after `5` warmup queries; `numpy` is not installed in `backend/.venv`, so pure Python 3.11 stdlib `array('f')` and `map(operator.mul, ...)` were used).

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
| **Packed Float32 + Dict lookup (full validation)** | **`1.2310`** | **`1.2713`** | **`1.3116`** | `True` | `0.00e+00` |
| **Computational lower-bound (NO validation/restoration; NOT production latency)** | `0.0731` | `0.0738` | `0.0912` | `True` | `0.00e+00` |

**Cache invalidation design for sub-second production retrieval:** Packed Float32 BLOBs + `O(1)` dict lookup alone cut latency by `45%` (`2.24 s -> 1.23 s`) with zero validation shortcuts. Reaching `< 1.0 s` (`~0.10 s` target) requires caching restored `CompletedExtraction` collections and decoded `array('f')` buffers in-process, keyed by `(workspace_id, document_id, snapshot_id, config_id, index_id)` and validated on each query against: (1) current `latest_completed_on` `snapshot_id` in SQLite, (2) `retrieval_indexes.state == 'ready'` and `index_id`, and (3) source PDF `(st_mtime_ns, st_size)` fast-check with full SHA-256 re-hash on stat change (since filesystem content is not guaranteed immutable).

---

## 5. Recommendations for Phase 5C.4B

1. **Ranking policy:** Adopt **`E_SCOPED_R3`** (deterministic `+0.05` modality boost for surface table/figure cues + strictly paper-scoped round-robin allocation gated on `len(selected_papers) >= 2`). It improves Micro Recall@5 (`20/32` vs `19/32`), preserves `1.00` Table@5 and `0.80` Figure@5, and eliminates `R4`'s single-paper regressions.
2. **Performance optimization:** Adopt **packed IEEE-754 float32 BLOB storage** (`vector_f32_blob` with `array('f')` + `map(operator.mul, ...)`) + **`O(1)` dict evidence lookup** + **stat-checked bounded snapshot/vector cache** in `SQLiteEvidenceRetriever`. Expected warm query latency drops from `2.24 s` to `~0.10 s` while preserving full provenance and filesystem-change invalidation.
3. **Passage grouping (`G1_conservative`):** **Conditional / optional integration** behind a one-to-many `RepresentationProvenance` / `representation_members` contract. It reduces text vector count by `69.6%` (`1,518 -> 461`) and raises fixed-`top_k` Micro Recall@5 to `21/32` (`Comp@10 = 17/21`, `CP@10 = 0.20`), but does not improve recall under a strict character-matched budget (`17/32` vs `19/32`). Prioritize `E_SCOPED_R3` and packed-float32 + validated-cache latency fixes first, then add `G1_conservative` only if larger context-per-slot (`~3.1 KB` at `@5`) is acceptable for Phase 6 generation.

---

## 6. Verification

- **Phase 5C.4A deterministic tests:** `UV_OFFLINE=1 uv run --locked --no-sync --project backend pytest -q experiments/phase5c4/test_phase5c4.py` — `6 passed`.
- **Focused offline suite** (`experiments/phase5c4/test_phase5c4.py`, `experiments/phase5c3/test_eval.py`, `backend/tests/test_retrieval_evaluation.py`, `backend/tests/test_storage.py`, `backend/tests/test_local_retrieval.py`, `backend/tests/test_local_embedding.py`) and **full backend regression suite** (`backend/tests`) executed after final edits (see final run output).
