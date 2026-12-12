# Phase 5C.4B: Production Retrieval Optimization Implementation Report

**Status:** Complete (PR #14 correctness closeout applied; schema v4, portable Float32 vector codec, dictionary-based evidence lookup, and explicit `raw_cosine` / `query_aware` / `paper_scoped` ranking integrated into production backend)

---

## 1. Changed Files

- **Binary vector codec:** [vector_codec.py](../backend/src/scholarlens/storage/vector_codec.py) (`VECTOR_FORMAT_FLOAT32_LE = "f32le-v1"`, `UNIT_NORM_TOLERANCE = 1e-5`, `encode_vector_f32le`, `decode_vector_f32le`, `validate_query_vector`).
- **Schema v4 migration:** [database.py](../backend/src/scholarlens/storage/database.py) (`SCHEMA_VERSION = 4`, `_validate_schema_structure`, atomic `_migrate_v3_to_v4`).
- **Ranking policy contracts:** [core/retrieval.py](../backend/src/scholarlens/core/retrieval.py) (`RankingPolicy`, `MODALITY_CUE_BOOST = 0.05`, `PAPER_SCOPED_ROUNDS = 2`, `detect_query_modalities`).
- **Production retriever:** [storage/retrieval.py](../backend/src/scholarlens/storage/retrieval.py) (`SQLiteEvidenceRetriever.index` and `SQLiteEvidenceRetriever.query` using `f32le-v1` BLOBs, `O(1)` evidence dictionary lookup, `_rank_candidates`, and explicit `paper_ids` enforcement for `PAPER_SCOPED`).
- **Embedding service:** [service.py](../backend/src/scholarlens/embedding/service.py) (`LocalEmbeddingService.query` enforcing explicit `paper_ids` for `PAPER_SCOPED` before `embed_query`).
- **Regression tests:** [test_vector_codec.py](../backend/tests/test_vector_codec.py), [test_phase5c4b_retrieval.py](../backend/tests/test_phase5c4b_retrieval.py), plus updated schema-version assertions in [test_storage.py](../backend/tests/test_storage.py) and [test_local_retrieval.py](../backend/tests/test_local_retrieval.py).
- **Production benchmark script:** [benchmark_production.py](../experiments/phase5c4b/benchmark_production.py) (artifacts in ignored `artifacts/phase5c4b/benchmark_results.json`).
- **Documentation:** [phase5c4b-implementation-report.md](phase5c4b-implementation-report.md), [architecture.md](architecture.md), [decisions.md](decisions.md), [phase3-handoff.md](phase3-handoff.md).

---

## 2. Numerical Validation, Codec & Migration Design

- **Portable Float32 codec (`f32le-v1`):** Encodes vectors as deterministic little-endian IEEE-754 Float32 (`dimension * 4` bytes). Both pre-encode and post-Float32 decode validation enforce `UNIT_NORM_TOLERANCE = 1e-5` (empirically verified across all `4,660` Phase 5C.3 Policy C/T/V vectors where `max |norm32 - 1.0| = 8.44e-08`).
- **Float32 rounding semantics:** Query vectors are deliberately converted to Float32 (`validate_query_vector(..., as_float32=True)`) for parity with stored `f32le-v1` vectors, and idempotent `index()` retries compare exact `vector_blob` bytes produced by `encode_vector_f32le`.
- **Atomic v3-to-v4 migration (`_migrate_v3_to_v4`):** Runs inside a single `BEGIN IMMEDIATE ... COMMIT` transaction with `PRAGMA foreign_keys = ON`. Validates all required tables, `retrieval_indexes_active_ready`, `retrieval_vectors_scope`, `runtime_manifest_json`, and `PRAGMA foreign_key_check` **both before migration and after table replacement prior to `PRAGMA user_version = 4` and `COMMIT`**.
- **Legacy & normalization invariants:** Because `v3 -> v4` migration cannot infer `normalized` from the opaque `config_id` alone, migration validates dimension, finiteness, nonzero norm, and Float32 representability (`normalized=False`), while `SQLiteEvidenceRetriever.query()` enforces configuration-specific `config.normalized` (`1e-5`) on retrieval. Legacy indexes keep `runtime_manifest_json = NULL` with no fabricated provenance. No automatic `VACUUM` is executed.

---

## 3. Ranking Policy & Scope Enforcement

- **`RankingPolicy.PAPER_SCOPED`:** Requires non-empty, valid explicit `paper_ids` on both `SQLiteEvidenceRetriever.query()` and `LocalEmbeddingService.query()` (checked before `embed_query()` so missing/invalid scope makes zero embedder calls).
- **`RankingPolicy.RAW_COSINE` & `RankingPolicy.QUERY_AWARE`:** Preserve workspace-wide retrieval when `paper_ids=None`.

---

## 4. Paired Production Benchmark (`v3` vs `v4`) & Qualifications

Executed [benchmark_production.py](../experiments/phase5c4b/benchmark_production.py) on an isolated copy of `artifacts/phase5c3/run-001/workspace` (`4,660` total vectors across C/T/V; `1,562` Policy C vectors queried across `24` queries × `2` repeats = `48` warm queries after `5` warmup queries):

- **Migration (`v3 -> v4`):** `3.675 s`; logical vector payload reduced by **82.06%** (`212,829,043 B` -> `38,174,720 B`, `5.58x` smaller); physical DB size `247,865,344 B` -> `266,072,064 B` (freelist pages retained without automatic `VACUUM`).

| Mode | `p50` (s) | `p95` (s) | `max` (s) | Micro Recall@5 | Complete@5 / @10 | Table@5 / Figure@5 | Cross-Paper@5 / @10 |
|---|---:|---:|---:|---:|---:|---|---|
| **Reconstructed `v3` baseline (`raw_cosine`)** | `2.1055` | `2.1258` | `2.1391` | `18/32` (`0.5625`) | `14/21` / `15/21` | `1.00` / `0.60` | `0.00` / `0.00` |
| **Migrated `v4` (`raw_cosine`)** | **`1.3534`** | `1.3702` | `1.3797` | `18/32` (`0.5625`) | `14/21` / `15/21` | `1.00` / `0.60` | `0.00` / `0.00` |
| **Migrated `v4` (`query_aware`)** | **`1.3673`** | `1.3995` | `1.4057` | `19/32` (`0.5938`) | `15/21` / `15/21` | `1.00` / `0.80` | `0.00` / `0.00` |
| **Migrated `v4` (`paper_scoped`, benchmark `scope_papers`)** | **`0.4735`** | `1.3757` | `1.4028` | `20/32` (`0.6250`) | `15/21` / `15/21` | `1.00` / `0.80` | `0.00` / `0.00` |

- **Benchmark qualifications:**
  1. `v3_baseline` (`_v3_query`) reconstructed the pre-5C.4B query algorithm against the copied v3 database rather than invoking the exact old production `SQLiteEvidenceRetriever`, omitting competing-index and `require_runtime_bound` filtering checks.
  2. `benchmark_production.py` did not re-verify `future_run_lock.json` / historical artifact SHA-256 hashes immediately before execution (relying on the Phase 5C.4A preflight check).
  3. Unanswerable questions (`UN01..UN03`, empty `scope_papers`) in the benchmark script now explicitly fall back to `RankingPolicy.QUERY_AWARE` rather than passing `paper_ids=None` to `PAPER_SCOPED`.
  4. Historical Phase 5C.3/5C.4A scripts requiring `retrieval_vectors.vector_json` or the removed `_vector` helper ([profile_retrieval.py](../experiments/phase5c4/profile_retrieval.py), [evaluate_grouping.py](../experiments/phase5c4/evaluate_grouping.py)) must run against their matching historical code and v3 schema, not the migrated v4 production runtime.
- **Numerical parity (`v4_raw_cosine` vs `v3_baseline`):** `exact_top5_id_parity = True`, `0` rank mismatches, `max_abs_score_diff = 0.0`.
- **Remaining limitations:** Cross-paper `Complete@5 / @10` remains `0/5` under ungrouped Policy `C`, requiring per-paper retrieval / query decomposition in Phase 6. Passage grouping, one-to-many provenance, and persistent validation caching remain deferred.

---

## 5. Verification

- **Focused offline suite:** `UV_OFFLINE=1 uv run --locked --no-sync --project backend pytest -q backend/tests/test_vector_codec.py backend/tests/test_phase5c4b_retrieval.py experiments/phase5c4/test_phase5c4.py experiments/phase5c3/test_eval.py backend/tests/test_retrieval_evaluation.py backend/tests/test_storage.py backend/tests/test_local_retrieval.py backend/tests/test_local_embedding.py` — **123 passed**.
- **Full locked backend suite:** `UV_OFFLINE=1 uv run --locked --no-sync --project backend pytest -q backend/tests` — **693 passed, 1 warning, 175 subtests passed**.
- **`git diff --check`:** passed (exit code `0`).
