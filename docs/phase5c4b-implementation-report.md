# Phase 5C.4B: Production Retrieval Optimization Implementation Report

**Status:** Complete (schema v4, portable Float32 vector codec, dictionary-based evidence lookup, and explicit `raw_cosine` / `query_aware` / `paper_scoped` ranking integrated into production backend)

---

## 1. Changed Files

- **Binary vector codec:** [vector_codec.py](../backend/src/scholarlens/storage/vector_codec.py) (`VECTOR_FORMAT_FLOAT32_LE = "f32le-v1"`, `encode_vector_f32le`, `decode_vector_f32le`, `validate_query_vector`).
- **Schema v4 migration:** [database.py](../backend/src/scholarlens/storage/database.py) (`SCHEMA_VERSION = 4`, atomic `_migrate_v3_to_v4`).
- **Ranking policy contracts:** [core/retrieval.py](../backend/src/scholarlens/core/retrieval.py) (`RankingPolicy`, `MODALITY_CUE_BOOST = 0.05`, `PAPER_SCOPED_ROUNDS = 2`, `detect_query_modalities`).
- **Production retriever:** [storage/retrieval.py](../backend/src/scholarlens/storage/retrieval.py) (`SQLiteEvidenceRetriever.index` and `SQLiteEvidenceRetriever.query` using `f32le-v1` BLOBs, `O(1)` evidence dictionary lookup, and `_rank_candidates`).
- **Embedding service:** [service.py](../backend/src/scholarlens/embedding/service.py) (`LocalEmbeddingService.query` accepting `ranking_policy`).
- **Regression tests:** [test_vector_codec.py](../backend/tests/test_vector_codec.py), [test_phase5c4b_retrieval.py](../backend/tests/test_phase5c4b_retrieval.py), plus updated schema-version assertions in [test_storage.py](../backend/tests/test_storage.py) and [test_local_retrieval.py](../backend/tests/test_local_retrieval.py).
- **Production benchmark script:** [benchmark_production.py](../experiments/phase5c4b/benchmark_production.py) (artifacts persisted to ignored `artifacts/phase5c4b/benchmark_results.json`).
- **Documentation:** [phase5c4b-implementation-report.md](phase5c4b-implementation-report.md), [architecture.md](architecture.md), [decisions.md](decisions.md), [phase3-handoff.md](phase3-handoff.md).

---

## 2. Migration Design & Preserved Invariants

- **Atomic v3-to-v4 migration (`_migrate_v3_to_v4`):** Runs inside a single `BEGIN IMMEDIATE ... COMMIT` transaction with `PRAGMA foreign_keys = ON`.
- **Foreign-key-safe table swap:** Creates `retrieval_vectors_v4` (`vector_format TEXT NOT NULL CHECK(vector_format IN ('f32le-v1'))`, `vector_blob BLOB NOT NULL`), validates and converts every `vector_json` row using `encode_vector_f32le`, verifies zero orphan rows against `retrieval_indexes`, copies `retrieval_representations` into `retrieval_representations_v4` referencing `retrieval_vectors_v4` (`ON DELETE CASCADE`), drops the old tables, renames both `_v4` tables back, recreates `retrieval_vectors_scope`, runs `PRAGMA foreign_key_check`, and sets `PRAGMA user_version = 4`.
- **Preserved invariants:** `EmbeddingConfiguration.identity` is unchanged; `retrieval_indexes`, `retrieval_exclusions`, `retrieval_representations`, `runtime_manifest_json`, legacy vs. runtime-bound distinctions, canonical evidence, snapshots, and assets are preserved untouched. Any malformed `vector_json`, dimension mismatch, non-finite value, zero-norm vector, or Float32 overflow rolls back the transaction and leaves the original v3 database intact. No automatic `VACUUM` is executed.

---

## 3. Paired Production Benchmark (`v3` vs `v4`)

Executed [benchmark_production.py](../experiments/phase5c4b/benchmark_production.py) on an isolated copy of `artifacts/phase5c3/run-001/workspace` (`4,660` total vectors across policies C/T/V; `1,562` Policy C vectors queried across `24` queries × `2` repeats = `48` warm queries after `5` warmup queries; full production validation path with no preloaded rows or skipped checks):

- **Migration (`v3 -> v4`):** `3.675 s`; logical vector payload reduced by **82.06%** (`212,829,043 B` -> `38,174,720 B`, `5.58x` smaller); physical DB size `247,865,344 B` -> `266,072,064 B` (freelist pages retained without automatic `VACUUM`).

| Mode | `p50` (s) | `p95` (s) | `max` (s) | Micro Recall@5 | Complete@5 / @10 | Table@5 / Figure@5 | Cross-Paper@5 / @10 |
|---|---:|---:|---:|---:|---:|---|---|
| **Production `v3` baseline (`raw_cosine`)** | `2.1055` | `2.1258` | `2.1391` | `18/32` (`0.5625`) | `14/21` / `15/21` | `1.00` / `0.60` | `0.00` / `0.00` |
| **Migrated `v4` (`raw_cosine`)** | **`1.3534`** | `1.3702` | `1.3797` | `18/32` (`0.5625`) | `14/21` / `15/21` | `1.00` / `0.60` | `0.00` / `0.00` |
| **Migrated `v4` (`query_aware`)** | **`1.3673`** | `1.3995` | `1.4057` | `19/32` (`0.5938`) | `15/21` / `15/21` | `1.00` / `0.80` | `0.00` / `0.00` |
| **Migrated `v4` (`paper_scoped`, benchmark `scope_papers`)** | **`0.4735`** | `1.3757` | `1.4028` | `20/32` (`0.6250`) | `15/21` / `15/21` | `1.00` / `0.80` | `0.00` / `0.00` |

- **Numerical parity (`v4_raw_cosine` vs `v3_baseline`):** `exact_top5_id_parity = True`, `0` rank mismatches, `max_abs_score_diff = 0.0`.
- **Remaining limitations:** `paper_scoped` uses benchmark-supplied `scope_papers` in the replay; cross-paper `Complete@5 / @10` remains `0/5` under ungrouped Policy `C`, requiring per-paper retrieval / query decomposition in Phase 6. Passage grouping, one-to-many provenance, and persistent validation caching remain deferred.

---

## 4. Verification

- **Focused offline suite:** `UV_OFFLINE=1 uv run --locked --no-sync --project backend pytest -q backend/tests/test_vector_codec.py backend/tests/test_phase5c4b_retrieval.py experiments/phase5c4/test_phase5c4.py experiments/phase5c3/test_eval.py backend/tests/test_retrieval_evaluation.py backend/tests/test_storage.py backend/tests/test_local_retrieval.py backend/tests/test_local_embedding.py` — **121 passed**.
- **Full locked backend suite:** `UV_OFFLINE=1 uv run --locked --no-sync --project backend pytest -q backend/tests` — **691 passed, 1 warning, 175 subtests passed**.
- **`git diff --check`:** passed (exit code `0`).
