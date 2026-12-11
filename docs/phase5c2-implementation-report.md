# Phase 5C.2 local multimodal embedding integration report

## 1. Runtime architecture and dependency isolation

Phase 5C.2 adds `scholarlens.embedding` (`planning.py`, `qwen.py`, `qwen_worker.py`, `service.py`, `errors.py`) and extends `core.retrieval` and SQLite schema v3 (`database.py`, `repository.py`, `retrieval.py`) while keeping `scholarlens.app`, `scholarlens.core`, and the Phase 5B CPU-only `ingestion` environment free of ML runtime imports (`torch`, `transformers`, `bitsandbytes`, `qwen_vl_utils`, `PIL`).

- **Isolated worker execution:** `QwenEmbeddingAdapter` launches `backend/src/scholarlens/embedding/qwen_worker.py` via `subprocess.Popen` (`shell=False`, fixed CLI flags, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, and `CUDA_VISIBLE_DEVICES=""` for CPU) using a caller-supplied `python_executable` and `model_dir` (no user paths hardcoded in production modules).
- **Standalone worker:** `qwen_worker.py` imports only Python stdlib and the ML environment packages (`torch`, `torchvision`, `transformers`, `accelerate`, `bitsandbytes`, `qwen_vl_utils`, `numpy`, `pillow`). It duplicates original `stdout` for structured JSON-lines IPC and redirects library `stdout` to `stderr`.
- **Lazy initialization and lifecycle:** Instantiating `QwenEmbeddingAdapter` or `LocalEmbeddingService` does not spawn a worker or load weights. The worker initializes on the first `embed_inputs` or `embed_query` (or `ensure_ready`) call, enforces startup/request timeouts including blocked stdin transmission (looping with `memoryview` so large valid requests never silently short-write), bounded stderr chunk draining (at most 200 lines, 4,096 bytes / 1,000 chars per line even on unterminated output), request/response size and stdout queue limits, and optional Linux `/proc/<pid>/status` RSS limits. Shutdown is bounded and POSIX process groups (`os.killpg`) are cleaned up.
- **Preserved legacy contracts:** `Embedder`, `Retriever`, and `RetrievalResult` remain untouched.

## 2. Official recipe comparison and verified differences

Compared [the pinned Hugging Face reference (`scripts/qwen3_vl_embedding.py` at `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`)](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda) against `experiments/phase4c/run.py` and the local cached snapshot (`model.safetensors` SHA-256 `c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1`):

- **Checkpoint keys and wrapper:** `model.safetensors` contains 625 tensors all under `model.*` with no `lm_head`. Defining `Qwen3VLForEmbedding(Qwen3VLPreTrainedModel)` wrapping `self.model = Qwen3VLModel(config)` (`config_class = Qwen3VLConfig`, `local_files_only=True`, `trust_remote_code=False`) loaded with `missing_keys = set()` and `unexpected_keys = set()`, identical to `Qwen3VLModel.from_pretrained(...)`. In bounded CUDA NF4 comparison (`text` and `image+text`), `Qwen3VLForEmbedding` and `Qwen3VLModel` with Float32 L2 normalization matched bit-for-bit (`cosine = 1.00000000`, `max_abs = 0.00e+00`).
- **Chat template and terminal token:** Both use system instruction (trailing Unicode punctuation enforced per official `format_model_input`) + user content (`image` before `text`), `add_generation_prompt=True`, `padding_side="right"`, `image_patch_size=16`, `do_resize=False`, and last attended token pooling (`attention_mask` last `1`). The tokenizer post-processor appends `<|endoftext|>` (`151643`) with `attention_mask=1` as the final attended position.
- **Verified intentional differences (distinct recipe identity `qwen3-vl-embedding-2b-nf4-fp32norm-v1`):**
  1. **Quantization & precision:** Local runtime uses bitsandbytes NF4 double quantization (`bfloat16` compute on CUDA, `float32` compute on CPU, 300/300 `Linear4bit`, 0 ordinary `Linear`) rather than unquantized upstream weights.
  2. **Float32 normalization:** Official `F.normalize(embeddings)` in `bfloat16` yielded `max_abs = 7.23e-04` and norm drift exceeding `1e-5` (failing strict unit-norm validation). The worker normalizes in `float32` (`F.normalize(pooled.float(), p=2, dim=-1)`), matching `experiments/phase4c/run.py`.
  3. **Pixel bounds:** Official script defaults to `max_pixels = 1,843,200` (`preprocessor_config.json`: `1,310,720`); the local adapter uses `524,288` (CUDA) and `262,144` (CPU), explicitly encoded in `EmbeddingConfiguration.preprocessing`.
  4. **No silent truncation or `'NULL'` fallback:** Unlike the upstream script (`truncation=True` and `'NULL'` replacement on vision failure), the worker sets `truncation=False`, rejects inputs exceeding `max_text_chars` (`32768`) or `8192` tokens, and raises explicit errors on invalid/corrupt images.
  5. **No `trust_remote_code=True`:** Always passes `local_files_only=True, trust_remote_code=False`.

## 3. Actual runtime configuration

Validated environment (reused read-only via V1 `.venv` Python 3.11.16, never added as a V2 dependency):
- `torch`: `2.14.0` (`2.14.0+cu130`)
- `torchvision`: `0.29.2`
- `transformers`: `5.17.0`
- `accelerate`: `1.16.0`
- `bitsandbytes`: `0.50.2`
- `qwen-vl-utils`: `0.0.14`
- `numpy`: `2.4.6`
- `pillow`: `12.3.0`

Previously reported identities produced from **recorded requested settings only**, before the PR #11 correction; they are not independently verified runtime identities:
- **CUDA:** `9e280c8fc5c06ad35795cccd67d2ab6811a0b3088898e90a6c52bce1468f9474` (`device="cuda"`, `compute_dtype="bfloat16"`, `max_pixels=524288`, `device_placement=["cuda:0"]`)
- **CPU:** `ab2bac3d142b892977c18ba9e3f96554d0b2c68b87585ed0ed6294779d834c6e` (`device="cpu"`, `compute_dtype="float32"`, `max_pixels=262144`, `device_placement=["cpu"]`)

## 4. Evidence representation, exclusion policy and provenance binding

`plan_document_representations` builds a complete `IndexCoverage` before inference:
- **Text:** Embeds `original_text` for `complete` or usable `partial` records (`text_original`); excludes blank text (`empty_text`) and failed records (`failed_extraction`).
- **Table:** Preserves `extraction.status`, `structure_state`, `unverified_parser_cells` marker, sorted cell coordinates `[r{row},c{col},rs={row_span},cs={column_span},header={0|1}] {text}`, accepted captions, and verified crop (`table_cells_and_crop`, `table_cells_only`, `table_crop_and_caption`, or `table_crop_only`); excludes tables with neither usable cells nor crop (`unusable_table_no_cells_or_crop`) and failed records (`failed_extraction`).
- **Figure:** Embeds verified crop plus accepted captions when present (`figure_crop_and_caption`) or verified crop alone (`figure_crop_only`); excludes figures with `crop is None` (`missing_visual_crop`) and failed records (`failed_extraction`). Never fabricates figure text.
- **Canonical captions & crops:** Uses only `CaptionRelationship` entries with `validation="accepted"` and `application_confirmed=True` (rejecting/ignoring `unresolved` and `rejected` links). Resolves crops through `LocalRepository.resolve_snapshot_asset` (enforcing ownership, snapshot binding, path safety, and SHA-256) so missing/tampered registered crops fail closed with `AssetIntegrityError`.
- **Provenance binding:** Every `representation_id` encodes `<kind>:<input_sha256[:16]>`, hashing policy version, evidence ID, modality, extraction status, exact serialized text, crop asset ID/digest, and accepted caption IDs/digests. SQLite schema v3 persists `retrieval_representations` and `retrieval_indexes.runtime_manifest_json`. `LocalEmbeddingService` executes inference outside SQLite transactions and relies on `SQLiteEvidenceRetriever.index`'s `BEGIN IMMEDIATE` snapshot check to reject stale publication if extraction advances mid-inference.

## 5. Bounded real-model smoke-test results and resource measurements

Executed `backend/scripts/smoke_phase5c2_local_embedding.py` against temporary SQLite/asset stores using 5 clearly distinguishable synthetic evidence items (2 text passages, 1 table with cells + PNG crop, 1 figure with PNG crop + 1 accepted caption) and repository reopen before querying:

| Metric / Query | CUDA (`RTX 4050 Laptop GPU`, `batch_size=2`) | CPU (`4 threads`, `batch_size=1`) |
|---|---:|---:|
| Model init + safetensors SHA-256 verify | `9.328 s` | `21.525 s` |
| Index 5 multimodal items | `1.154 s` | `17.445 s` |
| Peak sampled worker RSS | `5,239,234,560 B` (`4.88 GiB`) | `6,209,486,848 B` (`5.78 GiB`, limit `10 GiB`) |
| GPU memory before / after exit | `1008 MiB` / `1008 MiB` | N/A (`CUDA_VISIBLE_DEVICES=""`) |
| `text_ocean` (unfiltered, top-5) | Rank `1`, `0.774608` (next `0.393087`), `0.0464 s` | Rank `1`, `0.775308` (next `0.389440`), `1.1690 s` |
| `table_catalyst` (`modalities=("table",)`) | Rank `1`, `0.745455`, `0.0434 s` | Rank `1`, `0.732065`, `1.2381 s` |
| `figure_solar` (`modalities=("figure",)`) | Rank `1`, `0.820303`, `0.0434 s` | Rank `1`, `0.801070`, `1.2013 s` |

*Scope note:* These earlier smoke runs validate real-model initialization, device/quantization placement, multimodal embedding, SQLite schema v3 persistence, repository reopen, and query resolution on a small synthetic fixture. They are **not** a retrieval-quality benchmark. Their identities must not be reused as verified runtime identities.

### PR #11 corrected bounded smoke runs (11 December 2026)

Ran the existing smoke script once per device, offline, against the same authorized cached Qwen revision and a fresh temporary synthetic SQLite/asset fixture, with a 240-second outer timeout per run. The script and earlier results above were retained. The initialized worker reported the actual package versions listed in section 3 and SHA-256 fingerprints of `config.json`, `preprocessor_config.json`, `tokenizer_config.json`, `tokenizer.json`, `chat_template.jinja`, and `model.safetensors`; the corrected identities bind those values plus the recipe and recorded settings.

| Metric / Query | Corrected CUDA (`batch_size=2`) | Corrected CPU (`4 threads`, `batch_size=1`) |
|---|---:|---:|
| Verified configuration identity | `385c198b9820943d87fd3de3b289e0451cca44a60b1f9021b5b3ffc1034a4713` | `3e7184407db55ea120ac713f341bdaac1fca64f7bf16a68846f1dd34cc30529c` |
| Model init + asset verification | `12.161 s` | `20.303 s` |
| Index 5 multimodal items | `1.981 s` | `17.353 s` |
| Peak sampled worker RSS | `5,142,769,664 B` | `5,892,665,344 B` |
| GPU memory before / after exit | `1119 MiB` / `1119 MiB` | N/A |
| `text_ocean` expected rank / top score / query time | `1` / `0.774608` / `0.0463 s` | `1` / `0.775308` / `1.1600 s` |
| `table_catalyst` expected rank / top score / query time | `1` / `0.745455` / `0.0445 s` | `1` / `0.732065` / `1.2668 s` |
| `figure_solar` expected rank / top score / query time | `1` / `0.820303` / `0.0441 s` | `1` / `0.801070` / `1.2060 s` |

These are local smoke measurements, not a retrieval-quality benchmark or an official recipe re-comparison. The official recipe comparison and measurements in section 2 are preserved without retrospective changes.

## 6. Verification commands and exact counts

- Original closeout: focused **70 passed**; full backend **662 passed, 1 warning, 175 subtests passed**.
- PR #11 corrected run: focused **82 passed**; full backend **674 passed, 1 warning, 175 subtests passed**.
- PR #11 final IPC verification correction:
  - `uv run --locked --offline --project backend pytest -q backend/tests/test_local_embedding.py backend/tests/test_local_retrieval.py backend/tests/test_storage.py`: **85 passed** (22 in `test_local_embedding.py`). Added/corrected cases verify true blocked-stdin timeout (`nonreading` stops reading immediately after `init` before a 250 KB request exceeds pipe capacity) with full adapter recovery on a subsequent 250 KB request, bounded stderr memory under large unterminated stderr output, and Linux process-group cleanup of `SIGTERM`-ignoring descendant processes on both graceful close and timeout.
  - `uv run --locked --offline --project backend pytest -q backend/tests`: **677 passed, 1 warning, 175 subtests passed** (pre-existing Starlette `httpx` deprecation warning).
  - `git diff --check`: passed (exit code `0`).

## 7. Remaining limitations

- **Platform scope:** Only Linux CUDA (RTX 4050 Laptop GPU) and Linux CPU were tested. Windows and macOS behavior, packaging, and GPU backends are untested.
- **Environment packaging:** `backend/pyproject.toml` does not yet ship an isolated `qwen` optional dependency group because V2's `ingestion` extra pins `torch==2.9.1+cpu`; production deployment requires provisioning a dedicated Qwen Python environment (`python_executable`) and pinned local snapshot (`model_dir`).
- **Performance & quality:** Five-paper end-to-end indexing latency, cross-paper ranking quality on real papers, and Phase 5C.3 evaluation remain unmeasured. Batching (`batch_size > 1`) uses right padding, and Phase 4C previously observed ~`0.999689` batch-vs-single cosine variance under BF16 numerics.
- **Concurrency & worker lifecycle:** SQLite continues to use default rollback-journal locking (read transactions block writers up to timeout) and OS asset file reads are outside SQLite snapshots. On POSIX, `os.killpg` cleans up worker process groups, whereas Windows lacks `start_new_session` / Job Object descendant-process cleanup (Windows and macOS worker lifecycle behavior remain untested). On a timed-out blocked stdin write, `write_request` runs on a daemon thread that unblocks once worker termination closes the pipe, rather than interrupting the `write` syscall synchronously.
- **Migration boundary:** Schema v1/v2 migration preserves original canonical evidence and vector rows, without inferring missing runtime manifests or representation provenance. The direct legacy retrieval API remains supported. `LocalEmbeddingService` requires a rebuild for runtime-bound retrieval; all-excluded plans fail explicitly without publishing an empty index.

## 8. Reproducible setup and execution

1. Provide a Python 3.11 environment containing `torch`, `torchvision`, `transformers`, `accelerate`, `bitsandbytes`, `qwen-vl-utils`, `numpy`, and `pillow`, plus a verified local snapshot of `Qwen/Qwen3-VL-Embedding-2B` at revision `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda`.
2. Run offline backend unit and integration tests (no model or GPU required):
   `uv run --locked --offline --project backend pytest -q backend/tests`
3. Run bounded real-model smoke validation (explicitly passing `--python-executable` and `--model-dir`):
   `uv run --locked --offline --project backend python backend/scripts/smoke_phase5c2_local_embedding.py --python-executable <qwen-python> --model-dir <local-snapshot-dir> --device <cuda|cpu> --batch-size <2|1>`
