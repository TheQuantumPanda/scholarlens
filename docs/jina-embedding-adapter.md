# Jina embedding adapter: Phase 3C.1 v5 text candidate

`backend/src/scholarlens/adapters/jina.py` implements the existing async `Embedder` Protocol. Importing ScholarLens or starting `/health` does not load credentials or call Jina. Construct `JinaEmbedder` to validate `JINA_API_KEY`; use `async with` or `aclose()` for its owned HTTPX client. An injected client remains caller-owned.

## Documented API contract and selected candidate

- The official [Jina API reference](https://api.jina.ai/docs) and its [OpenAPI schema](https://api.jina.ai/openapi.json) document bearer authentication and `POST https://api.jina.ai/v1/embeddings`. The v5 request variant accepts `jina-embeddings-v5-text-small`, text `input`, `retrieval.query` and `retrieval.passage`, `embedding_type: "float"`, `normalized: true`, `truncate: false`, and `dimensions: 512`. Unlike the v3 request variant, it has **no `late_chunking` parameter**. The adapter therefore omits that field for v5 and retains `late_chunking: false` for explicit v3 requests.
- The official [v5-text-small model page](https://jina.ai/en-US/models/jina-embeddings-v5-text-small/) lists 512 among its Matryoshka output dimensions (32, 64, 128, 256, 512, 1024), a 32,768-token context, text retrieval tasks, and cosine similarity. The adapter rejects other dimensions for this model. The API schema gives a broad 1–1024 integer range, so live acceptance of the published discrete sizes remains to be checked. The default 512 is a storage/quality candidate, not a measured optimum.
- The [embedding FAQ](https://jina.ai/embeddings/) describes normalization as L2 unit length and says an over-context input errors with truncation disabled. It states no hard item-count maximum for standard requests; token and account limits still apply. The adapter uses sequential batches of 32 as an operational bound, not a provider maximum. A limited two-request synthetic live check accepted the v5 model, passage/query tasks and 512 dimensions, and returned normalized vectors with usage metadata. This confirms the tested account/configuration path only; response aliases across configurations, quota sustainability, and retrieval quality remain unverified. HTTP 402 and 429 are handled as balance and rate-limit failures.
- v3 remains explicitly selectable and keeps its original request and regression coverage. v5-text-small is text-only in this project. v5-omni-small may be studied later for visual retrieval, but text-vector interchangeability is **not** assumed without verifying exact versions, dimensions, tasks, and configuration.

## Configuration and compatibility identity

| Variable | Default | Meaning |
| --- | --- | --- |
| `JINA_API_KEY` | none, required at adapter construction | Server-side bearer key. |
| `JINA_EMBEDDING_MODEL` | `jina-embeddings-v5-text-small` | Primary text candidate; explicit `jina-embeddings-v3` remains supported. |
| `JINA_EMBEDDING_DIMENSIONS` | `512` | Requested and validated vector length. |
| `JINA_EMBEDDING_BATCH_SIZE` | `32` | Sequential request batch size. |
| `JINA_EMBEDDING_TIMEOUT_SECONDS` | `30` | HTTPX per-request timeout; not a strict end-to-end operation deadline. |
| `JINA_EMBEDDING_MAX_RETRIES` | `2` | Additional transient attempts. |
| `JINA_EMBEDDING_MAX_RETRY_DELAY_SECONDS` | `2` | Largest permitted single delay. |
| `JINA_EMBEDDING_MAX_TOTAL_RETRY_DELAY_SECONDS` | `4` | Largest total delay for one request. |

`model_id` includes provider, configured model, dimensions, float output, normalization, and no truncation. For v3 it also includes the requested no-late-chunking setting; v5 has no such request field. Existing analysis, comparison, Q&A, and cross-paper checks compare this identity with `Retriever.embedding_model_id`; no Protocol signature changed. Future stored passage vectors and cached query vectors must retain that full identity plus dimensions. A pgvector adapter must verify both before search and enforce vector dimension, workspace, and paper scope in the database. Changing model or dimensions requires a new index/re-embedding, not mixing vectors in an old one.

## Request, response, and failure boundary

The adapter serializes operations on a shared instance and sends their batches sequentially to bound connection and memory use. It maps response `index` values back to input order, checks one vector per input, exact dimensions, finite numeric components, and nonzero norm. Any failed batch raises a safe category and returns no partial vector list. Empty input returns `[]` without a request. Invalid text is rejected locally.

It retries bounded HTTP 429, 5xx, timeout, and transport failures. For HTTP 429 and 503, valid `Retry-After` seconds or HTTP dates are respected only when they fit the configured delay budget; an unaffordable wait fails as `rate_limited` or `server_error`, respectively, rather than retrying early. Missing or invalid values use bounded exponential backoff. HTTP 400/401/402/403/422 are not retried. Multiple batches, retries, and waits can extend an operation beyond the configured HTTPX timeout; overall job deadlines belong to a later backend workflow phase. No error includes request text, authorization, or raw response bodies; redirects are not followed. `last_usage` holds aggregate prompt/total token counts for a completed operation only when every batch reports the respective metric. A metric is unknown (`None`) if any batch omits it, and `last_usage` is `None` when no batch reports usage. It is informational, not suitable for authoritative account or concurrent per-user quota tracking, and is cleared before a new operation or on failure.

The adapter sends passage and query text to an external service over HTTPS. Future product flows must inform users of this data flow, honor document ownership and deletion requirements, and avoid logging texts. The adapter does not upload PDFs; it receives already extracted passages.

## Offline and optional live checks

From `backend/`, run `uv run --locked pytest tests/test_jina_adapter.py tests/test_jina_analysis_workflow.py`. These tests use HTTPX `MockTransport`; they do not establish live Jina compatibility or retrieval quality.

The synthetic live smoke check was already run once with separate authorization: `uv run --locked --env-file ../.env python scripts/smoke_jina_embeddings.py --live` from `backend/`. It used synthetic relevant and unrelated passages, checked configured dimensions and finite nonzero values, and recorded norms, cosine similarity, ranking, usage, and latency. It made two requests without retries. The command remains opt-in and never runs in the normal suite; one ranking is only a connectivity sanity check, not research-quality evaluation. Any repeat requires fresh authorization. The private `.env` is never copied or printed.
