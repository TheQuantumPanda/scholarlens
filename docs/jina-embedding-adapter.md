# Phase 3A Jina embedding adapter

`backend/src/scholarlens/adapters/jina.py` implements the existing async `Embedder` Protocol. Importing ScholarLens or starting `/health` does not load credentials or call Jina. Construct `JinaEmbedder` to validate `JINA_API_KEY`; use `async with` or `aclose()` for its owned HTTPX client. An injected client remains caller-owned.

## Documented API contract and provisional choice

- Jina's [API reference](https://api.jina.ai/docs) documents bearer authentication and `POST https://api.jina.ai/v1/embeddings`, with `model`, `input`, `embedding_type`, `normalized`, `truncate`, task, and model-dependent dimensions. The [v3 model page](https://jina.ai/en-US/models/jina-embeddings-v3/) lists 512 among its supported Matryoshka dimensions, with 1024 as its full output size. `jina-embeddings-v3` plus 512 dimensions is a **provisional configured candidate**, not a measured quality choice.
- Jina's [v3 migration guide](https://jina.ai/news/migration-from-jina-embeddings-v2-to-v3/) distinguishes `retrieval.passage` and `retrieval.query`; the adapter sends those exact tasks. It requests `embedding_type: float`, `normalized: true`, `truncate: false`, and `late_chunking: false`. No input is silently shortened or re-embedded using another model.
- Jina's [embedding FAQ](https://jina.ai/embeddings/) says there is no hard item-count limit per ordinary request, but limits vary by token count and account. The local default of 32 items is a bounded operational choice, not a provider maximum. The FAQ describes an 8,192-token v3 context and errors when truncation is off. The API reference and marketing FAQ currently show different free-tier rate figures; do not assume either is a durable quota. HTTP 402 denotes insufficient balance; 429 denotes rate limits. A free account may have no remaining tokens.
- The product FAQ describes OpenAI-compatible embedding response JSON and usage metadata. The adapter validates indexed single float vectors and records prompt/total token counts when present. **Live response compatibility and token accounting have not been checked in this phase.**

## Configuration and compatibility identity

| Variable | Default | Meaning |
| --- | --- | --- |
| `JINA_API_KEY` | none, required at adapter construction | Server-side bearer key. |
| `JINA_EMBEDDING_MODEL` | `jina-embeddings-v3` | Exact requested model. Other models require their own compatibility check. |
| `JINA_EMBEDDING_DIMENSIONS` | `512` | Requested and validated vector length. |
| `JINA_EMBEDDING_BATCH_SIZE` | `32` | Sequential request batch size. |
| `JINA_EMBEDDING_TIMEOUT_SECONDS` | `30` | HTTPX per-request timeout; not a strict end-to-end operation deadline. |
| `JINA_EMBEDDING_MAX_RETRIES` | `2` | Additional transient attempts. |
| `JINA_EMBEDDING_MAX_RETRY_DELAY_SECONDS` | `2` | Largest permitted single delay. |
| `JINA_EMBEDDING_MAX_TOTAL_RETRY_DELAY_SECONDS` | `4` | Largest total delay for one request. |

`model_id` includes provider, configured model, dimensions, float output, normalization, no truncation, and no late chunking. Existing analysis, comparison, Q&A, and cross-paper checks compare this identity with `Retriever.embedding_model_id`; no Protocol signature changed. Future stored passage vectors and cached query vectors must retain that full identity plus dimensions. A pgvector adapter must verify both before search and enforce vector dimension, workspace, and paper scope in the database. Changing model or dimensions requires a new index/re-embedding, not mixing vectors in an old one.

## Request, response, and failure boundary

The adapter serializes operations on a shared instance and sends their batches sequentially to bound connection and memory use. It maps response `index` values back to input order, checks one vector per input, exact dimensions, finite numeric components, and nonzero norm. Any failed batch raises a safe category and returns no partial vector list. Empty input returns `[]` without a request. Invalid text is rejected locally.

It retries bounded HTTP 429, 5xx, timeout, and transport failures. For HTTP 429 and 503, valid `Retry-After` seconds or HTTP dates are respected only when they fit the configured delay budget; an unaffordable wait fails as `rate_limited` or `server_error`, respectively, rather than retrying early. Missing or invalid values use bounded exponential backoff. HTTP 400/401/402/403/422 are not retried. Multiple batches, retries, and waits can extend an operation beyond the configured HTTPX timeout; overall job deadlines belong to a later backend workflow phase. No error includes request text, authorization, or raw response bodies; redirects are not followed. `last_usage` holds aggregate prompt/total token counts for a completed operation only when every batch reports the respective metric. A metric is unknown (`None`) if any batch omits it, and `last_usage` is `None` when no batch reports usage. It is informational, not suitable for authoritative account or concurrent per-user quota tracking, and is cleared before a new operation or on failure.

The adapter sends passage and query text to an external service over HTTPS. Future product flows must inform users of this data flow, honor document ownership and deletion requirements, and avoid logging texts. The adapter does not upload PDFs; it receives already extracted passages.

## Offline and optional live checks

From `backend/`, run `uv run --locked pytest tests/test_jina_adapter.py tests/test_jina_analysis_workflow.py`. These tests use HTTPX `MockTransport`; they do not establish live Jina compatibility or retrieval quality.

After separate authorization, set `JINA_API_KEY` in the process environment and run `uv run --locked python scripts/smoke_jina_embeddings.py --live` from `backend/`. The script uses synthetic text, checks 512-dimensional finite nonzero passage/query vectors under the default configuration, prints cosine similarities and available token usage, and makes two live requests. It never runs in the normal test suite. Do not treat that smoke check as research-quality evaluation.
