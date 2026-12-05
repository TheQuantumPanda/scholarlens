# Phase 3 handoff: adapter and persistence gates

Phase 2 is an offline core baseline. This handoff defines interfaces and tests for later slices; no service or schema is implemented here.

## Jina embedding adapter

Implement `core.ports.Embedder`: async `embed_documents(texts)`, `embed_queries(texts)`, `embed_query(text)`, and stable `model_id`. Preserve the provider's passage/query task distinction, batch order and count, finite fixed-dimensional vectors, bounded requests, and secret-safe errors. Store model identity and vector dimension with future indexed passages. A query vector reused by `analysis` or `cross_paper` must match the retriever's embedding model and stored dimension. Adapter tests must use mocked HTTP plus an explicitly labeled optional live smoke test.

## Groq generation adapter

Implement `core.ports.LLMClient`: stable `model_id` and `provider_id`, and async `generate(messages, response_schema=None) -> str`. Pass untrusted source text only in the JSON evidence section. Adapt structured Pydantic schemas to the provider's accepted subset at the adapter boundary, but validate returned raw text with the unchanged core schemas. Test plain text and structured calls, retry-after and rate limits, timeouts, malformed responses, missing credentials, and secret-safe errors with mocked HTTP. Reconcile actual wire payload byte counts with `compat_payload.py`; its historical budget envelope is a compatibility calculation, not proof of future Groq wire parity. Keep provider-specific prompt directives outside the core.

## Retrieval and ownership

Implement `core.ports.Retriever.query` and `query_paper` with async operations, explicit authenticated workspace scope and optional paper scope, pre-Top-K filters, ascending exact cosine distance, one-based ranks, original filename/page/chunk/text, empty-result handling, and supplied query-vector reuse. Prove tenant and paper isolation with a real disposable PostgreSQL/pgvector database, including cross-owner negative cases. Restore the Phase 2D deferred real pre-Top-K filtering test there. Preserve deterministic source labels separately from database keys. Do not treat fake retriever tests as database evidence.

## Acceptance and evaluation

Run the locked offline suite on every adapter change. Add adapter contract tests before optional live calls; record provider/model, fixture hash, corpus hash, schema/prompt version, failures, and raw denominators in evaluation records. The Phase 5B labels cover a judged candidate window and cannot establish whole-corpus absence. The Phase 6A references are manual expectations, not generated answers. Re-evaluate the benchmark-specific RAG verifier rules with human-audited broader-domain cases before changing them. API/React tests must later establish the exact evidence trail and distinguish unverified ordinary answers from verified cross-paper findings.
