# Phase 3 handoff: adapter and persistence gates

Phase 2 is an offline core baseline. Phase 3A implemented the Jina embedding adapter with mocked HTTP; this handoff tracks the remaining live, generation, and persistence gates. No service or schema is connected to the API.

## Jina embedding adapter

Implemented at `adapters/jina.py`: async `embed_documents(texts)`, `embed_queries(texts)`, `embed_query(text)`, and compatibility `model_id`. Mocked HTTP tests cover task distinction, batch order and count, fixed-dimensional vectors, retries, cancellation, and safe errors. The remaining gates are the explicitly opt-in live smoke test, realistic retrieval evaluation, and storing/enforcing model identity plus dimensions with future indexed passages. Query-vector reuse in `analysis` and `cross_paper` requires exact identity agreement with the retriever. See [adapter notes](jina-embedding-adapter.md).

## Groq generation adapter

Implement `core.ports.LLMClient`: stable `model_id` and `provider_id`, and async `generate(messages, response_schema=None) -> str`. Pass untrusted source text only in the JSON evidence section. Adapt structured Pydantic schemas to the provider's accepted subset at the adapter boundary, but validate returned raw text with the unchanged core schemas. Test plain text and structured calls, retry-after and rate limits, timeouts, malformed responses, missing credentials, and secret-safe errors with mocked HTTP. Reconcile actual wire payload byte counts with `compat_payload.py`; its historical budget envelope is a compatibility calculation, not proof of future Groq wire parity. Keep provider-specific prompt directives outside the core.

## Retrieval and ownership

Implement `core.ports.Retriever.query` and `query_paper` with async operations, explicit authenticated workspace scope and optional paper scope, pre-Top-K filters, ascending exact cosine distance, one-based ranks, original filename/page/chunk/text, empty-result handling, and supplied query-vector reuse. Prove tenant and paper isolation with a real disposable PostgreSQL/pgvector database, including cross-owner negative cases. Restore the Phase 2D deferred real pre-Top-K filtering test there. Preserve deterministic source labels separately from database keys. Do not treat fake retriever tests as database evidence.

## Acceptance and evaluation

Run the locked offline suite on every adapter change. Add adapter contract tests before optional live calls; record provider/model, fixture hash, corpus hash, schema/prompt version, failures, and raw denominators in evaluation records. The Phase 5B labels cover a judged candidate window and cannot establish whole-corpus absence. The Phase 6A references are manual expectations, not generated answers. Re-evaluate the benchmark-specific RAG verifier rules with human-audited broader-domain cases before changing them. API/React tests must later establish the exact evidence trail and distinguish unverified ordinary answers from verified cross-paper findings.
