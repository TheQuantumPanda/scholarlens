# Phase 3 handoff: adapter and persistence gates

Phase 2 is an offline core baseline. Phase 3A implemented Jina embeddings and Phase 3B implemented Groq generation with mocked HTTP; this handoff tracks the remaining live and persistence gates. No service or schema is connected to the API.

## Jina embedding adapter

Implemented at `adapters/jina.py`: async `embed_documents(texts)`, `embed_queries(texts)`, `embed_query(text)`, and compatibility `model_id`. Mocked HTTP tests cover task distinction, batch order and count, fixed-dimensional vectors, retries, cancellation, and safe errors. The remaining gates are the explicitly opt-in live smoke test, realistic retrieval evaluation, and storing/enforcing model identity plus dimensions with future indexed passages. Query-vector reuse in `analysis` and `cross_paper` requires exact identity agreement with the retriever. See [adapter notes](jina-embedding-adapter.md).

## Groq generation adapter

Implemented at `adapters/groq.py`: stable requested-model `model_id`, `provider_id="groq"`, and async `generate(messages, response_schema=None) -> str`. It keeps untrusted source text in the core's JSON evidence section and returns only final assistant content. The adapter performs a narrow copy-based schema adaptation; unchanged core Pydantic schemas validate content. Mocked transport covers text/structured calls, retries, errors, and real core workflow orchestration. Grouped-analysis schemas require explicit compatibility mode because Groq's documented strict subset cannot represent their regex; cross-paper, verification and synthesis schemas are structurally compatible offline. The actual wire byte comparison is in `scripts/reconcile_groq_payload.py`; the historical envelope remains a heuristic, not a tokenizer or live usage measurement. See [adapter details](groq-generation-adapter.md). Phase 3C must validate model availability, strict schema acceptance, token usage, and realistic latency with separately authorized synthetic requests.

## Retrieval and ownership

Implement `core.ports.Retriever.query` and `query_paper` with async operations, explicit authenticated workspace scope and optional paper scope, pre-Top-K filters, ascending exact cosine distance, one-based ranks, original filename/page/chunk/text, empty-result handling, and supplied query-vector reuse. Prove tenant and paper isolation with a real disposable PostgreSQL/pgvector database, including cross-owner negative cases. Restore the Phase 2D deferred real pre-Top-K filtering test there. Preserve deterministic source labels separately from database keys. Do not treat fake retriever tests as database evidence.

## Acceptance and evaluation

Run the locked offline suite on every adapter change. Add adapter contract tests before optional live calls; record provider/model, fixture hash, corpus hash, schema/prompt version, failures, and raw denominators in evaluation records. The Phase 5B labels cover a judged candidate window and cannot establish whole-corpus absence. The Phase 6A references are manual expectations, not generated answers. Re-evaluate the benchmark-specific RAG verifier rules with human-audited broader-domain cases before changing them. API/React tests must later establish the exact evidence trail and distinguish unverified ordinary answers from verified cross-paper findings.
