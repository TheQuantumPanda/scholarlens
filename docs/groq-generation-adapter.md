# Phase 3B Groq generation adapter

`backend/src/scholarlens/adapters/groq.py` implements the existing asynchronous `LLMClient` Protocol with HTTPX Chat Completions. It returns only final assistant content. Core Pydantic parsing, evidence-reference validation, claim verification, and fail-closed handling remain authoritative. Importing the module or starting `/health` needs no key; constructing `GroqClient` requires `GROQ_API_KEY`. Use `async with`/`aclose()` for an owned client. An injected HTTPX client remains caller-owned.

## Documented contract and provisional configuration

The [Groq Chat API](https://console.groq.com/docs/api-reference) uses `POST https://api.groq.com/openai/v1/chat/completions`, bearer auth, ordered messages, `max_completion_tokens`, and `response_format`. Its [model list](https://console.groq.com/docs/models) currently lists `openai/gpt-oss-120b` and `openai/gpt-oss-20b`; the [Structured Outputs guide](https://console.groq.com/docs/structured-outputs) lists both for strict mode. The [reasoning guide](https://console.groq.com/docs/reasoning) documents `low`, `medium`, and `high` reasoning effort for these models. These are the only accepted models in this adapter until other model parameter support is reviewed. The [deprecations page](https://console.groq.com/docs/deprecations) should be checked before changing the default. Account access, free-tier capacity, live schema acceptance, and quality are unverified.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GROQ_API_KEY` | empty | Required only at adapter construction; never logged. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Provisional candidate; `openai/gpt-oss-20b` is the configured alternative. |
| `GROQ_TEMPERATURE` | `0.2` | Low variability; validated 0–2. |
| `GROQ_MAX_COMPLETION_TOKENS` | `4096` | Output ceiling, including reasoning usage where applicable. This is not an input budget or guaranteed completion size. |
| `GROQ_REASONING_EFFORT` | `low` | Conserves output allocation for evidence-based responses; supported values are low/medium/high. |
| `GROQ_STRUCTURED_OUTPUT_MODE` | `strict` | `strict` or explicit `compatibility` mode; no automatic fallback. |
| `GROQ_TIMEOUT_SECONDS` | `60` | HTTPX per-request timeout, not an overall job deadline. |
| `GROQ_MAX_RETRIES` | `2` | Additional attempts for transient failures. |
| `GROQ_MAX_RETRY_DELAY_SECONDS` | `2` | Maximum individual wait. |
| `GROQ_MAX_TOTAL_RETRY_DELAY_SECONDS` | `4` | Maximum cumulative wait within one call. |

The 4096-token completion ceiling is a conservative starting allocation for the existing three-group analysis, cross-paper response, verification batch, and up-to-three-finding synthesis. It does **not** establish a safe context fit or free-tier allowance; the current prompt estimators remain heuristic. The adapter sends no tools, uses `tool_choice: none`, disables streaming, and excludes reasoning from the returned response. Source passages are sent to Groq as provided by the core; future user flows must disclose that external processing and enforce ownership/deletion rules.

## Structured schemas

The adapter deep-copies input schemas. It converts the existing analysis discriminated `oneOf` branches to `anyOf` only after checking distinct literal `status` values, converts `const` to a one-value `enum`, and drops the discriminator annotation. Required fields and nullability stay distinct. Nested `$defs`, `$ref`, arrays, unions, min/max constraints, and closed objects remain in the payload. Unrecognized `oneOf` shapes and invalid strict object requirements fail before HTTP. The original core schema is never changed.

| Workflow schema | Strict mode | Explicit compatibility mode |
| --- | --- | --- |
| Three grouped paper-analysis schemas | Rejected locally: the supported-value regex `pattern` has no documented Groq structured-output support and V1's Groq payload removed it. | Sends best-effort `json_schema` with only that known regex omitted. Core Pydantic still enforces the original regex and all field/evidence rules. |
| `CrossPaperResponse` | Structurally compatible offline: all fields required, objects closed, supported references, arrays and nullable unions. | Also representable; no relaxation needed. |
| `VerificationResponse` | Structurally compatible offline, including batch bounds and strict decisions. | Also representable. |
| `SynthesisResponse` | Structurally compatible offline, including classifications, contexts and evidence references. | Also representable. |

Strict mode is preferred for the latter three schemas. The provider docs explicitly show `$defs`/`$ref`, `anyOf`, arrays, and required closed objects, but do not establish that every numeric length/count keyword in these Pydantic schemas is accepted by the live endpoint. Mocked HTTP proves request construction only. A Phase 3C synthetic live probe must establish actual wire acceptance. No provider schema guarantee replaces Pydantic or research verification. Compatibility mode is selected at construction, never as a response-error fallback.

## Failures, usage and cache identity

The adapter serializes calls on one instance, blocks redirects, and uses bounded HTTPX timeouts and retry waits. It retries transient transport/timeouts, HTTP 429 and 5xx. A valid `Retry-After` on 429 or 503 is honored only within both wait budgets; an excessive delay fails instead of retrying early. Permanent auth, access, balance, model, request and schema failures are not retried. Cancellation propagates. An ambiguous timeout may already have consumed provider tokens, so a retry may consume additional tokens. No exception includes headers, keys, prompts, passages, raw responses or reasoning text.

A successful response must have the configured string model, exactly one assistant choice, `finish_reason: stop`, no refusal or tool call, and nonempty string content. Truncation, filtering, malformed envelopes, malformed usage, and unexpected finish reasons fail before the core sees content. `last_usage` records nonnegative prompt/completion/total counts when reported and preserves missing metrics as `None`; it resets before every call. It is informational, not authoritative billing, balance or concurrent per-user quota tracking.

`model_id` remains the requested model string because historical prompt-budget functions serialize it as the model name. `cache_identity` additionally records model, temperature, completion ceiling, reasoning effort and structured-output mode. `PaperAnalysisCacheKey.generation_config_id` uses that identity when present, with a `model_id` fallback for existing fake providers. This is an in-memory cache distinction; persistence must carry the identity and invalidate prior analyses on configuration changes.

## Offline reconciliation and opt-in live check

From `backend/`, run:

```sh
uv run --locked pytest tests/test_groq_adapter.py tests/test_groq_workflows.py
uv run --locked python scripts/reconcile_groq_payload.py
uv run --locked python scripts/smoke_groq_generation.py --help
```

The reconciliation script uses only synthetic passages and HTTPX MockTransport. It prints actual serialized request JSON bytes, the V1 compatibility-envelope Groq JSON bytes, existing prompt estimates where defined, the configured completion ceiling, and `null` for unmeasured provider token counts. Byte counts are not tokenizer measurements. The accepted historical three-token size-fixture difference from removal of `/no_think` remains covered by `test_historical_budget.py`.

**Do not run this in Phase 3B.** After separate authorization and with a process-local `GROQ_API_KEY`, the Phase 3C compatibility probe is:

```sh
cd backend
uv run --locked python scripts/smoke_groq_generation.py --live
```

It makes three small requests with synthetic text: ordinary text, a small strict schema, and the existing verification schema. It validates returned content and prints usage metadata, if any. It does not measure academic accuracy or free-tier sustainability.
