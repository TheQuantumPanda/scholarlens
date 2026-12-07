# Phase 3B Groq generation adapter

`backend/src/scholarlens/adapters/groq.py` implements the existing asynchronous `LLMClient` Protocol with HTTPX Chat Completions. It returns only final assistant content. Core Pydantic parsing, evidence-reference validation, claim verification, and fail-closed handling remain authoritative. Importing the module or starting `/health` needs no key; constructing `GroqClient` requires `GROQ_API_KEY`. Use `async with`/`aclose()` for an owned client. An injected HTTPX client remains caller-owned.

## Documented contract and provisional configuration

The [Groq Chat API](https://console.groq.com/docs/api-reference) uses `POST https://api.groq.com/openai/v1/chat/completions`, bearer auth, ordered messages, `max_completion_tokens`, and `response_format`. The adapter accepts the two GPT-OSS models and, for explicit Phase 3C.2b comparison only, `qwen/qwen3.8-27b`. GPT-OSS remains the default. See the [Qwen comparison record](phase3c2b-qwen-plan.md) for current official model documentation, its inconsistent strict-mode statements, model-specific reasoning parameters, quota assumptions, and observed limited live behavior.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GROQ_API_KEY` | empty | Required only at adapter construction; never logged. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Default; GPT-OSS 20B and Qwen 3.8 27B are explicit alternatives. |
| `GROQ_TEMPERATURE` | `0.2` | Low variability; validated 0–2. |
| `GROQ_MAX_COMPLETION_TOKENS` | `4096` | Output ceiling, including reasoning usage where applicable. This is not an input budget or guaranteed completion size. |
| `GROQ_REASONING_EFFORT` | `low` | GPT-OSS accepts low/medium/high; Qwen also accepts none/default. The Qwen comparison explicitly uses none, matching V1. |
| `GROQ_STRUCTURED_OUTPUT_MODE` | `schema_aware` | Default strict selection with a recognized analysis-only schema adaptation; `strict` and `compatibility` remain explicit options. No response-error fallback. |
| `GROQ_TIMEOUT_SECONDS` | `60` | HTTPX per-request timeout, not an overall job deadline. |
| `GROQ_MAX_RETRIES` | `2` | Additional attempts for transient failures. |
| `GROQ_MAX_RETRY_DELAY_SECONDS` | `2` | Maximum individual wait. |
| `GROQ_MAX_TOTAL_RETRY_DELAY_SECONDS` | `4` | Maximum cumulative wait within one call. |

The 4096-token completion ceiling is a conservative starting allocation for the existing three-group analysis, cross-paper response, verification batch, and up-to-three-finding synthesis. It does **not** establish a safe context fit or free-tier allowance; the current prompt estimators remain heuristic. The adapter sends no tools, uses `tool_choice: none`, disables streaming, and excludes reasoning from the returned response. Source passages are sent to Groq as provided by the core; future user flows must disclose that external processing and enforce ownership/deletion rules.

For Qwen, the adapter sends `reasoning_format: hidden` instead of GPT-OSS's `include_reasoning: false`. It still returns only final assistant content and validates the same response envelope. The cache identity includes the exact model and reasoning effort; no Qwen output can share a GPT-OSS analysis cache entry. Synthetic live probes accepted cross-paper, exact-key verification, analysis-group, and synthesis schemas. Qwen's initial list-shaped verifier omitted required keys and failed application validation; the later exact-key schema requests passed their synthetic checks. A separate synthesis passed generation validation and all four individual claim decisions, while its context note over-listed differences not established by the fixture. These observations establish neither real-paper semantic accuracy nor broad model superiority. GPT-OSS 120B remains the configured default pending model selection.

## Structured schemas

The adapter deep-copies input schemas. It converts the existing analysis discriminated `oneOf` branches to `anyOf` only after checking distinct literal `status` values, converts `const` to a one-value `enum`, and drops the discriminator annotation. Required fields and nullability stay distinct. Nested `$defs`, `$ref`, arrays, unions, min/max constraints, and closed objects remain in the payload. Unrecognized `oneOf` shapes and invalid strict object requirements fail before HTTP. The original core schema is never changed.

| Request under default `schema_aware` policy | Provider mode and adaptation |
| --- | --- |
| No schema, ordinary grounded Q&A | Plain text; no `response_format`. |
| Each of the three grouped paper-analysis schemas | Strict `json_schema` after omitting only `$defs.SupportedResponse.properties.value.pattern` from the provider copy. The unchanged Pydantic response model still rejects whitespace-only supported values. |
| `CrossPaperResponse` | Strict `json_schema`; no regex omission. |
| `VerificationResponse` | Strict `json_schema`; no regex omission. |
| `SynthesisResponse` | Strict `json_schema`; no regex omission. |

The adapter recognizes an analysis schema only when it equals one of the three current Pydantic-generated group schemas. A changed or unknown schema with a regex fails before HTTP until its transformation is reviewed. After that narrow omission, all fields in the existing analysis schemas remain required and their objects remain closed, so the adapter can request strict mode under Groq's documented structural requirements. Explicit `strict` mode rejects the unadapted analysis regex; explicit `compatibility` mode requests best-effort output and may be used for diagnostics. Neither mode changes automatically after an HTTP error.

The [Structured Outputs guide](https://console.groq.com/docs/structured-outputs) documents strict required/closed objects, `anyOf`, and `$defs`/`$ref`, but does not establish that every numeric length/count keyword in these Pydantic schemas is accepted by the live endpoint. Selected synthetic probes accepted all three grouped-analysis schemas, cross-paper, exact-key verification, and synthesis schemas for Qwen; GPT-OSS probes accepted selected analysis, cross-paper, and verification schemas. This is limited configuration-specific compatibility evidence, not universal schema support. No provider schema guarantee replaces Pydantic or research verification.

## Failures, usage and cache identity

The adapter serializes calls on one instance, blocks redirects, and uses bounded HTTPX timeouts and retry waits. It retries transient transport/timeouts, HTTP 429 and 5xx. A valid `Retry-After` on 429 or 503 is honored only within both wait budgets; an excessive delay fails instead of retrying early. Permanent auth, access, balance, model, request and schema failures are not retried. Cancellation propagates. An ambiguous timeout may already have consumed provider tokens, so a retry may consume additional tokens. No exception includes headers, keys, prompts, passages, raw responses or reasoning text.

A successful response must have the configured string model, exactly one assistant choice, `finish_reason: stop`, no refusal or tool call, and nonempty string content. Truncation, filtering, malformed envelopes, malformed usage, and unexpected finish reasons fail before the core sees content. `last_usage` records nonnegative prompt/completion/total counts when reported and preserves missing metrics as `None`; it resets before every call. It is informational, not authoritative billing, balance or concurrent per-user quota tracking.

`model_id` remains the requested model string because historical prompt-budget functions serialize it as the model name. `cache_identity` additionally records model, the temperature's exact finite float representation, completion ceiling, reasoning effort and structured-output policy. It excludes credentials and transport settings. `PaperAnalysisCacheKey.generation_config_id` uses that identity when present, with a `model_id` fallback for existing fake providers. This is an in-memory cache distinction; persistence must carry the identity and invalidate prior analyses on configuration changes.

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
uv run --locked --env-file ../.env python scripts/smoke_groq_generation.py --live
```

The Phase 3C.1 preparation makes three small requests with synthetic text and zero retries: ordinary text, a small strict schema, and the existing verification schema. It validates returned content and prints latency and usage metadata, if any. Its 512-token completion ceiling is a smoke-only override; production defaults are unchanged. It does not measure academic accuracy or free-tier sustainability.
