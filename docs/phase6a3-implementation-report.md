# Phase 6A.3 implementation report

## Scope and module boundaries

Phase 6A.3 adds a provider-independent typed inference boundary in `core/inference.py`, deterministic payload accounting in `core/accounting.py`, and the in-memory authorization and shared sequential scheduler in `core/research_scheduler.py`. `adapters/groq.py` constructs the canonical credential-free request body, transmits those exact approved bytes, and returns request-scoped usage and sanitized transport metadata. Legacy text-only Groq calls and their existing retry behavior remain available; the typed research path uses zero automatic retries.

The scheduler revalidates persisted manifests, source bindings, representations, aliases, accepted caption links, request content, provider payload, accounting profile and accounting policy at final permit consumption. This runs after the client has acquired its transport lock, followed by a final active-authorization and expiry check immediately before recording local dispatch. Dependent builders receive only authorized representations and minimal source provenance; full canonical evidence objects are withheld. Builders return bounded selected aliases, prompt and schema inputs. The scheduler applies trusted registered settings, serializes those inputs against the authoritative manifest, and rejects any automatically included representation or caption that lacks authorization. Each stage binds either an exact initial request and payload or one trusted builder. Reservations and permits are operation-, client-, payload- and attempt-bound and single-use.

## State and failure contracts

The in-memory operation state tracks authorization, active dispatch, cancellation, revocation, expiry and unknown remote outcomes. Attempt records independently classify `unattempted`, `provider_rejected`, `rate_limited`, `response_unusable`, `succeeded` and `outcome_unknown`, and bind each attempt to its reservation identity. A received successful response is retained by stage. Cancellation and revocation block later stages; they do not claim that the provider cancelled an already sent request.

Permit consumption is the local dispatch boundary. Definite rejection and rate limiting preserve sanitized status/request metadata and return the operation to an authorized state when no cancellation, revocation or expiry intervened. A received but malformed, incomplete, refused or tool-calling response is recorded as unusable. Transport errors and server failures with uncertain remote execution are recorded as unknown and prevent further dispatch for that operation. No attempted or unknown request is automatically replayed.

## Accounting and quota behavior

The scheduler reserves the prepared request's estimated total before dispatch. Complete, nonnegative, internally consistent provider usage is retained separately. On successful attempts it may reconcile the operation charge downward or upward to reported total usage. Failed and unknown-outcome attempts retain at least their estimated reservation; reliable usage above that estimate increases the charge. Missing, incomplete or invalid usage never releases a reservation. Exceeding the authorization ceiling blocks later dispatch, including when reported usage itself exceeds the ceiling. Provider rate-window accounting remains separate and uses the pre-dispatch reservation; valid `Retry-After` values establish a shared cooldown for explicit later requests. No retries, fallback, evidence reduction or truncation occur automatically.

Token costs and model capability profiles are explicit application configuration and remain provisional estimates, not current provider guarantees. Byte sizes and image counts come from the exact serialized body; visual tokens are estimated from the configured accounting policy rather than base64 length.

## Response parsing

The typed transport rejects duplicate keys and nonfinite values in provider JSON and structured response JSON. It rejects incomplete responses, unexpected tool calls, malformed structured content and invalid or inconsistent usage. It returns structurally parsed JSON content without applying the consuming workflow's original application-side schema or semantic checks. Semantic verification is outside this milestone.

## Verification

- Focused gateway, scheduler and Groq adapter tests: **140 passed**.
- Locked offline backend suite: **830 passed, 175 subtests passed**; one existing Starlette/httpx deprecation warning.
- `git diff --check`: passed.
- All provider transport tests used HTTPX mock transports and synthetic configuration. No live request, model execution or inference was performed.
- Production research dispatch remains disabled by default.

## Limitations and 6A.4 integration requirements

Authorization receipts, operation state, reservations, attempt records and completed responses are in memory only. Process loss therefore loses durable execution checkpoints; production research dispatch must remain disabled until 6A.4 persists authorization, exact approved payload identities, attempt start/completion, provider usage, cancellation/revocation and recovery state atomically enough to prevent silent redispatch after an unknown remote outcome. Actual workflow-specific prompt/schema builders, durable quota coordination, usage reconciliation across restarts and frontend consent are also deferred. Synthetic transport tests do not establish current provider capability, availability, cost, latency or semantic quality.
