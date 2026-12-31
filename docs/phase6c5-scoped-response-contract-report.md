# Phase 6C.5 Scoped Response Contract Correction

## Original failure and scope

The preserved experiment `phase6c5-live-2026-12-30` remains unchanged. Its configuration B response used `P0` in all four finding `paper_ref` fields although the request-local permitted reference was `P1`. The six citation aliases resolved to selected evidence from canonical paper `P01`; local attribution validation correctly rejected the four out-of-scope references. The strict transmitted schema constrained the field to a two-character string but did not enumerate allowed values. Configurations C and D were not dispatched. No provider response was normalized or repaired.

## Implemented decisions

- **D1:** Grounded QA, synthesis and cross-paper QA prompts now distinguish canonical paper IDs, prompt-local paper references and evidence aliases; they explicitly require the listed scope and prohibit invented identifiers. Allowed values come from request manifests or the retained cross-paper pool.
- **D2:** `inference.constrain_schema_string_enums` deep-copies schemas and applies deterministic, request-local enum constraints. It fails closed on missing, invalid or incompatible scope and does not mutate shared schema objects. The constrained schema is used to build the request and is reconstructed for validation and continuation, so its digest participates in payload/request identities, accounting and authorization bindings. Strict structured output and independent local validators remain enabled.
- **D3/D4:** Grounded QA constrains finding `paper_ref` values to `P1…Pn` and eligible citation aliases to the selected aliases. Synthesis applies the equivalent constraints to positions and findings. Cross-paper QA constrains paper-side aliases and retained evidence IDs. Legitimate empty alias scopes omit an enum; local empty-evidence and ownership validation remain in force. Structured analysis, claim verification, relationship verification and the no-evidence baseline are unchanged.
- **D5:** Prompt versions are grounded QA v2 (and v3 for the v2 QA response path), synthesis v2 and cross-paper QA v2. Experiment software contract tags now identify `grounded-qa-v2-scoped-response-v1`, `grounded-synthesis-v1-scoped-response-v1`, and `cross-paper-qa-prompt-v2`. These changes alter prompt/schema/request identities and the experiment configuration fingerprint; incompatible persisted requests cannot be silently reused. Historical experiment results are retained.
- **D6:** The proposed corrected experiment is `phase6c5-live-scoped-response-v1-20261230`, run directory `/home/mash/.local/state/scholarlens/phase6c5-live-scoped-response-v1`, budget label `phase6c5-live-scoped-response-v1-remaining`, with ceilings of 88 attempts and 172,960 reserved tokens. Combined with the frozen original's 2 attempts and 7,040 reserved tokens, those ceilings total at most 90 attempts and 180,000 reserved tokens. These are aggregate ceilings, not dispatch authorization. Provider-window limits and per-operation consent remain applicable.

## Schema change

For single-paper scope, the former schema fragment was effectively:

```json
{"type":"string","minLength":2,"maxLength":2}
```

It now includes the request-derived allowed value:

```json
{"type":"string","enum":["P1"],"minLength":2,"maxLength":2}
```

Where eligible aliases exist, their array item schema likewise contains an enum of exactly those selected aliases. Multi-paper requests get the authoritative `P1…Pn` values. The application still validates paper scope, citation ownership and evidence grounding independently; schema compliance does not establish scientific support.

## Verification

- Scoped schema, prompt, payload serialization and local validation tests: **9 passed in 1.08s**.
- Affected QA, synthesis, cross-paper, selection and historical-budget tests: **115 passed, 8 subtests in 17.04s**.
- Dedicated live-entry composition and selected runner/composition tests, including mocked corrected TXT-01 A–D execution: **11 passed in 606.06s**. The test exercised the actual runtime composition and mocked provider transport; no provider or local embedding model was contacted.
- The historical cross-paper size fixture retains exact assertions under the revised prompt and scoped schema: query 1 previous/selected/minimum-triple reservations are **2,220 / 1,960 / 2,342** tokens with selected counts `(0, 1, 1)`; query 2 values are **2,107 / 1,959 / 2,092** with selected counts `(2, 1, 0)`. These replace prior-contract values because prompt wording and request-specific enums change the serialized request; the assertions remain exact rather than budget inequalities alone.
- Compilation of changed Python modules and tests: passed.
- Frozen benchmark validation: valid, version `phase6c5-v1`, 40 cases; the benchmark files were not changed.
- `git diff --check`: passed.

Dynamic enums were verified in serialized strict Groq payloads offline. Provider enforcement of request-specific enums remains unverified until a separately authorized request succeeds.

## Preparation state at implementation time

At the time this implementation report was written, the proposed corrected configuration fingerprint was `3bd88e7d96b036c456198444edef20288b6e21110e68253838f98798cb578eb9`. The original experiment was preserved and no corrected experiment had yet been initialized.

The pairing/preflight limitations above describe that preparation checkpoint only; subsequent owner-authorized operational work superseded its “not initialized” status. This implementation report is not an operational runbook.

## Scientific comparability

The original experiment and its terminal B failure remain historical. In the corrected experiment, TXT-01 A–D passed the technical smoke gate. Controlled FIG-04 evaluation produced partial results: A completed; B is partial and semantically unverified; C was rejected before dispatch because its request exceeded configured provider capacity; D was not started. No result establishes complete live multimodal validation or scientific answer quality.

Phase 6 evaluation and further hardening are intentionally paused for Phase 7 MVP work. Token-aware evidence packing, revised evaluation identity and smoke-gate execution, remaining FIG-04 evaluation, provider quota and multimodal accounting calibration, scientific answer-quality evaluation, and nonessential evaluation hardening are deferred. Phase 7 must reject requests above configured provider capacity before consent with an actionable error; it must preserve evidence selection and scheduler enforcement, without silently dropping evidence or bypassing the quota check.
