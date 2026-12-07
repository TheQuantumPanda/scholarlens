# Phase 3C.2a prompt correction and targeted revalidation plan

This is the original pre-authorization revalidation plan. The authorized Phase 3C.2a probe subsequently made **three successful Groq HTTP requests** and stopped when the cross-paper response again repeated an evidence ID within each side. The separate ignored `artifacts/phase3c2a-revalidation.json` contains the full synthetic responses, provider usage and rate headers, pacing waits, resolved analysis evidence, and an offline diagnosis. The original synthetic [failed-run artifact](../artifacts/phase3c2-live.json) is preserved unchanged and Git-ignored. The exact first-run cross-paper JSON was copied into `backend/tests/fixtures/phase3c2_invalid_cross_response.json` as a synthetic regression fixture; original expectations in `backend/scripts/phase3c2_fixture.py` were not changed.

## Diagnosis and changes

The previous Groq HTTP response and Pydantic schema both succeeded. Application validation then rejected repeated `E1` within Paper A's side and repeated `E2` within Paper B's side. Both anchors were exact and paper-associated, but a second anchor does not make a duplicate ID legal. The answer also joined independently verifiable indoor and outdoor findings into each side's single claim. The three analysis groups were schema-valid, but methodology, dataset, and key results omitted the material outdoor *shade* qualifier. Research-gap and future-work abstentions were correct. Follow-up verification, synthesis, and live-run abstention were not reached. These are observations from one synthetic run, not measured general model behavior.

The former cross-paper prompt requested an atomic claim and exact anchors, but did not explicitly state the per-side evidence-ID uniqueness rule or tell the model to separate independent settings into aspects. The revised prompt says each ID appears at most once **within one paper side**, permits reuse across **distinct aspects**, requires one independently verifiable finding per side, splits materially different settings, and preserves relevant populations, units, conditions and applicability limits. It still forbids invented references. The existing schema and validator remain unchanged; no automatic deduplication or claim splitting was added.

Grouped analysis now asks the technical and outcomes groups to carry forward material experimental setting and applicability information. The already successful research-framing prompt is unchanged. The insufficient-evidence forms and original Pydantic models remain intact. Synthesis already requested atomic positions and material setting/metric/scope qualifiers, and already rejected duplicate IDs within a side; its prompt now states the same uniqueness scope and asks for distinct aspects when needed. Its conservative disagreement and no-proven-contradiction language remains. Verification instructions and validation were inspected and left unchanged; they were not implicated in the observed failure and had not run.

The historical V1 evaluation fixtures and budget multipliers are unchanged. For the original synthetic fixture, system-prompt UTF-8 bytes and existing heuristic request estimates changed as follows. Estimates are **not** provider tokenizer counts.

| Workflow | System prompt bytes, before → after | Historical estimator, before → after |
| --- | ---: | ---: |
| Research framing | 1372 → 1372 | 732 → 732 |
| Technical approach | 1347 → 1493 | 672 → 727 |
| Evaluation and outcomes | 1365 → 1511 | 799 → 849 |
| Cross-paper answer | 2288 → 2659 | 1306 → 1406 |
| Synthesis | 1726 → 2038 | 1538 → 1622 |

All remain below their current 2,000-token heuristic prompt thresholds for this fixture. The smaller remaining headroom is a known reason to measure live usage before broader workflows.

The historical Q1/Q2 size-fixture test retains its original labels and selected-paper counts. The revised cross-paper prompt adds 371 system-prompt bytes, producing 100–101 additional estimated tokens under the unchanged historical formula (rounding depends on payload length). Its two selected pools now estimate 1,945 and 1,995 tokens, respectively; both still fit the 2,000-token threshold and retain the original `[0, 1, 1]` and `[1, 1, 1]` per-paper selection counts. **The second case has only five estimated tokens of headroom**, a technical risk for subsequent evaluation and future prompt edits. The accepted three-token `/no_think` difference remains separately represented. No fixture value or multiplier changed.

## Targeted live plan and quota discipline

The user's GPT-OSS 120B account limit is **8,000 tokens per minute**. Groq's [rate-limit documentation](https://console.groq.com/docs/rate-limits) identifies TPM, notes that limits are organization-wide, and documents `x-ratelimit-limit-tokens`, `x-ratelimit-remaining-tokens`, and `x-ratelimit-reset-tokens`; actual account header values and other traffic remain unknown. The probe targets a conservative **6,000 TPM** operating budget. It reserves an estimated input amount plus the **full 2,048-token smoke-only completion ceiling** before dispatch. Its input heuristic is `ceil((message + original schema UTF-8 bytes) / 3) + 256`, deliberately distinct from both the V1 budgeting formulas and provider-reported token usage. This heuristic is not an authoritative tokenizer. If headers are missing or malformed, it spaces requests by at least 61 seconds. If available headroom is too low, it waits for the reported reset and its own 60-second reservation window. It sends requests sequentially, uses zero retries, and stops on HTTP 429 or another failure while saving partial results. Production-wide quota scheduling is deferred to Phase 5.

The new opt-in command skips the unaffected research-framing group, uses the original synthetic corpus and expectations, and saves to **`artifacts/phase3c2a-revalidation.json`**. It will not overwrite the previous artifact or an existing targeted report.

| Stage | Maximum requests | Measured message + original schema bytes | Estimated input tokens | Input estimate + 2,048 completion reserve |
| --- | ---: | ---: | ---: | ---: |
| Technical analysis | 1 | 5147 | 1972 | 4020 |
| Outcomes analysis | 1 | 5996 | 2255 | 4303 |
| Cross-paper answer | 1 | 4890 | 1886 | 3934 |
| Cross-paper follow-up verification | 1 | 3205 proxy | 1325 proxy | 3373 proxy |
| Explicit supported/unsupported verification | 1 | 2751 | 1173 | 3221 |
| Synthesis | 1 | 5705 | 2158 | 4206 |
| Synthesis follow-up verification | 1 | 4498 proxy | 1756 proxy | 3804 proxy |
| Pre-generation abstention | 0 | — | — | — |

Maximum: **7 Groq attempts**, **0 Jina attempts**, zero automatic retries, **2,048 completion tokens per request**, and **14,336 maximum aggregate completion allocation**. The script retains the prior 12,000-byte pre-request message-plus-schema guard. Follow-up verification sizes depend on generated claims; proxy values are illustrative, while the real request is measured and paced before dispatch. Provider token accounting can differ from both the heuristic and returned usage. At these conservative reservations, expect roughly one request per minute and several minutes to complete; account traffic or a stricter quota can still cause a 429, at which point the probe stops.

Offline commands from `backend/`:

```sh
uv run --locked pytest
uv run --locked python -m scripts.validate_phase3c2a_targeted --plan
```

**Only after separate explicit authorization**, from `backend/`:

```sh
uv run --locked --env-file ../.env python -m scripts.validate_phase3c2a_targeted --live
```

The normal suite does not load `.env`. No real paper, PDF, database, Jina request, frontend or provider fallback is part of this plan. Valid JSON and citations alone will not be scored as semantic correctness; the ignored report preserves generated synthetic content and application-resolved source records for independent review.
