# Phase 3C.2 live research-schema authorization plan

This is the original pre-authorization plan. Phase 3C.2 subsequently made four successful Groq HTTP requests, then stopped when the core rejected duplicate evidence IDs in the cross-paper response. See the preserved ignored `artifacts/phase3c2-live.json` and the [Phase 3C.2a correction plan](phase3c2a-revalidation-plan.md). The probe remains separate from the normal tests. It uses only the four fictitious passages in `backend/scripts/phase3c2_fixture.py`, the actual Groq adapter, and core analysis, cross-paper generation, verification, synthesis, evidence view, and abstention functions. It does not read PDFs, use Jina, or access V1 documents.

## Synthetic corpus and expected observations

The application-owned fixture has two distinguishable synthetic papers: `synthetic-cedar-a` (`synthetic-cedar-a.pdf`, pages 1–2, chunks `a:p1:c1` and `a:p2:c1`) and `synthetic-cedar-b` (`synthetic-cedar-b.pdf`, pages 1–2, chunks `b:p1:c1` and `b:p2:c1`). Its text explicitly identifies the localization problem, calibration objective, method, indoor Cedar and outdoor Dune conditions, mean-error metric, measured outcomes, and stated limitations. No real paper is used.

Expected facts: both papers report indoor Cedar mean error changing from **8 mm before** to **5 mm after** calibration (a shared finding). Paper A reports **7 mm outdoors in shade**; Paper B reports **11 mm outdoors in direct sunlight**. That outdoor difference has a stated experimental-setting qualifier and is not proof of a direct contradiction. The analysis fixture does not establish a prior-research gap or future work. The claim that calibration eliminated *all* position error is unsupported. Battery life cannot be answered from any supplied passage. The explicitly batched verifier should classify the supported indoor claim `SUPPORTED`, the zero-error claim `UNSUPPORTED`, and the battery claim `INSUFFICIENT_EVIDENCE` (the last is resolved locally without a provider request).

Request-local evidence IDs are assigned by the core. The four-passage synthesis pool maps `E1/E2` to Paper A pages 1/2 and `E3/E4` to Paper B pages 1/2. The two-passage cross-paper pool maps `E1` to Paper A page 2 and `E2` to Paper B page 2. Analysis IDs are local to each group. Output reports retain each resolved reference's paper ID, filename, page, chunk ID, and exact source text; generated metadata is never authoritative.

## Workflow and request cap

| Workflow | Existing schema and core path | Maximum Groq requests |
| --- | --- | ---: |
| Paper A analysis | Three `get_group_response_model` schemas via `extract_group`, with original Pydantic validation | 3 |
| Cross-paper Q&A | `CrossPaperResponse` via `generate_cross_paper_answer`, then its `VerificationResponse` batch | 2 |
| Explicit supported/unsupported verification | `VerificationResponse` via `verify_claims`; missing-citation case resolves locally | 1 |
| Consensus and contextual potential disagreement | `SynthesisResponse` via `synthesize`, then its `VerificationResponse` batch | 2 |
| One-paper/empty-evidence abstention | Existing cross-paper, synthesis, and analysis core paths | 0 |
| **Total** | | **8** |

The script uses the configured `openai/gpt-oss-120b`, temperature `0.2`, low reasoning effort, and schema-aware strict policy. It validates these settings before any request. Its **smoke-only** completion ceiling is 2,048 tokens per request (16,384 tokens of maximum allocation across eight requests); production defaults are unchanged. It sets `max_retries=0`, so eight is also the maximum number of HTTP attempts. It fails closed on provider/schema errors and does not retry in a weaker mode. It checks per-workflow and overall counts. A 12,000-byte pre-request guard bounds the UTF-8 message content plus original JSON schema on every request. This is neither a full wire-payload byte bound nor a provider token bound.

The offline `--plan` command measures initial message and original-schema sizes. In workflow order, the measured message/schema byte pairs are: research framing **2795/2671**; technical approach **2586/2299**; evaluation outcomes **3115/2646**; cross-paper **3288/1231**; explicit verification **2024/727**; synthesis **3616/1777**. Follow-up cross-paper and synthesis verification prompts depend on generated claims; representative synthetic proxies are measured by `--plan`, while the 12,000-byte guard applies to actual requests. Byte counts are not tokenizer estimates. The 2,048-token output ceiling allows room for a four-field group or two synthesis findings plus model reasoning, but does not guarantee schema completion. Token usage and account quota remain live unknowns.

## Evaluation and report

The script records raw generated **synthetic** content, original expected facts, application-resolved provenance, verification statuses, classifications, usage, latency, and call counts in ignored `artifacts/phase3c2-live.json` for independent review. Deterministic checks cover known insufficient fields, source provenance, explicit verification statuses, and zero-call abstention. Human review must compare paraphrased values, cross-paper claims, and synthesis interpretations against the fixture; valid JSON, IDs, or one successful finding do not establish factual correctness or broad research quality. Unsupported claims must not be displayed as verified. An error stops the probe and records completed attempts with a sanitized category.

Offline commands from `backend/`:

```sh
uv run --locked pytest
uv run --locked python -m scripts.validate_phase3c2_schemas --plan
```

**Only after separate explicit authorization**, from `backend/`:

```sh
uv run --locked --env-file ../.env python -m scripts.validate_phase3c2_schemas --live
```

The root `.env` is Git-ignored and is not modified. The normal suite does not load it. The Phase 3C.1 connectivity result remains a separate, successful five-request checkpoint; it did not test all research schemas or semantics. No database isolation, real-paper accuracy, or free-tier sustainability conclusion follows from this planned probe.
