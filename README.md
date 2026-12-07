# ScholarLens V2

Independent successor to the ScholarLens V1 research prototype. The framework-independent core supports grounded question answering, structured paper analysis, comparison, cross-paper Q&A, verification, synthesis, and evidence resolution. Jina and Groq adapters sit behind async protocols. Limited synthetic live checks established provider connectivity and selected schema/workflow behavior; they do not establish real-paper accuracy, production readiness, persistence, authentication, or API integration.

## Prerequisites

- Git
- Python 3.11 and uv
- Node.js compatible with Vite 7 and npm

## Local verification

From `backend/`:

```sh
uv sync --locked
uv run --locked pytest
uv run --locked uvicorn scholarlens.app:app --host 127.0.0.1 --port 8000
```

`GET http://127.0.0.1:8000/health` returns `{"status":"ok"}`. Stop the server after checking it.

Offline evaluation and historical-budget checks use the same locked backend:

```sh
cd backend
uv run --locked pytest tests/test_evaluation.py tests/test_retrieval_evaluation.py tests/test_historical_budget.py
uv run --locked python ../evaluation/scripts/report_phase6a.py --help
```

The reporter accepts a recorded evaluation-run JSON file. No fixture contains a model run, so the reference labels alone cannot produce an accuracy score. The test command uses mock records and synthetic size passages; it makes no provider or database calls.

From `frontend/`:

```sh
npm ci
npm run build
npm run dev
```

A private, Git-ignored `.env` may supply provider credentials to separately authorized live probes. Offline tests and `/health` need none. Vite build output and local environments are ignored by Git.

Jina adapter configuration uses `JINA_API_KEY` only when the concrete adapter is constructed. Defaults and retry settings are documented in [Jina adapter notes](docs/jina-embedding-adapter.md). The ordinary backend suite remains offline and credential-independent. The v5-text-small/512 text candidate is the default; v3 remains explicit. A limited synthetic live probe completed passage/query embeddings and a retrieval sanity check. This establishes connectivity and the observed request configuration only, not general retrieval quality:

```sh
cd backend
uv run --locked python scripts/smoke_jina_embeddings.py --help
# After separate authorization only; synthetic text and zero retries:
uv run --locked --env-file ../.env python scripts/smoke_jina_embeddings.py --live
```

Groq configuration uses `GROQ_API_KEY` only when `GroqClient` is constructed. Its default schema-aware policy keeps strict output for all current structured workflows, with one analysis-only provider-schema regex omission that core Pydantic still validates. See [Groq adapter notes](docs/groq-generation-adapter.md) for modes, settings, and live-compatibility limits. The offline payload comparison and help command need no credentials:

```sh
cd backend
uv run --locked python scripts/reconcile_groq_payload.py
uv run --locked python scripts/smoke_groq_generation.py --help
```

The Groq connectivity probe is `uv run --locked --env-file ../.env python scripts/smoke_groq_generation.py --live` from `backend/`; it is opt-in and never runs in the ordinary suite. The product direction is under review; the prior cloud-first, multimodal-after-frontend sequence is superseded as the primary roadmap assumption. See [architecture](docs/architecture.md) and [decisions](docs/decisions.md); those documents list proposals, not implemented dependencies or features.

### Phase 3C synthetic closeout

Jina v5 connectivity and selected Groq schemas were exercised live with synthetic inputs. GPT-OSS 120B produced cross-paper responses rejected by unchanged per-paper evidence validation. Qwen 3.8 27B produced atomic cross-paper claims and passed the later exact-key verifier for the saved synthetic claims; an earlier verifier response omitted required keys and correctly failed closed. Explicit supported, unsupported, and insufficient-evidence decisions passed. The live synthesis verification attempt in the 2c artifact was rejected, but that record lacks the HTTP status and exact provider cause. A later fresh Qwen synthesis and dependent verification both passed application validation: indoor consensus and outdoor shade/direct-sunlight contextual difference, with four individual claims supported. Its generated context note overstates other differences (dataset, metric, task, baseline, method/version, scope), which the current pipeline does not semantically verify. Offline fake-provider abstention tests confirm zero calls for pre-generation insufficiency; the planned live abstention check was not reached. These synthetic observations do not establish real-paper accuracy or broad model superiority. See the [Phase 3 handoff](docs/phase3-handoff.md) and the linked checkpoint records above.

Real-paper integration and preliminary evaluation (previously labeled Phase 3C.3 and 3C.4) remain incomplete and need rebaselining against the revised local-first product direction. The ordinary backend suite remains offline and credential-independent.

## Project layout

- `backend/`: one installable Python package, `src/scholarlens/`; migrated research primitives live in `core/`.
- `frontend/`: minimal browser shell; dedicated UI implementation follows later.
- `supabase/`: future migrations and service configuration.
- `evaluation/`: future migrated behavior tests and diagnostic fixtures.
- `docs/`: architecture, migration plan, and decisions.

Evaluation fixtures live in `evaluation/fixtures/`; scoring code is in the same backend package, outside the API path. See [architecture](docs/architecture.md), [migration](docs/migration.md), [test reconciliation](docs/v1-regression-inventory.md), [Phase 3 handoff](docs/phase3-handoff.md), [Jina adapter notes](docs/jina-embedding-adapter.md), [Groq adapter notes](docs/groq-generation-adapter.md), and [decisions](docs/decisions.md). V1 and V2 use separate local histories and intentionally share the [ScholarLens GitHub repository](https://github.com/TheQuantumPanda/scholarlens.git): `main` stays V1, while V2 feature work starts from `v2` and targets `v2` in pull requests.
