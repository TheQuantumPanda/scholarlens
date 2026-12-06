# ScholarLens V2

Independent cloud-first successor to the ScholarLens V1 research prototype. Phase 2 core migration is complete through the offline evaluation foundation. Phase 3A added Jina text embeddings; Phase 3B adds Groq generation behind the existing async protocol. The core supports grounded question answering, structured paper analysis, comparison, cross-paper Q&A, verification, synthesis, and evidence resolution. Both adapters have been exercised with mocked HTTP. Live provider compatibility, research API routes, persistence, and authentication are not yet implemented or verified.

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

Local `.env` files may be created from `.env.example` when later phases need provider services. No credentials are needed now. Vite build output and local environments are ignored by Git.

Jina adapter configuration uses `JINA_API_KEY` only when the concrete adapter is constructed. Defaults and retry settings are documented in [Jina adapter notes](docs/jina-embedding-adapter.md). The ordinary backend suite remains offline and credential-independent. An optional live compatibility probe is prepared but was **not run**:

```sh
cd backend
uv run --locked python scripts/smoke_jina_embeddings.py --help
# After separate authorization and with JINA_API_KEY set in the process environment:
uv run --locked python scripts/smoke_jina_embeddings.py --live
```

Groq configuration uses `GROQ_API_KEY` only when `GroqClient` is constructed. Its default schema-aware policy keeps strict output for all current structured workflows, with one analysis-only provider-schema regex omission that core Pydantic still validates. See [Groq adapter notes](docs/groq-generation-adapter.md) for modes, settings, and live-compatibility limits. The offline payload comparison and help command need no credentials:

```sh
cd backend
uv run --locked python scripts/reconcile_groq_payload.py
uv run --locked python scripts/smoke_groq_generation.py --help
```

The `--live` Groq smoke command in the adapter notes is reserved for a separately authorized Phase 3C check. Neither smoke test runs in the ordinary suite.

## Project layout

- `backend/`: one installable Python package, `src/scholarlens/`; migrated research primitives live in `core/`.
- `frontend/`: minimal browser shell; dedicated UI implementation follows later.
- `supabase/`: future migrations and service configuration.
- `evaluation/`: future migrated behavior tests and diagnostic fixtures.
- `docs/`: architecture, migration plan, and decisions.

Evaluation fixtures live in `evaluation/fixtures/`; scoring code is in the same backend package, outside the API path. See [architecture](docs/architecture.md), [migration](docs/migration.md), [test reconciliation](docs/v1-regression-inventory.md), [Phase 3 handoff](docs/phase3-handoff.md), [Jina adapter notes](docs/jina-embedding-adapter.md), [Groq adapter notes](docs/groq-generation-adapter.md), and [decisions](docs/decisions.md). V1 and V2 use separate local histories and intentionally share the [ScholarLens GitHub repository](https://github.com/TheQuantumPanda/scholarlens.git): `main` stays V1, while V2 feature work starts from `v2` and targets `v2` in pull requests.
