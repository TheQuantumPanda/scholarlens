# ScholarLens V2

Independent cloud-first successor to the ScholarLens V1 research prototype. Phase 2 core migration is complete through the offline evaluation foundation. The core supports grounded question answering, structured paper analysis, comparison, cross-paper Q&A, verification, synthesis, and evidence resolution with injected fake providers. API research routes, persistence, authentication, and real provider connections are planned, not implemented.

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

## Project layout

- `backend/`: one installable Python package, `src/scholarlens/`; migrated research primitives live in `core/`.
- `frontend/`: minimal browser shell; dedicated UI implementation follows later.
- `supabase/`: future migrations and service configuration.
- `evaluation/`: future migrated behavior tests and diagnostic fixtures.
- `docs/`: architecture, migration plan, and decisions.

Evaluation fixtures live in `evaluation/fixtures/`; scoring code is in the same backend package, outside the API path. See [architecture](docs/architecture.md), [migration](docs/migration.md), [test reconciliation](docs/v1-regression-inventory.md), [Phase 3 handoff](docs/phase3-handoff.md), and [decisions](docs/decisions.md). The V1 source repository is recorded for traceability, but is not a V2 Git remote.
