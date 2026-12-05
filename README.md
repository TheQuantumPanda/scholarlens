# ScholarLens V2

Independent cloud-first successor to the ScholarLens V1 research prototype. Phase 2D adds cross-paper Q&A, claim verification, consensus/disagreement synthesis, and evidence resolution to the migrated core. These workflows run with injected fake providers in offline tests; API research routes, persistence, authentication, and real provider connections are planned, not implemented.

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

See [architecture](docs/architecture.md), [migration](docs/migration.md), and [decisions](docs/decisions.md). The V1 source repository is recorded for traceability, but is not a V2 Git remote.
