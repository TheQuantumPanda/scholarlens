"""HTTP entry point for the Phase 1 backend."""

from fastapi import FastAPI

app = FastAPI(title="ScholarLens V2")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
