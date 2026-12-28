"""Durable local storage for Phase 6C.5b.1a no-evidence inference only."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scholarlens.core.evaluation_inference import EvaluationNoEvidenceAuthorization, EvaluationNoEvidenceRequest


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class EvaluationInferenceStore:
    """One SQLite attempt record is authoritative; WAL + guarded transactions serialize updates."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connect().close()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=FULL")
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS evaluation_operations(
          operation_id TEXT PRIMARY KEY, authorization_identity TEXT NOT NULL UNIQUE,
          authorization_json TEXT NOT NULL, consent_receipt_id TEXT NOT NULL UNIQUE,
          request_json TEXT NOT NULL,
          accounting_json TEXT NOT NULL, operation_state TEXT NOT NULL,
          created_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS evaluation_attempts(
          attempt_identity TEXT PRIMARY KEY, operation_id TEXT NOT NULL UNIQUE,
          request_identity TEXT NOT NULL, payload_identity TEXT NOT NULL,
          accounting_identity TEXT NOT NULL, provider_id TEXT NOT NULL,
          reserved_tokens INTEGER NOT NULL CHECK(reserved_tokens > 0),
          dispatched_at_utc TEXT NOT NULL, attempt_state TEXT NOT NULL,
          provider_usage_json TEXT, usage_status TEXT NOT NULL,
          response_json TEXT, failure_category TEXT,
          FOREIGN KEY(operation_id) REFERENCES evaluation_operations(operation_id)
        );
        CREATE TABLE IF NOT EXISTS evaluation_provider_cooldowns(
          provider_id TEXT PRIMARY KEY, cooldown_until_utc TEXT NOT NULL
        );
        """)
        return db

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def authorize(self, authorization: EvaluationNoEvidenceAuthorization,
                  request: EvaluationNoEvidenceRequest, accounting: object, *, receipt_id: str) -> None:
        authorization = EvaluationNoEvidenceAuthorization.model_validate(authorization.model_dump(mode="python"))
        request = EvaluationNoEvidenceRequest.model_validate(request.model_dump(mode="python"))
        if (authorization.task_contract_identity, authorization.request_identity,
            authorization.payload_identity) != (request.task_contract_identity, request.request_identity,
            request.payload_identity):
            raise ValueError("authorization does not bind the exact evaluation request")
        now = self._now()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("INSERT INTO evaluation_operations VALUES (?,?,?,?,?,?,?,?,?)", (
                    authorization.operation_id, authorization.identity,
                    _json({"authorization": authorization.model_dump(mode="json"), "receipt_id": receipt_id}),
                    receipt_id, _json(request.model_dump(mode="json")), _json(accounting), "authorized", now, now))
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def begin_attempt(self, *, operation_id: str, attempt_identity: str, provider_id: str,
                      accounting_identity: str, reserved_tokens: int, now_utc: datetime) -> None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT operation_state,request_json,authorization_json FROM evaluation_operations WHERE operation_id=?",
                    (operation_id,)).fetchone()
                if row is None or row["operation_state"] != "authorized":
                    raise PermissionError("evaluation operation is not dispatchable")
                request = json.loads(row["request_json"])
                authorization = json.loads(row["authorization_json"])["authorization"]
                if (request["request_identity"], request["payload_identity"], authorization["provider_id"],
                    authorization["accounting_identity"]) != (request["request_identity"],
                    request["payload_identity"], provider_id, accounting_identity):
                    raise PermissionError("attempt does not match durable evaluation authorization")
                if reserved_tokens > authorization["max_reserved_tokens"]:
                    raise PermissionError("attempt exceeds authorized evaluation token budget")
                db.execute("INSERT INTO evaluation_attempts VALUES (?,?,?,?,?,?,?,?,'in_flight','null','unavailable',NULL,NULL)",
                    (attempt_identity, operation_id, request["request_identity"], request["payload_identity"],
                     accounting_identity, provider_id, reserved_tokens, now_utc.astimezone(timezone.utc).isoformat()))
                db.execute("UPDATE evaluation_operations SET operation_state='in_flight',updated_at_utc=? WHERE operation_id=? AND operation_state='authorized'",
                    (now_utc.astimezone(timezone.utc).isoformat(), operation_id))
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def complete_attempt(self, attempt_identity: str, *, state: str, usage: object | None,
                         usage_status: str, response: object | None, failure_category: str | None,
                         cooldown_until_utc: datetime | None = None) -> None:
        if state not in {"completed", "provider_failed", "invalid_response", "unknown"}:
            raise ValueError("unsupported evaluation attempt outcome")
        now = self._now()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                cur = db.execute("UPDATE evaluation_attempts SET attempt_state=?,provider_usage_json=?,usage_status=?,response_json=?,failure_category=? WHERE attempt_identity=? AND attempt_state='in_flight'",
                    (state, None if usage is None else _json(usage), usage_status,
                     None if response is None else _json(response), failure_category, attempt_identity))
                if cur.rowcount != 1:
                    raise PermissionError("evaluation attempt is not in flight")
                operation = db.execute("SELECT operation_id,provider_id FROM evaluation_attempts WHERE attempt_identity=?",
                    (attempt_identity,)).fetchone()
                db.execute("UPDATE evaluation_operations SET operation_state=?,updated_at_utc=? WHERE operation_id=?",
                    (state, now, operation["operation_id"]))
                if cooldown_until_utc is not None:
                    db.execute("INSERT INTO evaluation_provider_cooldowns VALUES (?,?) ON CONFLICT(provider_id) DO UPDATE SET cooldown_until_utc=max(cooldown_until_utc,excluded.cooldown_until_utc)",
                        (operation["provider_id"], cooldown_until_utc.astimezone(timezone.utc).isoformat()))
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def recover_unknown(self) -> tuple[str, ...]:
        """An interrupted in-flight attempt is permanently unknown and never redispatched."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT attempt_identity,operation_id FROM evaluation_attempts WHERE attempt_state='in_flight'").fetchall()
            for row in rows:
                db.execute("UPDATE evaluation_attempts SET attempt_state='unknown',failure_category='interrupted_remote_outcome_unknown' WHERE attempt_identity=?",
                    (row["attempt_identity"],))
                db.execute("UPDATE evaluation_operations SET operation_state='unknown',updated_at_utc=? WHERE operation_id=?",
                    (self._now(), row["operation_id"]))
            db.commit()
        return tuple(row["attempt_identity"] for row in rows)

    def cancel_operation(self, operation_id: str) -> str:
        """Cancel pending work or record a request to stop work already in flight."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT operation_state FROM evaluation_operations WHERE operation_id=?",
                (operation_id,)).fetchone()
            if row is None:
                db.rollback()
                raise KeyError(operation_id)
            state = "cancelled" if row["operation_state"] == "authorized" else (
                "cancel_requested" if row["operation_state"] == "in_flight" else row["operation_state"])
            db.execute("UPDATE evaluation_operations SET operation_state=?,updated_at_utc=? WHERE operation_id=?",
                (state, self._now(), operation_id))
            db.commit()
        return state

    def get_operation(self, operation_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM evaluation_operations WHERE operation_id=?", (operation_id,)).fetchone()
        return None if row is None else dict(row)

    def attempts_for_operation(self, operation_id: str) -> tuple[dict[str, Any], ...]:
        """Return authoritative local attempt/accounting rows for experiment reporting."""
        with self._connect() as db:
            rows = db.execute("SELECT * FROM evaluation_attempts WHERE operation_id=? ORDER BY rowid",
                (operation_id,)).fetchall()
        return tuple(dict(row) for row in rows)

    def load_response(self, operation_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT response_json FROM evaluation_attempts WHERE operation_id=? AND attempt_state='completed'",
                (operation_id,)).fetchone()
        return None if row is None or row["response_json"] is None else json.loads(row["response_json"])

    def list_provider_events(self, provider_id: str) -> tuple[tuple[datetime, int, str], ...]:
        with self._connect() as db:
            rows = db.execute("SELECT dispatched_at_utc,reserved_tokens,attempt_identity FROM evaluation_attempts WHERE provider_id=?",
                (provider_id,)).fetchall()
        return tuple((datetime.fromisoformat(row["dispatched_at_utc"]), int(row["reserved_tokens"]),
                      f"evaluation:{row['attempt_identity']}") for row in rows)

    def provider_cooldowns(self) -> dict[str, datetime]:
        with self._connect() as db:
            rows = db.execute("SELECT provider_id,cooldown_until_utc FROM evaluation_provider_cooldowns").fetchall()
        return {row["provider_id"]: datetime.fromisoformat(row["cooldown_until_utc"]) for row in rows}
