"""Durable local storage for Phase 6C.5b.1a no-evidence inference only."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scholarlens.core.evaluation_inference import (
    EvaluationNoEvidenceAuthorization,
    EvaluationNoEvidenceRequest,
    PilotBudgetBinding,
    PilotBudgetConflictError,
    PilotBudgetExhaustedError,
    PilotBudgetSnapshot,
)


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _extract_usage_fields(usage: object | None, usage_status: str) -> tuple[int | None, int | None, int | None, str]:
    if usage_status != "provider_reported" or usage is None:
        return None, None, None, "unavailable"
    if not isinstance(usage, dict):
        if hasattr(usage, "model_dump"):
            usage = usage.model_dump(mode="python")
        else:
            return None, None, None, "unavailable"
    prompt_t = usage.get("prompt_tokens")
    comp_t = usage.get("completion_tokens")
    total_t = usage.get("total_tokens")
    if (
        any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (prompt_t, comp_t, total_t))
        or total_t != prompt_t + comp_t
    ):
        return None, None, None, "unavailable"
    return prompt_t, comp_t, total_t, "provider_reported"


def _map_outcome_to_charge_state(outcome: str) -> str:
    mapping = {
        "committed": "committed",
        "in_flight": "committed",
        "succeeded": "completed",
        "completed": "completed",
        "outcome_unknown": "unknown",
        "unknown": "unknown",
        "response_unusable": "invalid_response",
        "invalid_response": "invalid_response",
        "provider_rejected": "provider_failed",
        "rate_limited": "provider_failed",
        "provider_failed": "provider_failed",
    }
    if outcome not in mapping:
        raise ValueError(f"unsupported pilot budget charge outcome: {outcome}")
    return mapping[outcome]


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
          created_at_utc TEXT NOT NULL, updated_at_utc TEXT NOT NULL,
          experiment_id TEXT, budget_identity TEXT
        );
        CREATE TABLE IF NOT EXISTS evaluation_attempts(
          attempt_identity TEXT PRIMARY KEY, operation_id TEXT NOT NULL UNIQUE,
          request_identity TEXT NOT NULL, payload_identity TEXT NOT NULL,
          accounting_identity TEXT NOT NULL, provider_id TEXT NOT NULL,
          reserved_tokens INTEGER NOT NULL CHECK(reserved_tokens > 0),
          dispatched_at_utc TEXT NOT NULL, attempt_state TEXT NOT NULL,
          provider_usage_json TEXT, usage_status TEXT NOT NULL,
          response_json TEXT, failure_category TEXT,
          a_sequence INTEGER,
          FOREIGN KEY(operation_id) REFERENCES evaluation_operations(operation_id)
        );
        CREATE TABLE IF NOT EXISTS evaluation_provider_cooldowns(
          provider_id TEXT PRIMARY KEY, cooldown_until_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS evaluation_store_ownership(
          singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
          store_identity TEXT NOT NULL,
          experiment_id TEXT NOT NULL,
          budget_identity TEXT NOT NULL,
          a_sequence INTEGER NOT NULL DEFAULT 0 CHECK(a_sequence >= 0),
          created_at_utc TEXT NOT NULL,
          updated_at_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS evaluation_pilot_budgets(
          budget_identity TEXT PRIMARY KEY,
          experiment_id TEXT NOT NULL UNIQUE,
          benchmark_version TEXT NOT NULL,
          benchmark_fingerprints_digest TEXT NOT NULL,
          configuration_fingerprint TEXT NOT NULL,
          model_id TEXT NOT NULL,
          max_requests INTEGER NOT NULL CHECK(max_requests >= 1),
          max_reserved_tokens INTEGER NOT NULL CHECK(max_reserved_tokens >= 1),
          budget_label TEXT NOT NULL,
          synthetic INTEGER NOT NULL CHECK(synthetic IN (0, 1)),
          created_at_utc TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS evaluation_pilot_budget_charges(
          attempt_identity TEXT PRIMARY KEY,
          budget_identity TEXT NOT NULL,
          workspace_id TEXT NOT NULL,
          operation_id TEXT NOT NULL,
          stage_id TEXT NOT NULL,
          reserved_tokens INTEGER NOT NULL CHECK(reserved_tokens > 0),
          charge_state TEXT NOT NULL CHECK(charge_state IN ('committed', 'completed', 'provider_failed', 'invalid_response', 'unknown')),
          actual_input_tokens INTEGER,
          actual_output_tokens INTEGER,
          actual_total_tokens INTEGER,
          usage_status TEXT NOT NULL CHECK(usage_status IN ('unavailable', 'provider_reported')),
          created_at_utc TEXT NOT NULL,
          updated_at_utc TEXT NOT NULL,
          FOREIGN KEY(budget_identity) REFERENCES evaluation_pilot_budgets(budget_identity)
        );
        """)
        self._ensure_column(db, "evaluation_operations", "experiment_id", "TEXT")
        self._ensure_column(db, "evaluation_operations", "budget_identity", "TEXT")
        self._ensure_column(db, "evaluation_attempts", "a_sequence", "INTEGER")
        return db

    @staticmethod
    def _ensure_column(db: sqlite3.Connection, table: str, column: str, definition: str) -> None:
        cols = {row["name"] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}
        if column not in cols:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _snapshot_in_tx(db: sqlite3.Connection, budget_row: sqlite3.Row) -> PilotBudgetSnapshot:
        agg = db.execute(
            """
            SELECT
              count(*) AS committed_requests,
              coalesce(sum(reserved_tokens), 0) AS committed_reserved_tokens,
              coalesce(sum(CASE WHEN usage_status='provider_reported' THEN actual_input_tokens ELSE 0 END), 0) AS actual_in,
              coalesce(sum(CASE WHEN usage_status='provider_reported' THEN actual_output_tokens ELSE 0 END), 0) AS actual_out,
              coalesce(sum(CASE WHEN usage_status='provider_reported' THEN actual_total_tokens ELSE 0 END), 0) AS actual_total,
              coalesce(sum(CASE WHEN usage_status='provider_reported' THEN 1 ELSE 0 END), 0) AS reported_cnt,
              coalesce(sum(CASE WHEN usage_status='unavailable' THEN 1 ELSE 0 END), 0) AS unavailable_cnt,
              coalesce(sum(CASE WHEN charge_state='unknown' THEN 1 ELSE 0 END), 0) AS unknown_cnt,
              coalesce(sum(CASE WHEN charge_state='completed' THEN 1 ELSE 0 END), 0) AS completed_cnt,
              coalesce(sum(CASE WHEN charge_state IN ('provider_failed', 'invalid_response') THEN 1 ELSE 0 END), 0) AS failed_cnt,
              coalesce(sum(CASE WHEN charge_state='committed' THEN 1 ELSE 0 END), 0) AS in_flight_cnt
            FROM evaluation_pilot_budget_charges
            WHERE budget_identity=?
            """,
            (budget_row["budget_identity"],),
        ).fetchone()
        max_req = int(budget_row["max_requests"])
        max_tok = int(budget_row["max_reserved_tokens"])
        used_req = int(agg["committed_requests"])
        used_tok = int(agg["committed_reserved_tokens"])
        return PilotBudgetSnapshot(
            budget_identity=budget_row["budget_identity"],
            experiment_id=budget_row["experiment_id"],
            benchmark_version=budget_row["benchmark_version"],
            benchmark_fingerprints_digest=budget_row["benchmark_fingerprints_digest"],
            configuration_fingerprint=budget_row["configuration_fingerprint"],
            model_id=budget_row["model_id"],
            budget_label=budget_row["budget_label"],
            synthetic=bool(budget_row["synthetic"]),
            max_requests=max_req,
            max_reserved_tokens=max_tok,
            committed_requests=used_req,
            committed_reserved_tokens=used_tok,
            remaining_requests=max(0, max_req - used_req),
            remaining_reserved_tokens=max(0, max_tok - used_tok),
            known_actual_input_tokens=int(agg["actual_in"]),
            known_actual_output_tokens=int(agg["actual_out"]),
            known_actual_total_tokens=int(agg["actual_total"]),
            reported_usage_attempts=int(agg["reported_cnt"]),
            unavailable_usage_attempts=int(agg["unavailable_cnt"]),
            unknown_outcome_attempts=int(agg["unknown_cnt"]),
            completed_attempts=int(agg["completed_cnt"]),
            failed_attempts=int(agg["failed_cnt"]),
            in_flight_attempts=int(agg["in_flight_cnt"]),
        )

    def inspect_store_continuity(self) -> dict[str, Any]:
        """Return authoritative ownership, budget, attempt, and charge inventory from this sidecar."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                ownership_row = db.execute("SELECT * FROM evaluation_store_ownership WHERE singleton=1").fetchone()
                budget_rows = db.execute("SELECT * FROM evaluation_pilot_budgets").fetchall()
                op_rows = db.execute(
                    "SELECT operation_id,authorization_json,operation_state,experiment_id,budget_identity FROM evaluation_operations"
                ).fetchall()
                attempt_rows = db.execute(
                    """
                    SELECT a.attempt_identity,a.operation_id,a.reserved_tokens,a.attempt_state,a.a_sequence,
                           o.authorization_json,o.experiment_id,o.budget_identity
                    FROM evaluation_attempts a
                    JOIN evaluation_operations o USING(operation_id)
                    """
                ).fetchall()
                charge_rows = db.execute(
                    "SELECT attempt_identity,budget_identity,workspace_id,operation_id,stage_id,reserved_tokens,charge_state FROM evaluation_pilot_budget_charges"
                ).fetchall()
                db.commit()
            except BaseException:
                db.rollback()
                raise
        operations = []
        for row in op_rows:
            auth = json.loads(row["authorization_json"])["authorization"]
            operations.append(
                {
                    "operation_id": str(row["operation_id"]),
                    "operation_state": str(row["operation_state"]),
                    "experiment_id": row["experiment_id"] if row["experiment_id"] is not None else auth.get("experiment_id"),
                    "budget_identity": row["budget_identity"] if row["budget_identity"] is not None else auth.get("budget_identity"),
                    "workspace_id": str(auth["workspace_id"]),
                }
            )
        attempts = []
        for row in attempt_rows:
            auth = json.loads(row["authorization_json"])["authorization"]
            attempts.append(
                {
                    "attempt_identity": str(row["attempt_identity"]),
                    "operation_id": str(row["operation_id"]),
                    "reserved_tokens": int(row["reserved_tokens"]),
                    "attempt_state": str(row["attempt_state"]),
                    "a_sequence": None if row["a_sequence"] is None else int(row["a_sequence"]),
                    "experiment_id": row["experiment_id"] if row["experiment_id"] is not None else auth.get("experiment_id"),
                    "budget_identity": row["budget_identity"] if row["budget_identity"] is not None else auth.get("budget_identity"),
                    "workspace_id": str(auth["workspace_id"]),
                }
            )
        return {
            "ownership": None if ownership_row is None else dict(ownership_row),
            "budgets": tuple(dict(r) for r in budget_rows),
            "operations": tuple(operations),
            "attempts": tuple(attempts),
            "charges": tuple(dict(r) for r in charge_rows),
        }

    def initialize_pilot_ownership_and_budget(
        self,
        *,
        store_identity: str,
        binding: PilotBudgetBinding,
    ) -> PilotBudgetSnapshot:
        """Atomically initialize one experiment-owned sidecar store and its cumulative budget."""
        binding = PilotBudgetBinding.model_validate(binding.model_dump(mode="python"))
        now = self._now()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                if db.execute("SELECT 1 FROM evaluation_store_ownership").fetchone() is not None:
                    raise PilotBudgetConflictError("evaluation sidecar ownership is already initialized")
                if db.execute("SELECT 1 FROM evaluation_pilot_budgets").fetchone() is not None:
                    raise PilotBudgetConflictError("evaluation sidecar budget already exists")
                if (
                    db.execute("SELECT 1 FROM evaluation_operations").fetchone() is not None
                    or db.execute("SELECT 1 FROM evaluation_attempts").fetchone() is not None
                    or db.execute("SELECT 1 FROM evaluation_pilot_budget_charges").fetchone() is not None
                ):
                    raise PilotBudgetConflictError("existing unowned sidecar records prevent fresh pilot initialization")
                db.execute(
                    "INSERT INTO evaluation_store_ownership VALUES (1,?,?,?,0,?,?)",
                    (store_identity, binding.experiment_id, binding.budget_identity, now, now),
                )
                db.execute(
                    "INSERT INTO evaluation_pilot_budgets VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        binding.budget_identity,
                        binding.experiment_id,
                        binding.benchmark_version,
                        binding.benchmark_fingerprints_digest,
                        binding.configuration_fingerprint,
                        binding.model_id,
                        binding.max_requests,
                        binding.max_reserved_tokens,
                        binding.budget_label,
                        int(binding.synthetic),
                        now,
                    ),
                )
                row = db.execute(
                    "SELECT * FROM evaluation_pilot_budgets WHERE budget_identity=?",
                    (binding.budget_identity,),
                ).fetchone()
                snapshot = self._snapshot_in_tx(db, row)
                db.commit()
                return snapshot
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def _validate_ownership_in_tx(db: sqlite3.Connection, binding: PilotBudgetBinding, *, expected_store_identity: str | None = None) -> sqlite3.Row:
        owners = db.execute("SELECT * FROM evaluation_store_ownership").fetchall()
        if len(owners) != 1:
            raise PilotBudgetConflictError("evaluation sidecar ownership metadata is missing or ambiguous")
        owner = owners[0]
        if owner["experiment_id"] != binding.experiment_id or owner["budget_identity"] != binding.budget_identity:
            raise PilotBudgetConflictError("evaluation sidecar belongs to a different experiment or budget")
        if expected_store_identity is not None and owner["store_identity"] != expected_store_identity:
            raise PilotBudgetConflictError("evaluation sidecar store identity conflicts with paired application store")
        return owner

    def ensure_pilot_budget(self, binding: PilotBudgetBinding, *, expected_store_identity: str | None = None) -> PilotBudgetSnapshot:
        """Validate existing authoritative ownership and cumulative pilot budget binding."""
        binding = PilotBudgetBinding.model_validate(binding.model_dump(mode="python"))
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                self._validate_ownership_in_tx(db, binding, expected_store_identity=expected_store_identity)
                rows = db.execute("SELECT * FROM evaluation_pilot_budgets").fetchall()
                if len(rows) != 1:
                    raise PilotBudgetConflictError("evaluation sidecar budget record is missing or duplicated")
                row = rows[0]
                if (
                    row["budget_identity"] != binding.budget_identity
                    or row["experiment_id"] != binding.experiment_id
                    or row["benchmark_version"] != binding.benchmark_version
                    or row["benchmark_fingerprints_digest"] != binding.benchmark_fingerprints_digest
                    or row["configuration_fingerprint"] != binding.configuration_fingerprint
                    or row["model_id"] != binding.model_id
                    or int(row["max_requests"]) != binding.max_requests
                    or int(row["max_reserved_tokens"]) != binding.max_reserved_tokens
                    or row["budget_label"] != binding.budget_label
                    or bool(row["synthetic"]) != binding.synthetic
                ):
                    raise PilotBudgetConflictError(
                        "existing durable pilot budget differs; refusing silent reset, replacement, or expansion"
                    )
                snapshot = self._snapshot_in_tx(db, row)
                db.commit()
                return snapshot
            except BaseException:
                db.rollback()
                raise

    def pilot_budget_snapshot(self, budget_identity: str) -> PilotBudgetSnapshot:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM evaluation_pilot_budgets WHERE budget_identity=?",
                (budget_identity,),
            ).fetchone()
            if row is None:
                raise PilotBudgetConflictError("pilot budget binding was not found")
            return self._snapshot_in_tx(db, row)

    def check_pilot_budget_available(self, *, budget_identity: str, reserved_tokens: int) -> None:
        if reserved_tokens < 1:
            raise ValueError("reserved_tokens must be positive")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute(
                    "SELECT * FROM evaluation_pilot_budgets WHERE budget_identity=?",
                    (budget_identity,),
                ).fetchone()
                if row is None:
                    raise PilotBudgetConflictError("pilot budget binding was not found")
                snap = self._snapshot_in_tx(db, row)
                if snap.committed_requests + 1 > snap.max_requests:
                    raise PilotBudgetExhaustedError("cumulative pilot request budget exhausted")
                if snap.committed_reserved_tokens + reserved_tokens > snap.max_reserved_tokens:
                    raise PilotBudgetExhaustedError("cumulative pilot reserved-token budget exhausted")
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def reserve_pilot_budget_charge(
        self,
        *,
        budget_identity: str,
        attempt_identity: str,
        workspace_id: str,
        operation_id: str,
        stage_id: str,
        reserved_tokens: int,
        now_utc: datetime,
        charge_state: str = "committed",
    ) -> None:
        if reserved_tokens < 1:
            raise ValueError("reserved_tokens must be positive")
        mapped_state = _map_outcome_to_charge_state(charge_state)
        ts = now_utc.astimezone(timezone.utc).isoformat()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute(
                    "SELECT * FROM evaluation_pilot_budgets WHERE budget_identity=?",
                    (budget_identity,),
                ).fetchone()
                if row is None:
                    raise PilotBudgetConflictError("pilot budget binding was not found")
                existing = db.execute(
                    "SELECT * FROM evaluation_pilot_budget_charges WHERE attempt_identity=?",
                    (attempt_identity,),
                ).fetchone()
                if existing is not None:
                    if (
                        existing["budget_identity"],
                        existing["workspace_id"],
                        existing["operation_id"],
                        existing["stage_id"],
                        int(existing["reserved_tokens"]),
                    ) != (budget_identity, workspace_id, operation_id, stage_id, reserved_tokens):
                        raise PilotBudgetConflictError("attempt identity conflicts with existing pilot budget charge")
                    db.commit()
                    return
                snap = self._snapshot_in_tx(db, row)
                if snap.committed_requests + 1 > snap.max_requests:
                    raise PilotBudgetExhaustedError("cumulative pilot request budget exhausted")
                if snap.committed_reserved_tokens + reserved_tokens > snap.max_reserved_tokens:
                    raise PilotBudgetExhaustedError("cumulative pilot reserved-token budget exhausted")
                db.execute(
                    "INSERT INTO evaluation_pilot_budget_charges VALUES (?,?,?,?,?,?,?,NULL,NULL,NULL,'unavailable',?,?)",
                    (attempt_identity, budget_identity, workspace_id, operation_id, stage_id, reserved_tokens, mapped_state, ts, ts),
                )
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def record_pilot_budget_outcome(
        self,
        *,
        budget_identity: str,
        attempt_identity: str,
        outcome: str,
        usage: object | None,
        usage_status: str,
        now_utc: datetime,
    ) -> None:
        charge_state = _map_outcome_to_charge_state(outcome)
        in_t, out_t, tot_t, u_status = _extract_usage_fields(usage, usage_status)
        ts = now_utc.astimezone(timezone.utc).isoformat()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                existing = db.execute(
                    "SELECT * FROM evaluation_pilot_budget_charges WHERE attempt_identity=? AND budget_identity=?",
                    (attempt_identity, budget_identity),
                ).fetchone()
                if existing is None:
                    raise PilotBudgetConflictError("pilot budget charge missing for completed attempt")
                if existing["charge_state"] == charge_state and (
                    existing["actual_input_tokens"],
                    existing["actual_output_tokens"],
                    existing["actual_total_tokens"],
                    existing["usage_status"],
                ) == (in_t, out_t, tot_t, u_status):
                    db.commit()
                    return
                db.execute(
                    """
                    UPDATE evaluation_pilot_budget_charges
                    SET charge_state=?,actual_input_tokens=?,actual_output_tokens=?,actual_total_tokens=?,usage_status=?,updated_at_utc=?
                    WHERE attempt_identity=? AND budget_identity=?
                    """,
                    (charge_state, in_t, out_t, tot_t, u_status, ts, attempt_identity, budget_identity),
                )
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def reconcile_pilot_budget_attempts(
        self,
        *,
        budget_identity: str,
        repository_attempts: Sequence[dict[str, Any]],
        now_utc: datetime,
    ) -> PilotBudgetSnapshot:
        """Idempotently reconcile owned A and B/C/D attempt records into the pilot budget."""
        ts = now_utc.astimezone(timezone.utc).isoformat()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                budget_row = db.execute(
                    "SELECT * FROM evaluation_pilot_budgets WHERE budget_identity=?",
                    (budget_identity,),
                ).fetchone()
                if budget_row is None:
                    raise PilotBudgetConflictError("pilot budget binding was not found")
                owner = db.execute("SELECT * FROM evaluation_store_ownership WHERE singleton=1").fetchone()
                if (
                    owner is None
                    or owner["experiment_id"] != budget_row["experiment_id"]
                    or owner["budget_identity"] != budget_identity
                ):
                    raise PilotBudgetConflictError("evaluation sidecar ownership does not match pilot budget")
                expected_exp = str(budget_row["experiment_id"])

                # Validate ownership of ALL operations in the sidecar first
                for op_row in db.execute(
                    "SELECT operation_id,authorization_json,experiment_id,budget_identity FROM evaluation_operations"
                ).fetchall():
                    auth = json.loads(op_row["authorization_json"])["authorization"]
                    op_exp = op_row["experiment_id"] if op_row["experiment_id"] is not None else auth.get("experiment_id")
                    op_bud = op_row["budget_identity"] if op_row["budget_identity"] is not None else auth.get("budget_identity")
                    if op_exp != expected_exp or op_bud != budget_identity:
                        raise PilotBudgetConflictError("evaluation sidecar contains unowned or foreign-experiment operation")

                # 1. Reconcile owned evaluation_attempts (Configuration A)
                eval_rows = db.execute(
                    """
                    SELECT a.attempt_identity,a.operation_id,a.reserved_tokens,a.attempt_state,
                           a.provider_usage_json,a.usage_status,a.a_sequence,
                           o.authorization_json,o.experiment_id,o.budget_identity
                    FROM evaluation_attempts a
                    JOIN evaluation_operations o USING(operation_id)
                    """
                ).fetchall()
                for erow in eval_rows:
                    auth = json.loads(erow["authorization_json"])["authorization"]
                    op_exp = erow["experiment_id"] if erow["experiment_id"] is not None else auth.get("experiment_id")
                    op_bud = erow["budget_identity"] if erow["budget_identity"] is not None else auth.get("budget_identity")
                    if op_exp != expected_exp or op_bud != budget_identity:
                        raise PilotBudgetConflictError("evaluation sidecar contains unowned or foreign-experiment attempt")
                    workspace_id = auth["workspace_id"]
                    charge_state = _map_outcome_to_charge_state(erow["attempt_state"])
                    usage = json.loads(erow["provider_usage_json"]) if erow["provider_usage_json"] else None
                    in_t, out_t, tot_t, u_status = _extract_usage_fields(usage, erow["usage_status"])
                    self._upsert_reconciled_charge_in_tx(
                        db,
                        budget_identity=budget_identity,
                        attempt_identity=erow["attempt_identity"],
                        workspace_id=workspace_id,
                        operation_id=erow["operation_id"],
                        stage_id="generation",
                        reserved_tokens=int(erow["reserved_tokens"]),
                        charge_state=charge_state,
                        in_t=in_t,
                        out_t=out_t,
                        tot_t=tot_t,
                        u_status=u_status,
                        ts=ts,
                    )
                # 2. Reconcile owned research_attempts + outcomes (Configurations B/C/D)
                for item in repository_attempts:
                    if item.get("experiment_id") != expected_exp or item.get("budget_identity") != budget_identity:
                        raise PilotBudgetConflictError("repository attempt ownership does not match pilot budget")
                    outcome_name = item.get("outcome") or "outcome_unknown"
                    charge_state = _map_outcome_to_charge_state(outcome_name)
                    usage = item.get("provider_usage")
                    u_status_in = "provider_reported" if usage is not None else "unavailable"
                    in_t, out_t, tot_t, u_status = _extract_usage_fields(usage, u_status_in)
                    self._upsert_reconciled_charge_in_tx(
                        db,
                        budget_identity=budget_identity,
                        attempt_identity=item["attempt_id"],
                        workspace_id=item["workspace_id"],
                        operation_id=item["operation_id"],
                        stage_id=item["stage_id"],
                        reserved_tokens=int(item["estimated_reserved_tokens"]),
                        charge_state=charge_state,
                        in_t=in_t,
                        out_t=out_t,
                        tot_t=tot_t,
                        u_status=u_status,
                        ts=ts,
                    )
                snapshot = self._snapshot_in_tx(db, budget_row)
                db.commit()
                return snapshot
            except BaseException:
                db.rollback()
                raise

    @staticmethod
    def _upsert_reconciled_charge_in_tx(
        db: sqlite3.Connection,
        *,
        budget_identity: str,
        attempt_identity: str,
        workspace_id: str,
        operation_id: str,
        stage_id: str,
        reserved_tokens: int,
        charge_state: str,
        in_t: int | None,
        out_t: int | None,
        tot_t: int | None,
        u_status: str,
        ts: str,
    ) -> None:
        existing = db.execute(
            "SELECT * FROM evaluation_pilot_budget_charges WHERE attempt_identity=?",
            (attempt_identity,),
        ).fetchone()
        if existing is None:
            db.execute(
                "INSERT INTO evaluation_pilot_budget_charges VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    attempt_identity,
                    budget_identity,
                    workspace_id,
                    operation_id,
                    stage_id,
                    reserved_tokens,
                    charge_state,
                    in_t,
                    out_t,
                    tot_t,
                    u_status,
                    ts,
                    ts,
                ),
            )
            return
        if (
            existing["budget_identity"],
            existing["workspace_id"],
            existing["operation_id"],
            existing["stage_id"],
            int(existing["reserved_tokens"]),
        ) != (budget_identity, workspace_id, operation_id, stage_id, reserved_tokens):
            raise PilotBudgetConflictError("reconciled attempt conflicts with durable pilot budget charge")
        if (
            existing["charge_state"] != charge_state
            or (
                existing["actual_input_tokens"],
                existing["actual_output_tokens"],
                existing["actual_total_tokens"],
                existing["usage_status"],
            )
            != (in_t, out_t, tot_t, u_status)
        ):
            db.execute(
                """
                UPDATE evaluation_pilot_budget_charges
                SET charge_state=?,actual_input_tokens=?,actual_output_tokens=?,actual_total_tokens=?,usage_status=?,updated_at_utc=?
                WHERE attempt_identity=?
                """,
                (charge_state, in_t, out_t, tot_t, u_status, ts, attempt_identity),
            )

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
                owner = db.execute("SELECT experiment_id,budget_identity FROM evaluation_store_ownership WHERE singleton=1").fetchone()
                if owner is not None:
                    if authorization.experiment_id != owner["experiment_id"] or authorization.budget_identity != owner["budget_identity"]:
                        raise PilotBudgetConflictError("evaluation authorization does not match authoritative sidecar experiment ownership")
                db.execute("INSERT INTO evaluation_operations VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                    authorization.operation_id, authorization.identity,
                    _json({"authorization": authorization.model_dump(mode="json"), "receipt_id": receipt_id}),
                    receipt_id, _json(request.model_dump(mode="json")), _json(accounting), "authorized", now, now,
                    authorization.experiment_id, authorization.budget_identity))
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def begin_attempt(self, *, operation_id: str, attempt_identity: str, provider_id: str,
                      accounting_identity: str, reserved_tokens: int, now_utc: datetime,
                      budget_identity: str | None = None, workspace_id: str | None = None) -> int | None:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute("SELECT operation_state,request_json,authorization_json,experiment_id,budget_identity FROM evaluation_operations WHERE operation_id=?",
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
                a_sequence: int | None = None
                if budget_identity is not None:
                    budget_row = db.execute(
                        "SELECT * FROM evaluation_pilot_budgets WHERE budget_identity=?",
                        (budget_identity,),
                    ).fetchone()
                    if budget_row is None:
                        raise PilotBudgetConflictError("pilot budget binding was not found")
                    owner = db.execute("SELECT * FROM evaluation_store_ownership WHERE singleton=1").fetchone()
                    if (
                        owner is None
                        or owner["experiment_id"] != budget_row["experiment_id"]
                        or owner["budget_identity"] != budget_identity
                    ):
                        raise PilotBudgetConflictError("evaluation sidecar ownership does not match pilot budget")
                    op_exp = row["experiment_id"] if row["experiment_id"] is not None else authorization.get("experiment_id")
                    op_bud = row["budget_identity"] if row["budget_identity"] is not None else authorization.get("budget_identity")
                    if op_exp != owner["experiment_id"] or op_bud != budget_identity:
                        raise PilotBudgetConflictError("evaluation operation does not belong to authoritative pilot experiment")
                    snap = self._snapshot_in_tx(db, budget_row)
                    if snap.committed_requests + 1 > snap.max_requests:
                        raise PilotBudgetExhaustedError("cumulative pilot request budget exhausted")
                    if snap.committed_reserved_tokens + reserved_tokens > snap.max_reserved_tokens:
                        raise PilotBudgetExhaustedError("cumulative pilot reserved-token budget exhausted")
                    a_sequence = int(owner["a_sequence"]) + 1
                ts = now_utc.astimezone(timezone.utc).isoformat()
                db.execute("INSERT INTO evaluation_attempts VALUES (?,?,?,?,?,?,?,?,'in_flight','null','unavailable',NULL,NULL,?)",
                    (attempt_identity, operation_id, request["request_identity"], request["payload_identity"],
                     accounting_identity, provider_id, reserved_tokens, ts, a_sequence))
                db.execute("UPDATE evaluation_operations SET operation_state='in_flight',updated_at_utc=? WHERE operation_id=? AND operation_state='authorized'",
                    (ts, operation_id))
                if budget_identity is not None:
                    db.execute(
                        "UPDATE evaluation_store_ownership SET a_sequence=?,updated_at_utc=? WHERE singleton=1",
                        (a_sequence, ts),
                    )
                    ws = authorization["workspace_id"] if workspace_id is None else workspace_id
                    db.execute(
                        "INSERT INTO evaluation_pilot_budget_charges VALUES (?,?,?,?,?,?,'committed',NULL,NULL,NULL,'unavailable',?,?)",
                        (attempt_identity, budget_identity, ws, operation_id, "generation", reserved_tokens, ts, ts),
                    )
                db.commit()
                return a_sequence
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
                in_t, out_t, tot_t, u_status = _extract_usage_fields(usage, usage_status)
                db.execute(
                    """
                    UPDATE evaluation_pilot_budget_charges
                    SET charge_state=?,actual_input_tokens=?,actual_output_tokens=?,actual_total_tokens=?,usage_status=?,updated_at_utc=?
                    WHERE attempt_identity=?
                    """,
                    (_map_outcome_to_charge_state(state), in_t, out_t, tot_t, u_status, now, attempt_identity),
                )
                if cooldown_until_utc is not None:
                    db.execute("INSERT INTO evaluation_provider_cooldowns VALUES (?,?) ON CONFLICT(provider_id) DO UPDATE SET cooldown_until_utc=max(cooldown_until_utc,excluded.cooldown_until_utc)",
                        (operation["provider_id"], cooldown_until_utc.astimezone(timezone.utc).isoformat()))
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def recover_unknown(self) -> tuple[str, ...]:
        """An interrupted in-flight attempt is permanently unknown and never redispatched."""
        now = self._now()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT attempt_identity,operation_id FROM evaluation_attempts WHERE attempt_state='in_flight'").fetchall()
            for row in rows:
                db.execute("UPDATE evaluation_attempts SET attempt_state='unknown',failure_category='interrupted_remote_outcome_unknown' WHERE attempt_identity=?",
                    (row["attempt_identity"],))
                db.execute("UPDATE evaluation_operations SET operation_state='unknown',updated_at_utc=? WHERE operation_id=?",
                    (now, row["operation_id"]))
                db.execute(
                    "UPDATE evaluation_pilot_budget_charges SET charge_state='unknown',updated_at_utc=? WHERE attempt_identity=? AND charge_state='committed'",
                    (now, row["attempt_identity"]),
                )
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
