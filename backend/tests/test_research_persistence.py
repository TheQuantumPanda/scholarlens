from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from scholarlens.adapters.groq import (GroqConfig, account_groq_request,
    groq_configuration_identity, prepare_groq_payload)
from scholarlens.core.accounting import AccountingPolicy, ModelCapabilityProfile
from scholarlens.core.inference import InferenceTransportMetadata, InferenceUsage
from scholarlens.core.research_scheduler import StagePermission, manifest_permissions
from scholarlens.storage.assets import AssetStore
from scholarlens.storage.database import SCHEMA_VERSION, SQLiteDatabase
from scholarlens.storage.research import (ResearchAuthorizationContract,
    ResearchAttemptContract, ResearchAttemptOutcome, ResearchCacheContract,
    ResearchOperationContract, ResearchOperationState, ResearchPersistence,
    ResearchResultContract, ResearchResultDependency, ResearchResultProvenance, ResearchStageContract,
    ResearchStageState, binary_safe_dumps, binary_safe_loads,
    deserialize_binary_record)
from scholarlens.core.accounting import accounting_identity
from scholarlens.storage.repository import LocalRepository, NotFoundError, PersistenceValidationError
from test_typed_research_inference import _prepared


NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def _repo(tmp_path):
    repository = LocalRepository(SQLiteDatabase(tmp_path / "state.sqlite"),
        AssetStore(tmp_path / "assets"))
    repository.initialize()
    repository.create_workspace("w")
    return repository


def _bundle(manifest, request, payload):
    profile = ModelCapabilityProfile(profile_id="synthetic", version="v1",
        model_id="qwen/qwen3.8-27b", supports_images=True, context_tokens=100000,
        max_completion_tokens=4096, max_payload_bytes=2_000_000, max_images=10,
        max_image_bytes=1_000_000, max_encoded_image_bytes=2_000_000)
    policy = AccountingPolicy(policy_id="synthetic", version="v1", text_chars_per_token=4,
        schema_chars_per_token=4, visual_tokens_per_image=500, framing_tokens_per_message=8)
    accounting = account_groq_request(request,
        GroqConfig(api_key="synthetic-key", model="qwen/qwen3.8-27b", max_completion_tokens=256,
            structured_output_mode="strict"), profile=profile, policy=policy)
    permission = StagePermission(stage="generate", provider_id="groq",
        model_configuration_identity=groq_configuration_identity(GroqConfig(api_key="synthetic-key",
            model="qwen/qwen3.8-27b", max_completion_tokens=256, structured_output_mode="strict")),
        capability_profile_identity=profile.identity, accounting_policy_identity=policy.identity,
        initial_request_identity=request.request_identity, initial_payload_identity=payload.payload_identity)
    evidence_ids, representation_ids, caption_ids = manifest_permissions(manifest, request.selected_aliases)
    authorization = ResearchAuthorizationContract.build(workspace_id="w", authorization_id="auth-1",
        purpose="synthetic test", paper_ids=manifest.scope.paper_ids,
        permitted_evidence_ids=evidence_ids, permitted_representations=representation_ids,
        permitted_caption_relationships=caption_ids, stages=(permission,),
        max_request_attempts=3, max_reserved_tokens=10000,
        consent_receipt_identity="a" * 64, issued_at_utc=NOW,
        expires_at_utc=NOW + timedelta(hours=1))
    operation = ResearchOperationContract.build(workspace_id="w", operation_id="op-1",
        authorization_id="auth-1", manifest_id=manifest.manifest_id, created_at_utc=NOW)
    state = ResearchOperationState(workspace_id="w", operation_id="op-1", state="authorized",
        request_attempts=0, reserved_tokens=0, state_version=1, updated_at_utc=NOW)
    stage = ResearchStageContract.build(workspace_id="w", operation_id="op-1", stage_id="generate",
        configuration_identity=permission.model_configuration_identity,
        capability_profile_identity=profile.identity, accounting_policy_identity=policy.identity,
        stage_permission=permission, created_at_utc=NOW)
    stage_state = ResearchStageState(workspace_id="w", operation_id="op-1", stage_id="generate",
        state="pending", state_version=1, updated_at_utc=NOW)
    return authorization, operation, state, stage, stage_state, accounting


def test_fresh_database_has_additive_v10_verified_and_continuity_schema(tmp_path):
    repository = _repo(tmp_path)
    with repository.database.connection() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION == 10
        names = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"evidence", "retrieval_indexes", "research_operations",
            "research_manifest_bindings", "research_results",
            "research_attempt_request_bindings", "research_result_provenance",
            "research_provider_window_events", "research_attempt_responses",
            "research_executor_lease", "research_provider_quota_events",
            "research_provider_cooldowns", "research_operation_source_status", "research_deletion_queue",
            "research_workflows", "research_workflow_reservations", "research_workflow_attempts",
            "research_workflow_results", "research_workflow_relationship_candidates",
            "research_workflow_candidate_outcomes", "research_workflow_finalizations",
            "evaluation_paired_stores", "evaluation_sidecar_checkpoints",
            "evaluation_attempt_ownership"} <= names


def test_v5_to_v6_migration_preserves_canonical_evidence(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    config = GroqConfig(api_key="synthetic-key", model="qwen/qwen3.8-27b",
        max_completion_tokens=256, structured_output_mode="strict")
    payload = prepare_groq_payload(request, config)
    auth, operation, state, stage, stage_state, accounting = _bundle(manifest, request, payload)
    persistence.save_operation_bundle(auth, operation, manifest, state)
    persistence.save_stage(stage, stage_state)
    persistence.save_prepared_request(operation_id="op-1", stage_id="generate", manifest=manifest,
        request=request, payload=payload, accounting=accounting, created_at_utc=NOW)
    attempt = ResearchAttemptContract(workspace_id="w", attempt_id="migrated-attempt", operation_id="op-1",
        stage_id="generate", attempt_number=1, request_identity=request.request_identity,
        payload_identity=payload.payload_identity, accounting_identity=accounting_identity(accounting),
        estimated_reserved_tokens=accounting.total_token_reservation, started_at_utc=NOW)
    persistence.save_attempt(attempt)
    local_result = ResearchResultContract.build(workspace_id="w", operation_id="op-1",
        stage_id="generate", manifest_id=manifest.manifest_id, transport_outcome="not_dispatched",
        application_validation="not_started", semantic_verification="pending", result={"local": "preserved"},
        created_at_utc=NOW)
    local_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=local_result.result_id,
        operation_id="op-1", stage_id="generate", kind="local", attempt_id=None)
    persistence.save_result_bundle(local_result, provenance=local_provenance)
    with repository.database.connection() as connection:
        before = connection.execute("SELECT workspace_id,snapshot_id,evidence_id,canonical_json FROM evidence").fetchall()
        assert before
    with repository.database.transaction() as connection:
        connection.execute("PRAGMA defer_foreign_keys=ON")
        for table in ("evaluation_paired_stores", "evaluation_sidecar_checkpoints", "evaluation_attempt_ownership"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        for table in ("research_workflow_finalizations", "research_workflow_results",
                "research_workflow_attempts", "research_workflow_relationship_candidates",
                "research_workflow_candidate_outcomes", "research_workflow_reservations", "research_workflows"):
            connection.execute(f"DROP TABLE {table}")
        connection.execute("DROP TABLE research_provider_window_events")
        connection.execute("DROP TABLE research_attempt_responses")
        for table in ("research_executor_lease", "research_provider_quota_events", "research_provider_cooldowns",
                      "research_operation_source_status", "research_deletion_queue"):
            connection.execute(f"DROP TABLE {table}")
        connection.execute("ALTER TABLE research_operation_state DROP COLUMN cancellation_requested")
        connection.execute("ALTER TABLE research_operation_state DROP COLUMN revocation_requested")
        for table in ("research_attempt_request_bindings", "research_result_provenance"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        connection.execute("DROP TABLE research_attempt_outcomes")
        connection.execute("DROP TABLE research_attempts")
        connection.execute("""CREATE TABLE research_attempts (
            workspace_id TEXT NOT NULL, attempt_id TEXT NOT NULL, operation_id TEXT NOT NULL, stage_id TEXT NOT NULL,
            attempt_number INTEGER NOT NULL CHECK(attempt_number>0), request_identity TEXT NOT NULL,
            payload_identity TEXT NOT NULL, accounting_identity TEXT NOT NULL,
            estimated_reserved_tokens INTEGER NOT NULL CHECK(estimated_reserved_tokens>0), started_at_utc TEXT NOT NULL,
            PRIMARY KEY(workspace_id,attempt_id), UNIQUE(workspace_id,operation_id,stage_id,attempt_number),
            FOREIGN KEY(workspace_id,operation_id) REFERENCES research_operations(workspace_id,operation_id) ON DELETE CASCADE,
            FOREIGN KEY(workspace_id,operation_id,stage_id) REFERENCES research_stages(workspace_id,operation_id,stage_id) ON DELETE CASCADE
        )""")
        connection.execute("""CREATE TABLE research_attempt_outcomes (
            workspace_id TEXT NOT NULL, attempt_id TEXT NOT NULL,
            outcome TEXT NOT NULL CHECK(outcome IN ('provider_rejected','rate_limited','response_unusable','succeeded','outcome_unknown')),
            provider_usage_json TEXT CHECK(provider_usage_json IS NULL OR json_valid(provider_usage_json)),
            transport_metadata_json TEXT CHECK(transport_metadata_json IS NULL OR json_valid(transport_metadata_json)),
            failure_category TEXT, completed_at_utc TEXT NOT NULL, PRIMARY KEY(workspace_id,attempt_id),
            FOREIGN KEY(workspace_id,attempt_id) REFERENCES research_attempts(workspace_id,attempt_id) ON DELETE CASCADE
        )""")
        connection.execute("CREATE TRIGGER research_attempts_immutable_update BEFORE UPDATE ON research_attempts "
            "BEGIN SELECT RAISE(ABORT,'immutable research record'); END")
        connection.execute("CREATE TRIGGER research_attempt_outcomes_immutable_update BEFORE UPDATE ON research_attempt_outcomes "
            "BEGIN SELECT RAISE(ABORT,'immutable research record'); END")
        connection.execute("INSERT INTO research_attempts VALUES (?,?,?,?,?,?,?,?,?,?)", (
            attempt.workspace_id, attempt.attempt_id, attempt.operation_id, attempt.stage_id,
            attempt.attempt_number, attempt.request_identity, attempt.payload_identity,
            attempt.accounting_identity, attempt.estimated_reserved_tokens,
            NOW.isoformat(timespec="microseconds").replace("+00:00", "Z")))
        for index in ("research_authorization_receipt_unique", "research_operation_authorization_unique",
                      "research_prepared_request_binding_unique"):
            connection.execute(f"DROP INDEX IF EXISTS {index}")
        for trigger in ("research_attempt_prepared_request_guard", "research_attempt_create_request_binding",
                        "research_attempt_binding_consistency", "research_result_provenance_attempt_guard",
                        "research_result_requires_provenance"):
            connection.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        connection.execute("PRAGMA user_version=5")
    repository.database.initialize()
    with repository.database.connection() as connection:
        after = connection.execute("SELECT workspace_id,snapshot_id,evidence_id,canonical_json FROM evidence").fetchall()
        assert [tuple(row) for row in after] == [tuple(row) for row in before]
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 10
        assert connection.execute("SELECT count(*) FROM retrieval_vectors").fetchone()[0] == 0
    migrated = ResearchPersistence(repository)
    assert migrated.load_attempt("w", attempt.attempt_id) == attempt
    assert migrated.load_result("w", local_result.result_id) == (local_result, local_provenance)


def test_v8_to_v9_migration_preserves_existing_research_records(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    config = GroqConfig(api_key="synthetic-key", model="qwen/qwen3.8-27b",
        max_completion_tokens=256, structured_output_mode="strict")
    payload = prepare_groq_payload(request, config)
    auth, operation, state, stage, stage_state, accounting = _bundle(manifest, request, payload)
    operation = ResearchOperationContract.build(workspace_id="w", operation_id=operation.operation_id,
        authorization_id=auth.authorization_id, manifest_id=None, created_at_utc=NOW)
    persistence.save_authorized_operation(auth, operation, state, ((stage, stage_state),))
    persistence.save_prepared_request(operation_id=operation.operation_id, stage_id=stage.stage_id,
        manifest=manifest, request=request, payload=payload, accounting=accounting, created_at_utc=NOW)
    result = ResearchResultContract.build(workspace_id="w", operation_id=operation.operation_id,
        stage_id=stage.stage_id, manifest_id=manifest.manifest_id, transport_outcome="not_dispatched",
        application_validation="not_started", semantic_verification="pending",
        result={"legacy_v8": "preserve"}, created_at_utc=NOW)
    provenance = ResearchResultProvenance.build(workspace_id="w", result_id=result.result_id,
        operation_id=operation.operation_id, stage_id=stage.stage_id, kind="local", attempt_id=None)
    persistence.save_result_bundle(result, provenance=provenance)
    with repository.database.transaction() as connection:
        for table in ("evaluation_paired_stores", "evaluation_sidecar_checkpoints", "evaluation_attempt_ownership"):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        for table in ("research_workflow_finalizations", "research_workflow_attempts",
                "research_workflow_results", "research_workflow_relationship_candidates",
                "research_workflow_candidate_outcomes", "research_workflow_reservations", "research_workflows"):
            connection.execute(f"DROP TABLE {table}")
        connection.execute("PRAGMA user_version=8")
    repository.database.initialize()
    migrated = ResearchPersistence(repository)
    assert migrated.load_result("w", result.result_id) == (result, provenance)
    assert migrated.load_operation_contract("w", operation.operation_id) == operation
    assert migrated.load_authorization("w", auth.authorization_id) == auth
    with repository.database.connection() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 10


def test_v9_to_v10_migration_preserves_existing_research_records(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    config = GroqConfig(api_key="synthetic-key", model="qwen/qwen3.8-27b",
        max_completion_tokens=256, structured_output_mode="strict")
    payload = prepare_groq_payload(request, config)
    auth, operation, state, stage, stage_state, accounting = _bundle(manifest, request, payload)
    operation = ResearchOperationContract.build(workspace_id="w", operation_id=operation.operation_id,
        authorization_id=auth.authorization_id, manifest_id=None, created_at_utc=NOW)
    persistence.save_authorized_operation(auth, operation, state, ((stage, stage_state),))
    persistence.save_prepared_request(operation_id=operation.operation_id, stage_id=stage.stage_id,
        manifest=manifest, request=request, payload=payload, accounting=accounting, created_at_utc=NOW)
    result = ResearchResultContract.build(workspace_id="w", operation_id=operation.operation_id,
        stage_id=stage.stage_id, manifest_id=manifest.manifest_id, transport_outcome="not_dispatched",
        application_validation="not_started", semantic_verification="pending",
        result={"legacy_v9": "preserve"}, created_at_utc=NOW)
    provenance = ResearchResultProvenance.build(workspace_id="w", result_id=result.result_id,
        operation_id=operation.operation_id, stage_id=stage.stage_id, kind="local", attempt_id=None)
    persistence.save_result_bundle(result, provenance=provenance)
    with repository.database.transaction() as connection:
        for table in ("evaluation_paired_stores", "evaluation_sidecar_checkpoints", "evaluation_attempt_ownership"):
            connection.execute(f"DROP TABLE {table}")
        connection.execute("PRAGMA user_version=9")
    repository.database.initialize()
    migrated = ResearchPersistence(repository)
    assert migrated.load_result("w", result.result_id) == (result, provenance)
    assert migrated.load_operation_contract("w", operation.operation_id) == operation
    assert migrated.load_authorization("w", auth.authorization_id) == auth
    with repository.database.connection() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 10
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"evaluation_paired_stores", "evaluation_sidecar_checkpoints", "evaluation_attempt_ownership"} <= names


@pytest.mark.parametrize("media_type", ["image/png", "image/jpeg"])
def test_manifest_typed_request_and_accounting_binary_round_trip(tmp_path, media_type):
    repository, manifest, request = _prepared(tmp_path, media_type)
    persistence = ResearchPersistence(repository)
    config = GroqConfig(api_key="synthetic-key", model="qwen/qwen3.8-27b",
        max_completion_tokens=256, structured_output_mode="strict")
    payload = prepare_groq_payload(request, config)
    authorization, operation, state, stage, stage_state, _accounting = _bundle(manifest, request, payload)
    persistence.save_operation_bundle(authorization, operation, manifest, state)
    persistence.save_stage(stage, stage_state)
    persistence.save_prepared_request(operation_id="op-1", stage_id="generate", manifest=manifest,
        request=request, payload=payload, accounting=_accounting, created_at_utc=NOW)

    restored_manifest = persistence.load_manifest("w", manifest.manifest_id)
    restored_request, restored_payload, restored_accounting = persistence.load_prepared_request(
        "w", "op-1", "generate", restored_manifest)
    assert restored_manifest.manifest_id == manifest.manifest_id
    assert restored_request.request_identity == request.request_identity
    assert restored_payload.body == payload.body
    assert restored_payload.payload_identity == payload.payload_identity
    assert restored_accounting.serialized_body == payload.body
    assert next(item for item in restored_manifest.representations if item.modality == "image").asset_bytes
    assert persistence.load_authorization("w", "auth-1") == authorization
    assert persistence.load_operation_contract("w", "op-1") == operation
    assert persistence.load_stage("w", "op-1", "generate") == (stage, stage_state)

    attempt = ResearchAttemptContract(workspace_id="w", attempt_id="attempt-1", operation_id="op-1",
        stage_id="generate", attempt_number=1, request_identity=request.request_identity,
        payload_identity=payload.payload_identity, accounting_identity=accounting_identity(_accounting),
        estimated_reserved_tokens=_accounting.total_token_reservation, started_at_utc=NOW)
    persistence.save_attempt(attempt)
    assert persistence.load_attempt("w", "attempt-1") == attempt
    with pytest.raises(sqlite3.IntegrityError):
        with repository.database.transaction() as connection:
            connection.execute("DELETE FROM research_attempt_request_bindings WHERE attempt_id='attempt-1'")
    outcome = ResearchAttemptOutcome(workspace_id="w", attempt_id="attempt-1", outcome="succeeded",
        provider_usage=InferenceUsage(prompt_tokens=7, completion_tokens=3, total_tokens=10),
        transport=InferenceTransportMetadata(provider_id="groq", model_id=config.model,
            http_status=200, rate_limit_headers=(("x-test", "value"),)), completed_at_utc=NOW)
    persistence.save_attempt_outcome(outcome)
    assert persistence.load_attempt_outcome("w", "attempt-1") == outcome

    result = ResearchResultContract.build(workspace_id="w", operation_id="op-1", stage_id="generate",
        manifest_id=manifest.manifest_id, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="unverified", result={"answer": "ok", "items": [1, 2]}, created_at_utc=NOW)
    result_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=result.result_id,
        operation_id="op-1", stage_id="generate", kind="inference_attempt", attempt_id="attempt-1")
    persistence.save_result_bundle(result, provenance=result_provenance)
    assert persistence.load_result("w", result.result_id) == (result, result_provenance)
    with pytest.raises(sqlite3.IntegrityError):
        with repository.database.transaction() as connection:
            connection.execute("DELETE FROM research_result_provenance WHERE result_id=?", (result.result_id,))
    local_result = ResearchResultContract.build(workspace_id="w", operation_id="op-1", stage_id="generate",
        manifest_id=manifest.manifest_id, transport_outcome="not_dispatched", application_validation="valid",
        semantic_verification="pending", result={"local": True}, created_at_utc=NOW)
    local_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=local_result.result_id,
        operation_id="op-1", stage_id="generate", kind="local", attempt_id=None)
    persistence.save_result_bundle(local_result, provenance=local_provenance)
    assert persistence.load_result("w", local_result.result_id) == (local_result, local_provenance)

    cache = ResearchCacheContract.build(workspace_id="w", configuration_identity="b" * 64,
        input_identity="c" * 64, cache={"reserved": {"$binary_base64": "not an encoding"},
            "bytes": b"cache", "ordered": ["a", "b"]}, created_at_utc=NOW,
        expires_at_utc=NOW + timedelta(minutes=5))
    persistence.save_cache(cache)
    assert persistence.load_cache("w", cache.cache_identity) == cache
    restored_authorization = deserialize_binary_record(binary_safe_dumps(authorization),
        ResearchAuthorizationContract)
    assert restored_authorization == authorization


def test_binary_safe_json_round_trip_preserves_bytes_and_rejects_malformed_records():
    fixture = b"\x89PNG\r\n\x1a\nreal-fixture-bytes"
    assert binary_safe_loads(binary_safe_dumps({"image": fixture})) == {"image": fixture}
    ordinary = {"$binary_base64": "dGVzdA==", "nested": [{"$research_datetime_v2": "ordinary"}]}
    assert binary_safe_loads(binary_safe_dumps(ordinary)) == ordinary
    with pytest.raises(PersistenceValidationError):
        binary_safe_loads('{"x":1,"x":2}')
    with pytest.raises(PersistenceValidationError):
        binary_safe_loads('{"image":{"$binary_base64":"%%%"}}')


def test_operations_reuse_identical_manifest_and_prevent_receipt_replay(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    payload = prepare_groq_payload(request, GroqConfig(api_key="synthetic-key",
        model="qwen/qwen3.8-27b", max_completion_tokens=256, structured_output_mode="strict"))
    auth, operation, state, _stage, _stage_state, _accounting = _bundle(manifest, request, payload)
    persistence.save_operation_bundle(auth, operation, manifest, state)
    with pytest.raises(sqlite3.IntegrityError):
        persistence.save_operation_bundle(auth, operation, manifest, state)
    second_auth_values = auth.model_dump(mode="python") | {"authorization_id": "auth-2",
        "authorization_identity": "0" * 64, "consent_receipt_identity": "d" * 64,
        "stages": auth.stages}
    second_auth = ResearchAuthorizationContract.build(**second_auth_values)
    second_operation = ResearchOperationContract.build(workspace_id="w", operation_id="op-2",
        authorization_id="auth-2", manifest_id=manifest.manifest_id, created_at_utc=NOW)
    second_state = ResearchOperationState(workspace_id="w", operation_id="op-2", state="authorized",
        request_attempts=0, reserved_tokens=0, state_version=1, updated_at_utc=NOW)
    persistence.save_operation_bundle(second_auth, second_operation, manifest, second_state)
    replay_auth = ResearchAuthorizationContract.build(**(second_auth_values | {
        "authorization_id": "auth-3", "authorization_identity": "0" * 64,
        "consent_receipt_identity": auth.consent_receipt_identity}))
    replay_operation = ResearchOperationContract.build(workspace_id="w", operation_id="op-3",
        authorization_id="auth-3", manifest_id=manifest.manifest_id, created_at_utc=NOW)
    replay_state = ResearchOperationState(workspace_id="w", operation_id="op-3", state="authorized",
        request_attempts=0, reserved_tokens=0, state_version=1, updated_at_utc=NOW)
    with pytest.raises(sqlite3.IntegrityError):
        persistence.save_operation_bundle(replay_auth, replay_operation, manifest, replay_state)
    with repository.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_authorizations").fetchone()[0] == 2
        assert connection.execute("SELECT count(*) FROM research_operations").fetchone()[0] == 2
        assert connection.execute("SELECT count(*) FROM research_manifests").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM research_manifest_bindings").fetchone()[0] == len(manifest.candidate_bindings)
    reused = ResearchOperationContract.build(workspace_id="w", operation_id="op-reuse-auth",
        authorization_id=auth.authorization_id, manifest_id=manifest.manifest_id, created_at_utc=NOW)
    with pytest.raises(sqlite3.IntegrityError):
        with repository.database.transaction() as connection:
            connection.execute("INSERT INTO research_operations VALUES (?,?,?,?,?,?,?,?)", (
                reused.workspace_id, reused.operation_id, reused.operation_identity, reused.contract_version,
                reused.authorization_id, reused.manifest_id, binary_safe_dumps(reused),
                NOW.isoformat(timespec="microseconds").replace("+00:00", "Z")))
    reused = ResearchOperationContract.build(workspace_id="w", operation_id="op-reuse-auth",
        authorization_id=auth.authorization_id, manifest_id=manifest.manifest_id, created_at_utc=NOW)
    with pytest.raises(sqlite3.IntegrityError):
        with repository.database.transaction() as connection:
            connection.execute("INSERT INTO research_operations VALUES (?,?,?,?,?,?,?,?)", (
                reused.workspace_id, reused.operation_id, reused.operation_identity, reused.contract_version,
                reused.authorization_id, reused.manifest_id, binary_safe_dumps(reused),
                NOW.isoformat(timespec="microseconds").replace("+00:00", "Z")))


def test_manifest_conflict_rolls_back_new_authorization(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    payload = prepare_groq_payload(request, GroqConfig(api_key="synthetic-key",
        model="qwen/qwen3.8-27b", max_completion_tokens=256, structured_output_mode="strict"))
    auth, operation, state, _stage, _stage_state, _accounting = _bundle(manifest, request, payload)
    persistence.save_operation_bundle(auth, operation, manifest, state)
    with repository.database.transaction() as connection:
        connection.execute("DROP TRIGGER research_manifests_immutable_update")
        connection.execute("UPDATE research_manifests SET manifest_json='{}' WHERE manifest_id=?",
            (manifest.manifest_id,))
    second_auth = ResearchAuthorizationContract.build(**(auth.model_dump(mode="python") | {
        "authorization_id": "auth-conflict", "authorization_identity": "0" * 64,
        "consent_receipt_identity": "e" * 64, "stages": auth.stages}))
    second_operation = ResearchOperationContract.build(workspace_id="w", operation_id="op-conflict",
        authorization_id=second_auth.authorization_id, manifest_id=manifest.manifest_id, created_at_utc=NOW)
    second_state = ResearchOperationState(workspace_id="w", operation_id="op-conflict", state="authorized",
        request_attempts=0, reserved_tokens=0, state_version=1, updated_at_utc=NOW)
    with pytest.raises(PersistenceValidationError):
        persistence.save_operation_bundle(second_auth, second_operation, manifest, second_state)
    with repository.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_authorizations").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM research_operations").fetchone()[0] == 1


def test_stage_permission_and_initial_state_are_checked_against_authorization(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    payload = prepare_groq_payload(request, GroqConfig(api_key="synthetic-key",
        model="qwen/qwen3.8-27b", max_completion_tokens=256, structured_output_mode="strict"))
    auth, operation, state, stage, stage_state, _accounting = _bundle(manifest, request, payload)
    invalid_state = state.model_copy(update={"state": "completed", "state_version": 2})
    with pytest.raises(PersistenceValidationError):
        persistence.save_operation_bundle(auth, operation, manifest, invalid_state)
    persistence.save_operation_bundle(auth, operation, manifest, state)
    unapproved_permission = stage.stage_permission.model_copy(update={"stage": "verify"})
    unapproved_stage = ResearchStageContract.build(workspace_id="w", operation_id="op-1",
        stage_id="verify", configuration_identity=stage.configuration_identity,
        capability_profile_identity=stage.capability_profile_identity,
        accounting_policy_identity=stage.accounting_policy_identity,
        stage_permission=unapproved_permission, created_at_utc=NOW)
    unapproved_state = ResearchStageState(workspace_id="w", operation_id="op-1", stage_id="verify",
        state="pending", state_version=1, updated_at_utc=NOW)
    with pytest.raises(PersistenceValidationError):
        persistence.save_stage(unapproved_stage, unapproved_state)
    with pytest.raises(PersistenceValidationError):
        persistence.save_stage(stage, stage_state.model_copy(update={"state": "completed"}))


def test_load_revalidates_authorization_and_stage_relational_metadata(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    payload = prepare_groq_payload(request, GroqConfig(api_key="synthetic-key",
        model="qwen/qwen3.8-27b", max_completion_tokens=256, structured_output_mode="strict"))
    auth, operation, state, stage, stage_state, _accounting = _bundle(manifest, request, payload)
    persistence.save_operation_bundle(auth, operation, manifest, state)
    persistence.save_stage(stage, stage_state)
    with repository.database.transaction() as connection:
        connection.execute("DROP TRIGGER research_authorizations_immutable_update")
        connection.execute("UPDATE research_authorizations SET authorization_identity=? WHERE authorization_id=?",
            ("f" * 64, auth.authorization_id))
    with pytest.raises(PersistenceValidationError):
        persistence.load_authorization("w", auth.authorization_id)
    with repository.database.transaction() as connection:
        connection.execute("DROP TRIGGER research_stages_immutable_update")
        connection.execute("UPDATE research_stages SET configuration_identity=? WHERE stage_id=?",
            ("e" * 64, stage.stage_id))
    with pytest.raises(PersistenceValidationError):
        persistence.load_stage("w", operation.operation_id, stage.stage_id)


def test_attempt_and_result_reject_unbound_identities(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    config = GroqConfig(api_key="synthetic-key", model="qwen/qwen3.8-27b",
        max_completion_tokens=256, structured_output_mode="strict")
    payload = prepare_groq_payload(request, config)
    auth, operation, state, stage, stage_state, accounting = _bundle(manifest, request, payload)
    persistence.save_operation_bundle(auth, operation, manifest, state)
    persistence.save_stage(stage, stage_state)
    persistence.save_prepared_request(operation_id="op-1", stage_id="generate", manifest=manifest,
        request=request, payload=payload, accounting=accounting, created_at_utc=NOW)
    invalid = ResearchAttemptContract(workspace_id="w", attempt_id="bad-attempt", operation_id="op-1",
        stage_id="generate", attempt_number=1, request_identity=request.request_identity,
        payload_identity="f" * 64, accounting_identity=accounting_identity(accounting),
        estimated_reserved_tokens=accounting.total_token_reservation, started_at_utc=NOW)
    with pytest.raises(PersistenceValidationError):
        persistence.save_attempt(invalid)
    result = ResearchResultContract.build(workspace_id="w", operation_id="op-1", stage_id="generate",
        manifest_id=manifest.manifest_id, transport_outcome="succeeded", application_validation="valid",
        semantic_verification="unverified", result={"answer": "ok"}, created_at_utc=NOW)
    missing_attempt = ResearchResultProvenance.build(workspace_id="w", result_id=result.result_id,
        operation_id="op-1", stage_id="generate", kind="inference_attempt", attempt_id="missing")
    with pytest.raises(PersistenceValidationError):
        persistence.save_result_bundle(result, provenance=missing_attempt)
    valid_attempt = ResearchAttemptContract(workspace_id="w", attempt_id="rejected-attempt", operation_id="op-1",
        stage_id="generate", attempt_number=1, request_identity=request.request_identity,
        payload_identity=payload.payload_identity, accounting_identity=accounting_identity(accounting),
        estimated_reserved_tokens=accounting.total_token_reservation, started_at_utc=NOW)
    persistence.save_attempt(valid_attempt)
    persistence.save_attempt_outcome(ResearchAttemptOutcome(workspace_id="w", attempt_id="rejected-attempt",
        outcome="provider_rejected", completed_at_utc=NOW))
    wrong_manifest_values = result.model_dump(mode="python") | {"manifest_id": "c" * 64}
    wrong_manifest_values.pop("result_id")
    wrong_manifest = ResearchResultContract.build(**wrong_manifest_values)
    wrong_manifest_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=wrong_manifest.result_id,
        operation_id="op-1", stage_id="generate", kind="inference_attempt", attempt_id="rejected-attempt")
    with pytest.raises(PersistenceValidationError, match="attempt"):
        persistence.save_result_bundle(wrong_manifest, provenance=wrong_manifest_provenance)
    wrong_outcome_values = result.model_dump(mode="python") | {"transport_outcome": "succeeded"}
    wrong_outcome_values.pop("result_id")
    wrong_outcome = ResearchResultContract.build(**wrong_outcome_values)
    wrong_outcome_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=wrong_outcome.result_id,
        operation_id="op-1", stage_id="generate", kind="inference_attempt", attempt_id="rejected-attempt")
    with pytest.raises(PersistenceValidationError, match="transport outcome"):
        persistence.save_result_bundle(wrong_outcome, provenance=wrong_outcome_provenance)


def test_result_dependencies_require_existing_eligible_exact_targets(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    payload = prepare_groq_payload(request, GroqConfig(api_key="synthetic-key", model="qwen/qwen3.8-27b",
        max_completion_tokens=256, structured_output_mode="strict"))
    auth, operation, state, stage, stage_state, _accounting = _bundle(manifest, request, payload)
    persistence.save_operation_bundle(auth, operation, manifest, state)
    persistence.save_stage(stage, stage_state)
    prerequisite = ResearchResultContract.build(workspace_id="w", operation_id="op-1", stage_id="generate",
        manifest_id=manifest.manifest_id, transport_outcome="not_dispatched", application_validation="valid",
        semantic_verification="not_requested", result={"local": "complete"}, created_at_utc=NOW)
    provenance = ResearchResultProvenance.build(workspace_id="w", result_id=prerequisite.result_id,
        operation_id="op-1", stage_id="generate", kind="local", attempt_id=None)
    persistence.save_result_bundle(prerequisite, provenance=provenance)
    parent = ResearchResultContract.build(workspace_id="w", operation_id="op-1", stage_id="generate",
        manifest_id=manifest.manifest_id, transport_outcome="not_dispatched", application_validation="valid",
        semantic_verification="not_requested", result={"parent": True}, created_at_utc=NOW)
    parent_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=parent.result_id,
        operation_id="op-1", stage_id="generate", kind="local", attempt_id=None)
    dependency = ResearchResultDependency.build(workspace_id="w", result_id=parent.result_id,
        dependency_number=0, dependency_kind="result", target_result_id=prerequisite.result_id)
    persistence.save_result_bundle(parent, (dependency,), provenance=parent_provenance)
    assert persistence.load_result("w", parent.result_id) == (parent, parent_provenance)
    missing_parent = ResearchResultContract.build(workspace_id="w", operation_id="op-1", stage_id="generate",
        manifest_id=manifest.manifest_id, transport_outcome="not_dispatched", application_validation="valid",
        semantic_verification="not_requested", result={"missing": True}, created_at_utc=NOW)
    missing_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=missing_parent.result_id,
        operation_id="op-1", stage_id="generate", kind="local", attempt_id=None)
    missing = ResearchResultDependency.build(workspace_id="w", result_id=missing_parent.result_id,
        dependency_number=0, dependency_kind="result", target_result_id="e" * 64)
    with pytest.raises(PersistenceValidationError, match="does not exist"):
        persistence.save_result_bundle(missing_parent, (missing,), provenance=missing_provenance)
    incomplete = ResearchResultContract.build(workspace_id="w", operation_id="op-1", stage_id="generate",
        manifest_id=manifest.manifest_id, transport_outcome="not_dispatched", application_validation="not_started",
        semantic_verification="pending", result={"partial": True}, created_at_utc=NOW)
    incomplete_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=incomplete.result_id,
        operation_id="op-1", stage_id="generate", kind="local", attempt_id=None)
    persistence.save_result_bundle(incomplete, provenance=incomplete_provenance)
    dependent = ResearchResultContract.build(workspace_id="w", operation_id="op-1", stage_id="generate",
        manifest_id=manifest.manifest_id, transport_outcome="not_dispatched", application_validation="valid",
        semantic_verification="not_requested", result={"depends": "incomplete"}, created_at_utc=NOW)
    dependent_provenance = ResearchResultProvenance.build(workspace_id="w", result_id=dependent.result_id,
        operation_id="op-1", stage_id="generate", kind="local", attempt_id=None)
    incomplete_dependency = ResearchResultDependency.build(workspace_id="w", result_id=dependent.result_id,
        dependency_number=0, dependency_kind="result", target_result_id=incomplete.result_id)
    with pytest.raises(PersistenceValidationError, match="incomplete or ineligible"):
        persistence.save_result_bundle(dependent, (incomplete_dependency,), provenance=dependent_provenance)


def test_cache_eligibility_binds_source_prompt_schema_and_configuration(tmp_path):
    repository, manifest, _request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    persistence.save_manifest(manifest, created_at_utc=NOW)
    source_snapshots = tuple(sorted({binding.candidate.snapshot_id for binding in manifest.candidate_bindings}))
    expected = {"workspace_id": "w", "configuration_identity": "a" * 64, "input_identity": "b" * 64,
        "workflow_identity": "c" * 64, "prompt_identity": "d" * 64, "schema_identity": "e" * 64,
        "source_snapshot_ids": source_snapshots, "manifest_ids": (manifest.manifest_id,), "index_ids": ()}
    cache = ResearchCacheContract.build(**expected, cache={"value": "cached"}, created_at_utc=NOW)
    persistence.save_cache(cache)
    assert persistence.eligible_cache(**expected, now_utc=NOW) == cache
    changed = expected | {"prompt_identity": "f" * 64}
    assert persistence.eligible_cache(**changed, now_utc=NOW) is None
    image = next(rep for rep in manifest.representations if rep.asset_id)
    with repository.database.connection() as connection:
        row = connection.execute("SELECT relative_path FROM assets WHERE workspace_id='w' AND asset_id=?",
            (image.asset_id,)).fetchone()
    repository.assets.resolve_relative(row["relative_path"]).unlink()
    assert persistence.eligible_cache(**expected, now_utc=NOW) is None
    with pytest.raises(NotFoundError):
        persistence.load_cache("w", cache.cache_identity)


def test_initial_attempt_insert_requires_matching_prepared_request_in_sqlite(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    payload = prepare_groq_payload(request, GroqConfig(api_key="synthetic-key",
        model="qwen/qwen3.8-27b", max_completion_tokens=256, structured_output_mode="strict"))
    auth, operation, state, stage, stage_state, accounting = _bundle(manifest, request, payload)
    persistence.save_operation_bundle(auth, operation, manifest, state)
    persistence.save_stage(stage, stage_state)
    forged = ResearchAttemptContract(workspace_id="w", attempt_id="sql-forged", operation_id="op-1",
        stage_id="generate", attempt_number=1, request_identity=request.request_identity,
        payload_identity="f" * 64, accounting_identity=accounting_identity(accounting),
        estimated_reserved_tokens=accounting.total_token_reservation, started_at_utc=NOW)
    with pytest.raises(sqlite3.IntegrityError):
        with repository.database.transaction() as connection:
            connection.execute("INSERT INTO research_attempts(workspace_id,attempt_id,operation_id,stage_id,attempt_number,"
                "request_identity,payload_identity,accounting_identity,estimated_reserved_tokens,started_at_utc,contract_version) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                forged.workspace_id, forged.attempt_id, forged.operation_id, forged.stage_id,
                forged.attempt_number, forged.request_identity, forged.payload_identity,
                forged.accounting_identity, forged.estimated_reserved_tokens,
                NOW.isoformat(timespec="microseconds").replace("+00:00", "Z"), forged.contract_version))


def test_expiry_is_rechecked_after_dispatch_database_lock_acquisition(tmp_path):
    repository, manifest, request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    payload = prepare_groq_payload(request, GroqConfig(api_key="synthetic-key", model="qwen/qwen3.8-27b",
        max_completion_tokens=256, structured_output_mode="strict"))
    auth, operation, state, stage, stage_state, accounting = _bundle(manifest, request, payload)
    persistence.save_operation_bundle(auth, operation, manifest, state)
    persistence.save_stage(stage, stage_state)
    attempt = ResearchAttemptContract(workspace_id="w", attempt_id="locked-expiry", operation_id="op-1",
        stage_id="generate", attempt_number=1, request_identity=request.request_identity,
        payload_identity=payload.payload_identity, accounting_identity=accounting_identity(accounting),
        estimated_reserved_tokens=accounting.total_token_reservation, started_at_utc=NOW)
    with pytest.raises(PersistenceValidationError, match="not eligible for dispatch"):
        persistence.checkpoint_dispatch_start(manifest=manifest, request=request, payload=payload,
            accounting=accounting, attempt=attempt, provider_id="groq", now_utc=NOW,
            current_utc=lambda: NOW + timedelta(hours=2), expected_operation_version=1,
            expected_stage_version=1, max_attempts=3, max_reserved_tokens=10_000,
            provider_window_seconds=60, provider_max_requests=5, provider_max_tokens=100_000)
    assert persistence.load_operation_state("w", "op-1").request_attempts == 0


def test_malformed_persisted_manifest_is_rejected(tmp_path):
    repository, manifest, _request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    persistence.save_manifest(manifest, created_at_utc=NOW)
    malformed = '{"storage_version":"wrong"}'
    import hashlib
    with repository.database.transaction() as connection:
        connection.execute("DROP TRIGGER research_manifests_immutable_update")
        connection.execute("UPDATE research_manifests SET manifest_json=?,content_sha256=? WHERE manifest_id=?",
            (malformed, hashlib.sha256(malformed.encode()).hexdigest(), manifest.manifest_id))
    with pytest.raises(PersistenceValidationError):
        persistence.load_manifest("w", manifest.manifest_id)


def test_manifest_bindings_enforce_authoritative_evidence_and_deletion_integrity(tmp_path):
    repository, manifest, _request = _prepared(tmp_path)
    persistence = ResearchPersistence(repository)
    persistence.save_manifest(manifest, created_at_utc=NOW)
    with repository.database.connection() as connection:
        binding = connection.execute("SELECT snapshot_id,evidence_id FROM research_manifest_bindings LIMIT 1").fetchone()
    with pytest.raises(sqlite3.IntegrityError):
        with repository.database.transaction() as connection:
            connection.execute("DELETE FROM evidence WHERE workspace_id='w' AND snapshot_id=? AND evidence_id=?",
                tuple(binding))
    with repository.database.transaction() as connection:
        connection.execute("DELETE FROM research_manifests WHERE workspace_id='w' AND manifest_id=?",
            (manifest.manifest_id,))
    with repository.database.connection() as connection:
        assert connection.execute("SELECT count(*) FROM research_manifest_bindings").fetchone()[0] == 0

