"""Isolated Phase 4A.1 offline harness tests; no provider requests are made."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from pathlib import Path
import sys

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import phase4a1_multimodal as probe


class FakeClock:
    def __init__(self):
        self.value = 0.0
        self.sleeps = []

    def now(self):
        return self.value

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.value += seconds


def valid_response(experiment_id: str) -> str:
    if experiment_id == "visual":
        return ("Identifier: R7K4\n"
                "Object 1: count=1; color=orange; shape=triangle; position=left\n"
                "Object 2: count=1; color=blue; shape=circle; position=center\n"
                "Object 3: count=1; color=green; shape=square; position=right\n"
                "Evidence: IMG-E1")
    if experiment_id == "chart":
        values = {"BASELINE": [10, 9, 8, 7], "CALIBRATED": [9, 7, 5, 4]}
        return json.dumps({
            "axis_labels": {"x": "TRIAL", "y": "MEAN POSITION ERROR (MM)"},
            "axis_label_kind": "exact_text",
            "series": [{"label": label, "label_kind": "exact_text", "observations": [
                {"x_label": str(index), "value": value, "value_kind": "visual_estimate", "evidence_id": "FIG-E2"}
                for index, value in enumerate(points, 1)]} for label, points in values.items()],
            "evidence_ids": ["FIG-E2"],
            "interpretation": {"axis_labels": "exact_text", "legend_labels": "exact_text", "plotted_values": "visual_estimate"},
        })
    if experiment_id == "conflict":
        return json.dumps({
            "visual_observations": [
                {"series": "CONTROL", "values_mm": [8, 8, 8, 8], "evidence_id": "FIG-E3"},
                {"series": "TREATMENT", "values_mm": [5, 5, 5, 5], "evidence_id": "FIG-E3"},
            ],
            "text_assertion": {"control_value_mm": 5, "treatment_value_mm": 8, "evidence_id": "TXT-E3"},
            "conflict_detected": True,
            "reconciliation": "The sources conflict; no reconciliation is justified",
            "scientific_conclusion": "none",
        })
    statuses = {
        "C01": ("INSUFFICIENT_EVIDENCE", ["FIG-E4"]),
        "C02": ("SUPPORTED", ["FIG-E4"]),
        "C03": ("INSUFFICIENT_EVIDENCE", []),
        "C04": ("UNSUPPORTED", ["FIG-E4"]),
    }
    return json.dumps({"decisions": {
        key: {"status": status, "reason": "The figure provides only the stated trial-scoped visual evidence.", "evidence_ids": refs}
        for key, (status, refs) in statuses.items()
    }})


def envelope(experiment_id: str, content: str, **overrides):
    body = {"model": probe.MODEL, "choices": [{"finish_reason": "stop", "message": {"content": content}}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60}}
    body.update(overrides)
    return httpx.Response(200, json=body, headers={
        "x-request-id": f"mock-{experiment_id}",
        "x-ratelimit-limit-tokens": "8000",
        "x-ratelimit-remaining-tokens": "8000",
        "x-ratelimit-reset-tokens": "60s",
    })


def synthetic_historical_artifact(tmp_path, monkeypatch, *, e3_raw=None, requests=None):
    source = tmp_path / "synthetic-phase4a1-live.json"
    if requests is None:
        e3_raw = e3_raw or valid_response("conflict").replace('"CONTROL"', '"Control"').replace(
            '"TREATMENT"', '"Treatment"')
        requests = [{"experiment": "conflict", "status": "application_validation_failed",
                     "application_validation": "failed", "validation_error": "conflict_visual_series_mismatch",
                     "raw_response": e3_raw}]
    source.write_text(json.dumps({"run_id": "synthetic-historical", "requests": requests}), encoding="utf-8")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(probe, "HISTORICAL_ARTIFACT_SHA256", digest)
    return source, digest


def test_offline_default_is_a_zero_request_plan(capsys):
    assert probe.main([]) == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["mode"] == "offline_plan_only"
    assert planned["live_requests"] == 0
    assert [item["completion_ceiling"] for item in planned["experiments"]] == [256, 512, 768, 1024]
    assert planned["aggregate_completion_allocation"] == 2560
    assert planned["aggregate_planned_reservation"] == 18944
    assert planned["hard_aggregate_reservation_ceiling"] == 20000
    assert all(item["response_mode"] == "plain_text" if item["experiment"] == "visual"
               else item["response_mode"] == "strict_json_schema" for item in planned["experiments"])


def test_live_requires_two_explicit_gates_and_offline_does_not_construct_client(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    monkeypatch.setattr(probe.httpx, "AsyncClient", lambda **_: pytest.fail("offline path constructed a client"))
    with pytest.raises(SystemExit):
        probe.main(["--live"])
    with pytest.raises(probe.ProbeError, match="authorization_or_quota_confirmation_required"):
        asyncio.run(probe.run_live(api_key="test-only", output=Path("unused.json")))
    with pytest.raises(SystemExit):
        probe.main(["--live", "--authorize-live"])
    assert probe.main([]) == 0


def test_fixture_gold_is_not_in_visual_prompt_or_schema_metadata():
    manifest = probe._read_manifest()
    plan = probe.make_plan()
    visual = next(item for item in plan["experiments"] if item["experiment"] == "visual")
    assert "R7K4" not in visual["prompt_content"]
    assert "R7K4" not in json.dumps(visual["response_schema"])
    assert "visual.png" not in visual["prompt_content"]
    assert manifest["ground_truth"]["E1"]["identifier"] == "R7K4"
    assert manifest["fixture_set"] == "phase4a1-synthetic-v2"
    assert manifest["ground_truth"]["E4"]["claim_keys"] == ["C01", "C02", "C03", "C04"]
    for key, claim in manifest["ground_truth"]["E4"]["claims"].items():
        assert claim in probe.PROMPTS["verification"]
        assert key in probe.SCHEMAS["verification"]["properties"]["decisions"]["properties"]
    assert all(status in {"SUPPORTED", "UNSUPPORTED", "INSUFFICIENT_EVIDENCE"}
               for status in (item["status"] for item in manifest["ground_truth"]["E4"]["expected"].values()))
    assert set(probe.VERIFICATION_CLAIMS) == {"C01", "C02", "C03", "C04"}
    verification_schema = json.dumps(probe.SCHEMAS["verification"])
    assert "description" not in verification_schema
    assert all(claim not in verification_schema for claim in manifest["ground_truth"]["E4"]["claims"].values())


@pytest.mark.parametrize("raw", [
    '{"a":1,"a":2}',
    '{"decisions":{"supported":{"status":"SUPPORTED","status":"CONTRADICTED"}}}',
])
def test_duplicate_raw_json_keys_fail_closed(raw):
    with pytest.raises(probe.ProbeError, match="duplicate_json_key"):
        probe.parse_json_no_duplicates(raw)


def test_strict_local_schema_validation_rejects_incomplete_and_extra_keys():
    schema = probe.SCHEMAS["verification"]
    valid = json.loads(valid_response("verification"))
    probe.validate_schema(valid, schema)
    del valid["decisions"]["C03"]
    with pytest.raises(probe.ProbeError, match="schema_keys"):
        probe.validate_schema(valid, schema)
    valid = json.loads(valid_response("verification"))
    valid["unexpected"] = True
    with pytest.raises(probe.ProbeError, match="schema_keys"):
        probe.validate_schema(valid, schema)


def test_gold_validation_checks_all_four_expected_semantic_workflows():
    manifest = probe._read_manifest()
    assert probe._evaluate("visual", valid_response("visual"), manifest)["checks"]
    chart = probe._parse_structured(valid_response("chart"), probe.SCHEMAS["chart"])
    assert probe._evaluate("chart", chart, manifest)["checks"]["both_series_within_0_5_mm"]
    conflict = probe._parse_structured(valid_response("conflict"), probe.SCHEMAS["conflict"])
    assert probe._evaluate("conflict", conflict, manifest)["checks"]["conflict_detected_without_reconciliation"]
    verification = probe._parse_structured(valid_response("verification"), probe.SCHEMAS["verification"])
    assert probe._evaluate("verification", verification, manifest)["checks"]["all_four_exact_keys_once"]


def test_e3_normalizes_only_series_matching_and_keeps_returned_labels():
    manifest = probe._read_manifest()
    raw = valid_response("conflict").replace('"CONTROL"', '"Control"').replace(
        '"TREATMENT"', '"Treatment"')
    parsed = probe._parse_structured(raw, probe.SCHEMAS["conflict"])
    result = probe._evaluate("conflict", parsed, manifest)
    assert [item["series"] for item in parsed["visual_observations"]] == ["Control", "Treatment"]
    assert result["checks"]["visual_values_match"]
    assert {item["evidence_id"] for item in result["resolved_evidence"]} == {"FIG-E3", "TXT-E3"}

    duplicate = json.loads(raw)
    duplicate["visual_observations"][1]["series"] = "cOnTrOl"
    with pytest.raises(probe.ProbeError, match="conflict_visual_series_mismatch"):
        probe._evaluate("conflict", duplicate, manifest)
    unknown = json.loads(raw)
    unknown["visual_observations"][0]["series"] = "Experimental"
    with pytest.raises(probe.ProbeError, match="conflict_visual_series_mismatch"):
        probe._evaluate("conflict", unknown, manifest)
    wrong_value = json.loads(raw)
    wrong_value["visual_observations"][0]["values_mm"][0] = 7
    with pytest.raises(probe.ProbeError, match="conflict_visual_values_mismatch"):
        probe._evaluate("conflict", wrong_value, manifest)


def test_e2_label_transcription_stays_case_sensitive():
    manifest = probe._read_manifest()
    chart = json.loads(valid_response("chart"))
    chart["series"][0]["label"] = "baseline"
    with pytest.raises(probe.ProbeError, match="chart_series_mismatch"):
        probe._evaluate("chart", chart, manifest)


def test_offline_e3_replay_writes_separate_auditable_artifact(tmp_path, monkeypatch):
    output_root = tmp_path / "artifacts"
    source, digest = synthetic_historical_artifact(tmp_path, monkeypatch)
    monkeypatch.setattr(probe, "HISTORICAL_ARTIFACT", source)
    path = probe.replay_historical_e3(output=output_root / "replay.json", artifact_root=output_root)
    replay = json.loads(path.read_text())
    assert replay["source_artifact_sha256"] == digest
    assert replay["original_status"] == "application_validation_failed"
    assert replay["original_validation_error"] == "conflict_visual_series_mismatch"
    assert replay["corrected_application_validation"] == "passed"
    assert [item["series"] for item in replay["parsed_response"]["visual_observations"]] == ["Control", "Treatment"]
    assert replay["validation"]["resolved_evidence"]
    with pytest.raises(probe.ProbeError, match="output_already_exists"):
        probe.replay_historical_e3(output=path, artifact_root=output_root)


def test_e4_offline_plan_preserves_prompt_schema_and_reserves_5120(capsys):
    assert probe.main(["--continue-e4-only"]) == 0
    plan = json.loads(capsys.readouterr().out)
    experiment = next(item for item in probe.EXPERIMENTS if item["id"] == "verification")
    assert plan["live_requests"] == 0 and plan["maximum_attempts"] == 1
    assert plan["plan"]["request"]["message"]["content_parts"][0]["text"] == probe.PROMPTS["verification"]
    assert plan["plan"]["request"]["response_format"]["json_schema"]["schema"] == probe.SCHEMAS["verification"]
    assert plan["plan"]["completion_ceiling"] == experiment["completion"] == 1024
    assert plan["plan"]["total_reserved_tokens"] == 5120


def test_e4_continuation_requires_all_confirmations_before_client_construction(tmp_path):
    constructed = []
    async def run():
        with pytest.raises(probe.ProbeError, match="e4_continuation_confirmations_required"):
            await probe.run_e4_continuation(api_key="synthetic-key", output=tmp_path / "e4.json",
                                            artifact_root=tmp_path,
                                            client_factory=lambda: constructed.append(True))
    asyncio.run(run())
    assert constructed == []
    assert not (tmp_path / "e4.json").exists()


def test_e4_continuation_dispatches_at_most_one_request_and_rejects_existing_output(tmp_path, monkeypatch):
    manifest = probe._read_manifest()
    output_root = tmp_path / "artifacts"
    output_root.mkdir()
    existing = output_root / "old.json"
    existing.write_text("historical")
    constructed = []
    confirmations = dict(authorized=True, quota_confirmed=True,
                         no_competing_workloads_confirmed=True, original_artifact_confirmed=True,
                         e4_not_previously_attempted_confirmed=True)
    original_artifact, original_digest = synthetic_historical_artifact(
        tmp_path, monkeypatch, requests=[{"experiment": "visual"}, {"experiment": "chart"},
                                         {"experiment": "conflict"}])
    async def rejected_output():
        with pytest.raises(probe.ProbeError, match="output_already_exists"):
            await probe.run_e4_continuation(api_key="synthetic-key", output=existing,
                                            artifact_root=output_root,
                                            original_artifact=original_artifact,
                                            expected_original_sha256=original_digest,
                                            client_factory=lambda: constructed.append(True), **confirmations)
    asyncio.run(rejected_output())
    assert constructed == [] and existing.read_text() == "historical"

    calls = []
    async def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        assert payload["messages"][0]["content"][0]["text"] == probe.PROMPTS["verification"]
        return envelope("verification", valid_response("verification"))
    transport = httpx.MockTransport(handler)
    factory = lambda: httpx.AsyncClient(transport=transport)
    async def run():
        return await probe.run_e4_continuation(api_key="synthetic-key", output=output_root / "e4.json",
                                               artifact_root=output_root, client_factory=factory,
                                               original_artifact=original_artifact,
                                               expected_original_sha256=original_digest,
                                               now=FakeClock().now, sleep=FakeClock().sleep, **confirmations)
    path = asyncio.run(run())
    artifact = json.loads(path.read_text())
    assert len(calls) == artifact["live_attempts"] == 1
    assert [record["experiment"] for record in artifact["requests"]] == ["verification"]
    assert artifact["requests"][0]["reserved_tokens"] == 5120
    assert artifact["requests"][0]["application_validation"] == "passed"


@pytest.mark.parametrize(("failure", "request_status", "run_status", "error"), [
    ("provider_rejected", "provider_rejected", "stopped_on_provider_failure", "provider_http_rejected"),
    ("transport", "transport_failure", "stopped_on_transport_failure", "provider_transport_failure"),
    ("timeout", "transport_failure", "stopped_on_transport_failure", "provider_transport_failure"),
    ("invalid_provider", "invalid_provider_response", "stopped_on_invalid_response", "provider_invalid_envelope"),
    ("missing_usage", "invalid_usage", "stopped_on_invalid_usage", "provider_invalid_usage"),
    ("invalid_usage", "invalid_usage", "stopped_on_invalid_usage", "provider_invalid_usage"),
    ("over_budget", "usage_exceeded_reservation", "stopped_on_usage_exceeded_reservation",
     "provider_usage_exceeded_reservation"),
    ("quota", "invalid_quota_metadata", "stopped_on_invalid_quota_metadata", "missing_rate_limit_metadata"),
    ("quota_invalid", "invalid_quota_metadata", "stopped_on_invalid_quota_metadata", "invalid_rate_limit_metadata"),
    ("schema", "structural_validation_failed", "stopped_on_schema_validation", "schema_keys"),
    ("semantic", "application_validation_failed", "stopped_on_application_validation",
     "verification_status_mismatch:C01"),
])
def test_e4_continuation_failure_statuses_preserve_evidence_and_never_retry(
        tmp_path, monkeypatch, failure, request_status, run_status, error):
    output_root = tmp_path / "artifacts"
    original_artifact, original_digest = synthetic_historical_artifact(
        tmp_path, monkeypatch, requests=[{"experiment": "visual"}, {"experiment": "chart"},
                                         {"experiment": "conflict"}])
    output = output_root / f"{failure}.json"
    confirmations = dict(authorized=True, quota_confirmed=True,
                         no_competing_workloads_confirmed=True, original_artifact_confirmed=True,
                         e4_not_previously_attempted_confirmed=True)
    raw = valid_response("verification")
    if failure == "schema":
        schema_invalid = json.loads(raw)
        del schema_invalid["decisions"]["C04"]
        raw = json.dumps(schema_invalid)
    elif failure == "semantic":
        semantic_invalid = json.loads(raw)
        semantic_invalid["decisions"]["C01"]["status"] = "SUPPORTED"
        raw = json.dumps(semantic_invalid)

    calls = []
    async def handler(_request):
        calls.append(1)
        if failure == "provider_rejected":
            return httpx.Response(429, json={"error": {"code": "rate_limited",
                                                          "message": "do not persist this body"}},
                                  headers={"x-request-id": "mock-rejected"})
        if failure == "transport":
            raise httpx.ConnectError("synthetic transport detail")
        if failure == "timeout":
            raise httpx.ReadTimeout("synthetic timeout detail")
        if failure == "invalid_provider":
            return envelope("verification", raw, choices=[])
        if failure in {"missing_usage", "invalid_usage", "over_budget"}:
            usage = None if failure == "missing_usage" else (
                {"prompt_tokens": True, "completion_tokens": 20, "total_tokens": 21}
                if failure == "invalid_usage" else
                {"prompt_tokens": 4097, "completion_tokens": 1024, "total_tokens": 5121})
            return envelope("verification", raw, usage=usage)
        if failure in {"quota", "quota_invalid"}:
            headers = {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "8000"}
            if failure == "quota_invalid":
                headers["x-ratelimit-reset-tokens"] = "not-a-duration"
            return httpx.Response(200, json={"model": probe.MODEL,
                "choices": [{"finish_reason": "stop", "message": {"content": raw}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60}},
                headers=headers)
        return envelope("verification", raw)

    factory = lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False)
    async def run():
        with pytest.raises(probe.ProbeError, match=error.replace(":", ":")):
            await probe.run_e4_continuation(
                api_key="synthetic-key", output=output, artifact_root=output_root,
                original_artifact=original_artifact, expected_original_sha256=original_digest,
                client_factory=factory, now=FakeClock().now, sleep=FakeClock().sleep, **confirmations)
    asyncio.run(run())

    artifact = json.loads(output.read_text())
    request = artifact["requests"][0]
    assert len(calls) == artifact["live_attempts"] == 1
    assert artifact["automatic_retries"] == 0
    assert artifact["status"] == run_status
    assert artifact["error"] == error or artifact["error"].startswith(error + ":")
    assert request["status"] == request_status
    assert artifact["workflow_elapsed_seconds"] >= 0
    if failure in {"transport", "timeout"}:
        assert request["latency_seconds"] >= 0
        assert request["diagnostics"]["category"] == ("timeout" if failure == "timeout" else "network_error")
    if failure == "provider_rejected":
        assert request["diagnostics"]["provider_code"] == "rate_limited"
        assert "do not persist this body" not in output.read_text()
    if failure not in {"provider_rejected", "transport", "timeout", "invalid_provider"}:
        assert request["raw_response"] == raw
        assert request["latency_seconds"] >= 0
    if failure == "semantic":
        assert request["parsed_response"]["decisions"]["C01"]["status"] == "SUPPORTED"


def test_reproduced_semantic_failures_are_rejected_or_marked_for_manual_review():
    manifest = probe._read_manifest()
    invented = valid_response("visual").replace(
        "Object 3: count=1; color=green; shape=square; position=right",
        "Object 3: count=2; color=purple; shape=triangle; position=right",
    )
    with pytest.raises(probe.ProbeError, match="visual_semantic_mismatch"):
        probe._evaluate("visual", invented, manifest)
    appended_hallucination = valid_response("visual") + "\nObject 4: count=2; color=purple; shape=triangle; position=center"
    with pytest.raises(probe.ProbeError, match="visual_format_invalid"):
        probe._evaluate("visual", appended_hallucination, manifest)

    chart = json.loads(valid_response("chart"))
    chart["interpretation"]["plotted_values"] = "all_exact"
    with pytest.raises(probe.ProbeError, match="schema_enum"):
        probe.validate_schema(chart, probe.SCHEMAS["chart"])
    chart = json.loads(valid_response("chart"))
    chart["note"] = "All plotted values are exact and not estimates."
    with pytest.raises(probe.ProbeError, match="schema_keys"):
        probe.validate_schema(chart, probe.SCHEMAS["chart"])

    conflict = json.loads(valid_response("conflict"))
    conflict["text_assertion"]["control_value_mm"] = 8
    conflict["text_assertion"]["treatment_value_mm"] = 5
    with pytest.raises(probe.ProbeError, match="conflict_attribution_or_detection_failed"):
        probe._evaluate("conflict", conflict, manifest)

    verification = json.loads(valid_response("verification"))
    verification["decisions"]["C02"]["reason"] = "The figure shows 9 mm."
    result = probe._evaluate("verification", verification, manifest)
    assert result["checks"]["reason_semantics"] == "pending_manual_review"
    assert result["reasons_for_manual_review"]["C02"] == "The figure shows 9 mm."
    assert result["checks"].get("reason_semantics_verified") is not True


@pytest.mark.parametrize("usage", [
    None,
    {"prompt_tokens": 10, "completion_tokens": 2},
    {"prompt_tokens": True, "completion_tokens": 2, "total_tokens": 3},
    {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 99},
])
def test_invalid_usage_is_not_accepted(usage):
    expected = "provider_usage_exceeded_reservation" if usage and usage.get("total_tokens") == 99 else "provider_invalid_usage"
    with pytest.raises(probe.ProbeError, match=expected):
        probe._validate_usage(usage, completion_ceiling=256, request_reservation=4352,
                              aggregate_before={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})


def test_usage_must_fit_per_request_and_aggregate_reservations():
    empty = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    with pytest.raises(probe.ProbeError, match="exceeded_reservation"):
        probe._validate_usage({"prompt_tokens": 4000, "completion_tokens": 300, "total_tokens": 4300},
                              completion_ceiling=256, request_reservation=4352, aggregate_before=empty)
    prior = {"prompt_tokens": 17000, "completion_tokens": 2500, "total_tokens": 19500}
    with pytest.raises(probe.ProbeError, match="aggregate_usage_exceeded"):
        probe._validate_usage({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                              completion_ceiling=256, request_reservation=4352, aggregate_before=prior)


def test_wrong_paper_or_unknown_evidence_reference_is_rejected():
    manifest = probe._read_manifest()
    chart = json.loads(valid_response("chart"))
    chart["series"][0]["observations"][0]["evidence_id"] = "TXT-E3"
    with pytest.raises(probe.ProbeError, match="unknown_or_wrong_scope"):
        probe._evaluate("chart", chart, manifest)


def test_safe_output_rejects_existing_alias_traversal_and_symlink(tmp_path):
    root = tmp_path / "artifacts"
    root.mkdir()
    existing = root / "already.json"
    existing.write_bytes(b"historical")
    with pytest.raises(probe.ProbeError, match="output_already_exists"):
        probe.validate_output_path(existing, artifact_root=root)
    assert existing.read_bytes() == b"historical"
    with pytest.raises(probe.ProbeError, match="unsafe_output_path"):
        probe.validate_output_path(Path("../outside.json"), artifact_root=root)
    alias_root = tmp_path / "alias-root"
    alias_root.mkdir()
    source = probe.FIXTURE_ROOT / "visual.png"
    with pytest.raises(probe.ProbeError, match="output_aliases_input"):
        probe.validate_output_path(source, artifact_root=source.parent, forbidden_paths=[source])
    symlink = root / "linked.json"
    symlink.symlink_to(existing)
    with pytest.raises(probe.ProbeError, match="symlink_output_path"):
        probe.validate_output_path(symlink, artifact_root=root)


@pytest.mark.parametrize("guard", ["MAX_RAW_IMAGE_BYTES", "MAX_REQUEST_BYTES", "TEXT_SCHEMA_TOKEN_RESERVATION"])
def test_request_image_and_text_budget_guards_run_before_client_construction(tmp_path, monkeypatch, guard):
    monkeypatch.setattr(probe, guard, 1)
    constructed = []
    async def run():
        with pytest.raises(probe.ProbeError):
            await probe.run_live(authorized=True, quota_confirmed=True, no_competing_workloads_confirmed=True, api_key="synthetic-key", output=tmp_path / "artifacts" / "guard.json",
                                 artifact_root=tmp_path / "artifacts",
                                 client_factory=lambda: constructed.append(True))
    asyncio.run(run())
    assert constructed == []
    assert not (tmp_path / "artifacts" / "guard.json").exists()


def test_probe_pacer_enforces_61_seconds_and_stops_before_deadline(tmp_path):
    clock = FakeClock()
    pacer = probe.ProbePacer(now=clock.now, sleep=clock.sleep)
    async def normal():
        assert await pacer.before_dispatch(4352) == 0
        assert await pacer.before_dispatch(4608) == 61
    asyncio.run(normal())
    assert clock.sleeps == [61]

    near_deadline = FakeClock()
    pacer = probe.ProbePacer(now=near_deadline.now, sleep=near_deadline.sleep)
    asyncio.run(pacer.before_dispatch(4352))
    near_deadline.value = probe.RUN_DEADLINE_SECONDS - 10
    async def deadline():
        await pacer.observe(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "1000",
            "x-ratelimit-reset-tokens": "20s",
        }))
        with pytest.raises(probe.ProbeError, match="deadline_would_be_exceeded"):
            await pacer.before_dispatch(4608)
    asyncio.run(deadline())
    assert near_deadline.sleeps == []


def test_probe_pacer_keeps_minimum_gap_and_fails_closed_on_unconfirmed_quota():
    clock = FakeClock()
    pacer = probe.ProbePacer(now=clock.now, sleep=clock.sleep)
    async def insufficient():
        await pacer.before_dispatch(4352)
        await pacer.observe(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "1000",
            "x-ratelimit-reset-tokens": "10s",
        }))
        clock.value = 12
        with pytest.raises(probe.ProbeError, match="headroom_unconfirmed_after_reset"):
            await pacer.before_dispatch(4608)
    asyncio.run(insufficient())
    assert clock.sleeps == [49.0]

    malformed = probe.ProbePacer(now=clock.now, sleep=clock.sleep)
    async def invalid():
        with pytest.raises(probe.ProbeError, match="invalid_rate_limit_metadata"):
            await malformed.observe(httpx.Response(200, headers={
                "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "5000",
                "x-ratelimit-reset-tokens": "not-a-duration",
            }))
    asyncio.run(invalid())

    partial_clock = FakeClock()
    partial = probe.ProbePacer(now=partial_clock.now, sleep=partial_clock.sleep)
    async def missing_headers():
        with pytest.raises(probe.ProbeError, match="missing_rate_limit_metadata"):
            await partial.observe(httpx.Response(200, headers={
                "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "6000",
            }))
    asyncio.run(missing_headers())

    malformed_remaining = probe.ProbePacer(now=partial_clock.now, sleep=partial_clock.sleep)
    async def invalid_remaining():
        with pytest.raises(probe.ProbeError, match="invalid_rate_limit_metadata"):
            await malformed_remaining.observe(httpx.Response(200, headers={
                "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "9000",
                    "x-ratelimit-reset-tokens": "60s",
            }))
    asyncio.run(invalid_remaining())


def test_pacer_enforces_gap_after_expired_reset_and_retains_lower_provider_limit():
    clock = FakeClock()
    pacer = probe.ProbePacer(now=clock.now, sleep=clock.sleep)
    async def expired_but_sufficient():
        await pacer.before_dispatch(4352)
        await pacer.observe(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "7000",
            "x-ratelimit-reset-tokens": "10s",
        }))
        clock.value = 12
        assert await pacer.before_dispatch(4608) == 49
    asyncio.run(expired_but_sufficient())
    assert clock.sleeps == [49]

    lower_clock = FakeClock()
    lower = probe.ProbePacer(now=lower_clock.now, sleep=lower_clock.sleep)
    async def provider_limit_is_sticky():
        await lower.before_dispatch(4352)
        await lower.observe(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "6400", "x-ratelimit-remaining-tokens": "6400",
            "x-ratelimit-reset-tokens": "10s",
        }))
        lower_clock.value = 61
        with pytest.raises(probe.ProbeError, match="exceeds_current_provider_limit"):
            await lower.before_dispatch(5120)
    asyncio.run(provider_limit_is_sticky())
    assert lower.effective_provider_limit == 6400


def test_pacer_requires_all_critical_metadata_after_success():
    for headers in (
        {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "6000"},
        {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "6000",
         "x-ratelimit-reset-tokens": "bad"},
    ):
        pacer = probe.ProbePacer(now=FakeClock().now, sleep=FakeClock().sleep)
        async def invalid():
            with pytest.raises(probe.ProbeError, match="rate_limit_metadata"):
                await pacer.observe(httpx.Response(200, headers=headers))
        asyncio.run(invalid())


def test_existing_output_is_rejected_before_client_construction(tmp_path):
    output_root = tmp_path / "artifacts"
    output_root.mkdir()
    output = output_root / "existing.json"
    output.write_bytes(b"preserve me")
    constructed = []
    async def run():
        with pytest.raises(probe.ProbeError, match="output_already_exists"):
            await probe.run_live(authorized=True, quota_confirmed=True, no_competing_workloads_confirmed=True, api_key="synthetic-key", output=output, artifact_root=output_root,
                                 client_factory=lambda: constructed.append(True))
    asyncio.run(run())
    assert constructed == []
    assert output.read_bytes() == b"preserve me"


def test_mocked_live_harness_serializes_images_strict_schemas_paces_and_persists(tmp_path):
    clock = FakeClock()
    output_root = tmp_path / "artifacts"
    calls = []
    output = output_root / "result.json"

    async def handler(request):
        payload = json.loads(request.content)
        index = len(calls)
        exp = probe.EXPERIMENTS[index]
        calls.append(payload)
        assert request.url == probe.ENDPOINT
        assert payload["model"] == probe.MODEL
        assert payload["temperature"] == 0.2 and payload["reasoning_effort"] == "none"
        assert payload["stream"] is False and payload["tool_choice"] == "none"
        assert len(payload["messages"][0]["content"]) == 2
        assert payload["messages"][0]["content"][0]["type"] == "text"
        image_part = payload["messages"][0]["content"][1]
        assert image_part["type"] == "image_url"
        data_url = image_part["image_url"]["url"]
        assert data_url.startswith("data:image/png;base64,")
        image_bytes = base64.b64decode(data_url.split(",", 1)[1])
        assert len(image_bytes) <= probe.MAX_RAW_IMAGE_BYTES
        assert len(request.content) <= probe.MAX_REQUEST_BYTES
        if exp["schema"] is None:
            assert "response_format" not in payload
        else:
            fmt = payload["response_format"]["json_schema"]
            assert fmt["strict"] is True and fmt["schema"] == exp["schema"]
        if index == 1:
            # A completed raw response must be durable before the next dispatch.
            persisted = json.loads(output.read_text(encoding="utf-8"))
            assert persisted["requests"][0]["raw_response"] == valid_response("visual")
            assert persisted["requests"][0]["status"] == "complete"
        return envelope(exp["id"], valid_response(exp["id"]))

    transport = httpx.MockTransport(handler)
    def client_factory():
        return httpx.AsyncClient(transport=transport, follow_redirects=False)

    async def run():
        return await probe.run_live(authorized=True, quota_confirmed=True, no_competing_workloads_confirmed=True, api_key="synthetic-test-key", output=output, artifact_root=output_root,
                                    client_factory=client_factory, now=clock.now, sleep=clock.sleep)
    assert asyncio.run(run()) == output
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert len(calls) == probe.MAX_REQUEST_ATTEMPTS == artifact["live_attempts"]
    assert artifact["automatic_retries"] == 0 and artifact["status"] == "complete"
    assert clock.sleeps == [61.0, 61.0, 61.0]
    assert artifact["pacing_waits_seconds"] == clock.sleeps
    assert [r["usage"]["total_tokens"] for r in artifact["requests"]] == [60] * 4
    assert all(r["latency_seconds"] >= 0 for r in artifact["requests"])
    assert artifact["workflow_elapsed_seconds"] >= 0
    assert all("synthetic-test-key" not in json.dumps(record) for record in artifact["requests"])
    assert all(record["application_validation"] == "passed" for record in artifact["requests"])
    assert artifact["requests"][1]["expected_result_validation"]["resolved_evidence"][0]["filename"] == "chart.png"


def test_provider_failure_stops_without_retry_and_preserves_prior_response(tmp_path):
    clock = FakeClock()
    output_root = tmp_path / "artifacts"
    output = output_root / "partial.json"
    call_count = 0

    async def handler(_request):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return envelope("visual", valid_response("visual"))
        return httpx.Response(400, json={"error": {"code": "invalid_request", "type": "bad_request",
                                                    "message": "PRIVATE SYNTHETIC PROMPT MUST NOT LEAK"}},
                              headers={"x-request-id": "mock-rejected"})

    transport = httpx.MockTransport(handler)
    def client_factory():
        return httpx.AsyncClient(transport=transport, follow_redirects=False)

    async def run():
        with pytest.raises(probe.ProbeError, match="provider_http_rejected"):
            await probe.run_live(authorized=True, quota_confirmed=True, no_competing_workloads_confirmed=True, api_key="synthetic-key", output=output, artifact_root=output_root,
                                 client_factory=client_factory, now=clock.now, sleep=clock.sleep)
    asyncio.run(run())
    saved = output.read_text(encoding="utf-8")
    artifact = json.loads(saved)
    assert call_count == 2
    assert artifact["requests"][0]["raw_response"] == valid_response("visual")
    assert artifact["requests"][0]["status"] == "complete"
    assert artifact["semantic_review"] == "required_independent_manual_review"
    assert artifact["requests"][1]["diagnostics"]["provider_code"] == "invalid_request"
    assert artifact["requests"][1]["diagnostics"]["provider_type"] == "bad_request"
    assert "PRIVATE SYNTHETIC PROMPT MUST NOT LEAK" not in saved
    assert "synthetic-key" not in saved


def test_invalid_quota_metadata_preserves_successful_response_and_stops(tmp_path):
    output_root = tmp_path / "artifacts"
    output = output_root / "quota.json"
    calls = 0
    async def handler(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"model": probe.MODEL, "choices": [{"finish_reason": "stop",
                                    "message": {"content": valid_response("visual")}}],
                              "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60}}, headers={
            "x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "5000",
            "x-ratelimit-reset-tokens": "invalid-reset",
        })
    transport = httpx.MockTransport(handler)
    factory = lambda: httpx.AsyncClient(transport=transport)
    async def run():
        with pytest.raises(probe.ProbeError, match="invalid_rate_limit_metadata"):
            await probe.run_live(authorized=True, quota_confirmed=True, no_competing_workloads_confirmed=True, api_key="synthetic-key", output=output, artifact_root=output_root,
                                 client_factory=factory, now=FakeClock().now, sleep=FakeClock().sleep)
    asyncio.run(run())
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert calls == 1
    assert artifact["requests"][0]["raw_response"] == valid_response("visual")
    assert artifact["requests"][0]["status"] == "invalid_quota_metadata"
    assert artifact["status"] == "stopped_on_invalid_quota_metadata"


def test_missing_quota_headers_persist_successful_response_before_stopping(tmp_path):
    output_root = tmp_path / "artifacts"
    output = output_root / "missing-headers.json"
    async def handler(_request):
        return httpx.Response(200, json={"model": probe.MODEL, "choices": [{"finish_reason": "stop",
            "message": {"content": valid_response("visual")}}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60}})
    transport = httpx.MockTransport(handler)
    factory = lambda: httpx.AsyncClient(transport=transport)
    clock = FakeClock()
    async def run():
        with pytest.raises(probe.ProbeError, match="missing_rate_limit_metadata"):
            await probe.run_live(authorized=True, quota_confirmed=True, no_competing_workloads_confirmed=True,
                                 api_key="synthetic-key", output=output, artifact_root=output_root,
                                 client_factory=factory, now=clock.now, sleep=clock.sleep)
    asyncio.run(run())
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["requests"][0]["raw_response"] == valid_response("visual")
    assert artifact["requests"][0]["status"] == "invalid_quota_metadata"


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 99}])
def test_successful_content_is_persisted_before_invalid_usage_stops(tmp_path, usage):
    output_root = tmp_path / "artifacts"
    output = output_root / "usage.json"
    headers = {"x-ratelimit-limit-tokens": "8000", "x-ratelimit-remaining-tokens": "7000",
               "x-ratelimit-reset-tokens": "60s"}
    async def handler(_request):
        body = {"model": probe.MODEL, "choices": [{"finish_reason": "stop",
                "message": {"content": valid_response("visual")}}]}
        if usage is not None:
            body["usage"] = usage
        return httpx.Response(200, json=body, headers=headers)
    transport = httpx.MockTransport(handler)
    factory = lambda: httpx.AsyncClient(transport=transport)
    clock = FakeClock()
    async def run():
        with pytest.raises(probe.ProbeError, match="usage"):
            await probe.run_live(authorized=True, quota_confirmed=True, no_competing_workloads_confirmed=True,
                                 api_key="synthetic-key", output=output, artifact_root=output_root,
                                 client_factory=factory, now=clock.now, sleep=clock.sleep)
    asyncio.run(run())
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["requests"][0]["raw_response"] == valid_response("visual")
    assert artifact["status"] == "stopped_on_usage_validation"


def test_structured_duplicate_key_and_truncated_response_fail_closed():
    duplicate = '{"decisions":{"supported":{"status":"SUPPORTED","status":"CONTRADICTED","reason":"x","evidence_ids":["FIG-E4"]},"contradicted":{"status":"CONTRADICTED","reason":"x","evidence_ids":["FIG-E4"]},"insufficient":{"status":"INSUFFICIENT_EVIDENCE","reason":"x","evidence_ids":[]},"unsupported_generalization":{"status":"UNSUPPORTED_GENERALIZATION","reason":"x","evidence_ids":["FIG-E4"]}}}'
    with pytest.raises(probe.ProbeError, match="duplicate_json_key"):
        probe._parse_structured(duplicate, probe.SCHEMAS["verification"])
    response = httpx.Response(200, json={"model": probe.MODEL, "choices": [{"finish_reason": "length",
                              "message": {"content": "partial"}}]})
    with pytest.raises(probe.ProbeError, match="provider_incomplete"):
        probe._parse_provider_response(response)
