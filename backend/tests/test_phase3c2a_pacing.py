"""Offline token-headroom tests; injected clock and sleep make no network calls."""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.phase3c2a_pacing import TokenPacer, estimated_input_tokens, parse_reset_seconds
from scripts.validate_phase3c2a_targeted import MAX_REQUESTS, PacedClient, plan
from scripts import validate_phase3c2a_targeted as targeted
from scholarlens.adapters.groq import GroqClient, GroqConfig, GroqGenerationError


class FakeClock:
    def __init__(self):
        self.time = 0.0
        self.delays = []

    def now(self):
        return self.time

    async def sleep(self, seconds):
        self.delays.append(seconds)
        self.time += seconds


def test_reset_duration_and_targeted_plan():
    assert parse_reset_seconds("7.66s") == pytest.approx(7.66)
    assert parse_reset_seconds("2m59.56s") == pytest.approx(179.56)
    assert parse_reset_seconds("1h2m3s") == 3723
    assert parse_reset_seconds("unknown") is None
    proposal = plan()
    assert proposal["max_requests"] == MAX_REQUESTS == 7
    assert proposal["max_retries"] == 0
    assert proposal["maximum_completion_allocation"] == 7 * 2048
    assert proposal["operating_tpm"] == 6000
    assert len(proposal["estimated_input_tokens"]) == 7
    assert all(value < 6000 for value in proposal["conservative_reserved_tokens"].values())


def test_pacer_waits_a_minute_without_reliable_headers():
    async def run():
        clock = FakeClock()
        pacer = TokenPacer(now=clock.now, sleep=clock.sleep)
        messages = [{"role": "user", "content": "synthetic"}]
        required = estimated_input_tokens(messages, None) + 2048
        assert await pacer.reserve(messages, None, 2048) == required
        assert await pacer.reserve(messages, None, 2048) == required
        assert clock.delays == [pytest.approx(61.0)]
    asyncio.run(run())


def test_pacer_respects_reported_remaining_and_reset():
    async def run():
        clock = FakeClock()
        pacer = TokenPacer(now=clock.now, sleep=clock.sleep)
        messages = [{"role": "user", "content": "synthetic"}]
        await pacer.reserve(messages, None, 2048)
        await pacer.observe_headers(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "1000",
            "x-ratelimit-reset-tokens": "5s",
        }))
        await pacer.reserve(messages, None, 2048)
        assert clock.delays == [pytest.approx(6.0)]
        assert sum(tokens for _, tokens in pacer.reservations) < 6000
    asyncio.run(run())


def test_malformed_reset_with_known_insufficient_headroom_fails_without_waiting():
    async def run():
        clock = FakeClock()
        pacer = TokenPacer(now=clock.now, sleep=clock.sleep)
        await pacer.observe_headers(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "1000",
            "x-ratelimit-reset-tokens": "unknown",
        }))
        with pytest.raises(RuntimeError, match="insufficient token headroom.*invalid reset"):
            await pacer.reserve([{"role": "user", "content": "synthetic"}], None, 2048)
        assert clock.delays == []
        assert pacer.reservations == []
    asyncio.run(run())


def test_malformed_remaining_header_fails_closed_without_waiting():
    async def run():
        clock = FakeClock()
        pacer = TokenPacer(now=clock.now, sleep=clock.sleep)
        await pacer.observe_headers(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "not-a-number",
            "x-ratelimit-reset-tokens": "5s",
        }))
        with pytest.raises(RuntimeError, match="Malformed provider remaining-token"):
            await pacer.reserve([{"role": "user", "content": "synthetic"}], None, 2048)
        assert clock.delays == []
        assert pacer.reservations == []
    asyncio.run(run())


def test_partial_headers_with_sufficient_headroom_keep_61_second_fallback():
    async def run():
        clock = FakeClock()
        pacer = TokenPacer(now=clock.now, sleep=clock.sleep)
        messages = [{"role": "user", "content": "synthetic"}]
        await pacer.reserve(messages, None, 2048)
        await pacer.observe_headers(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "5000",
            # Missing reset makes this a partial/unreliable header set.
        }))
        await pacer.reserve(messages, None, 2048)
        assert clock.delays == [pytest.approx(61.0)]
    asyncio.run(run())


def test_partial_headers_with_insufficient_headroom_reject_without_waiting():
    async def run():
        clock = FakeClock()
        pacer = TokenPacer(now=clock.now, sleep=clock.sleep)
        await pacer.observe_headers(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "1000",
        }))
        with pytest.raises(RuntimeError, match="insufficient token headroom.*no reliable reset"):
            await pacer.reserve([{"role": "user", "content": "synthetic"}], None, 2048)
        assert clock.delays == []
        assert pacer.reservations == []
    asyncio.run(run())


def test_complete_headers_with_malformed_reset_and_sufficient_headroom_use_fallback():
    async def run():
        clock = FakeClock()
        pacer = TokenPacer(now=clock.now, sleep=clock.sleep)
        messages = [{"role": "user", "content": "synthetic"}]
        await pacer.reserve(messages, None, 2048)
        await pacer.observe_headers(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "5000",
            "x-ratelimit-reset-tokens": "unparseable",
        }))
        await pacer.reserve(messages, None, 2048)
        assert clock.delays == [pytest.approx(61.0)]
    asyncio.run(run())


def test_paced_client_does_not_dispatch_until_reported_headroom_resets():
    async def run():
        clock = FakeClock()
        pacer = TokenPacer(now=clock.now, sleep=clock.sleep)
        await pacer.observe_headers(httpx.Response(200, headers={
            "x-ratelimit-limit-tokens": "8000",
            "x-ratelimit-remaining-tokens": "1000",
            "x-ratelimit-reset-tokens": "5s",
        }))

        class RecordingAdapter:
            provider_id = "fake"
            model_id = "fake"
            last_usage = None

            async def generate(self, messages, *, response_schema=None):
                self.dispatched_at = clock.now()
                return "synthetic response"

        adapter = RecordingAdapter()
        client = PacedClient(adapter, pacer)
        await client.generate([{"role": "user", "content": "synthetic"}])
        assert adapter.dispatched_at >= 6.0
        assert clock.delays == [pytest.approx(6.0)]
    asyncio.run(run())


def test_pacer_uses_conservative_fallback_for_missing_headers_and_rejects_oversize():
    async def run():
        clock = FakeClock()
        pacer = TokenPacer(now=clock.now, sleep=clock.sleep)
        messages = [{"role": "user", "content": "synthetic"}]
        await pacer.reserve(messages, None, 2048)
        await pacer.observe_headers(httpx.Response(200))
        await pacer.reserve(messages, None, 2048)
        assert clock.delays == [pytest.approx(61.0)]
        with pytest.raises(RuntimeError, match="per-minute token budget"):
            await pacer.reserve([{"role": "user", "content": "x" * 12000}], None, 2048)
    asyncio.run(run())


def test_mocked_rate_headers_are_captured_and_429_stops_without_retry():
    async def run():
        calls = 0
        clock = FakeClock()
        pacer = TokenPacer(now=clock.now, sleep=clock.sleep)

        def handle(_request):
            nonlocal calls
            calls += 1
            return httpx.Response(429, headers={
                "x-ratelimit-limit-tokens": "8000",
                "x-ratelimit-remaining-tokens": "0",
                "x-ratelimit-reset-tokens": "8s",
                "retry-after": "8",
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle),
                                     event_hooks={"response": [pacer.observe_headers]}) as http:
            adapter = GroqClient(GroqConfig(api_key="fixture-key", max_retries=0), client=http)
            client = PacedClient(adapter, pacer)
            with pytest.raises(GroqGenerationError, match="rate_limited"):
                await client.generate([{"role": "user", "content": "Synthetic check"}])
            assert calls == client.calls == 1
            assert client.records[0]["error_category"] == "rate_limited"
            assert client.records[0]["rate_headers"]["x-ratelimit-reset-tokens"] == "8s"
            assert clock.delays == []
    asyncio.run(run())


def test_targeted_seven_call_orchestration_is_offline_and_uses_new_report(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "fixture-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("GROQ_TEMPERATURE", "0.2")
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "low")
    monkeypatch.setattr(targeted, "REPORT_PATH", tmp_path / "new-report.json")

    class NoWaitPacer:
        def __init__(self):
            self.waits = []
            self.headers = {}

        async def reserve(self, messages, schema, completion_ceiling):
            assert completion_ceiling == 2048
            return 3000

        async def observe_headers(self, response):
            raise AssertionError("No HTTP response is expected")

    class OfflineGroq:
        provider_id = "groq"
        model_id = "openai/gpt-oss-120b"
        last_usage = None

        def __init__(self, config, *, client):
            assert config.max_retries == 0 and config.max_completion_tokens == 2048

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def generate(self, messages, *, response_schema=None):
            props = response_schema["properties"]
            if "methodology" in props or "key_results" in props:
                return json.dumps({name: {"status": "insufficient_evidence", "value": None, "evidence_ids": []}
                                   if name == "future_work" else
                                   {"status": "supported", "value": "Synthetic supported finding.", "evidence_ids": ["E1"]}
                                   for name in props})
            if "aspects" in props:
                return json.dumps({"aspects": [{"aspect": "Indoor error", "sides": [
                    {"paper_id": alias, "claim": "Indoor error was 5 mm after calibration.",
                     "evidence": [{"evidence_id": eid, "anchor": None}]}
                    for alias, eid in (("P1", "E1"), ("P2", "E2"))]}]})
            if "results" in props:
                data = json.loads(messages[1]["content"].split("VERIFY (untrusted JSON): ", 1)[1])
                keys = [claim["claim_key"] for paper in data["papers"] for claim in paper["claims"]]
                return json.dumps({"results": [{"claim_key": key,
                    "status": "UNSUPPORTED" if key == "unsupported-zero-error" else "SUPPORTED",
                    "reason": "Checked synthetic passage."} for key in keys]})
            if "findings" in props:
                return json.dumps({"findings": [{"aspect": "Indoor error", "classification": "CONSENSUS",
                    "context_differences": [], "sides": [
                    {"paper_id": alias, "claim": "Indoor error was 5 mm after calibration.",
                     "evidence": [{"evidence_id": eid, "anchor": None}]}
                    for alias, eid in (("P1", "E2"), ("P2", "E4"))]}]})
            raise AssertionError("Unexpected response schema")

    monkeypatch.setattr(targeted, "TokenPacer", NoWaitPacer)
    monkeypatch.setattr(targeted, "GroqClient", OfflineGroq)
    asyncio.run(targeted.run_live())
    summary = json.loads(capsys.readouterr().out)
    report = json.loads(targeted.REPORT_PATH.read_text())
    assert summary["request_count"] == report["request_count"] == 7
    assert report["stage"] == "completed"
    assert report["completed"]["abstention"]["zero_provider_calls"] is True
    assert report["workflow_request_counts"] == {
        "technical_approach": 1, "evaluation_outcomes": 1,
        "cross_paper_with_verification": 2, "explicit_verification": 1,
        "synthesis_with_verification": 2,
    }
