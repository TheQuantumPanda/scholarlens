"""Conservative token pacing for one opt-in synthetic Groq probe only."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Awaitable, Callable, Sequence
from time import monotonic


ACCOUNT_TPM = 8000
OPERATING_TPM = 6000
WINDOW_SECONDS = 60.0
HEADER_NAMES = (
    "x-ratelimit-limit-tokens",
    "x-ratelimit-remaining-tokens",
    "x-ratelimit-reset-tokens",
)


def parse_reset_seconds(value: str | None) -> float | None:
    if not value:
        return None
    match = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", value.strip())
    if match is None or not any(match.groups()):
        return None
    seconds = sum(float(part or 0) * factor for part, factor in zip(match.groups(), (3600, 60, 1)))
    return seconds if math.isfinite(seconds) else None


def estimated_input_tokens(messages: Sequence[dict[str, str]], schema: dict | None) -> int:
    """Intentionally conservative heuristic, not Groq tokenizer output."""
    content_bytes = sum(len(item["content"].encode("utf-8")) for item in messages)
    schema_bytes = len(json.dumps(schema).encode("utf-8")) if schema is not None else 0
    return math.ceil((content_bytes + schema_bytes) / 3) + 256


class TokenPacer:
    def __init__(self, *, now: Callable[[], float] = monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep):
        self.now = now
        self.sleep = sleep
        self.reservations: list[tuple[float, int]] = []
        self.headers: dict[str, str] = {}
        self.header_time: float | None = None
        self.has_seen_headers = False
        self.waits: list[float] = []

    async def observe_headers(self, response) -> None:
        self.headers = {name: response.headers[name] for name in HEADER_NAMES if name in response.headers}
        self.has_seen_headers = len(self.headers) == len(HEADER_NAMES)
        self.header_time = self.now() if self.has_seen_headers else None

    async def reserve(self, messages: Sequence[dict[str, str]], schema: dict | None,
                      completion_ceiling: int) -> int:
        required = estimated_input_tokens(messages, schema) + completion_ceiling
        if required > OPERATING_TPM:
            raise RuntimeError("Probe request exceeds conservative per-minute token budget")
        while True:
            current = self.now()
            self.reservations = [(at, tokens) for at, tokens in self.reservations
                                 if current - at < WINDOW_SECONDS]
            limit_header = self.headers.get("x-ratelimit-limit-tokens")
            try:
                provider_limit = int(limit_header) if limit_header is not None else ACCOUNT_TPM
            except ValueError:
                raise RuntimeError("Malformed provider token-limit header; quota headroom unavailable") from None
            if provider_limit <= 0:
                raise RuntimeError("Invalid provider token-limit header; quota headroom unavailable")
            target = min(OPERATING_TPM, math.floor(provider_limit * 0.75)) if provider_limit > 0 else OPERATING_TPM
            if required > target:
                raise RuntimeError("Probe request exceeds reported token-limit headroom")
            local_wait = 0.0
            if sum(tokens for _, tokens in self.reservations) + required > target:
                local_wait = self.reservations[0][0] + WINDOW_SECONDS - current + 1
            header_wait = 0.0
            if self.header_time is not None:
                reset = parse_reset_seconds(self.headers.get("x-ratelimit-reset-tokens"))
                remaining_header = self.headers.get("x-ratelimit-remaining-tokens")
                try:
                    remaining = int(remaining_header) if remaining_header is not None else -1
                except ValueError:
                    raise RuntimeError("Malformed provider remaining-token header; quota headroom unavailable") from None
                if remaining < 0:
                    raise RuntimeError("Invalid provider remaining-token header; quota headroom unavailable")
                if reset is not None and current >= self.header_time + reset:
                    self.headers = {}
                    self.header_time = None
                else:
                    if remaining < required:
                        if reset is None:
                            raise RuntimeError(
                                "Provider reports insufficient token headroom with an invalid reset duration"
                            )
                        header_wait = self.header_time + reset - current + 1
                    elif reset is None and self.reservations:
                        # Headroom is sufficient, but without a reliable reset use
                        # the same single-request-per-minute fallback as partial headers.
                        header_wait = self.reservations[-1][0] + WINDOW_SECONDS - current + 1
            else:
                # A valid remaining count without a valid reset is still actionable:
                # never dispatch when it explicitly says the request will not fit.
                if "x-ratelimit-remaining-tokens" in self.headers:
                    try:
                        remaining = int(self.headers["x-ratelimit-remaining-tokens"])
                    except ValueError:
                        raise RuntimeError("Malformed provider remaining-token header; quota headroom unavailable") from None
                    if remaining < 0:
                        raise RuntimeError("Invalid provider remaining-token header; quota headroom unavailable")
                    if remaining < required:
                        raise RuntimeError(
                            "Provider reports insufficient token headroom and no reliable reset duration"
                        )
                if self.reservations and not self.has_seen_headers:
                    # No complete reliable provider headers: allow one request per minute.
                    header_wait = self.reservations[-1][0] + WINDOW_SECONDS - current + 1
            delay = max(0.0, local_wait, header_wait)
            if delay == 0:
                self.reservations.append((current, required))
                return required
            self.waits.append(delay)
            await self.sleep(delay)

    def reconcile_last(self, *, reported_total: int | None, estimated_input: int) -> None:
        """Release unused output reservation after a successful, metered probe call.

        The original pre-dispatch reservation and provider-header check remain
        mandatory. Missing usage keeps the full reservation. The input estimate
        is a floor because provider usage need not equal rate-limit accounting.
        """
        if (reported_total is None or isinstance(reported_total, bool)
                or not isinstance(reported_total, int) or reported_total < 0
                or not self.reservations):
            return
        at, reserved = self.reservations[-1]
        self.reservations[-1] = (at, min(reserved, max(reported_total, estimated_input)))
