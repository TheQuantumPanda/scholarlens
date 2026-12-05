import json
import math

from scholarlens.core.budget import estimate_request_tokens


def test_v1_grouped_analysis_message_and_schema_accounting() -> None:
    messages = [{"role": "user", "content": "研究 notes"}]
    schema = {"type": "object", "required": ["answer"]}
    framing = {"model": "example", "messages": messages, "stream": False}
    expected = math.ceil(len(json.dumps(framing, ensure_ascii=False).encode()) / 6 * 1.25)
    expected += math.ceil(len(json.dumps(schema, ensure_ascii=False).encode()) / 32 * 1.25)
    assert estimate_request_tokens(messages, "example", schema=schema) == expected


def test_v1_budget_without_schema_and_custom_parameters() -> None:
    messages = [{"role": "user", "content": "short"}]
    framing = {"model": "m", "messages": messages, "stream": False}
    expected = math.ceil(len(json.dumps(framing, ensure_ascii=False).encode()) / 4 * 1.5)
    assert estimate_request_tokens(
        messages, "m", estimated_bytes_per_token=4, estimate_safety_factor=1.5
    ) == expected
