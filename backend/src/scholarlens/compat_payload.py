"""V1 payload shapes used solely for unchanged prompt-budget accounting.

No network transport or credentials live here. Provider adapters may replace
this compatibility calculation only with workflow regression evidence.
"""

from __future__ import annotations
from typing import Any

def _groq_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Adapt Pydantic's generated schema to Groq's documented JSON Schema subset.

    Validation continues to use the original Pydantic model. `oneOf` and the
    OpenAPI discriminator annotation become JSON Schema `anyOf`; the literal
    status values keep the alternatives mutually exclusive. Groq rejects the
    generated `pattern` keyword, so whitespace semantics remain enforced by
    Pydantic after generation rather than by the provider's output constraint.
    """
    def adapt(value: Any) -> Any:
        if isinstance(value, list):
            return [adapt(item) for item in value]
        if not isinstance(value, dict):
            return value
        adapted: dict[str, Any] = {}
        for key, item in value.items():
            if key in {"discriminator", "pattern"}:
                continue
            if key == "const":
                adapted["enum"] = [adapt(item)]
            else:
                output_key = "anyOf" if key == "oneOf" else key
                adapted[output_key] = adapt(item)
        return adapted

    return adapt(schema)


def build_chat_payload(
    messages: list[dict[str, str]],
    model: str,
    *,
    provider: str,
    response_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared transport payload, also usable for secret-free budget accounting."""
    payload: dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    if provider == "groq":
        payload.update(temperature=0.2, reasoning_effort="none")
        if response_schema is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "scholarlens_analysis", "strict": True,
                "schema": _groq_json_schema(response_schema),
            }}
    elif provider == "ollama":
        if response_schema is not None:
            payload["format"] = response_schema
    else:
        raise ValueError("Unknown generation provider")
    return payload


