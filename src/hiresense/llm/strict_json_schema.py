"""Turning a Pydantic model into a JSON schema both providers accept in strict mode.

Strict structured output supports a subset of JSON Schema: every object must list all its
properties as required and forbid extra ones, and constraints such as ``minLength`` or
``maximum`` are not supported. So the schema sent to the model drops them, and the full
Pydantic model (with every constraint) validates the reply afterwards.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

# Keywords the providers' strict modes reject or ignore. Validation still applies them.
_UNSUPPORTED = frozenset(
    {
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "maxItems",
        "default",
        "title",
    }
)


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = _strict(model.model_json_schema())
    if not isinstance(schema, dict):  # pragma: no cover - a model always gives an object
        raise TypeError("expected an object schema")
    return schema


def _strict(node: object) -> object:
    if isinstance(node, list):
        return [_strict(item) for item in node]
    if not isinstance(node, dict):
        return node
    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED:
            continue
        if key == "minItems" and isinstance(value, int) and value > 1:
            continue  # only 0 and 1 are supported
        if key == "properties" and isinstance(value, dict):
            cleaned[key] = {name: _strict(child) for name, child in value.items()}
        else:
            cleaned[key] = _strict(value)
    if cleaned.get("type") == "object":
        cleaned["additionalProperties"] = False
        cleaned["required"] = list(cleaned.get("properties", {}))
    return cleaned
