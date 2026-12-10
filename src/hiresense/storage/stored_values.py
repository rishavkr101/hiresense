"""How values are written to and read from SQLite text columns: times and JSON."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from pydantic import JsonValue


def time_to_text(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("store timezone-aware times only")
    return moment.astimezone(UTC).isoformat()


def time_from_text(text: str) -> datetime:
    return datetime.fromisoformat(text)


def json_to_text(value: JsonValue) -> str:
    # Sorted keys and no spacing: the same value is always stored as the same text.
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def json_from_text(text: str) -> JsonValue:
    value: JsonValue = json.loads(text)
    return value
