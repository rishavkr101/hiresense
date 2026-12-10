"""Making step inputs and outputs safe and small enough to keep in the trace.

Three jobs, applied to anything a step hands over:

- convert it to plain JSON (models, enums, dates, paths, tuples...);
- redact secrets, both by key (``api_key``, ``authorization``...) and by shape
  (``sk-ant-...``, ``Bearer ...``), so a key can't end up in a trace file;
- truncate long text and long lists, so one step can't bloat the database.

What it can't do is judge content: callers pass profile IDs and quotes, never whole
profiles. That rule lives with the agent; this is the safety net under it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from datetime import date, datetime
from enum import Enum
from pathlib import PurePath
from typing import Final

from pydantic import BaseModel, JsonValue, SecretStr

from hiresense.models.trace_step import DECISION_MAX_LENGTH

REDACTED: Final = "[redacted]"

_SECRET_KEYS: Final = frozenset(
    {"api_key", "apikey", "authorization", "password", "secret", "token", "llm_api_key"}
)
_SECRET_KEY_ENDINGS: Final = ("_token", "_secret", "_password", "_api_key")
_SECRET_VALUES: Final = (
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),  # Anthropic
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),  # OpenAI-style
    re.compile(r"\bgsk_[A-Za-z0-9]{16,}"),  # Groq
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}"),
)


class TracePayloadCleaner:
    def __init__(self, *, max_text_chars: int = 2000, max_items: int = 50, max_depth: int = 6):
        self._max_text_chars = max_text_chars
        self._max_items = max_items
        self._max_depth = max_depth

    def clean(self, value: object) -> JsonValue:
        return self._clean(value, depth=0)

    def clean_text(self, text: str, *, limit: int | None = None) -> str:
        """Redact secrets, then cut to ``limit`` characters (default: the text limit)."""
        for pattern in _SECRET_VALUES:
            text = pattern.sub(REDACTED, text)
        limit = self._max_text_chars if limit is None else limit
        if len(text) <= limit:
            return text
        marker = f"…[{len(text) - limit} more characters]"
        return text[: max(limit - len(marker), 0)] + marker

    def short_reason(self, decision: str) -> str:
        """A step's stated reason, fitted to the trace's length limit."""
        return self.clean_text(" ".join(decision.split()), limit=DECISION_MAX_LENGTH)

    def _clean(self, value: object, depth: int) -> JsonValue:
        if value is None or isinstance(value, bool | int):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else str(value)
        if isinstance(value, SecretStr):
            return REDACTED
        if isinstance(value, str):
            return self.clean_text(value)
        if isinstance(value, Enum):
            return self._clean(value.value, depth)
        if isinstance(value, datetime | date):
            return value.isoformat()
        if isinstance(value, PurePath):
            return str(value)
        if depth >= self._max_depth:
            return "[nested too deeply]"
        if isinstance(value, BaseModel):
            return self._clean(value.model_dump(mode="json"), depth)
        if isinstance(value, Mapping):
            return self._clean_mapping(value, depth)
        if isinstance(value, list | tuple | set | frozenset):
            return self._clean_items(list(value), depth)
        return self.clean_text(repr(value))

    def _clean_mapping(self, mapping: Mapping[object, object], depth: int) -> JsonValue:
        cleaned: dict[str, JsonValue] = {}
        for index, (key, item) in enumerate(mapping.items()):
            if index == self._max_items:
                cleaned["…"] = f"{len(mapping) - index} more entries"
                break
            name = str(key)
            cleaned[name] = REDACTED if _is_secret_key(name) else self._clean(item, depth + 1)
        return cleaned

    def _clean_items(self, items: list[object], depth: int) -> JsonValue:
        cleaned: list[JsonValue] = [
            self._clean(item, depth + 1) for item in items[: self._max_items]
        ]
        if len(items) > self._max_items:
            cleaned.append(f"…[{len(items) - self._max_items} more items]")
        return cleaned


def _is_secret_key(name: str) -> bool:
    lowered = name.lower()
    return lowered in _SECRET_KEYS or lowered.endswith(_SECRET_KEY_ENDINGS)
