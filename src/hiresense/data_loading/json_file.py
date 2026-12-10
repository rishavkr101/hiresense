"""Reading dataset files that hold a JSON array of records."""

from __future__ import annotations

import json
from pathlib import Path


class DatasetFormatError(Exception):
    """The file can't be used at all: unreadable, not JSON, or not a JSON array."""


def read_json_array(path: Path) -> list[object]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise DatasetFormatError(f"cannot read {path}: {error}") from error

    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        raise DatasetFormatError(f"{path} is not valid JSON: {error}") from error

    if not isinstance(data, list):
        raise DatasetFormatError(f"{path} must hold a JSON array, got {type(data).__name__}")
    return data
