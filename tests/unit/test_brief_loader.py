from __future__ import annotations

import json
from pathlib import Path

import pytest

from hiresense.data_loading import BriefLoader, DatasetFormatError


def _write(tmp_path: Path, records: object) -> Path:
    path = tmp_path / "briefs.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_loads_briefs_with_and_without_type(tmp_path: Path) -> None:
    path = _write(
        tmp_path, [{"id": "B1", "text": "Backend", "type": "clear"}, {"id": "B9", "text": "X"}]
    )

    briefs = BriefLoader().load_file(path)

    assert [b.id for b in briefs] == ["B1", "B9"]


@pytest.mark.parametrize(
    "records",
    [
        [{"id": "B1"}],  # no text
        [{"id": "B1", "text": ""}],  # empty text
        [{"id": "B1", "text": "a"}, {"id": "B1", "text": "b"}],  # duplicate id
    ],
)
def test_invalid_briefs_fail_loudly(tmp_path: Path, records: object) -> None:
    with pytest.raises(DatasetFormatError):
        BriefLoader().load_file(_write(tmp_path, records))
