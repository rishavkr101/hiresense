from __future__ import annotations

import json
from pathlib import Path

import pytest

from hiresense.data_loading import DatasetFormatError, LoadIssueKind, ProfileLoader


@pytest.fixture
def loader() -> ProfileLoader:
    return ProfileLoader()


def test_profile_with_only_id_loads(loader: ProfileLoader) -> None:
    result = loader.load_records([{"id": "P0001"}])

    assert [p.id for p in result.profiles] == ["P0001"]
    assert result.issues == ()


def test_unknown_fields_are_ignored_and_reported(loader: ProfileLoader) -> None:
    record = {
        "id": "P1",
        "college": "Some Institute",
        "jobs": [{"company": "Nimbus Pay", "descripton": "typo'd key"}],
    }

    result = loader.load_records([record])

    assert len(result.profiles) == 1
    reported = {issue.field_path for issue in result.issues_of_kind(LoadIssueKind.UNKNOWN_FIELD)}
    assert reported == {"college", "jobs[0].descripton"}


def test_invalid_values_are_dropped_but_candidate_is_kept(loader: ProfileLoader) -> None:
    record = {
        "id": "P1",
        "years_experience": "seven",
        "skills": ["Java", 42, "Kafka"],
        "jobs": [{"company": "Nimbus Pay", "start": 202103}],
    }

    result = loader.load_records([record])

    (profile,) = result.profiles
    assert profile.years_experience is None
    assert profile.skills == ("Java", "Kafka")
    assert profile.jobs[0].company == "Nimbus Pay"
    assert profile.jobs[0].start is None
    dropped = {issue.field_path for issue in result.issues_of_kind(LoadIssueKind.INVALID_VALUE)}
    assert dropped == {"years_experience", "skills[1]", "jobs[0].start"}


@pytest.mark.parametrize("record", [{"name": "No id"}, {"id": ""}, {"id": 42}, "not an object"])
def test_record_without_usable_id_is_rejected(loader: ProfileLoader, record: object) -> None:
    result = loader.load_records([record, {"id": "P2"}])

    assert [p.id for p in result.profiles] == ["P2"]
    assert len(result.issues_of_kind(LoadIssueKind.RECORD_REJECTED)) == 1


def test_duplicate_id_keeps_first_record(loader: ProfileLoader) -> None:
    result = loader.load_records([{"id": "P1", "name": "First"}, {"id": "P1", "name": "Second"}])

    (profile,) = result.profiles
    assert profile.name == "First"
    assert len(result.issues_of_kind(LoadIssueKind.DUPLICATE_ID)) == 1


def test_load_file_reads_json_array(loader: ProfileLoader, tmp_path: Path) -> None:
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps([{"id": "P1"}, {"id": "P2"}]), encoding="utf-8")

    assert len(loader.load_file(path).profiles) == 2


@pytest.mark.parametrize("content", ['{"id": "P1"}', "not json at all"])
def test_load_file_rejects_unusable_file(
    loader: ProfileLoader, tmp_path: Path, content: str
) -> None:
    path = tmp_path / "profiles.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(DatasetFormatError):
        loader.load_file(path)
