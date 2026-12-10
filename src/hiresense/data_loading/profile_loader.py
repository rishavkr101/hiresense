"""Turning raw ``profiles.json`` records into ``CandidateProfile`` objects.

Policy: one bad field must never cost us a candidate.
- Unknown fields are dropped (the model ignores them) and reported.
- Fields with invalid values (wrong type or shape) are dropped, and the record is validated
  again without them.
- Only a record that isn't a JSON object, or has no usable ``id``, is rejected.
- A later record that repeats an ``id`` is skipped.

Every one of these is recorded as a ``LoadIssue``, so data problems are visible, never silent.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from hiresense.data_loading.json_file import read_json_array
from hiresense.models import CandidateProfile, EmploymentRecord

_PROFILE_FIELDS = frozenset(CandidateProfile.model_fields)
_JOB_FIELDS = frozenset(EmploymentRecord.model_fields)
_MAX_REPAIR_ROUNDS = 3

# Marks a list item for removal; lists are compacted after all removals are marked,
# so removing one item never shifts the position of another.
_REMOVED = object()


class LoadIssueKind(StrEnum):
    UNKNOWN_FIELD = "unknown_field"  # not a profile field; ignored
    INVALID_VALUE = "invalid_value"  # known field with a wrong value; dropped
    RECORD_REJECTED = "record_rejected"  # not an object, or no usable id
    DUPLICATE_ID = "duplicate_id"  # id already loaded from an earlier record; skipped


@dataclass(frozen=True, slots=True)
class LoadIssue:
    record_index: int
    profile_id: str | None
    kind: LoadIssueKind
    field_path: str  # e.g. "jobs[0].start"; "" means the whole record
    detail: str


@dataclass(frozen=True, slots=True)
class ProfileLoadResult:
    profiles: tuple[CandidateProfile, ...]
    issues: tuple[LoadIssue, ...]

    def issues_of_kind(self, kind: LoadIssueKind) -> tuple[LoadIssue, ...]:
        return tuple(issue for issue in self.issues if issue.kind is kind)


class ProfileLoader:
    def load_file(self, path: Path) -> ProfileLoadResult:
        return self.load_records(read_json_array(path))

    def load_records(self, records: Sequence[object]) -> ProfileLoadResult:
        profiles: list[CandidateProfile] = []
        issues: list[LoadIssue] = []
        loaded_ids: set[str] = set()

        for index, record in enumerate(records):
            profile, record_issues = self._load_record(index, record)
            issues.extend(record_issues)
            if profile is None:
                continue
            if profile.id in loaded_ids:
                issues.append(
                    LoadIssue(
                        index,
                        profile.id,
                        LoadIssueKind.DUPLICATE_ID,
                        "id",
                        "id already loaded from an earlier record; this record was skipped",
                    )
                )
                continue
            loaded_ids.add(profile.id)
            profiles.append(profile)

        return ProfileLoadResult(tuple(profiles), tuple(issues))

    def _load_record(
        self, index: int, record: object
    ) -> tuple[CandidateProfile | None, list[LoadIssue]]:
        if not isinstance(record, dict):
            rejection = LoadIssue(
                index,
                None,
                LoadIssueKind.RECORD_REJECTED,
                "",
                f"expected a JSON object, got {type(record).__name__}",
            )
            return None, [rejection]

        raw_id = record.get("id")
        profile_id = raw_id if isinstance(raw_id, str) else None
        issues = [
            LoadIssue(
                index, profile_id, LoadIssueKind.UNKNOWN_FIELD, path, "unknown field; ignored"
            )
            for path in _unknown_field_paths(record)
        ]

        working_copy: dict[str, Any] = copy.deepcopy(record)
        for _ in range(_MAX_REPAIR_ROUNDS):
            try:
                return CandidateProfile.model_validate(working_copy), issues
            except ValidationError as error:
                if _involves_id(error):
                    issues.append(
                        LoadIssue(
                            index,
                            profile_id,
                            LoadIssueKind.RECORD_REJECTED,
                            "id",
                            "id is missing or not a non-empty string",
                        )
                    )
                    return None, issues
                dropped = _drop_invalid_values(working_copy, error)
                if not dropped:
                    break
                issues.extend(
                    LoadIssue(index, profile_id, LoadIssueKind.INVALID_VALUE, path, message)
                    for path, message in dropped
                )

        issues.append(
            LoadIssue(
                index,
                profile_id,
                LoadIssueKind.RECORD_REJECTED,
                "",
                "record could not be repaired by dropping invalid fields",
            )
        )
        return None, issues


def _unknown_field_paths(record: Mapping[str, object]) -> list[str]:
    paths = [key for key in record if key not in _PROFILE_FIELDS]
    jobs = record.get("jobs")
    if isinstance(jobs, list):
        for job_index, job in enumerate(jobs):
            if isinstance(job, dict):
                paths.extend(f"jobs[{job_index}].{key}" for key in job if key not in _JOB_FIELDS)
    return paths


def _involves_id(error: ValidationError) -> bool:
    return any(detail["loc"][:1] == ("id",) for detail in error.errors())


def _drop_invalid_values(record: dict[str, Any], error: ValidationError) -> list[tuple[str, str]]:
    """Remove every value the error points at. Returns (field path, reason) for each."""
    dropped: list[tuple[str, str]] = []
    for detail in error.errors():
        location = detail["loc"]
        if not location:
            continue  # a whole-record error can't be fixed by dropping a field
        parent = _navigate(record, location[:-1])
        last = location[-1]
        if isinstance(last, str) and isinstance(parent, dict) and last in parent:
            del parent[last]
        elif isinstance(last, int) and isinstance(parent, list) and last < len(parent):
            parent[last] = _REMOVED
        else:
            continue
        dropped.append((_format_path(location), detail["msg"]))
    _compact_lists(record)
    return dropped


def _navigate(container: object, location: Sequence[int | str]) -> object:
    current = container
    for part in location:
        if isinstance(part, str) and isinstance(current, dict):
            current = current.get(part)
        elif isinstance(part, int) and isinstance(current, list) and part < len(current):
            current = current[part]
        else:
            return None
    return current


def _compact_lists(value: object) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _compact_lists(item)
    elif isinstance(value, list):
        value[:] = [item for item in value if item is not _REMOVED]
        for item in value:
            _compact_lists(item)


def _format_path(location: Sequence[int | str]) -> str:
    path = ""
    for part in location:
        path += f"[{part}]" if isinstance(part, int) else (f".{part}" if path else part)
    return path
