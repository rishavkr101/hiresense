"""Checks a reference label against the profile and brief it describes.

The checks a single label can't do on its own:
- the brief and the profile exist;
- there is exactly one verdict per must-have of the brief;
- every quote is an exact substring of the field it cites, in the *raw* profile record
  (the record as written in profiles.json, before any cleaning).

Problems are collected, not raised, so one run reports every bad label at once.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from hiresense.evaluation.reference_labels import ReferenceLabel
from hiresense.evaluation.reference_requirements import ReferenceRequirements
from hiresense.models import EvidenceQuote

# One step of a field path: a name, optionally followed by a list index, e.g. "jobs[0]".
_PATH_STEP = re.compile(r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?:\[(?P<index>\d+)\])?$")
_MISSING = object()


@dataclass(frozen=True, slots=True)
class LabelProblem:
    brief_id: str
    profile_id: str
    detail: str

    def __str__(self) -> str:
        return f"{self.brief_id}/{self.profile_id}: {self.detail}"


class ReferenceLabelChecker:
    def __init__(
        self,
        raw_profiles: Iterable[Mapping[str, Any]],
        requirements: ReferenceRequirements,
    ) -> None:
        self._profiles = {
            record["id"]: record for record in raw_profiles if isinstance(record.get("id"), str)
        }
        self._requirements = requirements

    def check(self, label: ReferenceLabel) -> list[LabelProblem]:
        problems: list[str] = []
        record = self._profiles.get(label.profile_id)
        if record is None:
            problems.append("profile does not exist")
        if label.brief_id not in self._requirements.brief_ids:
            problems.append("brief has no reference requirements")
        else:
            problems.extend(self._requirement_problems(label))
        if record is not None:
            for verdict in label.verdicts:
                for quote in verdict.evidence:
                    problem = _quote_problem(record, quote)
                    if problem is not None:
                        problems.append(f"{verdict.requirement_id}: {problem}")
        return [LabelProblem(label.brief_id, label.profile_id, detail) for detail in problems]

    def check_all(self, labels: Iterable[ReferenceLabel]) -> list[LabelProblem]:
        problems: list[LabelProblem] = []
        seen: set[tuple[str, str]] = set()
        for label in labels:
            if label.key in seen:
                problems.append(LabelProblem(*label.key, "labelled more than once"))
            seen.add(label.key)
            problems.extend(self.check(label))
        return problems

    def _requirement_problems(self, label: ReferenceLabel) -> list[str]:
        expected = set(self._requirements.must_have_ids(label.brief_id))
        given = {verdict.requirement_id for verdict in label.verdicts}
        problems = []
        if missing := sorted(expected - given):
            problems.append(f"no verdict for must-haves {missing}")
        if unexpected := sorted(given - expected):
            problems.append(f"verdicts for requirements that are not must-haves {unexpected}")
        return problems


def _resolve_field(record: Mapping[str, Any], path: str) -> object:
    """The raw value at a path such as ``jobs[0].description``, or ``_MISSING``."""
    value: object = record
    for step in path.split("."):
        match = _PATH_STEP.match(step)
        if match is None or not isinstance(value, Mapping):
            return _MISSING
        value = value.get(match["name"], _MISSING)
        if match["index"] is not None:
            index = int(match["index"])
            if not isinstance(value, list) or index >= len(value):
                return _MISSING
            value = value[index]
    return value


def _quote_problem(record: Mapping[str, Any], quote: EvidenceQuote) -> str | None:
    value = _resolve_field(record, quote.source_field)
    if value is _MISSING or value is None:
        return f"cites {quote.source_field!r}, which the profile does not have"
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if quote.quote not in text:
        return f"quote {quote.quote!r} is not in {quote.source_field!r}"
    return None


def quote_is_exact(record: Mapping[str, Any], quote: EvidenceQuote) -> bool:
    """Whether the quote is copied exactly from the profile field it cites."""
    return _quote_problem(record, quote) is None
