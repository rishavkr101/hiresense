from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from hiresense.evaluation import (
    LabelGrade,
    LabelSplit,
    ReferenceBrief,
    ReferenceLabel,
    ReferenceLabelChecker,
    ReferenceRequirements,
    grade_range,
    read_reference_labels,
    write_reference_labels,
)
from hiresense.models import Verdict
from tools.labelling.finalize_labels import assign_splits

PROFILE: dict[str, Any] = {
    "id": "P1",
    "city": "Chennai",
    "years_experience": 6,
    "skills": ["Linux", "Bash"],
    "jobs": [{"title": "SRE", "description": "Ran incident response on Linux servers."}],
}


def _verdict(requirement_id: str, verdict: str, quote: str = "", field: str = "") -> dict[str, Any]:
    evidence = [{"quote": quote, "source_field": field}] if quote else []
    return {"requirement_id": requirement_id, "verdict": verdict, "evidence": evidence}


def _label(grade: int, *verdicts: dict[str, Any], **extra: Any) -> ReferenceLabel:
    return ReferenceLabel.model_validate(
        {
            "brief_id": "B5",
            "profile_id": "P1",
            "grade": grade,
            "verdicts": list(verdicts),
            "rationale": "test",
            **extra,
        }
    )


MET_CITY = _verdict("B5-M1", "met", "Chennai", "city")
MET_YEARS = _verdict("B5-M2", "met", "6", "years_experience")


@pytest.fixture
def requirements() -> ReferenceRequirements:
    return ReferenceRequirements(
        {
            "B5": ReferenceBrief.model_validate(
                {
                    "requirements": [
                        {
                            "id": "B5-M1",
                            "kind": "must",
                            "category": "location",
                            "text": "Chennai",
                            "source": "brief",
                        },
                        {
                            "id": "B5-M2",
                            "kind": "must",
                            "category": "years",
                            "text": "3+ years",
                            "min_value": 3,
                            "source": "brief",
                        },
                        {
                            "id": "B5-P1",
                            "kind": "preference",
                            "category": "skill",
                            "text": "Go",
                            "source": "brief",
                        },
                    ]
                }
            )
        }
    )


@pytest.fixture
def checker(requirements: ReferenceRequirements) -> ReferenceLabelChecker:
    return ReferenceLabelChecker([PROFILE], requirements)


# --- grade follows from the verdicts -------------------------------------------------------


@pytest.mark.parametrize(
    ("verdicts", "expected"),
    [
        ([Verdict.MET, Verdict.NOT_MET, Verdict.UNKNOWN], (0, 0)),
        ([Verdict.MET, Verdict.UNKNOWN], (1, 1)),
        ([Verdict.MET, Verdict.MET], (2, 3)),
    ],
)
def test_grade_range(verdicts: list[Verdict], expected: tuple[int, int]) -> None:
    assert grade_range(verdicts) == expected


def test_grade_inconsistent_with_verdicts_is_rejected() -> None:
    with pytest.raises(ValidationError, match="does not follow from the verdicts"):
        _label(3, MET_CITY, _verdict("B5-M2", "unknown"))


def test_met_without_evidence_is_rejected() -> None:
    with pytest.raises(ValidationError, match="must quote evidence"):
        _label(2, _verdict("B5-M1", "met"))


def test_duplicate_requirement_is_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        _label(2, MET_CITY, MET_CITY)


def test_unknown_flag_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _label(2, MET_CITY, MET_YEARS, flags=["suspicious"])


def test_labels_round_trip_through_json_lines(tmp_path: Path) -> None:
    labels = [_label(3, MET_CITY, MET_YEARS, split="tune")]
    path = tmp_path / "labels.jsonl"

    write_reference_labels(path, labels)

    assert read_reference_labels(path) == labels


def test_bad_line_is_reported_with_its_number(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text("\n{not json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"labels\.jsonl:2"):
        read_reference_labels(path)


# --- checks against the profile and the brief ----------------------------------------------


def test_correct_label_has_no_problems(checker: ReferenceLabelChecker) -> None:
    assert checker.check(_label(3, MET_CITY, MET_YEARS)) == []


def test_quotes_into_lists_and_nested_fields_are_resolved(
    checker: ReferenceLabelChecker,
) -> None:
    label = _label(
        3,
        _verdict("B5-M1", "met", "Chennai", "city"),
        _verdict("B5-M2", "met", "incident response on Linux", "jobs[0].description"),
    )

    assert checker.check(label) == []


@pytest.mark.parametrize(
    ("quote", "field", "message"),
    [
        ("chennai", "city", "is not in 'city'"),  # case must match exactly
        ("Linux servers and more", "jobs[0].description", "is not in"),
        ("Chennai", "jobs[3].description", "does not have"),
        ("Chennai", "summary", "does not have"),
        ("Chennai", "jobs.0", "does not have"),
    ],
)
def test_quote_must_be_exact_substring_of_the_cited_field(
    checker: ReferenceLabelChecker, quote: str, field: str, message: str
) -> None:
    (problem,) = checker.check(_label(2, _verdict("B5-M1", "met", quote, field), MET_YEARS))

    assert message in problem.detail


def test_every_must_have_needs_exactly_one_verdict(checker: ReferenceLabelChecker) -> None:
    (problem,) = checker.check(_label(2, MET_CITY))

    assert "B5-M2" in problem.detail


def test_preferences_are_not_labelled(checker: ReferenceLabelChecker) -> None:
    label = _label(2, MET_CITY, MET_YEARS, _verdict("B5-P1", "met", "Bash", "skills[1]"))

    assert any("not must-haves" in problem.detail for problem in checker.check(label))


def test_unknown_profile_and_duplicates_are_reported(checker: ReferenceLabelChecker) -> None:
    label = _label(2, MET_CITY, MET_YEARS)
    ghost = label.model_copy(update={"profile_id": "P404"})

    details = [problem.detail for problem in checker.check_all([label, label, ghost])]

    assert "labelled more than once" in details
    assert "profile does not exist" in details


# --- tune / holdout split ------------------------------------------------------------------


def test_split_keeps_a_third_of_each_brief_and_grade_out() -> None:
    labels = [
        _label(0, _verdict("B5-M1", "not_met")).model_copy(update={"profile_id": f"P{i:02}"})
        for i in range(9)
    ] + [
        _label(1, _verdict("B5-M1", "unknown")).model_copy(update={"profile_id": f"Q{i:02}"})
        for i in range(6)
    ]

    result = assign_splits(labels, seed=1)

    holdout = [label for label in result if label.split is LabelSplit.HOLDOUT]
    assert sum(1 for label in holdout if label.grade is LabelGrade.NOT_QUALIFIED) == 3
    assert sum(1 for label in holdout if label.grade is LabelGrade.PROVISIONAL) == 2
    assert assign_splits(labels, seed=1) == result  # deterministic
