"""Where a candidate stands: which "not found" cases get a second opinion, and what happens
to those nobody checked."""

from hiresense.models import (
    AssessmentRecord,
    DecisionSource,
    EvidenceQuote,
    NotMetReason,
    Requirement,
    RequirementAssessment,
    RequirementCategory,
    RequirementKind,
    RequirementSource,
    Verdict,
)
from hiresense.shortlist_agent.candidate_standing import Standing, shows_the_role, standing


def _must(rid: str, category: RequirementCategory = RequirementCategory.SKILL) -> Requirement:
    return Requirement(
        id=rid,
        kind=RequirementKind.MUST,
        text=rid,
        category=category,
        source=RequirementSource.BRIEF,
    )


def _record(
    rid: str, verdict: Verdict, *, decided_by: DecisionSource = DecisionSource.RULES
) -> AssessmentRecord:
    return AssessmentRecord(
        assessment=RequirementAssessment(
            profile_id="P1",
            requirement_id=rid,
            verdict=verdict,
            evidence=EvidenceQuote(quote="x", source_field="city")
            if verdict is Verdict.MET
            else None,
            not_met_reason=NotMetReason.NOT_FOUND if verdict is Verdict.NOT_MET else None,
        ),
        decided_by=decided_by,
    )


ANDROID_ROLE = [
    _must("city", RequirementCategory.LOCATION),
    _must("android"),
    _must("kotlin"),
    _must("shipped", RequirementCategory.OTHER),
]


def test_a_not_found_is_checked_when_the_profile_shows_something_of_the_role() -> None:
    records = [
        _record("city", Verdict.MET),
        _record("android", Verdict.MET),
        _record("kotlin", Verdict.MET),
        _record("shipped", Verdict.NOT_MET),  # maybe said in other words
    ]

    assert standing(ANDROID_ROLE, records) is Standing.SECOND_OPINION


def test_absence_alone_never_excludes_but_a_different_profession_is_checked_last() -> None:
    """A designer in the right city shows none of an Android role's skills. They are not
    excluded on absence; they wait behind candidates who show something of the role."""
    designer = [
        _record("city", Verdict.MET),
        _record("android", Verdict.NOT_MET),
        _record("kotlin", Verdict.NOT_MET),
        _record("shipped", Verdict.NOT_MET),
    ]
    claims_kotlin = [*designer[:2], _record("kotlin", Verdict.UNKNOWN), designer[3]]

    assert standing(ANDROID_ROLE, designer) is Standing.SECOND_OPINION
    assert not shows_the_role(ANDROID_ROLE, {r.assessment.requirement_id: r for r in designer})
    assert shows_the_role(ANDROID_ROLE, {r.assessment.requirement_id: r for r in claims_kotlin})


def test_a_role_defined_by_one_described_skill_counts_every_candidate() -> None:
    role = [
        _must("city", RequirementCategory.LOCATION),
        _must("ships_ml", RequirementCategory.OTHER),
    ]
    records = [_record("city", Verdict.MET), _record("ships_ml", Verdict.NOT_MET)]

    assert shows_the_role(role, {r.assessment.requirement_id: r for r in records})


def test_a_case_nobody_checked_is_reported_apart_not_as_provisional() -> None:
    records = [
        _record("city", Verdict.MET),
        _record("android", Verdict.MET),
        _record("kotlin", Verdict.MET),
        _record("shipped", Verdict.UNKNOWN, decided_by=DecisionSource.UNCHECKED),
    ]

    assert standing(ANDROID_ROLE, records) is Standing.UNCHECKED


def test_an_unknown_from_the_data_is_still_provisional() -> None:
    records = [
        _record("city", Verdict.UNKNOWN),  # no city on the profile
        _record("android", Verdict.MET),
        _record("kotlin", Verdict.MET),
        _record("shipped", Verdict.MET),
    ]

    assert standing(ANDROID_ROLE, records) is Standing.PROVISIONAL
