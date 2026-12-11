from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from hiresense.evidence_scoring import LocationCheck, YearsCheck
from hiresense.models import (
    AssessmentFlag,
    CandidateProfile,
    Requirement,
    RequirementAssessment,
    Verdict,
    YearMonth,
)
from hiresense.profile_normalization import CityNormalizer, DataQualityChecker, ProfileNormalizer

CONFIG = Path(__file__).resolve().parents[2] / "config"
CITIES = CityNormalizer.from_yaml_file(CONFIG / "cities.yaml")
NORMALIZER = ProfileNormalizer(CITIES, DataQualityChecker(), YearMonth(2026, 12))


def _requirement(category: str, text: str, **extra: Any) -> Requirement:
    return Requirement.model_validate(
        {"id": "R1", "kind": "must", "category": category, "text": text, "source": "brief", **extra}
    )


def _assess_location(requirement_text: str, city: str | None) -> RequirementAssessment:
    profile = CandidateProfile.model_validate({"id": "P1", "city": city})
    requirement = _requirement("location", requirement_text)
    return LocationCheck(CITIES).assess(requirement, NORMALIZER.normalize(profile))


@pytest.mark.parametrize(
    ("city", "verdict"),
    [
        ("Bengaluru", Verdict.MET),
        ("Bangalore, Karnataka", Verdict.MET),  # alias and state name
        ("BLR (Hybrid)", Verdict.MET),
        ("Pune", Verdict.NOT_MET),  # a different known city
        ("Bengalooru", Verdict.UNKNOWN),  # unrecognised spelling: a person must check
        ("Remote", Verdict.UNKNOWN),  # can't tell where they live
        (None, Verdict.UNKNOWN),
    ],
)
def test_location_in_one_city(city: str | None, verdict: Verdict) -> None:
    assert _assess_location("Based in Bengaluru", city).verdict is verdict


@pytest.mark.parametrize(
    ("city", "verdict"),
    [
        ("Pune", Verdict.MET),
        ("Chennai", Verdict.MET),  # any listed city is in India
        ("Remote, India", Verdict.MET),
        ("Remote", Verdict.UNKNOWN),
        ("Lisbon", Verdict.UNKNOWN),  # not listed: can't confirm it is outside India either
    ],
)
def test_location_anywhere_in_country(city: str, verdict: Verdict) -> None:
    text = "Pune, or anywhere in India (the role is remote within India)"
    assert _assess_location(text, city).verdict is verdict


def test_location_quotes_the_city_field_exactly() -> None:
    assessment = _assess_location("Based in Bengaluru", "Bangalore, Karnataka")
    assert assessment.evidence is not None
    assert assessment.evidence.quote == "Bangalore, Karnataka"
    assert assessment.evidence.source_field == "city"


def _assess_years(
    jobs: list[dict[str, Any]], claimed: float | None = None, **bounds: float
) -> RequirementAssessment:
    profile = CandidateProfile.model_validate(
        {"id": "P1", "years_experience": claimed, "jobs": jobs}
    )
    requirement = _requirement("years", "years", **bounds)
    return YearsCheck().assess(requirement, NORMALIZER.normalize(profile))


SIX_YEARS = [{"start": "2021-01", "end": "2026-12"}]  # 72 months inclusive


def test_years_uses_the_claim_when_history_agrees() -> None:
    assessment = _assess_years(SIX_YEARS, claimed=6, min_value=5, max_value=8)
    assert assessment.verdict is Verdict.MET
    assert assessment.evidence is not None
    assert assessment.evidence.quote == "6"
    assert assessment.evidence.source_field == "years_experience"


@pytest.mark.parametrize(
    ("claimed", "verdict"),
    [(4.9, Verdict.NOT_MET), (5, Verdict.MET), (8.9, Verdict.MET), (9, Verdict.NOT_MET)],
)
def test_years_compare_in_whole_years(claimed: float, verdict: Verdict) -> None:
    # One job has no start date, so the history is incomplete: the claim is trusted.
    jobs: list[dict[str, Any]] = [{"start": "2019-01", "end": None}, {"start": None}]
    assert _assess_years(jobs, claimed, min_value=5, max_value=8).verdict is verdict


def test_years_contradicting_a_complete_history_is_unknown() -> None:
    assessment = _assess_years(SIX_YEARS, claimed=12, min_value=10)
    assert assessment.verdict is Verdict.UNKNOWN
    assert AssessmentFlag.CONTRADICTION in assessment.flags


def test_years_fall_back_to_complete_history_and_quote_the_earliest_start() -> None:
    jobs: list[dict[str, Any]] = [
        {"start": "2023-01", "end": None},
        {"start": "2018-06", "end": "2022-12"},
    ]
    assessment = _assess_years(jobs, min_value=8)
    assert assessment.verdict is Verdict.MET  # 2018-06 .. 2026-12 is over 8 years
    assert assessment.evidence is not None
    assert (assessment.evidence.quote, assessment.evidence.source_field) == (
        "2018-06",
        "jobs[1].start",
    )


def test_years_without_claim_or_usable_history_is_unknown() -> None:
    assessment = _assess_years([{"start": "last year", "end": None}], min_value=3)
    assert assessment.verdict is Verdict.UNKNOWN


def test_invalid_job_dates_are_flagged() -> None:
    jobs: list[dict[str, Any]] = [
        {"start": "2020-01", "end": None},
        {"start": "2019-05", "end": "2018-01"},
    ]
    assessment = _assess_years(jobs, claimed=6, min_value=3)
    assert assessment.verdict is Verdict.MET
    assert AssessmentFlag.CONTRADICTION in assessment.flags


@pytest.mark.parametrize(
    ("requirement_text", "city", "verdict"),
    [
        ("Based in India", "Pune", Verdict.MET),  # names the country and no city
        ("Based in India", "Remote, India", Verdict.MET),
        ("Based in India", "Remote", Verdict.UNKNOWN),
        ("Bengaluru, India", "Pune", Verdict.NOT_MET),  # names a city: means that city
    ],
)
def test_a_requirement_naming_only_the_country_accepts_any_city_in_it(
    requirement_text: str, city: str, verdict: Verdict
) -> None:
    assert _assess_location(requirement_text, city).verdict is verdict
