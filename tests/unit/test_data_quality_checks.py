from __future__ import annotations

from pathlib import Path

import pytest

from hiresense.models import CandidateProfile, YearMonth
from hiresense.profile_normalization import (
    CityNormalizer,
    DataQualityChecker,
    DataQualityIssue,
    NormalizedProfile,
    ProfileNormalizer,
)


@pytest.fixture(scope="module")
def normalizer(project_root: Path) -> ProfileNormalizer:
    return ProfileNormalizer(
        CityNormalizer.from_yaml_file(project_root / "config" / "cities.yaml"),
        DataQualityChecker(),
        as_of=YearMonth(2026, 12),
    )


def _normalize(normalizer: ProfileNormalizer, **fields: object) -> NormalizedProfile:
    return normalizer.normalize(CandidateProfile.model_validate({"id": "P1", **fields}))


def test_consistent_profile_has_no_flags(normalizer: ProfileNormalizer) -> None:
    result = _normalize(
        normalizer,
        city="Bangalore",
        years_experience=7,
        jobs=[
            {"start": "2020-01", "end": "2021-02"},
            {"start": "2021-03", "end": None},
        ],
    )

    assert result.quality_flags == ()
    assert result.location.city == "Bengaluru"
    assert result.history_years == pytest.approx(7.0)


def test_end_before_start_is_flagged(normalizer: ProfileNormalizer) -> None:
    result = _normalize(normalizer, jobs=[{"start": "2022-05", "end": "2021-03"}])

    assert result.has_issue(DataQualityIssue.END_BEFORE_START)
    assert result.quality_flags[0].source_field == "jobs[0]"


def test_bad_dates_are_flagged_with_their_field(normalizer: ProfileNormalizer) -> None:
    result = _normalize(
        normalizer,
        jobs=[{"start": "March 2019", "end": "2027-02"}, {"end": "2020-01"}],
    )

    flagged = {(flag.issue, flag.source_field) for flag in result.quality_flags}
    assert flagged == {
        (DataQualityIssue.MALFORMED_DATE, "jobs[0].start"),
        (DataQualityIssue.FUTURE_DATE, "jobs[0].end"),
        (DataQualityIssue.MISSING_DATE, "jobs[1].start"),
    }


def test_two_concurrent_full_time_jobs_are_flagged(normalizer: ProfileNormalizer) -> None:
    result = _normalize(
        normalizer, jobs=[{"start": "2021-01", "end": None}, {"start": "2022-06", "end": None}]
    )

    assert result.has_issue(DataQualityIssue.OVERLAPPING_JOBS)


def test_years_claim_far_above_history_is_flagged(normalizer: ProfileNormalizer) -> None:
    result = _normalize(normalizer, years_experience=12, jobs=[{"start": "2022-12", "end": None}])

    assert result.has_issue(DataQualityIssue.YEARS_CLAIM_MISMATCH)


def test_years_claim_not_checked_when_history_is_incomplete(
    normalizer: ProfileNormalizer,
) -> None:
    result = _normalize(
        normalizer,
        years_experience=12,
        jobs=[{"start": "2022-12", "end": None}, {"start": None, "end": "2022-11"}],
    )

    assert not result.has_issue(DataQualityIssue.YEARS_CLAIM_MISMATCH)


def test_profile_with_only_id_normalizes_cleanly(normalizer: ProfileNormalizer) -> None:
    result = _normalize(normalizer)

    assert result.quality_flags == ()
    assert result.location.city is None
    assert result.history_years is None


def test_unrecognised_city_is_flagged_for_review(normalizer: ProfileNormalizer) -> None:
    result = _normalize(normalizer, city="Chenai")

    (flag,) = result.quality_flags
    assert flag.issue is DataQualityIssue.UNRECOGNISED_CITY
    assert flag.source_field == "city"
    assert "'Chenai'" in flag.detail


@pytest.mark.parametrize("city", ["Chennai", "Madras", "Remote", "Pune (Remote)"])
def test_recognised_or_remote_location_is_not_flagged(
    normalizer: ProfileNormalizer, city: str
) -> None:
    assert not _normalize(normalizer, city=city).has_issue(DataQualityIssue.UNRECOGNISED_CITY)
