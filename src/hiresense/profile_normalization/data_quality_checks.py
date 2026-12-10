"""Finding dates, claims and locations in a profile that are missing, invalid or contradictory.

A flag lowers confidence; it never excludes a candidate by itself. Real CVs often list
only recent jobs, so even a mismatch between claimed years and dated history is a reason
to treat the years requirement as "unknown", not as "failed".
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum

from hiresense.models import CandidateProfile
from hiresense.profile_normalization.city_normalizer import NormalizedLocation
from hiresense.profile_normalization.employment_timeline import (
    DateStatus,
    EmploymentTimeline,
    JobDate,
)


class DataQualityIssue(StrEnum):
    MISSING_DATE = "missing_date"
    MALFORMED_DATE = "malformed_date"
    FUTURE_DATE = "future_date"
    END_BEFORE_START = "end_before_start"
    OVERLAPPING_JOBS = "overlapping_jobs"
    YEARS_CLAIM_MISMATCH = "years_claim_mismatch"
    UNRECOGNISED_CITY = "unrecognised_city"


@dataclass(frozen=True, slots=True)
class DataQualityFlag:
    issue: DataQualityIssue
    source_field: str  # e.g. "jobs[1].end" or "years_experience"
    detail: str


_ISSUE_BY_DATE_STATUS = {
    DateStatus.MISSING: DataQualityIssue.MISSING_DATE,
    DateStatus.MALFORMED: DataQualityIssue.MALFORMED_DATE,
    DateStatus.IN_FUTURE: DataQualityIssue.FUTURE_DATE,
}


class DataQualityChecker:
    def __init__(
        self, *, overlap_tolerance_months: int = 3, years_claim_tolerance: float = 2.0
    ) -> None:
        # A short overlap is normal when changing jobs; only longer ones are flagged.
        self._overlap_tolerance_months = overlap_tolerance_months
        self._years_claim_tolerance = years_claim_tolerance

    def check(
        self,
        profile: CandidateProfile,
        timeline: EmploymentTimeline,
        location: NormalizedLocation,
    ) -> tuple[DataQualityFlag, ...]:
        return (
            *self._date_flags(timeline),
            *self._overlap_flags(timeline),
            *self._years_claim_flags(profile, timeline),
            *self._location_flags(profile, location),
        )

    def _date_flags(self, timeline: EmploymentTimeline) -> Iterator[DataQualityFlag]:
        for period in timeline.periods:
            job = f"jobs[{period.job_index}]"
            for field_name, job_date in (("start", period.start), ("end", period.end)):
                flag = _flag_for_date(f"{job}.{field_name}", job_date)
                if flag is not None:
                    yield flag
            if period.ends_before_it_starts:
                yield DataQualityFlag(
                    DataQualityIssue.END_BEFORE_START,
                    job,
                    f"ends {period.end.month} before it starts {period.start.month}",
                )

    def _overlap_flags(self, timeline: EmploymentTimeline) -> Iterator[DataQualityFlag]:
        for overlap in timeline.overlaps(longer_than_months=self._overlap_tolerance_months):
            yield DataQualityFlag(
                DataQualityIssue.OVERLAPPING_JOBS,
                f"jobs[{overlap.second_job_index}]",
                f"overlaps jobs[{overlap.first_job_index}] by {overlap.months} months",
            )

    def _years_claim_flags(
        self, profile: CandidateProfile, timeline: EmploymentTimeline
    ) -> Iterator[DataQualityFlag]:
        claimed = profile.years_experience
        # With undated or invalid jobs the history is only a lower bound: nothing to compare.
        if claimed is None or not timeline.is_complete:
            return
        history_years = timeline.total_months() / 12
        if abs(claimed - history_years) > self._years_claim_tolerance:
            yield DataQualityFlag(
                DataQualityIssue.YEARS_CLAIM_MISMATCH,
                "years_experience",
                f"claims {claimed:g} years; dated job history covers {history_years:.1f}",
            )

    def _location_flags(
        self, profile: CandidateProfile, location: NormalizedLocation
    ) -> Iterator[DataQualityFlag]:
        # A typo or an unlisted city: either way a person should see the raw text.
        if location.city is not None and not location.is_recognised:
            yield DataQualityFlag(
                DataQualityIssue.UNRECOGNISED_CITY,
                "city",
                f"city {profile.city!r} is not in the city list; check the spelling",
            )


def _flag_for_date(source_field: str, job_date: JobDate) -> DataQualityFlag | None:
    issue = _ISSUE_BY_DATE_STATUS.get(job_date.status)
    if issue is None:
        return None
    return DataQualityFlag(issue, source_field, f"date is {job_date.status.value}")
