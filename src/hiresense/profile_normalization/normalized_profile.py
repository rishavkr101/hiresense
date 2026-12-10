"""A profile together with the facts derived from it.

The raw ``CandidateProfile`` is kept unchanged inside: evidence quotes cite its exact text.
Everything else here (canonical city, dated timeline, quality flags) is derived from it.
"""

from __future__ import annotations

from dataclasses import dataclass

from hiresense.models import CandidateProfile, YearMonth
from hiresense.profile_normalization.city_normalizer import CityNormalizer, NormalizedLocation
from hiresense.profile_normalization.data_quality_checks import (
    DataQualityChecker,
    DataQualityFlag,
    DataQualityIssue,
)
from hiresense.profile_normalization.employment_timeline import EmploymentTimeline


@dataclass(frozen=True, slots=True)
class NormalizedProfile:
    profile: CandidateProfile
    location: NormalizedLocation
    timeline: EmploymentTimeline
    quality_flags: tuple[DataQualityFlag, ...]

    @property
    def id(self) -> str:
        return self.profile.id

    @property
    def history_years(self) -> float | None:
        """Years covered by dated jobs, or None when no job has usable dates."""
        months = self.timeline.total_months()
        return months / 12 if months > 0 else None

    def has_issue(self, issue: DataQualityIssue) -> bool:
        return any(flag.issue is issue for flag in self.quality_flags)


class ProfileNormalizer:
    def __init__(
        self,
        city_normalizer: CityNormalizer,
        quality_checker: DataQualityChecker,
        as_of: YearMonth,
    ) -> None:
        self._city_normalizer = city_normalizer
        self._quality_checker = quality_checker
        self._as_of = as_of

    def normalize(self, profile: CandidateProfile) -> NormalizedProfile:
        timeline = EmploymentTimeline.from_jobs(profile.jobs, self._as_of)
        location = self._city_normalizer.normalize(profile.city)
        return NormalizedProfile(
            profile=profile,
            location=location,
            timeline=timeline,
            quality_flags=self._quality_checker.check(profile, timeline, location),
        )
