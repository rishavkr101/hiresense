"""Must-haves that are facts, not judgement: location and years of experience.

These are decided by plain code. A model would add nothing but a way to be wrong. Both
follow one rule above all: a check can only say "not met" on positive evidence (a different
known city, a reliable count of too few years). Missing, unrecognised or contradictory data
gives "unknown", which sends the candidate to provisional review instead of excluding them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from hiresense.models import (
    AssessmentFlag,
    EvidenceQuote,
    NotMetReason,
    Requirement,
    RequirementAssessment,
    Verdict,
)
from hiresense.profile_normalization import (
    CityNormalizer,
    DateStatus,
    NormalizedProfile,
)

# Stated years and dated history may differ by this much before they count as contradictory.
YEARS_TOLERANCE = 2.0


class LocationCheck:
    def __init__(self, city_normalizer: CityNormalizer) -> None:
        self._cities = city_normalizer

    def assess(
        self, requirement: Requirement, candidate: NormalizedProfile
    ) -> RequirementAssessment:
        wanted = self._cities.cities_mentioned(requirement.text)
        anywhere_in_country = self._cities.means_whole_country(requirement.text)
        location = candidate.location
        raw = candidate.profile.city
        quote = EvidenceQuote(quote=raw, source_field="city") if raw and raw.strip() else None

        def result(verdict: Verdict) -> RequirementAssessment:
            return RequirementAssessment(
                profile_id=candidate.id,
                requirement_id=requirement.id,
                verdict=verdict,
                not_met_reason=(
                    NotMetReason.DIFFERENT_LOCATION if verdict is Verdict.NOT_MET else None
                ),
                evidence=quote,
            )

        if location.city is not None and location.is_recognised:
            if location.city in wanted or anywhere_in_country:
                return result(Verdict.MET)  # every listed city is in the configured country
            return result(Verdict.NOT_MET)
        if anywhere_in_country and self._cities.mentions_country(raw):
            return result(Verdict.MET)  # "Remote, India" or "Mysuru, India"
        # No city, "Remote" with no place, or a spelling we can't recognise: a person must look.
        return result(Verdict.UNKNOWN)


@dataclass(frozen=True, slots=True)
class _YearsEvidence:
    years: float | None
    quote: EvidenceQuote | None
    contradiction: bool


class YearsCheck:
    def assess(
        self, requirement: Requirement, candidate: NormalizedProfile
    ) -> RequirementAssessment:
        evidence = _years_evidence(candidate)
        flags = (AssessmentFlag.CONTRADICTION,) if evidence.contradiction else ()
        if evidence.years is None:
            verdict = Verdict.UNKNOWN
        else:
            # Whole years: "5-8 years" accepts 5.0 up to, not including, 9.0.
            whole_years = math.floor(evidence.years)
            too_few = requirement.min_value is not None and whole_years < requirement.min_value
            too_many = requirement.max_value is not None and whole_years > requirement.max_value
            verdict = Verdict.NOT_MET if too_few or too_many else Verdict.MET
        return RequirementAssessment(
            profile_id=candidate.id,
            requirement_id=requirement.id,
            verdict=verdict,
            not_met_reason=(
                NotMetReason.EXPERIENCE_OUT_OF_RANGE if verdict is Verdict.NOT_MET else None
            ),
            evidence=evidence.quote,
            flags=flags,
        )


def _years_evidence(candidate: NormalizedProfile) -> _YearsEvidence:
    """Which number of years to trust, and the text to quote for it (rubric, years rules)."""
    claimed = candidate.profile.years_experience
    timeline = candidate.timeline
    invalid_dates = any(
        period.ends_before_it_starts
        or DateStatus.IN_FUTURE in (period.start.status, period.end.status)
        for period in timeline.periods
    )
    history = candidate.history_years if timeline.is_complete else None

    if claimed is not None:
        claim_quote = EvidenceQuote(quote=f"{claimed:g}", source_field="years_experience")
        if history is not None and abs(claimed - history) > YEARS_TOLERANCE:
            return _YearsEvidence(None, claim_quote, contradiction=True)
        # With an incomplete history, the dated part is only a lower bound: trust the claim.
        return _YearsEvidence(claimed, claim_quote, invalid_dates)
    if history is not None:
        # A complete history means every job has an interval; quote the earliest start.
        dated = [(interval[0], p.job_index) for p in timeline.periods if (interval := p.interval)]
        _, first_job = min(dated)
        start = candidate.profile.jobs[first_job].start
        start_quote = (
            EvidenceQuote(quote=start, source_field=f"jobs[{first_job}].start") if start else None
        )
        return _YearsEvidence(history, start_quote, invalid_dates)
    return _YearsEvidence(None, None, invalid_dates)
