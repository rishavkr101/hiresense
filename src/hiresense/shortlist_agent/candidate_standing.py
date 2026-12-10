"""Where a candidate stands, from their verdicts on the must-haves.

- qualified: every must-have met.
- provisional: nothing failed, something unknown. A person must look.
- second opinion: the only failures are "not found" (the skill may be there in other words).
  The LLM checks these; unchecked, they become unknown, so the candidate is provisional.
- excluded: a must-have failed for a reason the profile positively states (another city,
  too few years, only a related skill...). Final.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import StrEnum

from hiresense.models import AssessmentRecord, Requirement, RequirementAssessment, Verdict


class Standing(StrEnum):
    QUALIFIED = "qualified"
    PROVISIONAL = "provisional"
    SECOND_OPINION = "second_opinion"
    EXCLUDED = "excluded"


def standing(
    must_haves: Sequence[Requirement], verdicts: Iterable[RequirementAssessment]
) -> Standing:
    by_requirement = {v.requirement_id: v for v in verdicts}
    current = [by_requirement.get(r.id) for r in must_haves]
    if any(v is None for v in current):
        return Standing.PROVISIONAL  # not assessed yet on something: can't be qualified
    assessed = [v for v in current if v is not None]
    failures = [v for v in assessed if v.verdict is Verdict.NOT_MET]
    if failures:
        return (
            Standing.SECOND_OPINION if all(v.is_not_found for v in failures) else Standing.EXCLUDED
        )
    if all(v.verdict is Verdict.MET for v in assessed):
        return Standing.QUALIFIED
    return Standing.PROVISIONAL


def verdicts_by_candidate(
    records: Iterable[AssessmentRecord],
) -> dict[str, dict[str, AssessmentRecord]]:
    """Current records, grouped: candidate id -> requirement id -> record."""
    grouped: dict[str, dict[str, AssessmentRecord]] = {}
    for record in records:
        assessment = record.assessment
        grouped.setdefault(assessment.profile_id, {})[assessment.requirement_id] = record
    return grouped


def standings(
    must_haves: Sequence[Requirement], records: Iterable[AssessmentRecord]
) -> dict[str, Standing]:
    return {
        profile_id: standing(must_haves, (r.assessment for r in by_requirement.values()))
        for profile_id, by_requirement in verdicts_by_candidate(records).items()
    }
