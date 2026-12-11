"""Where a candidate stands, from their verdicts on the must-haves.

- qualified: every must-have met.
- provisional: nothing failed, something unknown. A person must look.
- second opinion: the only failures are "not found" (the skill may be there in other
  words). The LLM checks these: "met" raises the verdict; a confirmed "not met" is final.
  Absence alone never excludes anyone: candidates who show something of the role are
  checked first (``shows_the_role``), the rest after them while the limit lasts.
- unchecked: waiting for a second opinion that did not happen (the per-run limit ran out,
  or no LLM). Reported on their own, not mixed into the provisional list.
- excluded: a must-have failed for a reason the profile positively states (another city,
  too few years, only a related skill...). Final.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum

from hiresense.models import (
    AssessmentRecord,
    DecisionSource,
    Requirement,
    RequirementCategory,
    Verdict,
)


class Standing(StrEnum):
    QUALIFIED = "qualified"
    PROVISIONAL = "provisional"
    SECOND_OPINION = "second_opinion"
    UNCHECKED = "unchecked"
    EXCLUDED = "excluded"


def standing(must_haves: Sequence[Requirement], records: Iterable[AssessmentRecord]) -> Standing:
    """Where one candidate stands, from their current records (verdict and who decided it)."""
    by_requirement = {r.assessment.requirement_id: r for r in records}
    current = [by_requirement.get(r.id) for r in must_haves]
    if any(record is None for record in current):
        return Standing.PROVISIONAL  # not assessed yet on something: can't be qualified
    assessed = [record for record in current if record is not None]
    failures = [r for r in assessed if r.assessment.verdict is Verdict.NOT_MET]
    if failures:
        still_open = all(_open_to_second_opinion(r) for r in failures)
        return Standing.SECOND_OPINION if still_open else Standing.EXCLUDED
    if all(r.assessment.verdict is Verdict.MET for r in assessed):
        return Standing.QUALIFIED
    if any(r.decided_by is DecisionSource.UNCHECKED for r in assessed):
        return Standing.UNCHECKED
    return Standing.PROVISIONAL


_JUDGED_FROM_EVIDENCE = (RequirementCategory.SKILL, RequirementCategory.OTHER)


def shows_the_role(
    must_haves: Sequence[Requirement], records: Mapping[str, AssessmentRecord]
) -> bool:
    """Whether the profile shows something of the role: some skill or work must-have is met
    or at least claimed. Such a "not found" is more likely a paraphrase than a different
    profession, so it is checked first. A role defined by a single skill or piece of work
    has nothing else to show it, so every candidate counts."""
    judged = [r for r in must_haves if r.category in _JUDGED_FROM_EVIDENCE]
    if len(judged) <= 1:
        return True
    return any(
        (record := records.get(r.id)) is not None
        and record.assessment.verdict is not Verdict.NOT_MET
        for r in judged
    )


def _open_to_second_opinion(record: AssessmentRecord) -> bool:
    """A "not found" not yet checked. Once the second opinion confirms it, it is final."""
    return (
        record.assessment.is_not_found
        and record.decided_by is not DecisionSource.LLM_SECOND_OPINION
    )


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
        profile_id: standing(must_haves, by_requirement.values())
        for profile_id, by_requirement in verdicts_by_candidate(records).items()
    }


_FILTERED = (RequirementCategory.LOCATION, RequirementCategory.YEARS)


def relaxation_gains(
    must_haves: Sequence[Requirement], records: Iterable[AssessmentRecord]
) -> dict[str, int]:
    """Must-have id -> candidates who would qualify if it were a preference instead.

    Only must-haves the search does not filter on are considered: location and years are
    applied as search filters, so people failing them were never read and can't be counted.
    A brief's only such must-have is never offered either: it defines the role (B2's
    "machine learning or LLM work"), and without it nothing would be left to search for.
    """
    current = list(records)
    before = standings(must_haves, current)
    searched = [r for r in must_haves if r.category not in _FILTERED]
    if len(searched) < 2:
        return {}
    gains: dict[str, int] = {}
    for requirement in searched:
        rest = [r for r in must_haves if r.id != requirement.id]
        after = standings(rest, current)
        gains[requirement.id] = sum(
            1
            for pid, place in after.items()
            if place is Standing.QUALIFIED and before.get(pid) is not Standing.QUALIFIED
        )
    return gains
