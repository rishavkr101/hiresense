"""The verdict for one candidate against one requirement, with the quote that supports it."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Verdict(StrEnum):
    MET = "met"  # supported by evidence: candidate can be shortlisted
    NOT_MET = "not_met"  # clearly failed: candidate is excluded
    UNKNOWN = "unknown"  # claimed but not shown, or contradictory: candidate is provisional


class AssessmentFlag(StrEnum):
    """Why a verdict deserves a second look. The same values the answer key uses."""

    STALE = "stale"  # the evidence is more than 5 years old
    ADJACENT = "adjacent"  # only a related skill was found (RabbitMQ for Kafka)
    CONTRADICTION = "contradiction"  # the profile's own data disagrees (dates, years)
    INJECTION = "injection"  # the profile contains instructions aimed at the system


class NotMetReason(StrEnum):
    """Why a must-have is "not met". Every "not met" has exactly one.

    Only ``NOT_FOUND`` is a judgement from absence: jobs are described and none shows the
    skill in words the system recognises. The skill may still be there in other words, so
    it is the one reason a second opinion (the LLM check) may overturn. All the others rest
    on something the profile positively says, and are final.
    """

    NOT_FOUND = "not_found"  # described jobs, skill not shown in recognised words
    ADJACENT_SKILL = "adjacent_skill"  # only a related skill (RabbitMQ for Kafka)
    WEAK_WORDING = "weak_wording"  # only "exposure to", "familiar with"...
    TEAM_TOO_SMALL = "team_too_small"  # a stated team below the required size
    TOO_FEW_YEARS_DOING_IT = "too_few_years_doing_it"  # dated jobs shorter than required
    DIFFERENT_LOCATION = "different_location"  # a different recognised city
    EXPERIENCE_OUT_OF_RANGE = "experience_out_of_range"  # total years too few or too many


class EvidenceQuote(BaseModel):
    """An exact quote from a profile and the field it came from.

    ``source_field`` is a path into the profile, e.g. ``"jobs[0].description"`` or
    ``"city"``. That the quote is an exact substring of that field is checked against
    the profile where assessments are produced.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    quote: str = Field(min_length=1)
    source_field: str = Field(min_length=1)


class RequirementAssessment(BaseModel):
    """How one candidate stands against one requirement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    profile_id: str = Field(min_length=1)
    requirement_id: str = Field(min_length=1)
    verdict: Verdict
    not_met_reason: NotMetReason | None = Field(
        default=None, description='Why "not met"; set exactly when the verdict is not met'
    )
    evidence: EvidenceQuote | None = None
    flags: tuple[AssessmentFlag, ...] = ()

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.verdict is Verdict.MET and self.evidence is None:
            raise ValueError("a 'met' verdict must cite evidence")
        if (self.verdict is Verdict.NOT_MET) != (self.not_met_reason is not None):
            raise ValueError("a reason is required for 'not met', and only for 'not met'")
        return self

    @property
    def is_not_found(self) -> bool:
        """ "Not met" only because nothing in the text showed it: open to a second opinion."""
        return self.not_met_reason is NotMetReason.NOT_FOUND
