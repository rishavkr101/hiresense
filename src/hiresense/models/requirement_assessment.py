"""The verdict for one candidate against one requirement, with the quote that supports it."""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Verdict(StrEnum):
    MET = "met"  # supported by evidence: candidate can be shortlisted
    NOT_MET = "not_met"  # clearly failed: candidate is excluded
    UNKNOWN = "unknown"  # claimed but not shown, or contradictory: candidate is provisional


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
    score: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Calibrated probability; None for rule checks"
    )
    evidence: EvidenceQuote | None = None
    flags: tuple[str, ...] = Field(default=(), description="e.g. stale, contradiction, injection")

    @model_validator(mode="after")
    def _met_needs_evidence(self) -> Self:
        if self.verdict is Verdict.MET and self.evidence is None:
            raise ValueError("a 'met' verdict must cite evidence")
        return self
