"""A stored verdict: the assessment plus who decided it and against which requirement version.

Assessments are kept as a history, never overwritten. When the LLM's second opinion
moves "not met" to "met", a new record is added and the rules' original verdict stays,
so the audit trail shows both. A candidate's current verdict is their latest record.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hiresense.models.requirement_assessment import RequirementAssessment, Verdict


class DecisionSource(StrEnum):
    RULES = "rules"  # the evidence scorer and rule checks
    LLM_SECOND_OPINION = "llm_second_opinion"  # the LLM re-checked a "not found"
    UNCHECKED = "unchecked"  # sent for a second opinion but not checked (budget, no LLM)

    @property
    def is_second_opinion(self) -> bool:
        """Decided after the rules, about a "not found" verdict (checked or not)."""
        return self is not DecisionSource.RULES


class AssessmentRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    assessment: RequirementAssessment
    decided_by: DecisionSource
    requirement_version: int = Field(default=1, ge=1)
    trace_seq: int | None = Field(default=None, ge=1, description="The step that decided it")

    @model_validator(mode="after")
    def _unchecked_means_unknown(self) -> Self:
        if self.decided_by is DecisionSource.UNCHECKED and (
            self.assessment.verdict is not Verdict.UNKNOWN
        ):
            raise ValueError("a case that was never checked can only be 'unknown'")
        return self
