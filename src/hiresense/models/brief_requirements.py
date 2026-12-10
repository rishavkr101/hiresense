"""Structured requirements extracted from a brief.

Requirements are immutable value objects. A change to a must-have is never an in-place
edit: it is a new ``Requirement`` with a higher ``version``, which only takes effect once
an approval is attached (enforced by the policy layer).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RequirementKind(StrEnum):
    MUST = "must"  # failing one excludes the candidate
    PREFERENCE = "preference"  # affects ranking only, never excludes
    INFERRED = "inferred"  # implied by the brief; the agent's inference, not the user's words
    UNKNOWN = "unknown"  # a gap worth a clarifying question


class RequirementCategory(StrEnum):
    SKILL = "skill"
    LOCATION = "location"
    YEARS = "years"
    TITLE = "title"
    INDUSTRY = "industry"  # e.g. fintech, product company
    OTHER = "other"


class RequirementSource(StrEnum):
    BRIEF = "brief"
    INFERRED = "inferred"
    CLARIFICATION = "clarification"
    FEEDBACK = "feedback"


class Requirement(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    kind: RequirementKind
    text: str = Field(min_length=1, description='e.g. "Kafka" or "5-8 years"')
    category: RequirementCategory
    any_of: tuple[str, ...] | None = Field(
        default=None, description='OR group, e.g. ("Go", "Java"): meeting any one is enough'
    )
    min_value: float | None = Field(default=None, ge=0)
    max_value: float | None = Field(default=None, ge=0)
    source: RequirementSource
    definition: str | None = Field(
        default=None,
        description=(
            "One line saying what the requirement means in practice, written when the brief "
            "is parsed (e.g. 'Incident handling: on-call duty, incident response, "
            "postmortems'). Used for meaning matching; the text is used when absent."
        ),
    )
    source_quote: str | None = Field(
        default=None,
        description=(
            "The exact words in the brief (or clarification) this requirement came from, "
            "e.g. 'strong Java and Kafka'. Checked to be a substring when the brief is parsed."
        ),
    )
    version: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(f"min_value {self.min_value} > max_value {self.max_value}")
        if self.any_of is not None and len(self.any_of) < 2:
            raise ValueError("any_of needs at least two alternatives; use text for one")
        return self

    @property
    def is_must_have(self) -> bool:
        return self.kind is RequirementKind.MUST

    @property
    def meaning(self) -> str:
        """What meaning matching compares against: the definition, else the text."""
        return self.definition or self.text


class ParsedBrief(BaseModel):
    """The brief after understanding: four buckets plus questions and assumptions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    requirements: tuple[Requirement, ...]
    clarifying_questions: tuple[str, ...] = ()
    blocking: bool = Field(
        default=False, description="True when must-haves can't be determined: ask before searching"
    )
    assumptions: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        ids = [r.id for r in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("requirement ids must be unique")
        if self.blocking and not self.clarifying_questions:
            raise ValueError("a blocking brief must come with clarifying questions")
        return self

    def of_kind(self, kind: RequirementKind) -> tuple[Requirement, ...]:
        return tuple(r for r in self.requirements if r.kind is kind)

    @property
    def must_haves(self) -> tuple[Requirement, ...]:
        return self.of_kind(RequirementKind.MUST)
