"""What the agent remembers about a run between steps, and across pauses and restarts.

Saved as one JSON document on the run after every state change; resuming a run means
loading it and carrying on from the run's status. ``version`` lets a later release read (or
refuse) memory written by an earlier one.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from hiresense.models import ShortlistMember, ShortlistSubmission
from hiresense.profile_tools import SearchFilters
from hiresense.retrieval import SearchMode

MEMORY_VERSION: Final = 1


class Strategy(StrEnum):
    """The search strategy ladder, tried in this order."""

    STRICT = "S0_strict"  # the must-have terms as written, with the city and years filters
    EXPANDED_TERMS = "S1_expand_terms"  # plus true synonyms (Kafka: Apache Kafka, Confluent)
    MEANING = "S2_meaning"  # what each must-have means, plus related skills, hybrid search


# No rung drops the city or years filter: the filters read location and years exactly as the
# scorer does, so a looser search would only read people the scorer then excludes (D27).
LADDER: Final = (Strategy.STRICT, Strategy.EXPANDED_TERMS, Strategy.MEANING)


class SearchPlan(BaseModel):
    """One search, as the agent will ask the profile server for it."""

    model_config = ConfigDict(frozen=True)

    strategy: Strategy
    query: str
    mode: SearchMode
    expand_terms: bool = False
    filters: SearchFilters = SearchFilters()
    added_terms: tuple[str, ...] = ()  # what this strategy added to the query


class RoundObservation(BaseModel):
    """What one search round found, as the reflect step sees it."""

    model_config = ConfigDict(frozen=True)

    round: int = Field(ge=1)
    strategy: Strategy
    hits: int  # new candidates the search returned (seen ones are excluded from it)
    viable: int  # of those, the ones not excluded by a failed must-have
    screened_out: int
    qualified: int  # totals so far, over everyone assessed in the run
    provisional: int
    excluded: int

    def summary(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class EvidenceLine(BaseModel):
    model_config = ConfigDict(frozen=True)

    requirement_id: str
    requirement: str
    quote: str
    source_field: str
    decided_by: str


class ShortlistEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    profile_id: str
    rank: int = Field(ge=1)
    standing: Literal["qualified", "provisional"]
    title: str | None
    city: str | None
    strength: float | None  # cross-encoder evidence strength; None without the model
    evidence: tuple[EvidenceLine, ...]  # the must-haves met, each with its exact quote
    unconfirmed: tuple[str, ...] = ()  # must-haves still unknown (provisional only)
    preferences_met: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()  # e.g. "injection", "contradiction", "stale"
    rationale: str = ""


class DraftShortlist(BaseModel):
    """The result the recruiter reviews: at most 5 qualified, then the provisional list."""

    model_config = ConfigDict(frozen=True)

    members: tuple[ShortlistEntry, ...]
    provisional: tuple[ShortlistEntry, ...]
    more_qualified_ids: tuple[str, ...] = ()  # qualified, but beyond the five
    assessed: int
    excluded: int
    exclusion_reasons: dict[str, int] = {}
    stop_reason: str
    partial: bool  # stopped by a limit before the search was finished

    def submission(self) -> ShortlistSubmission:
        """What the recruiter approves and the agent saves."""
        return ShortlistSubmission(
            members=tuple(
                ShortlistMember(profile_id=e.profile_id, rationale=e.rationale)
                for e in self.members
            ),
            provisional=tuple(
                ShortlistMember(profile_id=e.profile_id, rationale=e.rationale)
                for e in self.provisional
            ),
        )


class RequirementChange(BaseModel):
    """A proposed change to a must-have, waiting for the recruiter."""

    model_config = ConfigDict(frozen=True)

    requirement_id: str
    requirement: str  # its text, for the recruiter
    version: int  # the proposed version
    approval_id: str
    reason: str
    gain: int  # candidates already read who would qualify


class AgentMemory(BaseModel):
    model_config = ConfigDict(frozen=True)

    version: int = MEMORY_VERSION
    clarification_questions: tuple[str, ...] = ()
    clarification_answers: tuple[tuple[str, str], ...] = ()
    strategy_index: int = 0  # position in LADDER
    rounds: int = 0
    seen_ids: tuple[str, ...] = ()  # every candidate assessed, in the order first found
    thin_ids_read: bool = False
    observations: tuple[RoundObservation, ...] = ()
    pending_search: SearchPlan | None = None  # planned, not yet run
    found_ids: tuple[str, ...] = ()  # returned by the last search, not yet read and scored
    found_screened_out: int = 0
    stop_reason: str | None = None
    partial: bool = False
    draft: DraftShortlist | None = None
    # A must-have change: at most one proposal per run; approved, it starts a new pass.
    change_proposed: bool = False
    pending_change: RequirementChange | None = None
    pass_start: int = 0  # index into observations where the current pass began

    @property
    def strategy(self) -> Strategy:
        return LADDER[min(self.strategy_index, len(LADDER) - 1)]

    @property
    def last_observation(self) -> RoundObservation | None:
        return self.observations[-1] if self.observations else None

    @property
    def pass_observations(self) -> tuple[RoundObservation, ...]:
        """The rounds searched with the current requirements."""
        return self.observations[self.pass_start :]
