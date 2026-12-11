"""What the agent remembers about a run between steps, and across pauses and restarts.

Saved as one JSON document on the run after every state change; resuming a run means
loading it and carrying on from the run's status. ``version`` lets a later release read (or
refuse) memory written by an earlier one.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from hiresense.models import RequirementKind, ShortlistMember, ShortlistSubmission
from hiresense.profile_tools import SearchFilters
from hiresense.retrieval import SearchMode
from hiresense.shortlist_agent.recruiter_feedback import RecruiterFeedback
from hiresense.shortlist_agent.scenario_comparison import ChangeDecision, ScenarioComparison

MEMORY_VERSION: Final = 1


class Strategy(StrEnum):
    """The search strategy ladder, tried in this order."""

    STRICT = "S0_strict"  # the must-have terms as written, with the city and years filters
    EXPANDED_TERMS = "S1_expand_terms"  # plus true synonyms (Kafka: Apache Kafka, Confluent)
    MEANING = "S2_meaning"  # what each must-have means, plus related skills, hybrid search
    FEEDBACK = "feedback_search"  # one search the recruiter asked for; not a rung of the ladder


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
    # Kept out only by a "not found" the LLM did not get to check (limit reached, or no
    # LLM): not excluded and not provisional. A person can ask for them to be checked.
    unchecked_ids: tuple[str, ...] = ()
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
    gain: int  # candidates already read who would qualify (when it becomes a preference)
    to_kind: RequirementKind = RequirementKind.PREFERENCE
    origin: Literal["agent", "feedback"] = "agent"
    new_requirement: bool = False  # a must-have the brief didn't have (from feedback)

    def describe(self) -> str:
        if self.new_requirement:
            return f"add {self.requirement!r} as a must-have"
        return f"make {self.requirement!r} a {self.to_kind.value.replace('must', 'must-have')}"


class RankingAdjustments(BaseModel):
    """What the recruiter's feedback changed for this run (information, not learning)."""

    model_config = ConfigDict(frozen=True)

    dropped_ids: tuple[str, ...] = ()  # left out of both lists
    demoted_ids: tuple[str, ...] = ()  # after everyone else in their list
    preference_weights: dict[str, float] = {}  # requirement id -> weight; default 1

    def weight(self, requirement_id: str) -> float:
        return self.preference_weights.get(requirement_id, 1.0)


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
    # Requirements the recruiter has decided on (approved or declined a change): the agent
    # never offers to change them again.
    settled_requirement_ids: tuple[str, ...] = ()
    second_opinions_used: int = 0  # LLM checks so far; the limit is per run
    checked_before_proposing: bool = False  # "not found" cases checked before any proposal
    # Recruiter feedback on the draft, and what it changed.
    feedback: tuple[RecruiterFeedback, ...] = ()
    adjustments: RankingAdjustments = RankingAdjustments()
    feedback_search: bool = False  # the next search was asked for in feedback
    # Strict vs relaxed, for the requirement a proposed change is about.
    scenario_target: str | None = None
    scenario_decision: ChangeDecision = "awaiting the recruiter"
    scenarios: ScenarioComparison | None = None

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
