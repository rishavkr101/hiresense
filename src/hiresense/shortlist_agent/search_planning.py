"""After each search round: where the search stands, and the moves open to the agent.

Rules decide what is *allowed*; a planner chooses among it. Each round:

1. ``StoppingRules.check`` says where the search stands:
   - enough: at least ``target_qualified`` candidates meet every must-have (stop);
   - limit: the round limit for this set of requirements (stop, partial result);
   - exhausted: nothing more to gain from searching: the last rung found little, or two
     meaning searches in a row found under 10% new usable candidates (stalled). Counted are
     new candidates not excluded by a failed must-have: hybrid search always fills its page,
     so new ids alone never dwindle;
   - open: searching can still help.
2. ``RuleBasedPlanner.menu`` lists the valid moves with a reason each, and the rules' own
   choice. Open: another page of the same strategy (only after a full, useful page) or any
   rung not yet tried. Finishing is not offered while searching is open: too few qualify,
   and a broader search hasn't been tried yet, so stopping would only return a thinner list.
   Diminishing returns end the search through the stall rule instead. Exhausted: finish,
   or, once per run and only when too few qualify, propose turning one must-have into a
   preference: a request to the recruiter, never applied without their approval.
3. The LLM planner may pick any option on the menu instead (planner_task.py); code accepts
   nothing that is not on it, and the rules' choice stands whenever the LLM can't answer.

A short keyword search is not a stall: on a hard brief it is exactly the signal to search
more broadly, so the agent moves up the ladder instead of stopping.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from hiresense.models import Requirement
from hiresense.shortlist_agent.agent_memory import LADDER, AgentMemory, RoundObservation, Strategy


class SearchState(StrEnum):
    OPEN = "open"
    ENOUGH = "enough"
    LIMIT = "limit"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True, slots=True)
class StopDecision:
    state: SearchState
    reason: str

    @property
    def stop(self) -> bool:
        """The search ends now, with no further choice to make."""
        return self.state in (SearchState.ENOUGH, SearchState.LIMIT)

    @property
    def partial(self) -> bool:
        return self.state is SearchState.LIMIT


class NextStepKind(StrEnum):
    SEARCH = "search"
    FINISH = "finish"
    PROPOSE_CHANGE = "propose_change"  # ask the recruiter: make this must-have a preference


@dataclass(frozen=True, slots=True)
class NextStep:
    kind: NextStepKind
    strategy: Strategy | None
    reason: str
    requirement_id: str | None = None  # for a proposed change
    gain: int = 0  # for a proposed change: candidates it would qualify

    def label(self) -> str:
        """How the option is shown to the LLM planner and in the trace."""
        if self.kind is NextStepKind.SEARCH:
            return f"search with {self.strategy}"
        if self.kind is NextStepKind.PROPOSE_CHANGE:
            return (
                f"ask the recruiter whether {self.requirement_id} can be a preference "
                f"(+{self.gain} qualified if they agree)"
            )
        return "finish and draft the shortlist"


@dataclass(frozen=True, slots=True)
class PlanningMenu:
    state: StopDecision
    options: tuple[NextStep, ...]  # every move allowed now; never empty
    rule_choice: NextStep  # one of the options: what the rules would do


_BROAD_STRATEGIES = frozenset({Strategy.MEANING})


class StoppingRules:
    def __init__(
        self,
        *,
        target_qualified: int = 5,
        page_size: int = 15,
        stall_share: float = 0.10,
        stall_rounds: int = 2,
        max_rounds: int = 6,
    ) -> None:
        self.target_qualified = target_qualified
        self.page_size = page_size
        self.stall_share = stall_share
        self.stall_rounds = stall_rounds
        self.max_rounds = max_rounds

    def check(self, memory: AgentMemory) -> StopDecision:
        """Rounds are counted per set of requirements: an approved change starts afresh."""
        rounds = memory.pass_observations
        last = rounds[-1] if rounds else None
        if last is None:
            return StopDecision(SearchState.OPEN, "no search yet")
        if last.qualified >= self.target_qualified:
            return StopDecision(
                SearchState.ENOUGH, f"{last.qualified} candidates meet every must-have"
            )
        if len(rounds) >= self.max_rounds:
            return StopDecision(
                SearchState.LIMIT, f"round limit reached ({self.max_rounds} searches)"
            )
        recent = rounds[-self.stall_rounds :]
        if len(recent) == self.stall_rounds and all(self._stalled(o) for o in recent):
            return StopDecision(
                SearchState.EXHAUSTED,
                f"stalled: {self.stall_rounds} broad searches in a row found under "
                f"{self.stall_share:.0%} new usable candidates",
            )
        if memory.strategy_index >= len(LADDER) - 1 and not self.page_was_productive(last):
            return StopDecision(SearchState.EXHAUSTED, "every search strategy has been tried")
        return StopDecision(SearchState.OPEN, f"{last.qualified} qualified so far")

    def _stalled(self, observation: RoundObservation) -> bool:
        return (
            observation.strategy in _BROAD_STRATEGIES
            and observation.viable < self.stall_share * self.page_size
        )

    def page_was_productive(self, observation: RoundObservation) -> bool:
        """Still finding plenty: a full page, most of it usable. Worth another page."""
        return observation.hits >= self.page_size and observation.viable >= self.page_size / 2


class RuleBasedPlanner:
    """Lists the valid moves and walks the ladder, one observation at a time."""

    def __init__(self, rules: StoppingRules) -> None:
        self._rules = rules

    def menu(
        self,
        memory: AgentMemory,
        requirements: Sequence[Requirement],
        gains: Mapping[str, int],
    ) -> PlanningMenu:
        """``gains``: must-have id -> candidates already read who would qualify if it were a
        preference (see ``candidate_standing.relaxation_gains``)."""
        state = self._rules.check(memory)
        last = memory.pass_observations[-1] if memory.pass_observations else None
        finish = NextStep(NextStepKind.FINISH, None, state.reason)
        if last is None:
            start = NextStep(
                NextStepKind.SEARCH, LADDER[0], "start with the must-haves exactly as written"
            )
            return PlanningMenu(state, (start,), start)
        if state.state is SearchState.EXHAUSTED:
            options = (*self._proposals(memory, requirements, gains, last), finish)
            return PlanningMenu(state, options, options[0])  # the biggest gain, else finish

        searches: list[NextStep] = []
        if self._rules.page_was_productive(last):
            searches.append(
                NextStep(
                    NextStepKind.SEARCH,
                    last.strategy,
                    f"{last.strategy} found {last.viable} usable of {last.hits}: next page",
                )
            )
        for following in LADDER[memory.strategy_index + 1 :]:
            searches.append(NextStep(NextStepKind.SEARCH, following, _why_change(last, following)))
        options = tuple(searches) or (finish,)
        return PlanningMenu(state, options, options[0])

    def _proposals(
        self,
        memory: AgentMemory,
        requirements: Sequence[Requirement],
        gains: Mapping[str, int],
        last: RoundObservation,
    ) -> tuple[NextStep, ...]:
        if memory.change_proposed or last.qualified >= self._rules.target_qualified:
            return ()
        texts = {r.id: r.text for r in requirements if r.is_must_have}
        ranked = sorted(
            ((rid, gain) for rid, gain in gains.items() if gain > 0 and rid in texts),
            key=lambda item: -item[1],
        )
        return tuple(
            NextStep(
                NextStepKind.PROPOSE_CHANGE,
                None,
                f"only {last.qualified} qualified and no search strategy left; {gain} "
                f"candidate(s) read so far fail only {texts[rid]!r}: ask the recruiter whether "
                "it can be a preference instead",
                requirement_id=rid,
                gain=gain,
            )
            for rid, gain in ranked
        )


def _why_change(last: RoundObservation, following: Strategy) -> str:
    found = (
        f"only {last.qualified} qualified after {last.strategy} "
        f"({last.hits} new, {last.viable} usable, {last.screened_out} screened out)"
    )
    purpose = {
        Strategy.EXPANDED_TERMS: "adding synonyms",
        Strategy.MEANING: "searching by meaning, with related skills",
    }.get(following, "trying the next strategy")
    return f"{found}; {purpose}"
