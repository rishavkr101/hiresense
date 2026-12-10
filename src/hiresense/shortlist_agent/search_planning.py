"""After each search round: stop, or choose the next search (and say why).

Stopping, in this order:
1. enough: at least ``target_qualified`` candidates meet every must-have;
2. stalled: two broad searches in a row (meaning or relaxed) found almost nothing usable.
   Counted are new candidates not excluded by a failed must-have, as a share of the page:
   hybrid search always returns a full page, so new ids alone never dwindle. Keyword
   searches coming back short is not a stall: on a hard brief it is the expected signal to
   search more broadly, so it moves the agent up the ladder instead of stopping it;
3. the round limit;
4. no strategies left to try.

Otherwise the rule-based planner picks the next search: the same strategy again (a new page)
when the last round was still finding plenty, else the next rung of the ladder. Each choice
comes with the observation that triggered it, for the trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from hiresense.shortlist_agent.agent_memory import LADDER, AgentMemory, RoundObservation, Strategy


@dataclass(frozen=True, slots=True)
class StopDecision:
    stop: bool
    reason: str
    partial: bool = False  # a limit cut the search short


class NextStepKind(StrEnum):
    SEARCH = "search"
    FINISH = "finish"


@dataclass(frozen=True, slots=True)
class NextStep:
    kind: NextStepKind
    strategy: Strategy | None
    reason: str


_BROAD_STRATEGIES = frozenset({Strategy.MEANING, Strategy.RELAXED})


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
        last = memory.last_observation
        if last is None:
            return StopDecision(False, "no search yet")
        if last.qualified >= self.target_qualified:
            return StopDecision(True, f"{last.qualified} candidates meet every must-have")
        recent = memory.observations[-self.stall_rounds :]
        if len(recent) == self.stall_rounds and all(self._stalled(o) for o in recent):
            return StopDecision(
                True,
                f"stalled: {self.stall_rounds} broad searches in a row found under "
                f"{self.stall_share:.0%} new usable candidates",
            )
        if memory.rounds >= self.max_rounds:
            return StopDecision(
                True, f"round limit reached ({self.max_rounds} searches)", partial=True
            )
        if memory.strategy_index >= len(LADDER) - 1 and not self.page_was_productive(last):
            return StopDecision(True, "every search strategy has been tried")
        return StopDecision(False, f"{last.qualified} qualified so far; searching on")

    def _stalled(self, observation: RoundObservation) -> bool:
        return (
            observation.strategy in _BROAD_STRATEGIES
            and observation.viable < self.stall_share * self.page_size
        )

    def page_was_productive(self, observation: RoundObservation) -> bool:
        """Still finding plenty: a full page, most of it usable. Worth another page."""
        return observation.hits >= self.page_size and observation.viable >= self.page_size / 2


class RuleBasedPlanner:
    """Walks the strategy ladder, one observation at a time."""

    def __init__(self, rules: StoppingRules) -> None:
        self._rules = rules

    def next_step(self, memory: AgentMemory) -> NextStep:
        last = memory.last_observation
        if last is None:
            return NextStep(
                NextStepKind.SEARCH, LADDER[0], "start with the must-haves exactly as written"
            )
        if self._rules.page_was_productive(last):
            return NextStep(
                NextStepKind.SEARCH,
                last.strategy,
                f"{last.strategy} found {last.viable} usable of {last.hits}: next page",
            )
        if memory.strategy_index + 1 >= len(LADDER):
            return NextStep(NextStepKind.FINISH, None, "every search strategy has been tried")
        following = LADDER[memory.strategy_index + 1]
        return NextStep(NextStepKind.SEARCH, following, _why_change(last, following))


def _why_change(last: RoundObservation, following: Strategy) -> str:
    found = (
        f"only {last.qualified} qualified after {last.strategy} "
        f"({last.hits} new, {last.viable} usable, {last.screened_out} screened out)"
    )
    purpose = {
        Strategy.EXPANDED_TERMS: "adding synonyms",
        Strategy.MEANING: "searching by meaning, with related skills",
        Strategy.RELAXED: "dropping the city and years filters; they are checked afterwards",
    }.get(following, "trying the next strategy")
    return f"{found}; {purpose}"
