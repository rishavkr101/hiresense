"""The strategy ladder, the stopping rules (design test 10) and the rule-based planner."""

from __future__ import annotations

from pathlib import Path

import pytest

from hiresense.models import Requirement
from hiresense.profile_normalization import CityNormalizer
from hiresense.retrieval import SearchMode, SearchTokenizer, SkillVocabulary
from hiresense.shortlist_agent import (
    LADDER,
    AgentMemory,
    NextStep,
    NextStepKind,
    RoundObservation,
    RuleBasedPlanner,
    SearchState,
    SearchStrategies,
    StoppingRules,
    Strategy,
)

CONFIG = Path(__file__).resolve().parents[2] / "config"
_TOKENIZER = SearchTokenizer.from_yaml_file(CONFIG / "search_vocabulary.yaml")
STRATEGIES = SearchStrategies(
    CityNormalizer.from_yaml_file(CONFIG / "cities.yaml"),
    SkillVocabulary.from_yaml_file(CONFIG / "skill_aliases.yaml", _TOKENIZER),
)
RULES = StoppingRules(target_qualified=5, page_size=10, stall_share=0.10, max_rounds=6)
PLANNER = RuleBasedPlanner(RULES)


def _requirement(rid: str, category: str, text: str, **extra: object) -> Requirement:
    return Requirement.model_validate(
        {"id": rid, "kind": "must", "category": category, "text": text, "source": "brief", **extra}
    )


B4 = (
    _requirement("M1", "location", "Based in Hyderabad"),
    _requirement("M2", "years", "10+ years", min_value=10),
    _requirement("M3", "skill", "Rust"),
    _requirement("M4", "skill", "CUDA", definition="CUDA: writing and tuning GPU kernels."),
)


def _observation(
    strategy: Strategy, *, hits: int, viable: int, qualified: int = 0, round_number: int = 1
) -> RoundObservation:
    return RoundObservation(
        round=round_number,
        strategy=strategy,
        hits=hits,
        viable=viable,
        screened_out=0,
        qualified=qualified,
        provisional=0,
        excluded=hits - viable,
    )


def _memory(*observations: RoundObservation) -> AgentMemory:
    last = observations[-1] if observations else None
    index = 0 if last is None else list(Strategy).index(last.strategy)
    return AgentMemory(observations=observations, rounds=len(observations), strategy_index=index)


# --- the ladder ---


def test_strict_searches_the_skills_as_written_with_the_city_and_years_filters() -> None:
    plan = STRATEGIES.plan(Strategy.STRICT, B4)

    assert (plan.query, plan.mode, plan.expand_terms) == ("Rust; CUDA", SearchMode.KEYWORD, False)
    assert (plan.filters.cities, plan.filters.min_years) == (("Hyderabad",), 10)


def test_expanding_terms_adds_true_synonyms_only() -> None:
    plan = STRATEGIES.plan(Strategy.EXPANDED_TERMS, B4)

    assert plan.expand_terms
    assert {"tokio", "cuda kernels"} <= set(plan.added_terms)
    assert "c++" not in plan.added_terms  # related, not the same skill


def test_meaning_search_uses_definitions_and_related_skills() -> None:
    plan = STRATEGIES.plan(Strategy.MEANING, B4)

    assert plan.mode is SearchMode.HYBRID
    assert "CUDA: writing and tuning GPU kernels." in plan.query
    assert "c++" in plan.added_terms
    assert plan.filters.cities == ("Hyderabad",)


def test_no_rung_drops_the_city_or_years_filter() -> None:
    assert Strategy.MEANING is LADDER[-1]
    for strategy in LADDER:
        plan = STRATEGIES.plan(strategy, B4)
        assert (plan.filters.cities, plan.filters.min_years) == (("Hyderabad",), 10)


def test_city_or_remote_in_the_country_does_not_filter_on_city() -> None:
    """The scorer accepts any city in the country for "Pune or remote India"; a Pune-only
    filter would hide people it accepts (a grade-3 fit in Hyderabad was hidden this way)."""
    b3 = (_requirement("M1", "location", "Pune or remote (India)"), *B4[2:])

    plan = STRATEGIES.plan(Strategy.STRICT, b3)

    assert plan.filters.cities == ()
    assert not plan.filters.include_remote


def test_a_country_with_no_city_does_not_filter_on_city() -> None:
    anywhere = (_requirement("M1", "location", "Based in India"), *B4[2:])

    assert STRATEGIES.plan(Strategy.STRICT, anywhere).filters.cities == ()


def test_one_city_still_filters_on_that_city() -> None:
    plan = STRATEGIES.plan(Strategy.STRICT, B4)

    assert plan.filters.cities == ("Hyderabad",)


# --- stopping ---


def test_enough_qualified_candidates_stop_the_search() -> None:
    decision = RULES.check(_memory(_observation(Strategy.STRICT, hits=8, viable=6, qualified=5)))

    assert decision.stop
    assert not decision.partial


def test_two_meaning_searches_that_find_nothing_usable_end_the_search() -> None:
    """Design test 10: stop on stall. Searching is over; finishing is the rules' choice."""
    memory = _memory(
        _observation(Strategy.MEANING, hits=10, viable=0, qualified=1),
        _observation(Strategy.MEANING, hits=10, viable=0, qualified=1, round_number=2),
    )

    decision = RULES.check(memory)
    menu = PLANNER.menu(memory, B4, {})

    assert decision.state is SearchState.EXHAUSTED
    assert decision.reason.startswith("stalled")
    assert [o.kind for o in menu.options] == [NextStepKind.FINISH]


def test_short_keyword_searches_move_up_the_ladder_instead_of_stalling() -> None:
    memory = _memory(
        _observation(Strategy.STRICT, hits=0, viable=0),
        _observation(Strategy.EXPANDED_TERMS, hits=1, viable=0, round_number=2),
    )

    assert RULES.check(memory).state is SearchState.OPEN
    step = _rule_choice(memory)
    assert (step.kind, step.strategy) == (NextStepKind.SEARCH, Strategy.MEANING)
    assert step.reason.startswith("only 0 qualified after S1_expand_terms")


def test_the_round_limit_stops_with_a_partial_result() -> None:
    observations = tuple(
        _observation(Strategy.STRICT, hits=10, viable=9, round_number=n) for n in range(1, 7)
    )

    decision = RULES.check(_memory(*observations))

    assert decision.stop
    assert decision.partial


def test_rounds_are_counted_again_after_an_approved_change() -> None:
    observations = tuple(
        _observation(Strategy.STRICT, hits=10, viable=9, round_number=n) for n in range(1, 7)
    )
    memory = _memory(*observations).model_copy(update={"pass_start": 6, "strategy_index": 0})

    assert RULES.check(memory).state is SearchState.OPEN
    assert _rule_choice(memory).strategy is Strategy.STRICT  # a new pass starts strict


# --- planning ---


def _rule_choice(memory: AgentMemory, gains: dict[str, int] | None = None) -> NextStep:
    return PLANNER.menu(memory, B4, gains or {}).rule_choice


def test_the_first_search_is_strict_and_the_only_option() -> None:
    menu = PLANNER.menu(AgentMemory(), B4, {})

    assert [(o.kind, o.strategy) for o in menu.options] == [(NextStepKind.SEARCH, Strategy.STRICT)]


def test_a_productive_page_is_followed_by_the_next_page_of_the_same_strategy() -> None:
    step = _rule_choice(_memory(_observation(Strategy.STRICT, hits=10, viable=8)))

    assert step.strategy is Strategy.STRICT
    assert "next page" in step.reason


@pytest.mark.parametrize(
    ("last", "following"),
    [
        (Strategy.STRICT, Strategy.EXPANDED_TERMS),
        (Strategy.EXPANDED_TERMS, Strategy.MEANING),
    ],
)
def test_a_thin_round_moves_one_rung_up(last: Strategy, following: Strategy) -> None:
    step = _rule_choice(_memory(_observation(last, hits=3, viable=1)))

    assert step.strategy is following


def test_any_untried_rung_is_on_the_menu_but_not_finishing_while_search_is_open() -> None:
    menu = PLANNER.menu(_memory(_observation(Strategy.STRICT, hits=3, viable=1)), B4, {})

    assert [o.label() for o in menu.options] == [
        "search with S1_expand_terms",
        "search with S2_meaning",
    ]


def test_after_the_last_rung_the_planner_finishes_when_nothing_can_be_relaxed() -> None:
    step = _rule_choice(_memory(_observation(Strategy.MEANING, hits=3, viable=1)))

    assert step.kind is NextStepKind.FINISH


def test_when_searching_is_exhausted_the_rules_propose_the_change_that_gains_most() -> None:
    memory = _memory(_observation(Strategy.MEANING, hits=3, viable=1, qualified=1))

    menu = PLANNER.menu(memory, B4, {"M3": 1, "M4": 3})

    assert [o.kind for o in menu.options] == [
        NextStepKind.PROPOSE_CHANGE,
        NextStepKind.PROPOSE_CHANGE,
        NextStepKind.FINISH,
    ]
    assert (menu.rule_choice.requirement_id, menu.rule_choice.gain) == ("M4", 3)
    assert "ask the recruiter" in menu.rule_choice.reason


def test_a_change_is_proposed_at_most_once_and_never_for_no_gain() -> None:
    memory = _memory(_observation(Strategy.MEANING, hits=3, viable=1, qualified=1))

    assert _rule_choice(memory, {"M3": 0}).kind is NextStepKind.FINISH
    asked = memory.model_copy(update={"change_proposed": True})
    assert _rule_choice(asked, {"M4": 3}).kind is NextStepKind.FINISH


def test_a_change_is_not_proposed_while_searching_can_still_help() -> None:
    menu = PLANNER.menu(_memory(_observation(Strategy.STRICT, hits=3, viable=1)), B4, {"M4": 3})

    assert NextStepKind.PROPOSE_CHANGE not in {o.kind for o in menu.options}
