"""The LLM planner and rationale writer: what code accepts from the model, and the fallbacks."""

from __future__ import annotations

import pytest

from hiresense.llm import InvalidDraftError
from hiresense.models import Requirement
from hiresense.shortlist_agent import (
    EvidenceLine,
    NextStep,
    NextStepKind,
    PlannerTask,
    PlanningMenu,
    PlanningRequest,
    RationaleRequest,
    RationaleTask,
    SearchState,
    ShortlistEntry,
    StopDecision,
    Strategy,
)
from hiresense.shortlist_agent.planner_task import PlanDraft
from hiresense.shortlist_agent.rationale_task import RationaleDraft, RationaleDraftItem

RUST = Requirement.model_validate(
    {"id": "M3", "kind": "must", "category": "skill", "text": "Rust", "source": "brief"}
)
SEARCH_S2 = NextStep(NextStepKind.SEARCH, Strategy.MEANING, "only 1 qualified; by meaning")
FINISH = NextStep(NextStepKind.FINISH, None, "1 qualified so far")
MENU = PlanningMenu(
    StopDecision(SearchState.OPEN, "1 qualified so far"), (SEARCH_S2, FINISH), SEARCH_S2
)
PLANNING = PlanningRequest(MENU, (RUST,), ())
PLANNER = PlannerTask()


def test_the_planner_takes_the_chosen_option_with_the_models_reason() -> None:
    step = PLANNER.interpret(
        PlanDraft(option=2, reason="  Few fits exist;   stop here. "), PLANNING
    )

    assert step.kind is NextStepKind.FINISH
    assert step.reason == "Few fits exist; stop here."


@pytest.mark.parametrize("option", [0, 3, -1])
def test_an_option_not_on_the_menu_is_refused(option: int) -> None:
    with pytest.raises(InvalidDraftError, match="from 1 to 2"):
        PLANNER.interpret(PlanDraft(option=option, reason="because"), PLANNING)


def test_a_choice_needs_a_reason() -> None:
    with pytest.raises(InvalidDraftError, match="give a reason"):
        PLANNER.interpret(PlanDraft(option=1, reason="  "), PLANNING)


def test_without_the_llm_the_rules_choice_stands() -> None:
    assert PLANNER.fallback(PLANNING) is SEARCH_S2


def test_the_planner_sees_the_numbered_options_and_where_the_search_stands() -> None:
    message = PLANNER.user_message(PLANNING)

    assert "1. search with S2_meaning: only 1 qualified; by meaning" in message
    assert "2. finish and draft the shortlist" in message
    assert "M3 (must, skill): Rust" in message


# --- rationales ---


def _entry(pid: str, quote: str, *, unconfirmed: tuple[str, ...] = ()) -> ShortlistEntry:
    line = EvidenceLine(
        requirement_id="M3",
        requirement="Rust",
        quote=quote,
        source_field="jobs[0].description",
        decided_by="rules",
    )
    return ShortlistEntry(
        profile_id=pid,
        rank=1,
        standing="provisional" if unconfirmed else "qualified",
        title=None,
        city=None,
        strength=None,
        evidence=(line,),
        unconfirmed=unconfirmed,
        rationale=f"template for {pid}",
    )


ENTRIES = RationaleRequest(
    (
        _entry("P1", "Built a Rust inference server."),
        _entry("P2", "Wrote Rust services.", unconfirmed=("CUDA",)),
    )
)
WRITER = RationaleTask()


def _draft(**texts: str) -> RationaleDraft:
    return RationaleDraft(
        rationales=[RationaleDraftItem(profile_id=pid, rationale=t) for pid, t in texts.items()]
    )


def test_rationales_quoting_the_evidence_are_accepted() -> None:
    texts = WRITER.interpret(
        _draft(
            P1='Strong Rust: "Built a Rust inference server".',
            P2='Rust shown ("Wrote Rust services..."); CUDA still to confirm.',
        ),
        ENTRIES,
    )

    assert texts["P1"] == 'Strong Rust: "Built a Rust inference server".'


def test_a_quote_the_evidence_does_not_contain_is_refused() -> None:
    with pytest.raises(InvalidDraftError, match="not in that candidate's evidence"):
        WRITER.interpret(
            _draft(P1='Led "a team of 40 Rust engineers".', P2="Rust shown; CUDA unconfirmed."),
            ENTRIES,
        )


def test_quoting_a_label_the_model_was_given_is_accepted() -> None:
    texts = WRITER.interpret(
        _draft(P1="Rust shown.", P2='Rust shown; "CUDA" is still "unconfirmed".'), ENTRIES
    )

    assert texts["P2"] == 'Rust shown; "CUDA" is still "unconfirmed".'


def test_a_quote_with_a_different_hyphen_character_is_accepted() -> None:
    entries = RationaleRequest((_entry("P1", "Hand-tuned CUDA kernels."),))

    texts = WRITER.interpret(_draft(P1='Shown: "Hand\u2011tuned CUDA kernels".'), entries)

    assert "P1" in texts


def test_another_candidates_quote_is_refused() -> None:
    with pytest.raises(InvalidDraftError, match="P2"):
        WRITER.interpret(_draft(P1="Rust shown.", P2='"Built a Rust inference server."'), ENTRIES)


def test_every_candidate_gets_exactly_one_rationale() -> None:
    with pytest.raises(InvalidDraftError, match="exactly one rationale"):
        WRITER.interpret(_draft(P1="Rust shown."), ENTRIES)


def test_without_the_llm_the_template_rationales_stay() -> None:
    assert WRITER.fallback(ENTRIES) == {"P1": "template for P1", "P2": "template for P2"}


def test_the_writer_never_sees_more_than_the_evidence() -> None:
    message = WRITER.user_message(ENTRIES)

    assert message.startswith("<candidate_evidence>")
    assert '- Rust: met, "Built a Rust inference server."' in message
    assert "- CUDA: unconfirmed" in message
