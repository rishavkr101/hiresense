"""Reading recruiter feedback: the rule-based reader and the checks on the LLM's reading."""

from __future__ import annotations

import pytest

from hiresense.llm import InvalidDraftError
from hiresense.models import Requirement
from hiresense.shortlist_agent import (
    FeedbackEffectKind,
    FeedbackRequest,
    FeedbackTask,
    read_feedback_with_rules,
)
from hiresense.shortlist_agent.feedback_task import EffectDraft, FeedbackDraft
from hiresense.shortlist_agent.recruiter_feedback import clean_term


def _requirement(rid: str, kind: str, text: str) -> Requirement:
    return Requirement.model_validate(
        {"id": rid, "kind": kind, "category": "skill", "text": text, "source": "brief"}
    )


REQUIREMENTS = (
    _requirement("M1", "must", "Kafka"),
    _requirement("M2", "must", "published research"),
    _requirement("P1", "preference", "Product company background"),
    _requirement("P2", "preference", "experience with Kubernetes"),
)
LISTED = ("P0042", "P0107", "P0019")


def _read(text: str) -> list[tuple[FeedbackEffectKind, str | None]]:
    effects = read_feedback_with_rules(FeedbackRequest(text, REQUIREMENTS, LISTED))
    return [(e.kind, e.profile_id or e.requirement_id or e.term) for e in effects]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Reject P0042, Kafka too shallow", [(FeedbackEffectKind.DROP, "P0042")]),
        ("p0107 is not a fit", [(FeedbackEffectKind.DROP, "P0107")]),
        ("Move P0019 down please", [(FeedbackEffectKind.DEMOTE, "P0019")]),
        ("Prefer product companies over service companies", [(FeedbackEffectKind.PREFER, "P1")]),
        ("Prefer candidates with fintech experience", [(FeedbackEffectKind.PREFER, "fintech")]),
        ("Look for more fintech people", [(FeedbackEffectKind.SEARCH_MORE, "fintech")]),
        ("Make Kubernetes mandatory", [(FeedbackEffectKind.PROPOSE_MUST, "P2")]),
        ("Make Terraform a must-have", [(FeedbackEffectKind.PROPOSE_MUST, "Terraform")]),
        ("Published research is optional", [(FeedbackEffectKind.PROPOSE_PREFERENCE, "M2")]),
        ("Looks good to me", [(FeedbackEffectKind.NONE, None)]),
    ],
)
def test_plain_phrasings_are_read_as_effects(
    text: str, expected: list[tuple[FeedbackEffectKind, str | None]]
) -> None:
    assert _read(text) == expected


def test_several_sentences_give_several_effects() -> None:
    assert _read("Reject P0042, Kafka too shallow. Prefer product companies.") == [
        (FeedbackEffectKind.DROP, "P0042"),
        (FeedbackEffectKind.PREFER, "P1"),
    ]


def test_only_candidates_on_the_draft_can_be_dropped() -> None:
    assert _read("Reject P9999") == [(FeedbackEffectKind.NONE, None)]


def test_only_the_first_requirement_change_is_kept() -> None:
    assert _read("Make Terraform mandatory. Published research is optional.") == [
        (FeedbackEffectKind.PROPOSE_MUST, "Terraform")
    ]


def test_making_an_existing_must_have_mandatory_changes_nothing() -> None:
    (effect,) = read_feedback_with_rules(
        FeedbackRequest("Make Kafka mandatory", REQUIREMENTS, LISTED)
    )
    assert effect.kind is FeedbackEffectKind.NONE
    assert "already a must-have" in effect.reason


def test_only_an_existing_must_have_can_be_made_optional() -> None:
    assert _read("Golang is optional") == [(FeedbackEffectKind.NONE, None)]


@pytest.mark.parametrize(
    ("raw", "term"),
    [
        ("candidates from product companies over service companies", "product companies"),
        ("people with fintech experience", "fintech"),
        ("the Kubernetes background", "Kubernetes"),
    ],
)
def test_the_term_is_cut_free_of_the_words_around_it(raw: str, term: str) -> None:
    assert clean_term(raw) == term


# --- the LLM's reading, checked by code ---

TASK = FeedbackTask()
REQUEST = FeedbackRequest("whatever the recruiter wrote", REQUIREMENTS, LISTED)


def _effect(kind: str, **fields: str | None) -> EffectDraft:
    values: dict[str, str | None] = {"profile_id": None, "requirement_id": None, "term": None}
    values.update(fields)
    return EffectDraft(kind=kind, reason="from the feedback", **values)  # type: ignore[arg-type]


def test_a_valid_reading_becomes_effects() -> None:
    draft = FeedbackDraft(
        effects=[
            _effect("drop", profile_id="p0042"),
            _effect("prefer", requirement_id="P1"),
            _effect("propose_preference", requirement_id="M2"),
        ]
    )

    effects = TASK.interpret(draft, REQUEST)

    assert [(e.kind, e.profile_id or e.requirement_id) for e in effects] == [
        (FeedbackEffectKind.DROP, "P0042"),  # the listed spelling
        (FeedbackEffectKind.PREFER, "P1"),
        (FeedbackEffectKind.PROPOSE_PREFERENCE, "M2"),
    ]


@pytest.mark.parametrize(
    ("effects", "problem"),
    [
        ([_effect("drop", profile_id="P9999")], "listed candidates"),
        ([_effect("prefer", requirement_id="M1")], "not a preference"),
        ([_effect("propose_preference", requirement_id="P1")], "existing must-have"),
        ([_effect("propose_must", requirement_id="M1")], "already a must-have"),
        ([_effect("search_more")], "term to search for"),
        (
            [
                _effect("propose_must", term="Go"),
                _effect("propose_preference", requirement_id="M2"),
            ],
            "at most one requirement change",
        ),
        ([], "at least one effect"),
    ],
)
def test_an_invalid_reading_is_refused(effects: list[EffectDraft], problem: str) -> None:
    with pytest.raises(InvalidDraftError, match=problem):
        TASK.interpret(FeedbackDraft(effects=effects), REQUEST)


def test_without_the_llm_the_rules_read_the_feedback() -> None:
    request = FeedbackRequest("Reject P0042, Kafka too shallow", REQUIREMENTS, LISTED)

    (effect,) = TASK.fallback(request)

    assert (effect.kind, effect.profile_id) == (FeedbackEffectKind.DROP, "P0042")


def test_the_llm_sees_each_candidate_with_flags_naming_their_requirement() -> None:
    from hiresense.shortlist_agent import ListedCandidate

    request = FeedbackRequest(
        "rank people whose research is stale lower",
        REQUIREMENTS,
        ("P0042",),
        (
            ListedCandidate(
                profile_id="P0042",
                place="shortlist #1",
                title="Staff ML Engineer",
                flags=("stale: published research",),
                unconfirmed=(),
            ),
        ),
    )

    message = TASK.user_message(request)

    assert "- P0042 (shortlist #1): Staff ML Engineer; flags: stale: published research" in message
    assert "<feedback>\nrank people whose research is stale lower\n</feedback>" in message
