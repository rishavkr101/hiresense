"""Verdicts are a history; a second opinion may only follow a "not found"."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from hiresense.models import (
    AssessmentRecord,
    DecisionSource,
    EvidenceQuote,
    NotMetReason,
    RequirementAssessment,
    RunLimits,
    Verdict,
)
from hiresense.storage import (
    AssessmentRepository,
    Database,
    RunRepository,
    SecondOpinionNotAllowedError,
)
from tests.manual_clock import ManualClock

QUOTE = EvidenceQuote(
    quote="Carried the pager one week in four.", source_field="jobs[0].description"
)


def _record(
    verdict: Verdict,
    decided_by: DecisionSource = DecisionSource.RULES,
    *,
    reason: NotMetReason | None = None,
    requirement_id: str = "M3",
) -> AssessmentRecord:
    return AssessmentRecord(
        assessment=RequirementAssessment(
            profile_id="P0006",
            requirement_id=requirement_id,
            verdict=verdict,
            not_met_reason=reason,
            evidence=QUOTE if verdict is Verdict.MET else None,
        ),
        decided_by=decided_by,
    )


NOT_FOUND = _record(Verdict.NOT_MET, reason=NotMetReason.NOT_FOUND)


@pytest.fixture
def stored() -> tuple[AssessmentRepository, str]:
    database, clock = Database.open(":memory:"), ManualClock()
    run = RunRepository(database, clock).create(
        "brief", RunLimits(max_steps=5, max_tokens=100, max_cost_usd=1)
    )
    return AssessmentRepository(database, clock), run.run_id


def test_a_second_opinion_adds_to_the_history_and_becomes_current(
    stored: tuple[AssessmentRepository, str],
) -> None:
    repository, run_id = stored
    repository.append(run_id, [NOT_FOUND])
    confirmed = _record(Verdict.MET, DecisionSource.LLM_SECOND_OPINION)

    repository.append(run_id, [confirmed])

    assert repository.current(run_id) == [confirmed]
    assert repository.history(run_id, "P0006", "M3") == [NOT_FOUND, confirmed]


def test_one_current_verdict_per_candidate_and_requirement(
    stored: tuple[AssessmentRepository, str],
) -> None:
    repository, run_id = stored
    other = _record(Verdict.UNKNOWN, requirement_id="M4")
    repository.append(run_id, [NOT_FOUND, other])
    repository.append(run_id, [_record(Verdict.UNKNOWN, DecisionSource.UNCHECKED)])

    current = repository.current(run_id)

    assert [(r.assessment.requirement_id, r.decided_by) for r in current] == [
        ("M3", DecisionSource.UNCHECKED),
        ("M4", DecisionSource.RULES),
    ]


@pytest.mark.parametrize(
    "first",
    [
        _record(Verdict.NOT_MET, reason=NotMetReason.DIFFERENT_LOCATION),
        _record(Verdict.NOT_MET, reason=NotMetReason.ADJACENT_SKILL),
        _record(Verdict.UNKNOWN),
        _record(Verdict.MET),
    ],
)
def test_a_second_opinion_cannot_touch_any_other_verdict(
    stored: tuple[AssessmentRepository, str], first: AssessmentRecord
) -> None:
    repository, run_id = stored
    repository.append(run_id, [first])

    with pytest.raises(SecondOpinionNotAllowedError):
        repository.append(run_id, [_record(Verdict.MET, DecisionSource.LLM_SECOND_OPINION)])

    assert repository.current(run_id) == [first]


def test_a_second_opinion_needs_a_verdict_to_follow(
    stored: tuple[AssessmentRepository, str],
) -> None:
    repository, run_id = stored

    with pytest.raises(SecondOpinionNotAllowedError):
        repository.append(run_id, [_record(Verdict.MET, DecisionSource.LLM_SECOND_OPINION)])


def test_a_second_opinion_cannot_invent_a_new_reason_to_exclude(
    stored: tuple[AssessmentRepository, str],
) -> None:
    repository, run_id = stored
    repository.append(run_id, [NOT_FOUND])
    new_reason = _record(
        Verdict.NOT_MET, DecisionSource.LLM_SECOND_OPINION, reason=NotMetReason.WEAK_WORDING
    )

    with pytest.raises(SecondOpinionNotAllowedError):
        repository.append(run_id, [new_reason])

    confirmed_absent = _record(
        Verdict.NOT_MET, DecisionSource.LLM_SECOND_OPINION, reason=NotMetReason.NOT_FOUND
    )
    repository.append(run_id, [confirmed_absent])  # confirming "not found" is allowed


def test_a_batch_with_one_bad_record_stores_nothing(
    stored: tuple[AssessmentRepository, str],
) -> None:
    repository, run_id = stored
    good = _record(Verdict.UNKNOWN, requirement_id="M4")
    bad = _record(Verdict.MET, DecisionSource.LLM_SECOND_OPINION)

    with pytest.raises(SecondOpinionNotAllowedError):
        repository.append(run_id, [good, bad])

    assert repository.current(run_id) == []


def test_a_case_never_checked_can_only_be_unknown() -> None:
    with pytest.raises(ValidationError, match="unknown"):
        _record(Verdict.MET, DecisionSource.UNCHECKED)
