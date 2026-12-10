"""Strict against relaxed: who qualifies in each, the overlap, and what is given up."""

from __future__ import annotations

from hiresense.models import (
    AssessmentRecord,
    DecisionSource,
    EvidenceQuote,
    NotMetReason,
    Requirement,
    RequirementAssessment,
    Verdict,
)
from hiresense.shortlist_agent import compare_scenarios

RUST = Requirement.model_validate(
    {"id": "M1", "kind": "must", "category": "skill", "text": "Rust", "source": "brief"}
)
RESEARCH = Requirement.model_validate(
    {
        "id": "M2",
        "kind": "must",
        "category": "skill",
        "text": "published research",
        "source": "brief",
    }
)
MET, UNKNOWN, NOT_MET = Verdict.MET, Verdict.UNKNOWN, Verdict.NOT_MET


def _record(pid: str, requirement: Requirement, verdict: Verdict) -> AssessmentRecord:
    return AssessmentRecord(
        assessment=RequirementAssessment(
            profile_id=pid,
            requirement_id=requirement.id,
            verdict=verdict,
            evidence=(
                EvidenceQuote(quote="Built it.", source_field="jobs[0].description")
                if verdict is MET
                else None
            ),
            not_met_reason=NotMetReason.ADJACENT_SKILL if verdict is NOT_MET else None,
        ),
        # Confirmed by the second opinion, so a "not met" is final.
        decided_by=DecisionSource.LLM_SECOND_OPINION,
    )


RECORDS = [
    *(_record(pid, RUST, MET) for pid in ("A", "B", "C", "D")),
    _record("E", RUST, NOT_MET),
    _record("A", RESEARCH, MET),
    _record("B", RESEARCH, NOT_MET),
    _record("C", RESEARCH, UNKNOWN),
    _record("D", RESEARCH, NOT_MET),
    _record("E", RESEARCH, MET),
]
ORDER = ["A", "B", "C", "D", "E"]


def test_both_scenarios_are_judged_on_the_same_people() -> None:
    comparison = compare_scenarios(
        (RUST, RESEARCH), "M2", RECORDS, ORDER, decision="awaiting the recruiter"
    )

    assert comparison is not None
    assert comparison.strict.qualified == ("A",)
    assert comparison.strict.provisional == ("C",)
    assert comparison.relaxed.qualified == ("A", "B", "C", "D")
    assert comparison.in_both == ("A",)
    assert comparison.only_relaxed == ("B", "C", "D")
    assert [(t.profile_id, t.verdict, t.reason) for t in comparison.trade_offs] == [
        ("B", NOT_MET, "adjacent_skill"),
        ("C", UNKNOWN, None),
        ("D", NOT_MET, "adjacent_skill"),
    ]
    assert "needs the recruiter's approval" in comparison.summary


def test_it_works_whichever_kind_the_requirement_has_now() -> None:
    relaxed_already = RESEARCH.model_copy(update={"kind": "preference", "version": 2})

    comparison = compare_scenarios(
        (RUST, relaxed_already), "M2", RECORDS, ORDER, decision="approved"
    )

    assert comparison is not None
    assert comparison.strict.qualified == ("A",)
    assert len(comparison.relaxed.qualified) == 4
    assert "approved" in comparison.summary


def test_candidates_the_recruiter_dropped_are_in_neither_scenario() -> None:
    comparison = compare_scenarios(
        (RUST, RESEARCH), "M2", RECORDS, ORDER, decision="declined", left_out=("B",)
    )

    assert comparison is not None
    assert "B" not in comparison.relaxed.qualified
    assert "B" not in comparison.only_relaxed


def test_no_comparison_before_anyone_is_checked_on_the_requirement() -> None:
    new = Requirement.model_validate(
        {"id": "FB1_must", "kind": "must", "category": "other", "text": "Go", "source": "feedback"}
    )

    assert compare_scenarios((RUST, new), "FB1_must", RECORDS, ORDER, decision="approved") is None
