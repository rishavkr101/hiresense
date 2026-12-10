"""Recruiter feedback and the scenario comparison, end to end (mock LLM, MCP in-process).

Design test 24: feedback ("reject P..., Kafka too shallow") changes the ranking and is
recorded with its effect. Plus: preferences, an extra search, must-have changes asked for in
feedback (still only applied after approval), feedback that changes nothing, and the B4
comparison of the brief as written against the brief with one must-have relaxed.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from hiresense.container import Container
from hiresense.models import RequirementKind, RequirementSource, RunStatus, StepAction, Verdict
from hiresense.shortlist_agent import FeedbackEffectKind, RunStateError
from tests.agent_fixture import ROOT, build_container, connected_tools

pytestmark = pytest.mark.anyio

BRIEFS = {b["id"]: b["text"] for b in json.loads((ROOT / "data" / "briefs.json").read_text())}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _draft_run(container: Container, brief_id: str, decide: bool | None = True) -> str:
    agent = container.shortlist_agent
    run = agent.start(BRIEFS[brief_id], brief_id=brief_id)
    async with connected_tools(container) as tools:
        run = await agent.advance(run.run_id, tools)
        if run.status is RunStatus.AWAITING_REQUIREMENT_APPROVAL and decide is not None:
            agent.decide_requirement_change(run.run_id, approve=decide)
            run = await agent.advance(run.run_id, tools)
    return run.run_id


async def _refine(container: Container, run_id: str, text: str) -> RunStatus:
    agent = container.shortlist_agent
    async with connected_tools(container) as tools:
        await agent.refine(run_id, text)
        return (await agent.advance(run_id, tools)).status


async def _decide(container: Container, run_id: str, *, approve: bool) -> RunStatus:
    agent = container.shortlist_agent
    async with connected_tools(container) as tools:
        agent.decide_requirement_change(run_id, approve=approve)
        return (await agent.advance(run_id, tools)).status


def _members(container: Container, run_id: str) -> list[str]:
    draft = container.shortlist_agent.draft(run_id)
    assert draft is not None
    return [e.profile_id for e in draft.members]


def _actions(container: Container, run_id: str) -> list[StepAction]:
    return [s.action for s in container.trace_step_repository.for_run(run_id)]


def _requirement(container: Container, run_id: str, word: str) -> Any:
    (found,) = [
        r for r in container.requirement_repository.active(run_id) if word in r.text.lower()
    ]
    return found


# --- feedback that re-ranks ---


async def test_rejecting_a_candidate_changes_the_ranking_and_is_recorded_with_its_effect() -> None:
    """Design test 24."""
    container = build_container()
    run_id = await _draft_run(container, "B1")
    before = _members(container, run_id)
    rejected = before[0]

    status = await _refine(container, run_id, f"Reject {rejected}, Kafka too shallow")

    assert status is RunStatus.AWAITING_APPROVAL
    after = _members(container, run_id)
    assert rejected not in after
    assert after != before
    draft = container.shortlist_agent.draft(run_id)
    assert draft is not None
    assert draft.exclusion_reasons.get("recruiter_feedback") == 1
    (stored,) = container.feedback_repository.for_run(run_id)
    assert stored.text == f"Reject {rejected}, Kafka too shallow"
    assert stored.profile_id == rejected
    assert isinstance(stored.effect, dict)
    assert stored.effect["effects"][0]["kind"] == "drop"  # type: ignore[index, call-overload]
    (applied,) = [
        s
        for s in container.trace_step_repository.for_run(run_id)
        if s.action is StepAction.APPLY_FEEDBACK
    ]
    assert "for this run only" in (applied.decision or "")


async def test_a_dropped_candidate_stays_out_after_more_feedback() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B1")
    first, second = _members(container, run_id)[:2]

    await _refine(container, run_id, f"Reject {first}")
    await _refine(container, run_id, f"Move {second} down")

    members = _members(container, run_id)
    assert first not in members
    assert members[-1] == second


async def test_preferring_an_existing_preference_moves_people_who_meet_it_up() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B3")
    kubernetes = _requirement(container, run_id, "kubernetes")

    await _refine(container, run_id, "Prefer Kubernetes")

    memory = container.shortlist_agent.memory(run_id)
    assert memory.adjustments.weight(kubernetes.id) == 2.0
    draft = memory.draft
    assert draft is not None
    met = [kubernetes.text in e.preferences_met for e in draft.members]
    assert met == sorted(met, reverse=True)  # everyone meeting it comes first


async def test_a_new_preference_is_checked_on_everyone_already_read() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B1")

    await _refine(container, run_id, "Prefer candidates with Spring Boot experience")

    preference = _requirement(container, run_id, "spring boot")
    assert preference.kind is RequirementKind.PREFERENCE
    assert preference.source is RequirementSource.FEEDBACK
    checked = {
        r.assessment.profile_id
        for r in container.assessment_repository.current(run_id)
        if r.assessment.requirement_id == preference.id
    }
    assert set(_members(container, run_id)) <= checked


async def test_asking_for_more_people_runs_one_more_search_then_re_ranks() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B1")
    searches_before = _actions(container, run_id).count(StepAction.SEARCH_PROFILES)

    status = await _refine(container, run_id, "Look for more fintech people")

    assert status is RunStatus.AWAITING_APPROVAL
    assert _actions(container, run_id).count(StepAction.SEARCH_PROFILES) == searches_before + 1
    search = [
        s
        for s in container.trace_step_repository.for_run(run_id)
        if s.action is StepAction.SEARCH_PROFILES
    ][-1]
    assert search.strategy == "feedback_search"


async def test_feedback_that_changes_nothing_leaves_the_draft_as_it_is() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B5")
    before = container.shortlist_agent.draft(run_id)

    status = await _refine(container, run_id, "Looks good to me")

    assert status is RunStatus.AWAITING_APPROVAL
    assert container.shortlist_agent.draft(run_id) == before
    (feedback,) = container.shortlist_agent.memory(run_id).feedback
    assert [e.kind for e in feedback.effects] == [FeedbackEffectKind.NONE]
    assert feedback.read_by == "rules"


async def test_feedback_is_refused_unless_a_draft_is_waiting() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B4", decide=None)  # waiting on a requirement change

    with pytest.raises(RunStateError, match="not waiting for feedback"):
        await container.shortlist_agent.refine(run_id, "Reject P0001")


async def test_feedback_belongs_to_its_run_only() -> None:
    """In-session state, not learning: a new run of the same brief starts without it."""
    container = build_container()
    first = await _draft_run(container, "B1")
    rejected = _members(container, first)[0]
    await _refine(container, first, f"Reject {rejected}")

    second = await _draft_run(container, "B1")

    assert rejected in _members(container, second)
    assert container.shortlist_agent.memory(second).feedback == ()


# --- must-have changes asked for in feedback still need approval ---


async def test_making_a_preference_mandatory_is_only_proposed() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B3")

    agent = container.shortlist_agent
    await agent.refine(run_id, "Make Kubernetes mandatory")

    run = container.run_repository.get(run_id)
    change = agent.memory(run_id).pending_change
    assert run.status is RunStatus.AWAITING_REQUIREMENT_APPROVAL
    assert change is not None
    assert (change.origin, change.to_kind) == ("feedback", RequirementKind.MUST)
    assert _requirement(container, run_id, "kubernetes").kind is RequirementKind.PREFERENCE
    scenarios = agent.memory(run_id).scenarios
    assert scenarios is not None
    assert scenarios.decision == "awaiting the recruiter"
    assert len(scenarios.strict.qualified) <= len(scenarios.relaxed.qualified)


async def test_an_approved_feedback_change_applies_and_everyone_listed_meets_it() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B3")
    await container.shortlist_agent.refine(run_id, "Make Kubernetes mandatory")

    status = await _decide(container, run_id, approve=True)

    assert status is RunStatus.AWAITING_APPROVAL
    kubernetes = _requirement(container, run_id, "kubernetes")
    assert kubernetes.kind is RequirementKind.MUST
    current = {
        (r.assessment.profile_id, r.assessment.requirement_id): r.assessment.verdict
        for r in container.assessment_repository.current(run_id)
    }
    assert all(current[(pid, kubernetes.id)] is Verdict.MET for pid in _members(container, run_id))


async def test_a_declined_feedback_change_goes_back_to_the_draft_without_searching() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B3")
    before = _members(container, run_id)
    await container.shortlist_agent.refine(run_id, "Make Kubernetes mandatory")
    searches = _actions(container, run_id).count(StepAction.SEARCH_PROFILES)

    status = await _decide(container, run_id, approve=False)

    assert status is RunStatus.AWAITING_APPROVAL
    assert _requirement(container, run_id, "kubernetes").kind is RequirementKind.PREFERENCE
    assert _actions(container, run_id).count(StepAction.SEARCH_PROFILES) == searches
    assert _members(container, run_id) == before


async def test_a_new_must_have_from_feedback_is_checked_on_everyone_once_approved() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B5")
    await container.shortlist_agent.refine(run_id, "Make Terraform mandatory")
    change = container.shortlist_agent.memory(run_id).pending_change
    assert change is not None
    assert change.new_requirement

    status = await _decide(container, run_id, approve=True)

    # The agent never offers to relax a must-have the recruiter has just decided on.
    assert status is RunStatus.AWAITING_APPROVAL
    terraform = _requirement(container, run_id, "terraform")
    assert (terraform.kind, terraform.source) == (RequirementKind.MUST, RequirementSource.FEEDBACK)
    assert any(
        s.action is StepAction.ASSESS_CANDIDATES and "added since" in (s.decision or "")
        for s in container.trace_step_repository.for_run(run_id)
    )
    current = {
        (r.assessment.profile_id, r.assessment.requirement_id): r.assessment.verdict
        for r in container.assessment_repository.current(run_id)
    }
    assert all(current[(pid, terraform.id)] is Verdict.MET for pid in _members(container, run_id))


# --- the hard-to-fill comparison (B4) ---


async def test_b4_compares_the_brief_as_written_with_research_relaxed() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B4", decide=None)

    pending = container.shortlist_agent.memory(run_id).scenarios
    assert pending is not None
    assert pending.requirement == "published research"
    assert pending.decision == "awaiting the recruiter"
    assert len(pending.relaxed.qualified) > len(pending.strict.qualified)

    await _decide(container, run_id, approve=True)

    final = container.shortlist_agent.memory(run_id).scenarios
    assert final is not None
    assert final.decision == "approved"
    assert set(final.in_both) == set(final.strict.qualified)
    assert final.only_relaxed
    assert all(t.gives_up == "published research" for t in final.trade_offs)
    assert {t.verdict for t in final.trade_offs} <= {Verdict.NOT_MET, Verdict.UNKNOWN}


async def test_a_declined_relaxation_keeps_the_comparison_for_the_record() -> None:
    container = build_container()
    run_id = await _draft_run(container, "B4", decide=False)

    scenarios = container.shortlist_agent.memory(run_id).scenarios
    assert scenarios is not None
    assert scenarios.decision == "declined"
    assert _members(container, run_id) == list(scenarios.strict.qualified[:5])


async def test_not_found_cases_are_checked_before_relaxing_a_must_have_is_proposed() -> None:
    """Someone who meets the must-have in other words is no reason to relax it."""
    container = build_container()
    run_id = await _draft_run(container, "B4", decide=None)

    steps = container.trace_step_repository.for_run(run_id)
    (proposal,) = [s for s in steps if s.action is StepAction.PROPOSE_REQUIREMENT_CHANGE]
    checks = [s for s in steps if s.action is StepAction.SECOND_OPINION]
    assert checks
    assert checks[0].seq < proposal.seq
    assert container.shortlist_agent.memory(run_id).checked_before_proposing


async def test_the_second_opinion_limit_holds_for_the_whole_run() -> None:
    container = build_container(max_second_opinions=2)
    run_id = await _draft_run(container, "B4", decide=True)  # two assessment rounds

    assert container.shortlist_agent.memory(run_id).second_opinions_used <= 2
