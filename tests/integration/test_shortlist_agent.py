"""The agent end to end on the real dataset (mock LLM, hashing embedder, MCP in-process).

Design tests 6, 8, 9, 15, 16 and 17, plus resuming in a new agent and carrying on when a
search fails.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hiresense.container import Container
from hiresense.models import (
    DecisionSource,
    RequirementSource,
    RunStatus,
    StepAction,
    TraceStep,
    Verdict,
)
from hiresense.shortlist_agent import RunStateError, Standing, standing
from tests.agent_fixture import ROOT, build_container, connected_tools

pytestmark = pytest.mark.anyio

BRIEFS = {b["id"]: b["text"] for b in json.loads((ROOT / "data" / "briefs.json").read_text())}
B2_ANSWERS = [
    "An engineer who builds machine-learning or LLM-powered features and ships them to "
    "production. Pure reporting or BI work does not count.",
    "Bengaluru only.",
    "3 or more years of experience.",
    "No specific tool is required.",
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
def container() -> Container:
    return build_container()


def _steps(container: Container, run_id: str, action: StepAction) -> list[TraceStep]:
    return [s for s in container.trace_step_repository.for_run(run_id) if s.action is action]


async def _run(container: Container, brief_id: str) -> str:
    agent = container.shortlist_agent
    run = agent.start(BRIEFS[brief_id], brief_id=brief_id)
    async with connected_tools(container) as tools:
        run = await agent.advance(run.run_id, tools)
    return run.run_id


async def test_a_vague_brief_pauses_for_questions_before_any_search(container: Container) -> None:
    """Design test 6."""
    run_id = await _run(container, "B2")

    run = container.run_repository.get(run_id)
    assert run.status is RunStatus.AWAITING_CLARIFICATION
    assert container.shortlist_agent.memory(run_id).clarification_questions
    assert _steps(container, run_id, StepAction.SEARCH_PROFILES) == []
    assert container.requirement_repository.active(run_id) == ()


async def test_answers_resume_the_run_with_requirements_from_the_clarification(
    container: Container,
) -> None:
    agent = container.shortlist_agent
    run_id = await _run(container, "B2")
    questions = agent.memory(run_id).clarification_questions

    agent.answer_clarification(run_id, list(zip(questions, B2_ANSWERS, strict=True)))
    async with connected_tools(container) as tools:
        run = await agent.advance(run_id, tools)

    assert run.status is RunStatus.AWAITING_APPROVAL
    requirements = container.requirement_repository.active(run_id)
    assert {r.source for r in requirements} == {RequirementSource.CLARIFICATION}
    assert _steps(container, run_id, StepAction.RECEIVE_CLARIFICATION)
    draft = agent.draft(run_id)
    assert draft is not None
    assert draft.members


async def test_answering_when_not_asked_is_refused(container: Container) -> None:
    run_id = await _run(container, "B5")

    with pytest.raises(RunStateError, match="not waiting for answers"):
        container.shortlist_agent.answer_clarification(run_id, [("Which city?", "Pune")])


async def test_a_hard_brief_changes_strategy_twice_with_the_reason_in_the_trace(
    container: Container,
) -> None:
    """Design test 8: at least two strategy changes on B4, each with its trigger."""
    run_id = await _run(container, "B4")

    changes = _steps(container, run_id, StepAction.REVISE_STRATEGY)
    assert len(changes) >= 2
    for change in changes:
        assert isinstance(change.input, dict)  # the observation that triggered it
        assert {"strategy", "hits", "qualified"} <= set(change.input)
        assert isinstance(change.output, dict)
        assert change.output["strategy"] != change.input["strategy"]
        assert change.decision.startswith("only ")
    assert container.run_repository.get(run_id).strategy_version == 1 + len(changes)


async def test_hitting_a_limit_gives_a_partial_result_with_the_reason() -> None:
    """Design test 9."""
    small = build_container(max_steps=8)
    run_id = await _run(small, "B1")

    run = small.run_repository.get(run_id)
    draft = small.shortlist_agent.draft(run_id)
    assert run.status is RunStatus.AWAITING_APPROVAL
    assert draft is not None
    assert draft.partial
    assert draft.stop_reason.startswith("step limit reached")
    assert _steps(small, run_id, StepAction.STOP)


@pytest.mark.parametrize("brief_id", ["B1", "B3", "B4", "B5"])
async def test_the_lists_follow_the_verdicts(container: Container, brief_id: str) -> None:
    """Design tests 15, 16, 17: at most five on the shortlist, each meeting every must-have;
    an unknown only on the provisional list; a failed must-have on neither."""
    run_id = await _run(container, brief_id)
    draft = container.shortlist_agent.draft(run_id)
    assert draft is not None
    must_haves = [r for r in container.requirement_repository.active(run_id) if r.is_must_have]
    current = container.assessment_repository.current(run_id)

    def place(profile_id: str) -> Standing:
        return standing(
            must_haves, (r.assessment for r in current if r.assessment.profile_id == profile_id)
        )

    assert 1 <= len(draft.members) <= 5
    for entry in draft.members:
        assert place(entry.profile_id) is Standing.QUALIFIED
        assert len(entry.evidence) == len(must_haves)
    for entry in draft.provisional:
        assert place(entry.profile_id) is Standing.PROVISIONAL  # unchecked "not found" = unknown
        assert entry.unconfirmed
    listed = {e.profile_id for e in (*draft.members, *draft.provisional)}
    for record in current:
        if record.assessment.verdict is Verdict.NOT_MET and any(
            r.id == record.assessment.requirement_id for r in must_haves
        ):
            assert record.assessment.profile_id not in listed


async def test_not_found_cases_are_left_unknown_without_the_llm(container: Container) -> None:
    run_id = await _run(container, "B3")

    unchecked = [
        r
        for r in container.assessment_repository.current(run_id)
        if r.decided_by is DecisionSource.UNCHECKED
    ]
    assert unchecked
    assert all(r.assessment.verdict is Verdict.UNKNOWN for r in unchecked)


async def test_a_paused_run_continues_in_a_new_process(tmp_path: Path) -> None:
    database = tmp_path / "runs.db"
    first = build_container(database_path=database)
    run_id = await _run(first, "B2")
    first.database.close()

    second = build_container(database_path=database)  # a fresh process: nothing in memory
    agent = second.shortlist_agent
    questions = agent.memory(run_id).clarification_questions
    agent.answer_clarification(run_id, list(zip(questions, B2_ANSWERS, strict=True)))
    async with connected_tools(second) as tools:
        run = await agent.advance(run_id, tools)

    assert run.status is RunStatus.AWAITING_APPROVAL
    seqs = [s.seq for s in second.trace_step_repository.for_run(run_id)]
    assert seqs == list(range(1, len(seqs) + 1))


async def test_a_failed_search_is_recorded_and_the_run_carries_on() -> None:
    container = build_container()
    agent = container.shortlist_agent
    run = agent.start(BRIEFS["B5"], brief_id="B5")

    class BrokenSearch:
        """The real tools, except that every search fails."""

        def __init__(self, tools: object) -> None:
            self._tools = tools

        def __getattr__(self, name: str) -> object:
            return getattr(self._tools, name)

        async def search_profiles(self, *args: object, **kwargs: object) -> object:
            from hiresense.mcp_client import ToolCallFailedError

            raise ToolCallFailedError("search_profiles", ["TimeoutError: no reply"])

    async with connected_tools(container) as tools:
        final = await agent.advance(run.run_id, BrokenSearch(tools))  # type: ignore[arg-type]

    assert final.status is RunStatus.AWAITING_APPROVAL
    draft = agent.draft(run.run_id)
    assert draft is not None
    assert draft.members == ()
