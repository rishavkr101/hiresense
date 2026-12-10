"""Runs and requirements: saving, loading, state and limits."""

from __future__ import annotations

import pytest

from hiresense.models import (
    LLMCallUsage,
    Requirement,
    RunLimits,
    RunStatus,
    RunUsage,
)
from hiresense.storage import Database, RequirementRepository, RunNotFoundError, RunRepository
from tests.manual_clock import ManualClock

LIMITS = RunLimits(max_steps=3, max_tokens=1000, max_cost_usd=0.10)


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def runs(clock: ManualClock) -> RunRepository:
    return RunRepository(Database.open(":memory:"), clock)


def test_a_new_run_starts_parsing_with_nothing_spent(runs: RunRepository) -> None:
    created = runs.create("Senior backend engineer, Bengaluru", LIMITS, brief_id="B1")

    loaded = runs.get(created.run_id)

    assert loaded == created
    assert loaded.status is RunStatus.PARSING
    assert loaded.usage == RunUsage()
    assert loaded.limits == LIMITS


def test_an_unknown_run_is_reported(runs: RunRepository) -> None:
    with pytest.raises(RunNotFoundError):
        runs.get("run_missing")
    with pytest.raises(RunNotFoundError):
        runs.set_status("run_missing", RunStatus.PLANNING)


def test_status_changes_are_saved_and_time_stamped(runs: RunRepository, clock: ManualClock) -> None:
    run = runs.create("brief", LIMITS)
    clock.advance(60)

    paused = runs.set_status(run.run_id, RunStatus.AWAITING_CLARIFICATION)

    assert paused.status.is_paused
    assert paused.updated_at > run.updated_at
    assert paused.created_at == run.created_at


def test_strategy_changes_are_counted(runs: RunRepository) -> None:
    run = runs.create("brief", LIMITS)

    assert runs.advance_strategy(run.run_id).strategy_version == 2


def test_steps_add_their_spending_to_the_run(runs: RunRepository) -> None:
    run = runs.create("brief", LIMITS)
    usage = LLMCallUsage(model="m", tokens_in=100, tokens_out=20, cost_usd=0.01)

    assert runs.add_step(run.run_id, usage) == 1
    assert runs.add_step(run.run_id, None) == 2

    spent = runs.get(run.run_id).usage
    assert spent == RunUsage(steps=2, tokens_in=100, tokens_out=20, cost_usd=0.01)


@pytest.mark.parametrize(
    ("usage", "reached"),
    [
        (RunUsage(steps=2, tokens_in=500, cost_usd=0.05), None),
        (RunUsage(steps=3), "step limit"),
        (RunUsage(steps=1, tokens_in=900, tokens_out=100), "token limit"),
        (RunUsage(steps=1, cost_usd=0.10), "cost limit"),
    ],
)
def test_the_first_limit_reached_is_named(
    runs: RunRepository, usage: RunUsage, reached: str | None
) -> None:
    run = runs.create("brief", LIMITS).model_copy(update={"usage": usage})

    found = run.exceeded_limit()

    assert (found is None) if reached is None else (found is not None and reached in found)


def test_paused_and_finished_states() -> None:
    assert RunStatus.AWAITING_APPROVAL.is_paused
    assert not RunStatus.PLANNING.is_paused
    assert RunStatus.SAVED.is_finished
    assert not RunStatus.STOPPED_BUDGET.is_finished  # it still goes to approval


def test_requirements_round_trip_and_the_newest_active_version_wins(
    clock: ManualClock,
) -> None:
    database = Database.open(":memory:")
    run = RunRepository(database, clock).create("brief", LIMITS)
    requirements = RequirementRepository(database, clock)
    kafka = Requirement.model_validate(
        {
            "id": "M2",
            "kind": "must",
            "category": "skill",
            "text": "Kafka",
            "source": "brief",
            "definition": "Kafka: building or running event streams in production.",
        }
    )
    city = Requirement.model_validate(
        {"id": "M1", "kind": "must", "category": "location", "text": "Bengaluru", "source": "brief"}
    )
    requirements.add_active(run.run_id, [city, kafka])
    requirements.add_active(run.run_id, [kafka.model_copy(update={"text": "Kafka", "version": 2})])

    active = requirements.active(run.run_id)

    assert [(r.id, r.version) for r in active] == [("M1", 1), ("M2", 2)]
    assert active[1].definition == kafka.definition
