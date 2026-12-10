"""A paused run survives the service stopping: everything is reloaded from the file."""

from __future__ import annotations

from pathlib import Path

from hiresense.container import Container
from hiresense.models import (
    AssessmentRecord,
    DecisionSource,
    LLMCallUsage,
    NotMetReason,
    Requirement,
    RequirementAssessment,
    RunStatus,
    StepAction,
    Verdict,
)
from hiresense.settings import Settings
from tests.manual_clock import ManualClock

USAGE = LLMCallUsage(model="claude-opus-5-5", tokens_in=300, tokens_out=60, cost_usd=0.0024)


def _container(database_path: Path) -> Container:
    settings = Settings(_env_file=None, database_path=database_path)
    return Container(settings, ManualClock())


def test_a_paused_run_resumes_where_it_stopped(tmp_path: Path) -> None:
    database_path = tmp_path / "hiresense.db"

    # --- before the restart: parse, pause for clarification ---
    first = _container(database_path)
    run = first.run_repository.create("Rockstar data person for our AI stuff", first.run_limits)
    first.trace_recorder.record(
        run.run_id, StepAction.PARSE_BRIEF, decision="too vague", latency_ms=800, llm_call=USAGE
    )
    first.requirement_repository.add_active(
        run.run_id,
        [
            Requirement.model_validate(
                {"id": "M1", "kind": "must", "category": "skill", "text": "ML", "source": "brief"}
            )
        ],
    )
    first.assessment_repository.append(
        run.run_id,
        [
            AssessmentRecord(
                assessment=RequirementAssessment(
                    profile_id="P0028",
                    requirement_id="M1",
                    verdict=Verdict.NOT_MET,
                    not_met_reason=NotMetReason.NOT_FOUND,
                ),
                decided_by=DecisionSource.RULES,
                trace_seq=1,
            )
        ],
    )
    first.run_repository.set_status(run.run_id, RunStatus.AWAITING_CLARIFICATION)
    first.database.close()

    # --- after the restart: a fresh container on the same file ---
    second = _container(database_path)
    resumed = second.run_repository.get(run.run_id)

    assert resumed.status is RunStatus.AWAITING_CLARIFICATION
    assert resumed.usage.tokens == 360
    assert [r.id for r in second.requirement_repository.active(run.run_id)] == ["M1"]
    assert second.assessment_repository.current(run.run_id)[0].assessment.is_not_found

    next_step = second.trace_recorder.record(
        run.run_id, StepAction.RECEIVE_CLARIFICATION, decision="answers received", latency_ms=3
    )
    assert next_step.seq == 2  # numbering continues; nothing was lost or repeated
    assert [s.action for s in second.trace_step_repository.for_run(run.run_id)] == [
        StepAction.PARSE_BRIEF,
        StepAction.RECEIVE_CLARIFICATION,
    ]
