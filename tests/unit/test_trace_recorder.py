"""The trace: numbering, spending, cleaning, failures and export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from hiresense.models import LLMCallUsage, RunLimits, RunStatus, StepAction
from hiresense.storage import Database, RunRepository, TraceStepRepository
from hiresense.tracing import (
    REDACTED,
    TracePayloadCleaner,
    TraceRecorder,
    write_trace_jsonl,
)
from tests.manual_clock import ManualClock

USAGE = LLMCallUsage(model="claude-opus-5-5", tokens_in=412, tokens_out=88, cost_usd=0.0034)


class TraceSetup:
    def __init__(self) -> None:
        self.clock = ManualClock()
        database = Database.open(":memory:")
        self.runs = RunRepository(database, self.clock)
        self.steps = TraceStepRepository(database)
        self.recorder = TraceRecorder(
            database, self.runs, self.steps, TracePayloadCleaner(max_text_chars=60), self.clock
        )
        self.run_id = self.runs.create(
            "brief", RunLimits(max_steps=10, max_tokens=10_000, max_cost_usd=0.5)
        ).run_id


@pytest.fixture
def trace() -> TraceSetup:
    return TraceSetup()


def test_steps_are_numbered_and_spending_is_added_to_the_run(trace: TraceSetup) -> None:
    trace.recorder.record(
        trace.run_id, StepAction.PARSE_BRIEF, decision="parsed", latency_ms=900, llm_call=USAGE
    )
    trace.recorder.record(
        trace.run_id, StepAction.SEARCH_PROFILES, decision="12 hits", latency_ms=8
    )

    stored = trace.steps.for_run(trace.run_id)
    usage = trace.runs.get(trace.run_id).usage

    assert [step.seq for step in stored] == [1, 2]
    assert usage.steps == 2
    assert (usage.tokens_in, usage.tokens_out, usage.cost_usd) == (412, 88, 0.0034)


def test_every_llm_step_carries_tokens_cost_and_latency(trace: TraceSetup) -> None:
    """Design test 26: trace rows contain tokens, cost and latency for every LLM step."""
    trace.recorder.record(
        trace.run_id, StepAction.PLAN, decision="search", latency_ms=640, llm_call=USAGE
    )
    trace.recorder.record(trace.run_id, StepAction.RERANK, decision="reranked", latency_ms=55)
    cached = USAGE.model_copy(update={"cost_usd": 0.0, "served_from_cache": True})
    trace.recorder.record(
        trace.run_id, StepAction.WRITE_RATIONALE, decision="written", latency_ms=2, llm_call=cached
    )

    llm_steps = [step for step in trace.steps.for_run(trace.run_id) if step.called_llm]

    assert len(llm_steps) == 2
    for step in llm_steps:
        assert step.llm_call is not None
        assert step.llm_call.tokens_in > 0
        assert step.llm_call.tokens_out > 0
        assert step.llm_call.cost_usd >= 0
        assert step.latency_ms >= 0


def test_llm_usage_cannot_be_half_filled_in() -> None:
    with pytest.raises(ValidationError):
        LLMCallUsage.model_validate({"model": "m", "tokens_in": 10})
    with pytest.raises(ValidationError, match="cache"):
        LLMCallUsage(model="m", tokens_in=1, tokens_out=1, cost_usd=0.01, served_from_cache=True)


def test_a_timed_step_measures_latency(trace: TraceSetup) -> None:
    with trace.recorder.step(
        trace.run_id, StepAction.REVISE_STRATEGY, input={"strategy": "S0_strict", "qualified": 1}
    ) as outcome:
        trace.clock.advance(0.25)
        outcome.output = {"strategy": "S1_expand_terms"}
        outcome.decision = "Only 1 qualified after strict search; expanding to aliases."

    (step,) = trace.steps.for_run(trace.run_id)

    assert step.latency_ms == 250
    assert step.output == {"strategy": "S1_expand_terms"}
    assert step.error is None


def test_a_failed_step_is_recorded_and_the_error_still_raised(trace: TraceSetup) -> None:
    def search_that_times_out() -> None:
        with trace.recorder.step(trace.run_id, StepAction.SEARCH_PROFILES) as outcome:
            outcome.llm_call = USAGE  # spent before failing: still counted
            raise TimeoutError("MCP call timed out")

    with pytest.raises(TimeoutError):
        search_that_times_out()

    (step,) = trace.steps.for_run(trace.run_id)

    assert step.error == "TimeoutError: MCP call timed out"
    assert trace.runs.get(trace.run_id).usage.cost_usd == USAGE.cost_usd


def test_a_step_must_state_its_decision(trace: TraceSetup) -> None:
    with (
        pytest.raises(ValueError, match="decision"),
        trace.recorder.step(trace.run_id, StepAction.REFLECT),
    ):
        pass


def test_secrets_are_redacted_and_long_payloads_cut(trace: TraceSetup) -> None:
    step = trace.recorder.record(
        trace.run_id,
        StepAction.PLAN,
        decision="call with key sk-ant-api03-abcdefghijkl " + "and a long reason " * 30,
        latency_ms=1,
        input={
            "llm_api_key": "anything",
            "approval_token": "tok-123",
            "header": "Bearer abc.def.ghi.jkl",
            "settings_key": SecretStr("hidden"),
            "tokens_in": 5,  # not a secret, despite the word
            "ids": [f"P{n:04d}" for n in range(80)],
            "summary": "x" * 500,
        },
    )

    payload = step.input
    assert isinstance(payload, dict)
    assert payload["llm_api_key"] == REDACTED
    assert payload["approval_token"] == REDACTED
    assert payload["header"] == REDACTED
    assert payload["settings_key"] == REDACTED
    assert payload["tokens_in"] == 5
    assert isinstance(payload["ids"], list)
    assert len(payload["ids"]) == 51  # 50 kept, plus a note of how many more
    assert isinstance(payload["summary"], str)
    assert len(payload["summary"]) == 60
    assert "sk-ant" not in step.decision
    assert len(step.decision) <= 300


def test_models_and_enums_become_plain_json(trace: TraceSetup) -> None:
    step = trace.recorder.record(
        trace.run_id,
        StepAction.STOP,
        decision="stopped",
        latency_ms=0,
        output={"status": RunStatus.STOPPED_BUDGET, "usage": USAGE, "ids": ("P1", "P2")},
    )

    assert step.output == {
        "status": "stopped_budget",
        "usage": {
            "model": "claude-opus-5-5",
            "tokens_in": 412,
            "tokens_out": 88,
            "cost_usd": 0.0034,
            "served_from_cache": False,
        },
        "ids": ["P1", "P2"],
    }


def test_the_trace_exports_as_json_lines_in_order(trace: TraceSetup, tmp_path: Path) -> None:
    trace.recorder.record(
        trace.run_id, StepAction.PARSE_BRIEF, decision="parsed", latency_ms=900, llm_call=USAGE
    )
    trace.recorder.record(trace.run_id, StepAction.SEARCH_PROFILES, decision="hits", latency_ms=8)
    path = tmp_path / "outputs" / "B1" / "trace.jsonl"

    written = write_trace_jsonl(reversed(trace.steps.for_run(trace.run_id)), path)

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert written == 2
    assert [row["seq"] for row in rows] == [1, 2]
    assert rows[0]["tokens_in"] == 412
    assert rows[0]["cost_usd"] == 0.0034
    assert rows[1]["llm_model"] is None
    assert set(rows[0]) >= {"run_id", "timestamp", "action", "decision", "latency_ms", "error"}
