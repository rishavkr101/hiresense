"""The gateway: repair, fallback, budget, recorded replies and modes, with a scripted model."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from hiresense.llm import (
    CompletionStop,
    InvalidDraftError,
    LLMGateway,
    LLMProviderError,
    LLMTask,
    PriceTable,
    RecordedResponses,
    TaskOutcome,
    UnknownModelPriceError,
)
from hiresense.models import RunLimits, StepAction
from hiresense.settings import LLMMode
from hiresense.storage import Database, RunRepository, TraceStepRepository
from hiresense.tracing import TracePayloadCleaner, TraceRecorder
from tests.manual_clock import ManualClock
from tests.scripted_chat_client import ScriptedChatClient, reply

PRICES = PriceTable.from_yaml_file(Path(__file__).resolve().parents[2] / "config" / "prices.yaml")
GOOD = '{"answer": "Kafka", "number": 3}'
NEGATIVE = '{"answer": "Kafka", "number": -1}'


class AnswerDraft(BaseModel):
    answer: str
    number: int


class AnswerTask(LLMTask[str, AnswerDraft, str]):
    name = "answer"
    action = StepAction.PLAN
    draft_model = AnswerDraft
    max_output_tokens = 500
    system_prompt = "Answer the question."

    def user_message(self, task_input: str) -> str:
        return task_input

    def interpret(self, draft: AnswerDraft, task_input: str) -> str:
        if draft.number < 0:
            raise InvalidDraftError(["number must not be negative"])
        return draft.answer

    def fallback(self, task_input: str) -> str:
        return "rule-based answer"

    def describe_input(self, task_input: str) -> object:
        return {"question": task_input}


class Harness:
    def __init__(
        self,
        tmp_path: Path,
        client: ScriptedChatClient | None,
        *,
        mode: LLMMode = LLMMode.LIVE,
        limits: RunLimits | None = None,
        reuse_recordings: bool = True,
    ) -> None:
        clock = ManualClock()
        database = Database.open(":memory:")
        self.runs = RunRepository(database, clock)
        self.steps = TraceStepRepository(database)
        recorder = TraceRecorder(database, self.runs, self.steps, TracePayloadCleaner(), clock)
        self.recordings = RecordedResponses(tmp_path / "recordings")
        self.client = client
        self.gateway = LLMGateway(
            mode,
            client,
            self.recordings,
            PRICES,
            self.runs,
            recorder,
            provider="scripted",
            model="claude-opus-5-5",
            reuse_recordings=reuse_recordings,
        )
        self.run_id = self.runs.create(
            "brief", limits or RunLimits(max_steps=20, max_tokens=50_000, max_cost_usd=0.5)
        ).run_id

    def ask(self, question: str = "Which streaming platform?"):  # type: ignore[no-untyped-def]
        return self.gateway.run(AnswerTask(), question, self.run_id)


def test_a_valid_answer_is_used_and_priced(tmp_path: Path) -> None:
    harness = Harness(tmp_path, ScriptedChatClient([reply(GOOD)]))

    result = harness.ask()

    assert (result.value, result.outcome) == ("Kafka", TaskOutcome.LLM)
    assert result.llm_call is not None
    assert result.llm_call.cost_usd == pytest.approx((100 * 4 + 50 * 20) / 1_000_000)
    (step,) = harness.steps.for_run(harness.run_id)
    assert step.seq == result.trace_seq
    assert step.llm_call == result.llm_call
    assert harness.runs.get(harness.run_id).usage.cost_usd == pytest.approx(0.0014)


def test_malformed_json_is_repaired_once(tmp_path: Path) -> None:
    """Design test 22, first half: a malformed answer gets one retry with the problems."""
    client = ScriptedChatClient([reply("{not json"), reply(GOOD)])
    harness = Harness(tmp_path, client)

    result = harness.ask()

    assert (result.value, result.outcome) == ("Kafka", TaskOutcome.REPAIRED)
    repair = client.requests[1].messages
    assert [m.role for m in repair] == ["user", "assistant", "user"]
    assert repair[1].content == "{not json"
    assert result.llm_call is not None
    assert result.llm_call.tokens_out == 100  # both replies are paid for


def test_still_malformed_after_one_repair_falls_back_and_the_run_goes_on(tmp_path: Path) -> None:
    """Design test 22: malformed LLM JSON -> retry -> fallback; nothing is raised."""
    client = ScriptedChatClient([reply("{not json"), reply("[]")])
    harness = Harness(tmp_path, client)

    result = harness.ask()

    assert (result.value, result.outcome) == ("rule-based answer", TaskOutcome.FALLBACK)
    assert len(client.requests) == 2  # one repair, no more
    assert result.fallback_reason is not None
    assert "after one repair" in result.fallback_reason
    (step,) = harness.steps.for_run(harness.run_id)
    assert step.llm_call is not None  # the failed replies still cost money
    assert "fallback" in step.decision


def test_a_rule_broken_by_the_answer_is_sent_back_as_a_problem(tmp_path: Path) -> None:
    client = ScriptedChatClient([reply(NEGATIVE), reply(GOOD)])

    result = Harness(tmp_path, client).ask()

    assert result.outcome is TaskOutcome.REPAIRED
    assert "number must not be negative" in client.requests[1].messages[-1].content


@pytest.mark.parametrize("stop", [CompletionStop.TRUNCATED, CompletionStop.REFUSED])
def test_cut_off_or_refused_answers_go_straight_to_the_fallback(
    tmp_path: Path, stop: CompletionStop
) -> None:
    client = ScriptedChatClient([reply('{"answer": "Ka', stop=stop)])

    result = Harness(tmp_path, client).ask()

    assert result.outcome is TaskOutcome.FALLBACK
    assert len(client.requests) == 1  # a retry would not help


def test_a_provider_failure_falls_back(tmp_path: Path) -> None:
    client = ScriptedChatClient([LLMProviderError("HTTP 529: overloaded")])

    result = Harness(tmp_path, client).ask()

    assert result.outcome is TaskOutcome.FALLBACK
    assert result.fallback_reason is not None
    assert "overloaded" in result.fallback_reason
    assert result.llm_call is None


def test_no_call_is_made_when_the_worst_case_breaks_the_budget(tmp_path: Path) -> None:
    # worst case: 100 input tokens + the task's 500-token cap = $0.0104 > $0.01 limit
    client = ScriptedChatClient([reply(GOOD)])
    limits = RunLimits(max_steps=20, max_tokens=50_000, max_cost_usd=0.01)

    result = Harness(tmp_path, client, limits=limits).ask()

    assert result.outcome is TaskOutcome.FALLBACK
    assert result.fallback_reason is not None
    assert result.fallback_reason.startswith("budget")
    assert client.requests == []


def test_parallel_calls_cannot_together_break_the_budget(tmp_path: Path) -> None:
    """While one call is in flight its worst case is reserved, so a second call that would
    fit on its own, but not on top of the first, is refused."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    first_in_flight, release = threading.Event(), threading.Event()

    class SlowClient(ScriptedChatClient):
        def complete(self, request):  # type: ignore[no-untyped-def]
            first_in_flight.set()
            release.wait(timeout=5)
            return super().complete(request)

    client = SlowClient([reply(GOOD), reply(GOOD)])
    # each worst case: 100 + 500 = 600 tokens; room for one, not two
    harness = Harness(
        tmp_path, client, limits=RunLimits(max_steps=20, max_tokens=1_000, max_cost_usd=0.5)
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(harness.ask, "first question")
        assert first_in_flight.wait(timeout=5)
        second = harness.ask("second question")  # while the first is still in flight
        release.set()
        first_result = first.result(timeout=5)

    assert first_result.outcome is TaskOutcome.LLM
    assert second.outcome is TaskOutcome.FALLBACK
    assert second.fallback_reason is not None
    assert second.fallback_reason.startswith("budget")
    assert len(client.requests) == 1


def test_after_a_task_finishes_its_reservation_is_released(tmp_path: Path) -> None:
    client = ScriptedChatClient([reply(GOOD), reply(GOOD)])
    harness = Harness(
        tmp_path, client, limits=RunLimits(max_steps=20, max_tokens=1_000, max_cost_usd=0.5)
    )

    assert harness.ask("first").outcome is TaskOutcome.LLM
    # the first used far less than its 600-token worst case; the second fits again
    assert harness.ask("second").outcome is TaskOutcome.LLM


def test_the_token_cap_counts_against_the_token_budget(tmp_path: Path) -> None:
    client = ScriptedChatClient([reply(GOOD)])
    limits = RunLimits(max_steps=20, max_tokens=599, max_cost_usd=0.5)  # needs 100 + 500

    result = Harness(tmp_path, client, limits=limits).ask()

    assert result.outcome is TaskOutcome.FALLBACK
    assert client.requests == []


def test_an_identical_request_is_answered_from_the_recording_at_no_cost(tmp_path: Path) -> None:
    first = Harness(tmp_path, ScriptedChatClient([reply(GOOD)]))
    first.ask()
    again = Harness(tmp_path, ScriptedChatClient([]))  # same recordings folder, no replies

    result = again.ask()

    assert result.value == "Kafka"
    assert result.llm_call is not None
    assert result.llm_call.served_from_cache
    assert result.llm_call.cost_usd == 0.0


def test_with_reuse_off_a_repeated_request_is_asked_again_and_paid_for(tmp_path: Path) -> None:
    Harness(tmp_path, ScriptedChatClient([reply(GOOD)])).ask()
    again = Harness(tmp_path, ScriptedChatClient([reply(GOOD)]), reuse_recordings=False)

    result = again.ask()

    assert result.llm_call is not None
    assert not result.llm_call.served_from_cache
    assert result.llm_call.cost_usd > 0


def test_replay_mode_reads_recordings_even_with_reuse_off(tmp_path: Path) -> None:
    Harness(tmp_path, ScriptedChatClient([reply(GOOD)])).ask()
    replay = Harness(tmp_path, None, mode=LLMMode.REPLAY, reuse_recordings=False)

    assert replay.ask().value == "Kafka"


def test_replay_mode_needs_no_client_and_falls_back_without_a_recording(tmp_path: Path) -> None:
    Harness(tmp_path, ScriptedChatClient([reply(GOOD)])).ask("recorded question")
    replay = Harness(tmp_path, None, mode=LLMMode.REPLAY)

    assert replay.ask("recorded question").value == "Kafka"
    missing = replay.ask("a question nobody recorded")
    assert missing.outcome is TaskOutcome.FALLBACK
    assert missing.fallback_reason is not None
    assert "replay" in missing.fallback_reason


def test_mock_mode_uses_the_fallback_and_says_so_in_the_trace(tmp_path: Path) -> None:
    client = ScriptedChatClient([reply(GOOD)])
    harness = Harness(tmp_path, client, mode=LLMMode.MOCK)

    result = harness.ask()

    assert result.outcome is TaskOutcome.FALLBACK
    assert client.requests == []
    (step,) = harness.steps.for_run(harness.run_id)
    assert step.llm_call is None
    assert "mock mode" in step.decision


def test_live_mode_refuses_a_model_without_a_price(tmp_path: Path) -> None:
    database = Database.open(":memory:")
    clock = ManualClock()
    runs = RunRepository(database, clock)
    recorder = TraceRecorder(
        database, runs, TraceStepRepository(database), TracePayloadCleaner(), clock
    )
    with pytest.raises(UnknownModelPriceError):
        LLMGateway(
            LLMMode.LIVE,
            ScriptedChatClient(),
            RecordedResponses(tmp_path),
            PRICES,
            runs,
            recorder,
            provider="scripted",
            model="a-model-nobody-priced",
        )
