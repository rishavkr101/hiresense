"""The single path for every LLM call: budget, recording, validation, repair, fallback, trace.

For each task the gateway:

1. In mock mode, uses the task's rule-based fallback; no model is involved.
2. Checks the recorded replies first. A recorded reply costs nothing; in replay mode it
   is the only source, and a missing recording means the fallback.
3. Before calling the provider, checks the budget against the worst case: the counted
   input tokens plus the task's output cap. If that could break the run's token or cost
   limit, there is no call.
4. Validates the reply (schema, then the task's own checks). An invalid reply gets one
   repair attempt, with the problems sent back. A cut-off reply or a refusal goes
   straight to the fallback: asking again would not fix it.
5. Records one trace step with what was spent and how it ended.

Whatever happens, the caller gets a usable result: an LLM problem never stops a run.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from pydantic import BaseModel, ValidationError

from hiresense.llm.chat_model_client import (
    ChatCompletion,
    ChatMessage,
    ChatModelClient,
    ChatRequest,
    CompletionStop,
    LLMProviderError,
)
from hiresense.llm.llm_task import InvalidDraftError, LLMTask
from hiresense.llm.price_table import PriceTable
from hiresense.llm.recorded_responses import RecordedResponses
from hiresense.llm.strict_json_schema import strict_json_schema
from hiresense.models import LLMCallUsage, ShortlistRun
from hiresense.settings import LLMMode
from hiresense.storage import RunRepository
from hiresense.tracing import TraceRecorder

MAX_ATTEMPTS = 2  # the first answer and one repair


class TaskOutcome(StrEnum):
    LLM = "llm"  # the model's first answer was used
    REPAIRED = "repaired"  # the model's second answer, after its first was rejected
    FALLBACK = "fallback"  # the rule-based result; ``fallback_reason`` says why

    @property
    def used_llm(self) -> bool:
        return self is not TaskOutcome.FALLBACK


@dataclass(frozen=True, slots=True)
class TaskResult[Result]:
    value: Result
    outcome: TaskOutcome
    fallback_reason: str | None
    llm_call: LLMCallUsage | None  # all attempts together; None if no model reply was used
    trace_seq: int  # the trace step that recorded this task


class _Fallback(Exception):  # noqa: N818 - control flow inside the gateway, never escapes
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class _Spending:
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    replies: int = 0
    recorded_replies: int = 0

    def add(self, completion: ChatCompletion, cost: float, *, recorded: bool) -> None:
        self.tokens_in += completion.tokens_in
        self.tokens_out += completion.tokens_out
        self.cost_usd += cost
        self.replies += 1
        self.recorded_replies += int(recorded)

    def usage(self, model: str) -> LLMCallUsage | None:
        if self.replies == 0:
            return None
        all_recorded = self.recorded_replies == self.replies
        return LLMCallUsage(
            model=model,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            cost_usd=0.0 if all_recorded else self.cost_usd,
            served_from_cache=all_recorded,
        )


class LLMGateway:
    def __init__(
        self,
        mode: LLMMode,
        client: ChatModelClient | None,
        recordings: RecordedResponses,
        prices: PriceTable,
        runs: RunRepository,
        recorder: TraceRecorder,
        *,
        provider: str,
        model: str,
    ) -> None:
        if mode is LLMMode.LIVE:
            if client is None:
                raise ValueError("live mode needs a model client")
            prices.price_of(model)  # fail at startup if the model has no price
        self._mode = mode
        self._client = client
        self._recordings = recordings
        self._prices = prices
        self._runs = runs
        self._recorder = recorder
        self._provider = provider
        self._model = model

    def run[TaskInput, Draft: BaseModel, Result](
        self,
        task: LLMTask[TaskInput, Draft, Result],
        task_input: TaskInput,
        run_id: str,
    ) -> TaskResult[Result]:
        spending = _Spending()
        with self._recorder.step(
            run_id, task.action, input=task.describe_input(task_input)
        ) as step:
            reason: str | None = None
            try:
                value, outcome = self._ask(task, task_input, run_id, spending)
            except _Fallback as fallback:
                value, outcome, reason = (
                    task.fallback(task_input),
                    TaskOutcome.FALLBACK,
                    (fallback.reason),
                )
            usage = spending.usage(self._model)
            step.llm_call = usage
            step.output = {
                "outcome": outcome.value,
                "model_replies": spending.replies,
                "fallback_reason": reason,
                "result": task.describe_result(value),
            }
            step.decision = _decision(task.name, outcome, reason)
        assert step.recorded is not None
        return TaskResult(value, outcome, reason, usage, step.recorded.seq)

    # --- the attempts ---

    def _ask[TaskInput, Draft: BaseModel, Result](
        self,
        task: LLMTask[TaskInput, Draft, Result],
        task_input: TaskInput,
        run_id: str,
        spending: _Spending,
    ) -> tuple[Result, TaskOutcome]:
        if self._mode is LLMMode.MOCK:
            raise _Fallback("mock mode: no LLM")
        request = ChatRequest(
            system=task.system_prompt,
            messages=(ChatMessage("user", task.user_message(task_input)),),
            schema_name=task.name,
            json_schema=strict_json_schema(task.draft_model),
            max_output_tokens=task.max_output_tokens,
        )
        problems: list[str] = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            completion = self._reply(request, run_id, spending)
            if completion.stop is CompletionStop.TRUNCATED:
                raise _Fallback(f"reply cut off at the task's {task.max_output_tokens}-token cap")
            if completion.stop is CompletionStop.REFUSED:
                raise _Fallback("the model declined to answer")
            try:
                draft = task.draft_model.model_validate_json(completion.text)
                result = task.interpret(draft, task_input)
            except ValidationError as error:
                problems = [_short(e) for e in error.errors(include_url=False)][:10]
            except InvalidDraftError as error:
                problems = error.problems[:10]
            else:
                return result, TaskOutcome.LLM if attempt == 1 else TaskOutcome.REPAIRED
            request = request.with_repair(completion.text, problems)
        raise _Fallback(f"invalid answer after one repair: {'; '.join(problems)}")

    def _reply(self, request: ChatRequest, run_id: str, spending: _Spending) -> ChatCompletion:
        key = self._recordings.key(self._provider, self._model, request)
        recorded = self._recordings.get(key)
        if recorded is not None:
            spending.add(recorded, 0.0, recorded=True)
            return recorded
        if self._mode is LLMMode.REPLAY or self._client is None:
            raise _Fallback("replay mode: no recorded reply for this request")
        try:
            self._check_budget(request, self._runs.get(run_id), spending)
            completion = self._client.complete(request)
        except LLMProviderError as error:
            raise _Fallback(f"provider error: {error}") from error
        price = self._prices.price_of(self._model)
        spending.add(
            completion, price.cost(completion.tokens_in, completion.tokens_out), recorded=False
        )
        self._recordings.put(key, completion, provider=self._provider, model=self._model)
        return completion

    def _check_budget(self, request: ChatRequest, run: ShortlistRun, spent: _Spending) -> None:
        reached = run.exceeded_limit()
        if reached:
            raise _Fallback(f"budget: {reached}")
        assert self._client is not None
        tokens_in = self._client.count_input_tokens(request)
        worst_tokens = tokens_in + request.max_output_tokens
        worst_cost = self._prices.price_of(self._model).cost(tokens_in, request.max_output_tokens)
        limits, used = run.limits, run.usage
        if used.tokens + spent.tokens_in + spent.tokens_out + worst_tokens > limits.max_tokens:
            raise _Fallback(
                f"budget: this call could use {worst_tokens} tokens; the run has "
                f"{limits.max_tokens - used.tokens - spent.tokens_in - spent.tokens_out} left"
            )
        if used.cost_usd + spent.cost_usd + worst_cost > limits.max_cost_usd:
            raise _Fallback(
                f"budget: this call could cost ${worst_cost:.4f}; the run has "
                f"${limits.max_cost_usd - used.cost_usd - spent.cost_usd:.4f} left"
            )


def _decision(task_name: str, outcome: TaskOutcome, reason: str | None) -> str:
    if outcome is TaskOutcome.FALLBACK:
        return f"{task_name}: rule-based fallback ({reason})"
    if outcome is TaskOutcome.REPAIRED:
        return f"{task_name}: model answer used after one repair"
    return f"{task_name}: model answer used"


def _short(error: object) -> str:
    if isinstance(error, dict):
        location = ".".join(str(part) for part in error.get("loc", ())) or "answer"
        return f"{location}: {error.get('msg', 'invalid')}"
    return str(error)
