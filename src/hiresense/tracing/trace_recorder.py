"""Recording what the agent does, step by step.

Each step is numbered, its payloads cleaned, and it is stored in the same transaction
that adds its tokens and cost to the run's totals, so the budget check always reads
numbers that match the trace.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from hiresense.clock import Clock
from hiresense.models import LLMCallUsage, StepAction, TraceStep
from hiresense.storage import Database, RunRepository, TraceStepRepository
from hiresense.tracing.payload_cleaner import TracePayloadCleaner


@dataclass
class StepOutcome:
    """Filled in by the code inside ``TraceRecorder.step``: what the step produced."""

    output: object = None
    decision: str = ""
    llm_call: LLMCallUsage | None = None
    recorded: TraceStep | None = None  # set once the step has been stored


class TraceRecorder:
    def __init__(
        self,
        database: Database,
        runs: RunRepository,
        steps: TraceStepRepository,
        cleaner: TracePayloadCleaner,
        clock: Clock,
    ) -> None:
        self._database = database
        self._runs = runs
        self._steps = steps
        self._cleaner = cleaner
        self._clock = clock

    def record(
        self,
        run_id: str,
        action: StepAction,
        *,
        decision: str,
        latency_ms: int,
        input: object = None,
        output: object = None,
        strategy: str | None = None,
        llm_call: LLMCallUsage | None = None,
        error: str | None = None,
    ) -> TraceStep:
        """Store one finished step and add its spending to the run. Returns the stored step."""
        with self._database.transaction():
            seq = self._runs.add_step(run_id, llm_call)
            step = TraceStep(
                run_id=run_id,
                seq=seq,
                recorded_at=self._clock.now(),
                action=action,
                strategy=strategy,
                input=self._cleaner.clean(input),
                output=self._cleaner.clean(output),
                decision=self._cleaner.short_reason(decision),
                latency_ms=latency_ms,
                llm_call=llm_call,
                error=self._cleaner.clean_text(error) if error else None,
            )
            self._steps.add(step)
        return step

    @contextmanager
    def step(
        self,
        run_id: str,
        action: StepAction,
        *,
        input: object = None,
        strategy: str | None = None,
    ) -> Iterator[StepOutcome]:
        """Time the code inside and record it as one step.

        The code sets ``outcome.decision`` (and ``output``, and ``llm_call`` if it called the
        LLM). If it raises, the step is still recorded, with the error, and the error is
        raised again: a failed step must be visible in the trace too.
        """
        outcome = StepOutcome()
        started = self._clock.elapsed_seconds()
        try:
            yield outcome
        except Exception as error:
            self.record(
                run_id,
                action,
                decision=outcome.decision or "step failed",
                latency_ms=self._milliseconds_since(started),
                input=input,
                output=outcome.output,
                strategy=strategy,
                llm_call=outcome.llm_call,
                error=f"{type(error).__name__}: {error}",
            )
            raise
        if not outcome.decision.strip():
            raise ValueError(f"step {action.value!r} ended without a stated decision")
        outcome.recorded = self.record(
            run_id,
            action,
            decision=outcome.decision,
            latency_ms=self._milliseconds_since(started),
            input=input,
            output=outcome.output,
            strategy=strategy,
            llm_call=outcome.llm_call,
        )

    def _milliseconds_since(self, started: float) -> int:
        return max(round((self._clock.elapsed_seconds() - started) * 1000), 0)
