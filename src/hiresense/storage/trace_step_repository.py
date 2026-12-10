"""Storing trace steps and reading a run's trace back in order.

Use ``TraceRecorder`` to write steps: it numbers them, cleans their payloads and updates
the run's totals in the same transaction. This class only moves rows.
"""

from __future__ import annotations

import sqlite3

from hiresense.models import LLMCallUsage, StepAction, TraceStep
from hiresense.storage.database import Database
from hiresense.storage.stored_values import (
    json_from_text,
    json_to_text,
    time_from_text,
    time_to_text,
)


class TraceStepRepository:
    def __init__(self, database: Database) -> None:
        self._database = database

    def add(self, step: TraceStep) -> None:
        usage = step.llm_call
        with self._database.transaction() as connection:
            connection.execute(
                """INSERT INTO trace_steps (run_id, seq, recorded_at, action, strategy, input,
                                            output, decision, latency_ms, llm_model, tokens_in,
                                            tokens_out, cost_usd, served_from_cache, error)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    step.run_id,
                    step.seq,
                    time_to_text(step.recorded_at),
                    step.action.value,
                    step.strategy,
                    json_to_text(step.input),
                    json_to_text(step.output),
                    step.decision,
                    step.latency_ms,
                    usage.model if usage else None,
                    usage.tokens_in if usage else None,
                    usage.tokens_out if usage else None,
                    usage.cost_usd if usage else None,
                    int(usage.served_from_cache) if usage else None,
                    step.error,
                ),
            )

    def for_run(self, run_id: str) -> list[TraceStep]:
        rows = self._database.query(
            "SELECT * FROM trace_steps WHERE run_id = ? ORDER BY seq", (run_id,)
        )
        return [_step_from_row(row) for row in rows]


def _step_from_row(row: sqlite3.Row) -> TraceStep:
    llm_call = None
    if row["llm_model"] is not None:
        llm_call = LLMCallUsage(
            model=row["llm_model"],
            tokens_in=row["tokens_in"],
            tokens_out=row["tokens_out"],
            cost_usd=row["cost_usd"],
            served_from_cache=bool(row["served_from_cache"]),
        )
    return TraceStep(
        run_id=row["run_id"],
        seq=row["seq"],
        recorded_at=time_from_text(row["recorded_at"]),
        action=StepAction(row["action"]),
        strategy=row["strategy"],
        input=json_from_text(row["input"]),
        output=json_from_text(row["output"]),
        decision=row["decision"],
        latency_ms=row["latency_ms"],
        llm_call=llm_call,
        error=row["error"],
    )
