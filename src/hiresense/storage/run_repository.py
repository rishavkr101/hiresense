"""Saving and loading runs: their state, limits and spending."""

from __future__ import annotations

import sqlite3
import uuid

from pydantic import JsonValue

from hiresense.clock import Clock
from hiresense.models import LLMCallUsage, RunLimits, RunStatus, RunUsage, ShortlistRun
from hiresense.storage.database import Database
from hiresense.storage.stored_values import (
    json_from_text,
    json_to_text,
    time_from_text,
    time_to_text,
)


class RunNotFoundError(LookupError):
    def __init__(self, run_id: str) -> None:
        super().__init__(f"no run with id {run_id!r}")
        self.run_id = run_id


class RunRepository:
    def __init__(self, database: Database, clock: Clock) -> None:
        self._database = database
        self._clock = clock

    def create(
        self, brief_text: str, limits: RunLimits, *, brief_id: str | None = None
    ) -> ShortlistRun:
        """Start a run in the ``parsing`` state, with nothing spent yet."""
        now = self._clock.now()
        run = ShortlistRun(
            run_id=f"run_{uuid.uuid4().hex}",
            brief_id=brief_id,
            brief_text=brief_text,
            status=RunStatus.PARSING,
            limits=limits,
            created_at=now,
            updated_at=now,
        )
        with self._database.transaction() as connection:
            connection.execute(
                """INSERT INTO runs (run_id, brief_id, brief_text, status, strategy_version,
                                     max_steps, max_tokens, max_cost_usd, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run.run_id,
                    run.brief_id,
                    run.brief_text,
                    run.status.value,
                    run.strategy_version,
                    limits.max_steps,
                    limits.max_tokens,
                    limits.max_cost_usd,
                    time_to_text(now),
                    time_to_text(now),
                ),
            )
        return run

    def get(self, run_id: str) -> ShortlistRun:
        rows = self._database.query("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        if not rows:
            raise RunNotFoundError(run_id)
        return _run_from_row(rows[0])

    def set_status(self, run_id: str, status: RunStatus) -> ShortlistRun:
        self._update(run_id, "status = ?", (status.value,))
        return self.get(run_id)

    def advance_strategy(self, run_id: str) -> ShortlistRun:
        """Record that the agent changed its search strategy."""
        self._update(run_id, "strategy_version = strategy_version + 1", ())
        return self.get(run_id)

    def save_agent_memory(self, run_id: str, memory: JsonValue) -> None:
        """Store the agent's working memory for this run, replacing the previous one."""
        self._update(run_id, "agent_memory = ?", (json_to_text(memory),))

    def agent_memory(self, run_id: str) -> JsonValue:
        """The agent's working memory, or None if the agent hasn't saved any yet."""
        rows = self._database.query("SELECT agent_memory FROM runs WHERE run_id = ?", (run_id,))
        if not rows:
            raise RunNotFoundError(run_id)
        text = rows[0]["agent_memory"]
        return None if text is None else json_from_text(text)

    def add_step(self, run_id: str, llm_call: LLMCallUsage | None) -> int:
        """Count one more step (and its LLM spending); return the step's sequence number.

        Called by the trace recorder inside the transaction that stores the step, so the
        run's totals and its trace can never disagree.
        """
        tokens_in = llm_call.tokens_in if llm_call else 0
        tokens_out = llm_call.tokens_out if llm_call else 0
        cost = llm_call.cost_usd if llm_call else 0.0
        with self._database.transaction() as connection:
            self._update(
                run_id,
                """step_count = step_count + 1, tokens_in = tokens_in + ?,
                   tokens_out = tokens_out + ?, cost_usd = cost_usd + ?""",
                (tokens_in, tokens_out, cost),
            )
            row = connection.execute(
                "SELECT step_count FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return int(row["step_count"])

    def _update(self, run_id: str, assignments: str, values: tuple[object, ...]) -> None:
        with self._database.transaction() as connection:
            cursor = connection.execute(
                f"UPDATE runs SET {assignments}, updated_at = ? WHERE run_id = ?",
                (*values, time_to_text(self._clock.now()), run_id),
            )
            if cursor.rowcount == 0:
                raise RunNotFoundError(run_id)


def _run_from_row(row: sqlite3.Row) -> ShortlistRun:
    return ShortlistRun(
        run_id=row["run_id"],
        brief_id=row["brief_id"],
        brief_text=row["brief_text"],
        status=RunStatus(row["status"]),
        strategy_version=row["strategy_version"],
        limits=RunLimits(
            max_steps=row["max_steps"],
            max_tokens=row["max_tokens"],
            max_cost_usd=row["max_cost_usd"],
        ),
        usage=RunUsage(
            steps=row["step_count"],
            tokens_in=row["tokens_in"],
            tokens_out=row["tokens_out"],
            cost_usd=row["cost_usd"],
        ),
        created_at=time_from_text(row["created_at"]),
        updated_at=time_from_text(row["updated_at"]),
    )
