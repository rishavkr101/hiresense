"""Recruiter feedback, stored with the effect it had (the ``feedback`` table)."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from pydantic import JsonValue

from hiresense.clock import Clock
from hiresense.storage.database import Database
from hiresense.storage.stored_values import (
    json_from_text,
    json_to_text,
    time_from_text,
    time_to_text,
)


@dataclass(frozen=True, slots=True)
class StoredFeedback:
    feedback_id: str
    run_id: str
    text: str
    effect: JsonValue
    profile_id: str | None
    received_at: datetime


class FeedbackRepository:
    def __init__(self, database: Database, clock: Clock) -> None:
        self._database = database
        self._clock = clock

    def add(
        self, run_id: str, text: str, effect: JsonValue, *, profile_id: str | None = None
    ) -> str:
        """Store one piece of feedback and what it changed; returns its id."""
        feedback_id = str(uuid.uuid4())
        with self._database.transaction() as connection:
            connection.execute(
                """INSERT INTO feedback (feedback_id, run_id, profile_id, text, effect,
                                         received_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    feedback_id,
                    run_id,
                    profile_id,
                    text,
                    json_to_text(effect),
                    time_to_text(self._clock.now()),
                ),
            )
        return feedback_id

    def for_run(self, run_id: str) -> list[StoredFeedback]:
        rows = self._database.query(
            "SELECT * FROM feedback WHERE run_id = ? ORDER BY received_at, rowid", (run_id,)
        )
        return [
            StoredFeedback(
                feedback_id=row["feedback_id"],
                run_id=row["run_id"],
                text=row["text"],
                effect=json_from_text(row["effect"]) if row["effect"] else None,
                profile_id=row["profile_id"],
                received_at=time_from_text(row["received_at"]),
            )
            for row in rows
        ]
