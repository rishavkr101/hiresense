"""Saved shortlists. The only way in is with a valid approval token."""

from __future__ import annotations

import uuid

from hiresense.clock import Clock
from hiresense.models import SavedShortlist, ShortlistSubmission
from hiresense.storage.approval_repository import ApprovalRepository
from hiresense.storage.database import Database
from hiresense.storage.stored_values import (
    json_from_text,
    json_to_text,
    time_from_text,
    time_to_text,
)


class ShortlistRepository:
    def __init__(self, database: Database, approvals: ApprovalRepository, clock: Clock) -> None:
        self._database = database
        self._approvals = approvals
        self._clock = clock

    def save_approved(
        self, run_id: str, approval_token: str, submission: ShortlistSubmission
    ) -> SavedShortlist:
        """Redeem the token and save the shortlist, together or not at all.

        Raises ``ApprovalRefusedError`` (and saves nothing) if the token can't be used.
        """
        with self._database.transaction() as connection:
            approval_id = self._approvals.redeem_for_shortlist(run_id, approval_token, submission)
            saved = SavedShortlist(
                shortlist_id=str(uuid.uuid4()),
                run_id=run_id,
                approval_id=approval_id,
                saved_at=self._clock.now(),
                submission=submission,
            )
            connection.execute(
                """INSERT INTO shortlists (shortlist_id, run_id, approval_id, payload, saved_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    saved.shortlist_id,
                    run_id,
                    approval_id,
                    json_to_text(submission.model_dump(mode="json")),
                    time_to_text(saved.saved_at),
                ),
            )
        return saved

    def for_run(self, run_id: str) -> list[SavedShortlist]:
        rows = self._database.query(
            "SELECT * FROM shortlists WHERE run_id = ? ORDER BY saved_at", (run_id,)
        )
        return [
            SavedShortlist(
                shortlist_id=row["shortlist_id"],
                run_id=row["run_id"],
                approval_id=row["approval_id"],
                saved_at=time_from_text(row["saved_at"]),
                submission=ShortlistSubmission.model_validate(json_from_text(row["payload"])),
            )
            for row in rows
        ]
