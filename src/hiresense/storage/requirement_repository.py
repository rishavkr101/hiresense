"""Saving a run's requirements and loading the ones in force.

Each requirement is stored as a version. The parsed brief's requirements are version 1
and active at once; a later change to a must-have is a new version that only becomes
active through an approval (the approval flow arrives with the HTTP API).
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from hiresense.clock import Clock
from hiresense.models import Requirement
from hiresense.storage.database import Database
from hiresense.storage.stored_values import time_to_text


class RequirementStatus(StrEnum):
    ACTIVE = "active"  # in force: candidates are judged against it
    PROPOSED = "proposed"  # a must-have change waiting for approval
    REJECTED = "rejected"  # a proposed change the recruiter turned down
    SUPERSEDED = "superseded"  # replaced by a newer approved version


class RequirementRepository:
    def __init__(self, database: Database, clock: Clock) -> None:
        self._database = database
        self._clock = clock

    def add_active(self, run_id: str, requirements: Sequence[Requirement]) -> None:
        """Store requirements that are in force immediately (those parsed from the brief)."""
        now = time_to_text(self._clock.now())
        with self._database.transaction() as connection:
            connection.executemany(
                """INSERT INTO requirements (run_id, requirement_id, version, kind, status,
                                             payload, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        run_id,
                        requirement.id,
                        requirement.version,
                        requirement.kind.value,
                        RequirementStatus.ACTIVE.value,
                        requirement.model_dump_json(),
                        now,
                    )
                    for requirement in requirements
                ],
            )

    def active(self, run_id: str) -> tuple[Requirement, ...]:
        """The requirements in force: the newest active version of each, in the brief's order."""
        rows = self._database.query(
            """SELECT payload FROM requirements AS r
               WHERE run_id = ? AND status = ?
                 AND version = (SELECT MAX(version) FROM requirements
                                WHERE run_id = r.run_id AND requirement_id = r.requirement_id
                                  AND status = r.status)
               ORDER BY row_id""",
            (run_id, RequirementStatus.ACTIVE.value),
        )
        return tuple(Requirement.model_validate_json(row["payload"]) for row in rows)
