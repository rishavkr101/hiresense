"""Saving a run's requirements and loading the ones in force.

Each requirement is stored as a version. The parsed brief's requirements are version 1
and active at once; a later change to a must-have is a new version, stored as a proposal
with a pending approval, that only becomes active when the recruiter approves it.
"""

from __future__ import annotations

import uuid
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


_REQUIREMENT_CHANGE = "requirement_change"
_PENDING = "pending"


class RequirementChangeError(Exception):
    """The decision can't be applied (no such proposal, or already decided)."""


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

    def propose_change(self, run_id: str, changed: Requirement) -> str:
        """Store a changed requirement as a proposal, with a pending approval; returns the
        approval id. Nothing changes for the run until the recruiter approves it."""
        approval_id = str(uuid.uuid4())
        now = time_to_text(self._clock.now())
        with self._database.transaction() as connection:
            connection.execute(
                """INSERT INTO approvals (approval_id, run_id, kind, decision, requested_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (approval_id, run_id, _REQUIREMENT_CHANGE, _PENDING, now),
            )
            connection.execute(
                """INSERT INTO requirements (run_id, requirement_id, version, kind, status,
                                             approval_id, payload, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    changed.id,
                    changed.version,
                    changed.kind.value,
                    RequirementStatus.PROPOSED.value,
                    approval_id,
                    changed.model_dump_json(),
                    now,
                ),
            )
        return approval_id

    def decide_change(self, run_id: str, approval_id: str, *, approve: bool) -> Requirement:
        """Record the recruiter's decision on a proposed change, in one transaction.

        Approved: the proposal becomes the active version and the old one is superseded.
        Rejected: the proposal is marked rejected and the old version stays in force.
        """
        now = time_to_text(self._clock.now())
        with self._database.transaction() as connection:
            approval = connection.execute(
                "SELECT decision FROM approvals WHERE approval_id = ? AND run_id = ? AND kind = ?",
                (approval_id, run_id, _REQUIREMENT_CHANGE),
            ).fetchone()
            if approval is None:
                raise RequirementChangeError("no such proposed change for this run")
            if approval["decision"] != _PENDING:
                raise RequirementChangeError(f"the change was already {approval['decision']}")
            row = connection.execute(
                """SELECT requirement_id, payload FROM requirements
                   WHERE run_id = ? AND approval_id = ? AND status = ?""",
                (run_id, approval_id, RequirementStatus.PROPOSED.value),
            ).fetchone()
            if row is None:
                raise RequirementChangeError("the proposed requirement is missing")
            connection.execute(
                "UPDATE approvals SET decision = ?, decided_at = ? WHERE approval_id = ?",
                ("approved" if approve else "rejected", now, approval_id),
            )
            if approve:
                connection.execute(
                    """UPDATE requirements SET status = ?
                       WHERE run_id = ? AND requirement_id = ? AND status = ?""",
                    (
                        RequirementStatus.SUPERSEDED.value,
                        run_id,
                        row["requirement_id"],
                        RequirementStatus.ACTIVE.value,
                    ),
                )
            connection.execute(
                "UPDATE requirements SET status = ? WHERE run_id = ? AND approval_id = ?",
                (
                    (RequirementStatus.ACTIVE if approve else RequirementStatus.REJECTED).value,
                    run_id,
                    approval_id,
                ),
            )
        return Requirement.model_validate_json(row["payload"])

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
