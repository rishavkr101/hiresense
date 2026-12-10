"""Storing verdicts as a history, and reading each candidate's current verdict.

Rows are only ever added. This is also where the second opinion's safety rule is
enforced, at the last point before anything is stored: a second-opinion record may only
follow a current verdict of "not met" for the reason "not found". It can raise a verdict
or leave it unknown; it can never replace a verdict the rules reached for any other
reason, and never add a "not met" the rules didn't.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence

from hiresense.clock import Clock
from hiresense.models import (
    AssessmentFlag,
    AssessmentRecord,
    DecisionSource,
    EvidenceQuote,
    NotMetReason,
    RequirementAssessment,
    Verdict,
)
from hiresense.storage.database import Database
from hiresense.storage.stored_values import time_to_text


class SecondOpinionNotAllowedError(ValueError):
    """A second-opinion record for a verdict that was not "not met: not found"."""


class AssessmentRepository:
    def __init__(self, database: Database, clock: Clock) -> None:
        self._database = database
        self._clock = clock

    def append(self, run_id: str, records: Sequence[AssessmentRecord]) -> None:
        """Add verdicts. All of them are stored, or none (if any breaks the rules above)."""
        now = time_to_text(self._clock.now())
        with self._database.transaction() as connection:
            for record in records:
                if record.decided_by.is_second_opinion:
                    self._check_second_opinion_allowed(connection, run_id, record)
                connection.execute(
                    """INSERT INTO assessments (run_id, profile_id, requirement_id,
                                                requirement_version, verdict, not_met_reason,
                                                quote, source_field, flags, decided_by,
                                                trace_seq, recorded_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    _record_values(run_id, record, now),
                )

    def current(self, run_id: str) -> list[AssessmentRecord]:
        """Each candidate's latest verdict on each requirement."""
        rows = self._database.query(
            """SELECT * FROM assessments AS a
               WHERE run_id = ?
                 AND assessment_row = (SELECT MAX(assessment_row) FROM assessments
                                       WHERE run_id = a.run_id AND profile_id = a.profile_id
                                         AND requirement_id = a.requirement_id)
               ORDER BY profile_id, requirement_id""",
            (run_id,),
        )
        return [_record_from_row(row) for row in rows]

    def history(self, run_id: str, profile_id: str, requirement_id: str) -> list[AssessmentRecord]:
        """Every verdict on one requirement for one candidate, oldest first."""
        rows = self._database.query(
            """SELECT * FROM assessments
               WHERE run_id = ? AND profile_id = ? AND requirement_id = ?
               ORDER BY assessment_row""",
            (run_id, profile_id, requirement_id),
        )
        return [_record_from_row(row) for row in rows]

    @staticmethod
    def _check_second_opinion_allowed(
        connection: sqlite3.Connection, run_id: str, record: AssessmentRecord
    ) -> None:
        assessment = record.assessment
        latest = connection.execute(
            """SELECT verdict, not_met_reason FROM assessments
               WHERE run_id = ? AND profile_id = ? AND requirement_id = ?
               ORDER BY assessment_row DESC LIMIT 1""",
            (run_id, assessment.profile_id, assessment.requirement_id),
        ).fetchone()
        is_open = (
            latest is not None
            and latest["verdict"] == Verdict.NOT_MET.value
            and latest["not_met_reason"] == NotMetReason.NOT_FOUND.value
        )
        if not is_open:
            raise SecondOpinionNotAllowedError(
                f"{assessment.profile_id}/{assessment.requirement_id}: a second opinion may "
                "only follow 'not met' for the reason 'not found'"
            )
        if assessment.verdict is Verdict.NOT_MET and not assessment.is_not_found:
            raise SecondOpinionNotAllowedError(
                f"{assessment.profile_id}/{assessment.requirement_id}: a second opinion "
                "can't add a new reason to exclude a candidate"
            )


def _record_values(run_id: str, record: AssessmentRecord, now: str) -> tuple[object, ...]:
    assessment = record.assessment
    evidence = assessment.evidence
    return (
        run_id,
        assessment.profile_id,
        assessment.requirement_id,
        record.requirement_version,
        assessment.verdict.value,
        assessment.not_met_reason.value if assessment.not_met_reason else None,
        evidence.quote if evidence else None,
        evidence.source_field if evidence else None,
        json.dumps([flag.value for flag in assessment.flags]),
        record.decided_by.value,
        record.trace_seq,
        now,
    )


def _record_from_row(row: sqlite3.Row) -> AssessmentRecord:
    evidence = None
    if row["quote"] is not None:
        evidence = EvidenceQuote(quote=row["quote"], source_field=row["source_field"])
    reason = row["not_met_reason"]
    return AssessmentRecord(
        assessment=RequirementAssessment(
            profile_id=row["profile_id"],
            requirement_id=row["requirement_id"],
            verdict=Verdict(row["verdict"]),
            not_met_reason=NotMetReason(reason) if reason is not None else None,
            evidence=evidence,
            flags=tuple(AssessmentFlag(flag) for flag in json.loads(row["flags"])),
        ),
        decided_by=DecisionSource(row["decided_by"]),
        requirement_version=row["requirement_version"],
        trace_seq=row["trace_seq"],
    )
