"""Recruiter approvals, and the single-use tokens that prove them.

An approval token is shown once, when it is issued, and never stored: only its SHA-256
hash is. Redeeming a token checks, in one transaction, that it is genuine, belongs to this
run, is for a shortlist, has not been used or expired, and was issued for exactly the
content being saved; then marks it used.
"""

from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from hiresense.clock import Clock
from hiresense.models import ShortlistSubmission
from hiresense.storage.database import Database
from hiresense.storage.run_repository import RunNotFoundError
from hiresense.storage.stored_values import time_from_text, time_to_text

_SHORTLIST = "shortlist"
_APPROVED = "approved"


class ApprovalRefusedError(Exception):
    """The token can't be used for this save; the message says why."""


@dataclass(frozen=True, slots=True)
class IssuedApproval:
    approval_id: str
    run_id: str
    token: str  # give this to whoever saves; it is not stored anywhere
    expires_at: datetime


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class ApprovalRepository:
    def __init__(self, database: Database, clock: Clock, token_lifetime: timedelta) -> None:
        if token_lifetime <= timedelta(0):
            raise ValueError("an approval token must live for some time")
        self._database = database
        self._clock = clock
        self._token_lifetime = token_lifetime

    def approve_shortlist(self, run_id: str, submission: ShortlistSubmission) -> IssuedApproval:
        """Record the recruiter's approval of this exact shortlist and issue its token."""
        if not self._database.query("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)):
            raise RunNotFoundError(run_id)
        now = self._clock.now()
        token = secrets.token_urlsafe(32)
        approval = IssuedApproval(
            approval_id=str(uuid.uuid4()),
            run_id=run_id,
            token=token,
            expires_at=now + self._token_lifetime,
        )
        with self._database.transaction() as connection:
            connection.execute(
                """INSERT INTO approvals (approval_id, run_id, kind, decision, token_hash,
                                          payload_hash, requested_at, decided_at, expires_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    approval.approval_id,
                    run_id,
                    _SHORTLIST,
                    _APPROVED,
                    _token_hash(token),
                    submission.fingerprint(),
                    time_to_text(now),
                    time_to_text(now),
                    time_to_text(approval.expires_at),
                ),
            )
        return approval

    def redeem_for_shortlist(self, run_id: str, token: str, submission: ShortlistSubmission) -> str:
        """Use the token to save this shortlist; returns the approval id.

        Raises ``ApprovalRefusedError`` with the reason if the token can't be used. Call it
        inside the transaction that saves the shortlist, so that a token is never spent on a
        save that didn't happen.
        """
        if not token.strip():
            raise ApprovalRefusedError("no approval token was given")
        with self._database.transaction() as connection:
            row = connection.execute(
                """SELECT approval_id, run_id, kind, decision, payload_hash, expires_at, used_at
                   FROM approvals WHERE token_hash = ?""",
                (_token_hash(token),),
            ).fetchone()
            if row is None:
                raise ApprovalRefusedError("the approval token is not valid")
            if row["run_id"] != run_id:
                raise ApprovalRefusedError("the approval token was issued for another run")
            if row["kind"] != _SHORTLIST or row["decision"] != _APPROVED:
                raise ApprovalRefusedError("the approval token is not for an approved shortlist")
            if row["used_at"] is not None:
                raise ApprovalRefusedError("the approval token has already been used")
            now = self._clock.now()
            if row["expires_at"] is None or time_from_text(row["expires_at"]) <= now:
                raise ApprovalRefusedError("the approval token has expired")
            if row["payload_hash"] != submission.fingerprint():
                raise ApprovalRefusedError(
                    "the shortlist differs from the one the recruiter approved"
                )
            connection.execute(
                "UPDATE approvals SET used_at = ? WHERE approval_id = ? AND used_at IS NULL",
                (time_to_text(now), row["approval_id"]),
            )
        approval_id: str = row["approval_id"]
        return approval_id
