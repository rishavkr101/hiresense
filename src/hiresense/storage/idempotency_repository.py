"""Idempotency keys: a repeated request gets the first response back instead of running twice.

A write request carrying an ``Idempotency-Key`` header goes through three steps:

1. ``reserve`` before doing anything. The key is new: it is reserved and the request runs.
   The key exists and its response is stored: that response is returned (``Replay``).
   The key is reserved but not completed: the first request is still running, so this one
   is told to wait (``InProgress``) rather than run alongside it. A reservation older than
   ``abandon_after`` is treated as left behind by a crashed process and taken over.
2. ``complete`` after a successful response, storing it.
3. ``release`` if the request failed, so a retry with the same key can run.

The same key sent with a different request (another endpoint, path or body) is a client
error (``KeyReusedError``): replaying the first response would answer a different question.
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import timedelta

from pydantic import JsonValue

from hiresense.clock import Clock
from hiresense.storage.database import Database
from hiresense.storage.stored_values import (
    json_from_text,
    json_to_text,
    time_from_text,
    time_to_text,
)

_PENDING_STATUS = 0  # status_code while the first request is still running


class KeyReusedError(Exception):
    """The key was already used for a different request."""


@dataclass(frozen=True, slots=True)
class Replay:
    status_code: int
    response: JsonValue


@dataclass(frozen=True, slots=True)
class InProgress:
    pass


@dataclass(frozen=True, slots=True)
class Reserved:
    pass


type Reservation = Replay | InProgress | Reserved


def request_fingerprint(method: str, path: str, body: bytes) -> str:
    """What makes two requests "the same": method, path and exact body."""
    digest = hashlib.sha256()
    for part in (method.upper().encode(), path.encode(), body):
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.hexdigest()


class IdempotencyRepository:
    def __init__(
        self, database: Database, clock: Clock, *, abandon_after: timedelta = timedelta(minutes=15)
    ) -> None:
        self._database = database
        self._clock = clock
        self._abandon_after = abandon_after

    def reserve(self, key: str, endpoint: str, fingerprint: str) -> Reservation:
        now = self._clock.now()
        with self._database.transaction() as connection:
            row = connection.execute(
                """SELECT request_hash, status_code, response, created_at, completed_at
                   FROM idempotency_keys WHERE idempotency_key = ?""",
                (key,),
            ).fetchone()
            if row is None:
                self._insert(connection, key, endpoint, fingerprint, now_text=time_to_text(now))
                return Reserved()
            if row["request_hash"] != fingerprint:
                raise KeyReusedError(
                    "this Idempotency-Key was already used for a different request"
                )
            if row["completed_at"] is not None:
                return Replay(row["status_code"], json_from_text(row["response"]))
            if now - time_from_text(row["created_at"]) < self._abandon_after:
                return InProgress()
            connection.execute(  # left behind by a crashed request: take it over
                "UPDATE idempotency_keys SET created_at = ? WHERE idempotency_key = ?",
                (time_to_text(now), key),
            )
            return Reserved()

    def complete(
        self, key: str, status_code: int, response: JsonValue, *, run_id: str | None
    ) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                """UPDATE idempotency_keys
                   SET status_code = ?, response = ?, run_id = ?, completed_at = ?
                   WHERE idempotency_key = ? AND completed_at IS NULL""",
                (
                    status_code,
                    json_to_text(response),
                    run_id,
                    time_to_text(self._clock.now()),
                    key,
                ),
            )

    def release(self, key: str) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                "DELETE FROM idempotency_keys WHERE idempotency_key = ? AND completed_at IS NULL",
                (key,),
            )

    @staticmethod
    def _insert(
        connection: sqlite3.Connection, key: str, endpoint: str, fingerprint: str, *, now_text: str
    ) -> None:
        connection.execute(
            """INSERT INTO idempotency_keys (idempotency_key, endpoint, request_hash,
                                             status_code, response, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (key, endpoint, fingerprint, _PENDING_STATUS, "{}", now_text),
        )
