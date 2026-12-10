"""The SQLite database: opening it, bringing its schema up to date, and transactions.

SQLite because the service must run with no setup (it is part of Python) and has a single
writer. Only the repositories in this package use it; the rest of the system sees typed
models, so moving to PostgreSQL means replacing this package, not changing the agent.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Final

IN_MEMORY: Final = ":memory:"

# Applied in order; schema version N means the first N files have been applied.
SCHEMA_FILES: Final = ("schema_v1.sql", "schema_v2.sql", "schema_v3.sql", "schema_v4.sql")
SCHEMA_VERSION: Final = len(SCHEMA_FILES)


class SchemaVersionError(RuntimeError):
    """The database was written by a newer version of the code than this one."""


class Database:
    """One connection, shared by the repositories, with explicit transactions.

    ``transaction()`` is the only way to write. Transactions nest: an inner one joins the
    outer one, so a caller can make several repository calls all-or-nothing (a trace step
    and the run's totals, for example) while each repository stays safe on its own.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self._lock = threading.RLock()
        self._depth = 0

    @classmethod
    def open(cls, path: Path | str) -> Database:
        """Open (creating if needed) the database at ``path`` and bring its schema up to date.

        Pass ``":memory:"`` for a private database that disappears when closed (tests).
        """
        if str(path) != IN_MEMORY:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: no hidden transactions; transaction() opens them explicitly.
        connection = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        if str(path) != IN_MEMORY:
            # Readers don't block the writer, and a crash can't corrupt committed data.
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = NORMAL")
        database = cls(connection)
        database._apply_schema()
        return database

    @property
    def schema_version(self) -> int:
        row = self._connection.execute("PRAGMA user_version").fetchone()
        return int(row[0])

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """All writes inside happen together or not at all."""
        with self._lock:
            if self._depth > 0:  # already inside one: join it
                self._depth += 1
                try:
                    yield self._connection
                finally:
                    self._depth -= 1
                return
            # IMMEDIATE takes the write lock at the start, so totals read inside the
            # transaction can't be changed by another writer before it commits.
            self._connection.execute("BEGIN IMMEDIATE")
            self._depth = 1
            try:
                yield self._connection
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise
            else:
                self._connection.execute("COMMIT")
            finally:
                self._depth = 0

    def query(self, sql: str, parameters: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        """Read rows. Writes go through ``transaction()``."""
        with self._lock:
            return self._connection.execute(sql, parameters).fetchall()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _apply_schema(self) -> None:
        current = self.schema_version
        if current > SCHEMA_VERSION:
            raise SchemaVersionError(
                f"database schema is version {current}; this code knows up to {SCHEMA_VERSION}"
            )
        for version, file_name in enumerate(SCHEMA_FILES, start=1):
            if version <= current:
                continue
            script = resources.files("hiresense.storage").joinpath(file_name).read_text("utf-8")
            # One transaction per file: a failure leaves the database at the last version.
            try:
                self._connection.executescript(
                    f"BEGIN IMMEDIATE;\n{script}\nPRAGMA user_version = {version};\nCOMMIT;"
                )
            except sqlite3.Error:
                if self._connection.in_transaction:
                    self._connection.execute("ROLLBACK")
                raise
