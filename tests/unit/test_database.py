"""The database: schema setup, constraints and transactions."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hiresense.models import RunStatus
from hiresense.storage import SCHEMA_VERSION, Database, SchemaVersionError


@pytest.fixture
def database() -> Database:
    return Database.open(":memory:")


def _insert_run(
    connection: sqlite3.Connection, run_id: str = "r1", status: str = "parsing"
) -> None:
    connection.execute(
        """INSERT INTO runs (run_id, brief_text, status, max_steps, max_tokens, max_cost_usd,
                             created_at, updated_at)
           VALUES (?, 'brief', ?, 10, 1000, 0.5, 't', 't')""",
        (run_id, status),
    )


def test_a_new_database_gets_the_current_schema(database: Database) -> None:
    tables = {row["name"] for row in database.query("SELECT name FROM sqlite_master")}

    assert database.schema_version == SCHEMA_VERSION
    assert {"runs", "requirements", "trace_steps", "assessments", "approvals"} <= tables


def test_a_file_database_uses_write_ahead_logging_and_keeps_data(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "hiresense.db"
    database = Database.open(path)
    with database.transaction() as connection:
        _insert_run(connection)
    assert database.query("PRAGMA journal_mode")[0][0] == "wal"
    database.close()

    reopened = Database.open(path)  # the schema is not applied twice

    assert reopened.query("SELECT run_id FROM runs")[0]["run_id"] == "r1"


def test_a_database_from_newer_code_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "future.db"
    connection = sqlite3.connect(path)
    connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    connection.close()

    with pytest.raises(SchemaVersionError):
        Database.open(path)


def test_a_failed_transaction_leaves_nothing_behind(database: Database) -> None:
    def insert_then_fail() -> None:
        with database.transaction() as connection:
            _insert_run(connection)
            raise RuntimeError("halfway")

    with pytest.raises(RuntimeError):
        insert_then_fail()

    assert database.query("SELECT COUNT(*) FROM runs")[0][0] == 0


def test_an_inner_transaction_joins_the_outer_one(database: Database) -> None:
    def inner_succeeds_then_outer_fails() -> None:
        with database.transaction():
            with database.transaction() as connection:
                _insert_run(connection)
            raise RuntimeError("the outer part failed")

    with pytest.raises(RuntimeError):
        inner_succeeds_then_outer_fails()

    assert database.query("SELECT COUNT(*) FROM runs")[0][0] == 0


def test_foreign_keys_are_enforced(database: Database) -> None:
    with pytest.raises(sqlite3.IntegrityError), database.transaction() as connection:
        connection.execute(
            """INSERT INTO assessments (run_id, profile_id, requirement_id, requirement_version,
                                        verdict, decided_by, recorded_at)
               VALUES ('no-such-run', 'P1', 'R1', 1, 'unknown', 'rules', 't')"""
        )


@pytest.mark.parametrize("status", list(RunStatus))
def test_every_run_status_can_be_stored(database: Database, status: RunStatus) -> None:
    with database.transaction() as connection:
        _insert_run(connection, status=status.value)


def test_an_llm_step_with_missing_usage_is_refused_by_the_schema(database: Database) -> None:
    """Even if a repository had a bug, an LLM step without its cost can't be stored."""
    with database.transaction() as connection:
        _insert_run(connection)
    with pytest.raises(sqlite3.IntegrityError), database.transaction() as connection:
        connection.execute(
            """INSERT INTO trace_steps (run_id, seq, recorded_at, action, input, output,
                                        decision, latency_ms, llm_model, tokens_in)
               VALUES ('r1', 1, 't', 'plan', 'null', 'null', 'x', 5, 'model', 10)"""
        )


def test_a_met_verdict_without_a_quote_is_refused_by_the_schema(database: Database) -> None:
    with database.transaction() as connection:
        _insert_run(connection)
    with pytest.raises(sqlite3.IntegrityError), database.transaction() as connection:
        connection.execute(
            """INSERT INTO assessments (run_id, profile_id, requirement_id, requirement_version,
                                        verdict, decided_by, recorded_at)
               VALUES ('r1', 'P1', 'R1', 1, 'met', 'rules', 't')"""
        )
