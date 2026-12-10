"""Idempotency keys: reserve, complete, release, replay, reuse and abandoned reservations."""

from __future__ import annotations

import pytest

from hiresense.storage import (
    Database,
    IdempotencyRepository,
    InProgress,
    KeyReusedError,
    Replay,
    Reserved,
    request_fingerprint,
)
from tests.manual_clock import ManualClock


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def keys(clock: ManualClock) -> IdempotencyRepository:
    return IdempotencyRepository(Database.open(":memory:"), clock)


FIRST = request_fingerprint("POST", "/runs", b'{"brief_text": "SRE in Chennai"}')


def test_a_new_key_is_reserved(keys: IdempotencyRepository) -> None:
    assert isinstance(keys.reserve("k1", "start_run", FIRST), Reserved)


def test_a_completed_key_replays_the_stored_response(keys: IdempotencyRepository) -> None:
    keys.reserve("k1", "start_run", FIRST)
    keys.complete("k1", 201, {"run_id": "run_1"}, run_id=None)

    replay = keys.reserve("k1", "start_run", FIRST)

    assert replay == Replay(201, {"run_id": "run_1"})


def test_a_key_still_running_is_reported_in_progress(keys: IdempotencyRepository) -> None:
    keys.reserve("k1", "start_run", FIRST)

    assert isinstance(keys.reserve("k1", "start_run", FIRST), InProgress)


def test_a_released_key_can_run_again(keys: IdempotencyRepository) -> None:
    keys.reserve("k1", "start_run", FIRST)
    keys.release("k1")

    assert isinstance(keys.reserve("k1", "start_run", FIRST), Reserved)


def test_a_key_sent_with_a_different_request_is_refused(keys: IdempotencyRepository) -> None:
    keys.reserve("k1", "start_run", FIRST)
    other = request_fingerprint("POST", "/runs", b'{"brief_text": "SRE in Pune"}')

    with pytest.raises(KeyReusedError):
        keys.reserve("k1", "start_run", other)


def test_a_reservation_left_by_a_crash_is_taken_over(
    keys: IdempotencyRepository, clock: ManualClock
) -> None:
    keys.reserve("k1", "start_run", FIRST)
    clock.advance(16 * 60)

    assert isinstance(keys.reserve("k1", "start_run", FIRST), Reserved)


def test_releasing_never_removes_a_completed_response(keys: IdempotencyRepository) -> None:
    keys.reserve("k1", "start_run", FIRST)
    keys.complete("k1", 201, {"run_id": "run_1"}, run_id=None)
    keys.release("k1")

    assert isinstance(keys.reserve("k1", "start_run", FIRST), Replay)


def test_the_fingerprint_covers_method_path_and_body() -> None:
    assert request_fingerprint("POST", "/runs", b"{}") != request_fingerprint(
        "POST", "/runs/x/approve", b"{}"
    )
    assert request_fingerprint("POST", "/a", b"bc") != request_fingerprint("POST", "/ab", b"c")
