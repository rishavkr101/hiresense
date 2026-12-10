"""Where the system gets the current time, so tests can control it.

Two kinds of time: wall-clock time (``now``) for timestamps people read, and a monotonic
counter (``elapsed_seconds``) for measuring how long something took, which never jumps
when the system clock is adjusted.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Protocol


class Clock(Protocol):
    def now(self) -> datetime:
        """The current time, timezone-aware, in UTC."""
        ...

    def elapsed_seconds(self) -> float:
        """A monotonic reading in seconds; only differences between readings mean anything."""
        ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)

    def elapsed_seconds(self) -> float:
        return time.perf_counter()
