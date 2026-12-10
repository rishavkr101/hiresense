"""A candidate's job history as dated periods, measured against the as-of date.

Dates here are read leniently: a bad date never raises. It gets a status (missing,
malformed, in the future) so later steps can treat it as "unknown" and flag it.

Months are counted inclusively, the way CVs are read: "2021-03 to 2021-05" means the person
worked March, April and May, so 3 months. A current job runs through the as-of month.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from hiresense.models import EmploymentRecord, YearMonth


class DateStatus(StrEnum):
    VALID = "valid"
    CURRENT = "current"  # end is null: the job is ongoing, so it runs to the as-of date
    MISSING = "missing"  # absent or blank
    MALFORMED = "malformed"  # present but not YYYY-MM
    IN_FUTURE = "in_future"  # after the as-of date


@dataclass(frozen=True, slots=True)
class JobDate:
    status: DateStatus
    month: YearMonth | None  # the usable month; None unless VALID or CURRENT


def parse_start_date(raw: str | None, as_of: YearMonth) -> JobDate:
    if raw is None or not raw.strip():
        return JobDate(DateStatus.MISSING, None)
    return _parse_present_date(raw, as_of)


def parse_end_date(raw: str | None, as_of: YearMonth) -> JobDate:
    if raw is None:
        return JobDate(DateStatus.CURRENT, as_of)
    if not raw.strip():
        return JobDate(DateStatus.MISSING, None)
    return _parse_present_date(raw, as_of)


def _parse_present_date(raw: str, as_of: YearMonth) -> JobDate:
    try:
        month = YearMonth.parse(raw)
    except ValueError:
        return JobDate(DateStatus.MALFORMED, None)
    if month > as_of:
        return JobDate(DateStatus.IN_FUTURE, None)
    return JobDate(DateStatus.VALID, month)


def inclusive_months(first: YearMonth, last: YearMonth) -> int:
    """Number of calendar months from ``first`` through ``last``, both included."""
    return first.months_until(last) + 1


@dataclass(frozen=True, slots=True)
class EmploymentPeriod:
    job_index: int  # position in the profile's jobs list, for "jobs[i]" source paths
    start: JobDate
    end: JobDate

    @property
    def is_current(self) -> bool:
        return self.end.status is DateStatus.CURRENT

    @property
    def ends_before_it_starts(self) -> bool:
        return (
            self.start.month is not None
            and self.end.month is not None
            and self.end.month < self.start.month
        )

    @property
    def interval(self) -> tuple[YearMonth, YearMonth] | None:
        """(first month, last month) when both dates are usable and in order; else None."""
        if self.start.month is None or self.end.month is None or self.ends_before_it_starts:
            return None
        return self.start.month, self.end.month

    @property
    def months(self) -> int | None:
        interval = self.interval
        return None if interval is None else inclusive_months(*interval)


@dataclass(frozen=True, slots=True)
class JobOverlap:
    first_job_index: int
    second_job_index: int
    months: int


class EmploymentTimeline:
    def __init__(self, periods: Iterable[EmploymentPeriod]) -> None:
        self._periods = tuple(periods)

    @classmethod
    def from_jobs(cls, jobs: Iterable[EmploymentRecord], as_of: YearMonth) -> EmploymentTimeline:
        return cls(
            EmploymentPeriod(
                job_index=index,
                start=parse_start_date(job.start, as_of),
                end=parse_end_date(job.end, as_of),
            )
            for index, job in enumerate(jobs)
        )

    @property
    def periods(self) -> tuple[EmploymentPeriod, ...]:
        return self._periods

    @property
    def is_complete(self) -> bool:
        """True when there is at least one job and every job has usable, ordered dates."""
        return bool(self._periods) and all(p.interval is not None for p in self._periods)

    def total_months(self) -> int:
        """Months covered by at least one dated job. Overlaps count once; gaps don't count."""
        intervals = sorted(i for p in self._periods if (i := p.interval) is not None)
        if not intervals:
            return 0

        total = 0
        block_start, block_end = intervals[0]
        for start, end in intervals[1:]:
            if start <= block_end:  # overlaps the current block: extend it
                block_end = max(block_end, end)
            else:  # a new block begins: close the current one
                total += inclusive_months(block_start, block_end)
                block_start, block_end = start, end
        return total + inclusive_months(block_start, block_end)

    def overlaps(self, longer_than_months: int) -> tuple[JobOverlap, ...]:
        """Pairs of jobs that run at the same time for more than the given months."""
        dated = [(p.job_index, i) for p in self._periods if (i := p.interval) is not None]
        found: list[JobOverlap] = []
        for position, (first_index, (first_start, first_end)) in enumerate(dated):
            for second_index, (second_start, second_end) in dated[position + 1 :]:
                shared_start = max(first_start, second_start)
                shared_end = min(first_end, second_end)
                if shared_start > shared_end:
                    continue
                shared_months = inclusive_months(shared_start, shared_end)
                if shared_months > longer_than_months:
                    found.append(JobOverlap(first_index, second_index, shared_months))
        return tuple(found)
