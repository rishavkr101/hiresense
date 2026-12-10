from __future__ import annotations

import pytest

from hiresense.models import EmploymentRecord, YearMonth
from hiresense.profile_normalization import (
    DateStatus,
    EmploymentTimeline,
    parse_end_date,
    parse_start_date,
)

AS_OF = YearMonth(2026, 12)


@pytest.mark.parametrize(
    ("raw", "status"),
    [
        ("2021-03", DateStatus.VALID),
        (None, DateStatus.MISSING),
        ("", DateStatus.MISSING),
        ("March 2021", DateStatus.MALFORMED),
        ("2021/03", DateStatus.MALFORMED),
        ("2021-13", DateStatus.MALFORMED),
        ("2027-05", DateStatus.IN_FUTURE),
    ],
)
def test_start_date_status(raw: str | None, status: DateStatus) -> None:
    assert parse_start_date(raw, AS_OF).status is status


def test_null_end_means_current_job_running_to_as_of() -> None:
    end = parse_end_date(None, AS_OF)

    assert end.status is DateStatus.CURRENT
    assert end.month == AS_OF


def _timeline(*jobs: tuple[str | None, str | None]) -> EmploymentTimeline:
    records = [EmploymentRecord(start=start, end=end) for start, end in jobs]
    return EmploymentTimeline.from_jobs(records, AS_OF)


def test_current_job_months_run_to_as_of() -> None:
    (period,) = _timeline(("2021-03", None)).periods

    assert period.is_current
    assert period.months == 70  # March 2021 through December 2026


def test_total_months_counts_overlaps_once_and_skips_gaps() -> None:
    timeline = _timeline(
        ("2020-01", "2021-01"),  # 13 months, both ends included
        ("2020-07", "2021-07"),  # overlaps the first: together they cover 2020-01..2021-07 = 19
        ("2023-01", "2024-01"),  # after a gap: adds 13
    )

    assert timeline.total_months() == 32


def test_end_before_start_has_no_interval() -> None:
    (period,) = _timeline(("2022-05", "2021-03")).periods

    assert period.ends_before_it_starts
    assert period.interval is None
    assert period.months is None


def test_completeness_requires_every_job_dated() -> None:
    assert _timeline(("2020-01", "2021-01")).is_complete
    assert not _timeline(("2020-01", "2021-01"), (None, "2022-01")).is_complete
    assert not _timeline().is_complete


def test_overlaps_reports_only_long_ones() -> None:
    timeline = _timeline(
        ("2020-01", "2021-02"),
        ("2021-01", None),  # 1 month overlap with job 0: a normal handover
        ("2022-01", None),  # two current jobs: overlap to as-of
    )

    overlaps = timeline.overlaps(longer_than_months=3)

    assert [(o.first_job_index, o.second_job_index) for o in overlaps] == [(1, 2)]
    assert overlaps[0].months == 60


def test_back_to_back_jobs_lose_no_months() -> None:
    timeline = _timeline(("2020-01", "2021-02"), ("2021-03", None))

    assert timeline.total_months() == 84  # 14 + 70: exactly 7 years


def test_single_month_job_counts_as_one_month() -> None:
    (period,) = _timeline(("2021-03", "2021-03")).periods

    assert period.months == 1
