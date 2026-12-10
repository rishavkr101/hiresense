from __future__ import annotations

import pytest

from hiresense.models.year_month import YearMonth


def test_parse_and_format_round_trip() -> None:
    assert str(YearMonth.parse("2021-03")) == "2021-03"
    assert YearMonth.parse(" 2021-03 ") == YearMonth(2021, 3)


@pytest.mark.parametrize("bad", ["2021-3", "2021/03", "March 2021", "2021-00", "2021-13", ""])
def test_parse_rejects_malformed(bad: str) -> None:
    with pytest.raises(ValueError, match=r"YYYY-MM|month"):
        YearMonth.parse(bad)


def test_months_until() -> None:
    assert YearMonth(2021, 3).months_until(YearMonth(2026, 12)) == 69
    assert YearMonth(2026, 12).months_until(YearMonth(2021, 3)) == -69
    assert YearMonth(2024, 1).months_until(YearMonth(2024, 1)) == 0


def test_ordering_is_calendar_order() -> None:
    assert YearMonth(2015, 6) < YearMonth(2015, 7) < YearMonth(2016, 1)
