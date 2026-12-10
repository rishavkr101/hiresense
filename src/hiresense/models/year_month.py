"""Month-precision dates, the only time granularity profiles use (``YYYY-MM``)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Self

from pydantic import GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema

_YEAR_MONTH_PATTERN = re.compile(r"^(\d{4})-(\d{2})$")
_MIN_YEAR = 1900
_MAX_YEAR = 2100


@dataclass(frozen=True, slots=True, order=True)
class YearMonth:
    """An immutable calendar month. Ordering follows the calendar.

    Strict by design: ``parse`` raises on anything that is not a valid ``YYYY-MM``.
    Lenient handling of messy profile dates (returning "unknown" instead of raising)
    belongs to the profile loader, which decides what a bad date *means*.
    """

    year: int
    month: int

    def __post_init__(self) -> None:
        if not 1 <= self.month <= 12:
            raise ValueError(f"month must be 1-12, got {self.month}")
        if not _MIN_YEAR <= self.year <= _MAX_YEAR:
            raise ValueError(f"year must be {_MIN_YEAR}-{_MAX_YEAR}, got {self.year}")

    @classmethod
    def parse(cls, value: str) -> Self:
        match = _YEAR_MONTH_PATTERN.match(value.strip())
        if match is None:
            raise ValueError(f"expected YYYY-MM, got {value!r}")
        return cls(year=int(match.group(1)), month=int(match.group(2)))

    def months_until(self, later: YearMonth) -> int:
        """Whole months from ``self`` to ``later``; negative if ``later`` is earlier."""
        return (later.year - self.year) * 12 + (later.month - self.month)

    def __str__(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    # Lets pydantic models and settings accept "YYYY-MM" strings for YearMonth fields
    # and serialise them back to the same string.
    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        return core_schema.no_info_plain_validator_function(
            cls._coerce,
            serialization=core_schema.plain_serializer_function_ser_schema(str),
        )

    @classmethod
    def _coerce(cls, value: object) -> YearMonth:
        if isinstance(value, YearMonth):
            return value
        if isinstance(value, str):
            return cls.parse(value)
        raise ValueError(f"expected YYYY-MM string, got {type(value).__name__}")
