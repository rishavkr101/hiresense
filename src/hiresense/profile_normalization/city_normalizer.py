"""Standardising free-text locations ("Bangalore, India", "Pune (Remote)") to one city name."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

# Location text is split on these into parts, e.g. "Pune (Remote)" -> "Pune", "Remote".
_PART_SEPARATORS = re.compile(r"[,/()|;]|\s[-\u2013]\s")  # \u2013 is an en dash


@dataclass(frozen=True, slots=True)
class NormalizedLocation:
    city: str | None  # canonical city name; None when no city is given
    is_remote: bool
    # True only when the city matched a listed name or alias. An unrecognised city may be a
    # typo ("Chenai") or a real city we never listed: a location requirement checked against
    # it must be "unknown", never "not met", so a typo cannot silently exclude a candidate.
    is_recognised: bool


class _CityConfigFile(BaseModel):
    """Shape of config/cities.yaml, validated so a bad edit fails loudly at startup."""

    model_config = ConfigDict(extra="forbid")

    country: str | None = None  # the country every listed city is in
    cities: dict[str, list[str]]
    remote_markers: list[str] = []
    non_city_terms: list[str] = []


class CityNormalizer:
    """Maps spellings to a canonical city using a configurable alias table.

    Matching is exact after ignoring case and whitespace; there is no fuzzy or typo matching.
    Cities not in the table are kept (in title case) rather than discarded, and marked
    ``is_recognised=False`` so later stages can send them to a human instead of guessing.
    """

    def __init__(
        self,
        city_aliases: Mapping[str, Sequence[str]],
        remote_markers: Iterable[str] = (),
        non_city_terms: Iterable[str] = (),
        country: str | None = None,
    ) -> None:
        self._country = country
        self._canonical_by_key: dict[str, str] = {}
        for canonical, aliases in city_aliases.items():
            for spelling in (canonical, *aliases):
                self._canonical_by_key[_match_key(spelling)] = canonical
        self._remote_patterns = tuple(
            re.compile(rf"\b{re.escape(_match_key(marker))}\b") for marker in remote_markers
        )
        self._non_city_keys = frozenset(_match_key(term) for term in non_city_terms)

    @classmethod
    def from_yaml_file(cls, path: Path) -> CityNormalizer:
        config = _CityConfigFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        return cls(config.cities, config.remote_markers, config.non_city_terms, config.country)

    @property
    def country(self) -> str | None:
        """The country all listed cities are in, if the configuration names one."""
        return self._country

    def normalize(self, raw_location: str | None) -> NormalizedLocation:
        if raw_location is None:
            return NormalizedLocation(city=None, is_remote=False, is_recognised=False)

        city: str | None = None
        is_recognised = False
        is_remote = False
        for part in _PART_SEPARATORS.split(raw_location):
            key = _match_key(part)
            for pattern in self._remote_patterns:
                if pattern.search(key):
                    is_remote = True
                    key = _match_key(pattern.sub(" ", key))
            if not key or key in self._non_city_keys or city is not None:
                continue
            listed_city = self._canonical_by_key.get(key)
            is_recognised = listed_city is not None
            city = listed_city if listed_city is not None else _title_case(key)

        return NormalizedLocation(city=city, is_remote=is_remote, is_recognised=is_recognised)

    def canonical_city(self, raw_location: str | None) -> str | None:
        return self.normalize(raw_location).city

    def cities_mentioned(self, text: str) -> tuple[str, ...]:
        """Canonical cities named anywhere in free text, e.g. a location requirement
        ("Pune, or anywhere in India" -> ("Pune",)), in order of first mention."""
        key = _match_key(text)
        found: list[tuple[int, str]] = []
        for spelling, canonical in self._canonical_by_key.items():
            match = re.search(rf"(?<!\w){re.escape(spelling)}(?!\w)", key)
            if match:
                found.append((match.start(), canonical))
        return tuple(dict.fromkeys(canonical for _, canonical in sorted(found)))

    def city_mentions(self, text: str) -> list[tuple[str, str]]:
        """``(canonical city, the words as written)`` for each city named in ``text``, in
        order. The written words are an exact substring of ``text``, so they can be quoted."""
        found: list[tuple[int, int, str]] = []
        for spelling, canonical in self._canonical_by_key.items():
            words = r"\s+".join(re.escape(word) for word in spelling.split())
            for match in re.finditer(rf"(?<!\w){words}(?!\w)", text, flags=re.IGNORECASE):
                found.append((match.start(), match.end(), canonical))
        kept: list[tuple[int, int, str]] = []
        for start, end, canonical in sorted(found, key=lambda m: (m[0], -(m[1] - m[0]))):
            if not kept or start >= kept[-1][1]:  # the longest spelling at each place wins
                kept.append((start, end, canonical))
        return [(canonical, text[start:end]) for start, end, canonical in kept]

    def mentions_remote(self, text: str) -> bool:
        key = _match_key(text)
        return any(pattern.search(key) for pattern in self._remote_patterns)

    def means_whole_country(self, text: str) -> bool:
        """Whether a location requirement accepts anywhere in the country: it says remote or
        anywhere ("Pune or remote India"), or names the country and no city ("Based in
        India"). "Bengaluru, India" names a city, so it means Bengaluru."""
        if self.mentions_remote(text):
            return True
        return self.mentions_country(text) and not self.cities_mentioned(text)

    def mentions_country(self, text: str | None) -> bool:
        if text is None or self._country is None:
            return False
        return (
            re.search(rf"\b{re.escape(_match_key(self._country))}\b", _match_key(text)) is not None
        )


def _match_key(text: str) -> str:
    """Case- and whitespace-insensitive form used for all comparisons."""
    return " ".join(text.casefold().split())


def _title_case(key: str) -> str:
    return " ".join(word.capitalize() for word in key.split())
