from __future__ import annotations

from pathlib import Path

import pytest

from hiresense.profile_normalization import CityNormalizer, NormalizedLocation


@pytest.fixture(scope="module")
def normalizer(project_root: Path) -> CityNormalizer:
    return CityNormalizer.from_yaml_file(project_root / "config" / "cities.yaml")


@pytest.mark.parametrize(
    ("raw", "city"),
    [
        ("Bangalore", "Bengaluru"),
        ("Bengaluru", "Bengaluru"),
        ("  bangalore  ", "Bengaluru"),
        ("Bangalore, India", "Bengaluru"),
        ("Bangalore, Karnataka", "Bengaluru"),
        ("Gurgaon", "Gurugram"),
        ("Secunderabad", "Hyderabad"),
        ("Hybrid - Pune", "Pune"),
    ],
)
def test_spellings_map_to_canonical_city(normalizer: CityNormalizer, raw: str, city: str) -> None:
    assert normalizer.canonical_city(raw) == city


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Remote", NormalizedLocation(city=None, is_remote=True, is_recognised=False)),
        ("Remote, India", NormalizedLocation(city=None, is_remote=True, is_recognised=False)),
        ("Remote India", NormalizedLocation(city=None, is_remote=True, is_recognised=False)),
        ("Pune (Remote)", NormalizedLocation(city="Pune", is_remote=True, is_recognised=True)),
        ("Chennai", NormalizedLocation(city="Chennai", is_remote=False, is_recognised=True)),
    ],
)
def test_remote_is_detected(
    normalizer: CityNormalizer, raw: str, expected: NormalizedLocation
) -> None:
    assert normalizer.normalize(raw) == expected


@pytest.mark.parametrize("raw", ["Chennai", "madras", "Bangalore, India", "BLR"])
def test_listed_names_and_aliases_are_recognised(normalizer: CityNormalizer, raw: str) -> None:
    assert normalizer.normalize(raw).is_recognised


def test_unlisted_city_is_kept_but_not_recognised(normalizer: CityNormalizer) -> None:
    assert normalizer.normalize("  visakhapatnam ") == NormalizedLocation(
        city="Visakhapatnam", is_remote=False, is_recognised=False
    )


@pytest.mark.parametrize(("typo", "city"), [("Chenai", "Chennai"), ("Bangalre", "Bengaluru")])
def test_typos_are_not_corrected(normalizer: CityNormalizer, typo: str, city: str) -> None:
    """No fuzzy matching by design: a typo stays as written and is marked unrecognised."""
    location = normalizer.normalize(typo)

    assert location.city == typo
    assert location.city != city
    assert not location.is_recognised


@pytest.mark.parametrize("raw", [None, "", "   ", "India"])
def test_no_city_given(normalizer: CityNormalizer, raw: str | None) -> None:
    location = normalizer.normalize(raw)

    assert location.city is None
    assert not location.is_recognised


def test_alias_table_can_be_supplied_directly() -> None:
    normalizer = CityNormalizer({"Mumbai": ["Bombay"]})

    assert normalizer.canonical_city("BOMBAY") == "Mumbai"
