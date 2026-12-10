"""Guards for the committed dataset: it is reproducible, loads cleanly, and contains every
case the design promises. If these fail after editing the generator, regenerate with:
    uv run python -m tools.dataset_generation.build_dataset
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from hiresense.data_loading import BriefLoader, LoadIssueKind, ProfileLoader, ProfileLoadResult
from hiresense.models import YearMonth
from hiresense.profile_normalization import (
    CityNormalizer,
    DataQualityChecker,
    DataQualityIssue,
    ProfileNormalizer,
)
from tools.dataset_generation.build_dataset import build_dataset
from tools.dataset_generation.planting import MessyCase, PlantRole


@pytest.fixture(scope="module")
def data_dir(project_root: Path) -> Path:
    return project_root / "data"


@pytest.fixture(scope="module")
def loaded(data_dir: Path) -> ProfileLoadResult:
    return ProfileLoader().load_file(data_dir / "profiles.json")


@pytest.fixture(scope="module")
def manifest(data_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((data_dir / "planted_manifest.json").read_text("utf-8"))
    return result


@pytest.fixture(scope="module")
def planted_id_by_key(manifest: dict[str, Any]) -> dict[str, str]:
    return {entry["key"]: entry["profile_id"] for entry in manifest["planted"]}


@pytest.fixture(scope="module")
def normalizer(project_root: Path) -> ProfileNormalizer:
    return ProfileNormalizer(
        CityNormalizer.from_yaml_file(project_root / "config" / "cities.yaml"),
        DataQualityChecker(),
        as_of=YearMonth(2026, 12),
    )


def test_committed_files_match_a_fresh_build(data_dir: Path) -> None:
    for name, expected in build_dataset().files().items():
        assert (data_dir / name).read_text("utf-8") == expected, f"{name} is out of date"


def test_every_profile_loads(loaded: ProfileLoadResult) -> None:
    assert len(loaded.profiles) == 250
    assert loaded.issues_of_kind(LoadIssueKind.RECORD_REJECTED) == ()
    assert loaded.issues_of_kind(LoadIssueKind.DUPLICATE_ID) == ()


def test_load_issues_come_only_from_planted_bad_records(
    loaded: ProfileLoadResult, planted_id_by_key: dict[str, str]
) -> None:
    expected = {planted_id_by_key["dq-unknown-fields"], planted_id_by_key["dq-wrong-types"]}

    assert {issue.profile_id for issue in loaded.issues} == expected


def test_five_briefs_load(data_dir: Path) -> None:
    briefs = BriefLoader().load_file(data_dir / "briefs.json")

    assert [b.id for b in briefs] == ["B1", "B2", "B3", "B4", "B5"]


def test_every_messy_case_is_planted(manifest: dict[str, Any]) -> None:
    planted_cases = {case for entry in manifest["planted"] for case in entry["messy_cases"]}

    assert planted_cases == {case.value for case in MessyCase}


def test_every_brief_has_planted_profiles(manifest: dict[str, Any]) -> None:
    assert {entry["brief_id"] for entry in manifest["planted"]} >= {"B1", "B2", "B3", "B4", "B5"}


def test_hard_to_fill_brief_has_exactly_one_strong_fit(manifest: dict[str, Any]) -> None:
    strong_b4 = [
        e
        for e in manifest["planted"]
        if e["brief_id"] == "B4" and e["role"] == PlantRole.STRONG_FIT
    ]

    assert len(strong_b4) == 1


def test_manifest_points_at_real_profiles(
    loaded: ProfileLoadResult, planted_id_by_key: dict[str, str]
) -> None:
    assert set(planted_id_by_key.values()) <= {p.id for p in loaded.profiles}


def test_ids_do_not_reveal_which_profiles_are_planted(planted_id_by_key: dict[str, str]) -> None:
    positions = sorted(int(pid[1:]) for pid in planted_id_by_key.values())

    # Planted profiles are spread across the whole id range, not packed into one block.
    assert positions[-1] - positions[0] > 2 * len(positions)


@pytest.mark.parametrize(
    ("key", "issue"),
    [
        ("dq-end-before-start", DataQualityIssue.END_BEFORE_START),
        ("dq-two-current-jobs", DataQualityIssue.OVERLAPPING_JOBS),
        ("dq-future-date", DataQualityIssue.FUTURE_DATE),
        ("dq-malformed-dates", DataQualityIssue.MALFORMED_DATE),
        ("b1-prov-years-contradiction", DataQualityIssue.YEARS_CLAIM_MISMATCH),
        ("b3-trap-date-contradiction", DataQualityIssue.END_BEFORE_START),
        ("b5-prov-no-dates", DataQualityIssue.MISSING_DATE),
        ("b5-provisional-misspelled-city", DataQualityIssue.UNRECOGNISED_CITY),
    ],
)
def test_planted_contradictions_are_detected(
    key: str,
    issue: DataQualityIssue,
    loaded: ProfileLoadResult,
    planted_id_by_key: dict[str, str],
    normalizer: ProfileNormalizer,
) -> None:
    profile = next(p for p in loaded.profiles if p.id == planted_id_by_key[key])

    assert normalizer.normalize(profile).has_issue(issue)


def test_strong_fits_have_clean_dates(
    loaded: ProfileLoadResult, manifest: dict[str, Any], normalizer: ProfileNormalizer
) -> None:
    strong_ids = {e["profile_id"] for e in manifest["planted"] if e["role"] == PlantRole.STRONG_FIT}

    for profile in loaded.profiles:
        if profile.id in strong_ids:
            assert normalizer.normalize(profile).quality_flags == (), profile.id


def test_background_profiles_have_clean_dates(
    loaded: ProfileLoadResult, planted_id_by_key: dict[str, str], normalizer: ProfileNormalizer
) -> None:
    planted_ids = set(planted_id_by_key.values())

    for profile in loaded.profiles:
        if profile.id not in planted_ids:
            assert normalizer.normalize(profile).quality_flags == (), profile.id
