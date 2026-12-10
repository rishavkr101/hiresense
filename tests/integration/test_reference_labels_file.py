"""The committed answer key is complete, consistent and matches the committed data."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from hiresense.data_loading import read_json_array
from hiresense.evaluation import (
    LabelSplit,
    ReferenceLabel,
    ReferenceLabelChecker,
    ReferenceRequirements,
    read_reference_labels,
)
from hiresense.models import RequirementSource
from tools.labelling.select_profiles import (
    KEYWORDS_FILE,
    PROFILES_PER_BRIEF,
    ProfileSelector,
    batch_document,
)


@pytest.fixture(scope="module")
def requirements(project_root: Path) -> ReferenceRequirements:
    return ReferenceRequirements.from_yaml_file(
        project_root / "labels" / "reference_requirements.yaml"
    )


@pytest.fixture(scope="module")
def labels(project_root: Path) -> list[ReferenceLabel]:
    return read_reference_labels(project_root / "labels" / "labels.jsonl")


@pytest.fixture(scope="module")
def raw_profiles(project_root: Path) -> list[Mapping[str, Any]]:
    items = read_json_array(project_root / "data" / "profiles.json")
    return [item for item in items if isinstance(item, Mapping)]


def test_every_brief_has_reference_must_haves(
    project_root: Path, requirements: ReferenceRequirements
) -> None:
    briefs = read_json_array(project_root / "data" / "briefs.json")
    brief_ids = {brief["id"] for brief in briefs if isinstance(brief, Mapping)}

    assert set(requirements.brief_ids) == brief_ids
    for brief_id in brief_ids:
        assert requirements.must_have_ids(brief_id)


def test_vague_brief_is_labelled_through_clarification_answers(
    requirements: ReferenceRequirements,
) -> None:
    b2 = requirements.brief("B2")

    assert b2.clarification_answers
    assert all(r.source is RequirementSource.CLARIFICATION for r in b2.requirements)


def test_labels_pass_every_check(
    labels: list[ReferenceLabel],
    raw_profiles: list[Mapping[str, Any]],
    requirements: ReferenceRequirements,
) -> None:
    problems = ReferenceLabelChecker(raw_profiles, requirements).check_all(labels)

    assert problems == [], "\n".join(str(problem) for problem in problems)


def test_labels_cover_exactly_the_selected_profiles(
    project_root: Path, labels: list[ReferenceLabel]
) -> None:
    batch = json.loads((project_root / "labels" / "labelling_batch.json").read_text("utf-8"))
    selected = {
        (brief_id, profile_id)
        for brief_id, chosen in batch["briefs"].items()
        for profile_id in chosen
    }

    assert {label.key for label in labels} == selected
    assert Counter(label.brief_id for label in labels) == dict.fromkeys(
        batch["briefs"], PROFILES_PER_BRIEF
    )


def test_selection_is_reproducible(
    project_root: Path,
    raw_profiles: list[Mapping[str, Any]],
    requirements: ReferenceRequirements,
) -> None:
    batch = json.loads((project_root / "labels" / "labelling_batch.json").read_text("utf-8"))
    manifest = json.loads((project_root / "data" / "planted_manifest.json").read_text("utf-8"))
    keywords = yaml.safe_load(KEYWORDS_FILE.read_text(encoding="utf-8"))

    selections = ProfileSelector(raw_profiles, manifest, keywords, batch["seed"]).select(
        requirements.brief_ids
    )

    assert batch_document(selections, batch["seed"]) == batch


def test_about_a_third_of_each_brief_is_held_out(labels: list[ReferenceLabel]) -> None:
    for brief_id in {label.brief_id for label in labels}:
        splits = Counter(label.split for label in labels if label.brief_id == brief_id)
        assert set(splits) == {LabelSplit.TUNE, LabelSplit.HOLDOUT}
        assert 7 <= splits[LabelSplit.HOLDOUT] <= 13, (brief_id, splits)


def test_answer_key_contains_every_grade(labels: list[ReferenceLabel]) -> None:
    assert {int(label.grade) for label in labels} == {0, 1, 2, 3}
