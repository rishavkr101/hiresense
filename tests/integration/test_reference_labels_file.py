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
from tools.dataset_generation.build_dataset import REVISION_2_SLOTS, build_dataset
from tools.labelling.select_profiles import (
    KEYWORDS_FILE,
    PROFILES_PER_BRIEF,
    ProfileSelector,
    SelectionReason,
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


def test_first_pass_selected_thirty_per_brief_and_additions_are_revision_2(
    project_root: Path,
) -> None:
    batch = json.loads((project_root / "labels" / "labelling_batch.json").read_text("utf-8"))
    for chosen in batch["briefs"].values():
        added = {pid for pid, reason in chosen.items() if reason == SelectionReason.ADDED_LATER}
        assert len(chosen) - len(added) == PROFILES_PER_BRIEF
        assert added <= set(REVISION_2_SLOTS)


def test_first_pass_selection_is_reproducible(
    project_root: Path, requirements: ReferenceRequirements
) -> None:
    """The first pass chose from dataset revision 1, so it is re-run on a rebuild of it."""
    batch = json.loads((project_root / "labels" / "labelling_batch.json").read_text("utf-8"))
    first_pass = {
        **batch,
        "briefs": {
            brief_id: {
                pid: reason
                for pid, reason in chosen.items()
                if reason != SelectionReason.ADDED_LATER
            }
            for brief_id, chosen in batch["briefs"].items()
        },
    }
    revision_1 = build_dataset(revision=1)
    keywords = yaml.safe_load(KEYWORDS_FILE.read_text(encoding="utf-8"))

    selections = ProfileSelector(
        revision_1.profiles, revision_1.manifest, keywords, batch["seed"]
    ).select(requirements.brief_ids)

    assert batch_document(selections, batch["seed"]) == first_pass


def test_revision_2_replaced_only_unlabelled_background_profiles(project_root: Path) -> None:
    revision_1 = build_dataset(revision=1)
    revision_2 = build_dataset()
    planted_in_1 = {entry["profile_id"] for entry in revision_1.manifest["planted"]}
    batch = json.loads((project_root / "labels" / "labelling_batch.json").read_text("utf-8"))
    first_pass_ids = {
        pid
        for chosen in batch["briefs"].values()
        for pid, reason in chosen.items()
        if reason != SelectionReason.ADDED_LATER
    }

    changed = {
        new["id"]
        for old, new in zip(revision_1.profiles, revision_2.profiles, strict=True)
        if old != new
    }

    assert changed == set(REVISION_2_SLOTS)
    assert not changed & planted_in_1
    assert not changed & first_pass_ids


def test_about_a_third_of_each_brief_is_held_out(labels: list[ReferenceLabel]) -> None:
    for brief_id in {label.brief_id for label in labels}:
        splits = Counter(label.split for label in labels if label.brief_id == brief_id)
        assert set(splits) == {LabelSplit.TUNE, LabelSplit.HOLDOUT}
        assert 7 <= splits[LabelSplit.HOLDOUT] <= 13, (brief_id, splits)


def test_answer_key_contains_every_grade(labels: list[ReferenceLabel]) -> None:
    assert {int(label.grade) for label in labels} == {0, 1, 2, 3}
