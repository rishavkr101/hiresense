"""The answer key as (profile, must-have, labelled verdict) items, for the measurement tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hiresense.container import Container
from hiresense.data_loading import ProfileLoader
from hiresense.evaluation import (
    LabelSplit,
    ReferenceLabel,
    ReferenceRequirements,
    RequirementLabel,
    read_reference_labels,
)
from hiresense.models import Requirement, RequirementCategory
from hiresense.profile_normalization import NormalizedProfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELS_FILE = PROJECT_ROOT / "labels" / "labels.jsonl"
REQUIREMENTS_FILE = PROJECT_ROOT / "labels" / "reference_requirements.yaml"

# Must-haves judged from evidence; location and years are rule checks on facts.
JUDGED_CATEGORIES = frozenset({RequirementCategory.SKILL, RequirementCategory.OTHER})


@dataclass(frozen=True, slots=True)
class LabelledRequirement:
    label: ReferenceLabel
    requirement: Requirement
    gold: RequirementLabel
    candidate: NormalizedProfile

    @property
    def is_judged(self) -> bool:
        return self.requirement.category in JUDGED_CATEGORIES


def labelled_requirements(container: Container, split: LabelSplit) -> list[LabelledRequirement]:
    profiles = ProfileLoader().load_file(container.settings.data_dir / "profiles.json").profiles
    normalized = {p.id: container.profile_normalizer.normalize(p) for p in profiles}
    requirements = ReferenceRequirements.from_yaml_file(REQUIREMENTS_FILE)
    items: list[LabelledRequirement] = []
    for label in read_reference_labels(LABELS_FILE):
        if label.split is not split:
            continue
        by_id = {r.id: r for r in requirements.brief(label.brief_id).must_haves}
        for gold in label.verdicts:
            items.append(
                LabelledRequirement(
                    label=label,
                    requirement=by_id[gold.requirement_id],
                    gold=gold,
                    candidate=normalized[label.profile_id],
                )
            )
    return items
