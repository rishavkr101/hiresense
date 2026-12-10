"""Chooses which profiles to label for each brief and prepares the blind labeller's packets.

    uv run python -m tools.labelling.select_profiles --packet-dir DIR

For each brief, about 30 profiles:
- every profile planted for that brief (fits, near misses, traps...);
- lookalikes: the profiles that share the most keywords with the brief, so "not qualified"
  labels are realistic near misses rather than easy noise;
- a few data-quality profiles and a few random background profiles.

Outputs:
- ``labels/labelling_batch.json``: which profiles were chosen and why (kept for analysis);
- ``DIR/``: what the labeller may see and nothing more: the rubric, and one packet per brief
  with the brief, its must-haves and the chosen profiles in shuffled order. The planted
  manifest and the selection reasons are not in it.

The planted manifest is read here, to choose profiles. That is its documented purpose
("labelling help and analysis"); it never reaches the labeller or the agent.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from hiresense.data_loading import read_json_array
from hiresense.evaluation import ReferenceRequirements

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
LABELS_DIR = PROJECT_ROOT / "labels"
KEYWORDS_FILE = Path(__file__).with_name("selection_keywords.yaml")
BATCH_FILE = LABELS_DIR / "labelling_batch.json"

DEFAULT_SEED = 2026
PROFILES_PER_BRIEF = 30
DATA_QUALITY_PER_BRIEF = 2
RANDOM_BACKGROUND_PER_BRIEF = 2

Record = Mapping[str, Any]


class SelectionReason(StrEnum):
    PLANTED = "planted"  # written for this brief
    LOOKALIKE = "lookalike"  # shares keywords with the brief
    DATA_QUALITY = "data_quality"  # messy record
    RANDOM = "random"  # random background profile
    ADDED_LATER = "added_later"  # planted in a later dataset revision, labelled separately


@dataclass(frozen=True, slots=True)
class BriefSelection:
    brief_id: str
    reason_by_profile_id: dict[str, SelectionReason]

    @property
    def profile_ids(self) -> list[str]:
        return list(self.reason_by_profile_id)


class LookalikeScorer:
    """Counts how many of a brief's keywords appear in a profile's text."""

    def __init__(self, keywords: Sequence[str]) -> None:
        self._patterns = tuple(
            re.compile(rf"(?<![\w-]){re.escape(word.casefold())}(?![\w-])") for word in keywords
        )

    def score(self, record: Record) -> int:
        text = _profile_text(record).casefold()
        return sum(1 for pattern in self._patterns if pattern.search(text))


class ProfileSelector:
    def __init__(
        self,
        profiles: Sequence[Record],
        manifest: Mapping[str, Any],
        keywords_by_brief: Mapping[str, Sequence[str]],
        seed: int = DEFAULT_SEED,
    ) -> None:
        self._profiles = {str(record["id"]): record for record in profiles}
        self._keywords_by_brief = keywords_by_brief
        self._seed = seed
        self._planted_by_brief: dict[str, list[str]] = {}
        self._data_quality_ids: list[str] = []
        for entry in manifest["planted"]:
            if entry["brief_id"] is None:
                self._data_quality_ids.append(entry["profile_id"])
            else:
                self._planted_by_brief.setdefault(entry["brief_id"], []).append(entry["profile_id"])
        self._all_planted_ids = {entry["profile_id"] for entry in manifest["planted"]}

    def select(self, brief_ids: Sequence[str]) -> list[BriefSelection]:
        data_quality = sorted(self._data_quality_ids)
        random.Random(self._seed).shuffle(data_quality)
        selections = []
        for position, brief_id in enumerate(brief_ids):
            start = position * DATA_QUALITY_PER_BRIEF
            selections.append(
                self._select_for(brief_id, data_quality[start : start + DATA_QUALITY_PER_BRIEF])
            )
        return selections

    def _select_for(self, brief_id: str, data_quality_ids: Sequence[str]) -> BriefSelection:
        rng = random.Random(f"{self._seed}-{brief_id}")
        chosen: dict[str, SelectionReason] = {}
        for profile_id in sorted(self._planted_by_brief.get(brief_id, [])):
            chosen[profile_id] = SelectionReason.PLANTED
        for profile_id in data_quality_ids:
            chosen[profile_id] = SelectionReason.DATA_QUALITY

        lookalike_count = PROFILES_PER_BRIEF - RANDOM_BACKGROUND_PER_BRIEF - len(chosen)
        scorer = LookalikeScorer(self._keywords_by_brief[brief_id])
        remaining = [pid for pid in sorted(self._profiles) if pid not in chosen]
        rng.shuffle(remaining)  # random order among equal scores
        remaining.sort(key=lambda pid: scorer.score(self._profiles[pid]), reverse=True)
        for profile_id in remaining[:lookalike_count]:
            chosen[profile_id] = SelectionReason.LOOKALIKE

        background = [
            pid
            for pid in sorted(self._profiles)
            if pid not in chosen and pid not in self._all_planted_ids
        ]
        for profile_id in rng.sample(background, RANDOM_BACKGROUND_PER_BRIEF):
            chosen[profile_id] = SelectionReason.RANDOM
        return BriefSelection(brief_id, chosen)


class LabellingPacketWriter:
    """Writes the only files the blind labeller is given."""

    def __init__(
        self,
        profiles: Sequence[Record],
        briefs: Sequence[Record],
        requirements: ReferenceRequirements,
        rubric_path: Path,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self._profiles = {str(record["id"]): record for record in profiles}
        self._brief_text = {str(brief["id"]): str(brief["text"]) for brief in briefs}
        self._requirements = requirements
        self._rubric_path = rubric_path
        self._seed = seed

    def write(self, selections: Sequence[BriefSelection], packet_dir: Path) -> None:
        packet_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._rubric_path, packet_dir / "RUBRIC.md")
        for selection in selections:
            path = packet_dir / f"packet_{selection.brief_id}.json"
            path.write_text(_to_json(self._packet(selection)), encoding="utf-8")

    def _packet(self, selection: BriefSelection) -> dict[str, Any]:
        brief = self._requirements.brief(selection.brief_id)
        profile_ids = sorted(selection.profile_ids)
        # Shuffled so planted, lookalike and random profiles are interleaved.
        random.Random(f"{self._seed}-packet-{selection.brief_id}").shuffle(profile_ids)
        packet: dict[str, Any] = {
            "brief": {"id": selection.brief_id, "text": self._brief_text[selection.brief_id]},
            "must_haves": [
                {"id": requirement.id, "text": requirement.text} for requirement in brief.must_haves
            ],
        }
        if brief.clarification_answers:
            packet["clarification_answers"] = brief.clarification_answers
        packet["as_of"] = "2026-12"
        packet["profiles"] = [self._profiles[profile_id] for profile_id in profile_ids]
        return packet


def batch_document(selections: Sequence[BriefSelection], seed: int) -> dict[str, Any]:
    return {
        "purpose": "Which profiles were chosen for labelling, per brief, and why.",
        "seed": seed,
        "briefs": {
            selection.brief_id: {
                profile_id: reason.value
                for profile_id, reason in sorted(selection.reason_by_profile_id.items())
            }
            for selection in selections
        },
    }


def _profile_text(record: Record) -> str:
    parts: list[str] = []
    for field_name in ("title", "summary"):
        if isinstance(record.get(field_name), str):
            parts.append(record[field_name])
    skills = record.get("skills")
    if isinstance(skills, list):
        parts.extend(skill for skill in skills if isinstance(skill, str))
    elif isinstance(skills, str):
        parts.append(skills)
    jobs = record.get("jobs")
    if isinstance(jobs, list):
        for job in jobs:
            if isinstance(job, Mapping):
                parts.extend(
                    str(job[key])
                    for key in ("title", "description")
                    if isinstance(job.get(key), str)
                )
    return "\n".join(parts)


def _records(items: Sequence[object]) -> list[Record]:
    return [item for item in items if isinstance(item, Mapping)]


def _to_json(document: object) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--packet-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    profiles = _records(read_json_array(DATA_DIR / "profiles.json"))
    briefs = _records(read_json_array(DATA_DIR / "briefs.json"))
    manifest = json.loads((DATA_DIR / "planted_manifest.json").read_text(encoding="utf-8"))
    keywords = yaml.safe_load(KEYWORDS_FILE.read_text(encoding="utf-8"))
    requirements = ReferenceRequirements.from_yaml_file(LABELS_DIR / "reference_requirements.yaml")

    selections = ProfileSelector(profiles, manifest, keywords, args.seed).select(
        requirements.brief_ids
    )
    BATCH_FILE.write_text(_to_json(batch_document(selections, args.seed)), encoding="utf-8")
    LabellingPacketWriter(
        profiles, briefs, requirements, LABELS_DIR / "RUBRIC.md", args.seed
    ).write(selections, args.packet_dir)

    for selection in selections:
        counts: dict[str, int] = {}
        for reason in selection.reason_by_profile_id.values():
            counts[reason.value] = counts.get(reason.value, 0) + 1
        print(f"{selection.brief_id}: {len(selection.profile_ids)} profiles {counts}")
    print(f"Wrote {BATCH_FILE.relative_to(PROJECT_ROOT)} and packets in {args.packet_dir}")


if __name__ == "__main__":
    main()
