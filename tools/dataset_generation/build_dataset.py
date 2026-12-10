"""Builds data/profiles.json, data/briefs.json and data/planted_manifest.json.

    uv run python -m tools.dataset_generation.build_dataset [--seed N] [--output-dir DIR]

Deterministic: the same seed always produces byte-identical files (a test checks this).
Planted and background profiles are shuffled together *before* ids are assigned, so an id
says nothing about whether, or why, a profile was planted.

Revisions. The dataset only changes in ways that keep every existing id and label valid:

- **Revision 1** (P1): 80 planted and 170 background profiles, shuffled, ids P0001-P0250.
- **Revision 2** (P4): 10 planted "paraphrase" profiles (``planted/paraphrase_evidence.py``)
  replace 10 background profiles that were never labelled or referenced, keeping their ids
  (``REVISION_2_SLOTS``). Re-shuffling would have renumbered every profile and invalidated
  the 150 labels made against revision 1.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hiresense.models import YearMonth
from tools.dataset_generation.background_profiles import (
    BackgroundProfileGenerator,
    BackgroundVocabulary,
)
from tools.dataset_generation.hiring_briefs import HIRING_BRIEFS
from tools.dataset_generation.planted import ALL_PLANTED, paraphrase_evidence
from tools.dataset_generation.planting import PlantedProfile, ProfileRecord

DEFAULT_SEED = 2026
AS_OF = YearMonth(2026, 12)
TOTAL_PROFILES = 250
REVISION = 2

# Revision 2: id of a revision-1 background profile -> key of the planted profile replacing it.
# Chosen once (seeded sample) among background ids that no label, test or document mentions.
REVISION_2_SLOTS: dict[str, str] = {
    "P0006": "b5-paraphrase-incident",
    "P0021": "b1-paraphrase-distributed",
    "P0028": "b2-paraphrase-llm-feature",
    "P0101": "b5-paraphrase-linux",
    "P0116": "b3-paraphrase-management",
    "P0131": "b5-paraphrase-trap-incident",
    "P0185": "b4-paraphrase-research",
    "P0189": "b1-paraphrase-trap-distributed",
    "P0227": "b5-paraphrase-scripting",
    "P0230": "b2-paraphrase-trap-reporting",
}

PROFILES_FILE = "profiles.json"
BRIEFS_FILE = "briefs.json"
MANIFEST_FILE = "planted_manifest.json"


@dataclass(frozen=True, slots=True)
class GeneratedDataset:
    profiles: list[dict[str, Any]]
    briefs: list[dict[str, Any]]
    manifest: dict[str, Any]

    def files(self) -> dict[str, str]:
        """File name -> exact file content."""
        return {
            PROFILES_FILE: _to_json(self.profiles),
            BRIEFS_FILE: _to_json(self.briefs),
            MANIFEST_FILE: _to_json(self.manifest),
        }


def build_dataset(seed: int = DEFAULT_SEED, revision: int = REVISION) -> GeneratedDataset:
    """The dataset as of ``revision`` (earlier revisions are rebuilt for reproducibility checks)."""
    _check_unique_keys((*ALL_PLANTED, *paraphrase_evidence.PLANTED))
    background_count = TOTAL_PROFILES - len(ALL_PLANTED)
    generator = BackgroundProfileGenerator(
        BackgroundVocabulary.from_yaml_file(), random.Random(seed), AS_OF
    )
    background = generator.generate(background_count)

    entries: list[tuple[PlantedProfile | None, ProfileRecord]] = [
        *((planted, planted.record) for planted in ALL_PLANTED),
        *((None, record) for record in background),
    ]
    random.Random(seed + 1).shuffle(entries)
    if revision >= 2:
        entries = _apply_revision_2(entries)

    profiles: list[dict[str, Any]] = []
    manifest_entries: list[dict[str, Any]] = []
    for number, (planted, record) in enumerate(entries, start=1):
        profile_id = f"P{number:04d}"
        profiles.append({"id": profile_id, **copy.deepcopy(record)})
        if planted is not None:
            manifest_entries.append(_manifest_entry(profile_id, planted))

    return GeneratedDataset(
        profiles=profiles,
        briefs=[dict(brief) for brief in HIRING_BRIEFS],
        manifest=_manifest(seed, revision, len(profiles), manifest_entries),
    )


def _apply_revision_2(
    entries: list[tuple[PlantedProfile | None, ProfileRecord]],
) -> list[tuple[PlantedProfile | None, ProfileRecord]]:
    """Puts each revision-2 profile in its slot; the slot must hold a background profile."""
    by_key = {planted.key: planted for planted in paraphrase_evidence.PLANTED}
    if set(REVISION_2_SLOTS.values()) != set(by_key):
        raise ValueError("REVISION_2_SLOTS must name every revision-2 profile exactly once")
    result = list(entries)
    for profile_id, key in REVISION_2_SLOTS.items():
        position = int(profile_id[1:]) - 1
        if result[position][0] is not None:
            raise ValueError(f"{profile_id} is planted in revision 1; it can't be replaced")
        planted = by_key[key]
        result[position] = (planted, planted.record)
    return result


def write_dataset(dataset: GeneratedDataset, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, content in dataset.files().items():
        (output_dir / name).write_text(content, encoding="utf-8")


def _manifest_entry(profile_id: str, planted: PlantedProfile) -> dict[str, Any]:
    return {
        "profile_id": profile_id,
        "key": planted.key,
        "brief_id": planted.brief_id,
        "role": planted.role.value,
        "designed_outcome": planted.designed_outcome,
        "messy_cases": [case.value for case in planted.messy_cases],
    }


def _manifest(
    seed: int, revision: int, profile_count: int, entries: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "purpose": (
            "Generation record for analysis only. The agent and the labelling pass never read "
            "this file."
        ),
        "generator": "tools/dataset_generation/build_dataset.py",
        "seed": seed,
        "revision": revision,
        "revision_2_slots": REVISION_2_SLOTS if revision >= 2 else {},
        "as_of": str(AS_OF),
        "profile_count": profile_count,
        "planted_count": len(entries),
        "background_count": profile_count - len(entries),
        "planted_by_role": dict(sorted(Counter(e["role"] for e in entries).items())),
        "planted": sorted(entries, key=lambda e: e["key"]),
    }


def _check_unique_keys(planted: tuple[PlantedProfile, ...]) -> None:
    duplicates = [key for key, n in Counter(p.key for p in planted).items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate planted keys: {duplicates}")


def _to_json(value: object) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)

    dataset = build_dataset(args.seed)
    write_dataset(dataset, args.output_dir)
    manifest = dataset.manifest
    print(
        f"Wrote {manifest['profile_count']} profiles ({manifest['planted_count']} planted, "
        f"{manifest['background_count']} background) and {len(dataset.briefs)} briefs "
        f"to {args.output_dir}/"
    )


if __name__ == "__main__":
    main()
