"""Builds data/profiles.json, data/briefs.json and data/planted_manifest.json.

    uv run python -m tools.dataset_generation.build_dataset [--seed N] [--output-dir DIR]

Deterministic: the same seed always produces byte-identical files (a test checks this).
Planted and background profiles are shuffled together *before* ids are assigned, so an id
says nothing about whether, or why, a profile was planted.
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
from tools.dataset_generation.planted import ALL_PLANTED
from tools.dataset_generation.planting import PlantedProfile, ProfileRecord

DEFAULT_SEED = 2026
AS_OF = YearMonth(2026, 12)
TOTAL_PROFILES = 250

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


def build_dataset(seed: int = DEFAULT_SEED) -> GeneratedDataset:
    _check_unique_keys(ALL_PLANTED)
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
        manifest=_manifest(seed, len(profiles), manifest_entries),
    )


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


def _manifest(seed: int, profile_count: int, entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "purpose": (
            "Generation record for analysis only. The agent and the labelling pass never read "
            "this file."
        ),
        "generator": "tools/dataset_generation/build_dataset.py",
        "seed": seed,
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
