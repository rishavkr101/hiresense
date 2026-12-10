"""Labels profiles added to the dataset after the first labelling pass (dataset revision 2).

    uv run python -m tools.labelling.label_additions prepare --packet-dir DIR
    (a fresh, blind labeller writes DIR/labels_<brief>.jsonl, following DIR/RUBRIC.md)
    uv run python -m tools.labelling.label_additions finalize --packet-dir DIR

``prepare`` writes the same kind of packet as the first pass (rubric, brief, must-haves,
profiles), holding only the added profiles, and records them in ``labelling_batch.json``.

``finalize`` checks the new labels with the same mechanical checks, gives them a split and
appends them to ``labels.jsonl``. **Existing labels and their splits are never changed:** the
holdout stays exactly as it was. The new labels are split on their own, one third of each
grade to the holdout, so the holdout also tests the new cases.

Re-running the first pass's selection instead would pick different lookalikes (the dataset
changed) and re-split everything, which would leak tuned-on labels into the holdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hiresense.data_loading import read_json_array
from hiresense.evaluation import (
    ReferenceLabelChecker,
    ReferenceRequirements,
    read_reference_labels,
    write_reference_labels,
)
from tools.dataset_generation.build_dataset import REVISION_2_SLOTS
from tools.labelling.finalize_labels import assign_splits, read_labeller_files
from tools.labelling.select_profiles import (
    BATCH_FILE,
    BriefSelection,
    LabellingPacketWriter,
    SelectionReason,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
LABELS_DIR = PROJECT_ROOT / "labels"
LABELS_FILE = LABELS_DIR / "labels.jsonl"
REQUIREMENTS_FILE = LABELS_DIR / "reference_requirements.yaml"
DEFAULT_SEED = 2026


def added_selections(manifest: Mapping[str, Any]) -> list[BriefSelection]:
    """The revision-2 profiles, grouped by the brief each was written for."""
    by_brief: dict[str, dict[str, SelectionReason]] = {}
    for entry in manifest["planted"]:
        if entry["profile_id"] in REVISION_2_SLOTS and entry["brief_id"] is not None:
            by_brief.setdefault(entry["brief_id"], {})[entry["profile_id"]] = (
                SelectionReason.ADDED_LATER
            )
    return [BriefSelection(brief_id, chosen) for brief_id, chosen in sorted(by_brief.items())]


def prepare(packet_dir: Path) -> None:
    profiles = _records(read_json_array(DATA_DIR / "profiles.json"))
    briefs = _records(read_json_array(DATA_DIR / "briefs.json"))
    manifest = json.loads((DATA_DIR / "planted_manifest.json").read_text(encoding="utf-8"))
    requirements = ReferenceRequirements.from_yaml_file(REQUIREMENTS_FILE)

    selections = added_selections(manifest)
    LabellingPacketWriter(
        profiles, briefs, requirements, LABELS_DIR / "RUBRIC.md", DEFAULT_SEED
    ).write(selections, packet_dir)

    batch = json.loads(BATCH_FILE.read_text(encoding="utf-8"))
    for selection in selections:
        chosen = batch["briefs"].setdefault(selection.brief_id, {})
        for profile_id, reason in selection.reason_by_profile_id.items():
            chosen[profile_id] = reason.value
        batch["briefs"][selection.brief_id] = dict(sorted(chosen.items()))
    BATCH_FILE.write_text(json.dumps(batch, indent=2, ensure_ascii=False) + "\n", "utf-8")
    for selection in selections:
        print(f"{selection.brief_id}: {len(selection.profile_ids)} added profiles")
    print(f"Packets in {packet_dir}")


def finalize(packet_dir: Path) -> int:
    requirements = ReferenceRequirements.from_yaml_file(REQUIREMENTS_FILE)
    manifest = json.loads((DATA_DIR / "planted_manifest.json").read_text(encoding="utf-8"))
    brief_ids = [selection.brief_id for selection in added_selections(manifest)]
    new_labels = read_labeller_files(packet_dir, brief_ids)

    existing = read_reference_labels(LABELS_FILE)
    clashes = {label.key for label in existing} & {label.key for label in new_labels}
    if clashes:
        print(f"Already labelled, refusing to overwrite: {sorted(clashes)}", file=sys.stderr)
        return 1
    raw_profiles = [item for item in read_json_array(DATA_DIR / "profiles.json")]
    problems = ReferenceLabelChecker(_records(raw_profiles), requirements).check_all(new_labels)
    if problems:
        for problem in problems:
            print(f"PROBLEM {problem}", file=sys.stderr)
        print(f"{len(problems)} problems; labels.jsonl not changed.", file=sys.stderr)
        return 1

    split_new = assign_splits(new_labels, DEFAULT_SEED, by_brief=False)
    write_reference_labels(LABELS_FILE, sorted([*existing, *split_new], key=lambda x: x.key))
    holdout = sum(1 for label in split_new if label.split and label.split.value == "holdout")
    print(f"Added {len(split_new)} labels ({holdout} holdout); {len(existing)} unchanged.")
    return 0


def _records(items: Sequence[object]) -> list[Mapping[str, Any]]:
    return [item for item in items if isinstance(item, Mapping)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("step", choices=("prepare", "finalize"))
    parser.add_argument("--packet-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.step == "prepare":
        prepare(args.packet_dir)
        return 0
    return finalize(args.packet_dir)


if __name__ == "__main__":
    sys.exit(main())
