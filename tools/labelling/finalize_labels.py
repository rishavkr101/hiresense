"""Merges the labeller's per-brief files, checks every label, assigns tune/holdout splits.

    uv run python -m tools.labelling.finalize_labels --packet-dir DIR

Reads ``DIR/labels_<brief>.jsonl``, checks each label against the raw profiles and the
reference requirements (exact quotes, one verdict per must-have, grade follows verdicts),
and only if everything passes writes ``labels/labels.jsonl``.

Split: one third of each (brief, grade) group goes to the holdout, chosen with a fixed seed.
Stratifying by grade keeps strong, provisional and failing examples in both sets.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from hiresense.data_loading import read_json_array
from hiresense.evaluation import (
    LabelSplit,
    ReferenceLabel,
    ReferenceLabelChecker,
    ReferenceRequirements,
    read_reference_labels,
    write_reference_labels,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LABELS_FILE = PROJECT_ROOT / "labels" / "labels.jsonl"
REQUIREMENTS_FILE = PROJECT_ROOT / "labels" / "reference_requirements.yaml"
PROFILES_FILE = PROJECT_ROOT / "data" / "profiles.json"
DEFAULT_SEED = 2026
HOLDOUT_FRACTION = 1 / 3


def assign_splits(
    labels: Iterable[ReferenceLabel], seed: int = DEFAULT_SEED, *, by_brief: bool = True
) -> list[ReferenceLabel]:
    """Returns the labels with ``split`` set, sorted by (brief, profile).

    Groups are (brief, grade); with ``by_brief=False`` just grade, for small batches where a
    per-brief group would hold one or two labels and the rounding would hold out none.
    """
    groups: dict[tuple[str, int], list[ReferenceLabel]] = defaultdict(list)
    for label in labels:
        groups[(label.brief_id if by_brief else "all", int(label.grade))].append(label)

    result: list[ReferenceLabel] = []
    for (group_name, grade), members in sorted(groups.items()):
        ordered = sorted(members, key=lambda label: label.key)
        random.Random(f"{seed}-{group_name}-{grade}").shuffle(ordered)
        holdout_count = round(len(ordered) * HOLDOUT_FRACTION)
        for position, label in enumerate(ordered):
            split = LabelSplit.HOLDOUT if position < holdout_count else LabelSplit.TUNE
            result.append(label.model_copy(update={"split": split}))
    return sorted(result, key=lambda label: label.key)


def read_labeller_files(packet_dir: Path, brief_ids: Sequence[str]) -> list[ReferenceLabel]:
    labels: list[ReferenceLabel] = []
    for brief_id in brief_ids:
        labels.extend(read_reference_labels(packet_dir / f"labels_{brief_id}.jsonl"))
    return labels


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--packet-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    requirements = ReferenceRequirements.from_yaml_file(REQUIREMENTS_FILE)
    labels = read_labeller_files(args.packet_dir, requirements.brief_ids)
    raw_profiles = [item for item in read_json_array(PROFILES_FILE) if isinstance(item, Mapping)]
    problems = ReferenceLabelChecker(raw_profiles, requirements).check_all(labels)
    if problems:
        for problem in problems:
            print(f"PROBLEM {problem}", file=sys.stderr)
        print(f"{len(problems)} problems; labels.jsonl not written.", file=sys.stderr)
        return 1

    final = assign_splits(labels, args.seed)
    write_reference_labels(LABELS_FILE, final)
    holdout = sum(1 for label in final if label.split is LabelSplit.HOLDOUT)
    print(
        f"Wrote {len(final)} labels ({holdout} holdout) to {LABELS_FILE.relative_to(PROJECT_ROOT)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
