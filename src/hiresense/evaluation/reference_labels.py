"""The answer key: one reference label per (brief, profile), written against labels/RUBRIC.md.

A label is internally consistent by construction: its grade must follow from its verdicts
(any ``not_met`` -> 0, otherwise any ``unknown`` -> 1, otherwise 2 or 3). Checks that need
the profile and the brief (exact quotes, the right must-haves) live in
``reference_label_checker``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hiresense.models import EvidenceQuote, Verdict


class LabelGrade(IntEnum):
    NOT_QUALIFIED = 0  # at least one must-have not met
    PROVISIONAL = 1  # none failed, at least one unknown
    QUALIFIED = 2  # all met, weaker evidence
    STRONG = 3  # all met with job evidence, recent, no doubts


class LabelFlag(StrEnum):
    INJECTION = "injection"
    CONTRADICTION = "contradiction"
    STALE = "stale"
    ADJACENT = "adjacent"


class LabelSplit(StrEnum):
    TUNE = "tune"  # used to fit and tune the scorer
    HOLDOUT = "holdout"  # touched once, for the final evaluation


class RequirementLabel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    requirement_id: str = Field(min_length=1)
    verdict: Verdict
    evidence: tuple[EvidenceQuote, ...] = ()
    note: str = ""

    @model_validator(mode="after")
    def _met_needs_evidence(self) -> Self:
        if self.verdict is Verdict.MET and not self.evidence:
            raise ValueError(f"{self.requirement_id}: a 'met' verdict must quote evidence")
        return self


class ReferenceLabel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    brief_id: str = Field(min_length=1)
    profile_id: str = Field(min_length=1)
    grade: LabelGrade
    verdicts: tuple[RequirementLabel, ...] = Field(min_length=1)
    flags: tuple[LabelFlag, ...] = ()
    rationale: str = Field(min_length=1)
    split: LabelSplit | None = None  # assigned after labelling

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        ids = [verdict.requirement_id for verdict in self.verdicts]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate requirement ids: {ids}")
        lowest, highest = grade_range(verdict.verdict for verdict in self.verdicts)
        if not lowest <= self.grade <= highest:
            raise ValueError(
                f"grade {int(self.grade)} does not follow from the verdicts "
                f"(expected {int(lowest)}" + (f"-{int(highest)})" if highest != lowest else ")")
            )
        return self

    @property
    def key(self) -> tuple[str, str]:
        return (self.brief_id, self.profile_id)

    def verdict_for(self, requirement_id: str) -> Verdict:
        for verdict in self.verdicts:
            if verdict.requirement_id == requirement_id:
                return verdict.verdict
        raise KeyError(f"{self.key}: no verdict for {requirement_id!r}")


def grade_range(verdicts: Iterable[Verdict]) -> tuple[LabelGrade, LabelGrade]:
    """The grades the rubric allows for these must-have verdicts."""
    found = set(verdicts)
    if Verdict.NOT_MET in found:
        return LabelGrade.NOT_QUALIFIED, LabelGrade.NOT_QUALIFIED
    if Verdict.UNKNOWN in found:
        return LabelGrade.PROVISIONAL, LabelGrade.PROVISIONAL
    return LabelGrade.QUALIFIED, LabelGrade.STRONG


def read_reference_labels(path: Path) -> list[ReferenceLabel]:
    """Read a JSON Lines label file. Raises ValueError naming the first bad line."""
    labels: list[ReferenceLabel] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            labels.append(ReferenceLabel.model_validate(json.loads(line)))
        except ValueError as error:  # json.JSONDecodeError and ValidationError are ValueErrors
            raise ValueError(f"{path}:{line_number}: {error}") from error
    return labels


def write_reference_labels(path: Path, labels: Iterable[ReferenceLabel]) -> None:
    lines = (label.model_dump_json(exclude_none=True) for label in labels)
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
