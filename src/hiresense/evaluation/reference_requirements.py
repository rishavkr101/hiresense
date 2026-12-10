"""The reference reading of each brief: which must-haves the answer key judges.

Loaded from ``labels/reference_requirements.yaml``. Each entry is validated as a
``Requirement``, the same model the agent produces when it parses a brief, so the agent's
parse can later be compared against this reference.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, RootModel, model_validator

from hiresense.models import Requirement


class ReferenceBrief(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    requirements: tuple[Requirement, ...]
    # Only for briefs too vague to label as written: the recruiter's scripted answers.
    clarification_answers: dict[str, str] = {}

    @model_validator(mode="after")
    def _ids_are_unique(self) -> ReferenceBrief:
        ids = [requirement.id for requirement in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate requirement ids: {ids}")
        return self

    @property
    def must_haves(self) -> tuple[Requirement, ...]:
        return tuple(requirement for requirement in self.requirements if requirement.is_must_have)


class _ReferenceFile(RootModel[dict[str, ReferenceBrief]]):
    pass


class ReferenceRequirements:
    """Brief id -> its reference requirements."""

    def __init__(self, briefs: Mapping[str, ReferenceBrief]) -> None:
        self._briefs = dict(briefs)

    @classmethod
    def from_yaml_file(cls, path: Path) -> ReferenceRequirements:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(_ReferenceFile.model_validate(raw).root)

    @property
    def brief_ids(self) -> tuple[str, ...]:
        return tuple(self._briefs)

    def brief(self, brief_id: str) -> ReferenceBrief:
        try:
            return self._briefs[brief_id]
        except KeyError:
            raise KeyError(f"no reference requirements for brief {brief_id!r}") from None

    def must_have_ids(self, brief_id: str) -> tuple[str, ...]:
        return tuple(requirement.id for requirement in self.brief(brief_id).must_haves)
