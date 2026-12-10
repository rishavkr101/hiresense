"""Loading ``briefs.json``.

Briefs are handled more strictly than profiles. Profiles are a large pool where losing one
bad field is better than losing the candidate. A brief is the job itself: if it is broken,
running it would produce a meaningless shortlist, so loading fails with a clear message.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from hiresense.data_loading.json_file import DatasetFormatError, read_json_array
from hiresense.models import HiringBrief


class BriefLoader:
    def load_file(self, path: Path) -> tuple[HiringBrief, ...]:
        briefs: list[HiringBrief] = []
        problems: list[str] = []

        for index, record in enumerate(read_json_array(path)):
            try:
                briefs.append(HiringBrief.model_validate(record))
            except ValidationError as error:
                fields = ", ".join(
                    str(detail["loc"][0]) for detail in error.errors() if detail["loc"]
                )
                problems.append(f"record {index}: invalid {fields or 'record'}")

        seen: set[str] = set()
        for brief in briefs:
            if brief.id in seen:
                problems.append(f"duplicate brief id {brief.id!r}")
            seen.add(brief.id)

        if problems:
            raise DatasetFormatError(f"{path}: " + "; ".join(problems))
        return tuple(briefs)
