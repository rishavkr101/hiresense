"""The shortlist a recruiter approves and the agent saves.

The approval covers this exact content: its fingerprint is stored with the approval, and a
save whose content differs is refused, so nothing can be swapped in after approval.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_SHORTLIST_MEMBERS: Final = 5


class ShortlistMember(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    profile_id: str = Field(min_length=1)
    rationale: str = ""  # why this candidate is here, for the recruiter


class ShortlistSubmission(BaseModel):
    """Candidates who met every must-have, best first, and those still to be checked."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    members: tuple[ShortlistMember, ...] = Field(default=(), max_length=MAX_SHORTLIST_MEMBERS)
    provisional: tuple[ShortlistMember, ...] = ()  # nothing failed, something unconfirmed

    @model_validator(mode="after")
    def _each_candidate_once(self) -> Self:
        ids = [member.profile_id for member in (*self.members, *self.provisional)]
        repeated = sorted({pid for pid in ids if ids.count(pid) > 1})
        if repeated:
            raise ValueError(f"a candidate may appear only once; repeated: {repeated}")
        return self

    @property
    def profile_ids(self) -> tuple[str, ...]:
        return tuple(member.profile_id for member in (*self.members, *self.provisional))

    def fingerprint(self) -> str:
        """The same content always gives the same fingerprint; any change gives another."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SavedShortlist(BaseModel):
    model_config = ConfigDict(frozen=True)

    shortlist_id: str
    run_id: str
    approval_id: str
    saved_at: datetime
    submission: ShortlistSubmission
