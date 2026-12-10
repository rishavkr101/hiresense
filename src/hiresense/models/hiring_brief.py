"""Hiring briefs, mirroring one entry of ``briefs.json``."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class HiringBrief(BaseModel):
    """A job opening in free text.

    ``brief_type`` (``"type"`` in the JSON) labels our own five briefs for documentation.
    The agent must never read it: unseen briefs only carry ``id`` and ``text``.
    """

    model_config = ConfigDict(frozen=True, extra="ignore", populate_by_name=True)

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    brief_type: str | None = Field(default=None, alias="type")
