"""Candidate profiles, mirroring one entry of ``profiles.json``.

Design rules:
- Only ``id`` is mandatory. Every other field is optional because unseen data may omit it.
- Fields keep the *raw source text*. Evidence quotes must be exact substrings of these
  fields, so this model never rewrites text. Normalised views (canonical city, parsed
  dates, contradiction flags) are derived elsewhere and never replace the source.
- ``extra="ignore"``: fields we don't know about are dropped. This doubles as a fairness
  allowlist, since unknown fields (e.g. a college or date of birth) never reach ranking.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EmploymentRecord(BaseModel):
    """One job in a candidate's history (an entry of ``jobs[]`` in the source JSON)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    company: str | None = None
    title: str | None = None
    start: str | None = Field(default=None, description="YYYY-MM as written in the source")
    end: str | None = Field(default=None, description="YYYY-MM, or null for the current job")
    description: str | None = None


class CandidateProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(min_length=1)
    name: str | None = None
    title: str | None = None
    city: str | None = None
    years_experience: float | None = Field(default=None, ge=0)
    skills: tuple[str, ...] = ()
    summary: str | None = None
    jobs: tuple[EmploymentRecord, ...] = ()

    @field_validator("skills", "jobs", mode="before")
    @classmethod
    def _null_means_empty(cls, value: object) -> object:
        # "skills": null and a missing field mean the same thing.
        return () if value is None else value
