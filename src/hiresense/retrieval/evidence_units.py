"""Splits a profile into small pieces of text that can be searched and quoted.

An evidence unit is one sentence (or one short field) together with the path of the field
it came from, e.g. ``jobs[0].description``. Every unit's text is an exact substring of that
field, so a unit can be shown to a recruiter as a quote and checked against the profile.

Retrieval embeds units to find profiles by meaning; the evidence scorer (P4) judges each
must-have against the same units.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from hiresense.models import CandidateProfile

# A sentence ends at ".", "!", "?" or ";" followed by whitespace. Dots inside words
# ("node.js", "v2.1") are not followed by whitespace, so they don't split.
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")


class UnitSource(StrEnum):
    """Where a unit came from. The scorer weighs these differently: a job description is
    evidence of doing the work, a skills-list entry is only a claim."""

    TITLE = "title"
    CITY = "city"
    SUMMARY = "summary"
    SKILL = "skill"
    JOB_TITLE = "job_title"
    JOB_DESCRIPTION = "job_description"


@dataclass(frozen=True, slots=True)
class EvidenceUnit:
    profile_id: str
    source: UnitSource
    source_field: str  # path into the profile, e.g. "jobs[0].description"
    text: str  # exact substring of that field
    job_index: int | None = None  # set for units from a job


def evidence_units(profile: CandidateProfile) -> list[EvidenceUnit]:
    """All units of one profile, in profile order. Empty fields produce no units."""
    units: list[EvidenceUnit] = []

    def add(source: UnitSource, field: str, text: str | None, job: int | None = None) -> None:
        for piece in split_sentences(text or ""):
            units.append(EvidenceUnit(profile.id, source, field, piece, job))

    add(UnitSource.TITLE, "title", profile.title)
    add(UnitSource.CITY, "city", profile.city)
    add(UnitSource.SUMMARY, "summary", profile.summary)
    for index, skill in enumerate(profile.skills):
        add(UnitSource.SKILL, f"skills[{index}]", skill)
    for index, job in enumerate(profile.jobs):
        add(UnitSource.JOB_TITLE, f"jobs[{index}].title", job.title, index)
        add(UnitSource.JOB_DESCRIPTION, f"jobs[{index}].description", job.description, index)
    return units


def split_sentences(text: str) -> list[str]:
    """Non-empty sentences of ``text``, each an exact substring of it."""
    return [piece.strip() for piece in _SENTENCE_END.split(text) if piece.strip()]
