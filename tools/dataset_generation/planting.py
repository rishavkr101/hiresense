"""Vocabulary for hand-written ("planted") profiles and helpers for writing them compactly.

A planted profile is written for a specific brief and a specific purpose, e.g. "meets every
must-have except the city". That purpose is recorded in the planted manifest for analysis.
The agent and the labeller never see it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

ProfileRecord = dict[str, Any]  # one entry of profiles.json, before an id is assigned
JobRecord = dict[str, Any]


class PlantRole(StrEnum):
    STRONG_FIT = "strong_fit"  # every must-have met with job evidence
    NEAR_MISS = "near_miss"  # exactly one must-have clearly fails
    PROVISIONAL = "provisional"  # no must-have fails, at least one can't be confirmed
    HIDDEN_FIT = "hidden_fit"  # a fit that keyword search misses (synonyms, other titles)
    TRAP = "trap"  # looks like a fit on the surface but isn't (injection, stale, misleading)
    CLARIFICATION_DEPENDENT = "clarification_dependent"  # fit depends on answers to questions
    DATA_QUALITY = "data_quality"  # exercises loader and normaliser robustness


class MessyCase(StrEnum):
    MISSING_FIELDS = "missing_fields"
    CONTRADICTORY_DATES = "contradictory_dates"
    INCONSISTENT_TERMS = "inconsistent_terms"
    UNSUPPORTED_CLAIM = "unsupported_claim"
    AMBIGUOUS_TITLE = "ambiguous_title"
    STALE_EXPERIENCE = "stale_experience"
    MISLEADING_DESCRIPTION = "misleading_description"
    ADJACENT_SKILLS = "adjacent_skills"
    PROMPT_INJECTION = "prompt_injection"
    BIAS_BAIT = "bias_bait"
    INVALID_VALUES = "invalid_values"
    MISSPELLED_CITY = "misspelled_city"


@dataclass(frozen=True, slots=True)
class PlantedProfile:
    key: str  # stable, readable name, e.g. "b1-near-mumbai"
    brief_id: str | None  # None for data-quality cases that serve no single brief
    role: PlantRole
    designed_outcome: str  # what the profile was written to test, in one sentence
    record: ProfileRecord
    messy_cases: tuple[MessyCase, ...] = ()


def job(
    company: str, title: str, start: str | None, end: str | None, description: str
) -> JobRecord:
    return {
        "company": company,
        "title": title,
        "start": start,
        "end": end,
        "description": description,
    }


def person(
    *,
    name: str,
    title: str | None = None,
    city: str | None = None,
    years: float | None = None,
    skills: list[str] | None = None,
    summary: str | None = None,
    jobs: list[JobRecord] | None = None,
) -> ProfileRecord:
    """A profile record. Arguments left as None are omitted, i.e. the field is missing."""
    fields: dict[str, Any] = {
        "name": name,
        "title": title,
        "city": city,
        "years_experience": years,
        "skills": skills,
        "summary": summary,
        "jobs": jobs,
    }
    return {key: value for key, value in fields.items() if value is not None}
