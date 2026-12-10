"""Core data models and their validation rules.

This package imports nothing else from ``hiresense``; every other package depends on it.
"""

from hiresense.models.brief_requirements import (
    ParsedBrief,
    Requirement,
    RequirementCategory,
    RequirementKind,
    RequirementSource,
)
from hiresense.models.candidate_profile import CandidateProfile, EmploymentRecord
from hiresense.models.hiring_brief import HiringBrief
from hiresense.models.requirement_assessment import (
    AssessmentFlag,
    EvidenceQuote,
    NotMetReason,
    RequirementAssessment,
    Verdict,
)
from hiresense.models.year_month import YearMonth

__all__ = [
    "AssessmentFlag",
    "CandidateProfile",
    "EmploymentRecord",
    "EvidenceQuote",
    "HiringBrief",
    "NotMetReason",
    "ParsedBrief",
    "Requirement",
    "RequirementAssessment",
    "RequirementCategory",
    "RequirementKind",
    "RequirementSource",
    "Verdict",
    "YearMonth",
]
