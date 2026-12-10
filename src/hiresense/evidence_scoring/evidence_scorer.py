"""Assessing one must-have for one candidate: met, not met or unknown, with an exact quote.

- Location and years are facts: plain rule checks (``rule_checks``).
- Everything else (skills, experience, management, research): find what the profile says
  about it (``evidence_matching``), then apply the rubric's rules (``evidence_decision``).

An "any of" requirement ("Go or Java") is assessed per alternative and the best verdict
wins. The output is a ``RequirementAssessment`` with a verdict, a quote copied exactly from
the profile, flags, and the reason for any "not met". No LLM and no trained weights are
involved, so the result is cheap, fast, repeatable and explainable rule by rule.
"""

from __future__ import annotations

from collections.abc import Sequence

from hiresense.evidence_scoring.evidence_decision import decide
from hiresense.evidence_scoring.evidence_matching import EvidenceFindings, EvidenceMatcher
from hiresense.evidence_scoring.rule_checks import LocationCheck, YearsCheck
from hiresense.models import (
    EvidenceQuote,
    Requirement,
    RequirementAssessment,
    RequirementCategory,
    Verdict,
)
from hiresense.profile_normalization import NormalizedProfile

_VERDICT_PREFERENCE = {Verdict.MET: 0, Verdict.UNKNOWN: 1, Verdict.NOT_MET: 2}


class EvidenceScorer:
    def __init__(
        self, matcher: EvidenceMatcher, location_check: LocationCheck, years_check: YearsCheck
    ) -> None:
        self._matcher = matcher
        self._location = location_check
        self._years = years_check

    def assess(
        self, requirement: Requirement, candidate: NormalizedProfile
    ) -> RequirementAssessment:
        if requirement.category is RequirementCategory.LOCATION:
            return self._location.assess(requirement, candidate)
        if requirement.category is RequirementCategory.YEARS:
            return self._years.assess(requirement, candidate)
        alternatives = requirement.any_of or (requirement.text,)
        findings = [
            self._matcher.find(text, candidate, min_years=requirement.min_value)
            for text in alternatives
        ]
        return assess_from_findings(requirement, findings)

    def assess_all(
        self, requirements: Sequence[Requirement], candidate: NormalizedProfile
    ) -> tuple[RequirementAssessment, ...]:
        return tuple(self.assess(requirement, candidate) for requirement in requirements)


def assess_from_findings(
    requirement: Requirement, alternatives: Sequence[EvidenceFindings]
) -> RequirementAssessment:
    """The assessment for already-gathered findings, one per alternative of the requirement."""
    if not alternatives:
        raise ValueError("at least one alternative is required")
    assessments = [_assess_one(requirement, findings) for findings in alternatives]
    # When alternatives disagree, the best verdict wins: met, then unknown, then not met.
    return min(assessments, key=lambda a: _VERDICT_PREFERENCE[a.verdict])


def _assess_one(requirement: Requirement, findings: EvidenceFindings) -> RequirementAssessment:
    decision = decide(findings)
    quoted = decision.quoted
    return RequirementAssessment(
        profile_id=findings.profile_id,
        requirement_id=requirement.id,
        verdict=decision.verdict,
        not_met_reason=decision.not_met_reason,
        evidence=(
            EvidenceQuote(quote=quoted.unit.text, source_field=quoted.unit.source_field)
            if quoted is not None
            else None
        ),
        flags=decision.flags,
    )
