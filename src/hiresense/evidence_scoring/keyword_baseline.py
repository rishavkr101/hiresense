"""The baseline the evidence scorer must beat: "the word appears anywhere, so it's met".

For a skill-type must-have it takes the requirement's own content words ("Strong Kafka" ->
"kafka") and says **met** if any of them appears anywhere in the profile: skills list,
summary or a job, in any wording. Otherwise **not met**. No synonyms, no context, no
recency, never "unknown". Location and years use the same rule checks as the scorer, so the
comparison isolates the evidence judgement.

It is how a simple keyword filter in an applicant-tracking system behaves, which is why it
is the reference point.
"""

from __future__ import annotations

from hiresense.evidence_scoring.rule_checks import LocationCheck, YearsCheck
from hiresense.models import (
    EvidenceQuote,
    NotMetReason,
    Requirement,
    RequirementAssessment,
    RequirementCategory,
    Verdict,
)
from hiresense.profile_normalization import NormalizedProfile
from hiresense.retrieval import SearchTokenizer, UnitSource, evidence_units

# Words that say how much or how well, not what; a keyword filter would not search for them.
_NOT_KEYWORDS = frozenset(
    {
        "strong",
        "experience",
        "has",
        "have",
        "built",
        "based",
        "production",
        "least",
        "more",
        "year",
        "plus",
        "people",
        "solid",
        "proven",
        "hands-on",
        "or",
    }
)


class KeywordBaseline:
    def __init__(
        self, tokenizer: SearchTokenizer, location_check: LocationCheck, years_check: YearsCheck
    ) -> None:
        self._tokenizer = tokenizer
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
        keywords = {
            token
            for text in alternatives
            for token in self._tokenizer.tokenize(text)
            if token not in _NOT_KEYWORDS
        }
        for unit in evidence_units(candidate.profile):
            if unit.source is UnitSource.CITY:
                continue
            if keywords & set(self._tokenizer.tokenize(unit.text)):
                return RequirementAssessment(
                    profile_id=candidate.id,
                    requirement_id=requirement.id,
                    verdict=Verdict.MET,
                    evidence=EvidenceQuote(quote=unit.text, source_field=unit.source_field),
                )
        return RequirementAssessment(
            profile_id=candidate.id,
            requirement_id=requirement.id,
            verdict=Verdict.NOT_MET,
            not_met_reason=NotMetReason.NOT_FOUND,
        )
