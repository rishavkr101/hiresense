"""Deciding whether a candidate meets each must-have, with an exact quote as evidence.

Rules, not an LLM and not trained weights: rule checks for location and years, and the
rubric as code for skills and experience (find what the profile says, then decide).
``KeywordBaseline`` is the naive reference it is measured against. Meaning that isn't in
the words is handled after this step, by the cross-encoder in ``hiresense.ranking``.
"""

from hiresense.evidence_scoring.evidence_decision import Decision, decide
from hiresense.evidence_scoring.evidence_lexicon import EvidenceLexicon
from hiresense.evidence_scoring.evidence_matching import (
    EvidenceFindings,
    EvidenceMatcher,
    SentenceMatch,
)
from hiresense.evidence_scoring.evidence_scorer import EvidenceScorer, assess_from_findings
from hiresense.evidence_scoring.keyword_baseline import KeywordBaseline
from hiresense.evidence_scoring.rule_checks import LocationCheck, YearsCheck

__all__ = [
    "Decision",
    "EvidenceFindings",
    "EvidenceLexicon",
    "EvidenceMatcher",
    "EvidenceScorer",
    "KeywordBaseline",
    "LocationCheck",
    "SentenceMatch",
    "YearsCheck",
    "assess_from_findings",
    "decide",
]
