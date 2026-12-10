"""Ordering candidates, and "not found" cases, by how strongly their work text shows the
must-haves in meaning.

The rules (``hiresense.evidence_scoring``) decide each verdict, which puts each candidate on
the shortlist, the provisional list or the excluded list. This module then does two things
the rules can't, because they only see words:

- **rerank** each list: candidates whose job sentences best match the must-haves come first;
- **score a "not found" must-have**: how likely the skill is there in other words. The LLM
  check (a later phase) takes those cases most promising first, within the run's budget.

Strength of a candidate on one must-have = the best relevance among their job descriptions,
job titles and summary, as judged by the cross-encoder against the must-have's
``meaning`` (its one-line definition, else its text). Skills-list entries are never scored:
a list proves nothing, which is the rubric's rule too. Injected sentences are dropped first.

Without a relevance model (first run offline), every strength is ``None`` and candidates
keep the order they came in, which is the retrieval order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from hiresense.models import Requirement, RequirementCategory
from hiresense.profile_normalization import NormalizedProfile
from hiresense.ranking.relevance_model import RelevanceModel
from hiresense.retrieval import UnitSource, evidence_units
from hiresense.safety import InjectionDetector

SCORED_SOURCES = frozenset({UnitSource.JOB_DESCRIPTION, UnitSource.JOB_TITLE, UnitSource.SUMMARY})
# Facts checked by rules; meaning adds nothing to "is the city Chennai?".
_FACT_CATEGORIES = frozenset({RequirementCategory.LOCATION, RequirementCategory.YEARS})


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    candidate: NormalizedProfile
    strength: float | None  # mean evidence strength over the judged must-haves; None: no model


class EvidenceReranker:
    def __init__(self, model: RelevanceModel | None, injection_detector: InjectionDetector) -> None:
        self._model = model
        self._injection = injection_detector

    @property
    def is_available(self) -> bool:
        return self._model is not None

    def requirement_strength(
        self, requirement: Requirement, candidate: NormalizedProfile
    ) -> float | None:
        """How strongly the candidate's work text shows this requirement, in [0, 1]."""
        return self._strength(requirement, self._work_sentences(candidate))

    def candidate_strength(
        self, requirements: Sequence[Requirement], candidate: NormalizedProfile
    ) -> float | None:
        """Mean strength over the requirements that need judgement (not location or years)."""
        judged = [r for r in requirements if r.category not in _FACT_CATEGORIES]
        if self._model is None or not judged:
            return None
        sentences = self._work_sentences(candidate)
        strengths = [self._strength(r, sentences) or 0.0 for r in judged]
        return sum(strengths) / len(strengths)

    def rerank(
        self, candidates: Sequence[NormalizedProfile], requirements: Sequence[Requirement]
    ) -> list[RankedCandidate]:
        """Strongest evidence first. Ties, and everything when no model is available, keep
        the order given (the retrieval order)."""
        ranked = [RankedCandidate(c, self.candidate_strength(requirements, c)) for c in candidates]
        if self._model is None:
            return ranked
        return sorted(ranked, key=lambda r: -(r.strength or 0.0))  # sorted() is stable

    def _strength(self, requirement: Requirement, sentences: Sequence[str]) -> float | None:
        if self._model is None:
            return None
        if not sentences:
            return 0.0
        # With a definition, it covers every alternative; without, each one is asked.
        queries = (
            (requirement.meaning,)
            if requirement.definition or not requirement.any_of
            else requirement.any_of
        )
        return max(max(self._model.score(query, sentences)) for query in queries)

    def _work_sentences(self, candidate: NormalizedProfile) -> list[str]:
        return [
            unit.text
            for unit in evidence_units(candidate.profile)
            if unit.source in SCORED_SOURCES and not self._injection.is_injection(unit.text)
        ]
