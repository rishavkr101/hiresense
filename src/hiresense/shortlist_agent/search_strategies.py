"""Turning the must-haves into one search, for each rung of the strategy ladder.

The code and tools stay the same from rung to rung; only what is searched for and how
changes:

- S0 strict: the must-haves as written, keyword search, with the city and years filters.
- S1 expand terms: the same, also matching true synonyms (Kafka: Apache Kafka, Confluent).
- S2 meaning: hybrid search on what each must-have means (its definition), plus related
  skills (C++ for Rust). Evidence of a related skill alone is still "not met", flagged
  "adjacent": these terms only help find people who are worth reading.

Every rung keeps the city and years filters. They screen out only people whose city or years
are known not to fit, read the same way the evidence scorer reads them; anyone unknown passes
and is checked by the scorer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

from hiresense.models import Requirement, RequirementCategory
from hiresense.profile_normalization import CityNormalizer
from hiresense.profile_tools import SearchFilters
from hiresense.retrieval import SearchMode, SkillVocabulary
from hiresense.shortlist_agent.agent_memory import SearchPlan, Strategy

_FILTERED_CATEGORIES = frozenset({RequirementCategory.LOCATION, RequirementCategory.YEARS})


class SearchStrategies:
    def __init__(self, cities: CityNormalizer, vocabulary: SkillVocabulary) -> None:
        self._cities = cities
        self._vocabulary = vocabulary

    def plan(self, strategy: Strategy, requirements: Sequence[Requirement]) -> SearchPlan:
        must_haves = [r for r in requirements if r.is_must_have]
        searched = [r for r in must_haves if r.category not in _FILTERED_CATEGORIES]
        filters = self._filters(must_haves)
        if strategy is Strategy.STRICT:
            return SearchPlan(
                strategy=strategy,
                query=_join(r.text for r in searched),
                mode=SearchMode.KEYWORD,
                filters=filters,
            )
        if strategy is Strategy.EXPANDED_TERMS:
            added = self._synonyms(searched)
            return SearchPlan(
                strategy=strategy,
                query=_join(r.text for r in searched),
                mode=SearchMode.KEYWORD,
                expand_terms=True,
                filters=filters,
                added_terms=added,
            )
        meanings = [r.meaning for r in searched]
        related = self._related_skills(searched)
        return SearchPlan(
            strategy=strategy,
            query=_join([*meanings, *related]),
            mode=SearchMode.HYBRID,
            expand_terms=True,
            filters=filters,
            added_terms=(*(r.meaning for r in searched if r.definition), *related),
        )

    def feedback_search(self, term: str, requirements: Sequence[Requirement]) -> SearchPlan:
        """One search the recruiter asked for ("look for more fintech people"): the term
        with what the must-haves mean, by meaning and keywords, with the usual filters.
        Everyone found is still assessed against every must-have."""
        must_haves = [r for r in requirements if r.is_must_have]
        searched = [r for r in must_haves if r.category not in _FILTERED_CATEGORIES]
        return SearchPlan(
            strategy=Strategy.FEEDBACK,
            query=_join([term, *(r.meaning for r in searched)]),
            mode=SearchMode.HYBRID,
            expand_terms=True,
            filters=self._filters(must_haves),
            added_terms=(term,),
        )

    def _filters(self, must_haves: Sequence[Requirement]) -> SearchFilters:
        cities: list[str] = []
        include_remote = False
        min_years: float | None = None
        max_years: float | None = None
        for requirement in must_haves:
            if requirement.category is RequirementCategory.LOCATION:
                cities.extend(self._cities.cities_mentioned(requirement.text))
                include_remote = include_remote or self._cities.means_whole_country(
                    requirement.text
                )
            elif requirement.category is RequirementCategory.YEARS:
                min_years, max_years = requirement.min_value, requirement.max_value
        if include_remote:
            # "Pune or remote India" or "Based in India" means anywhere in the country, which
            # is how the scorer reads it too: a city filter would hide people it would accept.
            cities = []
        return SearchFilters(
            cities=tuple(dict.fromkeys(cities)),
            include_remote=False,
            min_years=min_years,
            max_years=max_years,
        )

    def _synonyms(self, requirements: Sequence[Requirement]) -> tuple[str, ...]:
        """True synonyms of the skills named, spelled as in the vocabulary file."""
        groups = self._vocabulary.synonym_groups
        return self._spellings(requirements, lambda name: groups.get(name, ())[1:])

    def _related_skills(self, requirements: Sequence[Requirement]) -> tuple[str, ...]:
        """Related but different skills (C++ for Rust): only help find people to read."""
        groups = self._vocabulary.adjacent_groups
        return self._spellings(requirements, lambda name: groups.get(name, ()))

    def _spellings(
        self,
        requirements: Sequence[Requirement],
        terms_of: Callable[[str], Sequence[str]],
    ) -> tuple[str, ...]:
        terms = [
            term
            for requirement in requirements
            for text in requirement.any_of or (requirement.text,)
            for name in self._vocabulary.terms_for(text).skills
            for term in terms_of(name)
        ]
        return _without_repeats(terms, requirements)


def _join(parts: Iterable[str]) -> str:
    return "; ".join(text for text in (part.strip() for part in parts) if text)


def _without_repeats(terms: Sequence[str], requirements: Sequence[Requirement]) -> tuple[str, ...]:
    already = " ".join(r.text.lower() for r in requirements)
    return tuple(t for t in dict.fromkeys(terms) if t and t.lower() not in already)
