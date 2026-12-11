"""Finding what a profile says about one must-have, sentence by sentence.

Every sentence of the profile (an evidence unit, from retrieval) is checked against the
requirement: does it name the skill or a synonym, only an adjacent skill, or only in weak
wording? How strongly does it say the person did the work, in which job, how long ago? The
result, ``EvidenceFindings``, is what the rubric's rules (``evidence_decision``) decide on.

Matching is by words, through the skill vocabulary (synonyms, adjacent skills). Meaning
without the words ("carried the pager" for incident handling) is not judged here: the
cross-encoder in ``hiresense.ranking`` scores it, and the LLM check confirms it.

Sentences that try to instruct the system (prompt injection) are dropped first: they are
never evidence, whatever skills they mention.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from hiresense.evidence_scoring.evidence_lexicon import EvidenceLexicon
from hiresense.models import CandidateProfile, YearMonth
from hiresense.profile_normalization import NormalizedProfile
from hiresense.retrieval import EvidenceUnit, SearchTokenizer, UnitSource, evidence_units
from hiresense.retrieval.skill_vocabulary import (
    RequirementTerms,
    SkillVocabulary,
    contains_any,
    phrase_spans,
    word_stem,
)
from hiresense.safety import InjectionDetector

WORK_SOURCES = frozenset({UnitSource.JOB_DESCRIPTION, UnitSource.JOB_TITLE})
EVIDENCE_SOURCES = WORK_SOURCES | {UnitSource.SUMMARY}
CLAIM_SOURCES = frozenset({UnitSource.SKILL, UnitSource.TITLE, UnitSource.SUMMARY})

# Evidence whose most recent job ended more than this long ago is stale (rubric rule 5).
STALE_AFTER_MONTHS = 60
_CACHED_PROFILES = 512

# "a team of 5 or more people" / "5+ engineers" in a requirement.
_REQUIRED_TEAM_SIZE = re.compile(
    r"team of (\d+)|(\d+)\s*(?:\+|or more)\s*(?:people|engineers|reports|members)", re.IGNORECASE
)
# "team of 6", "a 7-member team", "manage 8 engineers" in a profile sentence.
_STATED_TEAM_SIZE = re.compile(
    r"team of (\d+)"
    r"|(\d+)[- ]member"
    r"|\b(?:manag\w*|lead\w*|led|head\w*)\s+(?:a\s+)?(?:team\s+of\s+)?(\d+)\s+"
    r"(?:engineers|people|developers|direct reports|reports|members|staff)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class SentenceMatch:
    """One profile sentence, as seen against one requirement."""

    unit: EvidenceUnit
    mentions: bool  # names the skill or a synonym, not negated
    adjacent: bool  # names only a related skill
    unverified: bool  # names evidence the rubric can't accept as proof (an arXiv preprint)
    weak: bool  # weak wording ("exposure to")
    action: float  # strength of the action word: built 1.0, used 0.6, none 0.0
    team_size: int | None
    job_months: int | None  # length of the sentence's job; None outside jobs or undated
    months_since_end: int | None  # 0 for a current job; None outside jobs or undated

    @property
    def in_work_text(self) -> bool:
        return self.unit.source in WORK_SOURCES

    @property
    def is_evidence(self) -> bool:
        """Shows the person did it: named in a job or the summary, in non-weak words."""
        return self.mentions and not self.weak and self.unit.source in EVIDENCE_SOURCES

    @property
    def is_claim(self) -> bool:
        """Names the skill somewhere that only claims it: skills list, headline, summary."""
        return self.mentions and self.unit.source in CLAIM_SOURCES


@dataclass(frozen=True, slots=True)
class EvidenceFindings:
    """Everything the profile says about one requirement, for the rules to decide on."""

    profile_id: str
    matches: tuple[SentenceMatch, ...]
    has_work_text: bool  # the profile describes at least one job
    injected_mention: bool  # an injected sentence named the skill (and was ignored)
    required_team_size: int | None
    required_months: int | None  # "2+ years managing..." -> 24
    evidence_months: int  # months in jobs whose text shows the skill, each job counted once
    evidence_dates_complete: bool  # every such job has valid dates, so the months are exact
    stale: bool
    described_months: int = 0  # months in all dated jobs that have a description

    def evidence(self) -> list[SentenceMatch]:
        """Evidence sentences, best first: job text, then the stronger action word."""
        return sorted(
            (m for m in self.matches if m.is_evidence),
            key=lambda m: (not m.in_work_text, -m.action),
        )

    def first(self, condition: Callable[[SentenceMatch], bool]) -> SentenceMatch | None:
        return next((m for m in self.matches if condition(m)), None)


def _all_word_spans(
    tokens: Sequence[str], words: Sequence[str], job_words: set[str] | frozenset[str]
) -> list[tuple[int, int]]:
    """Where the requirement's words sit in the sentence, in any form, provided the
    sentence and the rest of its job's description together contain all of them; none
    otherwise. The sentence must hold at least one, so the quote shows part of the work."""
    wanted = {word_stem(word) for word in words}
    spans = [(i, i + 1) for i, token in enumerate(tokens) if word_stem(token) in wanted]
    found = {word_stem(tokens[start]) for start, _ in spans} | (job_words & wanted)
    return spans if spans and found == wanted else []


class EvidenceMatcher:
    def __init__(
        self,
        tokenizer: SearchTokenizer,
        vocabulary: SkillVocabulary,
        lexicon: EvidenceLexicon,
        injection_detector: InjectionDetector,
        as_of: YearMonth,
    ) -> None:
        self._tokenizer = tokenizer
        self._vocabulary = vocabulary
        self._lexicon = lexicon
        self._injection = injection_detector
        self._as_of = as_of
        # A profile is usually checked against several must-haves: split and tokenize once.
        self._profile_cache: OrderedDict[str, _PreparedProfile] = OrderedDict()

    def find(
        self, requirement_text: str, candidate: NormalizedProfile, min_years: float | None = None
    ) -> EvidenceFindings:
        terms = self._vocabulary.terms_for(requirement_text)
        required_team_size = _required_team_size(requirement_text)
        prepared = self._prepare(candidate)

        # The words of each job's description, in common form: a described piece of work
        # ("has hired engineers") may spread over two sentences of the same job.
        job_words: dict[int, set[str]] = {}
        for unit, tokens in zip(prepared.units, prepared.tokens, strict=True):
            if unit.job_index is not None and unit.source is UnitSource.JOB_DESCRIPTION:
                job_words.setdefault(unit.job_index, set()).update(map(word_stem, tokens))

        matches: list[SentenceMatch] = []
        injected_mention = False
        for unit, tokens, injected in zip(
            prepared.units, prepared.tokens, prepared.injected, strict=True
        ):
            if injected:
                injected_mention = injected_mention or contains_any(tokens, terms.matching)
                continue
            context = job_words.get(unit.job_index, set()) if unit.job_index is not None else set()
            matches.append(self._match(unit, tokens, terms, candidate, required_team_size, context))

        work_evidence = [m for m in matches if m.is_evidence and m.in_work_text]
        # Each job counts once, however many of its sentences show the skill.
        months_by_job = {m.unit.job_index: m.job_months for m in work_evidence}
        ended_ago = [m.months_since_end for m in work_evidence if m.months_since_end is not None]
        most_recent = min(ended_ago) if ended_ago else None
        return EvidenceFindings(
            profile_id=candidate.id,
            matches=tuple(matches),
            has_work_text=any(m.unit.source is UnitSource.JOB_DESCRIPTION for m in matches),
            injected_mention=injected_mention,
            required_team_size=required_team_size,
            required_months=None if min_years is None else math.ceil(min_years * 12),
            evidence_months=sum(months or 0 for months in months_by_job.values()),
            evidence_dates_complete=all(months is not None for months in months_by_job.values()),
            described_months=sum(
                months or 0
                for months in {
                    m.unit.job_index: m.job_months
                    for m in matches
                    if m.unit.source is UnitSource.JOB_DESCRIPTION
                }.values()
            ),
            stale=most_recent is not None and most_recent > STALE_AFTER_MONTHS,
        )

    def _match(
        self,
        unit: EvidenceUnit,
        tokens: Sequence[str],
        terms: RequirementTerms,
        candidate: NormalizedProfile,
        required_team_size: int | None,
        job_words: set[str] | frozenset[str] = frozenset(),
    ) -> SentenceMatch:
        if terms.word_alternatives:
            spans = [
                span
                for words in terms.word_alternatives
                for span in _all_word_spans(tokens, words, job_words)
            ]
        else:
            spans = [span for phrase in terms.matching for span in phrase_spans(tokens, phrase)]
        mentions = any(not self._lexicon.is_negated(tokens, start) for start, _ in spans)
        # Weak only when the weak words qualify the mention ("familiar with Rust"), not when
        # they sit elsewhere in the sentence ("the learning app ... in Kotlin").
        weak = bool(spans) and all(self._lexicon.is_weak_before(tokens, s) for s, _ in spans)
        team_size = _stated_team_size(unit.text) if required_team_size is not None else None
        if team_size is not None and unit.source in WORK_SOURCES:
            mentions = True  # "Manage 8 engineers" is people management without the word
        job_months: int | None = None
        months_since_end: int | None = None
        if unit.job_index is not None:
            period = candidate.timeline.periods[unit.job_index]
            job_months = period.months
            if period.end.month is not None and period.interval is not None:
                months_since_end = max(0, period.end.month.months_until(self._as_of))
        return SentenceMatch(
            unit=unit,
            mentions=mentions,
            adjacent=contains_any(tokens, terms.adjacent),
            unverified=contains_any(tokens, terms.unverified),
            weak=weak,
            action=self._lexicon.action_strength(tokens),
            team_size=team_size,
            job_months=job_months,
            months_since_end=months_since_end,
        )

    def _prepare(self, candidate: NormalizedProfile) -> _PreparedProfile:
        cached = self._profile_cache.get(candidate.id)
        if cached is not None and cached.profile is candidate.profile:
            self._profile_cache.move_to_end(candidate.id)
            return cached
        units = [u for u in evidence_units(candidate.profile) if u.source is not UnitSource.CITY]
        prepared = _PreparedProfile(
            profile=candidate.profile,
            units=units,
            tokens=[self._tokenizer.tokenize(u.text) for u in units],
            injected=[self._injection.is_injection(u.text) for u in units],
        )
        self._profile_cache[candidate.id] = prepared
        if len(self._profile_cache) > _CACHED_PROFILES:
            self._profile_cache.popitem(last=False)
        return prepared


@dataclass(frozen=True, slots=True)
class _PreparedProfile:
    profile: CandidateProfile  # what these were computed from, to detect a stale cache entry
    units: list[EvidenceUnit]
    tokens: list[list[str]]
    injected: list[bool]


def _required_team_size(requirement_text: str) -> int | None:
    match = _REQUIRED_TEAM_SIZE.search(requirement_text)
    return _first_number(match)


def _stated_team_size(text: str) -> int | None:
    sizes = [n for match in _STATED_TEAM_SIZE.finditer(text) if (n := _first_number(match))]
    return max(sizes) if sizes else None


def _first_number(match: re.Match[str] | None) -> int | None:
    if match is None:
        return None
    return next((int(group) for group in match.groups() if group), None)
