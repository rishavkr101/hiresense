"""Recruiter feedback on a draft: what it can change, and a rule-based reading of it.

Feedback is information for this run only. It changes the run's state (who is listed, how
the lists are ordered, what is searched for), never a model's weights; a new run starts
without it. Making it "learning" would be a separate, deliberate step: adding feedback to
the labels and re-checking the rules offline.

What feedback can do:

- drop a listed candidate from this run ("Reject P0042, Kafka too shallow");
- demote a listed candidate to the end of their list ("Move P0042 down");
- prefer something: raise an existing preference's weight, or add a new preference
  ("Prefer product companies"); preferences only order candidates, never exclude;
- search once more with a term ("Look for more fintech people");
- propose a must-have change, either way ("Make Kubernetes mandatory", "Research is
  optional"): only a proposal, which the recruiter approves or declines like any other.

The rule-based reader below handles plain phrasings like these; the LLM reader
(``feedback_task``) handles the rest and falls back to it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict

from hiresense.models import Requirement, RequirementKind

PREFERENCE_BOOST: Final = 1.0  # added to a preference's weight each time it is asked for
MAX_TERM_LENGTH: Final = 80


class FeedbackEffectKind(StrEnum):
    DROP = "drop"
    DEMOTE = "demote"
    PREFER = "prefer"
    SEARCH_MORE = "search_more"
    PROPOSE_MUST = "propose_must"  # a preference (or a new requirement) becomes a must-have
    PROPOSE_PREFERENCE = "propose_preference"  # a must-have becomes a preference
    NONE = "none"  # understood nothing that can be applied: nothing changes


PROPOSALS: Final = frozenset(
    {FeedbackEffectKind.PROPOSE_MUST, FeedbackEffectKind.PROPOSE_PREFERENCE}
)


class FeedbackEffect(BaseModel):
    """One structured change read from the recruiter's words."""

    model_config = ConfigDict(frozen=True)

    kind: FeedbackEffectKind
    profile_id: str | None = None  # drop, demote
    requirement_id: str | None = None  # an existing requirement it applies to
    term: str | None = None  # a new preference, must-have or search term
    reason: str = ""

    def describe(self) -> str:
        target = self.profile_id or self.requirement_id or self.term or ""
        return f"{self.kind.value} {target}".strip()


class RecruiterFeedback(BaseModel):
    """One piece of feedback as the run remembers it: the words and what they changed."""

    model_config = ConfigDict(frozen=True)

    feedback_id: str
    text: str
    effects: tuple[FeedbackEffect, ...]
    read_by: str  # "llm", "rules" (mock mode or the LLM's fallback)


@dataclass(frozen=True, slots=True)
class ListedCandidate:
    """A candidate on the draft, as the feedback reader sees them: job-relevant facts only."""

    profile_id: str
    place: str  # e.g. "shortlist #1", "provisional #3"
    title: str | None
    flags: tuple[str, ...]  # e.g. "stale", "adjacent"
    unconfirmed: tuple[str, ...]  # must-haves still unknown


@dataclass(frozen=True, slots=True)
class FeedbackRequest:
    text: str
    requirements: tuple[Requirement, ...]
    listed_ids: tuple[str, ...]  # candidates on the draft: only these can be dropped or demoted
    listed: tuple[ListedCandidate, ...] = ()  # the same candidates, described


# --- reading feedback with rules ---

_SENTENCES = re.compile(r"[.;\n!?]+")
_DROP = re.compile(r"\b(reject|drop|remove|exclude|not (?:a )?(?:good )?fit|rule out)\b", re.I)
_DEMOTE = re.compile(r"\b(demote|lower|move \S+ down|rank \S+ lower|deprioriti[sz]e)\b", re.I)
_MAKE_MUST = re.compile(
    r"\bmake\s+(?P<term>.+?)\s+(?:mandatory|required|compulsory|a must(?:-have)?|must-have)\b",
    re.I,
)
_MAKE_OPTIONAL = re.compile(
    r"^\s*(?:the\s+)?(?P<term>.+?)\s+(?:is|are)\s+(?:optional|nice to have|not (?:required|"
    r"mandatory|a must)|a preference|negotiable)\b",
    re.I,
)
_PREFER = re.compile(r"\b(?:prefer|favou?r|prioriti[sz]e)\s+(?P<term>.+)", re.I)
_SEARCH = re.compile(
    r"\b(?:look|search)\s+for\s+(?:more\s+)?(?P<a>.+)|\bfind\s+(?:more\s+)?(?P<b>.+)",
    re.I,
)
_LEADING = re.compile(
    r"^(?:(?:candidates|people|engineers|profiles|someone|those)\s+(?:from|with|in|at|who have)"
    r"|(?:experience|background)\s+(?:in|with|at)|a|an|the|some)\s+",
    re.I,
)
_TRAILING = re.compile(
    r"\s+(?:over|instead of|rather than|than)\s+.*$"
    r"|\s+(?:people|candidates|engineers|profiles|folks|experience|background)$",
    re.I,
)
_STOP_WORDS: Final = frozenset(
    {
        "a",
        "an",
        "and",
        "the",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "to",
        "from",
        "or",
        "by",
        "experience",
        "background",
        "candidates",
        "people",
        "strong",
        "good",
        "years",
        "year",
        "someone",
        "who",
        "have",
        "has",
        "having",
        "is",
        "are",
        "be",
    }
)


def read_feedback_with_rules(request: FeedbackRequest) -> tuple[FeedbackEffect, ...]:
    """Effects from plain phrasings; anything else is recorded as understood-nothing."""
    effects: list[FeedbackEffect] = []
    for sentence in (s.strip() for s in _SENTENCES.split(request.text)):
        if sentence:
            effects.extend(_read_sentence(sentence, request))
    return settle(effects)


def settle(effects: Sequence[FeedbackEffect]) -> tuple[FeedbackEffect, ...]:
    """At most one requirement change (the first), no repeats, and "none" only when nothing
    else was understood."""
    first = next((i for i, e in enumerate(effects) if e.kind in PROPOSALS), None)
    kept = [e for i, e in enumerate(effects) if e.kind not in PROPOSALS or i == first]
    applied = [e for e in kept if e.kind is not FeedbackEffectKind.NONE]
    if applied:
        return tuple(dict.fromkeys(applied))
    none = next(
        (e for e in kept if e.reason),
        FeedbackEffect(kind=FeedbackEffectKind.NONE, reason="no change could be read from it"),
    )
    return (none.model_copy(update={"reason": f"{none.reason}; nothing was changed"}),)


def _read_sentence(sentence: str, request: FeedbackRequest) -> list[FeedbackEffect]:
    mentioned = mentioned_ids(sentence, request.listed_ids)
    if mentioned and _DROP.search(sentence):
        return [
            FeedbackEffect(kind=FeedbackEffectKind.DROP, profile_id=pid, reason=sentence)
            for pid in mentioned
        ]
    if mentioned and _DEMOTE.search(sentence):
        return [
            FeedbackEffect(kind=FeedbackEffectKind.DEMOTE, profile_id=pid, reason=sentence)
            for pid in mentioned
        ]
    if match := _MAKE_MUST.search(sentence):
        return [_proposal(clean_term(match["term"]), RequirementKind.MUST, sentence, request)]
    if match := _MAKE_OPTIONAL.search(sentence):
        effect = _proposal(clean_term(match["term"]), RequirementKind.PREFERENCE, sentence, request)
        return [effect] if effect.requirement_id else []  # only an existing must-have can bend
    if match := _PREFER.search(sentence):
        term = clean_term(match["term"])
        existing = matching_requirement(term, request.requirements, RequirementKind.PREFERENCE)
        return [
            FeedbackEffect(
                kind=FeedbackEffectKind.PREFER,
                requirement_id=existing.id if existing else None,
                term=None if existing else term,
                reason=sentence,
            )
        ]
    if match := _SEARCH.search(sentence):
        term = clean_term(match["a"] or match["b"] or "")
        if term:
            return [FeedbackEffect(kind=FeedbackEffectKind.SEARCH_MORE, term=term, reason=sentence)]
    return []


def _proposal(
    term: str, to: RequirementKind, sentence: str, request: FeedbackRequest
) -> FeedbackEffect:
    """A must-have change. Making something mandatory may name a new requirement; making
    something optional must name an existing must-have."""
    origin = RequirementKind.PREFERENCE if to is RequirementKind.MUST else RequirementKind.MUST
    existing = matching_requirement(term, request.requirements, origin)
    kind = (
        FeedbackEffectKind.PROPOSE_MUST
        if to is RequirementKind.MUST
        else FeedbackEffectKind.PROPOSE_PREFERENCE
    )
    if existing is None and to is RequirementKind.MUST:
        already = matching_requirement(term, request.requirements, RequirementKind.MUST)
        if already is not None:  # it is a must-have already: nothing to propose
            return FeedbackEffect(
                kind=FeedbackEffectKind.NONE, reason=f"{term!r} is already a must-have"
            )
    return FeedbackEffect(
        kind=kind,
        requirement_id=existing.id if existing else None,
        term=None if existing else term,
        reason=sentence,
    )


# --- shared helpers (the LLM reader's checks use them too) ---


def mentioned_ids(text: str, listed_ids: Sequence[str]) -> list[str]:
    """Listed candidate ids that appear in the text as whole words, any case."""
    return [
        pid for pid in listed_ids if re.search(rf"(?<![\w-]){re.escape(pid)}(?![\w-])", text, re.I)
    ]


def clean_term(raw: str) -> str:
    """The thing asked for, without the words around it: 'candidates from product companies
    over service companies' -> 'product companies'."""
    term = raw.strip(" ,:'\"")
    for _ in range(2):
        term = _TRAILING.sub("", _LEADING.sub("", term)).strip(" ,:'\"")
    return term[:MAX_TERM_LENGTH]


def matching_requirement(
    term: str, requirements: Sequence[Requirement], kind: RequirementKind
) -> Requirement | None:
    """The requirement of this kind whose words best overlap the term, if any overlap."""
    wanted = _words(term)
    best: tuple[int, Requirement] | None = None
    for requirement in requirements:
        if requirement.kind is not kind:
            continue
        have = _words(" ".join((requirement.text, *(requirement.any_of or ()))))
        overlap = len(wanted & have)
        if overlap and (best is None or overlap > best[0]):
            best = (overlap, requirement)
    return best[1] if best else None


def _words(text: str) -> set[str]:
    words = {w for w in re.findall(r"[a-z0-9+#]+", text.lower()) if w not in _STOP_WORDS}
    return {_singular(w) for w in words}


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word
