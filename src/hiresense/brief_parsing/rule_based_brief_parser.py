"""Reading a brief without an LLM: patterns for years, the city list, the skill vocabulary.

This is the brief parser's fallback (and its only reader in mock mode), so it favours
being safe over being complete:

- A skill is a must-have only in a sentence that states a requirement ("must", "strong",
  "experience"...). Skills named elsewhere, such as in the job title, are left out, because
  a wrongly invented must-have would exclude good candidates.
- Skills in a sentence marked "preferred" or "nice to have" are preferences.
- Skills after "without" ("even without the SRE title") are not requirements.
- If no skill must-have is found, the brief is marked blocking with clarifying questions:
  searching without knowing the role would only produce noise.

Every requirement quotes the exact words of the brief it came from.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hiresense.brief_parsing.recruiter_answers import answers_start, mark_clarification_sources
from hiresense.models import (
    ParsedBrief,
    Requirement,
    RequirementCategory,
    RequirementKind,
    RequirementSource,
)
from hiresense.profile_normalization import CityNormalizer

_SENTENCE = re.compile(r"[^.!?]+[.!?]?")
_PREFERENCE_MARKERS = re.compile(
    r"\b(preferred|prefer|preferably|nice to have|bonus|ideally|a plus)\b", re.IGNORECASE
)
_REQUIREMENT_MARKERS = re.compile(
    r"\b(must|required|requires|need|needs|strong|experience|experienced|know|knowledge|"
    r"proficient|expert|expertise|hands-on|skilled)\b",
    re.IGNORECASE,
)
_EXCLUDING = re.compile(r"\b(without|not required|no need for)\b", re.IGNORECASE)
# The clause naming the role ("Staff ML engineer in Hyderabad"): skills there describe the
# job title, which candidates need not hold ("even without the SRE title").
_ROLE_TITLE = re.compile(
    r"\b(engineer|manager|developer|scientist|analyst|architect|lead|administrator)\b",
    re.IGNORECASE,
)
_REMOTE = re.compile(r"\b(remote|work from home|anywhere)\b", re.IGNORECASE)

# "at least 2 years managing a team of 5+": time spent doing something, not total years.
_YEARS_DOING = re.compile(
    r"(?:at least\s+)?(\d+)\s*\+?\s*years?\s+(?:of\s+)?(?:managing|leading|running|"
    r"building|owning)\b[^.,;]*",
    re.IGNORECASE,
)
_YEARS_RANGE = re.compile(
    r"(\d+)\s*(?:-|\u2013|to)\s*(\d+)\s*years?", re.IGNORECASE
)  # \u2013: en dash
_YEARS_MINIMUM = re.compile(
    r"(\d+)\s*\+\s*years?|(?:at least|minimum of)\s+(\d+)\s*years?|(\d+)\s+or\s+more\s+years?",
    re.IGNORECASE,
)

BLOCKING_QUESTIONS = (
    "Which role is this: for example ML engineer, data scientist, data engineer, or LLM "
    "application developer?",
    "Which city is the role in, or is remote work acceptable?",
    "What seniority or years of experience are you looking for?",
    "Which skills or tools are must-haves?",
)


@dataclass(frozen=True, slots=True)
class _Mention:
    skill: str  # canonical name from the vocabulary
    start: int
    end: int


class RuleBasedBriefParser:
    def __init__(self, cities: CityNormalizer, skill_groups: Mapping[str, Sequence[str]]) -> None:
        self._cities = cities
        self._skill_patterns = [
            (skill, _phrase_pattern(spelling))
            for skill, spellings in skill_groups.items()
            for spelling in spellings
        ]

    def parse(self, brief_text: str) -> ParsedBrief:
        builder = _RequirementList()
        self._add_location(brief_text, builder)
        taken = self._add_years(brief_text, builder)
        answers_from = answers_start(brief_text)
        for sentence in _sentences(brief_text):
            self._add_skills(sentence, builder, taken, is_answer=sentence.start >= answers_from)

        questions: list[str] = []
        has_skill = any(r.is_must_have and r.category is RequirementCategory.SKILL for r in builder)
        if not has_skill:
            questions = list(BLOCKING_QUESTIONS)
        else:
            categories = {r.category for r in builder if r.is_must_have}
            if RequirementCategory.LOCATION not in categories:
                questions.append("Which city is the role in, or is remote work acceptable?")
            if RequirementCategory.YEARS not in categories:
                questions.append("How many years of experience are you looking for?")
        parsed = ParsedBrief(
            requirements=tuple(builder),
            clarifying_questions=tuple(questions),
            blocking=not has_skill,
            assumptions=(
                "Parsed by rules, without the LLM: only listed skills and cities are recognised.",
            ),
        )
        return mark_clarification_sources(parsed, brief_text)

    # --- each kind of requirement ---

    def _add_location(self, text: str, builder: _RequirementList) -> None:
        for clause in _clauses(text):
            cities = self._cities.city_mentions(clause.text)
            remote = _REMOTE.search(clause.text) is not None
            if not cities:
                continue
            names = list(dict.fromkeys(city for city, _ in cities))
            wording = f"Based in {' or '.join(names)}"
            if remote:
                country = self._cities.country or "the country"
                wording += f", or remote within {country}"
            builder.add_must(RequirementCategory.LOCATION, wording, clause.text.strip())
            return

    def _add_years(self, text: str, builder: _RequirementList) -> list[tuple[int, int]]:
        """Total years and "years doing something"; returns the spans they used up."""
        taken: list[tuple[int, int]] = []
        for match in _YEARS_DOING.finditer(text):
            quote = match.group(0).strip()
            builder.add_must(
                RequirementCategory.OTHER, quote, quote, min_value=float(match.group(1))
            )
            taken.append(match.span())
        for pattern in (_YEARS_RANGE, _YEARS_MINIMUM):
            for match in pattern.finditer(text):
                if _overlaps(match.span(), taken):
                    continue
                numbers = [float(n) for n in match.groups() if n is not None]
                low, high = numbers[0], numbers[1] if len(numbers) > 1 else None
                if pattern is _YEARS_MINIMUM:
                    high = None
                quote = match.group(0).strip()
                builder.add_must(
                    RequirementCategory.YEARS, quote, quote, min_value=low, max_value=high
                )
                taken.append(match.span())
                return taken
        return taken

    def _add_skills(
        self,
        sentence: _Span,
        builder: _RequirementList,
        taken: list[tuple[int, int]],
        *,
        is_answer: bool = False,
    ) -> None:
        """Skills in a sentence that states a requirement or a preference.

        A recruiter's answer to a clarifying question states what is needed, whatever its
        wording ("An engineer who builds ML features..."), so it counts as a requirement and
        the job-title rule doesn't apply to it.
        """
        is_preference = _PREFERENCE_MARKERS.search(sentence.text) is not None
        states_requirement = is_answer or _REQUIREMENT_MARKERS.search(sentence.text) is not None
        if not is_preference and not states_requirement:
            return
        mentions = [
            m
            for m in self._mentions(sentence.text)
            if not _overlaps((m.start + sentence.start, m.end + sentence.start), taken)
            and not _EXCLUDING.search(_clause_before(sentence.text, m.start))
            and (is_answer or not _ROLE_TITLE.search(_clause_around(sentence.text, m.start)))
        ]
        if is_preference and not mentions and not self._mentions(sentence.text):
            self._add_general_preference(sentence, builder)
            return
        index = 0
        while index < len(mentions):
            group = [mentions[index]]
            # "Go or Java": consecutive skills joined by "or" are one either-or requirement.
            while index + 1 < len(mentions) and re.fullmatch(
                r"\s+or\s+", sentence.text[mentions[index].end : mentions[index + 1].start]
            ):
                index += 1
                group.append(mentions[index])
            index += 1
            quote = sentence.text[group[0].start : group[-1].end]
            skills = tuple(dict.fromkeys(sentence.text[m.start : m.end] for m in group))
            builder.add(
                RequirementKind.PREFERENCE if is_preference else RequirementKind.MUST,
                RequirementCategory.SKILL,
                quote,
                quote,
                any_of=skills if len(skills) > 1 else None,
            )

    @staticmethod
    def _add_general_preference(sentence: _Span, builder: _RequirementList) -> None:
        """A preference naming no listed skill ("Product company background preferred"):
        kept as written, so ranking and the recruiter can still see it."""
        marker = _PREFERENCE_MARKERS.search(sentence.text)
        if marker is None:
            return
        before = sentence.text[: marker.start()].strip(" .,;:")
        after = sentence.text[marker.end() :].strip(" .,;:")
        wording = before or after
        if wording:
            builder.add(RequirementKind.PREFERENCE, RequirementCategory.OTHER, wording, wording)

    def _mentions(self, text: str) -> list[_Mention]:
        found = [
            _Mention(skill, match.start(), match.end())
            for skill, pattern in self._skill_patterns
            for match in pattern.finditer(text)
        ]
        kept: list[_Mention] = []
        for mention in sorted(found, key=lambda m: (m.start, -(m.end - m.start))):
            if kept and mention.start < kept[-1].end:
                continue  # inside a longer mention ("llm" in "LLM inference serving")
            if any(k.skill == mention.skill for k in kept):
                continue  # the same skill named twice
            kept.append(mention)
        return kept


class _RequirementList(list[Requirement]):
    def add_must(
        self,
        category: RequirementCategory,
        text: str,
        quote: str,
        *,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> None:
        self.add(
            RequirementKind.MUST, category, text, quote, min_value=min_value, max_value=max_value
        )

    def add(
        self,
        kind: RequirementKind,
        category: RequirementCategory,
        text: str,
        quote: str,
        *,
        any_of: tuple[str, ...] | None = None,
        min_value: float | None = None,
        max_value: float | None = None,
    ) -> None:
        prefix = "M" if kind is RequirementKind.MUST else "P"
        number = 1 + sum(1 for r in self if r.kind is kind)
        self.append(
            Requirement(
                id=f"{prefix}{number}",
                kind=kind,
                category=category,
                text=text,
                any_of=any_of,
                min_value=min_value,
                max_value=max_value,
                source=RequirementSource.BRIEF,
                source_quote=quote,
            )
        )


@dataclass(frozen=True, slots=True)
class _Span:
    text: str
    start: int  # offset in the whole brief


def _sentences(text: str) -> list[_Span]:
    return [_Span(m.group(0), m.start()) for m in _SENTENCE.finditer(text) if m.group(0).strip()]


def _clauses(text: str) -> list[_Span]:
    return [_Span(m.group(0), m.start()) for m in re.finditer(r"[^,.;:!?]+", text)]


def _clause_before(sentence: str, position: int) -> str:
    """The text from the start of the clause containing ``position`` up to it."""
    start = max(sentence.rfind(mark, 0, position) for mark in ",;:") + 1
    return sentence[start:position]


def _clause_around(sentence: str, position: int) -> str:
    """The whole clause (between commas, semicolons or colons) containing ``position``."""
    start = max(sentence.rfind(mark, 0, position) for mark in ",;:") + 1
    ends = [i for i in (sentence.find(mark, position) for mark in ",;:") if i != -1]
    return sentence[start : min(ends) if ends else len(sentence)]


def _phrase_pattern(spelling: str) -> re.Pattern[str]:
    words = r"[\s-]+".join(re.escape(word) for word in re.split(r"[\s-]+", spelling.strip()))
    return re.compile(rf"(?<![\w+#]){words}(?![\w+#])", re.IGNORECASE)


def _overlaps(span: tuple[int, int], taken: list[tuple[int, int]]) -> bool:
    return any(span[0] < end and start < span[1] for start, end in taken)
