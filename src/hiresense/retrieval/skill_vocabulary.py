"""The skill vocabulary from ``config/skill_aliases.yaml`` and phrase matching over tokens.

A requirement's text ("Strong Kafka") is turned into ``RequirementTerms``: the phrases that
count as the skill (Kafka, Apache Kafka, Confluent...), the adjacent phrases that don't
(RabbitMQ...), and phrases too weak to confirm it (arXiv...). Phrases are token tuples
from the shared ``SearchTokenizer``, so matching follows the same rules as search.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from hiresense.retrieval.text_tokenizer import SearchTokenizer

Phrase = tuple[str, ...]

# Words in a requirement that describe how much or how well, not what. Used only when a
# requirement names no known skill, to pick its content words.
_GENERIC_REQUIREMENT_WORDS = frozenset(
    {
        "strong",
        "solid",
        "deep",
        "good",
        "proven",
        "experience",
        "experienced",
        "hands-on",
        "has",
        "have",
        "built",
        "based",
        "production",
        "least",
        "more",
        "year",
        "plus",
        "knowledge",
        "skill",
        "ability",
        "working",
    }
)


class _VocabularyFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skills: dict[str, list[str]]
    adjacent: dict[str, list[str]] = {}
    unverified: dict[str, list[str]] = {}

    @model_validator(mode="after")
    def _keys_are_skills(self) -> Self:
        for section in (self.adjacent, self.unverified):
            unknown = set(section) - set(self.skills)
            if unknown:
                raise ValueError(f"not keys of skills: {sorted(unknown)}")
        return self


@dataclass(frozen=True, slots=True)
class RequirementTerms:
    skills: tuple[str, ...]  # canonical names of the skill groups the requirement mentions
    matching: tuple[Phrase, ...]  # count as the skill
    adjacent: tuple[Phrase, ...] = ()  # related, but not the skill
    unverified: tuple[Phrase, ...] = ()  # mention it, but can't confirm it


class SkillVocabulary:
    def __init__(
        self,
        tokenizer: SearchTokenizer,
        synonyms: Mapping[str, Sequence[str]],
        adjacent: Mapping[str, Sequence[str]] | None = None,
        unverified: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._synonyms = {name: (name, *terms) for name, terms in synonyms.items()}
        self._adjacent = dict(adjacent or {})
        self._unverified = dict(unverified or {})

    @classmethod
    def from_yaml_file(cls, path: Path, tokenizer: SearchTokenizer) -> SkillVocabulary:
        config = _VocabularyFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        return cls(tokenizer, config.skills, config.adjacent, config.unverified)

    @property
    def synonym_groups(self) -> dict[str, tuple[str, ...]]:
        """Canonical name -> (canonical name, *synonyms)."""
        return dict(self._synonyms)

    @property
    def adjacent_groups(self) -> dict[str, tuple[str, ...]]:
        """Skill name -> related but different skills, as written in the configuration."""
        return {name: tuple(terms) for name, terms in self._adjacent.items()}

    def phrase(self, text: str) -> Phrase:
        return tuple(self._tokenizer.tokenize(text))

    def terms_for(self, requirement_text: str) -> RequirementTerms:
        """The phrases that count as, sit next to, or can't confirm the requirement's skill.

        A requirement mentioning a known skill gets that skill's whole synonym group. When
        one mention sits inside a longer one ("llm" inside "llm inference serving"), only
        the longer, more specific skill is kept. A requirement naming no known skill falls
        back to its own content words.
        """
        tokens = self.phrase(requirement_text)
        spans: dict[str, tuple[int, int]] = {}
        for name, terms in self._synonyms.items():
            found = [span for term in terms for span in phrase_spans(tokens, self.phrase(term))]
            if found:
                spans[name] = max(found, key=lambda span: span[1] - span[0])
        names = [
            name
            for name, span in spans.items()
            if not any(_strictly_inside(span, other) for other in spans.values())
        ]
        if not names:
            content = tuple(t for t in tokens if t not in _GENERIC_REQUIREMENT_WORDS)
            return RequirementTerms(skills=(), matching=tuple((t,) for t in content))

        def phrases(section: Mapping[str, Sequence[str]]) -> tuple[Phrase, ...]:
            collected = (self.phrase(term) for name in names for term in section.get(name, ()))
            return tuple(dict.fromkeys(phrase for phrase in collected if phrase))

        return RequirementTerms(
            skills=tuple(names),
            matching=phrases(self._synonyms),
            adjacent=phrases(self._adjacent),
            unverified=phrases(self._unverified),
        )


# A one-word term also matches part of a hyphenated word ("llm" in "llm-powered"), but only
# when it has at least this many characters, so "go" never matches "go-to-market".
_MIN_PART_MATCH_LENGTH = 3


def phrase_spans(tokens: Sequence[str], phrase: Phrase) -> list[tuple[int, int]]:
    """``(start, end)`` of every place ``phrase`` occurs as consecutive tokens."""
    width = len(phrase)
    if width == 0:
        return []
    if width == 1:
        return [(i, i + 1) for i, token in enumerate(tokens) if _word_matches(token, phrase[0])]
    return [
        (i, i + width)
        for i in range(len(tokens) - width + 1)
        if tuple(tokens[i : i + width]) == phrase
    ]


def _word_matches(token: str, word: str) -> bool:
    if token == word:
        return True
    return len(word) >= _MIN_PART_MATCH_LENGTH and "-" in token and word in token.split("-")


def contains_any(tokens: Sequence[str], phrases: Sequence[Phrase]) -> bool:
    return any(phrase_spans(tokens, phrase) for phrase in phrases)


def _strictly_inside(inner: tuple[int, int], outer: tuple[int, int]) -> bool:
    return inner != outer and outer[0] <= inner[0] and inner[1] <= outer[1]
