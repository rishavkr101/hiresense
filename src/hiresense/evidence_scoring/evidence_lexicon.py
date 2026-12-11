"""How strongly a sentence shows that someone did the work.

"Built the Kafka pipeline" and "exposure to Kafka" mention the same skill; only the first
is experience. The word lists live in ``config/evidence_lexicon.yaml`` and are matched on
tokens from the shared tokenizer.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from hiresense.retrieval import SearchTokenizer
from hiresense.retrieval.skill_vocabulary import Phrase, contains_any

STRONG_ACTION = 1.0  # built, led, owned
MODERATE_ACTION = 0.6  # developed, used, maintained
NO_ACTION = 0.0

# A negation this many tokens before a mention negates it ("no production Kafka").
_NEGATION_WINDOW = 3
# How far before a mention weak wording still qualifies it ("assisted the team with Kafka").
_WEAK_WINDOW = 5


class _LexiconFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strong_actions: list[str]
    moderate_actions: list[str]
    weak_phrases: list[str]
    negations: list[str]


class EvidenceLexicon:
    def __init__(
        self,
        tokenizer: SearchTokenizer,
        strong_actions: Iterable[str],
        moderate_actions: Iterable[str],
        weak_phrases: Iterable[str],
        negations: Iterable[str],
    ) -> None:
        def words(items: Iterable[str]) -> frozenset[str]:
            return frozenset(token for item in items for token in tokenizer.tokenize(item))

        self._strong = words(strong_actions)
        self._moderate = words(moderate_actions)
        self._weak: tuple[Phrase, ...] = tuple(
            phrase for item in weak_phrases if (phrase := tuple(tokenizer.tokenize(item)))
        )
        self._negations = words(negations)

    @classmethod
    def from_yaml_file(cls, path: Path, tokenizer: SearchTokenizer) -> EvidenceLexicon:
        config = _LexiconFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        return cls(
            tokenizer,
            config.strong_actions,
            config.moderate_actions,
            config.weak_phrases,
            config.negations,
        )

    def action_strength(self, tokens: Sequence[str]) -> float:
        if any(token in self._strong for token in tokens):
            return STRONG_ACTION
        if any(token in self._moderate for token in tokens):
            return MODERATE_ACTION
        return NO_ACTION

    def is_weak(self, tokens: Sequence[str]) -> bool:
        return contains_any(tokens, self._weak)

    def is_weak_before(self, tokens: Sequence[str], mention_index: int) -> bool:
        """Whether weak wording appears shortly before the token at ``mention_index``."""
        return self.is_weak(tokens[max(0, mention_index - _WEAK_WINDOW) : mention_index])

    def is_negated(self, tokens: Sequence[str], mention_index: int) -> bool:
        """Whether a negation word appears shortly before the token at ``mention_index``."""
        window = tokens[max(0, mention_index - _NEGATION_WINDOW) : mention_index]
        return any(token in self._negations for token in window)
