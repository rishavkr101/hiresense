"""Cuts text into search tokens. One tokenizer is used for profiles and queries alike.

Why our own: general-purpose tokenizers (including the one that ships with bm25s) keep only
runs of two or more letters or digits. That silently deletes "C++" and "C#", splits
"PCI-DSS" into "pci" + "dss" and "on-call" into "on" + "call" (which then matches
"API calls"). A term the tokenizer destroys can never be found, however good the scoring.

Steps, in order:
1. lowercase;
2. rewrite spelling variants of one term to a single form ("pci dss" -> "pci-dss");
3. take protected terms whole ("c++", ".net", "node.js");
4. split the rest into words, keeping hyphenated compounds ("event-driven") together;
5. drop stop words and single characters;
6. fold simple plurals ("incidents" -> "incident") so singular and plural match.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

# Words that carry no search meaning. Kept short on purpose: words like "lead" or "senior"
# matter for hiring and must stay.
STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "them",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "which",
        "while",
        "who",
        "will",
        "with",
        "within",
    }
)

# Plain words: letters and digits, optionally joined by hyphens ("event-driven", "sev-1").
_WORD = r"[a-z0-9]+(?:-[a-z0-9]+)*"
# Endings that look plural but are not ("process", "status", "analysis").
_NOT_PLURAL_ENDINGS = ("ss", "us", "is")
# Whole words ending in "s" that are not plurals.
_NOT_PLURAL_WORDS = frozenset(
    {"kubernetes", "devops", "mlops", "finops", "series", "news", "sales"}
)


class _VocabularyFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protected_terms: list[str] = []
    joined_phrases: dict[str, str] = {}


class SearchTokenizer:
    def __init__(
        self,
        protected_terms: Iterable[str] = (),
        joined_phrases: Mapping[str, str] | None = None,
    ) -> None:
        phrases = {_collapse(k): _collapse(v) for k, v in (joined_phrases or {}).items()}
        # Longest first, so "asp.net" wins over ".net".
        self._phrase_pattern = _alternation(phrases)
        self._phrases = phrases
        protected = sorted({_collapse(term) for term in protected_terms}, key=len, reverse=True)
        # A protected term must not be glued to other word characters ("abc++" is not "c++").
        alternatives = [rf"(?<![\w.+#]){re.escape(term)}(?![\w+#])" for term in protected]
        self._token_pattern = re.compile("|".join([*alternatives, _WORD]))

    @classmethod
    def from_yaml_file(cls, path: Path) -> SearchTokenizer:
        config = _VocabularyFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        return cls(config.protected_terms, config.joined_phrases)

    def tokenize(self, text: str) -> list[str]:
        normalized = _collapse(text)
        if self._phrase_pattern is not None:
            normalized = self._phrase_pattern.sub(
                lambda match: self._phrases[match.group(0)], normalized
            )
        return [
            _singular(token)
            for token in self._token_pattern.findall(normalized)
            if len(token) > 1 and token not in STOP_WORDS
        ]


def _collapse(text: str) -> str:
    """Lowercase with single spaces."""
    return " ".join(text.casefold().split())


def _singular(token: str) -> str:
    """A deliberately small plural rule. It only has to be consistent, because profiles and
    queries pass through the same function; it does not have to be good English."""
    if len(token) < 4 or not token.isalpha() or token in _NOT_PLURAL_WORDS:
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith(_NOT_PLURAL_ENDINGS):
        return token[:-1]
    return token


def _alternation(words: Mapping[str, str]) -> re.Pattern[str] | None:
    """One pattern matching any of the words as whole words, longest first."""
    if not words:
        return None
    body = "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))
    return re.compile(rf"(?<![\w-])(?:{body})(?![\w-])")
