"""Adding synonyms to a keyword query (strategy S1, "expand terms").

If a query mentions any term of a synonym group (``kafka: [apache kafka, confluent, ...]``),
the other terms of that group are added, so a profile saying "Confluent Platform" is found
by a query saying "Kafka". Groups hold true synonyms only; adjacent skills are never added.

Matching works on tokens, so it inherits the tokenizer's rules ("PCI DSS" finds the
``pci-dss`` group; "incidents" finds "incident handling").
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from hiresense.retrieval.skill_vocabulary import SkillVocabulary, phrase_spans
from hiresense.retrieval.text_tokenizer import SearchTokenizer


class QueryExpander:
    def __init__(self, groups: Mapping[str, Sequence[str]], tokenizer: SearchTokenizer) -> None:
        """``groups`` maps a canonical term to its synonyms."""
        self._tokenizer = tokenizer
        self._groups: list[tuple[str, ...]] = [
            (canonical, *aliases) for canonical, aliases in groups.items()
        ]

    @classmethod
    def from_vocabulary(
        cls, vocabulary: SkillVocabulary, tokenizer: SearchTokenizer
    ) -> QueryExpander:
        groups = {name: terms[1:] for name, terms in vocabulary.synonym_groups.items()}
        return cls(groups, tokenizer)

    @classmethod
    def from_yaml_file(cls, path: Path, tokenizer: SearchTokenizer) -> QueryExpander:
        return cls.from_vocabulary(SkillVocabulary.from_yaml_file(path, tokenizer), tokenizer)

    def expansions(self, query: str) -> list[str]:
        """Terms to add: every term of each group the query mentions, minus those already in it."""
        query_tokens = self._tokenizer.tokenize(query)
        added: list[str] = []
        for group in self._groups:
            phrases = [(term, tuple(self._tokenizer.tokenize(term))) for term in group]
            present = [term for term, tokens in phrases if phrase_spans(query_tokens, tokens)]
            if not present:
                continue
            added.extend(
                term
                for term, tokens in phrases
                if term not in present and term not in added and tokens
            )
        return added

    def expand(self, query: str) -> str:
        extra = self.expansions(query)
        return f"{query} {' '.join(extra)}" if extra else query
