"""Adding synonyms to a keyword query (strategy S1, "expand terms").

If a query mentions any term of an alias group (``kafka: [apache kafka, confluent, ...]``),
the other terms of that group are added, so a profile saying "Confluent Platform" is found
by a query saying "Kafka". Groups hold true synonyms only; adjacent skills are not aliases.

Matching works on tokens, so it inherits the tokenizer's rules ("PCI DSS" finds the
``pci-dss`` group; "incidents" finds "incident handling").
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from hiresense.retrieval.text_tokenizer import SearchTokenizer


class _AliasFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    skills: dict[str, list[str]]


class QueryExpander:
    def __init__(self, groups: Mapping[str, Sequence[str]], tokenizer: SearchTokenizer) -> None:
        self._tokenizer = tokenizer
        self._groups: list[tuple[str, ...]] = [
            (canonical, *aliases) for canonical, aliases in groups.items()
        ]

    @classmethod
    def from_yaml_file(cls, path: Path, tokenizer: SearchTokenizer) -> QueryExpander:
        config = _AliasFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        return cls(config.skills, tokenizer)

    def expansions(self, query: str) -> list[str]:
        """Terms to add: every term of each group the query mentions, minus those already in it."""
        query_tokens = self._tokenizer.tokenize(query)
        added: list[str] = []
        for group in self._groups:
            phrases = [(term, self._tokenizer.tokenize(term)) for term in group]
            present = [term for term, tokens in phrases if _contains(query_tokens, tokens)]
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


def _contains(tokens: Sequence[str], phrase: Sequence[str]) -> bool:
    """Whether ``phrase`` occurs as a contiguous run in ``tokens``."""
    if not phrase:
        return False
    width = len(phrase)
    return any(list(tokens[i : i + width]) == list(phrase) for i in range(len(tokens) - width + 1))
