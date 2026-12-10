from __future__ import annotations

from pathlib import Path

import pytest

from hiresense.retrieval import SearchTokenizer

CONFIG = Path(__file__).resolve().parents[2] / "config" / "search_vocabulary.yaml"


@pytest.fixture(scope="module")
def tokenizer() -> SearchTokenizer:
    return SearchTokenizer.from_yaml_file(CONFIG)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # The reason this tokenizer exists: generic tokenizers delete or split these.
        ("Built C++ services", ["built", "c++", "service"]),
        ("C# and .NET on ASP.NET", ["c#", ".net", "asp.net"]),
        ("Node.js APIs", ["node.js", "apis"]),
        ("CI/CD pipelines", ["ci/cd", "pipeline"]),
        # Spelling variants of one term become one token.
        ("PCI-DSS, PCI DSS and PCIDSS", ["pci-dss", "pci-dss", "pci-dss"]),
        ("on call, oncall and on-call", ["on-call", "on-call", "on-call"]),
        ("Sev 1 and SEV1", ["sev-1", "sev-1"]),
        # Hyphenated compounds stay whole; stop words and single characters go.
        ("Designed an event-driven system", ["designed", "event-driven", "system"]),
        ("Go or Java in a team", ["go", "java", "team"]),
    ],
)
def test_tokenize(tokenizer: SearchTokenizer, text: str, expected: list[str]) -> None:
    assert tokenizer.tokenize(text) == expected


def test_on_call_does_not_match_api_calls(tokenizer: SearchTokenizer) -> None:
    assert "on-call" not in tokenizer.tokenize("Made API calls to a call centre")


def test_protected_term_is_not_taken_from_inside_a_longer_word(tokenizer: SearchTokenizer) -> None:
    assert "c++" not in tokenizer.tokenize("abc++ x")


@pytest.mark.parametrize(
    ("plural", "singular"),
    [("incidents", "incident"), ("services", "service"), ("dependencies", "dependency")],
)
def test_simple_plurals_fold_to_singular(
    tokenizer: SearchTokenizer, plural: str, singular: str
) -> None:
    assert tokenizer.tokenize(plural) == [singular]


@pytest.mark.parametrize("word", ["process", "status", "analysis", "kubernetes", "aws"])
def test_words_that_only_look_plural_are_kept(tokenizer: SearchTokenizer, word: str) -> None:
    assert tokenizer.tokenize(word) == [word]


def test_works_without_any_vocabulary() -> None:
    assert SearchTokenizer().tokenize("Kafka and Java") == ["kafka", "java"]
