from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from hiresense.retrieval import SearchTokenizer, SkillVocabulary
from hiresense.retrieval.skill_vocabulary import _VocabularyFile, phrase_spans

CONFIG = Path(__file__).resolve().parents[2] / "config"
TOKENIZER = SearchTokenizer.from_yaml_file(CONFIG / "search_vocabulary.yaml")


@pytest.fixture(scope="module")
def vocabulary() -> SkillVocabulary:
    return SkillVocabulary.from_yaml_file(CONFIG / "skill_aliases.yaml", TOKENIZER)


def _words(phrases: tuple[tuple[str, ...], ...]) -> set[str]:
    return {" ".join(phrase) for phrase in phrases}


def test_a_known_skill_brings_its_synonyms_adjacent_and_unverified_terms(
    vocabulary: SkillVocabulary,
) -> None:
    kafka = vocabulary.terms_for("Strong Kafka")
    assert kafka.skills == ("kafka",)
    assert {"kafka", "confluent", "apache kafka"} <= _words(kafka.matching)
    assert "rabbitmq" in _words(kafka.adjacent)
    research = vocabulary.terms_for("Has published research")
    assert "arxiv" in _words(research.unverified)


def test_the_more_specific_skill_wins(vocabulary: SkillVocabulary) -> None:
    terms = vocabulary.terms_for("LLM inference serving at scale")
    assert terms.skills == ("llm inference serving",)  # not also "large language models"


def test_an_unknown_skill_falls_back_to_its_content_words(vocabulary: SkillVocabulary) -> None:
    terms = vocabulary.terms_for("Strong Elixir experience")
    assert terms.skills == ()
    assert _words(terms.matching) == {"elixir"}


def test_one_word_terms_match_parts_of_hyphenated_words() -> None:
    assert phrase_spans(["llm-powered", "feature"], ("llm",)) == [(0, 1)]
    assert phrase_spans(["go-to-market"], ("go",)) == []  # too short to match a part


def test_adjacent_keys_must_be_skills() -> None:
    with pytest.raises(ValidationError, match="not keys of skills"):
        _VocabularyFile.model_validate({"skills": {"kafka": []}, "adjacent": {"rust": ["c++"]}})
