"""Evidence units, keyword index, query expansion, embedders and vector indexes."""

from __future__ import annotations

import numpy as np
import pytest

from hiresense.models import CandidateProfile
from hiresense.retrieval import (
    FlatVectorIndex,
    HashingEmbedder,
    HnswVectorIndex,
    KeywordIndex,
    QueryExpander,
    SearchTokenizer,
    UnitSource,
    create_embedder,
    evidence_units,
    split_sentences,
    text_embedder,
)

TOKENIZER = SearchTokenizer(protected_terms=["c++"], joined_phrases={"pci dss": "pci-dss"})


def _profile() -> CandidateProfile:
    return CandidateProfile.model_validate(
        {
            "id": "P1",
            "title": "Backend Engineer",
            "city": "Pune",
            "summary": "Payments engineer. Likes node.js too.",
            "skills": ["Java", "Kafka"],
            "jobs": [
                {"title": "SDE II", "description": "Built Kafka consumers in Java; ran on-call."},
                {"title": "SDE I", "description": None},
            ],
        }
    )


# --- evidence units ----------------------------------------------------------


def test_split_sentences_keeps_exact_substrings_and_dotted_terms() -> None:
    text = "Built Kafka consumers in Java; ran on-call. Used node.js v2.1 daily!"
    pieces = split_sentences(text)
    assert pieces == ["Built Kafka consumers in Java;", "ran on-call.", "Used node.js v2.1 daily!"]
    assert all(piece in text for piece in pieces)


def test_evidence_units_carry_field_paths_and_exact_text() -> None:
    profile = _profile()
    units = evidence_units(profile)
    by_field = {(unit.source_field, unit.text) for unit in units}
    assert ("skills[1]", "Kafka") in by_field
    assert ("jobs[0].description", "ran on-call.") in by_field
    assert ("summary", "Likes node.js too.") in by_field
    job_units = [unit for unit in units if unit.source is UnitSource.JOB_DESCRIPTION]
    assert {unit.job_index for unit in job_units} == {0}
    # An empty description produces no unit.
    assert not any(unit.source_field == "jobs[1].description" for unit in units)


# --- keyword index -----------------------------------------------------------


@pytest.fixture
def keyword_index() -> KeywordIndex:
    index = KeywordIndex(TOKENIZER)
    index.build(
        [
            ("P1", "Java and Kafka services"),
            ("P2", "C++ trading engine"),
            ("P3", "PCI DSS audits for payments"),
            ("P4", ""),
        ]
    )
    return index


def test_keyword_search_ranks_shared_terms(keyword_index: KeywordIndex) -> None:
    assert [hit.profile_id for hit in keyword_index.search("Kafka", 10)] == ["P1"]
    assert [hit.profile_id for hit in keyword_index.search("C++", 10)] == ["P2"]
    assert [hit.profile_id for hit in keyword_index.search("PCI-DSS", 10)] == ["P3"]


def test_keyword_search_never_returns_zero_score_profiles(keyword_index: KeywordIndex) -> None:
    assert keyword_index.search("rockstar", 10) == []
    assert keyword_index.search("", 10) == []


def test_keyword_search_requires_build() -> None:
    with pytest.raises(RuntimeError):
        KeywordIndex(TOKENIZER).search("java", 5)


# --- query expansion ---------------------------------------------------------


def test_expansion_adds_the_rest_of_a_mentioned_group() -> None:
    expander = QueryExpander({"kafka": ["confluent", "kafka streams"]}, TOKENIZER)
    assert expander.expansions("strong Kafka") == ["confluent", "kafka streams"]
    assert expander.expand("Confluent platform") == "Confluent platform kafka kafka streams"


def test_expansion_leaves_unrelated_queries_alone() -> None:
    expander = QueryExpander({"kafka": ["confluent"]}, TOKENIZER)
    assert expander.expand("Rust and CUDA") == "Rust and CUDA"


def test_expansion_matches_multi_word_terms_as_phrases() -> None:
    expander = QueryExpander({"incident handling": ["on-call"]}, TOKENIZER)
    assert expander.expansions("incident handling experience") == ["on-call"]
    # The words apart are not the phrase.
    assert expander.expansions("handling of an incident") == []


# --- embedders ---------------------------------------------------------------


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    embedder = HashingEmbedder(TOKENIZER, dimension=64)
    first, second = embedder.embed(["Kafka in Java", ""])
    assert np.isclose(np.linalg.norm(first), 1.0)
    assert np.allclose(second, 0.0)  # empty text stays the zero vector
    assert np.allclose(embedder.embed(["Kafka in Java"])[0], first)


def test_create_embedder_falls_back_when_the_model_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    def unavailable(*_: object, **__: object) -> None:
        raise OSError("no network")

    monkeypatch.setattr(text_embedder, "FastEmbedEmbedder", unavailable)
    embedder = create_embedder("some/model", tmp_path, TOKENIZER)  # type: ignore[arg-type]
    assert embedder.name.startswith("hashing")
    with pytest.raises(OSError, match="no network"):
        create_embedder("some/model", tmp_path, TOKENIZER, allow_fallback=False)  # type: ignore[arg-type]


# --- vector indexes ----------------------------------------------------------


@pytest.mark.parametrize("index_class", [FlatVectorIndex, HnswVectorIndex])
def test_vector_index_returns_most_similar_first(index_class: type[FlatVectorIndex]) -> None:
    vectors = np.eye(4, dtype=np.float32)
    index = index_class(4)
    index.add(vectors)
    query = np.array([[0.1, 0.9, 0.0, 0.1]], dtype=np.float32)
    similarities, positions = index.search(query, 2)
    assert positions[0][0] == 1
    assert similarities[0][0] >= similarities[0][1]
    assert index.size == 4


def test_vector_index_search_on_empty_index_returns_nothing() -> None:
    similarities, positions = FlatVectorIndex(4).search(np.ones((1, 4), dtype=np.float32), 5)
    assert similarities.shape == (1, 0)
    assert positions.shape == (1, 0)
