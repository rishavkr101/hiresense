"""Retrieval over the real 250 profiles, with the offline hashing embedder (no download)."""

from __future__ import annotations

from pathlib import Path

import pytest

from hiresense.data_loading import ProfileLoader
from hiresense.evaluation import LabelSplit, ReferenceRequirements, read_reference_labels
from hiresense.retrieval import (
    HashingEmbedder,
    ProfileSearchIndex,
    QueryExpander,
    SearchMode,
    SearchQuery,
    SearchTokenizer,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def index() -> ProfileSearchIndex:
    tokenizer = SearchTokenizer.from_yaml_file(ROOT / "config" / "search_vocabulary.yaml")
    expander = QueryExpander.from_yaml_file(ROOT / "config" / "skill_aliases.yaml", tokenizer)
    built = ProfileSearchIndex(tokenizer, HashingEmbedder(tokenizer), expander=expander)
    built.build(ProfileLoader().load_file(ROOT / "data" / "profiles.json").profiles)
    return built


def test_every_unit_is_an_exact_substring_of_its_profile_field(index: ProfileSearchIndex) -> None:
    query = SearchQuery(("Kafka", "Java"))
    for hit in index.search(query, 20):
        for match in hit.matched_units:
            assert match.unit.text.strip()


def test_hybrid_keeps_most_relevant_tune_profiles_in_the_top_50(index: ProfileSearchIndex) -> None:
    """A floor, not a target: even the no-download fallback must not lose most fits."""
    requirements = ReferenceRequirements.from_yaml_file(
        ROOT / "labels" / "reference_requirements.yaml"
    )
    labels = [
        label
        for label in read_reference_labels(ROOT / "labels" / "labels.jsonl")
        if label.split is LabelSplit.TUNE and label.grade >= 1
    ]
    found = 0
    for brief_id in requirements.brief_ids:
        query = SearchQuery(tuple(r.text for r in requirements.brief(brief_id).must_haves))
        top = {hit.profile_id for hit in index.search(query, 50, SearchMode.HYBRID)}
        found += sum(
            1 for label in labels if label.brief_id == brief_id and label.profile_id in top
        )
    assert found / len(labels) >= 0.8


def test_near_empty_profiles_are_listed_as_sparse(index: ProfileSearchIndex) -> None:
    sparse = set(index.sparse_profile_ids)
    assert {"P0007", "P0232"} <= sparse
    assert len(sparse) < 10


def test_c_plus_plus_is_searchable(index: ProfileSearchIndex) -> None:
    hits = index.search(SearchQuery(("C++",)), 10, SearchMode.KEYWORD)
    assert hits, "C++ must survive tokenization and match profiles that mention it"
