"""Hybrid search with a tiny 'concept' embedder, so semantic matching is testable offline."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from hiresense.models import CandidateProfile
from hiresense.retrieval import (
    ProfileSearchIndex,
    QueryExpander,
    SearchMode,
    SearchQuery,
    SearchTokenizer,
)
from hiresense.retrieval.text_embedder import Vectors
from hiresense.settings import VectorIndexKind

TOKENIZER = SearchTokenizer()

# Each concept is one vector dimension; a text's vector marks the concepts it mentions.
# This stands in for a real model: "on-call rotation" and "incident handling" share meaning
# without sharing a word.
CONCEPTS = {
    "incidents": ("incident", "on-call", "outage", "pager"),
    "linux": ("linux", "rhel", "ubuntu"),
    "kafka": ("kafka", "event streaming"),
    "cooking": ("bread", "recipe"),
}


class ConceptEmbedder:
    name = "concepts"
    dimension = len(CONCEPTS)

    def embed(self, texts: Sequence[str]) -> Vectors:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            lowered = text.lower()
            for column, words in enumerate(CONCEPTS.values()):
                vectors[row, column] = float(any(word in lowered for word in words))
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vectors / norms).astype(np.float32)


def _profile(pid: str, description: str, **extra: object) -> CandidateProfile:
    return CandidateProfile.model_validate(
        {"id": pid, "jobs": [{"title": "Engineer", "description": description}], **extra}
    )


PROFILES = [
    # Keyword match on "incident" and "Linux".
    _profile("KEYWORD", "Handled incident tickets on Linux hosts for payment systems daily."),
    # Same meaning, no shared word: found only by meaning.
    _profile("MEANING", "Carried the pager and ran the on-call rotation on RHEL machines."),
    _profile("COOK", "Baked bread and wrote recipe books for a bakery chain in the city."),
    # Almost no text.
    CandidateProfile.model_validate({"id": "EMPTY", "summary": "Open to opportunities."}),
]


@pytest.fixture(scope="module", params=list(VectorIndexKind))
def index(request: pytest.FixtureRequest) -> ProfileSearchIndex:
    expander = QueryExpander({"incident": ["pager"]}, TOKENIZER)
    # The test profiles are short, so the sparse threshold is lowered to fit them.
    built = ProfileSearchIndex(
        TOKENIZER, ConceptEmbedder(), request.param, expander, sparse_token_threshold=4
    )
    built.build(PROFILES)
    return built


QUERY = SearchQuery(("incident handling", "Linux"))


def _ids(hits: Sequence[object]) -> list[str]:
    return [hit.profile_id for hit in hits]  # type: ignore[attr-defined]


def test_keyword_mode_finds_only_shared_words(index: ProfileSearchIndex) -> None:
    assert _ids(index.search(QUERY, 10, SearchMode.KEYWORD)) == ["KEYWORD"]


def test_semantic_mode_finds_same_meaning_without_shared_words(index: ProfileSearchIndex) -> None:
    ids = _ids(index.search(QUERY, 10, SearchMode.SEMANTIC))
    assert set(ids[:2]) == {"KEYWORD", "MEANING"}
    assert ids.index("COOK") > 1


def test_hybrid_mode_surfaces_both_and_records_where_each_came_from(
    index: ProfileSearchIndex,
) -> None:
    hits = {hit.profile_id: hit for hit in index.search(QUERY, 10, SearchMode.HYBRID)}
    assert hits["KEYWORD"].keyword_rank == 1
    assert hits["MEANING"].keyword_rank is None
    assert hits["MEANING"].semantic_rank is not None
    ranked = list(hits)
    assert ranked[0] == "KEYWORD"  # found by both lists, so fused highest
    assert ranked.index("MEANING") < ranked.index("COOK")


def test_hits_carry_the_matching_sentence_as_evidence(index: ProfileSearchIndex) -> None:
    hit = next(h for h in index.search(QUERY, 10) if h.profile_id == "MEANING")
    best = hit.matched_units[0]
    assert best.unit.source_field == "jobs[0].description"
    assert best.unit.text in PROFILES[1].jobs[0].description  # type: ignore[operator]


def test_term_expansion_lets_keywords_reach_synonyms(index: ProfileSearchIndex) -> None:
    plain = _ids(index.search(QUERY, 10, SearchMode.KEYWORD))
    expanded = _ids(index.search(QUERY, 10, SearchMode.KEYWORD, expand_terms=True))
    assert "MEANING" not in plain
    assert "MEANING" in expanded  # "incident" expands to "pager"


def test_sparse_profiles_are_listed_for_separate_review(index: ProfileSearchIndex) -> None:
    assert index.sparse_profile_ids == ("EMPTY",)


def test_empty_query_and_limit_are_respected(index: ProfileSearchIndex) -> None:
    assert index.search(SearchQuery(()), 10) == []
    assert len(index.search(QUERY, 1)) == 1


def test_query_from_text_splits_into_clauses() -> None:
    query = SearchQuery.from_text("SRE, Chennai, 3+ years. Strong Linux; scripting.")
    assert query.parts == ("SRE", "Chennai", "3+ years", "Strong Linux", "scripting")
