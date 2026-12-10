"""Finding the profiles most worth assessing for a query: keyword + semantic, fused.

- **Keyword (BM25)** over whole profiles catches exact terms ("Kafka", "PCI-DSS").
- **Semantic** over evidence units (sentences) catches meaning ("ran the on-call rotation"
  for "incident handling"). A query is a set of parts (e.g. one per must-have); a profile's
  semantic score is the average, over parts, of its best-matching unit. That rewards
  profiles that cover every part, not one part very well.
- **Hybrid** fuses the two rankings with reciprocal rank fusion (RRF): each list contributes
  ``1 / (rrf_k + rank)``. RRF uses ranks only, so BM25 scores and cosine similarities need
  no calibration against each other.

Retrieval only ranks. It never decides who qualifies and never filters on city or years:
that is the evidence scorer's and the agent's job.

Sparse profiles (almost no text, e.g. only "Experienced professional open to new
opportunities.") cannot be found by any search, yet must not be lost: under the rule
"unknown never excludes" they belong in provisional review. The index lists them in
``sparse_profile_ids`` so the agent can route them there explicitly.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from hiresense.models import CandidateProfile
from hiresense.retrieval.evidence_units import EvidenceUnit, UnitSource, evidence_units
from hiresense.retrieval.keyword_index import KeywordIndex
from hiresense.retrieval.query_expansion import QueryExpander
from hiresense.retrieval.text_embedder import TextEmbedder
from hiresense.retrieval.text_tokenizer import SearchTokenizer
from hiresense.retrieval.vector_index import VectorIndex, create_vector_index
from hiresense.settings import VectorIndexKind

DEFAULT_RRF_K = 60  # the constant from the original RRF paper; dampens the top ranks
FUSION_DEPTH = 100  # how deep each ranking is read before fusing
MAX_UNIT_CANDIDATES = 5_000  # units read per query part; all of them at our scale
# Fewer searchable tokens than this (city excluded) and a profile is too thin to retrieve.
DEFAULT_SPARSE_TOKEN_THRESHOLD = 10

_QUERY_PART_SEPARATORS = re.compile(r"(?<=[.!?;,])\s+")


class SearchMode(StrEnum):
    KEYWORD = "keyword"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class SearchQuery:
    parts: tuple[str, ...]

    @classmethod
    def from_text(cls, text: str) -> SearchQuery:
        """One part per sentence or clause of free text, e.g. a raw brief."""
        parts = tuple(p.strip(" .,;") for p in _QUERY_PART_SEPARATORS.split(text))
        return cls(tuple(part for part in parts if part))

    @property
    def text(self) -> str:
        return " ".join(self.parts)


@dataclass(frozen=True, slots=True)
class MatchedUnit:
    unit: EvidenceUnit
    query_part: str
    similarity: float


@dataclass(frozen=True, slots=True)
class SearchHit:
    profile_id: str
    score: float
    keyword_rank: int | None  # 1-based; None when BM25 found no shared term
    semantic_rank: int | None
    matched_units: tuple[MatchedUnit, ...] = ()  # best unit per query part, most similar first


class ProfileSearchIndex:
    def __init__(
        self,
        tokenizer: SearchTokenizer,
        embedder: TextEmbedder,
        vector_index_kind: VectorIndexKind = VectorIndexKind.FLAT,
        expander: QueryExpander | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        sparse_token_threshold: int = DEFAULT_SPARSE_TOKEN_THRESHOLD,
    ) -> None:
        self._embedder = embedder
        self._vector_index_kind = vector_index_kind
        self._expander = expander
        self._rrf_k = rrf_k
        self._sparse_token_threshold = sparse_token_threshold
        self._tokenizer = tokenizer
        self._keyword_index = KeywordIndex(tokenizer)
        self._units: list[EvidenceUnit] = []
        self._sparse_profile_ids: tuple[str, ...] = ()
        self._vector_index: VectorIndex = create_vector_index(vector_index_kind, embedder.dimension)

    @property
    def embedder_name(self) -> str:
        return self._embedder.name

    @property
    def unit_count(self) -> int:
        return len(self._units)

    @property
    def sparse_profile_ids(self) -> tuple[str, ...]:
        """Profiles with too little text to be retrieved; assess them separately."""
        return self._sparse_profile_ids

    def build(self, profiles: Sequence[CandidateProfile]) -> None:
        """Index every profile; replaces any previous index."""
        units_by_profile = [(profile.id, evidence_units(profile)) for profile in profiles]
        self._keyword_index.build(
            [(pid, " ".join(unit.text for unit in units)) for pid, units in units_by_profile]
        )
        self._units = [unit for _, units in units_by_profile for unit in units]
        self._sparse_profile_ids = tuple(
            pid
            for pid, units in units_by_profile
            if sum(
                len(self._tokenizer.tokenize(unit.text))
                for unit in units
                if unit.source is not UnitSource.CITY
            )
            < self._sparse_token_threshold
        )
        self._vector_index = create_vector_index(self._vector_index_kind, self._embedder.dimension)
        self._vector_index.add(self._embedder.embed([unit.text for unit in self._units]))

    def search(
        self,
        query: SearchQuery,
        limit: int,
        mode: SearchMode = SearchMode.HYBRID,
        *,
        expand_terms: bool = False,
    ) -> list[SearchHit]:
        if not query.parts:
            return []
        keyword = (
            self._keyword_ranking(query, expand_terms) if mode is not SearchMode.SEMANTIC else []
        )
        semantic, matches = (
            self._semantic_ranking(query) if mode is not SearchMode.KEYWORD else ([], {})
        )
        keyword_rank = {pid: rank for rank, pid in enumerate(keyword, start=1)}
        semantic_rank = {pid: rank for rank, (pid, _) in enumerate(semantic, start=1)}

        if mode is SearchMode.KEYWORD:
            scored = [(pid, 1.0 / rank) for pid, rank in keyword_rank.items()]
        elif mode is SearchMode.SEMANTIC:
            scored = list(semantic)
        else:
            fused: dict[str, float] = defaultdict(float)
            for ranks in (keyword_rank, semantic_rank):
                for pid, rank in ranks.items():
                    if rank <= FUSION_DEPTH:
                        fused[pid] += 1.0 / (self._rrf_k + rank)
            scored = sorted(fused.items(), key=lambda item: (-item[1], item[0]))

        return [
            SearchHit(
                profile_id=pid,
                score=score,
                keyword_rank=keyword_rank.get(pid),
                semantic_rank=semantic_rank.get(pid),
                matched_units=matches.get(pid, ()),
            )
            for pid, score in scored[:limit]
        ]

    def _keyword_ranking(self, query: SearchQuery, expand_terms: bool) -> list[str]:
        text = query.text
        if expand_terms and self._expander is not None:
            text = self._expander.expand(text)
        return [hit.profile_id for hit in self._keyword_index.search(text, FUSION_DEPTH)]

    def _semantic_ranking(
        self, query: SearchQuery
    ) -> tuple[list[tuple[str, float]], dict[str, tuple[MatchedUnit, ...]]]:
        """Profiles by mean best-unit similarity over query parts, and those best units."""
        if not self._units:
            return [], {}
        part_vectors = self._embedder.embed(list(query.parts))
        similarities, positions = self._vector_index.search(
            part_vectors, min(MAX_UNIT_CANDIDATES, len(self._units))
        )
        best: dict[str, dict[int, MatchedUnit]] = defaultdict(dict)
        for part_index, part in enumerate(query.parts):
            for similarity, position in zip(
                similarities[part_index], positions[part_index], strict=True
            ):
                if position < 0:
                    continue
                unit = self._units[int(position)]
                current = best[unit.profile_id].get(part_index)
                if current is None or similarity > current.similarity:
                    best[unit.profile_id][part_index] = MatchedUnit(unit, part, float(similarity))

        part_count = len(query.parts)
        ranking = sorted(
            (
                (pid, float(np.sum([m.similarity for m in by_part.values()])) / part_count)
                for pid, by_part in best.items()
            ),
            key=lambda item: (-item[1], item[0]),
        )
        matches = {
            pid: tuple(sorted(by_part.values(), key=lambda m: -m.similarity))
            for pid, by_part in best.items()
        }
        return ranking, matches
