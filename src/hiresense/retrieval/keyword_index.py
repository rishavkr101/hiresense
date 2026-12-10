"""BM25 keyword search over whole profiles.

The BM25 maths comes from the ``bm25s`` library; this is the only module that imports it,
so the backend can be replaced (for example by Elasticsearch at scale) without touching
anything else. Tokens always come from our ``SearchTokenizer``: bm25s's own tokenizer
drops terms such as "C++" and is never used.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import bm25s

from hiresense.retrieval.text_tokenizer import SearchTokenizer


@dataclass(frozen=True, slots=True)
class ScoredProfile:
    profile_id: str
    score: float


class KeywordIndex:
    def __init__(self, tokenizer: SearchTokenizer) -> None:
        self._tokenizer = tokenizer
        self._profile_ids: list[str] = []
        self._retriever: bm25s.BM25 | None = None

    def build(self, documents: Sequence[tuple[str, str]]) -> None:
        """Index ``(profile_id, text)`` pairs, replacing any previous index."""
        self._profile_ids = [profile_id for profile_id, _ in documents]
        # bm25s cannot index an empty document; a placeholder token keeps positions aligned
        # and never matches a query (queries cannot contain it).
        corpus = [self._tokenizer.tokenize(text) or ["\x00empty"] for _, text in documents]
        retriever = bm25s.BM25()
        retriever.index(corpus, show_progress=False)
        self._retriever = retriever

    def search(self, query: str, limit: int) -> list[ScoredProfile]:
        """Profiles sharing at least one query token, best first."""
        if self._retriever is None:
            raise RuntimeError("build() must be called before search()")
        tokens = self._tokenizer.tokenize(query)
        if not tokens or not self._profile_ids:
            return []
        k = min(limit, len(self._profile_ids))
        positions, scores = self._retriever.retrieve([tokens], k=k, show_progress=False)
        # bm25s fills the top k with zero-score documents; a zero score means no shared
        # token, which must not look like a keyword hit.
        return [
            ScoredProfile(self._profile_ids[int(position)], float(score))
            for position, score in zip(positions[0], scores[0], strict=True)
            if score > 0
        ]
