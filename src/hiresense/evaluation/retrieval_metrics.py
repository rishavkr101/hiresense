"""Ranking metrics for retrieval, computed against the reference labels.

All functions take a ranked list of profile ids (best first). Profiles without a label
count as not relevant: only labelled profiles have a known answer.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence, Set


def recall_at_k(ranked: Sequence[str], relevant: Set[str], k: int) -> float | None:
    """Share of the relevant profiles found in the top ``k``; None when nothing is relevant."""
    if not relevant:
        return None
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: Sequence[str], relevant: Set[str], k: int) -> float:
    """Share of the top ``k`` that is relevant (positions past the list's end count as misses)."""
    if k <= 0:
        raise ValueError("k must be positive")
    return len(set(ranked[:k]) & relevant) / k


def ndcg_at_k(ranked: Sequence[str], gains: Mapping[str, float], k: int) -> float | None:
    """Normalised discounted cumulative gain with graded relevance (e.g. the label grade).

    1.0 means the top ``k`` is in the best possible order; None when no profile has a gain.
    """
    ideal = sorted((gain for gain in gains.values() if gain > 0), reverse=True)[:k]
    if not ideal:
        return None
    actual = _dcg(gains.get(pid, 0.0) for pid in ranked[:k])
    return actual / _dcg(ideal)


def _dcg(gains: Iterable[float]) -> float:
    return sum((2**gain - 1) / math.log2(position + 2) for position, gain in enumerate(gains))
