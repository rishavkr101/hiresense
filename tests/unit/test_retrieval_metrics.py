from __future__ import annotations

import pytest

from hiresense.evaluation import ndcg_at_k, precision_at_k, recall_at_k

RANKED = ["A", "B", "C", "D"]


def test_recall_counts_relevant_found_in_top_k() -> None:
    assert recall_at_k(RANKED, {"A", "D", "Z"}, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RANKED, {"A", "D", "Z"}, 4) == pytest.approx(2 / 3)


def test_recall_is_undefined_without_relevant_items() -> None:
    assert recall_at_k(RANKED, set(), 10) is None


def test_precision_counts_missing_positions_as_misses() -> None:
    assert precision_at_k(RANKED, {"A", "B"}, 2) == 1.0
    assert precision_at_k(RANKED, {"A"}, 10) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="positive"):
        precision_at_k(RANKED, {"A"}, 0)


def test_ndcg_is_one_for_ideal_order_and_lower_otherwise() -> None:
    gains = {"A": 3.0, "B": 1.0, "C": 0.0}
    assert ndcg_at_k(["A", "B", "C"], gains, 3) == pytest.approx(1.0)
    worse = ndcg_at_k(["B", "A", "C"], gains, 3)
    assert worse is not None
    assert 0 < worse < 1


def test_ndcg_is_undefined_without_gains() -> None:
    assert ndcg_at_k(RANKED, {"A": 0.0}, 3) is None
