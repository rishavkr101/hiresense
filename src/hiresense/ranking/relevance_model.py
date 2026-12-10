"""Scoring how well a passage shows what a query asks for, by meaning rather than words.

``RelevanceModel`` is the interface. ``CrossEncoderRelevance`` implements it with a small
pretrained cross-encoder (ms-marco-MiniLM-L-6-v2 by default), run locally on CPU through
fastembed: downloaded once (~80 MB), no credentials, no cost per call.

A cross-encoder reads the query and the passage *together*, so it can tell that "carried the
pager... restored service... wrote up the root cause" shows incident handling even though no
word is shared. An embedding model compares two separately made vectors and misses this
(``docs/DECISIONS.md``, D14). It is trained on a large set of real search queries and
passages (MS MARCO), not on our labels, so nothing here is tuned to our small dataset.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Protocol

logger = logging.getLogger(__name__)


class RelevanceModel(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance per passage, in [0, 1], in the passages' order."""
        ...


class CrossEncoderRelevance:
    def __init__(self, model_name: str, cache_dir: Path) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # slow import

        self._model_name = model_name
        self._model = TextCrossEncoder(model_name, cache_dir=str(cache_dir))

    @property
    def name(self) -> str:
        return self._model_name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        return [_sigmoid(logit) for logit in self._model.rerank(query, list(passages))]


NO_RERANKER: Final = "none"  # RERANKER_MODEL value that turns the cross-encoder off


def create_relevance_model(
    model_name: str, cache_dir: Path, *, allow_fallback: bool = True
) -> RelevanceModel | None:
    """The cross-encoder, or ``None`` when it can't be loaded and a fallback is allowed.

    The only expected failure is a first run with no network (the model isn't cached yet).
    Callers treat ``None`` as "keep the retrieval order", so the system still works.
    ``RERANKER_MODEL=none`` chooses that on purpose (tests, quick demos: no download).
    """
    if model_name == NO_RERANKER:
        return None
    try:
        return CrossEncoderRelevance(model_name, cache_dir)
    except Exception:
        if not allow_fallback:
            raise
        logger.warning(
            "cross-encoder %s unavailable; candidates keep their retrieval order",
            model_name,
            exc_info=True,
        )
        return None


def _sigmoid(logit: float) -> float:
    return 1.0 / (1.0 + math.exp(-logit))
