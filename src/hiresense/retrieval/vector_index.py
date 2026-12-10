"""Nearest-neighbour search over embedding vectors, behind one interface.

- ``FlatVectorIndex`` compares the query with every vector: exact, and at a few thousand
  vectors also the fastest option. The default.
- ``HnswVectorIndex`` walks a navigable graph: approximate (may miss a true neighbour), but
  sub-linear, so it is what 10 million profiles would need. Switchable with
  ``VECTOR_INDEX=hnsw`` to show the trade-off; ``ef_search`` trades speed for recall.

Both use inner product on L2-normalised vectors, which equals cosine similarity.
This is the only module that imports faiss.
"""

from __future__ import annotations

from typing import Protocol

import faiss
import numpy as np
import numpy.typing as npt

from hiresense.retrieval.text_embedder import Vectors
from hiresense.settings import VectorIndexKind

Positions = npt.NDArray[np.int64]  # -1 marks "no result" in a slot
Similarities = npt.NDArray[np.float32]


class VectorIndex(Protocol):
    @property
    def size(self) -> int: ...

    def add(self, vectors: Vectors) -> None: ...

    def search(self, queries: Vectors, limit: int) -> tuple[Similarities, Positions]:
        """For each query row: the ``limit`` most similar stored vectors, best first."""
        ...


class _FaissVectorIndex:
    def __init__(self, index: faiss.Index) -> None:
        self._index = index

    @property
    def size(self) -> int:
        return int(self._index.ntotal)

    def add(self, vectors: Vectors) -> None:
        if len(vectors):
            self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, queries: Vectors, limit: int) -> tuple[Similarities, Positions]:
        k = min(limit, self.size)
        if k == 0 or len(queries) == 0:
            empty = (len(queries), 0)
            return np.zeros(empty, dtype=np.float32), np.zeros(empty, dtype=np.int64)
        similarities, positions = self._index.search(
            np.ascontiguousarray(queries, dtype=np.float32), k
        )
        return similarities.astype(np.float32), positions.astype(np.int64)


class FlatVectorIndex(_FaissVectorIndex):
    def __init__(self, dimension: int) -> None:
        super().__init__(faiss.IndexFlatIP(dimension))


class HnswVectorIndex(_FaissVectorIndex):
    def __init__(self, dimension: int, neighbours: int = 32, ef_search: int = 64) -> None:
        index = faiss.IndexHNSWFlat(dimension, neighbours, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = ef_search
        super().__init__(index)


def create_vector_index(kind: VectorIndexKind, dimension: int) -> VectorIndex:
    if kind is VectorIndexKind.HNSW:
        return HnswVectorIndex(dimension)
    return FlatVectorIndex(dimension)
