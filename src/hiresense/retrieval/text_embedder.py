"""Turning text into vectors whose closeness reflects closeness of meaning.

``TextEmbedder`` is the interface; there are two implementations:
- ``FastEmbedEmbedder``: a small pretrained sentence model (all-MiniLM-L6-v2 by default),
  run locally on CPU through fastembed. Downloaded once (~90 MB), no credentials.
- ``HashingEmbedder``: a deterministic bag-of-words vector. It understands no meaning, but
  needs no download, so tests and offline machines still run. Used as an explicit fallback.

Vectors are L2-normalised, so a dot product is the cosine similarity.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt

from hiresense.retrieval.text_tokenizer import SearchTokenizer

logger = logging.getLogger(__name__)

Vectors = npt.NDArray[np.float32]  # shape (n, dimension), rows L2-normalised


class TextEmbedder(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> Vectors: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str, cache_dir: Path) -> None:
        from fastembed import TextEmbedding  # imported here: loading it is slow

        self._model_name = model_name
        self._model = TextEmbedding(model_name, cache_dir=str(cache_dir))
        self._dimension = len(next(iter(self._model.embed(["dimension probe"]))))

    @property
    def name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        vectors = np.asarray(list(self._model.embed(list(texts))), dtype=np.float32)
        return _normalise(vectors)


class HashingEmbedder:
    """Each token is hashed to one of ``dimension`` slots; the vector counts tokens per slot."""

    def __init__(self, tokenizer: SearchTokenizer, dimension: int = 512) -> None:
        self._tokenizer = tokenizer
        self._dimension = dimension

    @property
    def name(self) -> str:
        return f"hashing-{self._dimension}"

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> Vectors:
        vectors = np.zeros((len(texts), self._dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in self._tokenizer.tokenize(text):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                vectors[row, int.from_bytes(digest, "little") % self._dimension] += 1.0
        return _normalise(vectors)


HASHING_EMBEDDER: Final = "hashing"  # EMBEDDING_MODEL value that selects the fallback


def create_embedder(
    model_name: str, cache_dir: Path, tokenizer: SearchTokenizer, *, allow_fallback: bool = True
) -> TextEmbedder:
    """The pretrained model if it can be loaded; otherwise, if allowed, the hashing fallback.

    The fallback is logged loudly and visible in ``embedder.name``, because results from it
    are keyword-like and must not be mistaken for semantic search.
    """
    if model_name == HASHING_EMBEDDER:  # chosen on purpose: no download (tests, quick demos)
        return HashingEmbedder(tokenizer)
    try:
        return FastEmbedEmbedder(model_name, cache_dir)
    except Exception as error:  # download or runtime failure: any cause means "unavailable"
        if not allow_fallback:
            raise
        logger.warning(
            "embedding model %s unavailable (%s); using hashing fallback", model_name, error
        )
        return HashingEmbedder(tokenizer)


def _normalise(vectors: Vectors) -> Vectors:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # an empty text stays the zero vector
    return (vectors / norms).astype(np.float32)
