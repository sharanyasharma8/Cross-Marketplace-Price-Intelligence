"""Build a dense index from an externally supplied offer encoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Callable

from product_resolution.retrieval.dense_index import DenseIndex


def build_embedding_index(
    offers: Sequence[Any],
    encoder: Callable[[Sequence[Any]], Any],
    use_faiss: bool = True,
    approximate: bool = False,
) -> DenseIndex:
    """Encode offers once and index vectors without implementing an encoder model."""
    embeddings = encoder(offers)
    return DenseIndex(use_faiss=use_faiss, approximate=approximate).fit(offers, embeddings)
