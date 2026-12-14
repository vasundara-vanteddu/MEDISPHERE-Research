"""Compatibility wrapper delegating BM25 helpers to `medisphere_evidence.retrieval.bm25`."""

import pickle

import numpy as np

from medisphere_evidence.retrieval.bm25 import (
    BM25Retriever,
    build_bm25_index as _toolkit_build_bm25_index,
    bm25_search as _toolkit_bm25_search,
    tokenize,
)


def build_bm25_index(corpus):
    """Build a BM25 index using `medisphere_evidence.retrieval.bm25`."""
    return _toolkit_build_bm25_index(corpus, backend="rank_bm25")


def bm25_search(bm25, query, top_k=10):
    """Retrieve top-k corpus indices via `medisphere_evidence.retrieval.bm25`."""
    return np.asarray(_toolkit_bm25_search(bm25, query, top_k=top_k), dtype=int)


def save_bm25_index(bm25, path):
    """Persist legacy pickled BM25 object cleanly."""
    with open(path, "wb") as f:
        pickle.dump(bm25, f)


def load_bm25_index(path):
    """Load legacy pickled BM25 object cleanly."""
    with open(path, "rb") as f:
        return pickle.load(f)


__all__ = [
    "BM25Retriever",
    "tokenize",
    "build_bm25_index",
    "bm25_search",
    "save_bm25_index",
    "load_bm25_index",
]
