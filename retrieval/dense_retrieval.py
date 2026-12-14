"""Compatibility wrapper delegating dense MedCPT search to `medisphere_evidence.retrieval.dense`."""

from medisphere_evidence.retrieval.dense import (
    dense_search,
    encode_query,
)

__all__ = ["encode_query", "dense_search"]
