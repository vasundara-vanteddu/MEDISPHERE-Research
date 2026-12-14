"""Compatibility wrapper delegating hybrid RRF retrieval to `medisphere_evidence.retrieval.hybrid`."""

from medisphere_evidence.retrieval.hybrid import hybrid_retrieve

__all__ = ["hybrid_retrieve"]
