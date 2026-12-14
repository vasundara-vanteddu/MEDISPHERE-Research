"""Compatibility wrapper delegating RRF fusion to `medisphere_evidence`."""

from medisphere_evidence.retrieval.rrf import reciprocal_rank_fusion

__all__ = ["reciprocal_rank_fusion"]
