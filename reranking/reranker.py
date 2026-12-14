"""Compatibility wrapper delegating MedCPT cross-encoder reranking to `medisphere_evidence.reranking`."""

from medisphere_evidence.reranking.reranker import (
    MODEL_NAME,
    CrossEncoderReranker,
    load_reranker,
    rerank_candidates,
)

__all__ = [
    "MODEL_NAME",
    "CrossEncoderReranker",
    "load_reranker",
    "rerank_candidates",
]
