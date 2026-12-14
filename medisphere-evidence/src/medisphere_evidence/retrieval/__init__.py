"""
Reusable Biomedical Retrieval Modules for medisphere-evidence.

Provides pure-Python zero-dependency BM25, dense cosine retrieval, RRF, and
Hybrid RRF orchestration, alongside lazy optional adapters for `rank_bm25`,
`faiss`, and `ncbi/MedCPT-*` HuggingFace models.
"""

from medisphere_evidence.retrieval.bm25 import (
    BM25Retriever,
    PureOkapiBM25,
    bm25_search,
    build_bm25_index,
    tokenize,
)
from medisphere_evidence.retrieval.dense import (
    CallableTextEncoder,
    DenseRetriever,
    MedCPTEncoder,
    TfidfDenseEncoder,
    dense_search,
    encode_query,
)
from medisphere_evidence.retrieval.hybrid import HybridRetriever, hybrid_retrieve
from medisphere_evidence.retrieval.rrf import reciprocal_rank_fusion
from medisphere_evidence.retrieval.types import RetrievedDocument

__all__ = [
    "BM25Retriever",
    "CallableTextEncoder",
    "DenseRetriever",
    "HybridRetriever",
    "MedCPTEncoder",
    "PureOkapiBM25",
    "RetrievedDocument",
    "TfidfDenseEncoder",
    "bm25_search",
    "build_bm25_index",
    "dense_search",
    "encode_query",
    "hybrid_retrieve",
    "reciprocal_rank_fusion",
    "tokenize",
]
