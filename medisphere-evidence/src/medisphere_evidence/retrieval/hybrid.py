"""
Hybrid Retrieval combining Sparse + Dense search via Reciprocal Rank Fusion (RRF).

Generalized from MediRAG-Trust (`retrieval/interface.py`). Pure Python stdlib.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from medisphere_evidence.config import ScoreScale
from medisphere_evidence.ingestion import BiomedicalDocument, normalize_document
from medisphere_evidence.retrieval.rrf import reciprocal_rank_fusion
from medisphere_evidence.retrieval.types import RetrievedDocument


def _normalize_candidate_item(raw: Any, rank: int, default_retriever: str) -> RetrievedDocument:
    if isinstance(raw, RetrievedDocument):
        return RetrievedDocument(
            doc_id=raw.doc_id,
            score=float(raw.score),
            score_scale=raw.score_scale,
            document=raw.document,
            rank=rank,
            retriever_name=raw.retriever_name or default_retriever,
            metadata=dict(raw.metadata),
        )
    doc: BiomedicalDocument = normalize_document(raw)
    score = float(getattr(raw, "score", raw.get("score", 0.0) if isinstance(raw, dict) else 0.0))
    scale = (
        getattr(raw, "score_scale", None)
        or (raw.get("score_scale") if isinstance(raw, dict) else None)
        or ScoreScale.NORMALIZED.value
    )
    return RetrievedDocument(
        doc_id=doc.doc_id,
        score=score,
        score_scale=str(scale),
        document=doc,
        rank=rank,
        retriever_name=default_retriever,
    )


class HybridRetriever:
    """
    Combines any `sparse_retriever` and/or `dense_retriever` via RRF.

    Supports both injected custom retrievers (satisfying `Retriever` Protocol)
    and built-in `BM25Retriever` / `DenseRetriever` instances.
    """

    def __init__(
        self,
        *,
        sparse_retriever: Optional[Any] = None,
        dense_retriever: Optional[Any] = None,
        additional_retrievers: Optional[Sequence[Any]] = None,
        rrf_k: int = 60,
        weights: Optional[Sequence[float]] = None,
        score_scale: str = ScoreScale.NORMALIZED.value,
    ) -> None:
        retrievers: List[Tuple[str, Any]] = []
        if sparse_retriever is not None:
            retrievers.append(("sparse", sparse_retriever))
        if dense_retriever is not None:
            retrievers.append(("dense", dense_retriever))
        if additional_retrievers:
            for idx, r in enumerate(additional_retrievers):
                retrievers.append((f"retriever_{idx}", r))
        if not retrievers:
            raise ValueError("HybridRetriever requires at least one retriever.")

        self.retrievers = retrievers
        self.rrf_k = int(rrf_k)
        self.weights = list(weights) if weights is not None else None
        self.score_scale = str(score_scale)

    def retrieve(self, query: str, top_k: int = 10, *, per_retriever_k: Optional[int] = None) -> List[RetrievedDocument]:
        """Run all configured retrievers and fuse rankings via RRF."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not isinstance(query, str) or not query.strip():
            return []

        fetch_k = int(per_retriever_k) if per_retriever_k is not None else max(top_k, 10)
        docs_by_id: Dict[str, RetrievedDocument] = {}
        rank_lists: List[List[str]] = []
        component_ranks: Dict[str, Dict[str, int]] = {}
        component_scores: Dict[str, Dict[str, float]] = {}

        for name, ret in self.retrievers:
            raw_list = list(ret.retrieve(query, top_k=fetch_k))
            ids_for_list: List[str] = []
            for rank_idx, entry in enumerate(raw_list, start=1):
                norm_cand = _normalize_candidate_item(entry, rank_idx, name)
                did = norm_cand.doc_id
                if not did:
                    continue
                ids_for_list.append(did)
                if did not in docs_by_id:
                    docs_by_id[did] = norm_cand
                component_ranks.setdefault(did, {})[name] = rank_idx
                component_scores.setdefault(did, {})[name] = float(norm_cand.score)
            rank_lists.append(ids_for_list)

        fused = reciprocal_rank_fusion(rank_lists, k=self.rrf_k, weights=self.weights)[:top_k]
        if not fused:
            return []

        # RRF scores lie in (0, sum(weights)/(k+1)]; normalize to [0, 1] when NORMALIZED scale is used,
        # dividing by theoretical max sum(weights) / (k + 1) so no unvalidated >1 values appear.
        total_w = sum(self.weights) if self.weights is not None else float(len(self.retrievers))
        max_possible_rrf = total_w / (self.rrf_k + 1.0) if (self.rrf_k + 1.0) > 0 else 1.0

        results: List[RetrievedDocument] = []
        for final_rank, (did, rrf_raw) in enumerate(fused, start=1):
            base_cand = docs_by_id[did]
            out_score = (
                min(1.0, max(0.0, float(rrf_raw) / max_possible_rrf))
                if self.score_scale == ScoreScale.NORMALIZED.value
                else float(rrf_raw)
            )
            merged_meta = dict(base_cand.metadata)
            merged_meta["rrf_raw_score"] = round(float(rrf_raw), 6)
            merged_meta["retriever_ranks"] = component_ranks.get(did, {})
            merged_meta["retriever_scores"] = component_scores.get(did, {})
            results.append(
                RetrievedDocument(
                    doc_id=did,
                    score=out_score,
                    score_scale=self.score_scale,
                    document=base_cand.document,
                    rank=final_rank,
                    retriever_name="hybrid_rrf",
                    metadata=merged_meta,
                )
            )
        return results


def hybrid_retrieve(
    query: str,
    bm25: Any,
    query_tokenizer: Any,
    query_model: Any,
    faiss_index: Any,
    device: str,
    candidate_k: int = 10,
    rrf_k: int = 60,
) -> List[Tuple[int, float]]:
    """Functional helper mirroring MediRAG-Trust's `retrieval.interface.hybrid_retrieve`."""
    from medisphere_evidence.retrieval.bm25 import bm25_search
    from medisphere_evidence.retrieval.dense import dense_search

    bm25_indices = list(bm25_search(bm25, query, top_k=candidate_k))
    dense_results = dense_search(
        query,
        query_tokenizer,
        query_model,
        faiss_index,
        device,
        top_k=candidate_k,
    )
    dense_indices = [idx for idx, _ in dense_results]
    return reciprocal_rank_fusion([bm25_indices, dense_indices], k=rrf_k)[:candidate_k]
