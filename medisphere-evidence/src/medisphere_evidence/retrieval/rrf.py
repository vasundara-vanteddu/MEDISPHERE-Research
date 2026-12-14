"""
Reciprocal Rank Fusion (RRF) for medisphere-evidence.

Extracted from MediRAG-Trust (`retrieval/hybrid_rrf.py`), pure Python stdlib.
Supports fusion over generic document IDs, corpus indices, `(id, score)` tuples,
or `RetrievedDocument` / `EvidenceItem` sequences.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple


def _extract_item_id(entry: Any) -> Any:
    if hasattr(entry, "doc_id"):
        return entry.doc_id
    if hasattr(entry, "source_id"):
        return entry.source_id
    if isinstance(entry, (tuple, list)) and len(entry) >= 1:
        return entry[0]
    return entry


def reciprocal_rank_fusion(
    rank_lists: Sequence[Sequence[Any]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> List[Tuple[Any, float]]:
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion:
      score(d) = sum_i weight_i / (k + rank_i(d))

    Preserves deterministic tie-breaking by descending RRF score then string ID.
    """
    if k < 0:
        raise ValueError(f"RRF smoothing constant k must be >= 0; got {k}.")
    if weights is not None and len(weights) != len(rank_lists):
        raise ValueError("weights length must match rank_lists length.")

    rrf_scores: Dict[Any, float] = {}
    for list_idx, ranked_list in enumerate(rank_lists):
        w = float(weights[list_idx]) if weights is not None else 1.0
        seen_in_list = set()
        for rank, raw_entry in enumerate(ranked_list, start=1):
            doc_key = _extract_item_id(raw_entry)
            if doc_key in seen_in_list:
                continue
            seen_in_list.add(doc_key)
            rrf_scores[doc_key] = rrf_scores.get(doc_key, 0.0) + w / (k + rank)

    return sorted(
        rrf_scores.items(),
        key=lambda item: (-item[1], str(item[0])),
    )
