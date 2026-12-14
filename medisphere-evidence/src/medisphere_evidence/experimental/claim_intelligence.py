"""
Experimental Claim-Level Evidence Intelligence Orchestrator.

Accepts dependency-injected extractors/LLM clients and comparators so callers
never couple the evidence gate to a specific model backend.
"""

from itertools import combinations
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from medisphere_evidence.experimental.claim_comparator import compare_claims, normalize
from medisphere_evidence.experimental.claim_extractor import extract_claims
from medisphere_evidence.interfaces import ClaimLLMClient


def _claim_signature(claim):
    """Normalized structural signature for deduplicating identical claims."""
    return (
        normalize(claim.get("intervention")),
        normalize(claim.get("comparator")),
        normalize(claim.get("population")),
        normalize(claim.get("outcome")),
        str(claim.get("effect_direction") or "").strip().upper() or None,
        normalize(claim.get("timepoint")),
    )


def analyze_claim_evidence(
    evidence_results: Sequence[Any],
    max_documents: int = 3,
    *,
    llm_client: Optional[ClaimLLMClient] = None,
    endpoint_url: Optional[str] = None,
    extract_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    compare_fn: Optional[Callable[[Mapping[str, Any], Mapping[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Extract and compare claims sequentially from top verified documents.
    """
    documents = list(evidence_results)[:max_documents]
    do_extract = extract_fn or extract_claims
    do_compare = compare_fn or compare_claims

    extracted_claims = []
    extraction_status = []
    seen_paper_claims = set()

    for doc in documents:
        if hasattr(doc, "source_id") and hasattr(doc, "text") and not isinstance(doc, Mapping):
            pmid = str(doc.source_id)
            title = str(getattr(doc, "title", "") or "")
            abstract = str(getattr(doc, "text", "") or "")
        else:
            pmid = str(doc.get("source_id") or doc.get("pmid") or doc.get("id") or "")
            title = str(doc.get("title") or "")
            abstract = str(doc.get("text") or doc.get("abstract") or "")

        if not title or not abstract:
            extraction_status.append({
                "pmid": pmid,
                "status": "skipped",
                "reason": "Missing title or abstract.",
            })
            continue

        kwargs: Dict[str, Any] = {"max_tokens": 850, "timeout": 90}
        if extract_fn is None:
            if llm_client is not None:
                kwargs["llm_client"] = llm_client
            if endpoint_url is not None:
                kwargs["endpoint_url"] = endpoint_url

        result = do_extract(
            title=title,
            abstract=abstract,
            pmid=pmid,
            **kwargs,
        )

        extraction_status.append({
            "pmid": pmid,
            "status": result.get("status"),
            "error": result.get("error"),
        })

        if result.get("status") != "success":
            continue

        for claim in result.get("claims", []):
            if not isinstance(claim, dict):
                continue

            sig = (pmid, _claim_signature(claim))
            if sig in seen_paper_claims:
                continue
            seen_paper_claims.add(sig)

            sourced_claim = dict(claim)
            sourced_claim["source_pmid"] = pmid
            sourced_claim["source_id"] = pmid
            sourced_claim["source_title"] = title
            extracted_claims.append(sourced_claim)

    comparisons = []
    seen_pair_keys = set()

    for claim_a, claim_b in combinations(extracted_claims, 2):
        if claim_a["source_pmid"] == claim_b["source_pmid"]:
            continue

        sig_a = (claim_a["source_pmid"], _claim_signature(claim_a))
        sig_b = (claim_b["source_pmid"], _claim_signature(claim_b))
        pair_key = tuple(sorted((sig_a, sig_b), key=lambda x: str(x)))
        if pair_key in seen_pair_keys:
            continue
        seen_pair_keys.add(pair_key)

        comparison = do_compare(claim_a, claim_b)
        comparisons.append({
            "source_a": {
                "pmid": claim_a["source_pmid"],
                "title": claim_a["source_title"],
            },
            "source_b": {
                "pmid": claim_b["source_pmid"],
                "title": claim_b["source_title"],
            },
            "claim_a": claim_a,
            "claim_b": claim_b,
            "comparison": comparison,
        })

    return {
        "status": "success",
        "documents_analyzed": len(documents),
        "claims_extracted": len(extracted_claims),
        "claims": extracted_claims,
        "comparisons": comparisons,
        "extraction_status": extraction_status,
    }
