"""
MEDISPHERE — Claim-Level Evidence Intelligence

Extracts structured clinical claims sequentially from top-ranked verified papers
and compares claims across different studies.
"""

from itertools import combinations

from evidence.claim_extractor import extract_claims
from evidence.claim_comparator import compare_claims, normalize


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


def analyze_claim_evidence(evidence_results, max_documents=3):
    """
    Extract and compare claims from the top verified documents.

    Extraction runs sequentially to stay within ~6 GB GPU VRAM constraints.
    This analysis supplements, but does not replace, the tri-state gate.
    """

    documents = evidence_results[:max_documents]

    extracted_claims = []
    extraction_status = []
    seen_paper_claims = set()

    # 1. Extract claims sequentially from each selected paper.
    for doc in documents:
        pmid = str(doc.get("pmid", ""))
        title = doc.get("title", "")
        abstract = doc.get("abstract", "")

        if not title or not abstract:
            extraction_status.append({
                "pmid": pmid,
                "status": "skipped",
                "reason": "Missing title or abstract."
            })
            continue

        result = extract_claims(
            title=title,
            abstract=abstract,
            pmid=pmid,
            max_tokens=850,
            timeout=90
        )

        extraction_status.append({
            "pmid": pmid,
            "status": result.get("status"),
            "error": result.get("error")
        })

        if result.get("status") != "success":
            continue

        # Preserve source provenance and avoid duplicate claims within the same paper.
        for claim in result.get("claims", []):
            if not isinstance(claim, dict):
                continue

            sig = (pmid, _claim_signature(claim))
            if sig in seen_paper_claims:
                continue
            seen_paper_claims.add(sig)

            sourced_claim = dict(claim)
            sourced_claim["source_pmid"] = pmid
            sourced_claim["source_title"] = title

            extracted_claims.append(sourced_claim)

    # 2. Compare claims across different papers, avoiding duplicate comparisons.
    comparisons = []
    seen_pair_keys = set()

    for claim_a, claim_b in combinations(extracted_claims, 2):

        # Never compare two claims from the same paper.
        if claim_a["source_pmid"] == claim_b["source_pmid"]:
            continue

        # Canonical undirected pair key prevents redundant duplicate comparison rows.
        sig_a = (claim_a["source_pmid"], _claim_signature(claim_a))
        sig_b = (claim_b["source_pmid"], _claim_signature(claim_b))
        pair_key = tuple(sorted((sig_a, sig_b), key=lambda x: str(x)))
        if pair_key in seen_pair_keys:
            continue
        seen_pair_keys.add(pair_key)

        comparison = compare_claims(claim_a, claim_b)

        comparisons.append({
            "source_a": {
                "pmid": claim_a["source_pmid"],
                "title": claim_a["source_title"]
            },
            "source_b": {
                "pmid": claim_b["source_pmid"],
                "title": claim_b["source_title"]
            },
            "claim_a": claim_a,
            "claim_b": claim_b,
            "comparison": comparison
        })

    return {
        "status": "success",
        "documents_analyzed": len(documents),
        "claims_extracted": len(extracted_claims),
        "claims": extracted_claims,
        "comparisons": comparisons,
        "extraction_status": extraction_status
    }
