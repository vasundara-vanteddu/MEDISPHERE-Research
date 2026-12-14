"""
MEDISPHERE Compatibility Wrapper for Claim-Level Evidence Intelligence.

Preserves existing patch targets (`evidence.claim_intelligence.extract_claims` and
`evidence.claim_intelligence.compare_claims`) while delegating to `medisphere_evidence.experimental`.
"""

from evidence.claim_extractor import extract_claims
from evidence.claim_comparator import compare_claims, normalize
from medisphere_evidence.experimental.claim_intelligence import (
    _claim_signature,
    analyze_claim_evidence as _toolkit_analyze_claim_evidence,
)


def analyze_claim_evidence(evidence_results, max_documents=3):
    """Extract and compare claims sequentially using host extractor/comparator."""
    return _toolkit_analyze_claim_evidence(
        evidence_results,
        max_documents=max_documents,
        extract_fn=extract_claims,
        compare_fn=compare_claims,
    )


__all__ = [
    "_claim_signature",
    "analyze_claim_evidence",
    "compare_claims",
    "extract_claims",
    "normalize",
]
