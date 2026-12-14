"""
Shared telemetry serializer translating `TriStateGateResult` and retrieval
candidates into strict JSON-safe `QueryResponse` telemetry fields.
"""

from typing import Any, Dict, List, Sequence

from medisphere_evidence.gate import TriStateGateResult
from medisphere_evidence.schemas import _sanitize_json_value


def extract_gate_telemetry(
    gate_result: TriStateGateResult,
    retrieval_breakdown: Sequence[Dict[str, Any]] = (),
    *,
    score_scale: str = "normalized",
) -> Dict[str, Any]:
    """Build backward-compatible optional telemetry fields from gate & retrieval outputs."""
    summary = gate_result.to_dict()
    uncertainty = summary.get("uncertainty") or {}
    eligibility_records = list(summary.get("eligibility_records") or [])

    eligibility_counts = {
        "retrieved": int(summary.get("retrieved_count", 0)),
        "invalid": int(summary.get("invalid_count", 0)),
        "quarantined": int(summary.get("quarantined_count", 0)),
        "valid": int(summary.get("valid_count", 0)),
        "eligible": int(summary.get("eligible_count", 0)),
        "ineligible": int(summary.get("ineligible_count", 0)),
        "quorum": int(summary.get("quorum_count", 0)),
        "verified": int(summary.get("verified_count", 0)),
    }

    per_source_applicability: List[Dict[str, Any]] = []
    per_source_provenance: List[Dict[str, Any]] = []
    retracted_sources: List[str] = []
    eoc_sources: List[str] = []

    for rec in eligibility_records:
        sid = str(rec.get("source_id") or "")
        app_res = rec.get("applicability_result") or {}
        val_res = rec.get("validity_result") or {}
        quar_res = rec.get("quarantine_result") or {}
        per_source_applicability.append(
            {
                "source_id": sid,
                "status": rec.get("status"),
                "population": app_res.get("population"),
                "experimental_setting": app_res.get("experimental_setting"),
                "human_subject_status": app_res.get("human_subject_status"),
                "legacy_tier": app_res.get("legacy_tier"),
                "evidence_scope": app_res.get("evidence_scope"),
                "uncertainty_tier": app_res.get("uncertainty_tier"),
                "is_inferred": app_res.get("is_inferred"),
            }
        )
        is_retracted = bool(quar_res.get("is_retracted"))
        has_eoc = bool(quar_res.get("expression_of_concern"))
        if is_retracted:
            retracted_sources.append(sid)
        if has_eoc:
            eoc_sources.append(sid)
        per_source_provenance.append(
            {
                "source_id": sid,
                "status": rec.get("status"),
                "publication_year": val_res.get("publication_year"),
                "year_verified": val_res.get("year_verified"),
                "study_type": val_res.get("study_type"),
                "validity_weight": val_res.get("validity_weight"),
                "metadata_source": val_res.get("metadata_source"),
                "is_retracted": is_retracted,
                "expression_of_concern": has_eoc,
                "retraction_verified": quar_res.get("retraction_verified"),
                "retraction_source": quar_res.get("retraction_source"),
            }
        )

    applicability = {
        "enforcement_mode": uncertainty.get("applicability_enforcement_mode"),
        "non_human_evidence_sources": list(uncertainty.get("non_human_evidence_sources") or []),
        "human_derived_material_sources": list(uncertainty.get("human_derived_material_sources") or []),
        "human_secondary_data_sources": list(uncertainty.get("human_secondary_data_sources") or []),
        "unknown_applicability_sources": list(uncertainty.get("unknown_applicability_sources") or []),
        "conflicting_applicability_sources": list(uncertainty.get("conflicting_applicability_sources") or []),
        "sources": per_source_applicability,
    }

    provenance = {
        "verified_source_ids": list(summary.get("verified_source_ids") or []),
        "quarantined_source_ids": list(summary.get("quarantined_source_ids") or []),
        "retracted_source_ids": retracted_sources,
        "expression_of_concern_source_ids": eoc_sources,
        "unverified_retraction_sources": list(uncertainty.get("unverified_retraction_sources") or []),
        "unknown_date_sources": list(uncertainty.get("unknown_date_sources") or []),
        "sources": per_source_provenance,
    }

    return _sanitize_json_value(
        {
            "reason_codes": list(summary.get("reason_codes") or []),
            "eligibility_counts": eligibility_counts,
            "eligibility_records": eligibility_records,
            "uncertainty": uncertainty,
            "decision_trace": list(summary.get("trace") or []),
            "retrieval_breakdown": list(retrieval_breakdown),
            "score_scale": str(score_scale),
            "applicability": applicability,
            "provenance": provenance,
        }
    )


def format_calibration_note(reason_codes: Sequence[str]) -> str:
    """Clarify fail-closed HIGH-risk behavior without conflating scores with probabilities."""
    if "HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED" in reason_codes or "MISSING_CALIBRATION_CONTRACT" in reason_codes:
        return (
            " High-risk clinical queries fail closed when retrieval scores lack a "
            "validated ScoreContract (uncalibrated relevance scores are not clinical probabilities)."
        )
    return ""
