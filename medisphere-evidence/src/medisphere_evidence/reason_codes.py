"""
Explicit machine-readable reason codes for MEDISPHERE evidence verification.
"""

from enum import Enum


class ReasonCode(str, Enum):
    """Structured reason codes emitted during evidence gate evaluation."""

    # Decision & sufficiency outcomes
    SUFFICIENT_VERIFIED_EVIDENCE = "SUFFICIENT_VERIFIED_EVIDENCE"
    NO_EVIDENCE_SUPPLIED = "NO_EVIDENCE_SUPPLIED"
    INSUFFICIENT_QUORUM = "INSUFFICIENT_QUORUM"
    INSUFFICIENT_CUMULATIVE_VALIDITY = "INSUFFICIENT_CUMULATIVE_VALIDITY"
    BELOW_RELEVANCE_THRESHOLD = "BELOW_RELEVANCE_THRESHOLD"
    BELOW_INDIVIDUAL_VALIDITY_FLOOR = "BELOW_INDIVIDUAL_VALIDITY_FLOOR"

    # Integrity & retraction screening
    RETRACTED_SOURCE_QUARANTINED = "RETRACTED_SOURCE_QUARANTINED"
    EDITORIAL_CONCERN_QUARANTINED = "EDITORIAL_CONCERN_QUARANTINED"
    NON_FINITE_SCORE = "NON_FINITE_SCORE"
    OUT_OF_DOMAIN_SCORE = "OUT_OF_DOMAIN_SCORE"
    INVALID_SCORE = "INVALID_SCORE"
    INVALID_NORMALIZED_SCORE = "INVALID_NORMALIZED_SCORE"
    UNKNOWN_SCORE_SCALE = "UNKNOWN_SCORE_SCALE"
    INVALID_SCORE_CONTRACT = "INVALID_SCORE_CONTRACT"

    # Conflict analysis outcomes
    CLINICAL_CONFLICT_DETECTED = "CLINICAL_CONFLICT_DETECTED"
    CONFLICT_CONCORDANT_EVIDENCE = "CONFLICT_CONCORDANT_EVIDENCE"
    POPULATION_DIVERGENCE = "POPULATION_DIVERGENCE"
    OUTCOME_DIVERGENCE = "OUTCOME_DIVERGENCE"
    DURATION_DIVERGENCE = "DURATION_DIVERGENCE"
    INTERVENTION_DIVERGENCE = "INTERVENTION_DIVERGENCE"
    TREND_ONLY_EXCLUDED_FROM_CONFLICT = "TREND_ONLY_EXCLUDED_FROM_CONFLICT"
    INCOMPARABLE_EVIDENCE = "INCOMPARABLE_EVIDENCE"
    INSUFFICIENT_CONFLICT_CONTEXT = "INSUFFICIENT_CONFLICT_CONTEXT"
    HEURISTIC_CONFLICT_USED = "HEURISTIC_CONFLICT_USED"

    # Risk stratification
    HIGH_RISK_QUERY = "HIGH_RISK_QUERY"
    MEDIUM_RISK_QUERY = "MEDIUM_RISK_QUERY"
    LOW_RISK_QUERY = "LOW_RISK_QUERY"
    RISK_TIER_DOWNGRADED = "RISK_TIER_DOWNGRADED"

    # Provenance & uncertainty tracking
    UNKNOWN_PUBLICATION_YEAR = "UNKNOWN_PUBLICATION_YEAR"
    UNKNOWN_STUDY_DESIGN = "UNKNOWN_STUDY_DESIGN"
    UNVERIFIED_RETRACTION_STATUS = "UNVERIFIED_RETRACTION_STATUS"
    UNCALIBRATED_SCORE_SCALE = "UNCALIBRATED_SCORE_SCALE"
    MISSING_CALIBRATION_CONTRACT = "MISSING_CALIBRATION_CONTRACT"
    HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED = "HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED"
    VALIDATED_CALIBRATION_CONTRACT_ACCEPTED = "VALIDATED_CALIBRATION_CONTRACT_ACCEPTED"
    UNCALIBRATED_THRESHOLDS = "UNCALIBRATED_THRESHOLDS"
    MISSING_PICO_METADATA = "MISSING_PICO_METADATA"
    INCOMPLETE_SOURCE_METADATA = "INCOMPLETE_SOURCE_METADATA"
    CUSTOM_COMPONENT_INJECTED = "CUSTOM_COMPONENT_INJECTED"
    LEGACY_COMPATIBILITY_MODE = "LEGACY_COMPATIBILITY_MODE"

    # Clinical evidence applicability diagnostics (Phase 4)
    APPLICABILITY_CONFLICTING_SIGNALS = "APPLICABILITY_CONFLICTING_SIGNALS"
    HUMAN_DERIVED_MATERIAL_ONLY = "HUMAN_DERIVED_MATERIAL_ONLY"
    HUMAN_SECONDARY_DATA = "HUMAN_SECONDARY_DATA"
    UNKNOWN_APPLICABILITY = "UNKNOWN_APPLICABILITY"
    APPLICABILITY_INFERRED_FROM_TEXT = "APPLICABILITY_INFERRED_FROM_TEXT"

    # Clinical evidence applicability enforcement (Phase 5)
    APPLICABILITY_ENFORCEMENT_APPLIED = "APPLICABILITY_ENFORCEMENT_APPLIED"
    APPLICABILITY_ENFORCEMENT_DISABLED = "APPLICABILITY_ENFORCEMENT_DISABLED"
    NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK = "NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK"
    NONHUMAN_EVIDENCE_EXCLUDED_BY_POLICY = "NONHUMAN_EVIDENCE_EXCLUDED_BY_POLICY"
    NONHUMAN_EVIDENCE_PERMITTED_WITH_WARNING = "NONHUMAN_EVIDENCE_PERMITTED_WITH_WARNING"
    HUMAN_DERIVED_MATERIAL_EXCLUDED_FROM_QUORUM = "HUMAN_DERIVED_MATERIAL_EXCLUDED_FROM_QUORUM"
    HUMAN_SECONDARY_DATA_ACCEPTED_BY_POLICY = "HUMAN_SECONDARY_DATA_ACCEPTED_BY_POLICY"
    HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY = "HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY"
    MIXED_APPLICABILITY_EXCLUDED_FROM_QUORUM = "MIXED_APPLICABILITY_EXCLUDED_FROM_QUORUM"
    UNKNOWN_APPLICABILITY_EXCLUDED_FROM_QUORUM = "UNKNOWN_APPLICABILITY_EXCLUDED_FROM_QUORUM"
    INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE = "INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE"
    EXPRESSION_OF_CONCERN_EXCLUDED_FROM_QUORUM = "EXPRESSION_OF_CONCERN_EXCLUDED_FROM_QUORUM"


_REASON_DESCRIPTIONS = {
    ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE: "Verified documents satisfied quorum, cumulative validity, and consistency checks.",
    ReasonCode.NO_EVIDENCE_SUPPLIED: "No candidate evidence items were supplied for evaluation.",
    ReasonCode.INSUFFICIENT_QUORUM: "Fewer qualifying documents passed verification than required for the query risk tier.",
    ReasonCode.INSUFFICIENT_CUMULATIVE_VALIDITY: "Cumulative composite validity across qualifying documents did not meet the risk threshold.",
    ReasonCode.BELOW_RELEVANCE_THRESHOLD: "One or more candidate documents fell below the retrieval relevance threshold.",
    ReasonCode.BELOW_INDIVIDUAL_VALIDITY_FLOOR: "One or more candidate documents fell below the per-document composite validity floor.",
    ReasonCode.RETRACTED_SOURCE_QUARANTINED: "One or more documents flagged as retracted were excluded with zero validity.",
    ReasonCode.EDITORIAL_CONCERN_QUARANTINED: "One or more documents with an editorial expression of concern were excluded with zero validity.",
    ReasonCode.NON_FINITE_SCORE: "One or more candidate documents had a non-finite (NaN/Inf) retrieval score and were quarantined.",
    ReasonCode.OUT_OF_DOMAIN_SCORE: "One or more candidate documents had a retrieval score outside the declared scale's valid domain and were quarantined.",
    ReasonCode.INVALID_SCORE: "One or more candidate documents had a malformed, missing-explicit (None), or Boolean retrieval score and were quarantined.",
    ReasonCode.INVALID_NORMALIZED_SCORE: "A custom score normalizer returned a non-finite, Boolean, or out-of-[0,1] normalized score and the candidate was quarantined.",
    ReasonCode.UNKNOWN_SCORE_SCALE: "Retrieval score scale was unknown, missing, or malformed without a valid normalizer or contract.",
    ReasonCode.INVALID_SCORE_CONTRACT: "Supplied score or calibration contract failed structural consistency validation.",
    ReasonCode.CLINICAL_CONFLICT_DETECTED: "Potentially contradictory findings detected between comparable verified documents.",
    ReasonCode.CONFLICT_CONCORDANT_EVIDENCE: "No direct conflict detected across verified documents.",
    ReasonCode.POPULATION_DIVERGENCE: "Apparent disagreement dismissed due to differing patient or preclinical populations.",
    ReasonCode.OUTCOME_DIVERGENCE: "Apparent disagreement dismissed due to differing clinical vs surrogate outcomes.",
    ReasonCode.DURATION_DIVERGENCE: "Apparent disagreement dismissed due to differing follow-up horizons.",
    ReasonCode.INTERVENTION_DIVERGENCE: "Apparent disagreement dismissed due to non-overlapping interventions.",
    ReasonCode.TREND_ONLY_EXCLUDED_FROM_CONFLICT: "Non-statistically significant trend wording excluded from formal contradiction claims.",
    ReasonCode.INCOMPARABLE_EVIDENCE: "Verified studies differed across intervention, population, outcome, or follow-up horizon and were not comparable for concordance or conflict.",
    ReasonCode.INSUFFICIENT_CONFLICT_CONTEXT: "Cross-study conflict or concordance could not be established due to single-study evidence or missing/unclear comparison context.",
    ReasonCode.HEURISTIC_CONFLICT_USED: "Conflict evaluation relied on surface-text heuristic rules rather than verified structured outcomes.",
    ReasonCode.HIGH_RISK_QUERY: "Query classified as HIGH clinical risk; strict quorum and validity thresholds applied.",
    ReasonCode.MEDIUM_RISK_QUERY: "Query classified as MEDIUM clinical risk; standard quorum and validity thresholds applied.",
    ReasonCode.LOW_RISK_QUERY: "Query classified as LOW clinical risk; informational thresholds applied.",
    ReasonCode.RISK_TIER_DOWNGRADED: "Initial risk tier was downgraded by configured classifier threshold policy.",
    ReasonCode.UNKNOWN_PUBLICATION_YEAR: "At least one source lacked a verifiable publication year; treated as uncertain recency.",
    ReasonCode.UNKNOWN_STUDY_DESIGN: "At least one source lacked an identifiable study design.",
    ReasonCode.UNVERIFIED_RETRACTION_STATUS: "Retraction verification was not explicitly supplied by an authoritative external registry.",
    ReasonCode.UNCALIBRATED_SCORE_SCALE: "Retrieval scores are uncalibrated and do not represent calibrated clinical probabilities.",
    ReasonCode.MISSING_CALIBRATION_CONTRACT: "No structurally validated calibration contract backs probabilistic score interpretation.",
    ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED: "HIGH-risk ANSWER authorization blocked because retrieval scores lack a validated calibrated contract.",
    ReasonCode.VALIDATED_CALIBRATION_CONTRACT_ACCEPTED: "Structurally validated user calibration contract accepted (structural validation only; not empirical clinical validation).",
    ReasonCode.UNCALIBRATED_THRESHOLDS: "Gate thresholds are configurable research defaults and have not been clinically calibrated.",
    ReasonCode.MISSING_PICO_METADATA: "Structured PICO fields were absent or incomplete in source metadata.",
    ReasonCode.INCOMPLETE_SOURCE_METADATA: "One or more documents lacked structured bibliographic metadata.",
    ReasonCode.CUSTOM_COMPONENT_INJECTED: "One or more custom injected components participated in evaluation.",
    ReasonCode.LEGACY_COMPATIBILITY_MODE: "Legacy backward-compatibility thresholds or defaults were applied.",
    ReasonCode.APPLICABILITY_CONFLICTING_SIGNALS: "Source metadata/cache and textual study cues disagreed on evidence applicability.",
    ReasonCode.HUMAN_DERIVED_MATERIAL_ONLY: "Source evidence used human-derived cells, tissue, or organoids rather than human clinical participants.",
    ReasonCode.HUMAN_SECONDARY_DATA: "Source evidence analyzed secondary human health records or datasets rather than interventional enrollment.",
    ReasonCode.UNKNOWN_APPLICABILITY: "Insufficient reliable metadata or textual study context to determine evidence applicability.",
    ReasonCode.APPLICABILITY_INFERRED_FROM_TEXT: "Evidence applicability was inferred heuristically from title/abstract without explicit structured metadata.",
    ReasonCode.APPLICABILITY_ENFORCEMENT_APPLIED: "Configured applicability eligibility policy was actively enforced for the query risk tier.",
    ReasonCode.APPLICABILITY_ENFORCEMENT_DISABLED: "Applicability enforcement was explicitly disabled (observational-only compatibility mode).",
    ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK: "Animal, non-human cell/tissue, cell-free, or computational evidence was excluded from HIGH-risk human clinical authorization.",
    ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_BY_POLICY: "Non-human or laboratory evidence was excluded from quorum under configured tier policy.",
    ReasonCode.NONHUMAN_EVIDENCE_PERMITTED_WITH_WARNING: "Non-human, secondary, mixed, or unknown applicability evidence was permitted with explicit scope warnings.",
    ReasonCode.HUMAN_DERIVED_MATERIAL_EXCLUDED_FROM_QUORUM: "Human-derived biological material (cells, tissue, organoids) was excluded from human-participant quorum.",
    ReasonCode.HUMAN_SECONDARY_DATA_ACCEPTED_BY_POLICY: "Human secondary health-record evidence was accepted toward quorum under configured policy.",
    ReasonCode.HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY: "Human secondary health-record evidence was excluded from quorum under configured policy.",
    ReasonCode.MIXED_APPLICABILITY_EXCLUDED_FROM_QUORUM: "Mixed human/non-human or translational evidence was excluded from human-participant quorum by policy.",
    ReasonCode.UNKNOWN_APPLICABILITY_EXCLUDED_FROM_QUORUM: "Evidence with unknown or conflicting applicability was excluded from quorum under conservative policy.",
    ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE: "Eligible human clinical evidence failed to satisfy quorum or cumulative validity requirements.",
    ReasonCode.EXPRESSION_OF_CONCERN_EXCLUDED_FROM_QUORUM: "Evidence flagged with an editorial expression of concern was excluded from authorizing quorum.",
}


def describe_reason_code(code: ReasonCode) -> str:
    """Return a concise human-readable description for a ReasonCode."""
    return _REASON_DESCRIPTIONS.get(code, code.value)
