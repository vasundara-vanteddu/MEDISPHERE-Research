"""Compatibility wrapper delegating applicability classification to medisphere_evidence."""

from medisphere_evidence.applicability import (
    ANIMAL_PATTERNS,
    HUMAN_PATTERNS,
    IN_VITRO_PATTERNS,
    RULESET_VERSION,
    ApplicabilityPopulation,
    EvidenceApplicability,
    ExperimentalSetting,
    HumanSubjectStatus,
    StructuredApplicability,
    assess_evidence_applicability,
    classify_evidence_applicability,
)

__all__ = [
    "ANIMAL_PATTERNS",
    "ApplicabilityPopulation",
    "EvidenceApplicability",
    "ExperimentalSetting",
    "HUMAN_PATTERNS",
    "HumanSubjectStatus",
    "IN_VITRO_PATTERNS",
    "RULESET_VERSION",
    "StructuredApplicability",
    "assess_evidence_applicability",
    "classify_evidence_applicability",
]
