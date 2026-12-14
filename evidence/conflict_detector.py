"""Compatibility wrapper delegating conflict detection to medisphere_evidence."""

from medisphere_evidence.conflict import (
    CLINICAL_STOPWORDS,
    FAVORABLE_PATTERNS,
    LONG_TERM_PATTERNS,
    OUTCOME_PATTERNS,
    POPULATION_PATTERNS,
    SHORT_TERM_PATTERNS,
    TREND_PATTERNS,
    UNFAVORABLE_PATTERNS,
    ClinicalConflictDetector,
    ClinicalPolarity,
    ConflictAssessment,
    DurationTier,
    OutcomeCategory,
    PaperProfile,
    PopulationTier,
    detect_evidence_conflict,
)

__all__ = [
    "CLINICAL_STOPWORDS",
    "ClinicalConflictDetector",
    "ClinicalPolarity",
    "ConflictAssessment",
    "DurationTier",
    "FAVORABLE_PATTERNS",
    "LONG_TERM_PATTERNS",
    "OUTCOME_PATTERNS",
    "POPULATION_PATTERNS",
    "PopulationTier",
    "SHORT_TERM_PATTERNS",
    "TREND_PATTERNS",
    "UNFAVORABLE_PATTERNS",
    "detect_evidence_conflict",
]
