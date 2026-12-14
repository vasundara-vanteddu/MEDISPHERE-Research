"""Compatibility wrapper delegating query risk classification to medisphere_evidence."""

from medisphere_evidence.risk import (
    HIGH_RISK_PATTERNS,
    LOW_RISK_PATTERNS,
    MEDIUM_RISK_PATTERNS,
    RiskAssessment,
    RiskLevel,
    RuleBasedRiskClassifier,
    classify_query_risk,
)

__all__ = [
    "HIGH_RISK_PATTERNS",
    "LOW_RISK_PATTERNS",
    "MEDIUM_RISK_PATTERNS",
    "RiskAssessment",
    "RiskLevel",
    "RuleBasedRiskClassifier",
    "classify_query_risk",
]
