"""Compatibility wrapper delegating the tri-state evidence gate to medisphere_evidence."""

from medisphere_evidence.config import (
    ApplicabilityEnforcementMode,
    ApplicabilityPolicyConfig,
    GateConfig,
    RiskThresholds,
    RiskTierApplicabilityPolicy,
)
from medisphere_evidence.gate import (
    DEFAULT_RISK_THRESHOLDS,
    GateDecision,
    TriStateEvidenceGate,
    TriStateGateResult,
    evaluate_tri_state_gate,
    shadow_mode_comparison,
)
from medisphere_evidence.reason_codes import ReasonCode
from medisphere_evidence.schemas import EligibilityStatus

__all__ = [
    "ApplicabilityEnforcementMode",
    "ApplicabilityPolicyConfig",
    "DEFAULT_RISK_THRESHOLDS",
    "EligibilityStatus",
    "GateConfig",
    "GateDecision",
    "ReasonCode",
    "RiskThresholds",
    "RiskTierApplicabilityPolicy",
    "TriStateEvidenceGate",
    "TriStateGateResult",
    "evaluate_tri_state_gate",
    "shadow_mode_comparison",
]
