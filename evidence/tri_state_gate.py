"""
Risk-Aware, Validity-Weighted, Tri-State Evidence Gate for MEDISPHERE.

Evaluates retrieved and reranked biomedical evidence to produce one of three states:
1. ANSWER  - Retrieved research provides sufficient reliable evidence.
2. CONFLICT - Strong retrieved research papers disagree on the same clinical question.
3. ABSTAIN  - There is insufficient reliable evidence to answer safely.

Preserves the existing binary gate as a baseline and includes a shadow-mode comparison.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Dict, List, Optional, Tuple, Any

from evidence.risk_classifier import (
    classify_query_risk,
    RiskAssessment,
    RiskLevel,
    RuleBasedRiskClassifier,
)
from evidence.metadata_extractor import (
    extract_document_metadata,
    DocumentMetadata,
    MetadataConfig,
    MetadataExtractor,
)
from evidence.conflict_detector import (
    detect_evidence_conflict,
    ClinicalConflictDetector,
    ConflictAssessment,
)


class GateDecision(str, Enum):
    ANSWER = "ANSWER"
    CONFLICT = "CONFLICT"
    ABSTAIN = "ABSTAIN"


@dataclass
class RiskThresholds:
    """
    Threshold settings for a specific clinical risk tier.
    Configurable for empirical calibration.
    """
    min_score: float             # Minimum cross-encoder relevance logit
    min_quorum: int              # Minimum number of qualifying documents
    min_cumulative_validity: float  # Minimum sum of composite validity weights
    min_paper_validity: float    # Minimum validity weight for individual papers


DEFAULT_RISK_THRESHOLDS: Dict[RiskLevel, RiskThresholds] = {
    RiskLevel.HIGH: RiskThresholds(
        min_score=6.0,
        min_quorum=2,
        min_cumulative_validity=0.80,
        min_paper_validity=0.25,
    ),
    RiskLevel.MEDIUM: RiskThresholds(
        min_score=5.0,           # Matches existing baseline threshold
        min_quorum=2,           # Matches existing baseline quorum
        min_cumulative_validity=0.55,
        min_paper_validity=0.20,
    ),
    RiskLevel.LOW: RiskThresholds(
        min_score=4.0,           # Relaxed for non-critical informational queries
        min_quorum=1,           # Single authoritative review/study can suffice
        min_cumulative_validity=0.25,
        min_paper_validity=0.15,
    ),
}


@dataclass
class TriStateGateResult:
    decision: GateDecision
    risk_level: RiskLevel
    risk_assessment: RiskAssessment
    cumulative_validity: float
    verified_evidence: List[dict]
    quarantined_evidence: List[dict]
    conflict_assessment: ConflictAssessment
    reason: str
    legacy_gate_accepted: bool
    mechanistic_evidence: List[dict] = field(default_factory=list)
    uncertain_evidence: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "decision": self.decision.value,
            "risk_level": self.risk_level.value,
            "cumulative_validity": round(self.cumulative_validity, 3),
            "verified_count": len(self.verified_evidence),
            "quarantined_count": len(self.quarantined_evidence),
            "has_conflict": self.conflict_assessment.has_conflict,
            "conflict_summary": self.conflict_assessment.conflict_summary,
            "reason": self.reason,
            "legacy_gate_accepted": self.legacy_gate_accepted,
            "verified_pmids": [d.get("pmid") for d in self.verified_evidence],
            "mechanistic_count": len(self.mechanistic_evidence),
            "uncertain_count": len(self.uncertain_evidence),
        }
class TriStateEvidenceGate:
    """
    Orchestrates risk assessment, metadata-based validity weighting,
    quorum checks, and clinical contradiction detection.
    """
    def __init__(
        self,
        risk_thresholds: Optional[Dict[RiskLevel, RiskThresholds]] = None,
        risk_classifier: Optional[RuleBasedRiskClassifier] = None,
        metadata_extractor: Optional[MetadataExtractor] = None,
        conflict_detector: Optional[ClinicalConflictDetector] = None,
    ):
        self.thresholds = risk_thresholds or dict(DEFAULT_RISK_THRESHOLDS)
        self.risk_classifier = risk_classifier or RuleBasedRiskClassifier()
        self.metadata_extractor = metadata_extractor or MetadataExtractor()
        self.conflict_detector = conflict_detector or ClinicalConflictDetector()

    def sigmoid_relevance(self, score: float, midpoint: float = 5.0, scale: float = 0.5) -> float:
        """
        Smooth non-linear transformation of cross-encoder logit into [0, 1].
        """
        try:
            return 1.0 / (1.0 + math.exp(-scale * (score - midpoint)))
        except OverflowError:
            return 0.0 if score < midpoint else 1.0

    def evaluate_legacy_baseline(
        self,
        reranked_results: List[dict],
        threshold: float = 5.0,
        min_evidence: int = 2,
    ) -> bool:
        """
        Legacy gate evaluation from evidence/verification.py.
        Returns True if ACCEPT, False if ABSTAIN.
        """
        verified = [r for r in reranked_results if r.get("score", 0.0) >= threshold]
        return len(verified) >= min_evidence

    def evaluate(
        self,
        query: str,
        reranked_results: List[dict],
    ) -> TriStateGateResult:
        """
        Execute full tri-state evidence verification.
        """
        # 1. Baseline legacy gate evaluation for comparison
        legacy_accepted = self.evaluate_legacy_baseline(reranked_results)

        # 2. Risk classification of query
        risk_assessment = self.risk_classifier.classify(query)
        risk_level = risk_assessment.level
        tier_thresholds = self.thresholds.get(
            risk_level, self.thresholds[RiskLevel.MEDIUM]
        )
        # 3. Validity weighting of each retrieved candidate
        verified_candidates: List[dict] = []
        quarantined_candidates: List[dict] = []

        for cand in reranked_results:
            cand_copy = dict(cand)
            meta = self.metadata_extractor.extract(cand_copy)
            cand_copy["metadata"] = meta.to_dict()
            cand_copy["validity_weight"] = meta.validity_weight

            # Retracted articles and expressions of concern are immediately quarantined with zero validity
            if meta.is_retracted or meta.has_expression_of_concern:
                cand_copy["composite_validity"] = 0.0
                cand_copy["quarantine_reason"] = (
                    "Retracted publication" if meta.is_retracted else "Editorial expression of concern"
                )
                quarantined_candidates.append(cand_copy)
                continue
            raw_score = float(cand_copy.get("score", 0.0))
            norm_rel = self.sigmoid_relevance(raw_score)

            # Composite Validity = Normalized Relevance × Study Type Weight × Recency Weight
            composite_validity = round(norm_rel * meta.validity_weight, 3)
            cand_copy["composite_validity"] = composite_validity
            cand_copy["normalized_relevance"] = round(norm_rel, 3)

            # Filter candidates against relevance threshold and individual validity floor
            if (raw_score >= tier_thresholds.min_score and
                composite_validity >= tier_thresholds.min_paper_validity):
                verified_candidates.append(cand_copy)
            else:
                cand_copy["quarantine_reason"] = (
                    f"Sub-threshold (Score {raw_score:.2f} < {tier_thresholds.min_score:.2f} "
                    f"or Validity {composite_validity:.2f} < {tier_thresholds.min_paper_validity:.2f})"
                )
                quarantined_candidates.append(cand_copy)

        cumulative_validity = sum(c["composite_validity"] for c in verified_candidates)

        # 4. Quorum and Cumulative Validity Check -> ABSTAIN if deficient
        if len(verified_candidates) < tier_thresholds.min_quorum:
            return TriStateGateResult(
                decision=GateDecision.ABSTAIN,
                risk_level=risk_level,
                risk_assessment=risk_assessment,
                cumulative_validity=cumulative_validity,
                verified_evidence=verified_candidates,
                quarantined_evidence=quarantined_candidates,
                conflict_assessment=ConflictAssessment(has_conflict=False),
                reason=(
                    f"Insufficient evidence quorum: {len(verified_candidates)}/{tier_thresholds.min_quorum} "
                    f"qualifying papers for {risk_level.value} risk query."
                ),
                legacy_gate_accepted=legacy_accepted,
            )

        if cumulative_validity < tier_thresholds.min_cumulative_validity:
            return TriStateGateResult(
                decision=GateDecision.ABSTAIN,
                risk_level=risk_level,
                risk_assessment=risk_assessment,
                cumulative_validity=cumulative_validity,
                verified_evidence=verified_candidates,
                quarantined_evidence=quarantined_candidates,
                conflict_assessment=ConflictAssessment(has_conflict=False),
                reason=(
                    f"Insufficient cumulative evidence validity: {cumulative_validity:.2f}/"
                    f"{tier_thresholds.min_cumulative_validity:.2f} for {risk_level.value} risk query."
                ),
                legacy_gate_accepted=legacy_accepted,
            )

        # 5. Conflict & Contradiction Detection among verified papers
        conflict_assessment = self.conflict_detector.detect_conflicts(verified_candidates)

        if conflict_assessment.has_conflict:
            return TriStateGateResult(
                decision=GateDecision.CONFLICT,
                risk_level=risk_level,
                risk_assessment=risk_assessment,
                cumulative_validity=cumulative_validity,
                verified_evidence=verified_candidates,
                quarantined_evidence=quarantined_candidates,
                conflict_assessment=conflict_assessment,
                reason=(
                    f"Clinical disagreement detected between top verified papers: "
                    f"{conflict_assessment.conflict_summary}"
                ),
                legacy_gate_accepted=legacy_accepted,
            )

        # 6. All criteria satisfied -> ANSWER
        return TriStateGateResult(
            decision=GateDecision.ANSWER,
            risk_level=risk_level,
            risk_assessment=risk_assessment,
            cumulative_validity=cumulative_validity,
            verified_evidence=verified_candidates,
            quarantined_evidence=quarantined_candidates,
            conflict_assessment=conflict_assessment,
            reason=(
                f"Verified reliable evidence available: {len(verified_candidates)} papers, "
                f"cumulative validity {cumulative_validity:.2f} for {risk_level.value} risk query."
            ),
            legacy_gate_accepted=legacy_accepted,
        )

    def shadow_compare(
        self,
        query: str,
        reranked_results: List[dict],
    ) -> dict:
        """
        Execute shadow-mode comparison between legacy binary gate and new tri-state gate.
        Does NOT alter execution or generate answers; returns side-by-side diagnostic metrics.
        """
        result = self.evaluate(query, reranked_results)
        legacy_state = "ACCEPT" if result.legacy_gate_accepted else "ABSTAIN"
        new_state = result.decision.value

        agrees = (legacy_state == "ACCEPT" and new_state == "ANSWER") or (
            legacy_state == "ABSTAIN" and new_state == "ABSTAIN"
        )

        divergence_type = "AGREEMENT"
        if not agrees:
            if legacy_state == "ACCEPT" and new_state == "CONFLICT":
                divergence_type = "CONFLICT_CAUGHT (Legacy forced consensus, New flagged controversy)"
            elif legacy_state == "ACCEPT" and new_state == "ABSTAIN":
                divergence_type = "SAFETY_ENHANCED (Legacy accepted sub-validity, New abstained on risk)"
            elif legacy_state == "ABSTAIN" and new_state == "ANSWER":
                divergence_type = "SENSITIVITY_IMPROVED (Legacy quorum too strict for low risk query)"

        return {
            "query": query,
            "risk_level": result.risk_level.value,
            "legacy_decision": legacy_state,
            "new_decision": new_state,
            "agrees": agrees,
            "divergence_type": divergence_type,
            "cumulative_validity": round(result.cumulative_validity, 3),
            "verified_count": len(result.verified_evidence),
            "reason": result.reason,
        }


# Global default gate instance
_DEFAULT_GATE = TriStateEvidenceGate()


def evaluate_tri_state_gate(
    query: str,
    reranked_results: List[dict],
    gate: Optional[TriStateEvidenceGate] = None,
) -> TriStateGateResult:
    """
    Convenience functional interface to evaluate evidence using the tri-state gate.
    """
    engine = gate or _DEFAULT_GATE
    return engine.evaluate(query, reranked_results)


def shadow_mode_comparison(
    query: str,
    reranked_results: List[dict],
    gate: Optional[TriStateEvidenceGate] = None,
) -> dict:
    """
    Convenience functional interface to run a shadow-mode comparison.
    """
    engine = gate or _DEFAULT_GATE
    return engine.shadow_compare(query, reranked_results)
