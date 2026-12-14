"""
Risk-Aware, Validity-Weighted, Tri-State Evidence Gate for medisphere-evidence.

Evaluates retrieved candidate evidence from any external retriever and emits:
  - ANSWER:   Sufficient reliable evidence satisfies quorum, validity, and consistency.
  - CONFLICT: Credible comparable documents appear to contradict one another.
  - ABSTAIN:  Insufficient, irrelevant, retracted, or too uncertain evidence.

Preserves `legacy_verify_evidence` as an explicit baseline and supports side-by-side
shadow-mode comparison.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from medisphere_evidence.config import (
    ApplicabilityEnforcementMode,
    ApplicabilityPolicyConfig,
    CalibrationProvenance,
    GateConfig,
    NormalizedScore,
    RiskThresholds,
    RiskTierApplicabilityPolicy,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    ScoreValidationStatus,
    normalize_retrieval_score_checked,
    validate_custom_normalized_result,
)
from medisphere_evidence.conflict import (
    ClinicalConflictDetector,
    ConflictAssessment,
)
from medisphere_evidence.interfaces import (
    ConflictDetector,
    MetadataValidator,
    RiskClassifier,
    ScoreNormalizer,
)
from medisphere_evidence.reason_codes import ReasonCode
from medisphere_evidence.risk import (
    RiskAssessment,
    RiskLevel,
    RuleBasedRiskClassifier,
)
from medisphere_evidence.schemas import (
    DecisionTraceStep,
    EligibilityStatus,
    EvidenceItem,
    UncertaintyInfo,
    _sanitize_json_value,
)
from medisphere_evidence.validation import MetadataConfig, MetadataExtractor, StudyType


class GateDecision(str, Enum):
    ANSWER = "ANSWER"
    CONFLICT = "CONFLICT"
    ABSTAIN = "ABSTAIN"


DEFAULT_RISK_THRESHOLDS: Dict[RiskLevel, RiskThresholds] = {
    RiskLevel.HIGH: RiskThresholds(
        min_score=6.0,
        min_quorum=2,
        min_cumulative_validity=0.80,
        min_paper_validity=0.25,
        min_normalized_relevance=0.60,
    ),
    RiskLevel.MEDIUM: RiskThresholds(
        min_score=5.0,
        min_quorum=2,
        min_cumulative_validity=0.55,
        min_paper_validity=0.20,
        min_normalized_relevance=0.50,
    ),
    RiskLevel.LOW: RiskThresholds(
        min_score=4.0,
        min_quorum=1,
        min_cumulative_validity=0.25,
        min_paper_validity=0.15,
        min_normalized_relevance=0.35,
    ),
}


def legacy_verify_evidence(
    results: Sequence[Mapping[str, Any]],
    threshold: float = 5.0,
    min_evidence: int = 2,
) -> Tuple[List[Mapping[str, Any]], bool]:
    """
    Legacy binary verification baseline.
    Returns (verified_results, insufficient_evidence).
    """
    verified_results = [r for r in results if float(r.get("score", 0.0)) >= threshold]
    insufficient_evidence = len(verified_results) < min_evidence
    return verified_results, insufficient_evidence


@dataclass
class TriStateGateResult:
    """
    Structured output returned by TriStateEvidenceGate.evaluate().

    Contains decision, risk stratification, explicit reason codes, human-readable
    explanation, verified/supporting & quarantined evidence, conflict assessment,
    first-class uncertainty provenance, and a stage-by-stage decision trace.
    """

    decision: GateDecision
    risk_level: RiskLevel
    risk_assessment: RiskAssessment
    cumulative_validity: float
    verified_evidence: List[dict]
    quarantined_evidence: List[dict]
    conflict_assessment: ConflictAssessment
    reason: str
    legacy_gate_accepted: bool
    reason_codes: List[ReasonCode] = field(default_factory=list)
    uncertainty: UncertaintyInfo = field(default_factory=UncertaintyInfo)
    trace: List[DecisionTraceStep] = field(default_factory=list)
    mechanistic_evidence: List[dict] = field(default_factory=list)
    uncertain_evidence: List[dict] = field(default_factory=list)
    valid_evidence: List[dict] = field(default_factory=list)
    eligible_evidence: List[dict] = field(default_factory=list)
    ineligible_evidence: List[dict] = field(default_factory=list)
    quorum_evidence: List[dict] = field(default_factory=list)
    eligibility_records: List[dict] = field(default_factory=list)

    @property
    def explanation(self) -> str:
        """Primary human-readable decision explanation."""
        return self.reason

    @property
    def supporting_evidence(self) -> List[dict]:
        """Supporting evidence items (alias of verified_evidence when not conflicting)."""
        return self.verified_evidence

    def to_dict(self) -> dict:
        invalid_ids = [
            rec.get("source_id")
            for rec in self.eligibility_records
            if rec.get("status") == EligibilityStatus.INVALID.value
        ]
        retrieved_count = (
            len(self.eligibility_records)
            if self.eligibility_records
            else (len(self.valid_evidence) + len(self.quarantined_evidence))
        )
        return {
            "decision": self.decision.value,
            "risk_level": self.risk_level.value,
            "risk_assessment": (
                _sanitize_json_value(self.risk_assessment.to_dict())
                if hasattr(self.risk_assessment, "to_dict")
                else {
                    "level": self.risk_level.value,
                    "rationale": getattr(self.risk_assessment, "rationale", ""),
                }
            ),
            "reason_codes": [rc.value for rc in self.reason_codes],
            "explanation": self.reason,
            "reason": self.reason,
            "cumulative_validity": round(self.cumulative_validity, 3),
            "retrieved_count": retrieved_count,
            "invalid_count": len(invalid_ids),
            "verified_count": len(self.verified_evidence),
            "valid_count": len(self.valid_evidence),
            "eligible_count": len(self.eligible_evidence),
            "ineligible_count": len(self.ineligible_evidence),
            "quorum_count": len(self.quorum_evidence),
            "quarantined_count": len(self.quarantined_evidence),
            "has_conflict": self.conflict_assessment.has_conflict,
            "conflict_summary": self.conflict_assessment.conflict_summary,
            "legacy_gate_accepted": self.legacy_gate_accepted,
            "verified_pmids": [d.get("pmid") for d in self.verified_evidence],
            "verified_source_ids": [d.get("source_id", d.get("pmid")) for d in self.verified_evidence],
            "valid_source_ids": [d.get("source_id", d.get("pmid")) for d in self.valid_evidence],
            "eligible_source_ids": [d.get("source_id", d.get("pmid")) for d in self.eligible_evidence],
            "ineligible_source_ids": [d.get("source_id", d.get("pmid")) for d in self.ineligible_evidence],
            "quorum_source_ids": [d.get("source_id", d.get("pmid")) for d in self.quorum_evidence],
            "quarantined_source_ids": [d.get("source_id", d.get("pmid")) for d in self.quarantined_evidence],
            "invalid_source_ids": invalid_ids,
            "mechanistic_count": len(self.mechanistic_evidence),
            "uncertain_count": len(self.uncertain_evidence),
            "eligibility_records": _sanitize_json_value(list(self.eligibility_records)),
            "uncertainty": self.uncertainty.to_dict(),
            "trace": [step.to_dict() for step in self.trace],
        }


def _dedupe_codes(codes: List[ReasonCode]) -> List[ReasonCode]:
    seen = set()
    ordered: List[ReasonCode] = []
    for code in codes:
        if code not in seen:
            seen.add(code)
            ordered.append(code)
    return ordered


@dataclass
class _CandidateEligibility:
    """
    Authoritative internal per-candidate eligibility record tracking progression from
    RETRIEVED through INVALID / QUARANTINED / VALID_BUT_INELIGIBLE / ELIGIBLE / QUORUM_ELIGIBLE.
    """

    item: EvidenceItem
    source_id: str
    doc: Dict[str, Any]
    status: EligibilityStatus = EligibilityStatus.RETRIEVED
    quorum_eligible: bool = False
    valid_for_conflict: bool = False
    validity_result: Dict[str, Any] = field(default_factory=dict)
    score_calibration_result: Dict[str, Any] = field(default_factory=dict)
    applicability_result: Dict[str, Any] = field(default_factory=dict)
    quarantine_result: Dict[str, Any] = field(default_factory=dict)
    reason_codes: List[ReasonCode] = field(default_factory=list)

    def add_reason_code(self, code: ReasonCode) -> None:
        if code not in self.reason_codes:
            self.reason_codes.append(code)

    def extend_reason_codes(self, codes: Sequence[ReasonCode]) -> None:
        for code in codes:
            self.add_reason_code(code)

    def to_record_dict(self) -> Dict[str, Any]:
        return {
            "source_id": self.source_id,
            "status": self.status.value,
            "quorum_eligible": bool(self.quorum_eligible),
            "valid_for_conflict": bool(self.valid_for_conflict),
            "validity_result": _sanitize_json_value(self.validity_result),
            "score_calibration_result": _sanitize_json_value(self.score_calibration_result),
            "applicability_result": _sanitize_json_value(self.applicability_result),
            "quarantine_result": _sanitize_json_value(self.quarantine_result),
            "reason_codes": [rc.value for rc in _dedupe_codes(self.reason_codes)],
        }


def _summarize_eligibility_records(
    records: Sequence[_CandidateEligibility],
    *,
    cumulative_validity: float = 0.0,
    valid_cumulative_validity: float = 0.0,
) -> Dict[str, Any]:
    """Compute consistent counts, source IDs, and serialized records from unified candidate records."""
    status_counts = {
        status.value: sum(1 for r in records if r.status == status)
        for status in EligibilityStatus
    }
    invalid_ids = [r.source_id for r in records if r.status == EligibilityStatus.INVALID]
    quarantined_ids = [
        r.source_id
        for r in records
        if r.status in (EligibilityStatus.INVALID, EligibilityStatus.QUARANTINED)
    ]
    valid_ids = [r.source_id for r in records if r.valid_for_conflict]
    ineligible_ids = [
        r.source_id for r in records if r.status == EligibilityStatus.VALID_BUT_INELIGIBLE
    ]
    eligible_ids = [
        r.source_id
        for r in records
        if r.status in (EligibilityStatus.ELIGIBLE, EligibilityStatus.QUORUM_ELIGIBLE)
    ]
    quorum_ids = [
        r.source_id for r in records if r.status == EligibilityStatus.QUORUM_ELIGIBLE
    ]
    return {
        "retrieved_count": len(records),
        "invalid_count": len(invalid_ids),
        "quarantined_count": len(quarantined_ids),
        "valid_count": len(valid_ids),
        "eligible_count": len(eligible_ids),
        "ineligible_count": len(ineligible_ids),
        "quorum_count": len(quorum_ids),
        "verified_count": len(quorum_ids),
        "status_counts": status_counts,
        "invalid_source_ids": invalid_ids,
        "quarantined_source_ids": quarantined_ids,
        "valid_source_ids": valid_ids,
        "eligible_source_ids": eligible_ids,
        "ineligible_source_ids": ineligible_ids,
        "quorum_source_ids": quorum_ids,
        "verified_source_ids": list(quorum_ids),
        "cumulative_validity": round(cumulative_validity, 3),
        "valid_cumulative_validity": round(valid_cumulative_validity, 3),
        "records": [r.to_record_dict() for r in records],
    }


class TriStateEvidenceGate:
    """
    Orchestrates query risk classification, score normalization, metadata/retraction
    validation, risk-tiered quorum & cumulative validity filtering, and heuristic
    contradiction assessment.
    """

    def __init__(
        self,
        risk_thresholds: Optional[Dict[Any, RiskThresholds]] = None,
        risk_classifier: Optional[RiskClassifier] = None,
        metadata_extractor: Optional[MetadataValidator] = None,
        conflict_detector: Optional[ConflictDetector] = None,
        *,
        config: Optional[GateConfig] = None,
        metadata_validator: Optional[MetadataValidator] = None,
        score_normalizer: Optional[ScoreNormalizer] = None,
        custom_score_fn: Optional[Callable[[float], NormalizedScore]] = None,
    ):
        self.config = config or GateConfig()

        # Merge thresholds carefully, preserving both Enum and string lookup support
        base_thresholds: Dict[RiskLevel, RiskThresholds] = dict(DEFAULT_RISK_THRESHOLDS)
        if config is not None and config.risk_thresholds:
            for k, v in config.risk_thresholds.items():
                lvl = k if isinstance(k, RiskLevel) else RiskLevel(str(k).upper())
                base_thresholds[lvl] = v
        if risk_thresholds:
            for k, v in risk_thresholds.items():
                lvl = k if isinstance(k, RiskLevel) else RiskLevel(str(k).upper())
                base_thresholds[lvl] = v
        self.thresholds = base_thresholds

        self._custom_components: List[str] = []
        if risk_classifier is not None:
            self._custom_components.append("risk_classifier")
        if metadata_validator is not None or metadata_extractor is not None:
            self._custom_components.append("metadata_validator")
        if conflict_detector is not None:
            self._custom_components.append("conflict_detector")
        if score_normalizer is not None or custom_score_fn is not None:
            self._custom_components.append("score_normalizer")

        self.risk_classifier: RiskClassifier = risk_classifier or RuleBasedRiskClassifier()
        default_metadata_config = MetadataConfig.from_validity_config(
            getattr(self.config, "validity", None)
        )
        self.metadata_extractor: MetadataValidator = (
            metadata_validator
            or metadata_extractor
            or MetadataExtractor(config=default_metadata_config)
        )
        conflict_min = (
            0.0
            if self.config.min_validity_for_conflict is None
            else float(self.config.min_validity_for_conflict)
        )
        self.conflict_detector: ConflictDetector = (
            conflict_detector or ClinicalConflictDetector(min_validity_for_conflict=conflict_min)
        )
        self.score_normalizer = score_normalizer
        self.custom_score_fn = custom_score_fn

    def sigmoid_relevance(self, score: float, midpoint: float = 5.0, scale: float = 0.5) -> float:
        """Backward-compatible logistic transform helper."""
        norm_cfg = ScoreNormalizationConfig(
            scale=ScoreScale.CROSS_ENCODER_LOGIT,
            sigmoid_midpoint=midpoint,
            sigmoid_scale=scale,
        )
        return normalize_retrieval_score_checked(score, norm_cfg).normalized_score

    def evaluate_legacy_baseline(
        self,
        reranked_results: Sequence[Any],
        threshold: Optional[float] = None,
        min_evidence: Optional[int] = None,
    ) -> bool:
        """Legacy gate evaluation baseline: True if ACCEPT, False if ABSTAIN."""
        thr = self.config.legacy_relevance_threshold if threshold is None else threshold
        me = self.config.legacy_min_evidence if min_evidence is None else min_evidence
        docs = [
            d if isinstance(d, Mapping) else d.to_legacy_doc()
            for d in reranked_results
        ]
        _, insufficient = legacy_verify_evidence(docs, threshold=thr, min_evidence=me)
        return not insufficient

    def _normalize_item_score(self, item: EvidenceItem) -> NormalizedScore:
        raw_diag = getattr(item, "raw_score_diagnostic", None)
        score_contract = getattr(self.config, "score_contract", None)
        if raw_diag is not None or isinstance(item.score, bool):
            active_scale = (
                item.score_scale
                if item.score_scale is not None
                else self.config.score_normalization.scale.value
            )
            return normalize_retrieval_score_checked(
                raw_score=item.score,
                config=self.config.score_normalization,
                scale_override=active_scale,
                raw_score_diagnostic=raw_diag or repr(item.score),
                score_contract=score_contract,
            )
        if not isinstance(item.score, (int, float)) or not math.isfinite(item.score):
            active_scale = (
                item.score_scale
                if item.score_scale is not None
                else self.config.score_normalization.scale.value
            )
            return normalize_retrieval_score_checked(
                raw_score=item.score,
                config=self.config.score_normalization,
                scale_override=active_scale,
                score_contract=score_contract,
            )
        if self.score_normalizer is not None:
            active_scale = (
                item.score_scale
                if item.score_scale is not None
                else self.config.score_normalization.scale.value
            )
            contract_matches = (
                score_contract is not None
                and not score_contract.validate()
                and active_scale.strip().lower() == score_contract.scale_name.strip().lower()
            )
            if contract_matches and (
                score_contract.normalizer is not None or score_contract.is_calibrated
            ):
                return normalize_retrieval_score_checked(
                    raw_score=item.score,
                    config=self.config.score_normalization,
                    scale_override=item.score_scale,
                    score_contract=score_contract,
                )
            try:
                norm = self.score_normalizer.normalize(item.score, item)
            except Exception as exc:
                return NormalizedScore(
                    raw_score=item.score,
                    normalized_score=0.0,
                    scale=item.score_scale or ScoreScale.CUSTOM.value,
                    is_calibrated_probability=False,
                    method="rejected_normalizer_exception",
                    uncertainty_note=(
                        f"ScoreNormalizer raised {type(exc).__name__}: {exc}; failed closed to 0.0."
                    ),
                    status=ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT,
                    is_valid=False,
                )
            scale_hint = item.score_scale or ScoreScale.CUSTOM.value
            return validate_custom_normalized_result(
                item.score,
                norm,
                scale_hint=scale_hint,
                score_contract=score_contract if contract_matches else None,
            )
        return normalize_retrieval_score_checked(
            raw_score=item.score,
            config=self.config.score_normalization,
            scale_override=item.score_scale,
            custom_normalizer=self.custom_score_fn,
            score_contract=score_contract,
        )

    @staticmethod
    def _sanitize_quarantined_doc(
        cand_copy: dict,
        item: EvidenceItem,
        norm_score: Optional[NormalizedScore] = None,
    ) -> dict:
        """
        Ensure quarantined documents never emit non-finite (NaN/Inf) or Boolean values
        under JSON serialization while preserving diagnostic provenance.
        """
        raw_val = cand_copy.get("score")
        raw_diag = getattr(item, "raw_score_diagnostic", None)
        is_bad_score = (
            raw_diag is not None
            or isinstance(raw_val, bool)
            or not isinstance(raw_val, (int, float))
            or not math.isfinite(raw_val)
            or (norm_score is not None and not norm_score.is_valid)
        )
        if is_bad_score:
            if norm_score is not None:
                cand_copy["raw_score"] = norm_score.to_dict()["raw_score"]
            elif raw_diag is not None:
                cand_copy["raw_score"] = raw_diag
            elif isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)) or not math.isfinite(raw_val):
                cand_copy["raw_score"] = str(raw_val)
            if (
                raw_diag is not None
                or isinstance(raw_val, bool)
                or not isinstance(raw_val, (int, float))
                or not math.isfinite(raw_val)
            ):
                cand_copy["score"] = None
        return cand_copy

    @staticmethod
    def _classify_candidate_applicability_category(meta_dict: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """Derive structured applicability category and trace snapshot from extracted metadata."""
        app_obj = meta_dict.get("applicability_assessment")
        legacy_tier = str(meta_dict.get("evidence_applicability", "UNKNOWN")).upper()
        if isinstance(app_obj, Mapping):
            pop = str(app_obj.get("population", "UNKNOWN")).upper()
            setting = str(app_obj.get("setting", "UNKNOWN")).upper()
            status = str(app_obj.get("human_subject_status", "UNKNOWN")).upper()
            conflicts = list(app_obj.get("conflicting_signals", []))
            legacy_tier = str(app_obj.get("legacy_tier", legacy_tier)).upper()
            snapshot = dict(app_obj)
        else:
            pop = (
                "HUMAN"
                if legacy_tier == "HUMAN"
                else (
                    "ANIMAL"
                    if legacy_tier == "PRECLINICAL"
                    else (
                        "CELL_TISSUE"
                        if legacy_tier == "IN_VITRO"
                        else ("MIXED" if legacy_tier == "MIXED" else "UNKNOWN")
                    )
                )
            )
            setting = "UNKNOWN"
            status = "HUMAN_PARTICIPANTS" if pop == "HUMAN" else "UNKNOWN"
            conflicts = []
            snapshot = {
                "population": pop,
                "setting": setting,
                "human_subject_status": status,
                "legacy_tier": legacy_tier,
                "source": str(meta_dict.get("metadata_source", "rule_based_fallback")),
                "conflicting_signals": [],
            }

        if pop == "MIXED" or setting == "MIXED" or status == "MIXED":
            category = "MIXED"
        elif conflicts and (pop == "UNKNOWN" or status == "UNKNOWN"):
            category = "UNKNOWN"
        elif pop == "UNKNOWN":
            category = "UNKNOWN"
        elif status == "HUMAN_DERIVED_MATERIAL":
            category = "HUMAN_DERIVED_MATERIAL"
        elif pop == "COMPUTATIONAL_SYNTHETIC":
            category = "COMPUTATIONAL_SYNTHETIC"
        elif pop == "HUMAN" and status == "HUMAN_SECONDARY_DATA":
            category = "HUMAN_SECONDARY_DATA"
        elif pop == "ANIMAL":
            category = "ANIMAL"
        elif pop == "CELL_TISSUE":
            category = "CELL_TISSUE"
        elif pop == "NON_CELLULAR_BIOLOGICAL":
            category = "NON_CELLULAR_BIOLOGICAL"
        elif pop == "HUMAN" and status == "HUMAN_PARTICIPANTS":
            category = "HUMAN_PARTICIPANTS"
        else:
            category = "UNKNOWN"

        snapshot["_category"] = category
        snapshot["_population"] = pop
        snapshot["_status"] = status
        return category, snapshot

    @staticmethod
    def _evaluate_candidate_applicability_policy(
        category: str,
        snapshot: Mapping[str, Any],
        has_eoc: bool,
        tier_policy: RiskTierApplicabilityPolicy,
        risk_level: RiskLevel,
        enforcement_active: bool,
    ) -> Tuple[bool, bool, str, List[ReasonCode]]:
        """
        Evaluate whether a valid candidate is eligible and counts toward the risk-tier quorum.

        Returns (is_eligible, counted_in_quorum, eligibility_status, reason_codes).
        """
        item_codes: List[ReasonCode] = []
        status = str(snapshot.get("_status", "UNKNOWN"))

        if has_eoc and not tier_policy.allow_expression_of_concern_in_quorum:
            item_codes.append(ReasonCode.EXPRESSION_OF_CONCERN_EXCLUDED_FROM_QUORUM)
            return False, False, "EXCLUDED_EOC", item_codes

        if not enforcement_active:
            if category != "HUMAN_PARTICIPANTS" and tier_policy.emit_scope_warnings:
                item_codes.append(ReasonCode.NONHUMAN_EVIDENCE_PERMITTED_WITH_WARNING)
                return True, True, "OBSERVED_WITH_SCOPE_WARNING", item_codes
            return True, True, "ELIGIBLE", item_codes

        # Actively enforced tier
        is_high = risk_level == RiskLevel.HIGH
        nonhuman_code = (
            ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK
            if is_high
            else ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_BY_POLICY
        )
        require_human = bool(tier_policy.require_human_applicability)
        eff_allow_hdm = (not require_human) and bool(tier_policy.allow_human_derived_material)
        eff_allow_mixed = (not require_human) and bool(tier_policy.allow_mixed)
        eff_allow_unknown = (not require_human) and bool(tier_policy.allow_unknown) and not bool(tier_policy.abstain_on_unknown)
        eff_allow_comp = (not require_human) and bool(tier_policy.allow_computational_synthetic)
        eff_allow_animal = (not require_human) and bool(tier_policy.allow_animal)
        eff_allow_cell = (not require_human) and bool(tier_policy.allow_cell_tissue)
        eff_allow_noncell = (not require_human) and bool(tier_policy.allow_non_cellular_biological)

        if category == "HUMAN_PARTICIPANTS":
            if tier_policy.allow_human_participants:
                return True, True, "ELIGIBLE", item_codes
            item_codes.append(ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_BY_POLICY)
            return False, False, "EXCLUDED_BY_POLICY", item_codes

        if category == "HUMAN_SECONDARY_DATA":
            if tier_policy.allow_human_secondary_data:
                item_codes.append(ReasonCode.HUMAN_SECONDARY_DATA_ACCEPTED_BY_POLICY)
                return True, True, "ELIGIBLE_SECONDARY_DATA", item_codes
            item_codes.append(ReasonCode.HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY)
            return False, False, "EXCLUDED_SECONDARY_DATA", item_codes

        if category == "HUMAN_DERIVED_MATERIAL":
            if eff_allow_hdm:
                return True, True, "ELIGIBLE_BY_POLICY", item_codes
            item_codes.append(ReasonCode.HUMAN_DERIVED_MATERIAL_EXCLUDED_FROM_QUORUM)
            return False, False, "EXCLUDED_HUMAN_DERIVED_MATERIAL", item_codes

        if category == "MIXED":
            if eff_allow_mixed:
                return True, True, "ELIGIBLE_MIXED_BY_POLICY", item_codes
            item_codes.append(ReasonCode.MIXED_APPLICABILITY_EXCLUDED_FROM_QUORUM)
            return False, False, "EXCLUDED_MIXED", item_codes

        if category == "UNKNOWN":
            if eff_allow_unknown:
                return True, True, "ELIGIBLE_UNKNOWN_BY_POLICY", item_codes
            item_codes.append(ReasonCode.UNKNOWN_APPLICABILITY_EXCLUDED_FROM_QUORUM)
            return False, False, "EXCLUDED_UNKNOWN", item_codes

        if category == "COMPUTATIONAL_SYNTHETIC":
            if status == "HUMAN_SECONDARY_DATA":
                allowed = eff_allow_comp and bool(tier_policy.allow_human_secondary_data)
                if allowed:
                    item_codes.append(ReasonCode.HUMAN_SECONDARY_DATA_ACCEPTED_BY_POLICY)
                    return True, True, "ELIGIBLE_BY_POLICY", item_codes
                if not eff_allow_comp:
                    item_codes.append(nonhuman_code)
                if not tier_policy.allow_human_secondary_data:
                    item_codes.append(ReasonCode.HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY)
                return False, False, "EXCLUDED_COMPUTATIONAL_SYNTHETIC", item_codes
            if eff_allow_comp:
                return True, True, "ELIGIBLE_BY_POLICY", item_codes
            item_codes.append(nonhuman_code)
            return False, False, "EXCLUDED_COMPUTATIONAL_SYNTHETIC", item_codes

        if category == "ANIMAL":
            if eff_allow_animal:
                return True, True, "ELIGIBLE_BY_POLICY", item_codes
            item_codes.append(nonhuman_code)
            return False, False, "EXCLUDED_ANIMAL", item_codes

        if category == "CELL_TISSUE":
            if eff_allow_cell:
                return True, True, "ELIGIBLE_BY_POLICY", item_codes
            item_codes.append(nonhuman_code)
            return False, False, "EXCLUDED_CELL_TISSUE", item_codes

        if category == "NON_CELLULAR_BIOLOGICAL":
            if eff_allow_noncell:
                return True, True, "ELIGIBLE_BY_POLICY", item_codes
            item_codes.append(nonhuman_code)
            return False, False, "EXCLUDED_NON_CELLULAR", item_codes

        item_codes.append(ReasonCode.UNKNOWN_APPLICABILITY_EXCLUDED_FROM_QUORUM)
        return False, False, "EXCLUDED_UNKNOWN", item_codes

    @staticmethod
    def _has_restrictive_applicability_override(tier_policy: RiskTierApplicabilityPolicy) -> bool:
        """
        Return True when any applicability category allowance is restricted (`False`),
        without treating intentional non-filtering defaults (`allow_expression_of_concern_in_quorum=False`,
        `abstain_on_unknown=False`) as enforcement triggers.
        """
        return not (
            tier_policy.allow_human_participants
            and tier_policy.allow_human_secondary_data
            and tier_policy.allow_human_derived_material
            and tier_policy.allow_animal
            and tier_policy.allow_cell_tissue
            and tier_policy.allow_non_cellular_biological
            and tier_policy.allow_computational_synthetic
            and tier_policy.allow_mixed
            and tier_policy.allow_unknown
        )

    def evaluate(
        self,
        query: str,
        evidence: Sequence[Any],
    ) -> TriStateGateResult:
        """Execute full tri-state evidence verification on candidate documents."""
        normalized_items = [EvidenceItem.from_dict(doc) for doc in evidence]
        trace: List[DecisionTraceStep] = []
        reason_codes: List[ReasonCode] = []

        if self._custom_components:
            reason_codes.append(ReasonCode.CUSTOM_COMPONENT_INJECTED)
        if not self.config.thresholds_calibrated:
            reason_codes.append(ReasonCode.UNCALIBRATED_THRESHOLDS)
        if self.config.legacy_compatibility_mode:
            reason_codes.append(ReasonCode.LEGACY_COMPATIBILITY_MODE)

        # 1. Baseline legacy comparison
        legacy_accepted = self.evaluate_legacy_baseline(normalized_items)
        trace.append(
            DecisionTraceStep(
                stage="legacy_baseline",
                outcome="ACCEPT" if legacy_accepted else "ABSTAIN",
                details={
                    "candidate_count": len(normalized_items),
                    "threshold": self.config.legacy_relevance_threshold,
                    "min_evidence": self.config.legacy_min_evidence,
                },
            )
        )

        # 2. Risk classification
        risk_assessment = self.risk_classifier.classify(query)
        risk_level = risk_assessment.level
        init_risk_lvl = getattr(risk_assessment, "initial_level", None) or risk_level
        risk_downgraded = bool(getattr(risk_assessment, "downgraded", init_risk_lvl != risk_level))
        risk_downgrade_reason = getattr(risk_assessment, "downgrade_reason", None)
        risk_is_uncertain = bool(getattr(risk_assessment, "is_uncertain", False))
        tier_thresholds = self.thresholds.get(
            risk_level, self.thresholds[RiskLevel.MEDIUM]
        )

        risk_code = {
            RiskLevel.HIGH: ReasonCode.HIGH_RISK_QUERY,
            RiskLevel.MEDIUM: ReasonCode.MEDIUM_RISK_QUERY,
            RiskLevel.LOW: ReasonCode.LOW_RISK_QUERY,
        }[risk_level]
        reason_codes.append(risk_code)
        if risk_downgraded:
            reason_codes.append(ReasonCode.RISK_TIER_DOWNGRADED)
        trace.append(
            DecisionTraceStep(
                stage="risk_classification",
                outcome=risk_level.value,
                details={
                    "initial_level": init_risk_lvl.value,
                    "final_level": risk_level.value,
                    "downgraded": risk_downgraded,
                    "downgrade_reason": risk_downgrade_reason,
                    "score": risk_assessment.score,
                    "matched_high": list(getattr(risk_assessment, "matched_high", [])),
                    "matched_medium": list(getattr(risk_assessment, "matched_medium", [])),
                    "matched_low": list(getattr(risk_assessment, "matched_low", [])),
                    "contextual_signals": list(getattr(risk_assessment, "contextual_signals", [])),
                    "is_uncertain": risk_is_uncertain,
                    "rationale": risk_assessment.rationale,
                },
            )
        )

        # Track uncertainty metrics across items
        uncertainty = UncertaintyInfo(
            thresholds_calibrated=self.config.thresholds_calibrated,
            risk_initial_level=init_risk_lvl.value,
            risk_final_level=risk_level.value,
            risk_downgraded=risk_downgraded,
            risk_downgrade_reason=risk_downgrade_reason,
            risk_rationale_uncertain=risk_is_uncertain,
        )
        if risk_downgraded and risk_downgrade_reason:
            uncertainty.warnings.append(risk_downgrade_reason)
        uncalibrated_scales_seen: set = set()

        app_policy_cfg = getattr(self.config, "applicability_policy", None) or ApplicabilityPolicyConfig()
        tier_policy = app_policy_cfg.for_risk_level(risk_level)
        policy_disabled = (
            app_policy_cfg.mode == ApplicabilityEnforcementMode.DISABLED
            or self.config.legacy_compatibility_mode
        )
        uncertainty.applicability_enforcement_mode = (
            ApplicabilityEnforcementMode.DISABLED.value
            if policy_disabled
            else app_policy_cfg.mode.value
        )
        uncertainty.applicability_policy_applied = tier_policy.to_dict()
        if app_policy_cfg.mode == ApplicabilityEnforcementMode.DISABLED:
            reason_codes.append(ReasonCode.APPLICABILITY_ENFORCEMENT_DISABLED)

        score_contract = getattr(self.config, "score_contract", None)
        contract_valid = False
        if score_contract is not None:
            uncertainty.configured_contract_scale = (
                score_contract.scale_name.strip().lower()
                if isinstance(score_contract.scale_name, str) and score_contract.scale_name.strip()
                else None
            )
            prov_ds = (
                score_contract.calibration_provenance.calibration_dataset
                if getattr(score_contract, "calibration_provenance", None) is not None
                and isinstance(score_contract.calibration_provenance.calibration_dataset, str)
                and score_contract.calibration_provenance.calibration_dataset.strip()
                else None
            )
            uncertainty.configured_contract_id = score_contract.contract_id or prov_ds
            contract_errors = score_contract.validate()
            trace.append(
                DecisionTraceStep(
                    stage="score_contract_validation",
                    outcome="INVALID" if contract_errors else "VALID",
                    details={
                        "contract_id": score_contract.contract_id,
                        "scale_name": score_contract.scale_name,
                        "is_calibrated": score_contract.is_calibrated,
                        "allows_high_risk": score_contract.effective_allows_high_risk,
                        "errors": contract_errors,
                    },
                )
            )
            if contract_errors:
                uncertainty.invalid_score_contract = True
                uncertainty.score_contract_errors = list(contract_errors)
                uncertainty.warnings.append(
                    f"ScoreContract failed structural validation: {'; '.join(contract_errors)}"
                )
                reason_codes.append(ReasonCode.INVALID_SCORE_CONTRACT)
                contract_records: List[_CandidateEligibility] = []
                for item in normalized_items:
                    cand_copy = item.to_legacy_doc()
                    sid = str(item.source_id or cand_copy.get("pmid", ""))
                    cand_copy["composite_validity"] = 0.0
                    cand_copy["quarantine_reason"] = "Invalid GateConfig.score_contract"
                    sanitized_doc = self._sanitize_quarantined_doc(cand_copy, item)
                    rec = _CandidateEligibility(
                        item=item,
                        source_id=sid,
                        doc=sanitized_doc,
                        status=EligibilityStatus.INVALID,
                        quorum_eligible=False,
                        valid_for_conflict=False,
                        validity_result={
                            "passed": False,
                            "reason": "Score contract failed structural validation",
                        },
                        score_calibration_result={
                            "evaluated": False,
                            "passed": False,
                            "status": ScoreValidationStatus.INVALID_SCORE_CONTRACT.value,
                            "contract_valid": False,
                            "contract_errors": list(contract_errors),
                            "is_calibrated_probability": False,
                        },
                        applicability_result={
                            "evaluated_for_policy": False,
                        },
                        quarantine_result={
                            "quarantined": True,
                            "reason": "Invalid GateConfig.score_contract",
                        },
                        reason_codes=[ReasonCode.INVALID_SCORE_CONTRACT],
                    )
                    sanitized_doc["eligibility"] = rec.to_record_dict()
                    contract_records.append(rec)

                quarantined_all = [r.doc for r in contract_records]
                contract_summary = _summarize_eligibility_records(contract_records)
                trace.append(
                    DecisionTraceStep(
                        stage="evidence_eligibility",
                        outcome="INVALID_SCORE_CONTRACT",
                        details=contract_summary,
                    )
                )
                reason = (
                    "Score contract validation failed; abstaining rather than authorizing unverified score semantics "
                    f"({'; '.join(contract_errors)})."
                )
                trace.append(
                    DecisionTraceStep(stage="gate_decision", outcome=GateDecision.ABSTAIN.value, details={"reason": reason})
                )
                return TriStateGateResult(
                    decision=GateDecision.ABSTAIN,
                    risk_level=risk_level,
                    risk_assessment=risk_assessment,
                    cumulative_validity=0.0,
                    verified_evidence=[],
                    quarantined_evidence=quarantined_all,
                    conflict_assessment=ConflictAssessment(has_conflict=False),
                    reason=reason,
                    legacy_gate_accepted=legacy_accepted,
                    reason_codes=_dedupe_codes(reason_codes),
                    uncertainty=uncertainty,
                    trace=trace,
                    eligibility_records=contract_summary["records"],
                )
            contract_valid = True

        if not normalized_items:
            empty_summary = _summarize_eligibility_records([])
            reason_codes.extend([ReasonCode.NO_EVIDENCE_SUPPLIED, ReasonCode.INSUFFICIENT_QUORUM])
            uncertainty.warnings.append("No candidate evidence items were supplied.")
            trace.append(
                DecisionTraceStep(
                    stage="evidence_eligibility",
                    outcome="NO_EVIDENCE",
                    details=empty_summary,
                )
            )
            trace.append(
                DecisionTraceStep(
                    stage="quorum_check",
                    outcome=GateDecision.ABSTAIN.value,
                    details={"reason": "No candidate documents"},
                )
            )
            return TriStateGateResult(
                decision=GateDecision.ABSTAIN,
                risk_level=risk_level,
                risk_assessment=risk_assessment,
                cumulative_validity=0.0,
                verified_evidence=[],
                quarantined_evidence=[],
                conflict_assessment=ConflictAssessment(has_conflict=False),
                reason=(
                    f"Insufficient evidence quorum: 0/{tier_thresholds.min_quorum} "
                    f"qualifying papers for {risk_level.value} risk query."
                ),
                legacy_gate_accepted=legacy_accepted,
                reason_codes=_dedupe_codes(reason_codes),
                uncertainty=uncertainty,
                trace=trace,
                eligibility_records=empty_summary["records"],
            )

        # 3. Unified candidate screening: metadata, integrity/quarantine, score validation, thresholds
        records: List[_CandidateEligibility] = []
        valid_records: List[Tuple[_CandidateEligibility, Dict[str, Any]]] = []
        app_trace_rows: List[Dict[str, Any]] = []
        app_reason_codes: List[ReasonCode] = []

        for item in normalized_items:
            cand_copy = item.to_legacy_doc()
            meta = self.metadata_extractor.extract(cand_copy)
            meta_dict = meta.to_dict() if hasattr(meta, "to_dict") else dict(meta)
            cand_copy["metadata"] = meta_dict
            cand_copy["validity_weight"] = float(meta_dict.get("validity_weight", 0.0))

            # Collect metadata provenance & uncertainty flags
            sid = str(item.source_id or cand_copy.get("pmid", ""))
            app_obj = meta_dict.get("applicability_assessment")
            app_tier = str(meta_dict.get("evidence_applicability", "UNKNOWN"))
            if isinstance(app_obj, Mapping):
                app_pop = str(app_obj.get("population", "UNKNOWN"))
                app_set = str(app_obj.get("setting", "UNKNOWN"))
                app_status = str(app_obj.get("human_subject_status", "UNKNOWN"))
                app_source = str(app_obj.get("source", "rule_based_fallback"))
                app_inferred = bool(app_obj.get("is_inferred", True))
                app_uncertain = bool(app_obj.get("is_uncertain", True))
                app_conflicts = list(app_obj.get("conflicting_signals", []))
                app_tier = str(app_obj.get("legacy_tier", app_tier))
            else:
                app_pop = app_tier
                app_set = "UNKNOWN"
                app_status = "UNKNOWN"
                app_source = str(meta_dict.get("metadata_source", "rule_based_fallback"))
                app_inferred = app_source == "rule_based_fallback"
                app_uncertain = app_tier == "UNKNOWN"
                app_conflicts = []

            if app_tier in ("PRECLINICAL", "IN_VITRO", "MIXED") or app_pop in (
                "ANIMAL",
                "CELL_TISSUE",
                "NON_CELLULAR_BIOLOGICAL",
                "COMPUTATIONAL_SYNTHETIC",
                "MIXED",
            ):
                uncertainty.non_human_evidence_sources.append(sid)
            if app_tier == "UNKNOWN" or app_pop == "UNKNOWN":
                uncertainty.unknown_applicability_sources.append(sid)
                app_reason_codes.append(ReasonCode.UNKNOWN_APPLICABILITY)
            if app_conflicts:
                uncertainty.conflicting_applicability_sources.append(sid)
                app_reason_codes.append(ReasonCode.APPLICABILITY_CONFLICTING_SIGNALS)
            if app_status == "HUMAN_DERIVED_MATERIAL":
                uncertainty.human_derived_material_sources.append(sid)
                app_reason_codes.append(ReasonCode.HUMAN_DERIVED_MATERIAL_ONLY)
            if app_status == "HUMAN_SECONDARY_DATA":
                uncertainty.human_secondary_data_sources.append(sid)
                app_reason_codes.append(ReasonCode.HUMAN_SECONDARY_DATA)
            if app_inferred:
                uncertainty.inferred_applicability_sources.append(sid)
                app_reason_codes.append(ReasonCode.APPLICABILITY_INFERRED_FROM_TEXT)

            app_trace_rows.append({
                "source_id": sid,
                "population": app_pop,
                "setting": app_set,
                "human_subject_status": app_status,
                "legacy_tier": app_tier,
                "source": app_source,
                "is_inferred": app_inferred,
                "is_uncertain": app_uncertain,
                "conflicting_signals": app_conflicts,
            })
            category, app_snapshot = self._classify_candidate_applicability_category(meta_dict)

            ret_provenance = {
                "metadata_retrieved": bool(meta_dict.get("metadata_retrieved", meta_dict.get("metadata_source") != "rule_based_fallback")),
                "retraction_status_checked": bool(meta_dict.get("retraction_status_checked", False)),
                "retraction_verified": bool(meta_dict.get("retraction_verified", False)),
                "retraction_confirmed": bool(meta_dict.get("retraction_confirmed", meta_dict.get("is_retracted", False))),
                "retraction_source": str(meta_dict.get("retraction_source") or "none"),
                "retraction_signal": str(meta_dict.get("retraction_signal") or "not_checked"),
            }
            if ret_provenance["metadata_retrieved"]:
                uncertainty.metadata_retrieved_sources.append(sid)
            if ret_provenance["retraction_status_checked"]:
                uncertainty.retraction_checked_sources.append(sid)
            if ret_provenance["retraction_verified"]:
                uncertainty.retraction_verified_sources.append(sid)
            if ret_provenance["retraction_confirmed"]:
                uncertainty.retraction_confirmed_sources.append(sid)

            rec = _CandidateEligibility(
                item=item,
                source_id=sid,
                doc=cand_copy,
                status=EligibilityStatus.RETRIEVED,
                validity_result={
                    "passed": False,
                    "validity_weight": cand_copy["validity_weight"],
                    "composite_validity": 0.0,
                    "publication_year": meta_dict.get("publication_year"),
                    "is_year_verified": bool(meta_dict.get("is_year_verified", False)),
                    "raw_publication_year": meta_dict.get("raw_publication_year"),
                    "extracted_year_candidate": meta_dict.get("extracted_year_candidate"),
                    "year_source": meta_dict.get("year_source"),
                    "year_validation_status": meta_dict.get("year_validation_status"),
                    "year_validation_note": meta_dict.get("year_validation_note"),
                    "publication_type": meta_dict.get("publication_type"),
                    "metadata_source": meta_dict.get("metadata_source"),
                    **ret_provenance,
                },
                applicability_result={
                    "category": category,
                    "population": app_pop,
                    "setting": app_set,
                    "human_subject_status": app_status,
                    "legacy_tier": app_tier,
                    "source": app_source,
                    "is_inferred": app_inferred,
                    "is_uncertain": app_uncertain,
                    "conflicting_signals": app_conflicts,
                    "evaluated_for_policy": False,
                },
            )
            records.append(rec)

            if meta_dict.get("metadata_source") == "rule_based_fallback":
                uncertainty.missing_metadata_sources.append(sid)
                reason_codes.append(ReasonCode.INCOMPLETE_SOURCE_METADATA)
                rec.add_reason_code(ReasonCode.INCOMPLETE_SOURCE_METADATA)
            if meta_dict.get("publication_year") is None or not meta_dict.get("is_year_verified", False):
                uncertainty.unknown_year_sources.append(sid)
                reason_codes.append(ReasonCode.UNKNOWN_PUBLICATION_YEAR)
                if meta_dict.get("year_validation_status") in ("implausible", "malformed", "ambiguous"):
                    y_note = meta_dict.get("year_validation_note")
                    if isinstance(y_note, str) and y_note.strip():
                        uncertainty.warnings.append(f"[{sid}] {y_note}")
                rec.add_reason_code(ReasonCode.UNKNOWN_PUBLICATION_YEAR)
            if meta_dict.get("publication_type") == StudyType.UNKNOWN.value:
                uncertainty.unknown_study_design_sources.append(sid)
                reason_codes.append(ReasonCode.UNKNOWN_STUDY_DESIGN)
                rec.add_reason_code(ReasonCode.UNKNOWN_STUDY_DESIGN)
            if not meta_dict.get("retraction_verified", False):
                uncertainty.unverified_retraction_sources.append(sid)
                reason_codes.append(ReasonCode.UNVERIFIED_RETRACTION_STATUS)
                rec.add_reason_code(ReasonCode.UNVERIFIED_RETRACTION_STATUS)

            # Check integrity / retraction / EoC quarantine policy first
            is_ret = bool(meta_dict.get("is_retracted"))
            is_eoc = bool(meta_dict.get("has_expression_of_concern"))
            should_quarantine_eoc = is_eoc and bool(
                getattr(self.config, "quarantine_expression_of_concern", True)
            )
            if is_ret or should_quarantine_eoc:
                q_reason = (
                    "Retracted publication"
                    if is_ret
                    else "Editorial expression of concern"
                )
                q_code = (
                    ReasonCode.RETRACTED_SOURCE_QUARANTINED
                    if is_ret
                    else ReasonCode.EDITORIAL_CONCERN_QUARANTINED
                )
                cand_copy["composite_validity"] = 0.0
                cand_copy["quarantine_reason"] = q_reason
                reason_codes.append(q_code)
                rec.add_reason_code(q_code)
                if is_eoc and not tier_policy.allow_expression_of_concern_in_quorum:
                    uncertainty.expression_of_concern_excluded_sources.append(sid)
                    reason_codes.append(ReasonCode.EXPRESSION_OF_CONCERN_EXCLUDED_FROM_QUORUM)
                    rec.add_reason_code(ReasonCode.EXPRESSION_OF_CONCERN_EXCLUDED_FROM_QUORUM)
                raw_score_finite = (
                    getattr(item, "raw_score_diagnostic", None) is None
                    and not isinstance(item.score, bool)
                    and isinstance(item.score, (int, float))
                    and math.isfinite(item.score)
                )
                rec.status = EligibilityStatus.QUARANTINED
                rec.quorum_eligible = False
                rec.valid_for_conflict = False
                rec.score_calibration_result = {
                    "evaluated": False,
                    "passed": False,
                    "raw_score_finite": raw_score_finite,
                    "is_calibrated_probability": False,
                    "reason": "Skipped due to integrity quarantine",
                }
                rec.quarantine_result = {
                    "quarantined": True,
                    "reason": q_reason,
                    "is_retracted": is_ret,
                    "has_expression_of_concern": is_eoc,
                    "eoc_quarantined": bool(should_quarantine_eoc),
                    **ret_provenance,
                }
                rec.doc = self._sanitize_quarantined_doc(cand_copy, item)
                rec.doc["eligibility"] = rec.to_record_dict()
                continue

            norm_score = self._normalize_item_score(item)
            cand_copy["normalized_relevance"] = round(norm_score.normalized_score, 3)
            cand_copy["score_normalization"] = norm_score.to_dict()

            if norm_score.uncertainty_note and "Bare is_calibrated_probability=True" in norm_score.uncertainty_note:
                uncertainty.warnings.append(
                    f"Source {sid}: bare is_calibrated_probability=True ignored without validated ScoreContract."
                )
                reason_codes.append(ReasonCode.MISSING_CALIBRATION_CONTRACT)
                rec.add_reason_code(ReasonCode.MISSING_CALIBRATION_CONTRACT)

            # Reject non-finite, malformed, boolean, unknown-scale, contract-invalid, or out-of-domain scores
            if not norm_score.is_valid or norm_score.status != ScoreValidationStatus.OK:
                inv_reason = (
                    norm_score.uncertainty_note
                    or f"Invalid retrieval score ({norm_score.status.value})"
                )
                cand_copy["composite_validity"] = 0.0
                cand_copy["quarantine_reason"] = inv_reason
                status_to_code = {
                    ScoreValidationStatus.NONFINITE: ReasonCode.NON_FINITE_SCORE,
                    ScoreValidationStatus.OUT_OF_DOMAIN: ReasonCode.OUT_OF_DOMAIN_SCORE,
                    ScoreValidationStatus.INVALID_INPUT: ReasonCode.INVALID_SCORE,
                    ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT: ReasonCode.INVALID_NORMALIZED_SCORE,
                    ScoreValidationStatus.UNKNOWN_SCALE: ReasonCode.UNKNOWN_SCORE_SCALE,
                    ScoreValidationStatus.INVALID_SCORE_CONTRACT: ReasonCode.INVALID_SCORE_CONTRACT,
                }
                inv_code = status_to_code.get(norm_score.status, ReasonCode.INVALID_SCORE)
                reason_codes.append(inv_code)
                rec.add_reason_code(inv_code)
                if norm_score.scale == ScoreScale.RAW_UNCALIBRATED.value:
                    reason_codes.append(ReasonCode.UNCALIBRATED_SCORE_SCALE)
                    rec.add_reason_code(ReasonCode.UNCALIBRATED_SCORE_SCALE)
                    uncalibrated_scales_seen.add(norm_score.scale)
                if norm_score.status == ScoreValidationStatus.UNKNOWN_SCALE:
                    uncertainty.unknown_score_scale_sources.append(sid)
                else:
                    uncertainty.invalid_score_sources.append(sid)
                trace.append(
                    DecisionTraceStep(
                        stage="score_validation",
                        outcome="QUARANTINED_INVALID_SCORE",
                        details={
                            "source_id": sid,
                            "status": norm_score.status.value,
                            "scale": norm_score.scale,
                            "reason": norm_score.uncertainty_note,
                        },
                    )
                )
                rec.status = EligibilityStatus.INVALID
                rec.quorum_eligible = False
                rec.valid_for_conflict = False
                rec.score_calibration_result = {
                    "evaluated": True,
                    "passed": False,
                    "status": norm_score.status.value,
                    "scale": norm_score.scale,
                    "normalized_score": 0.0,
                    "is_calibrated_probability": False,
                    "method": norm_score.method,
                    "contract_valid": contract_valid,
                }
                rec.quarantine_result = {
                    "quarantined": True,
                    "reason": inv_reason,
                    "is_retracted": False,
                    "has_expression_of_concern": is_eoc,
                    "eoc_quarantined": False,
                    **ret_provenance,
                }
                rec.doc = self._sanitize_quarantined_doc(cand_copy, item, norm_score)
                rec.doc["eligibility"] = rec.to_record_dict()
                continue

            if not norm_score.is_calibrated_probability:
                uncalibrated_scales_seen.add(norm_score.scale)
                reason_codes.append(ReasonCode.UNCALIBRATED_SCORE_SCALE)
                rec.add_reason_code(ReasonCode.UNCALIBRATED_SCORE_SCALE)

            composite_validity = round(norm_score.normalized_score * cand_copy["validity_weight"], 3)
            cand_copy["composite_validity"] = composite_validity
            rec.validity_result["composite_validity"] = composite_validity

            use_raw_logit_gate = (
                (
                    norm_score.scale == ScoreScale.CROSS_ENCODER_LOGIT.value
                    and not (contract_valid and score_contract is not None and score_contract.normalizer is not None)
                )
                or self.config.enforce_raw_score_for_all_scales
            )
            if use_raw_logit_gate:
                relevance_ok = item.score >= tier_thresholds.min_score
            else:
                min_norm = (
                    tier_thresholds.min_normalized_relevance
                    if tier_thresholds.min_normalized_relevance is not None
                    else min(0.5, tier_thresholds.min_score)
                )
                relevance_ok = norm_score.normalized_score >= min_norm

            validity_ok = composite_validity >= tier_thresholds.min_paper_validity
            contract_matched = bool(
                contract_valid
                and score_contract is not None
                and score_contract.is_calibrated
                and norm_score.is_calibrated_probability
                and str(norm_score.scale).strip().lower() == score_contract.scale_name.strip().lower()
            )
            rec.score_calibration_result = {
                "evaluated": True,
                "passed": bool(relevance_ok and norm_score.is_valid),
                "status": norm_score.status.value,
                "scale": norm_score.scale,
                "normalized_score": round(norm_score.normalized_score, 3),
                "is_calibrated_probability": bool(norm_score.is_calibrated_probability),
                "method": norm_score.method,
                "contract_valid": contract_valid,
                "contract_matched": contract_matched,
                "relevance_ok": bool(relevance_ok),
                "validity_ok": bool(validity_ok),
            }

            if relevance_ok and validity_ok:
                rec.validity_result["passed"] = True
                rec.valid_for_conflict = True
                rec.quarantine_result = {
                    "quarantined": False,
                    "reason": None,
                    "is_retracted": False,
                    "has_expression_of_concern": is_eoc,
                    "eoc_quarantined": False,
                    **ret_provenance,
                }
                valid_records.append((rec, app_snapshot))
            else:
                if not relevance_ok:
                    reason_codes.append(ReasonCode.BELOW_RELEVANCE_THRESHOLD)
                    rec.add_reason_code(ReasonCode.BELOW_RELEVANCE_THRESHOLD)
                if not validity_ok:
                    reason_codes.append(ReasonCode.BELOW_INDIVIDUAL_VALIDITY_FLOOR)
                    rec.add_reason_code(ReasonCode.BELOW_INDIVIDUAL_VALIDITY_FLOOR)
                threshold_desc = (
                    f"Score {item.score:.2f} < {tier_thresholds.min_score:.2f}"
                    if use_raw_logit_gate
                    else f"NormalizedScore {norm_score.normalized_score:.2f} < {(tier_thresholds.min_normalized_relevance or 0.5):.2f}"
                )
                sub_reason = (
                    f"Sub-threshold ({threshold_desc} "
                    f"or Validity {composite_validity:.2f} < {tier_thresholds.min_paper_validity:.2f})"
                )
                cand_copy["quarantine_reason"] = sub_reason
                rec.status = EligibilityStatus.QUARANTINED
                rec.quorum_eligible = False
                rec.valid_for_conflict = False
                rec.quarantine_result = {
                    "quarantined": True,
                    "reason": sub_reason,
                    "is_retracted": False,
                    "has_expression_of_concern": is_eoc,
                    "eoc_quarantined": False,
                    **ret_provenance,
                }
                rec.doc = self._sanitize_quarantined_doc(cand_copy, item, norm_score)
                rec.doc["eligibility"] = rec.to_record_dict()

        uncertainty.uncalibrated_score_scales = sorted(uncalibrated_scales_seen)
        if uncertainty.invalid_score_sources:
            uncertainty.warnings.append(
                "One or more candidate sources had non-finite, invalid, or out-of-domain retrieval scores and were excluded."
            )
        if uncertainty.unknown_score_scale_sources:
            uncertainty.warnings.append(
                "One or more candidate sources declared an unknown, missing, or malformed score scale and were excluded."
            )
        if not self.config.thresholds_calibrated:
            uncertainty.warnings.append(
                "Risk-tier thresholds are uncalibrated research defaults, not clinically validated cutoffs."
            )
        if uncertainty.unverified_retraction_sources:
            uncertainty.warnings.append(
                "Retraction status was not verified against an external registry (e.g. Retraction Watch / PubMed XML CommentsCorrections) for all sources."
            )

        # 3b. Applicability eligibility & quorum partitioning (over valid_records only)
        enforcement_active = (
            not policy_disabled
            and (
                app_policy_cfg.mode != ApplicabilityEnforcementMode.HIGH_RISK_ONLY
                or risk_level == RiskLevel.HIGH
            )
            and (
                tier_policy.enforce_eligibility
                or tier_policy.require_human_applicability
                or tier_policy.abstain_on_unknown
                or self._has_restrictive_applicability_override(tier_policy)
            )
        )
        enforcement_trace_items: List[Dict[str, Any]] = []
        scope_warning_categories: List[str] = []

        if enforcement_active:
            reason_codes.append(ReasonCode.APPLICABILITY_ENFORCEMENT_APPLIED)

        for rec, snap in valid_records:
            cand = rec.doc
            csid = rec.source_id
            cmeta = cand.get("metadata", {})
            has_eoc = bool(cmeta.get("has_expression_of_concern", False))
            category = str(snap.get("_category", rec.applicability_result.get("category", "UNKNOWN")))
            is_eligible, counted_in_quorum, elig_status, item_codes = self._evaluate_candidate_applicability_policy(
                category=category,
                snapshot=snap,
                has_eoc=has_eoc,
                tier_policy=tier_policy,
                risk_level=risk_level,
                enforcement_active=enforcement_active,
            )

            if not is_eligible:
                rec.status = EligibilityStatus.VALID_BUT_INELIGIBLE
                rec.quorum_eligible = False
            elif not counted_in_quorum:
                rec.status = EligibilityStatus.ELIGIBLE
                rec.quorum_eligible = False
            else:
                rec.status = EligibilityStatus.QUORUM_ELIGIBLE
                rec.quorum_eligible = True

            rec.extend_reason_codes(item_codes)
            rec.applicability_result.update({
                "evaluated_for_policy": True,
                "policy_eligible": is_eligible,
                "counted_in_quorum": counted_in_quorum,
                "policy_status": elig_status,
                "enforcement_active": enforcement_active,
                "policy_mode": uncertainty.applicability_enforcement_mode,
            })

            cand["applicability_eligibility"] = {
                "category": category,
                "eligible": is_eligible,
                "counted_in_quorum": counted_in_quorum,
                "status": elig_status,
                "exclusion_reason_codes": [rc.value for rc in item_codes if not is_eligible],
                "policy_mode": uncertainty.applicability_enforcement_mode,
            }
            cand["eligibility"] = rec.to_record_dict()

            if has_eoc and not is_eligible and csid not in uncertainty.expression_of_concern_excluded_sources:
                uncertainty.expression_of_concern_excluded_sources.append(csid)
            elif has_eoc and is_eligible and counted_in_quorum:
                uncertainty.warnings.append(
                    f"Source {csid} carries an editorial expression of concern and was admitted per configured quorum policy."
                )

            if is_eligible:
                uncertainty.applicability_eligible_sources.append(csid)
                if counted_in_quorum:
                    uncertainty.applicability_quorum_sources.append(csid)
                for rc in item_codes:
                    if rc == ReasonCode.NONHUMAN_EVIDENCE_PERMITTED_WITH_WARNING:
                        scope_warning_categories.append(f"{csid}:{category}")
                        if getattr(self.config, "emit_applicability_reason_codes", False):
                            reason_codes.append(rc)
                    else:
                        reason_codes.append(rc)
            else:
                uncertainty.applicability_excluded_sources.append(csid)
                reason_codes.extend(item_codes)

            enforcement_trace_items.append({
                "source_id": csid,
                "structured_applicability": {
                    k: v for k, v in snap.items() if not str(k).startswith("_")
                },
                "category": category,
                "eligibility_status": elig_status,
                "unified_status": rec.status.value,
                "counted_in_quorum": counted_in_quorum,
                "exclusion_reason_codes": [rc.value for rc in item_codes if not is_eligible],
                "policy_applied": tier_policy.to_dict(),
            })

        # Derive all candidate partitions and validity sums from the single unified record set
        quarantined_candidates = [
            r.doc for r in records if r.status in (EligibilityStatus.INVALID, EligibilityStatus.QUARANTINED)
        ]
        valid_candidates = [r.doc for r in records if r.valid_for_conflict]
        ineligible_candidates = [
            r.doc for r in records if r.status == EligibilityStatus.VALID_BUT_INELIGIBLE
        ]
        eligible_candidates = [
            r.doc
            for r in records
            if r.status in (EligibilityStatus.ELIGIBLE, EligibilityStatus.QUORUM_ELIGIBLE)
        ]
        quorum_candidates = [
            r.doc for r in records if r.status == EligibilityStatus.QUORUM_ELIGIBLE
        ]
        mechanistic_candidates = [
            r.doc
            for r in records
            if r.status == EligibilityStatus.VALID_BUT_INELIGIBLE
            and r.applicability_result.get("category") in (
                "ANIMAL",
                "CELL_TISSUE",
                "NON_CELLULAR_BIOLOGICAL",
                "HUMAN_DERIVED_MATERIAL",
            )
        ]

        valid_cumulative_validity = sum(c["composite_validity"] for c in valid_candidates)

        if scope_warning_categories and tier_policy.emit_scope_warnings:
            uncertainty.warnings.append(
                "Non-human, secondary-data, mixed, or unknown-applicability sources were permitted under "
                f"{risk_level.value}-risk policy ({', '.join(scope_warning_categories)})."
            )

        if ineligible_candidates:
            uncertainty.warnings.append(
                f"{len(ineligible_candidates)} valid candidate(s) were excluded from {risk_level.value}-risk "
                "authorizing quorum by applicability policy and preserved in diagnostics/conflict analysis."
            )

        verified_candidates = list(quorum_candidates)
        cumulative_validity = sum(c["composite_validity"] for c in quorum_candidates)
        eligibility_summary = _summarize_eligibility_records(
            records,
            cumulative_validity=cumulative_validity,
            valid_cumulative_validity=valid_cumulative_validity,
        )

        # Populate applied calibration metadata strictly for eligible evidence whose
        # scores were actually matched, validated, and transformed by a calibrated contract.
        def _is_contract_calibrated_candidate(cand: dict) -> bool:
            if not (contract_valid and score_contract is not None and score_contract.is_calibrated):
                return False
            sn = cand.get("score_normalization", {})
            return (
                bool(sn.get("is_calibrated_probability", False))
                and str(sn.get("scale", "")).strip().lower() == score_contract.scale_name.strip().lower()
            )

        applied_calibrated_sources: List[str] = []
        seen_applied = set()
        for cand in verified_candidates:
            if _is_contract_calibrated_candidate(cand):
                csid = str(cand.get("source_id", cand.get("pmid", "")))
                if csid not in seen_applied:
                    seen_applied.add(csid)
                    applied_calibrated_sources.append(csid)

        if applied_calibrated_sources and contract_valid and score_contract is not None and score_contract.calibration_provenance is not None:
            uncertainty.calibrated_sources = applied_calibrated_sources
            uncertainty.calibrated_contract_id = (
                score_contract.contract_id or score_contract.calibration_provenance.calibration_dataset
            )
            uncertainty.calibration_method = score_contract.calibration_provenance.method
            uncertainty.calibration_provenance = score_contract.calibration_provenance.to_dict()
            if len(applied_calibrated_sources) < len(verified_candidates):
                uncertainty.warnings.append(
                    "GateConfig applies a single gate-wide ScoreContract; only matching eligible sources received calibrated provenance."
                )

        deduped_app_codes = _dedupe_codes(app_reason_codes)
        if getattr(self.config, "emit_applicability_reason_codes", False):
            reason_codes.extend(deduped_app_codes)

        app_outcome = (
            "CONFLICTING"
            if uncertainty.conflicting_applicability_sources
            else ("OBSERVED_WITH_UNCERTAINTY" if (uncertainty.unknown_applicability_sources or uncertainty.non_human_evidence_sources) else "OBSERVED")
        )
        trace.append(
            DecisionTraceStep(
                stage="applicability_classification",
                outcome=app_outcome,
                details={
                    "enforcement_mode": (
                        "observational_only" if not enforcement_active else "enforced"
                    ),
                    "documents": app_trace_rows,
                    "diagnostic_reason_codes": [rc.value for rc in deduped_app_codes],
                },
            )
        )
        trace.append(
            DecisionTraceStep(
                stage="applicability_enforcement",
                outcome=(
                    "DISABLED"
                    if policy_disabled
                    else (
                        "ENFORCED_ALL_ELIGIBLE"
                        if enforcement_active and not ineligible_candidates
                        else (
                            "ENFORCED_WITH_EXCLUSIONS"
                            if enforcement_active
                            else "PERMISSIVE_WITH_SCOPE_TRACKING"
                        )
                    )
                ),
                details={
                    "mode": uncertainty.applicability_enforcement_mode,
                    "risk_level": risk_level.value,
                    "enforcement_active": enforcement_active,
                    "policy_used": tier_policy.to_dict(),
                    "retrieved_count": eligibility_summary["retrieved_count"],
                    "valid_count": eligibility_summary["valid_count"],
                    "eligible_count": eligibility_summary["eligible_count"],
                    "ineligible_count": eligibility_summary["ineligible_count"],
                    "quorum_count": eligibility_summary["quorum_count"],
                    "quorum_counted_count": eligibility_summary["quorum_count"],
                    "eligible_source_ids": list(eligibility_summary["eligible_source_ids"]),
                    "excluded_source_ids": list(eligibility_summary["ineligible_source_ids"]),
                    "quorum_source_ids": list(eligibility_summary["quorum_source_ids"]),
                    "eligible_sufficient_for_quorum": (
                        len(quorum_candidates) >= tier_thresholds.min_quorum
                        and cumulative_validity >= tier_thresholds.min_cumulative_validity
                    ),
                    "items": enforcement_trace_items,
                },
            )
        )

        trace.append(
            DecisionTraceStep(
                stage="evidence_filtering",
                outcome="PASS" if len(quorum_candidates) >= tier_thresholds.min_quorum else "FAIL_QUORUM",
                details={
                    "retrieved_count": eligibility_summary["retrieved_count"],
                    "invalid_count": eligibility_summary["invalid_count"],
                    "valid_count": eligibility_summary["valid_count"],
                    "verified_count": eligibility_summary["verified_count"],
                    "eligible_count": eligibility_summary["eligible_count"],
                    "ineligible_count": eligibility_summary["ineligible_count"],
                    "quorum_count": eligibility_summary["quorum_count"],
                    "quarantined_count": eligibility_summary["quarantined_count"],
                    "invalid_source_ids": list(eligibility_summary["invalid_source_ids"]),
                    "quarantined_source_ids": list(eligibility_summary["quarantined_source_ids"]),
                    "valid_source_ids": list(eligibility_summary["valid_source_ids"]),
                    "eligible_source_ids": list(eligibility_summary["eligible_source_ids"]),
                    "ineligible_source_ids": list(eligibility_summary["ineligible_source_ids"]),
                    "quorum_source_ids": list(eligibility_summary["quorum_source_ids"]),
                    "verified_source_ids": list(eligibility_summary["verified_source_ids"]),
                    "cumulative_validity": round(cumulative_validity, 3),
                    "valid_cumulative_validity": round(valid_cumulative_validity, 3),
                },
            )
        )
        trace.append(
            DecisionTraceStep(
                stage="evidence_eligibility",
                outcome=(
                    "QUORUM_SATISFIED"
                    if (
                        len(quorum_candidates) >= tier_thresholds.min_quorum
                        and cumulative_validity >= tier_thresholds.min_cumulative_validity
                    )
                    else "BELOW_QUORUM"
                ),
                details=eligibility_summary,
            )
        )

        def _make_gate_result(
            *,
            decision: GateDecision,
            conflict_assessment: ConflictAssessment,
            reason_text: str,
        ) -> TriStateGateResult:
            return TriStateGateResult(
                decision=decision,
                risk_level=risk_level,
                risk_assessment=risk_assessment,
                cumulative_validity=cumulative_validity,
                verified_evidence=verified_candidates,
                quarantined_evidence=quarantined_candidates,
                conflict_assessment=conflict_assessment,
                reason=reason_text,
                legacy_gate_accepted=legacy_accepted,
                reason_codes=_dedupe_codes(reason_codes),
                uncertainty=uncertainty,
                trace=trace,
                mechanistic_evidence=mechanistic_candidates,
                valid_evidence=valid_candidates,
                eligible_evidence=eligible_candidates,
                ineligible_evidence=ineligible_candidates,
                quorum_evidence=quorum_candidates,
                eligibility_records=eligibility_summary["records"],
            )

        # 4. Independent Conflict Detection across ALL valid_candidates (independent of human quorum eligibility)
        conflict_assessment = ConflictAssessment(
            has_conflict=False,
            comparison_outcome="INSUFFICIENT_CONTEXT",
        )
        if (
            len(valid_candidates) >= tier_thresholds.min_quorum
            and valid_cumulative_validity >= tier_thresholds.min_cumulative_validity
        ):
            conflict_assessment = self.conflict_detector.detect_conflicts(valid_candidates)

            if len(valid_candidates) >= 2 and getattr(conflict_assessment, "is_heuristic_only", False):
                uncertainty.heuristic_components_used.append("rule_based_conflict_detector")
                reason_codes.append(ReasonCode.HEURISTIC_CONFLICT_USED)
            missing_pico = getattr(conflict_assessment, "missing_pico_sources", [])
            if missing_pico:
                uncertainty.missing_pico_sources = list(missing_pico)
                reason_codes.append(ReasonCode.MISSING_PICO_METADATA)

            if getattr(conflict_assessment, "has_trend_only_exclusion", False):
                reason_codes.append(ReasonCode.TREND_ONLY_EXCLUDED_FROM_CONFLICT)
            if getattr(conflict_assessment, "is_population_divergence", False):
                reason_codes.append(ReasonCode.POPULATION_DIVERGENCE)
            if getattr(conflict_assessment, "is_outcome_divergence", False):
                reason_codes.append(ReasonCode.OUTCOME_DIVERGENCE)
            if getattr(conflict_assessment, "is_duration_divergence", False):
                reason_codes.append(ReasonCode.DURATION_DIVERGENCE)
            if getattr(conflict_assessment, "is_intervention_divergence", False):
                reason_codes.append(ReasonCode.INTERVENTION_DIVERGENCE)

            skipped_for_conflict = list(getattr(conflict_assessment, "skipped_low_validity_sources", []) or [])
            if skipped_for_conflict:
                uncertainty.warnings.append(
                    f"Conflict detector skipped {len(skipped_for_conflict)} valid source(s) below configured "
                    f"min_validity_for_conflict ({', '.join(skipped_for_conflict)})."
                )

            raw_outcome = getattr(conflict_assessment, "comparison_outcome", "UNSPECIFIED")
            if conflict_assessment.has_conflict:
                trace_conflict_outcome = "CONFLICT"
            elif raw_outcome in ("CONSISTENT", "INCOMPARABLE", "INSUFFICIENT_CONTEXT"):
                trace_conflict_outcome = raw_outcome
            elif (
                getattr(conflict_assessment, "is_population_divergence", False)
                or getattr(conflict_assessment, "is_outcome_divergence", False)
                or getattr(conflict_assessment, "is_duration_divergence", False)
                or getattr(conflict_assessment, "is_intervention_divergence", False)
            ):
                trace_conflict_outcome = "INCOMPARABLE"
            elif len(valid_candidates) < 2:
                trace_conflict_outcome = "INSUFFICIENT_CONTEXT"
            else:
                trace_conflict_outcome = "CONCORDANT"

            trace.append(
                DecisionTraceStep(
                    stage="conflict_detection",
                    outcome=trace_conflict_outcome,
                    details={
                        "evaluated_valid_count": len(valid_candidates),
                        "valid_source_ids": list(eligibility_summary["valid_source_ids"]),
                        "quorum_source_ids": list(eligibility_summary["quorum_source_ids"]),
                        "evaluated_pair_count": getattr(conflict_assessment, "evaluated_pair_count", 0),
                        "comparable_pair_count": getattr(conflict_assessment, "comparable_pair_count", 0),
                        "consistent_pair_count": getattr(conflict_assessment, "consistent_pair_count", 0),
                        "incomparable_pair_count": getattr(conflict_assessment, "incomparable_pair_count", 0),
                        "insufficient_context_pair_count": getattr(conflict_assessment, "insufficient_context_pair_count", 0),
                        "skipped_low_validity_sources": skipped_for_conflict,
                        "conflicting_pairs": conflict_assessment.conflicting_pairs,
                        "divergence_reasons": list(getattr(conflict_assessment, "divergence_reasons", []) or []),
                        "is_heuristic_only": getattr(conflict_assessment, "is_heuristic_only", True),
                    },
                )
            )

            if conflict_assessment.has_conflict:
                reason_codes.append(ReasonCode.CLINICAL_CONFLICT_DETECTED)
                reason = (
                    f"Clinical disagreement detected between top valid papers: "
                    f"{conflict_assessment.conflict_summary}"
                )
                trace.append(
                    DecisionTraceStep(stage="gate_decision", outcome=GateDecision.CONFLICT.value, details={"reason": reason})
                )
                return _make_gate_result(
                    decision=GateDecision.CONFLICT,
                    conflict_assessment=conflict_assessment,
                    reason_text=reason,
                )

        # 5. Eligible Quorum check
        if len(quorum_candidates) < tier_thresholds.min_quorum:
            if ineligible_candidates and (
                tier_policy.require_human_applicability or risk_level == RiskLevel.HIGH or enforcement_active
            ):
                reason_codes.append(ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE)
            reason_codes.append(ReasonCode.INSUFFICIENT_QUORUM)
            excl_note = (
                f" ({len(ineligible_candidates)} valid candidate(s) excluded by applicability policy)"
                if ineligible_candidates
                else ""
            )
            reason = (
                f"Insufficient eligible evidence quorum: {len(quorum_candidates)}/{tier_thresholds.min_quorum} "
                f"qualifying papers for {risk_level.value} risk query{excl_note}."
                if ineligible_candidates
                else (
                    f"Insufficient evidence quorum: {len(quorum_candidates)}/{tier_thresholds.min_quorum} "
                    f"qualifying papers for {risk_level.value} risk query."
                )
            )
            trace.append(
                DecisionTraceStep(stage="gate_decision", outcome=GateDecision.ABSTAIN.value, details={"reason": reason})
            )
            return _make_gate_result(
                decision=GateDecision.ABSTAIN,
                conflict_assessment=ConflictAssessment(has_conflict=False),
                reason_text=reason,
            )

        # 6. Eligible Cumulative validity check
        if cumulative_validity < tier_thresholds.min_cumulative_validity:
            if ineligible_candidates and (
                tier_policy.require_human_applicability or risk_level == RiskLevel.HIGH or enforcement_active
            ):
                reason_codes.append(ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE)
            reason_codes.append(ReasonCode.INSUFFICIENT_CUMULATIVE_VALIDITY)
            reason = (
                f"Insufficient cumulative evidence validity: {cumulative_validity:.2f}/"
                f"{tier_thresholds.min_cumulative_validity:.2f} for {risk_level.value} risk query."
            )
            trace.append(
                DecisionTraceStep(stage="gate_decision", outcome=GateDecision.ABSTAIN.value, details={"reason": reason})
            )
            return _make_gate_result(
                decision=GateDecision.ABSTAIN,
                conflict_assessment=ConflictAssessment(has_conflict=False),
                reason_text=reason,
            )

        # 7. Risk-aware score semantics & calibration authorization check
        uncertified_sources = [
            str(cand.get("source_id", cand.get("pmid", "")))
            for cand in verified_candidates
            if not _is_contract_calibrated_candidate(cand)
        ]
        enforce_high_risk_contract = (
            risk_level == RiskLevel.HIGH
            and self.config.require_calibrated_contract_for_high_risk
            and not self.config.allow_uncalibrated_high_risk
            and not self.config.legacy_compatibility_mode
        )
        contract_forbids_high_risk = (
            risk_level == RiskLevel.HIGH
            and contract_valid
            and score_contract is not None
            and not score_contract.effective_allows_high_risk
        )

        if enforce_high_risk_contract and (uncertified_sources or contract_forbids_high_risk):
            missing_list = uncertified_sources or [
                str(cand.get("source_id", cand.get("pmid", ""))) for cand in verified_candidates
            ]
            seen_missing = set()
            deduped_missing: List[str] = []
            for src in missing_list:
                if src not in seen_missing:
                    seen_missing.add(src)
                    deduped_missing.append(src)
            uncertainty.high_risk_score_authorization_blocked = True
            uncertainty.missing_calibration_sources = deduped_missing
            uncertainty.warnings.append(
                "HIGH-risk ANSWER blocked: retrieval scores lack a validated calibrated ScoreContract permitting HIGH-risk use."
            )
            reason_codes.extend([
                ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED,
                ReasonCode.MISSING_CALIBRATION_CONTRACT,
            ])
            reason = (
                "Abstaining on HIGH-risk query: retrieved scores lack a structurally validated "
                f"calibrated ScoreContract permitting HIGH-risk authorization "
                f"(scales: {', '.join(sorted(uncalibrated_scales_seen)) or 'unverified'})."
            )
            trace.append(
                DecisionTraceStep(
                    stage="high_risk_score_authorization",
                    outcome="BLOCKED_ABSTAIN",
                    details={
                        "missing_calibration_sources": deduped_missing,
                        "uncalibrated_scales": sorted(uncalibrated_scales_seen),
                        "contract_present": score_contract is not None,
                        "contract_allows_high_risk": (
                            score_contract.effective_allows_high_risk if contract_valid and score_contract else False
                        ),
                    },
                )
            )
            trace.append(
                DecisionTraceStep(stage="gate_decision", outcome=GateDecision.ABSTAIN.value, details={"reason": reason})
            )
            return _make_gate_result(
                decision=GateDecision.ABSTAIN,
                conflict_assessment=conflict_assessment,
                reason_text=reason,
            )

        if contract_valid and score_contract is not None and score_contract.is_calibrated and not uncertified_sources:
            reason_codes.append(ReasonCode.VALIDATED_CALIBRATION_CONTRACT_ACCEPTED)
            trace.append(
                DecisionTraceStep(
                    stage="score_authorization",
                    outcome="CALIBRATED_CONTRACT_AUTHORIZED",
                    details={
                        "contract_id": uncertainty.calibrated_contract_id,
                        "calibration_method": uncertainty.calibration_method,
                        "is_empirically_verified_by_toolkit": False,
                    },
                )
            )
        elif risk_level == RiskLevel.HIGH:
            trace.append(
                DecisionTraceStep(
                    stage="high_risk_score_authorization",
                    outcome="OVERRIDE_ALLOWED",
                    details={
                        "allow_uncalibrated_high_risk": self.config.allow_uncalibrated_high_risk,
                        "legacy_compatibility_mode": self.config.legacy_compatibility_mode,
                        "require_calibrated_contract_for_high_risk": self.config.require_calibrated_contract_for_high_risk,
                    },
                )
            )

        # 8. All criteria satisfied -> ANSWER
        comp_outcome = getattr(conflict_assessment, "comparison_outcome", "UNSPECIFIED")
        has_any_divergence = (
            getattr(conflict_assessment, "is_population_divergence", False)
            or getattr(conflict_assessment, "is_outcome_divergence", False)
            or getattr(conflict_assessment, "is_duration_divergence", False)
            or getattr(conflict_assessment, "is_intervention_divergence", False)
        )
        if len(valid_candidates) < 2:
            reason_codes.append(ReasonCode.INSUFFICIENT_CONFLICT_CONTEXT)
        elif comp_outcome == "CONSISTENT" or (comp_outcome == "UNSPECIFIED" and not has_any_divergence):
            reason_codes.append(ReasonCode.CONFLICT_CONCORDANT_EVIDENCE)
        elif comp_outcome == "INCOMPARABLE" or has_any_divergence:
            reason_codes.append(ReasonCode.INCOMPARABLE_EVIDENCE)
        else:
            reason_codes.append(ReasonCode.INSUFFICIENT_CONFLICT_CONTEXT)
        reason_codes.append(ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE)
        reason = (
            f"Verified reliable evidence available: {len(verified_candidates)} papers, "
            f"cumulative validity {cumulative_validity:.2f} for {risk_level.value} risk query."
        )
        trace.append(
            DecisionTraceStep(stage="gate_decision", outcome=GateDecision.ANSWER.value, details={"reason": reason})
        )
        return _make_gate_result(
            decision=GateDecision.ANSWER,
            conflict_assessment=conflict_assessment,
            reason_text=reason,
        )

    def shadow_compare(
        self,
        query: str,
        reranked_results: Sequence[Any],
    ) -> dict:
        """
        Execute side-by-side comparison between legacy binary gate and tri-state gate.
        Does NOT alter execution; returns diagnostic comparison metrics.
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
            elif legacy_state == "ABSTAIN" and new_state == "CONFLICT":
                divergence_type = (
                    "CONFLICT_DETECTED_FROM_ABSTAIN (Legacy abstained on threshold/quorum, New flagged controversy)"
                )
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
            "reason_codes": [rc.value for rc in result.reason_codes],
        }


_DEFAULT_GATE = TriStateEvidenceGate()


def evaluate_tri_state_gate(
    query: str,
    reranked_results: Sequence[Any],
    gate: Optional[TriStateEvidenceGate] = None,
) -> TriStateGateResult:
    """Convenience functional interface to evaluate evidence using the tri-state gate."""
    engine = gate or _DEFAULT_GATE
    return engine.evaluate(query, reranked_results)


def shadow_mode_comparison(
    query: str,
    reranked_results: Sequence[Any],
    gate: Optional[TriStateEvidenceGate] = None,
) -> dict:
    """Convenience functional interface to run a shadow-mode comparison."""
    engine = gate or _DEFAULT_GATE
    return engine.shadow_compare(query, reranked_results)
