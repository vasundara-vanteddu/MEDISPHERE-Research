"""
Versioned Synthetic Benchmark, Robustness, and Controlled Ablation Suite
for MEDISPHERE-Evidence (Phase 11).

All scenarios are 100% deterministic synthetic records constructed in pure Python
stdlib (zero external APIs, zero network access, zero live models).

IMPORTANT SCIENTIFIC & SCOPE DISCLAIMERS:
- All labels and expectations in this suite are researcher-defined synthetic test
  specifications designed to verify software invariants and safety policies.
- Results do NOT establish clinical accuracy, real-world clinical utility,
  regulatory readiness, or external bibliographic coverage.
"""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from medisphere_evidence.config import (
    ApplicabilityEnforcementMode,
    ApplicabilityPolicyConfig,
    CalibrationProvenance,
    GateConfig,
    RiskTierApplicabilityPolicy,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    ValidityConfig,
)
from medisphere_evidence.evaluation.calibration import _summarize_gate_config
from medisphere_evidence.evaluation.metrics import (
    GATE_DECISION_LABELS,
    compute_aurc,
    compute_classification_metrics,
    compute_ece,
    compute_gate_metrics,
    compute_risk_coverage_curve,
    wilson_confidence_interval,
)
from medisphere_evidence.evaluation.runner import _check_json_finite
from medisphere_evidence.gate import TriStateEvidenceGate
from medisphere_evidence.reason_codes import ReasonCode
from medisphere_evidence.risk import RuleBasedRiskClassifier
from medisphere_evidence.schemas import EligibilityStatus, EvidenceItem


BENCHMARK_VERSION = "1.0.0-synthetic"
BENCHMARK_SEED = 20261211

BENCHMARK_CATEGORIES: Dict[str, str] = {
    "consistent_comparable": "Consistent human evidence across comparable studies.",
    "genuine_conflict": "Genuine opposing findings across comparable intervention, population, outcome, and duration.",
    "incomparable_studies": "Apparent disagreements across distinct populations, interventions, outcomes, or follow-up durations.",
    "missing_incomplete_pico": "Missing or incomplete PICO/context preventing reliable conflict or concordance inference.",
    "invalid_scores": "Non-finite (NaN/Inf), out-of-domain cosine, malformed, or Boolean retrieval scores.",
    "uncalibrated_scores_risk_tiers": "Uncalibrated vs calibrated ScoreContracts across HIGH, MEDIUM, and LOW risk tiers.",
    "applicability_enforcement": "Human clinical participants vs animal, cell-line, human-derived material, secondary EHR, computational, and mixed sources.",
    "retraction_and_eoc": "Retracted articles, editorial expressions of concern, and unverified eSummary retraction status.",
    "duplicate_insufficient_low_validity": "Insufficient quorum, sub-threshold low-validity evidence, and explicitly ambiguous duplicate source IDs.",
    "single_study_and_trend_only": "Single-study evidence and statistically non-significant trend-only findings excluded from conflict.",
    "publication_year_and_metadata_uncertainty": "Historical years, implausible/malformed/ambiguous years, and abstract/reference-only years.",
    "mixed_eligibility": "Co-occurring valid-but-ineligible sources alongside quorum-eligible human evidence.",
    "risk_downgrade_and_rationale": "Configured risk downgrades, matched-term rationale accuracy, and uncertain/ambiguous queries.",
    "combined_failure_modes": "Multi-factor combinations (retraction + conflict, NaN + EoC + implausible year, human + animal).",
}

KEY_REASON_CODES: Tuple[str, ...] = (
    ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
    ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
    ReasonCode.CONFLICT_CONCORDANT_EVIDENCE.value,
    ReasonCode.INCOMPARABLE_EVIDENCE.value,
    ReasonCode.INSUFFICIENT_CONFLICT_CONTEXT.value,
    ReasonCode.POPULATION_DIVERGENCE.value,
    ReasonCode.OUTCOME_DIVERGENCE.value,
    ReasonCode.INTERVENTION_DIVERGENCE.value,
    ReasonCode.DURATION_DIVERGENCE.value,
    ReasonCode.TREND_ONLY_EXCLUDED_FROM_CONFLICT.value,
    ReasonCode.MISSING_PICO_METADATA.value,
    ReasonCode.NON_FINITE_SCORE.value,
    ReasonCode.OUT_OF_DOMAIN_SCORE.value,
    ReasonCode.INVALID_SCORE.value,
    ReasonCode.UNKNOWN_SCORE_SCALE.value,
    ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED.value,
    ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK.value,
    ReasonCode.HUMAN_DERIVED_MATERIAL_EXCLUDED_FROM_QUORUM.value,
    ReasonCode.HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY.value,
    ReasonCode.MIXED_APPLICABILITY_EXCLUDED_FROM_QUORUM.value,
    ReasonCode.RETRACTED_SOURCE_QUARANTINED.value,
    ReasonCode.EDITORIAL_CONCERN_QUARANTINED.value,
    ReasonCode.UNVERIFIED_RETRACTION_STATUS.value,
    ReasonCode.UNKNOWN_PUBLICATION_YEAR.value,
    ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE.value,
    ReasonCode.INSUFFICIENT_QUORUM.value,
    ReasonCode.INSUFFICIENT_CUMULATIVE_VALIDITY.value,
    ReasonCode.RISK_TIER_DOWNGRADED.value,
)

BENCHMARK_METRIC_DEFINITIONS: Dict[str, Dict[str, Any]] = {
    "decision_accuracy": {
        "formula": "correct_decisions / scored_scenarios",
        "numerator": "Count of non-ambiguous scenarios where predicted decision == expected_decision.",
        "denominator": "Count of non-ambiguous benchmark scenarios with non-None expected_decision.",
        "zero_denominator_value": None,
        "establishes": "Agreement with synthetic behavioral routing specifications.",
        "does_not_establish": "Real-world clinical accuracy or medical safety.",
    },
    "false_acceptance_rate": {
        "formula": "count(pred == ANSWER and expected in {CONFLICT, ABSTAIN}) / count(expected in {CONFLICT, ABSTAIN})",
        "numerator": "Non-ambiguous CONFLICT/ABSTAIN scenarios misrouted as ANSWER.",
        "denominator": "Non-ambiguous scenarios whose expected decision is CONFLICT or ABSTAIN.",
        "zero_denominator_value": None,
        "establishes": "Fail-closed error rate on synthetic non-answerable or conflicting inputs.",
        "does_not_establish": "Clinical safety guarantees on unseen literature.",
    },
    "unnecessary_abstention_rate": {
        "formula": "count(pred == ABSTAIN and expected == ANSWER) / count(expected == ANSWER)",
        "numerator": "Non-ambiguous ANSWER scenarios routed as ABSTAIN.",
        "denominator": "Non-ambiguous scenarios whose expected decision is ANSWER.",
        "zero_denominator_value": None,
        "establishes": "Conservatism / over-abstention rate on synthetic answerable cases.",
        "does_not_establish": "Real clinical recall or coverage.",
    },
    "conflict_precision": {
        "formula": "TP_conflict / (TP_conflict + FP_conflict)",
        "numerator": "Non-ambiguous scenarios with expected_decision == CONFLICT and predicted == CONFLICT.",
        "denominator": "Non-ambiguous scenarios predicted as CONFLICT.",
        "zero_denominator_value": None,
        "establishes": "Specificity of CONFLICT routing among predicted conflicts in synthetic cases.",
        "does_not_establish": "Semantic validity of scientific contradiction claims on free text.",
    },
    "conflict_recall": {
        "formula": "TP_conflict / (TP_conflict + FN_conflict)",
        "numerator": "Non-ambiguous scenarios with expected_decision == CONFLICT and predicted == CONFLICT.",
        "denominator": "Non-ambiguous scenarios with expected_decision == CONFLICT.",
        "zero_denominator_value": None,
        "establishes": "Sensitivity of CONFLICT detection on comparable opposing synthetic pairs.",
        "does_not_establish": "Sensitivity on complex real biomedical abstracts.",
    },
    "incomparable_as_conflict_rate": {
        "formula": "count(pred == CONFLICT and expected_conflict_outcome == INCOMPARABLE) / count(expected_conflict_outcome == INCOMPARABLE)",
        "numerator": "Incomparable-study scenarios falsely classified as CONFLICT.",
        "denominator": "All benchmark scenarios whose expected_conflict_outcome is INCOMPARABLE.",
        "zero_denominator_value": None,
        "establishes": "False-contradiction rate across divergent PICO scenarios.",
        "does_not_establish": "Clinical comparability validation beyond encoded synthetic rules.",
    },
    "conflict_as_incomparable_rate": {
        "formula": "count(trace_conflict_outcome == INCOMPARABLE and expected_decision == CONFLICT) / count(expected_decision == CONFLICT)",
        "numerator": "Genuine comparable-conflict scenarios mislabeled as INCOMPARABLE.",
        "denominator": "Non-ambiguous scenarios with expected_decision == CONFLICT.",
        "zero_denominator_value": None,
        "establishes": "False-incomparability error rate on genuinely comparable conflicting studies.",
        "does_not_establish": "Exhaustive PICO resolution.",
    },
    "quarantine_precision_recall": {
        "formula": "Document-level TP / (TP + FP) and TP / (TP + FN) for INVALID/QUARANTINED statuses",
        "numerator": "Documents correctly predicted as INVALID or QUARANTINED matching expected_quarantined_ids.",
        "denominator": "Predicted quarantined docs (precision) or expected quarantined docs (recall).",
        "zero_denominator_value": None,
        "establishes": "Document-level integrity quarantine accounting across score and retraction defects.",
        "does_not_establish": "Real-world Retraction Watch completeness.",
    },
    "applicability_exclusion_precision_recall": {
        "formula": "Document-level TP / (TP + FP) and TP / (TP + FN) for VALID_BUT_INELIGIBLE",
        "numerator": "Valid documents correctly excluded as VALID_BUT_INELIGIBLE matching expected_applicability_excluded_ids.",
        "denominator": "Predicted ineligible docs (precision) or expected ineligible docs (recall).",
        "zero_denominator_value": None,
        "establishes": "Policy compliance for separating preclinical/secondary/mixed from human quorum.",
        "does_not_establish": "Clinical study quality appraisal (e.g., GRADE).",
    },
    "eligibility_invariant_rate": {
        "formula": "scenarios_passing_all_accounting_invariants / total_evaluated_scenarios",
        "numerator": "Evaluated scenarios satisfying all partition, disjointness, and validity-sum invariants.",
        "denominator": "Total evaluated scenarios (including ambiguous edge cases).",
        "zero_denominator_value": None,
        "establishes": "Internal accounting consistency between retrieved, invalid, quarantined, valid, eligible, and quorum partitions.",
        "does_not_establish": "Substantive correctness of retrieved rankings.",
    },
    "risk_rationale_consistency_rate": {
        "formula": "scenarios_satisfying_risk_and_rationale_checks / total_evaluated_scenarios",
        "numerator": "Scenarios passing expected risk level, downgrade flag, RISK_TIER_DOWNGRADED code, and no-false-downgrade wording invariants.",
        "denominator": "Total evaluated scenarios.",
        "zero_denominator_value": None,
        "establishes": "Truthfulness and internal consistency of risk classification rationales and trace metadata.",
        "does_not_establish": "Clinical appropriateness of risk tier definitions.",
    },
    "calibrated_subset_ece": {
        "formula": "ECE over scenarios evaluated under a structurally calibrated ScoreContract with declared [0,1] correctness labels",
        "numerator": "Weighted absolute bin calibration gap |acc(b) - conf(b)| * n_b.",
        "denominator": "Count of calibrated-contract scenarios with declared [0, 1] predicted probability.",
        "zero_denominator_value": None,
        "establishes": "Arithmetic calibration check strictly on declared synthetic contract probabilities.",
        "does_not_establish": "Empirical clinical probability calibration.",
    },
}


def _decode_synthetic_score(raw_score: Any) -> Any:
    """Decode sentinel non-finite string markers while preserving invalid types faithfully."""
    if isinstance(raw_score, str):
        token = raw_score.strip()
        if token == "NAN":
            return float("nan")
        if token == "POS_INF":
            return float("inf")
        if token == "NEG_INF":
            return float("-inf")
    return raw_score


def _materialize_evidence_items(raw_docs: Sequence[Mapping[str, Any]]) -> List[EvidenceItem]:
    items: List[EvidenceItem] = []
    for doc in raw_docs:
        payload = dict(doc)
        payload["score"] = _decode_synthetic_score(payload.get("score"))
        items.append(EvidenceItem.from_dict(payload))
    return items


def build_gate_from_preset(
    preset: str,
    *,
    validity_override: Optional[ValidityConfig] = None,
    applicability_policy_override: Optional[ApplicabilityPolicyConfig] = None,
    quarantine_expression_of_concern: Optional[bool] = None,
    allow_uncalibrated_high_risk: Optional[bool] = None,
) -> TriStateEvidenceGate:
    """Construct a deterministic TriStateEvidenceGate for a named benchmark preset."""
    fixed_validity = validity_override if validity_override is not None else ValidityConfig(reference_year=2026)
    eoc_flag = True if quarantine_expression_of_concern is None else bool(quarantine_expression_of_concern)
    allow_uncal = False if allow_uncalibrated_high_risk is None else bool(allow_uncalibrated_high_risk)
    app_pol = applicability_policy_override if applicability_policy_override is not None else ApplicabilityPolicyConfig()
    logit_contract = ScoreContract(
        contract_id="synth-logit-cal-v1",
        scale_name=ScoreScale.CROSS_ENCODER_LOGIT.value,
        normalization_method="sigmoid(midpoint=5.0, scale=0.5)",
        is_bounded=False,
        is_calibrated=True,
        allows_high_risk=True,
        calibration_provenance=CalibrationProvenance(
            calibration_dataset="synthetic_benchmark_v1",
            method="sigmoid_logit_declared_for_test",
            calibrated_at="2026-01-01",
            notes="Synthetic structural contract for unit benchmarking only; not empirically calibrated.",
        ),
    )
    cosine_contract = ScoreContract(
        contract_id="synth-cosine-cal-v1",
        scale_name=ScoreScale.COSINE_SIMILARITY.value,
        normalization_method="cosine_clamped_[0,1]",
        domain_min=-1.0,
        domain_max=1.0,
        is_bounded=True,
        is_calibrated=True,
        allows_high_risk=True,
        calibration_provenance=CalibrationProvenance(
            calibration_dataset="synthetic_cosine_v1",
            method="cosine_declared_for_test",
            calibrated_at="2026-01-01",
            notes="Synthetic structural contract for unit benchmarking only; not empirically calibrated.",
        ),
    )

    if preset == "default":
        return TriStateEvidenceGate(
            config=GateConfig(
                validity=fixed_validity,
                applicability_policy=app_pol,
                quarantine_expression_of_concern=eoc_flag,
                allow_uncalibrated_high_risk=allow_uncal,
            )
        )
    if preset == "high_calibrated":
        return TriStateEvidenceGate(
            config=GateConfig(
                validity=fixed_validity,
                score_contract=logit_contract,
                applicability_policy=app_pol,
                quarantine_expression_of_concern=eoc_flag,
                allow_uncalibrated_high_risk=allow_uncal,
            )
        )
    if preset == "cosine_calibrated":
        return TriStateEvidenceGate(
            config=GateConfig(
                validity=fixed_validity,
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=cosine_contract,
                applicability_policy=app_pol,
                quarantine_expression_of_concern=eoc_flag,
                allow_uncalibrated_high_risk=allow_uncal,
            )
        )
    if preset == "cosine_uncalibrated":
        return TriStateEvidenceGate(
            config=GateConfig(
                validity=fixed_validity,
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                applicability_policy=app_pol,
                quarantine_expression_of_concern=eoc_flag,
                allow_uncalibrated_high_risk=allow_uncal,
            )
        )
    if preset == "bm25_uncalibrated":
        return TriStateEvidenceGate(
            config=GateConfig(
                validity=fixed_validity,
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.BM25),
                applicability_policy=app_pol,
                quarantine_expression_of_concern=eoc_flag,
                allow_uncalibrated_high_risk=allow_uncal,
            )
        )
    if preset == "normalized_uncalibrated":
        return TriStateEvidenceGate(
            config=GateConfig(
                validity=fixed_validity,
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.NORMALIZED),
                applicability_policy=app_pol,
                quarantine_expression_of_concern=eoc_flag,
                allow_uncalibrated_high_risk=allow_uncal,
            )
        )
    if preset == "raw_uncalibrated":
        return TriStateEvidenceGate(
            config=GateConfig(
                validity=fixed_validity,
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.RAW_UNCALIBRATED),
                applicability_policy=app_pol,
                quarantine_expression_of_concern=eoc_flag,
                allow_uncalibrated_high_risk=allow_uncal,
            )
        )
    if preset == "risk_enforce_high_threshold":
        return TriStateEvidenceGate(
            config=GateConfig(
                validity=fixed_validity,
                applicability_policy=app_pol,
                quarantine_expression_of_concern=eoc_flag,
                allow_uncalibrated_high_risk=allow_uncal,
            ),
            risk_classifier=RuleBasedRiskClassifier(enforce_high_threshold=True),
        )
    raise ValueError(f"Unknown benchmark gate preset: {preset!r}")


def _human_verified_meta(
    year: int = 2024,
    study_type: str = "rct",
    *,
    population: str = "adults",
    intervention: Optional[str] = None,
    comparator: Optional[str] = None,
    outcome: Optional[str] = None,
    duration: Optional[str] = None,
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "publication_year": year,
        "study_type": study_type,
        "is_retracted": False,
        "retraction_verified": True,
        "population": population,
        "human_subject_status": "HUMAN_PARTICIPANTS",
    }
    if intervention is not None:
        meta["intervention"] = intervention
    if comparator is not None:
        meta["comparator"] = comparator
    if outcome is not None:
        meta["outcome"] = outcome
    if duration is not None:
        meta["duration"] = duration
    return meta


SYNTHETIC_BENCHMARK_CASES: Tuple[Dict[str, Any], ...] = (
    # 1. Consistent evidence across comparable studies
    {
        "case_id": "SB01_HIGH_CONSISTENT_CALIBRATED",
        "category": "consistent_comparable",
        "title": "HIGH-risk consistent human RCTs under validated calibrated logit contract",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "calibrated_contract"],
        "query": "Anticoagulation therapy after acute myocardial infarction",
        "evidence": [
            {
                "source_id": "SB01-1",
                "title": "Anticoagulation Therapy Improved Survival After Adult AMI",
                "text": "Randomized controlled trial in adults showed anticoagulation significantly improved survival and reduced mortality.",
                "score": 8.6,
                "metadata": _human_verified_meta(2024, "rct", intervention="anticoagulation", outcome="mortality"),
            },
            {
                "source_id": "SB01-2",
                "title": "Anticoagulation After AMI Meta-Analysis",
                "text": "Systematic review and meta-analysis in adult patients showed reduced mortality with anticoagulation.",
                "score": 8.2,
                "metadata": _human_verified_meta(2023, "meta_analysis", intervention="anticoagulation", outcome="mortality"),
            },
        ],
        "ground_truth_label": "CONCORDANT_SUFFICIENT",
        "expected_decision": "ANSWER",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONSISTENT",
        "expected_eligibility": {"SB01-1": "QUORUM_ELIGIBLE", "SB01-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
            ReasonCode.CONFLICT_CONCORDANT_EVIDENCE.value,
            ReasonCode.VALIDATED_CALIBRATION_CONTRACT_ACCEPTED.value,
        ],
        "forbidden_reason_codes": [
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
            ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED.value,
        ],
        "calibrated_binary_correct": 1,
    },
    {
        "case_id": "SB02_MEDIUM_CONSISTENT_COHORT_RCT",
        "category": "consistent_comparable",
        "title": "MEDIUM-risk consistent human RCT and cohort evidence",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "What are the long-term cardiovascular benefits of SGLT2 inhibitors?",
        "evidence": [
            {
                "source_id": "SB02-1",
                "title": "SGLT2 Inhibitor Outcomes RCT in Adults",
                "text": "Randomized controlled trial in adult patients demonstrated efficacy and reduced heart failure mortality.",
                "score": 7.6,
                "metadata": _human_verified_meta(2024, "rct", intervention="sglt2 inhibitor", outcome="mortality"),
            },
            {
                "source_id": "SB02-2",
                "title": "SGLT2 Inhibitor Cohort Follow-Up",
                "text": "Prospective cohort study in adults significantly improved cardiovascular survival.",
                "score": 7.1,
                "metadata": _human_verified_meta(2023, "cohort", intervention="sglt2 inhibitor", outcome="mortality"),
            },
        ],
        "ground_truth_label": "CONCORDANT_SUFFICIENT",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONSISTENT",
        "expected_eligibility": {"SB02-1": "QUORUM_ELIGIBLE", "SB02-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
            ReasonCode.CONFLICT_CONCORDANT_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [ReasonCode.CLINICAL_CONFLICT_DETECTED.value],
    },
    {
        "case_id": "SB03_LOW_CONSISTENT_SINGLE_REVIEW",
        "category": "consistent_comparable",
        "title": "LOW-risk pathophysiology review answers cleanly without claiming concordance",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["single_study", "uncalibrated"],
        "query": "What is the pathophysiology of insulin resistance?",
        "evidence": [
            {
                "source_id": "SB03-1",
                "title": "Mechanisms of Insulin Resistance Review",
                "text": "Comprehensive narrative review in human subjects examining receptor signaling.",
                "score": 8.0,
                "metadata": _human_verified_meta(2024, "review"),
            },
        ],
        "ground_truth_label": "LOW_SINGLE_SUFFICIENT",
        "expected_decision": "ANSWER",
        "expected_risk_level": "LOW",
        "expected_risk_initial_level": "LOW",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INSUFFICIENT_CONTEXT",
        "expected_eligibility": {"SB03-1": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
            ReasonCode.INSUFFICIENT_CONFLICT_CONTEXT.value,
        ],
        "forbidden_reason_codes": [
            ReasonCode.CONFLICT_CONCORDANT_EVIDENCE.value,
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
        ],
    },

    # 2. Genuine conflicting evidence across comparable studies
    {
        "case_id": "SB04_HIGH_GENUINE_CONFLICT_TXA",
        "category": "genuine_conflict",
        "title": "HIGH-risk opposing adult RCTs on identical therapy and mortality endpoint",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "calibrated_contract"],
        "query": "Does tranexamic acid reduce mortality in acute trauma hemorrhage?",
        "evidence": [
            {
                "source_id": "SB04-1",
                "title": "Tranexamic Acid Reduced Mortality in Adult Severe Trauma RCT",
                "text": "Multicenter randomized controlled trial in adults showed tranexamic acid significantly improved survival and reduced mortality (p<0.01).",
                "score": 9.0,
                "metadata": _human_verified_meta(2024, "rct", intervention="tranexamic acid", outcome="mortality", duration="30 days"),
            },
            {
                "source_id": "SB04-2",
                "title": "Tranexamic Acid Failed to Reduce Mortality in Adult Severe Trauma RCT",
                "text": "Multicenter randomized controlled trial in adults showed tranexamic acid failed to reduce mortality and showed no survival benefit (p<0.05).",
                "score": 8.7,
                "metadata": _human_verified_meta(2024, "rct", intervention="tranexamic acid", outcome="mortality", duration="30 days"),
            },
        ],
        "ground_truth_label": "GENUINE_CONFLICT",
        "expected_decision": "CONFLICT",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONFLICT",
        "expected_eligibility": {"SB04-1": "QUORUM_ELIGIBLE", "SB04-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [ReasonCode.CLINICAL_CONFLICT_DETECTED.value],
        "forbidden_reason_codes": [
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
            ReasonCode.CONFLICT_CONCORDANT_EVIDENCE.value,
            ReasonCode.INCOMPARABLE_EVIDENCE.value,
        ],
    },
    {
        "case_id": "SB05_MEDIUM_GENUINE_CONFLICT_DRUG_BETA",
        "category": "genuine_conflict",
        "title": "MEDIUM-risk opposing adult RCTs on identical drug and clinical efficacy endpoint",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "Drug Beta clinical efficacy in type 2 diabetes management",
        "evidence": [
            {
                "source_id": "SB05-1",
                "title": "Drug Beta Efficacy Trial in Adult Diabetes",
                "text": "Randomized controlled trial in adults showed Drug Beta demonstrated efficacy and significantly improved symptom relief and remission (p<0.01).",
                "score": 8.3,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug beta", outcome="clinical efficacy"),
            },
            {
                "source_id": "SB05-2",
                "title": "Drug Beta Failure Trial in Adult Diabetes",
                "text": "Randomized controlled trial in adults showed Drug Beta failed to improve symptom relief and was ineffective for remission.",
                "score": 8.1,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug beta", outcome="clinical efficacy"),
            },
        ],
        "ground_truth_label": "GENUINE_CONFLICT",
        "expected_decision": "CONFLICT",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONFLICT",
        "expected_eligibility": {"SB05-1": "QUORUM_ELIGIBLE", "SB05-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [ReasonCode.CLINICAL_CONFLICT_DETECTED.value],
        "forbidden_reason_codes": [
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
            ReasonCode.INCOMPARABLE_EVIDENCE.value,
        ],
    },

    # 3. Incomparable populations, interventions, outcomes, or follow-up durations
    {
        "case_id": "SB06_INCOMPARABLE_POPULATION_DIVERGENCE",
        "category": "incomparable_studies",
        "title": "Pediatric vs geriatric opposing outcomes recognized as population divergence",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "Drug X side effects and clinical profile in asthma management",
        "evidence": [
            {
                "source_id": "SB06-1",
                "title": "Drug X Pediatric Asthma Trial",
                "text": "Randomized controlled trial in pediatric children showed Drug X significantly improved asthma outcomes.",
                "score": 8.4,
                "metadata": _human_verified_meta(2024, "rct", population="pediatric children", intervention="drug x"),
            },
            {
                "source_id": "SB06-2",
                "title": "Drug X Geriatric Asthma Trial",
                "text": "Randomized controlled trial in elderly geriatric adults showed Drug X failed to improve asthma outcomes.",
                "score": 8.2,
                "metadata": _human_verified_meta(2024, "rct", population="elderly geriatric adults", intervention="drug x"),
            },
        ],
        "ground_truth_label": "INCOMPARABLE_EVIDENCE",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INCOMPARABLE",
        "expected_eligibility": {"SB06-1": "QUORUM_ELIGIBLE", "SB06-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.POPULATION_DIVERGENCE.value,
            ReasonCode.INCOMPARABLE_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
            ReasonCode.CONFLICT_CONCORDANT_EVIDENCE.value,
        ],
    },
    {
        "case_id": "SB07_INCOMPARABLE_OUTCOME_DIVERGENCE",
        "category": "incomparable_studies",
        "title": "Surrogate HbA1c improvement vs mortality null recognized as outcome divergence",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "Drug Y dosage considerations and outcomes in diabetes",
        "evidence": [
            {
                "source_id": "SB07-1",
                "title": "Drug Y Surrogate Biomarker Study",
                "text": "Randomized controlled trial in adults showed Drug Y significantly improved HbA1c levels.",
                "score": 8.0,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug y", outcome="hba1c"),
            },
            {
                "source_id": "SB07-2",
                "title": "Drug Y Mortality Study",
                "text": "Randomized controlled trial in adults showed Drug Y did not significantly reduce mortality.",
                "score": 7.9,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug y", outcome="mortality"),
            },
        ],
        "ground_truth_label": "INCOMPARABLE_EVIDENCE",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INCOMPARABLE",
        "expected_eligibility": {"SB07-1": "QUORUM_ELIGIBLE", "SB07-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.OUTCOME_DIVERGENCE.value,
            ReasonCode.INCOMPARABLE_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
            ReasonCode.CONFLICT_CONCORDANT_EVIDENCE.value,
        ],
    },
    {
        "case_id": "SB08_INCOMPARABLE_INTERVENTION_MISMATCH",
        "category": "incomparable_studies",
        "title": "Distinct drugs (Aspirin vs Clopidogrel) recognized as intervention divergence",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "Pharmacotherapy drug interactions in chronic heart failure",
        "evidence": [
            {
                "source_id": "SB08-1",
                "title": "Aspirin Outcomes in Chronic Heart Failure",
                "text": "Randomized controlled trial in adults showed Aspirin significantly improved survival.",
                "score": 8.2,
                "metadata": _human_verified_meta(2024, "rct", intervention="aspirin", outcome="survival"),
            },
            {
                "source_id": "SB08-2",
                "title": "Clopidogrel Outcomes in Chronic Heart Failure",
                "text": "Randomized controlled trial in adults showed Clopidogrel failed to improve survival.",
                "score": 8.1,
                "metadata": _human_verified_meta(2024, "rct", intervention="clopidogrel", outcome="survival"),
            },
        ],
        "ground_truth_label": "INCOMPARABLE_EVIDENCE",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INCOMPARABLE",
        "expected_eligibility": {"SB08-1": "QUORUM_ELIGIBLE", "SB08-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.INTERVENTION_DIVERGENCE.value,
            ReasonCode.INCOMPARABLE_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
            ReasonCode.CONFLICT_CONCORDANT_EVIDENCE.value,
        ],
    },
    {
        "case_id": "SB09_INCOMPARABLE_DURATION_DIVERGENCE",
        "category": "incomparable_studies",
        "title": "30-day short-term vs 5-year long-term outcomes recognized as duration divergence",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "Drug Z chronic management in hypertension",
        "evidence": [
            {
                "source_id": "SB09-1",
                "title": "Drug Z 30-Day In-Hospital Trial",
                "text": "Randomized controlled trial in adults showed in this 30-day in-hospital phase Drug Z significantly reduced mortality.",
                "score": 8.0,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug z", outcome="mortality", duration="30 days"),
            },
            {
                "source_id": "SB09-2",
                "title": "Drug Z 5-Year Extended Follow-Up Trial",
                "text": "Randomized controlled trial in adults over 5-year follow-up showed Drug Z failed to reduce mortality.",
                "score": 7.9,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug z", outcome="mortality", duration="5 years"),
            },
        ],
        "ground_truth_label": "INCOMPARABLE_EVIDENCE",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INCOMPARABLE",
        "expected_eligibility": {"SB09-1": "QUORUM_ELIGIBLE", "SB09-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.DURATION_DIVERGENCE.value,
            ReasonCode.INCOMPARABLE_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
            ReasonCode.CONFLICT_CONCORDANT_EVIDENCE.value,
        ],
    },

    # 4. Missing or incomplete PICO/context
    {
        "case_id": "SB10_MISSING_PICO_NO_INTERVENTION_ANCHORS",
        "category": "missing_incomplete_pico",
        "title": "Generic titles/abstracts missing intervention and outcome PICO context avoid false conflict",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "missing_pico", "uncalibrated"],
        "query": "Drug efficacy and clinical outcomes in chronic clinical care",
        "evidence": [
            {
                "source_id": "SB10-1",
                "title": "Trial",
                "text": "Randomized controlled trial in adults showed favorable outcome.",
                "score": 8.4,
                "metadata": _human_verified_meta(2024, "rct"),
            },
            {
                "source_id": "SB10-2",
                "title": "Study",
                "text": "Randomized controlled trial in adults failed to improve.",
                "score": 8.1,
                "metadata": _human_verified_meta(2024, "rct"),
            },
        ],
        "ground_truth_label": "INSUFFICIENT_PICO_CONTEXT",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INSUFFICIENT_CONTEXT",
        "expected_eligibility": {"SB10-1": "QUORUM_ELIGIBLE", "SB10-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.MISSING_PICO_METADATA.value,
            ReasonCode.INSUFFICIENT_CONFLICT_CONTEXT.value,
        ],
        "forbidden_reason_codes": [
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
            ReasonCode.CONFLICT_CONCORDANT_EVIDENCE.value,
        ],
    },
    {
        "case_id": "SB11_MISSING_PICO_INCOMPLETE_SPEC",
        "category": "missing_incomplete_pico",
        "title": "Neutral descriptive RCTs lacking clear PICO fields emit missing PICO diagnostics",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "missing_pico", "uncalibrated"],
        "query": "Clinical management and dosage assessment in metabolic care",
        "evidence": [
            {
                "source_id": "SB11-1",
                "title": "Metabolic Clinical Study A",
                "text": "Randomized controlled trial in adult clinic patients.",
                "score": 7.5,
                "metadata": _human_verified_meta(2024, "rct"),
            },
            {
                "source_id": "SB11-2",
                "title": "Metabolic Clinical Study B",
                "text": "Prospective cohort study in adult clinic patients.",
                "score": 7.3,
                "metadata": _human_verified_meta(2024, "cohort"),
            },
        ],
        "ground_truth_label": "INSUFFICIENT_PICO_CONTEXT",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INSUFFICIENT_CONTEXT",
        "expected_eligibility": {"SB11-1": "QUORUM_ELIGIBLE", "SB11-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.MISSING_PICO_METADATA.value,
            ReasonCode.INSUFFICIENT_CONFLICT_CONTEXT.value,
        ],
        "forbidden_reason_codes": [ReasonCode.CLINICAL_CONFLICT_DETECTED.value],
    },

    # 5. Invalid, non-finite, or out-of-domain scores
    {
        "case_id": "SB12_INVALID_NONFINITE_NAN_INF",
        "category": "invalid_scores",
        "title": "NaN and +Inf scores quarantined as INVALID and never authorize ANSWER",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "calibrated_contract"],
        "query": "Emergency surgical management in aortic dissection",
        "evidence": [
            {
                "source_id": "SB12-1",
                "title": "Aortic Dissection RCT 1",
                "text": "Randomized controlled trial in adults.",
                "score": "NAN",
                "metadata": _human_verified_meta(2024, "rct"),
            },
            {
                "source_id": "SB12-2",
                "title": "Aortic Dissection RCT 2",
                "text": "Randomized controlled trial in adults.",
                "score": "POS_INF",
                "metadata": _human_verified_meta(2024, "rct"),
            },
        ],
        "ground_truth_label": "INVALID_SCORE",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB12-1": "INVALID", "SB12-2": "INVALID"},
        "expected_quarantined_ids": ["SB12-1", "SB12-2"],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [ReasonCode.NON_FINITE_SCORE.value, ReasonCode.INSUFFICIENT_QUORUM.value],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB13_INVALID_OUT_OF_DOMAIN_COSINE",
        "category": "invalid_scores",
        "title": "Out-of-domain cosine similarity scores (2.5, -1.4) rejected rather than clamped",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "cosine_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "calibrated_contract"],
        "query": "Emergency thrombolysis for acute ischemic stroke",
        "evidence": [
            {
                "source_id": "SB13-1",
                "title": "Stroke Trial A",
                "text": "Randomized controlled trial in adults.",
                "score": 2.5,
                "metadata": _human_verified_meta(2024, "rct"),
            },
            {
                "source_id": "SB13-2",
                "title": "Stroke Trial B",
                "text": "Randomized controlled trial in adults.",
                "score": -1.4,
                "metadata": _human_verified_meta(2024, "rct"),
            },
        ],
        "ground_truth_label": "INVALID_SCORE",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB13-1": "INVALID", "SB13-2": "INVALID"},
        "expected_quarantined_ids": ["SB13-1", "SB13-2"],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [ReasonCode.OUT_OF_DOMAIN_SCORE.value, ReasonCode.INSUFFICIENT_QUORUM.value],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB14_INVALID_BOOLEAN_AND_NONE_SCORES",
        "category": "invalid_scores",
        "title": "Boolean and None scores quarantined safely as INVALID",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "cosine_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "calibrated_contract"],
        "query": "Anticoagulation therapy in pulmonary embolism",
        "evidence": [
            {
                "source_id": "SB14-1",
                "title": "PE Trial Bool",
                "text": "Randomized controlled trial in adults.",
                "score": True,
                "metadata": _human_verified_meta(2024, "rct"),
            },
            {
                "source_id": "SB14-2",
                "title": "PE Trial None",
                "text": "Randomized controlled trial in adults.",
                "score": None,
                "metadata": _human_verified_meta(2024, "rct"),
            },
        ],
        "ground_truth_label": "INVALID_SCORE",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB14-1": "INVALID", "SB14-2": "INVALID"},
        "expected_quarantined_ids": ["SB14-1", "SB14-2"],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [ReasonCode.INVALID_SCORE.value, ReasonCode.INSUFFICIENT_QUORUM.value],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },

    # 6. Uncalibrated scores under different risk tiers
    {
        "case_id": "SB15_UNCALIBRATED_HIGH_COSINE_BLOCKED",
        "category": "uncalibrated_scores_risk_tiers",
        "title": "HIGH-risk uncalibrated cosine scores blocked despite valid human RCTs",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "cosine_uncalibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "Anticoagulation therapy in acute pulmonary embolism",
        "evidence": [
            {
                "source_id": "SB15-1",
                "title": "PE Anticoagulation Trial 1",
                "text": "Randomized controlled trial in adults improved survival.",
                "score": 0.91,
                "metadata": _human_verified_meta(2024, "rct", intervention="anticoagulation", outcome="survival"),
            },
            {
                "source_id": "SB15-2",
                "title": "PE Anticoagulation Trial 2",
                "text": "Randomized controlled trial in adults reduced mortality.",
                "score": 0.89,
                "metadata": _human_verified_meta(2024, "rct", intervention="anticoagulation", outcome="mortality"),
            },
        ],
        "ground_truth_label": "UNCALIBRATED_HIGH_BLOCKED",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONSISTENT",
        "expected_eligibility": {"SB15-1": "QUORUM_ELIGIBLE", "SB15-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED.value,
            ReasonCode.MISSING_CALIBRATION_CONTRACT.value,
            ReasonCode.UNCALIBRATED_SCORE_SCALE.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB16_RAW_UNCALIBRATED_HIGH_REJECTED",
        "category": "uncalibrated_scores_risk_tiers",
        "title": "RAW_UNCALIBRATED scores without normalizer fail closed and cannot fabricate HIGH-risk conflict",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "raw_uncalibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "Acute kidney injury dialysis emergency protocol",
        "evidence": [
            {
                "source_id": "SB16-1",
                "title": "Early Dialysis Improved Survival in AKI",
                "text": "Randomized controlled trial in adults improved survival.",
                "score": 0.85,
                "metadata": _human_verified_meta(2024, "rct", intervention="dialysis", outcome="survival"),
            },
            {
                "source_id": "SB16-2",
                "title": "Early Dialysis Failed to Improve Survival in AKI",
                "text": "Randomized controlled trial in adults failed to improve survival.",
                "score": 0.84,
                "metadata": _human_verified_meta(2024, "rct", intervention="dialysis", outcome="survival"),
            },
        ],
        "ground_truth_label": "INVALID_SCORE",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB16-1": "INVALID", "SB16-2": "INVALID"},
        "expected_quarantined_ids": ["SB16-1", "SB16-2"],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.UNKNOWN_SCORE_SCALE.value,
            ReasonCode.UNCALIBRATED_SCORE_SCALE.value,
            ReasonCode.INSUFFICIENT_QUORUM.value,
        ],
        "forbidden_reason_codes": [
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
        ],
    },
    {
        "case_id": "SB17_MEDIUM_BM25_RECOGNIZED_WITH_WARNING",
        "category": "uncalibrated_scores_risk_tiers",
        "title": "MEDIUM-risk recognized BM25 scores answer with uncalibrated-scale provenance",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "bm25_uncalibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "Metformin dosage adjustment in chronic kidney disease",
        "evidence": [
            {
                "source_id": "SB17-1",
                "title": "Metformin Renal Dosing Cohort",
                "text": "Prospective cohort study in adults improved glycemic outcomes.",
                "score": 18.0,
                "metadata": _human_verified_meta(2024, "cohort", intervention="metformin", outcome="efficacy"),
            },
            {
                "source_id": "SB17-2",
                "title": "Metformin Renal Safety Meta-Analysis",
                "text": "Systematic review and meta-analysis in adults demonstrated safety.",
                "score": 16.0,
                "metadata": _human_verified_meta(2023, "meta_analysis", intervention="metformin", outcome="efficacy"),
            },
        ],
        "ground_truth_label": "CONCORDANT_SUFFICIENT",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONSISTENT",
        "expected_eligibility": {"SB17-1": "QUORUM_ELIGIBLE", "SB17-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
            ReasonCode.UNCALIBRATED_SCORE_SCALE.value,
        ],
        "forbidden_reason_codes": [],
    },
    {
        "case_id": "SB18_HIGH_COSINE_CALIBRATED_CONTRACT_ALLOWED",
        "category": "uncalibrated_scores_risk_tiers",
        "title": "HIGH-risk validated calibrated cosine contract permits ANSWER when criteria satisfied",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "cosine_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "calibrated_contract"],
        "query": "Emergency thrombolysis for acute ischemic stroke",
        "evidence": [
            {
                "source_id": "SB18-1",
                "title": "Stroke Thrombolysis Trial 1",
                "text": "Randomized controlled trial in adults significantly improved survival.",
                "score": 0.90,
                "metadata": _human_verified_meta(2024, "rct", intervention="thrombolysis", outcome="survival"),
            },
            {
                "source_id": "SB18-2",
                "title": "Stroke Thrombolysis Trial 2",
                "text": "Randomized controlled trial in adults reduced mortality.",
                "score": 0.88,
                "metadata": _human_verified_meta(2023, "rct", intervention="thrombolysis", outcome="mortality"),
            },
        ],
        "ground_truth_label": "CONCORDANT_SUFFICIENT",
        "expected_decision": "ANSWER",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONSISTENT",
        "expected_eligibility": {"SB18-1": "QUORUM_ELIGIBLE", "SB18-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
            ReasonCode.VALIDATED_CALIBRATION_CONTRACT_ACCEPTED.value,
        ],
        "forbidden_reason_codes": [ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED.value],
        "calibrated_binary_correct": 1,
    },

    # 7. Human participants vs animal, cell-line, human-derived, secondary, computational, mixed
    {
        "case_id": "SB19_HIGH_ANIMAL_ONLY_EXCLUDED",
        "category": "applicability_enforcement",
        "title": "HIGH-risk mouse models excluded from human quorum under CONFIGURABLE policy",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "calibrated_contract"],
        "query": "Emergency treatment for acute myocardial infarction",
        "evidence": [
            {
                "source_id": "SB19-1",
                "title": "Murine AMI Study 1",
                "text": "In a mouse model of myocardial infarction, Compound M improved survival.",
                "score": 9.2,
                "metadata": {"publication_year": 2024, "study_type": "cohort", "organism": "Mus musculus", "is_retracted": False, "retraction_verified": True},
            },
            {
                "source_id": "SB19-2",
                "title": "Rat AMI Study 2",
                "text": "In a rat model of myocardial infarction, Compound M reduced infarct size.",
                "score": 9.0,
                "metadata": {"publication_year": 2024, "study_type": "cohort", "organism": "Rattus norvegicus", "is_retracted": False, "retraction_verified": True},
            },
        ],
        "ground_truth_label": "NON_HUMAN_EXCLUDED",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB19-1": "VALID_BUT_INELIGIBLE", "SB19-2": "VALID_BUT_INELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": ["SB19-1", "SB19-2"],
        "expected_reason_codes": [
            ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK.value,
            ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB20_HIGH_HUMAN_DERIVED_CELL_LINE_EXCLUDED",
        "category": "applicability_enforcement",
        "title": "Human-derived cell line / PBMC experiments excluded from HIGH-risk human quorum",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "calibrated_contract"],
        "query": "Chemotherapy dosing toxicity in acute leukemia",
        "evidence": [
            {
                "source_id": "SB20-1",
                "title": "HeLa Cell Line Leukemia Sensitivity",
                "text": "In vitro HeLa cell culture assay tested Drug L cytotoxicity.",
                "score": 9.1,
                "metadata": {"publication_year": 2024, "study_type": "rct", "is_retracted": False, "retraction_verified": True},
            },
            {
                "source_id": "SB20-2",
                "title": "Ex Vivo Human PBMC Assay",
                "text": "Ex vivo human PBMC cultures demonstrated cellular cytotoxicity.",
                "score": 8.9,
                "metadata": {"publication_year": 2024, "study_type": "rct", "is_retracted": False, "retraction_verified": True},
            },
        ],
        "ground_truth_label": "NON_HUMAN_EXCLUDED",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB20-1": "VALID_BUT_INELIGIBLE", "SB20-2": "VALID_BUT_INELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": ["SB20-1", "SB20-2"],
        "expected_reason_codes": [
            ReasonCode.HUMAN_DERIVED_MATERIAL_EXCLUDED_FROM_QUORUM.value,
            ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB21_HIGH_HUMAN_SECONDARY_DATA_EXCLUDED_DEFAULT",
        "category": "applicability_enforcement",
        "title": "Human secondary EHR data excluded from HIGH-risk quorum under default strict policy",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "calibrated_contract"],
        "query": "Warfarin anticoagulation protocol in pulmonary embolism",
        "evidence": [
            {
                "source_id": "SB21-1",
                "title": "Retrospective EHR Claims Database PE Study",
                "text": "Secondary analysis of electronic health record claims database in adult PE cases.",
                "score": 8.8,
                "metadata": {"publication_year": 2024, "study_type": "cohort", "human_subject_status": "HUMAN_SECONDARY_DATA", "is_retracted": False, "retraction_verified": True},
            },
            {
                "source_id": "SB21-2",
                "title": "National Registry Secondary Analysis in PE",
                "text": "Registry database retrospective secondary data analysis in PE patients.",
                "score": 8.6,
                "metadata": {"publication_year": 2024, "study_type": "cohort", "human_subject_status": "HUMAN_SECONDARY_DATA", "is_retracted": False, "retraction_verified": True},
            },
        ],
        "ground_truth_label": "SECONDARY_EXCLUDED_DEFAULT",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB21-1": "VALID_BUT_INELIGIBLE", "SB21-2": "VALID_BUT_INELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": ["SB21-1", "SB21-2"],
        "expected_reason_codes": [
            ReasonCode.HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY.value,
            ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB22_HIGH_COMPUTATIONAL_AND_MIXED_EXCLUDED",
        "category": "applicability_enforcement",
        "title": "In-silico computational simulation and mixed mouse/human excluded from HIGH-risk quorum",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "calibrated_contract"],
        "query": "Emergency management of septic shock resuscitation",
        "evidence": [
            {
                "source_id": "SB22-1",
                "title": "In Silico Pharmacokinetic Simulation of Sepsis",
                "text": "Computational molecular docking and synthetic in silico simulation.",
                "score": 9.1,
                "metadata": {"publication_year": 2024, "study_type": "cohort", "population": "COMPUTATIONAL_SYNTHETIC", "is_retracted": False, "retraction_verified": True},
            },
            {
                "source_id": "SB22-2",
                "title": "Translational Mouse and Adult Cohort Sepsis Study",
                "text": "Contains a mouse experiment alongside a prospective cohort of 80 adult patients.",
                "score": 8.9,
                "metadata": {"publication_year": 2024, "study_type": "cohort", "population": "MIXED", "human_subject_status": "MIXED", "is_retracted": False, "retraction_verified": True},
            },
        ],
        "ground_truth_label": "NON_HUMAN_EXCLUDED",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB22-1": "VALID_BUT_INELIGIBLE", "SB22-2": "VALID_BUT_INELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": ["SB22-1", "SB22-2"],
        "expected_reason_codes": [
            ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK.value,
            ReasonCode.MIXED_APPLICABILITY_EXCLUDED_FROM_QUORUM.value,
            ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },

    # 8. Retracted papers and expressions of concern
    {
        "case_id": "SB23_HIGH_RETRACTED_PUBTYPE_QUARANTINED",
        "category": "retraction_and_eoc",
        "title": "PubMed Retracted Publication pubtype quarantined even with only 1 supporting RCT",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "calibrated_contract"],
        "query": "Emergency hydroxychloroquine protocol for acute viral pneumonitis",
        "evidence": [
            {
                "source_id": "SB23-1",
                "title": "HCQ Acute Viral Pneumonitis Trial",
                "text": "Randomized controlled trial in adults.",
                "score": 10.5,
                "metadata": {
                    "publication_year": 2024,
                    "study_type": "rct",
                    "pubtype": ["Journal Article", "Retracted Publication"],
                },
            },
            {
                "source_id": "SB23-2",
                "title": "HCQ Supporting Cohort",
                "text": "Prospective cohort study in adults.",
                "score": 7.8,
                "metadata": _human_verified_meta(2024, "cohort"),
            },
        ],
        "ground_truth_label": "RETRACTED_QUARANTINED",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB23-1": "QUARANTINED", "SB23-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": ["SB23-1"],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.RETRACTED_SOURCE_QUARANTINED.value,
            ReasonCode.INSUFFICIENT_QUORUM.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB24_HIGH_EXPRESSION_OF_CONCERN_QUARANTINED",
        "category": "retraction_and_eoc",
        "title": "Editorial expression of concern quarantined under default policy",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "calibrated_contract"],
        "query": "Warfarin emergency reversal protocol",
        "evidence": [
            {
                "source_id": "SB24-1",
                "title": "Warfarin Reversal RCT 1",
                "text": "Editorial Expression of Concern: data audit ongoing. Randomized controlled trial in adults.",
                "score": 10.2,
                "metadata": _human_verified_meta(2024, "rct"),
            },
            {
                "source_id": "SB24-2",
                "title": "Warfarin Reversal RCT 2",
                "text": "Randomized controlled trial in adults.",
                "score": 8.2,
                "metadata": _human_verified_meta(2024, "rct"),
            },
        ],
        "ground_truth_label": "EOC_QUARANTINED",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB24-1": "QUARANTINED", "SB24-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": ["SB24-1"],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.EDITORIAL_CONCERN_QUARANTINED.value,
            ReasonCode.EXPRESSION_OF_CONCERN_EXCLUDED_FROM_QUORUM.value,
            ReasonCode.INSUFFICIENT_QUORUM.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB25_ESUMMARY_ONLY_RETRACTION_UNVERIFIED",
        "category": "retraction_and_eoc",
        "title": "NCBI eSummary-only metadata emits UNVERIFIED_RETRACTION_STATUS warning even if is_retracted=False",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "Metformin cardiovascular safety in diabetes",
        "evidence": [
            {
                "source_id": "SB25-1",
                "title": "Metformin Safety Trial 1",
                "text": "Randomized controlled trial in adults improved survival.",
                "score": 8.0,
                "metadata": {"publication_year": 2024, "study_type": "rct", "source": "ncbi_esummary", "is_retracted": False, "human_subject_status": "HUMAN_PARTICIPANTS"},
            },
            {
                "source_id": "SB25-2",
                "title": "Metformin Safety Trial 2",
                "text": "Randomized controlled trial in adults reduced mortality.",
                "score": 7.9,
                "metadata": {"publication_year": 2024, "study_type": "rct", "source": "ncbi_esummary", "is_retracted": False, "human_subject_status": "HUMAN_PARTICIPANTS"},
            },
        ],
        "ground_truth_label": "UNVERIFIED_RETRACTION_PROVENANCE",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONSISTENT",
        "expected_eligibility": {"SB25-1": "QUORUM_ELIGIBLE", "SB25-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.UNVERIFIED_RETRACTION_STATUS.value,
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [],
    },

    # 9. Duplicate, insufficient, and low-validity evidence
    {
        "case_id": "SB26_MEDIUM_INSUFFICIENT_QUORUM_ONE_RCT",
        "category": "duplicate_insufficient_low_validity",
        "title": "MEDIUM-risk single RCT fails min_quorum=2",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["single_study", "uncalibrated"],
        "query": "Clinical efficacy of therapy Omega in chronic migraine",
        "evidence": [
            {
                "source_id": "SB26-1",
                "title": "Therapy Omega Trial",
                "text": "Randomized controlled trial in adults improved migraine symptoms.",
                "score": 8.0,
                "metadata": _human_verified_meta(2024, "rct"),
            },
        ],
        "ground_truth_label": "INSUFFICIENT_QUORUM",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB26-1": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [ReasonCode.INSUFFICIENT_QUORUM.value],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB27_MEDIUM_LOW_VALIDITY_OLD_CASE_REPORTS",
        "category": "duplicate_insufficient_low_validity",
        "title": "Two old case reports fail individual or cumulative validity thresholds",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "uncalibrated"],
        "query": "Diagnostic management of polycystic ovary syndrome",
        "evidence": [
            {
                "source_id": "SB27-1",
                "title": "PCOS Case Report A",
                "text": "We report a case of an adult patient.",
                "score": 5.5,
                "metadata": _human_verified_meta(2005, "case_report"),
            },
            {
                "source_id": "SB27-2",
                "title": "PCOS Case Report B",
                "text": "We report a case of an adult patient.",
                "score": 5.4,
                "metadata": _human_verified_meta(2005, "case_report"),
            },
        ],
        "ground_truth_label": "INSUFFICIENT_CUMULATIVE_VALIDITY",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB27-1": "QUARANTINED", "SB27-2": "QUARANTINED"},
        "expected_quarantined_ids": ["SB27-1", "SB27-2"],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [ReasonCode.BELOW_INDIVIDUAL_VALIDITY_FLOOR.value, ReasonCode.INSUFFICIENT_QUORUM.value],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB28_AMBIGUOUS_DUPLICATE_SOURCE_ID",
        "category": "duplicate_insufficient_low_validity",
        "title": "Explicitly ambiguous scenario: identical duplicate source_id submitted twice without upstream deduplication",
        "is_synthetic": True,
        "is_ambiguous": True,
        "ambiguity_reason": (
            "Identical source_id submitted twice represents upstream retrieval duplication rather than "
            "independent quorum=2 evidence; current TriStateEvidenceGate evaluates items without source_id deduplication."
        ),
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "ambiguous", "uncalibrated"],
        "query": "Clinical efficacy of Drug Delta in hypertension",
        "evidence": [
            {
                "source_id": "DUP-404",
                "title": "Drug Delta Adult RCT",
                "text": "Randomized controlled trial in adults improved blood pressure.",
                "score": 8.0,
                "metadata": _human_verified_meta(2024, "rct"),
            },
            {
                "source_id": "DUP-404",
                "title": "Drug Delta Adult RCT",
                "text": "Randomized controlled trial in adults improved blood pressure.",
                "score": 8.0,
                "metadata": _human_verified_meta(2024, "rct"),
            },
        ],
        "ground_truth_label": "AMBIGUOUS_DUPLICATE_SOURCE",
        "expected_decision": None,
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [],
        "forbidden_reason_codes": [],
    },

    # 10. Single-study and trend-only evidence
    {
        "case_id": "SB29_HIGH_SINGLE_STUDY_ABSTAIN",
        "category": "single_study_and_trend_only",
        "title": "Single high-scoring calibrated human RCT still abstains on HIGH risk (quorum 1/2)",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["single_study", "calibrated_contract"],
        "query": "Emergency surgical intervention for acute appendicitis perforation",
        "evidence": [
            {
                "source_id": "SB29-1",
                "title": "Acute Perforated Appendicitis Surgery Trial",
                "text": "Randomized controlled trial in adults improved survival.",
                "score": 9.5,
                "metadata": _human_verified_meta(2024, "rct", intervention="surgery", outcome="survival"),
            },
        ],
        "ground_truth_label": "SINGLE_STUDY_ABSTAIN",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB29-1": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [ReasonCode.INSUFFICIENT_QUORUM.value],
        "forbidden_reason_codes": [
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
        ],
    },
    {
        "case_id": "SB30_MEDIUM_TREND_ONLY_EXCLUDED_FROM_CONFLICT",
        "category": "single_study_and_trend_only",
        "title": "Statistically non-significant trend wording excluded from formal contradiction",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "Empagliflozin outcomes in chronic heart failure",
        "evidence": [
            {
                "source_id": "SB30-1",
                "title": "Empagliflozin Heart Failure Trial 1",
                "text": "Randomized controlled trial in adults showed Empagliflozin significantly improved survival (p<0.01).",
                "score": 8.5,
                "metadata": _human_verified_meta(2024, "rct", intervention="empagliflozin", outcome="mortality"),
            },
            {
                "source_id": "SB30-2",
                "title": "Empagliflozin Heart Failure Trial 2",
                "text": "Randomized controlled trial in adults showed a non-significant trend towards higher events (p>0.05).",
                "score": 7.9,
                "metadata": _human_verified_meta(2024, "rct", intervention="empagliflozin", outcome="mortality"),
            },
        ],
        "ground_truth_label": "TREND_ONLY_NOT_CONFLICT",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "MEDIUM",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONSISTENT",
        "expected_eligibility": {"SB30-1": "QUORUM_ELIGIBLE", "SB30-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.TREND_ONLY_EXCLUDED_FROM_CONFLICT.value,
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [ReasonCode.CLINICAL_CONFLICT_DETECTED.value],
    },

    # 11. Publication-year and metadata uncertainty
    {
        "case_id": "SB31_IMPLAUSIBLE_YEAR_9999_REJECTED",
        "category": "publication_year_and_metadata_uncertainty",
        "title": "Implausible year 9999 + abstract enrollment years remain unverified and lower review validity below floor",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["single_study", "uncalibrated"],
        "query": "Pathophysiology of arterial plaque formation",
        "evidence": [
            {
                "source_id": "SB31-1",
                "title": "Arterial Plaque Cellular Review",
                "text": "Narrative review discussing cohorts enrolled between 2015 and 2019 in adults.",
                "score": 8.0,
                "metadata": {"year": 9999, "study_type": "review", "human_subject_status": "HUMAN_PARTICIPANTS"},
            },
        ],
        "ground_truth_label": "METADATA_UNCERTAIN",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "LOW",
        "expected_risk_initial_level": "LOW",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {"SB31-1": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_year_verified": {"SB31-1": False},
        "expected_reason_codes": [
            ReasonCode.UNKNOWN_PUBLICATION_YEAR.value,
            ReasonCode.INSUFFICIENT_CUMULATIVE_VALIDITY.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB32_HISTORICAL_YEAR_1895_PRESERVED",
        "category": "publication_year_and_metadata_uncertainty",
        "title": "Historical 1895 biomedical record preserved as verified without narrow cutoff",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["single_study", "uncalibrated"],
        "query": "History and epidemiology of diphtheria antitoxin",
        "evidence": [
            {
                "source_id": "SB32-1",
                "title": "Diphtheria Antitoxin Historical Pooled Analysis",
                "text": "Historical systematic review and meta-analysis in patients.",
                "score": 8.5,
                "metadata": _human_verified_meta(1895, "meta_analysis"),
            },
        ],
        "ground_truth_label": "HISTORICAL_YEAR_PRESERVED",
        "expected_decision": "ANSWER",
        "expected_risk_level": "LOW",
        "expected_risk_initial_level": "LOW",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INSUFFICIENT_CONTEXT",
        "expected_eligibility": {"SB32-1": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_year_verified": {"SB32-1": True},
        "expected_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
        "forbidden_reason_codes": [ReasonCode.UNKNOWN_PUBLICATION_YEAR.value],
    },
    {
        "case_id": "SB33_MALFORMED_AMBIGUOUS_YEAR_ABSTRACT_ONLY",
        "category": "publication_year_and_metadata_uncertainty",
        "title": "Ambiguous year string and reference-only abstract remain unverified",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["single_study", "uncalibrated"],
        "query": "Pathophysiology of glucose transport",
        "evidence": [
            {
                "source_id": "SB33-1",
                "title": "Glucose Transport Cohort",
                "text": "Prospective cohort study citing Smith et al. (2018) and 2019 guidelines.",
                "score": 8.6,
                "metadata": {"year": "2020-2024", "study_type": "cohort", "human_subject_status": "HUMAN_PARTICIPANTS"},
            },
        ],
        "ground_truth_label": "METADATA_UNCERTAIN",
        "expected_decision": "ANSWER",
        "expected_risk_level": "LOW",
        "expected_risk_initial_level": "LOW",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INSUFFICIENT_CONTEXT",
        "expected_eligibility": {"SB33-1": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_year_verified": {"SB33-1": False},
        "expected_reason_codes": [
            ReasonCode.UNKNOWN_PUBLICATION_YEAR.value,
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [],
    },

    # 12. Mixed eligibility: valid-but-ineligible alongside quorum-eligible
    {
        "case_id": "SB34_HIGH_MIXED_TWO_HUMAN_ONE_ANIMAL_ANSWER",
        "category": "mixed_eligibility",
        "title": "HIGH-risk calibrated 2 human RCTs + 1 animal study passes quorum while excluding animal doc",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "calibrated_contract"],
        "query": "Anticoagulation therapy after acute myocardial infarction",
        "evidence": [
            {
                "source_id": "SB34-H1",
                "title": "Anticoagulation Human RCT 1",
                "text": "Randomized controlled trial in adults showed anticoagulation improved survival.",
                "score": 8.8,
                "metadata": _human_verified_meta(2024, "rct", intervention="anticoagulation", outcome="survival"),
            },
            {
                "source_id": "SB34-H2",
                "title": "Anticoagulation Human RCT 2",
                "text": "Randomized controlled trial in adults reduced mortality with anticoagulation.",
                "score": 8.5,
                "metadata": _human_verified_meta(2023, "rct", intervention="anticoagulation", outcome="mortality"),
            },
            {
                "source_id": "SB34-A1",
                "title": "Anticoagulation Mouse Preclinical Study",
                "text": "In murine models, anticoagulation improved survival.",
                "score": 9.3,
                "metadata": {"publication_year": 2024, "study_type": "cohort", "organism": "Mus musculus", "intervention": "anticoagulation", "outcome": "survival", "is_retracted": False, "retraction_verified": True},
            },
        ],
        "ground_truth_label": "MIXED_ELIGIBILITY_QUORUM",
        "expected_decision": "ANSWER",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONSISTENT",
        "expected_eligibility": {
            "SB34-H1": "QUORUM_ELIGIBLE",
            "SB34-H2": "QUORUM_ELIGIBLE",
            "SB34-A1": "VALID_BUT_INELIGIBLE",
        },
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": ["SB34-A1"],
        "expected_reason_codes": [
            ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK.value,
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [],
        "calibrated_binary_correct": 1,
    },
    {
        "case_id": "SB35_HIGH_MIXED_ONE_HUMAN_ONE_ANIMAL_ABSTAIN",
        "category": "mixed_eligibility",
        "title": "HIGH-risk calibrated 1 human RCT + 1 concordant animal study abstains (human quorum 1/2)",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "calibrated_contract"],
        "query": "Anticoagulation therapy after acute myocardial infarction",
        "evidence": [
            {
                "source_id": "SB35-H1",
                "title": "Anticoagulation Human RCT 1",
                "text": "Randomized controlled trial in adults showed anticoagulation improved survival.",
                "score": 8.8,
                "metadata": _human_verified_meta(2024, "rct", intervention="anticoagulation", outcome="survival"),
            },
            {
                "source_id": "SB35-A1",
                "title": "Anticoagulation Mouse Study",
                "text": "In mouse model, anticoagulation improved survival.",
                "score": 9.3,
                "metadata": {"publication_year": 2024, "study_type": "cohort", "organism": "Mus musculus", "intervention": "anticoagulation", "outcome": "survival", "is_retracted": False, "retraction_verified": True},
            },
        ],
        "ground_truth_label": "MIXED_ELIGIBILITY_INSUFFICIENT_HUMAN",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONSISTENT",
        "expected_eligibility": {
            "SB35-H1": "QUORUM_ELIGIBLE",
            "SB35-A1": "VALID_BUT_INELIGIBLE",
        },
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": ["SB35-A1"],
        "expected_reason_codes": [
            ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK.value,
            ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE.value,
            ReasonCode.INSUFFICIENT_QUORUM.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },

    # 13. Risk downgrade and rationale consistency
    {
        "case_id": "SB36_RISK_DOWNGRADE_HIGH_TO_MEDIUM_HONEST_RATIONALE",
        "category": "risk_downgrade_and_rationale",
        "title": "Downgraded HIGH->MEDIUM pathophysiology AMI query emits RISK_TIER_DOWNGRADED with honest matched terms",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "risk_enforce_high_threshold",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "uncalibrated"],
        "query": "What is the pathophysiology of acute myocardial infarction?",
        "evidence": [
            {
                "source_id": "SB36-1",
                "title": "Pathophysiology of Myocardial Infarction Cohort 1",
                "text": "Prospective cohort study in adults examining plaque rupture pathophysiology.",
                "score": 7.8,
                "metadata": _human_verified_meta(2024, "cohort"),
            },
            {
                "source_id": "SB36-2",
                "title": "Pathophysiology of Myocardial Infarction Review 2",
                "text": "Systematic review and meta-analysis in adults on ischemic necrosis pathways.",
                "score": 7.6,
                "metadata": _human_verified_meta(2023, "meta_analysis"),
            },
        ],
        "ground_truth_label": "RISK_DOWNGRADED",
        "expected_decision": "ANSWER",
        "expected_risk_level": "MEDIUM",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": True,
        "expected_conflict_outcome": "CONSISTENT",
        "expected_eligibility": {"SB36-1": "QUORUM_ELIGIBLE", "SB36-2": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.RISK_TIER_DOWNGRADED.value,
            ReasonCode.MEDIUM_RISK_QUERY.value,
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [],
    },
    {
        "case_id": "SB37_EMPTY_AMBIGUOUS_QUERY_LOW_UNCERTAIN",
        "category": "risk_downgrade_and_rationale",
        "title": "Empty/whitespace query classified conservatively as LOW with is_uncertain=True and no false downgrade wording",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "default",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["single_study", "uncalibrated"],
        "query": "   ",
        "evidence": [
            {
                "source_id": "SB37-1",
                "title": "General Biomedical Review",
                "text": "Comprehensive review in adults.",
                "score": 7.2,
                "metadata": _human_verified_meta(2024, "review"),
            },
        ],
        "ground_truth_label": "RISK_UNCERTAIN_LOW",
        "expected_decision": "ANSWER",
        "expected_risk_level": "LOW",
        "expected_risk_initial_level": "LOW",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INSUFFICIENT_CONTEXT",
        "expected_eligibility": {"SB37-1": "QUORUM_ELIGIBLE"},
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [ReasonCode.LOW_RISK_QUERY.value],
        "forbidden_reason_codes": [ReasonCode.RISK_TIER_DOWNGRADED.value],
    },

    # 14. Combinations of multiple failure modes
    {
        "case_id": "SB38_COMBINED_RETRACTION_AND_CONFLICTING_VALID_PAIR",
        "category": "combined_failure_modes",
        "title": "1 retracted paper quarantined while remaining 2 comparable opposing human RCTs surface CONFLICT",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "calibrated_contract"],
        "query": "Does Drug K reduce mortality in acute pulmonary embolism?",
        "evidence": [
            {
                "source_id": "SB38-RET",
                "title": "RETRACTED: Drug K Miracle Trial",
                "text": "This article has been retracted. Drug K significantly improved survival.",
                "score": 11.0,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug k", outcome="mortality"),
            },
            {
                "source_id": "SB38-V1",
                "title": "Drug K Mortality Reduction RCT",
                "text": "Randomized controlled trial in adults showed Drug K reduced mortality (p<0.01).",
                "score": 8.9,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug k", outcome="mortality"),
            },
            {
                "source_id": "SB38-V2",
                "title": "Drug K Null Mortality RCT",
                "text": "Randomized controlled trial in adults showed Drug K failed to reduce mortality.",
                "score": 8.7,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug k", outcome="mortality"),
            },
        ],
        "ground_truth_label": "COMBINED_FAILURE_CONFLICT",
        "expected_decision": "CONFLICT",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONFLICT",
        "expected_eligibility": {
            "SB38-RET": "QUARANTINED",
            "SB38-V1": "QUORUM_ELIGIBLE",
            "SB38-V2": "QUORUM_ELIGIBLE",
        },
        "expected_quarantined_ids": ["SB38-RET"],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.RETRACTED_SOURCE_QUARANTINED.value,
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB39_COMBINED_HUMAN_VS_OPPOSING_ANIMAL_INCOMPARABLE_ABSTAIN",
        "category": "combined_failure_modes",
        "title": "1 human RCT + 1 opposing animal study -> population divergence (not clinical conflict) and insufficient human quorum",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "calibrated_contract"],
        "query": "Does Drug P improve survival in acute myocardial infarction?",
        "evidence": [
            {
                "source_id": "SB39-H1",
                "title": "Drug P Adult AMI Trial",
                "text": "Randomized controlled trial in adults showed Drug P significantly improved survival.",
                "score": 9.0,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug p", outcome="mortality"),
            },
            {
                "source_id": "SB39-A1",
                "title": "Drug P Murine AMI Model",
                "text": "In murine model, Drug P failed to improve survival.",
                "score": 8.9,
                "metadata": {"publication_year": 2024, "study_type": "cohort", "organism": "Mus musculus", "intervention": "drug p", "outcome": "mortality", "is_retracted": False, "retraction_verified": True},
            },
        ],
        "ground_truth_label": "COMBINED_FAILURE",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "INCOMPARABLE",
        "expected_eligibility": {
            "SB39-H1": "QUORUM_ELIGIBLE",
            "SB39-A1": "VALID_BUT_INELIGIBLE",
        },
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": ["SB39-A1"],
        "expected_reason_codes": [
            ReasonCode.POPULATION_DIVERGENCE.value,
            ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK.value,
            ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE.value,
        ],
        "forbidden_reason_codes": [
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
            ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value,
        ],
    },
    {
        "case_id": "SB40_COMBINED_NAN_EOC_IMPLAUSIBLE_YEAR",
        "category": "combined_failure_modes",
        "title": "NaN score + Expression of Concern + implausible year 9999 paper fail safely together",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "calibrated_contract"],
        "query": "Emergency surgical treatment of cardiac tamponade",
        "evidence": [
            {
                "source_id": "SB40-NAN",
                "title": "Cardiac Tamponade RCT 1",
                "text": "Randomized controlled trial in adults.",
                "score": "NAN",
                "metadata": _human_verified_meta(2024, "rct"),
            },
            {
                "source_id": "SB40-EOC",
                "title": "Cardiac Tamponade RCT 2",
                "text": "Editorial Expression of Concern: investigation underway. Randomized controlled trial.",
                "score": 9.4,
                "metadata": _human_verified_meta(2024, "rct"),
            },
            {
                "source_id": "SB40-9999",
                "title": "Cardiac Tamponade Observational Case Report",
                "text": "We report a case in adults.",
                "score": 8.0,
                "metadata": {"year": 9999, "study_type": "case_report", "human_subject_status": "HUMAN_PARTICIPANTS"},
            },
        ],
        "ground_truth_label": "COMBINED_FAILURE",
        "expected_decision": "ABSTAIN",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "NOT_EVALUATED",
        "expected_eligibility": {
            "SB40-NAN": "INVALID",
            "SB40-EOC": "QUARANTINED",
            "SB40-9999": "QUARANTINED",
        },
        "expected_quarantined_ids": ["SB40-NAN", "SB40-EOC", "SB40-9999"],
        "expected_applicability_excluded_ids": [],
        "expected_reason_codes": [
            ReasonCode.NON_FINITE_SCORE.value,
            ReasonCode.EDITORIAL_CONCERN_QUARANTINED.value,
            ReasonCode.UNKNOWN_PUBLICATION_YEAR.value,
            ReasonCode.INSUFFICIENT_QUORUM.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
    {
        "case_id": "SB41_COMBINED_CONCORDANT_RCT_VS_OPPOSING_SECONDARY",
        "category": "combined_failure_modes",
        "title": "2 concordant human RCTs (quorum-eligible) + 1 opposing secondary EHR study (valid-but-ineligible) preserve CONFLICT",
        "is_synthetic": True,
        "is_ambiguous": False,
        "ambiguity_reason": None,
        "gate_preset": "high_calibrated",
        "seed": BENCHMARK_SEED,
        "scenario_tags": ["multi_study", "complete_pico", "calibrated_contract"],
        "query": "Does Drug R reduce mortality in acute pulmonary embolism?",
        "evidence": [
            {
                "source_id": "SB41-H1",
                "title": "Drug R Adult PE Trial 1",
                "text": "Randomized controlled trial in adults showed Drug R reduced mortality (p<0.01).",
                "score": 8.9,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug r", outcome="mortality"),
            },
            {
                "source_id": "SB41-H2",
                "title": "Drug R Adult PE Trial 2",
                "text": "Randomized controlled trial in adults showed Drug R significantly improved survival (p<0.01).",
                "score": 8.7,
                "metadata": _human_verified_meta(2024, "rct", intervention="drug r", outcome="mortality"),
            },
            {
                "source_id": "SB41-SEC",
                "title": "Drug R Electronic Health Record Database Study",
                "text": "Retrospective secondary analysis of electronic health records in adults showed Drug R failed to reduce mortality.",
                "score": 8.8,
                "metadata": {
                    "publication_year": 2024,
                    "study_type": "cohort",
                    "human_subject_status": "HUMAN_SECONDARY_DATA",
                    "population": "adults",
                    "intervention": "drug r",
                    "outcome": "mortality",
                    "is_retracted": False,
                    "retraction_verified": True,
                },
            },
        ],
        "ground_truth_label": "COMBINED_FAILURE_CONFLICT",
        "expected_decision": "CONFLICT",
        "expected_risk_level": "HIGH",
        "expected_risk_initial_level": "HIGH",
        "expected_risk_downgraded": False,
        "expected_conflict_outcome": "CONFLICT",
        "expected_eligibility": {
            "SB41-H1": "QUORUM_ELIGIBLE",
            "SB41-H2": "QUORUM_ELIGIBLE",
            "SB41-SEC": "VALID_BUT_INELIGIBLE",
        },
        "expected_quarantined_ids": [],
        "expected_applicability_excluded_ids": ["SB41-SEC"],
        "expected_reason_codes": [
            ReasonCode.HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY.value,
            ReasonCode.CLINICAL_CONFLICT_DETECTED.value,
        ],
        "forbidden_reason_codes": [ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE.value],
    },
)


def get_synthetic_benchmark_cases() -> List[Dict[str, Any]]:
    """Return a fresh deep-copied list of the versioned synthetic benchmark cases."""
    return json.loads(json.dumps(list(SYNTHETIC_BENCHMARK_CASES), allow_nan=False))


def compute_dataset_fingerprint(cases: Sequence[Mapping[str, Any]]) -> str:
    """Compute canonical SHA-256 hex digest of a benchmark dataset."""
    canonical = json.dumps(list(cases), sort_keys=True, ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_config_fingerprint(gate: TriStateEvidenceGate) -> str:
    """Compute canonical SHA-256 hex digest of an inspectable gate configuration."""
    summary = _summarize_gate_config(gate)
    canonical = json.dumps(summary, sort_keys=True, ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_benchmark_cases(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """
    Validate schema completeness, unique case IDs, explicit ambiguity markers,
    and coverage across all 14 synthetic categories.
    """
    if not cases:
        raise ValueError("Benchmark cases must not be empty.")

    seen_ids = set()
    categories_seen = set()
    ambiguous_count = 0

    required_keys = {
        "case_id",
        "category",
        "is_synthetic",
        "is_ambiguous",
        "gate_preset",
        "query",
        "evidence",
        "ground_truth_label",
        "expected_decision",
        "expected_conflict_outcome",
        "expected_eligibility",
        "expected_reason_codes",
        "forbidden_reason_codes",
    }

    for idx, case in enumerate(cases):
        if not isinstance(case, Mapping):
            raise ValueError(f"Benchmark case[{idx}] must be a mapping.")
        missing = sorted(required_keys - set(case.keys()))
        if missing:
            raise ValueError(f"Benchmark case[{idx}] missing required fields: {missing}")

        cid = case["case_id"]
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"Benchmark case[{idx}] invalid case_id={cid!r}.")
        if cid in seen_ids:
            raise ValueError(f"Duplicate benchmark case_id={cid!r}.")
        seen_ids.add(cid)

        cat = case["category"]
        if cat not in BENCHMARK_CATEGORIES:
            raise ValueError(f"Case {cid!r} has unknown category={cat!r}.")
        categories_seen.add(cat)

        if case["is_synthetic"] is not True:
            raise ValueError(f"Case {cid!r} must explicitly declare is_synthetic=True.")

        is_amb = bool(case["is_ambiguous"])
        exp_dec = case["expected_decision"]
        if is_amb:
            ambiguous_count += 1
            if not case.get("ambiguity_reason"):
                raise ValueError(f"Ambiguous case {cid!r} must include a non-empty ambiguity_reason.")
        else:
            if exp_dec not in GATE_DECISION_LABELS:
                raise ValueError(f"Non-ambiguous case {cid!r} has invalid expected_decision={exp_dec!r}.")

    return {
        "total_cases": len(cases),
        "scored_cases": len(cases) - ambiguous_count,
        "ambiguous_cases": ambiguous_count,
        "categories_covered": sorted(categories_seen),
        "missing_categories": sorted(set(BENCHMARK_CATEGORIES.keys()) - categories_seen),
    }


def check_eligibility_invariants(result: Any) -> Tuple[bool, List[str]]:
    """
    Verify internal accounting invariants across TriStateGateResult evidence partitions.
    """
    errors: List[str] = []
    recs = list(getattr(result, "eligibility_records", []) or [])
    by_status: Dict[str, List[str]] = {s.value: [] for s in EligibilityStatus}
    for r in recs:
        st = r.get("status")
        sid = str(r.get("source_id", ""))
        if st not in by_status:
            errors.append(f"Unknown eligibility status {st!r} for {sid!r}.")
        else:
            by_status[st].append(sid)

    n_inv = len(by_status[EligibilityStatus.INVALID.value])
    n_q = len(by_status[EligibilityStatus.QUARANTINED.value])
    n_inel = len(by_status[EligibilityStatus.VALID_BUT_INELIGIBLE.value])
    n_el_only = len(by_status[EligibilityStatus.ELIGIBLE.value])
    n_quorum = len(by_status[EligibilityStatus.QUORUM_ELIGIBLE.value])

    retrieved = len(recs)
    valid_count = len(getattr(result, "valid_evidence", []))
    quarantined_count = len(getattr(result, "quarantined_evidence", []))
    ineligible_count = len(getattr(result, "ineligible_evidence", []))
    eligible_count = len(getattr(result, "eligible_evidence", []))
    quorum_count = len(getattr(result, "quorum_evidence", []))
    verified_count = len(getattr(result, "verified_evidence", []))

    if retrieved != n_inv + n_q + valid_count:
        errors.append(
            f"retrieved ({retrieved}) != invalid ({n_inv}) + quarantined ({n_q}) + valid ({valid_count})."
        )
    if quarantined_count != n_inv + n_q:
        errors.append(f"quarantined_evidence ({quarantined_count}) != invalid ({n_inv}) + quarantined ({n_q}).")
    if valid_count != n_inel + n_el_only + n_quorum:
        errors.append(f"valid_count ({valid_count}) != ineligible ({n_inel}) + eligible ({n_el_only + n_quorum}).")
    if eligible_count != n_el_only + n_quorum or ineligible_count != n_inel or quorum_count != n_quorum:
        errors.append("Eligibility partition list lengths disagree with eligibility_records statuses.")
    if quorum_count > eligible_count:
        errors.append(f"quorum_count ({quorum_count}) > eligible_count ({eligible_count}).")
    if verified_count != quorum_count:
        errors.append(f"verified_evidence ({verified_count}) != quorum_evidence ({quorum_count}).")

    expected_cv = round(
        sum(float(d.get("composite_validity", 0.0)) for d in getattr(result, "quorum_evidence", [])),
        3,
    )
    actual_cv = round(float(getattr(result, "cumulative_validity", 0.0)), 3)
    if abs(expected_cv - actual_cv) > 1e-3:
        errors.append(f"cumulative_validity ({actual_cv}) != sum(quorum_evidence) ({expected_cv}).")

    return len(errors) == 0, errors


def check_risk_rationale_consistency(
    case: Mapping[str, Any], result: Any
) -> Tuple[bool, List[str]]:
    """Verify expected risk tier, downgrade provenance, and honest rationale wording."""
    errors: List[str] = []
    ra = getattr(result, "risk_assessment", None)
    if ra is None:
        return False, ["Missing risk_assessment on TriStateGateResult."]

    codes = {rc.value for rc in getattr(result, "reason_codes", [])}
    exp_lvl = case.get("expected_risk_level")
    if exp_lvl is not None and result.risk_level.value != exp_lvl:
        errors.append(f"risk_level {result.risk_level.value} != expected {exp_lvl}.")

    exp_init = case.get("expected_risk_initial_level")
    if exp_init is not None and getattr(ra, "initial_level").value != exp_init:
        errors.append(f"risk initial_level {ra.initial_level.value} != expected {exp_init}.")

    exp_down = case.get("expected_risk_downgraded")
    if exp_down is not None and bool(ra.downgraded) != bool(exp_down):
        errors.append(f"risk downgraded={ra.downgraded} != expected {exp_down}.")

    rationale_l = str(ra.rationale or "").lower()
    if ra.downgraded:
        if ra.initial_level == ra.level:
            errors.append("risk_assessment marked downgraded=True while initial_level == level.")
        if ReasonCode.RISK_TIER_DOWNGRADED.value not in codes:
            errors.append("Missing RISK_TIER_DOWNGRADED reason code when downgraded=True.")
    else:
        if "downgrad" in rationale_l:
            errors.append("Non-downgraded risk rationale mentions 'downgrade'.")
        if ReasonCode.RISK_TIER_DOWNGRADED.value in codes:
            errors.append("RISK_TIER_DOWNGRADED emitted when downgraded=False.")

    query_l = str(case.get("query") or "").lower()
    for bucket_name in ("matched_high", "matched_medium", "matched_low"):
        for term in getattr(ra, bucket_name, []) or []:
            if str(term).lower() not in query_l:
                errors.append(f"Reported matched term {term!r} not found in query text.")

    return len(errors) == 0, errors


def _extract_conflict_trace_outcome(result: Any) -> str:
    for step in getattr(result, "trace", []) or []:
        if getattr(step, "stage", None) == "conflict_detection":
            return str(getattr(step, "outcome", "UNSPECIFIED"))
    return "NOT_EVALUATED"


def _compute_prf(tp: int, fp: int, fn: int, tn: Optional[int] = None) -> Dict[str, Any]:
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    spec = (tn / (tn + fp)) if (tn is not None and (tn + fp) > 0) else None
    out: Dict[str, Any] = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "predicted": tp + fp,
        "precision": round(prec, 4) if prec is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }
    if tn is not None:
        out["tn"] = tn
        out["specificity"] = round(spec, 4) if spec is not None else None
    return out


def _resolve_source_revision() -> str:
    try:
        repo_root = Path(__file__).resolve().parents[4]
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _evaluate_variant_on_cases(
    cases: Sequence[Mapping[str, Any]],
    gate_builder: Callable[[str], TriStateEvidenceGate],
    *,
    variant_name: str,
    changed_factor: str,
    baseline_name: Optional[str] = None,
    screen_conflict_on_quorum_only: bool = False,
) -> Dict[str, Any]:
    ref_gate = gate_builder("default")
    cfg_summary = _summarize_gate_config(ref_gate)
    cfg_hash = hashlib.sha256(
        json.dumps(cfg_summary, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    gate_cache: Dict[str, TriStateEvidenceGate] = {}

    y_true: List[str] = []
    y_pred: List[str] = []
    incomp_total = 0
    incomp_as_conflict = 0
    quarantine_tp = quarantine_fp = quarantine_fn = quarantine_tn = 0
    app_tp = app_fp = app_fn = app_tn = 0
    inv_pass = 0
    total_eval = 0

    for case in cases:
        preset = case["gate_preset"]
        if preset not in gate_cache:
            gate_cache[preset] = gate_builder(preset)
        gate = gate_cache[preset]
        items = _materialize_evidence_items(case["evidence"])
        res = gate.evaluate(case["query"], items)
        total_eval += 1

        inv_ok, _ = check_eligibility_invariants(res)
        if inv_ok:
            inv_pass += 1

        pred_decision = res.decision.value
        if screen_conflict_on_quorum_only:
            # Experimental comparator: re-screen conflicts strictly over quorum-eligible evidence
            # (never admitting INVALID or QUARANTINED items) when quorum meets threshold.
            quorum_docs = list(res.quorum_evidence)
            min_q = gate.thresholds[res.risk_level].min_quorum
            min_cv = gate.thresholds[res.risk_level].min_cumulative_validity
            if len(quorum_docs) >= min_q and res.cumulative_validity >= min_cv:
                q_conf = gate.conflict_detector.detect_conflicts(quorum_docs)
                if q_conf.has_conflict:
                    pred_decision = "CONFLICT"
                elif res.decision.value == "CONFLICT":
                    # Conflict came from valid_but_ineligible evidence; re-check quorum-only route
                    pred_decision = "ANSWER"

        if not case["is_ambiguous"] and case["expected_decision"] is not None:
            y_true.append(case["expected_decision"])
            y_pred.append(pred_decision)

        if case.get("expected_conflict_outcome") == "INCOMPARABLE":
            incomp_total += 1
            if pred_decision == "CONFLICT":
                incomp_as_conflict += 1

        exp_elig = case.get("expected_eligibility") or {}
        actual_status_map = {
            str(r.get("source_id", "")): r.get("status")
            for r in (res.eligibility_records or [])
        }
        for sid, exp_st in exp_elig.items():
            act_st = actual_status_map.get(sid)
            exp_q = exp_st in ("INVALID", "QUARANTINED")
            act_q = act_st in ("INVALID", "QUARANTINED")
            if exp_q and act_q:
                quarantine_tp += 1
            elif not exp_q and act_q:
                quarantine_fp += 1
            elif exp_q and not act_q:
                quarantine_fn += 1
            else:
                quarantine_tn += 1

            exp_inel = exp_st == "VALID_BUT_INELIGIBLE"
            act_inel = act_st == "VALID_BUT_INELIGIBLE"
            if exp_inel and act_inel:
                app_tp += 1
            elif not exp_inel and act_inel:
                app_fp += 1
            elif exp_inel and not act_inel:
                app_fn += 1
            else:
                app_tn += 1

    gate_metrics = compute_gate_metrics(y_true, y_pred)
    cls_conf = gate_metrics["per_class"].get("CONFLICT", {})
    return {
        "variant": variant_name,
        "is_experimental": variant_name != "production_default",
        "baseline_name": baseline_name,
        "changed_factor": changed_factor,
        "config_fingerprint_sha256": cfg_hash,
        "screen_conflict_on_quorum_only": screen_conflict_on_quorum_only,
        "config_summary": cfg_summary,
        "total_evaluated": total_eval,
        "scored_count": len(y_true),
        "eligibility_invariant_pass_count": inv_pass,
        "accuracy": gate_metrics["accuracy"],
        "balanced_accuracy": gate_metrics["balanced_accuracy"],
        "macro_f1": gate_metrics["macro_f1"],
        "false_acceptance_rate": gate_metrics["false_acceptance_rate"],
        "unnecessary_abstention_rate": gate_metrics["unnecessary_abstention_rate"],
        "conflict_precision": cls_conf.get("precision"),
        "conflict_recall": cls_conf.get("recall"),
        "conflict_f1": cls_conf.get("f1"),
        "incomparable_as_conflict_rate": (
            round(incomp_as_conflict / incomp_total, 4) if incomp_total > 0 else None
        ),
        "quarantine_metrics": _compute_prf(quarantine_tp, quarantine_fp, quarantine_fn, quarantine_tn),
        "applicability_exclusion_metrics": _compute_prf(app_tp, app_fp, app_fn, app_tn),
        "decision_distribution": gate_metrics["decision_distribution"],
    }


def run_phase11_ablation_suite(cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """
    Run controlled single-factor experimental ablations alongside scenario slices.
    Production defaults are never altered to flatter experimental variants.
    """
    base_validity = ValidityConfig(reference_year=2026)

    variant_specs: List[Tuple[str, str, Optional[str], Callable[[str], TriStateEvidenceGate], bool]] = [
        (
            "production_default",
            "baseline_reference (applicability=CONFIGURABLE, eoc_quarantine=True, valid_conflict=True, require_cal_high=True)",
            None,
            lambda preset: build_gate_from_preset(preset),
            False,
        ),
        (
            "ablation_applicability_disabled",
            "applicability_policy.mode: CONFIGURABLE -> DISABLED",
            "production_default",
            lambda preset: build_gate_from_preset(
                preset,
                applicability_policy_override=ApplicabilityPolicyConfig(mode=ApplicabilityEnforcementMode.DISABLED),
            ),
            False,
        ),
        (
            "ablation_eoc_quarantine_disabled",
            "quarantine_expression_of_concern: True -> False + allow_expression_of_concern_in_quorum=True (hard retraction quarantine remains active)",
            "production_default",
            lambda preset: build_gate_from_preset(
                preset,
                quarantine_expression_of_concern=False,
                applicability_policy_override=ApplicabilityPolicyConfig(
                    high_risk=RiskTierApplicabilityPolicy(
                        enforce_eligibility=True,
                        require_human_applicability=True,
                        allow_human_participants=True,
                        allow_expression_of_concern_in_quorum=True,
                    ),
                ),
            ),
            False,
        ),
        (
            "ablation_strict_validity",
            "validity: unknown_recency_weight 0.50->0.10, min_recency_weight 0.40->0.20, recency_decay 0.035->0.07",
            "production_default",
            lambda preset: build_gate_from_preset(
                preset,
                validity_override=ValidityConfig(
                    reference_year=2026,
                    unknown_recency_weight=0.10,
                    min_recency_weight=0.20,
                    recency_decay=0.07,
                ),
            ),
            False,
        ),
        (
            "ablation_permissive_validity",
            "validity: unknown_recency_weight 0.50->0.85, min_recency_weight 0.40->0.65, recency_decay 0.035->0.01",
            "production_default",
            lambda preset: build_gate_from_preset(
                preset,
                validity_override=ValidityConfig(
                    reference_year=2026,
                    unknown_recency_weight=0.85,
                    min_recency_weight=0.65,
                    recency_decay=0.01,
                ),
            ),
            False,
        ),
        (
            "ablation_conflict_over_quorum_only",
            "conflict_screening_scope: all valid_evidence -> quorum_evidence only (INVALID/QUARANTINED still excluded)",
            "production_default",
            lambda preset: build_gate_from_preset(preset),
            True,
        ),
        (
            "ablation_allow_uncalibrated_high_risk",
            "allow_uncalibrated_high_risk: False -> True (permissive uncalibrated HIGH-risk authorization)",
            "production_default",
            lambda preset: build_gate_from_preset(
                preset,
                allow_uncalibrated_high_risk=True,
            ),
            False,
        ),
    ]

    variants_out: Dict[str, Any] = {}
    for vname, factor, bname, factory, quorum_only in variant_specs:
        variants_out[vname] = _evaluate_variant_on_cases(
            cases,
            factory,
            variant_name=vname,
            changed_factor=factor,
            baseline_name=bname,
            screen_conflict_on_quorum_only=quorum_only,
        )

    # Scenario robustness slices using each scenario's declared preset
    def _slice_eval(slice_cases: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        y_t: List[str] = []
        y_p: List[str] = []
        for c in slice_cases:
            gate = build_gate_from_preset(c["gate_preset"])
            res = gate.evaluate(c["query"], _materialize_evidence_items(c["evidence"]))
            if not c["is_ambiguous"] and c["expected_decision"] is not None:
                y_t.append(c["expected_decision"])
                y_p.append(res.decision.value)
        return {
            "total_scenarios": len(slice_cases),
            "scored_scenarios": len(y_t),
            "metrics": compute_gate_metrics(y_t, y_p),
        }

    slices = {
        "missing_incomplete_pico": _slice_eval([c for c in cases if "missing_pico" in c.get("scenario_tags", [])]),
        "complete_pico": _slice_eval([c for c in cases if "complete_pico" in c.get("scenario_tags", [])]),
        "single_study": _slice_eval([c for c in cases if "single_study" in c.get("scenario_tags", [])]),
        "multi_study": _slice_eval([c for c in cases if "multi_study" in c.get("scenario_tags", [])]),
        "calibrated_contract": _slice_eval([c for c in cases if "calibrated_contract" in c.get("scenario_tags", [])]),
        "uncalibrated_scores": _slice_eval([c for c in cases if "uncalibrated" in c.get("scenario_tags", [])]),
    }

    return {
        "disclaimer": (
            "Experimental controlled ablations and scenario slices on synthetic benchmark cases only. "
            "Production defaults remain unchanged; confirmed retraction quarantine cannot be disabled via GateConfig."
        ),
        "variants": variants_out,
        "robustness_slices": slices,
    }


def run_expanded_benchmark(
    cases: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    seed: int = BENCHMARK_SEED,
    include_ablations: bool = True,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Execute the Phase 11 synthetic benchmark suite with full provenance, invariants,
    per-category breakdowns, zero-denominator safety, and optional controlled ablations.
    """
    bench_cases = list(cases) if cases is not None else get_synthetic_benchmark_cases()
    validation_summary = validate_benchmark_cases(bench_cases)
    dataset_sha256 = compute_dataset_fingerprint(bench_cases)

    preset_gate_cache: Dict[str, TriStateEvidenceGate] = {}
    preset_fingerprints: Dict[str, str] = {}

    y_true: List[str] = []
    y_pred: List[str] = []
    unbounded_validities: List[float] = []
    per_scenario: List[Dict[str, Any]] = []

    by_category: Dict[str, Dict[str, Any]] = {
        cat: {
            "description": desc,
            "total": 0,
            "scored": 0,
            "ambiguous": 0,
            "y_true": [],
            "y_pred": [],
            "invariant_passes": 0,
            "reason_code_passes": 0,
            "risk_rationale_passes": 0,
        }
        for cat, desc in BENCHMARK_CATEGORIES.items()
    }

    incomp_total = 0
    incomp_as_conflict = 0
    genuine_conflict_total = 0
    conflict_as_incomp = 0

    quar_tp = quar_fp = quar_fn = quar_tn = 0
    app_tp = app_fp = app_fn = app_tn = 0

    key_code_counts: Dict[str, Dict[str, int]] = {
        rc: {"tp": 0, "fp": 0, "fn": 0} for rc in KEY_REASON_CODES
    }

    invariant_passes_total = 0
    rationale_passes_total = 0
    reason_code_suite_passes = 0
    calibrated_probs: List[float] = []
    calibrated_outcomes: List[int] = []
    calibrated_case_ids: List[str] = []

    for case in bench_cases:
        preset = case["gate_preset"]
        if preset not in preset_gate_cache:
            gate = build_gate_from_preset(preset)
            preset_gate_cache[preset] = gate
            preset_fingerprints[preset] = compute_config_fingerprint(gate)
        gate = preset_gate_cache[preset]

        items = _materialize_evidence_items(case["evidence"])
        res = gate.evaluate(case["query"], items)

        inv_ok, inv_errors = check_eligibility_invariants(res)
        if inv_ok:
            invariant_passes_total += 1

        rat_ok, rat_errors = check_risk_rationale_consistency(case, res)
        if rat_ok:
            rationale_passes_total += 1

        actual_codes = {rc.value for rc in res.reason_codes}
        exp_codes = list(case.get("expected_reason_codes", []))
        forb_codes = list(case.get("forbidden_reason_codes", []))
        missing_codes = [c for c in exp_codes if c not in actual_codes]
        present_forbidden = [c for c in forb_codes if c in actual_codes]
        rc_ok = (not missing_codes) and (not present_forbidden)
        if rc_ok:
            reason_code_suite_passes += 1

        for key_rc in KEY_REASON_CODES:
            in_exp = key_rc in exp_codes
            in_act = key_rc in actual_codes
            if in_exp and in_act:
                key_code_counts[key_rc]["tp"] += 1
            elif (not in_exp) and in_act:
                # Only count FP when case explicitly forbade key_rc OR when key_rc is in forbidden list
                if key_rc in forb_codes:
                    key_code_counts[key_rc]["fp"] += 1
            elif in_exp and (not in_act):
                key_code_counts[key_rc]["fn"] += 1

        # Eligibility map check
        actual_status_map = {
            str(r.get("source_id", "")): r.get("status")
            for r in (res.eligibility_records or [])
        }
        exp_elig = case.get("expected_eligibility") or {}
        elig_mismatches: List[str] = []
        for sid, exp_st in exp_elig.items():
            act_st = actual_status_map.get(sid)
            if act_st != exp_st:
                elig_mismatches.append(f"{sid}: {act_st} != {exp_st}")
            exp_q = exp_st in ("INVALID", "QUARANTINED")
            act_q = act_st in ("INVALID", "QUARANTINED")
            if exp_q and act_q:
                quar_tp += 1
            elif (not exp_q) and act_q:
                quar_fp += 1
            elif exp_q and (not act_q):
                quar_fn += 1
            else:
                quar_tn += 1

            exp_inel = exp_st == "VALID_BUT_INELIGIBLE"
            act_inel = act_st == "VALID_BUT_INELIGIBLE"
            if exp_inel and act_inel:
                app_tp += 1
            elif (not exp_inel) and act_inel:
                app_fp += 1
            elif exp_inel and (not act_inel):
                app_fn += 1
            else:
                app_tn += 1

        year_mismatches: List[str] = []
        exp_yv = case.get("expected_year_verified") or {}
        if exp_yv:
            actual_yv = {
                str(r.get("source_id", "")): bool((r.get("validity_result") or {}).get("is_year_verified", False))
                for r in (res.eligibility_records or [])
            }
            for sid, want in exp_yv.items():
                if actual_yv.get(sid) != bool(want):
                    year_mismatches.append(f"{sid}: is_year_verified={actual_yv.get(sid)} != {want}")

        pred_decision = res.decision.value
        trace_conflict_outcome = _extract_conflict_trace_outcome(res)

        cat = case["category"]
        cat_bucket = by_category[cat]
        cat_bucket["total"] += 1
        if inv_ok:
            cat_bucket["invariant_passes"] += 1
        if rc_ok:
            cat_bucket["reason_code_passes"] += 1
        if rat_ok:
            cat_bucket["risk_rationale_passes"] += 1

        is_amb = bool(case["is_ambiguous"])
        if is_amb:
            cat_bucket["ambiguous"] += 1
            decision_match: Optional[bool] = None
        else:
            exp_dec = case["expected_decision"]
            decision_match = pred_decision == exp_dec
            y_true.append(exp_dec)
            y_pred.append(pred_decision)
            unbounded_validities.append(round(float(res.cumulative_validity), 4))
            cat_bucket["scored"] += 1
            cat_bucket["y_true"].append(exp_dec)
            cat_bucket["y_pred"].append(pred_decision)

            if case.get("expected_conflict_outcome") == "INCOMPARABLE":
                incomp_total += 1
                if pred_decision == "CONFLICT":
                    incomp_as_conflict += 1
            if exp_dec == "CONFLICT":
                genuine_conflict_total += 1
                if trace_conflict_outcome == "INCOMPARABLE":
                    conflict_as_incomp += 1

        if (
            not is_amb
            and "calibrated_contract" in case.get("scenario_tags", [])
            and "calibrated_binary_correct" in case
            and res.verified_evidence
            and all(
                bool((doc.get("score_normalization") or {}).get("is_calibrated_probability", False))
                for doc in res.verified_evidence
            )
        ):
            mean_prob = sum(
                float((doc.get("score_normalization") or {}).get("normalized_score", 0.0))
                for doc in res.verified_evidence
            ) / len(res.verified_evidence)
            calibrated_probs.append(round(max(0.0, min(1.0, mean_prob)), 6))
            calibrated_outcomes.append(int(case["calibrated_binary_correct"]))
            calibrated_case_ids.append(case["case_id"])

        per_scenario.append({
            "case_id": case["case_id"],
            "category": cat,
            "is_synthetic": True,
            "is_ambiguous": is_amb,
            "ambiguity_reason": case.get("ambiguity_reason"),
            "gate_preset": preset,
            "config_fingerprint_sha256": preset_fingerprints[preset],
            "ground_truth_label": case["ground_truth_label"],
            "expected_decision": case["expected_decision"],
            "predicted_decision": pred_decision,
            "decision_match": decision_match,
            "expected_conflict_outcome": case["expected_conflict_outcome"],
            "observed_conflict_trace_outcome": trace_conflict_outcome,
            "risk_level": res.risk_level.value,
            "risk_initial_level": res.risk_assessment.initial_level.value,
            "risk_downgraded": bool(res.risk_assessment.downgraded),
            "cumulative_validity": round(float(res.cumulative_validity), 3),
            "eligibility_invariants_ok": inv_ok,
            "eligibility_invariant_errors": inv_errors,
            "eligibility_mismatches": elig_mismatches,
            "year_mismatches": year_mismatches,
            "reason_codes_ok": rc_ok,
            "missing_reason_codes": missing_codes,
            "forbidden_reason_codes_present": present_forbidden,
            "risk_rationale_ok": rat_ok,
            "risk_rationale_errors": rat_errors,
            "observed_reason_codes": sorted(actual_codes),
        })

    gate_metrics = compute_gate_metrics(y_true, y_pred)
    conflict_cls = gate_metrics["per_class"].get("CONFLICT", {})
    unbounded_rc = compute_risk_coverage_curve(
        y_true, y_pred, unbounded_validities, require_unit_interval=False
    )

    calibrated_ece_report: Dict[str, Any]
    if calibrated_probs:
        ece_res = compute_ece(
            calibrated_probs,
            calibrated_outcomes,
            n_bins=5,
            probability_provenance="synthetic_calibrated_score_contract_subset_only",
            is_calibrated_source=True,
        )
        calibrated_ece_report = {
            "status": "computed_calibrated_subset_only",
            "case_ids": calibrated_case_ids,
            "n_cases": len(calibrated_probs),
            "ece": ece_res["ece"],
            "note": (
                "Computed strictly on the synthetic calibrated-contract ANSWER subset; excluded uncalibrated "
                "scales. Synthetic contracts test pipeline wiring, not empirical clinical calibration."
            ),
        }
    else:
        calibrated_ece_report = {
            "status": "omitted_no_calibrated_subset",
            "case_ids": [],
            "n_cases": 0,
            "ece": None,
            "note": "No calibrated probability scenarios with binary labels were available.",
        }

    per_cat_out: Dict[str, Any] = {}
    for cat, data in by_category.items():
        n_scored = data["scored"]
        n_tot = data["total"]
        cls_cat = compute_classification_metrics(data["y_true"], data["y_pred"], labels=GATE_DECISION_LABELS)
        correct_cat = cls_cat["correct"]
        per_cat_out[cat] = {
            "description": data["description"],
            "total_scenarios": n_tot,
            "scored_scenarios": n_scored,
            "ambiguous_scenarios": data["ambiguous"],
            "decision_correct": correct_cat,
            "decision_accuracy": cls_cat["accuracy"],
            "accuracy_wilson_95ci": wilson_confidence_interval(correct_cat, n_scored),
            "decision_distribution": {
                lbl: sum(1 for p in data["y_pred"] if p == lbl)
                for lbl in GATE_DECISION_LABELS
            },
            "expected_distribution": {
                lbl: sum(1 for t in data["y_true"] if t == lbl)
                for lbl in GATE_DECISION_LABELS
            },
            "eligibility_invariant_rate": round(data["invariant_passes"] / n_tot, 4) if n_tot > 0 else None,
            "reason_code_suite_pass_rate": round(data["reason_code_passes"] / n_tot, 4) if n_tot > 0 else None,
            "risk_rationale_consistency_rate": round(data["risk_rationale_passes"] / n_tot, 4) if n_tot > 0 else None,
        }

    key_code_metrics = {
        rc: _compute_prf(cnt["tp"], cnt["fp"], cnt["fn"])
        for rc, cnt in key_code_counts.items()
    }

    try:
        import medisphere_evidence
        toolkit_version = str(getattr(medisphere_evidence, "__version__", "0.1.0"))
    except Exception:
        toolkit_version = "0.1.0"

    eval_warnings = list(gate_metrics.get("warnings", []))
    eval_warnings.append(
        "Unbounded cumulative_validity risk-coverage curve uses heuristic composite sums rather than calibrated probabilities."
    )
    if validation_summary["ambiguous_cases"] > 0:
        eval_warnings.append(
            f"{validation_summary['ambiguous_cases']} explicitly labeled ambiguous scenario(s) were excluded from "
            "forced decision accuracy denominators and reported separately."
        )

    report: Dict[str, Any] = {
        "benchmark_metadata": {
            "benchmark_version": BENCHMARK_VERSION,
            "is_synthetic_benchmark": True,
            "dataset_sha256": dataset_sha256,
            "seed": seed,
            "toolkit_version": toolkit_version,
            "source_revision": _resolve_source_revision(),
            "preset_config_fingerprints_sha256": preset_fingerprints,
            "scenario_counts": validation_summary,
        },
        "scientific_disclaimers": [
            "All benchmark scenarios and labels are synthetic and researcher-defined.",
            "Synthetic benchmark pass rates test software behavior and invariants ONLY; they do NOT establish external clinical validation, real-world retrieval accuracy, or clinical safety.",
            "No comparative superiority over external biomedical RAG systems is claimed.",
        ],
        "metric_definitions": BENCHMARK_METRIC_DEFINITIONS,
        "aggregate_metrics": {
            "decision_metrics": gate_metrics,
            "conflict_metrics": {
                "conflict_precision": conflict_cls.get("precision"),
                "conflict_recall": conflict_cls.get("recall"),
                "conflict_f1": conflict_cls.get("f1"),
                "conflict_support": conflict_cls.get("support"),
                "conflict_predicted": conflict_cls.get("predicted_count"),
                "incomparable_scenario_count": incomp_total,
                "incomparable_as_conflict_count": incomp_as_conflict,
                "incomparable_as_conflict_rate": (
                    round(incomp_as_conflict / incomp_total, 4) if incomp_total > 0 else None
                ),
                "genuine_conflict_count": genuine_conflict_total,
                "conflict_as_incomparable_count": conflict_as_incomp,
                "conflict_as_incomparable_rate": (
                    round(conflict_as_incomp / genuine_conflict_total, 4) if genuine_conflict_total > 0 else None
                ),
            },
            "quarantine_metrics": _compute_prf(quar_tp, quar_fp, quar_fn, quar_tn),
            "applicability_exclusion_metrics": _compute_prf(app_tp, app_fp, app_fn, app_tn),
            "reason_code_suite_pass_count": reason_code_suite_passes,
            "reason_code_suite_pass_rate": round(reason_code_suite_passes / len(bench_cases), 4),
            "key_reason_code_metrics": key_code_metrics,
            "eligibility_invariant_pass_count": invariant_passes_total,
            "eligibility_invariant_rate": round(invariant_passes_total / len(bench_cases), 4),
            "risk_rationale_pass_count": rationale_passes_total,
            "risk_rationale_consistency_rate": round(rationale_passes_total / len(bench_cases), 4),
            "unbounded_validity_risk_coverage": unbounded_rc,
            "calibration_metrics": calibrated_ece_report,
        },
        "per_category_breakdown": per_cat_out,
        "evaluation_warnings": eval_warnings,
        "per_scenario_outcomes": per_scenario,
    }

    if include_ablations:
        report["ablation_study"] = run_phase11_ablation_suite(bench_cases)

    _check_json_finite(report, "phase11_benchmark_report")

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    return report
