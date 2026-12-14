"""
Standalone tests for medisphere_evidence.evaluation and medisphere_evidence.experimental.
Runs with zero external LLM server or ML dependencies.
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from medisphere_evidence import (
    ClinicalConflictDetector,
    EvidenceItem,
    GateConfig,
    GateDecision,
    MetadataConfig,
    MetadataExtractor,
    NormalizedScore,
    RiskLevel,
    RiskThresholds,
    RuleBasedRiskClassifier,
    ScoreNormalizationConfig,
    ScoreScale,
    TriStateEvidenceGate,
)
from medisphere_evidence.evaluation import (
    EvaluationResult,
    EvidenceEvaluator,
    compute_aurc,
    compute_classification_metrics,
    compute_ece,
    compute_gate_metrics,
    compute_risk_coverage_curve,
    run_ablation_study,
    run_threshold_sensitivity,
    wilson_confidence_interval,
)
from medisphere_evidence.experimental import analyze_claim_evidence, extract_claims


class _FakeLLMClient:
    def __init__(self, responses_by_pmid):
        self.responses_by_pmid = responses_by_pmid

    def complete(self, system_prompt: str, user_prompt: str, *, max_tokens: int = 850, timeout: int = 90) -> str:
        for pmid, payload in self.responses_by_pmid.items():
            if f"PMID: {pmid}" in user_prompt:
                return json.dumps(payload)
        return '{"claims": []}'


class TestStandaloneEvaluation(unittest.TestCase):
    def test_gate_metrics_risk_coverage_and_ece(self):
        y_true = ["ANSWER", "CONFLICT", "ABSTAIN", "ABSTAIN"]
        y_pred = ["ANSWER", "ANSWER", "ABSTAIN", "CONFLICT"]
        gm = compute_gate_metrics(y_true, y_pred)
        self.assertEqual(gm["total"], 4)
        self.assertEqual(gm["correct"], 2)
        self.assertEqual(gm["abstention_rate"], 0.25)
        self.assertAlmostEqual(gm["false_acceptance_rate"], 1 / 3, places=4)
        self.assertAlmostEqual(gm["false_conflict_rate"], 1 / 3, places=4)
        self.assertEqual(gm["unsupported_answer_rate"], 0.0)
        self.assertEqual(gm["conflict_masked_as_answer_rate"], 1.0)
        self.assertEqual(gm["unnecessary_abstention_rate"], 0.0)

        curve = compute_risk_coverage_curve(y_true, y_pred, [0.9, 0.8, 0.2, 0.6])
        self.assertEqual(len(curve), 4)

        ece = compute_ece([0.9, 0.1, 0.85, 0.2], [1, 0, 1, 0], n_bins=5)
        self.assertGreaterEqual(ece["ece"], 0.0)
        self.assertLessEqual(ece["ece"], 1.0)
        self.assertFalse(ece["is_empirically_verified_by_toolkit"])

    def test_threshold_sensitivity_and_ablation(self):
        cases = [
            {
                "query": "What is the mechanism of beta blockers?",
                "evidence": [
                    {"id": "1", "title": "Beta Blocker Review", "text": "Comprehensive review in adults.", "score": 0.75, "year": 2024}
                ],
                "expected_decision": "ANSWER",
            }
        ]
        cfg = GateConfig(score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY))
        sweep = run_threshold_sensitivity(
            cases,
            "min_normalized_relevance",
            [0.3, 0.8],
            risk_tier=RiskLevel.LOW,
            base_config=cfg,
        )
        self.assertEqual(len(sweep), 2)
        self.assertEqual(sweep[0]["metrics"]["accuracy"], 1.0)
        self.assertEqual(sweep[1]["metrics"]["abstention_rate"], 1.0)
        self.assertIsNotNone(sweep[0]["leakage_warning"])

        ablation = run_ablation_study(
            cases,
            {
                "default_low": lambda: TriStateEvidenceGate(config=cfg),
                "strict_classifier": lambda: TriStateEvidenceGate(
                    config=cfg,
                    risk_classifier=RuleBasedRiskClassifier(include_historical_taxonomy_low_rules=True),
                ),
            },
        )
        self.assertEqual(ablation["total_cases"], 1)
        self.assertIn("default_low", ablation["variants"])
        self.assertEqual(ablation["failed_variants_count"], 0)

    def test_evaluator_generic_cases(self):
        cfg = GateConfig(score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY))
        ev = EvidenceEvaluator(gate=TriStateEvidenceGate(config=cfg))
        res = ev.evaluate_gate_decisions([
            {
                "query": "Definition of hypertension",
                "evidence": [{"id": "10", "title": "Review", "text": "Systematic review of hypertension.", "score": 0.9, "year": 2024}],
                "expected_decision": "ANSWER",
            }
        ])
        self.assertEqual(res.accuracy, 1.0)


class TestPhase3ECEAndMetrics(unittest.TestCase):
    def test_ece_hand_calculated_perfect_incorrect_and_boundaries(self):
        # Hand-calculated perfect bins: [0.8, 0.8, 0.8, 0.8, 0.8], outcomes [1,1,1,1,0] -> emp_acc=0.8 -> ece=0.0
        perf = compute_ece([0.8, 0.8, 0.8, 0.8, 0.8], [1, 1, 1, 1, 0], n_bins=5)
        self.assertEqual(perf["ece"], 0.0)
        self.assertEqual(perf["status"], "ok")

        # Hand-calculated incorrect: 0.9 -> bin4 |0-0.9|=0.9; 0.2 -> bin1 |1-0.2|=0.8 -> 0.5*(0.9+0.8) = 0.85
        bad = compute_ece([0.9, 0.2], [0, 1], n_bins=5)
        self.assertAlmostEqual(bad["ece"], 0.85, places=6)

        # Bin boundary 1.0 included in final bin, [low, high) for lower bins
        b_res = compute_ece([0.0, 0.1, 0.3, 0.7, 1.0], [0, 0, 1, 1, 1], n_bins=10)
        self.assertEqual(b_res["bins"][0]["count"], 1)
        self.assertEqual(b_res["bins"][1]["count"], 1)
        self.assertEqual(b_res["bins"][3]["count"], 1)
        self.assertEqual(b_res["bins"][7]["count"], 1)
        self.assertEqual(b_res["bins"][9]["count"], 1)
        json.dumps(b_res, allow_nan=False)

    def test_ece_empty_mismatched_invalid_inputs_and_provenance(self):
        empty = compute_ece([], [], n_bins=5)
        self.assertIsNone(empty["ece"])
        self.assertEqual(empty["n"], 0)
        self.assertEqual(empty["status"], "empty")
        self.assertTrue(empty["warnings"])
        json.dumps(empty, allow_nan=False)

        with self.assertRaises(ValueError):
            compute_ece([0.5], [1, 0], n_bins=5)

        for bad_probs, outcomes in [
            ([float("nan"), 0.5], [1, 0]),
            ([float("inf"), 0.5], [1, 0]),
            ([float("-inf"), 0.5], [1, 0]),
            ([-0.01, 0.5], [1, 0]),
            ([1.01, 0.5], [1, 0]),
            ([True, False], [1, 0]),
            (["0.5", 0.5], [1, 0]),  # type: ignore[list-item]
        ]:
            with self.assertRaises(ValueError):
                compute_ece(bad_probs, outcomes, n_bins=5)

        for bad_y in ([2, 0], [-1, 0], [0.9, 0], [True, False], ["1", 0]):
            with self.assertRaises(ValueError):
                compute_ece([0.5, 0.5], bad_y, n_bins=5)  # type: ignore[arg-type]

        for bad_bins in (True, False, 0, -2, 2.5):
            with self.assertRaises(ValueError):
                compute_ece([0.5, 0.5], [1, 0], n_bins=bad_bins)  # type: ignore[arg-type]

        # Provenance: unspecified adds warning; calibrated flag still never implies toolkit verification
        unspec = compute_ece([0.9], [1], n_bins=5)
        self.assertEqual(unspec["probability_provenance"], "unspecified")
        self.assertFalse(unspec["is_calibrated_source"])
        self.assertTrue(any("NOT empirically calibrated" in w for w in unspec["warnings"]))

        decl = compute_ece(
            [0.9],
            [1],
            n_bins=5,
            probability_provenance="platt_heldout_v1",
            is_calibrated_source=True,
        )
        self.assertEqual(decl["probability_provenance"], "platt_heldout_v1")
        self.assertTrue(decl["is_calibrated_source"])
        self.assertFalse(decl["is_empirically_verified_by_toolkit"])

    def test_classification_and_tristate_gate_metrics_and_gaming_visibility(self):
        # Perfect, all-wrong, missing class, empty, zero-denominator
        perf = compute_classification_metrics(["ANSWER", "CONFLICT", "ABSTAIN"], ["ANSWER", "CONFLICT", "ABSTAIN"])
        self.assertEqual(perf["accuracy"], 1.0)
        self.assertEqual(perf["macro_f1"], 1.0)
        self.assertEqual(perf["balanced_accuracy"], 1.0)
        for cls in ("ANSWER", "CONFLICT", "ABSTAIN"):
            self.assertEqual(perf["per_class"][cls]["specificity"], 1.0)

        wrong = compute_classification_metrics(["ANSWER", "CONFLICT", "ABSTAIN"], ["CONFLICT", "ABSTAIN", "ANSWER"])
        self.assertEqual(wrong["accuracy"], 0.0)
        self.assertEqual(wrong["balanced_accuracy"], 0.0)
        self.assertIsNone(wrong["macro_f1"])

        empty_cls = compute_gate_metrics([], [])
        self.assertIsNone(empty_cls["accuracy"])
        self.assertIsNone(empty_cls["abstention_rate"])
        self.assertIsNone(empty_cls["unsupported_answer_rate"])

        # Strict validation rejects ACCEPT / None / non-str
        for bad_y_t, bad_y_p in [
            (["ACCEPT"], ["ANSWER"]),
            (["ANSWER"], [None]),
            (["ANSWER"], [123]),
        ]:
            with self.assertRaises(ValueError):
                compute_gate_metrics(bad_y_t, bad_y_p)  # type: ignore[arg-type]

        # Separated tri-state error rates (hand-calculated):
        # Expected ANSWER (2): 1 ANSWER, 1 ABSTAIN -> unnecessary_abstention_rate = 0.5
        # Expected CONFLICT (2): 1 ANSWER, 1 CONFLICT -> conflict_masked_as_answer_rate = 0.5, abstention_on_conflict_rate = 0.0
        # Expected ABSTAIN (2): 1 ANSWER, 1 ABSTAIN -> unsupported_answer_rate = 0.5
        # FAR = (1 + 1) / (2 + 2) = 0.5; FCR = 0 / (2 + 2) = 0.0
        gm = compute_gate_metrics(
            ["ANSWER", "ANSWER", "CONFLICT", "CONFLICT", "ABSTAIN", "ABSTAIN"],
            ["ANSWER", "ABSTAIN", "ANSWER", "CONFLICT", "ANSWER", "ABSTAIN"],
        )
        self.assertEqual(gm["unsupported_answer_rate"], 0.5)
        self.assertEqual(gm["conflict_masked_as_answer_rate"], 0.5)
        self.assertEqual(gm["unnecessary_abstention_rate"], 0.5)
        self.assertEqual(gm["abstention_on_conflict_rate"], 0.0)
        self.assertEqual(gm["false_acceptance_rate"], 0.5)
        self.assertEqual(gm["false_conflict_rate"], 0.0)
        self.assertEqual(gm["confidence_intervals"]["unsupported_answer_rate"]["numerator"], 1)
        self.assertEqual(gm["confidence_intervals"]["unsupported_answer_rate"]["denominator"], 2)

        # All-ABSTAIN gaming exposes 0% ANSWER/CONFLICT recall + warning
        all_abs = compute_gate_metrics(["ANSWER", "CONFLICT", "ABSTAIN"], ["ABSTAIN", "ABSTAIN", "ABSTAIN"])
        self.assertEqual(all_abs["false_acceptance_rate"], 0.0)
        self.assertEqual(all_abs["per_class"]["ANSWER"]["recall"], 0.0)
        self.assertEqual(all_abs["per_class"]["CONFLICT"]["recall"], 0.0)
        self.assertEqual(all_abs["unnecessary_abstention_rate"], 1.0)
        self.assertTrue(any("All-ABSTAIN" in w for w in all_abs["warnings"]))

        # Severe imbalance (99 ABSTAIN + 1 ANSWER) flagged clearly
        imb = compute_gate_metrics(["ABSTAIN"] * 99 + ["ANSWER"], ["ABSTAIN"] * 100)
        self.assertTrue(any("imbalance" in w.lower() for w in imb["warnings"]))
        self.assertEqual(imb["per_class"]["ANSWER"]["recall"], 0.0)

    def test_risk_coverage_zero_coverage_ties_aurc_and_validation(self):
        self.assertEqual(compute_risk_coverage_curve([], [], []), [])
        self.assertIsNone(compute_aurc([]))

        # All-ABSTAIN -> selective_risk is None (never 0.0), coverage 0.0
        all_abs = compute_risk_coverage_curve(["ANSWER", "CONFLICT"], ["ABSTAIN", "ABSTAIN"], [0.9, 0.2])
        for pt in all_abs:
            self.assertEqual(pt["coverage"], 0.0)
            self.assertIsNone(pt["selective_risk"])
            self.assertIsNone(pt["selective_accuracy"])
        self.assertIsNone(compute_aurc(all_abs))

        # Separate ANSWER vs CONFLICT coverage + zero-coverage point at tau=0.99 (ABSTAIN)
        mixed = compute_risk_coverage_curve(
            ["ANSWER", "CONFLICT", "ABSTAIN"],
            ["ABSTAIN", "CONFLICT", "ANSWER"],
            [0.99, 0.80, 0.40],
            require_unit_interval=True,
        )
        self.assertEqual(len(mixed), 3)
        self.assertEqual(mixed[0]["threshold"], 0.99)
        self.assertEqual(mixed[0]["selected_count"], 0)
        self.assertIsNone(mixed[0]["selective_risk"])
        self.assertEqual(mixed[1]["conflict_selected_count"], 1)
        self.assertEqual(mixed[1]["answer_selected_count"], 0)
        self.assertEqual(mixed[1]["answer_coverage"], 0.0)
        self.assertAlmostEqual(mixed[1]["coverage"], 1 / 3, places=4)
        self.assertEqual(mixed[1]["selective_risk"], 0.0)
        self.assertEqual(mixed[2]["answer_selected_count"], 1)
        self.assertEqual(mixed[2]["conflict_selected_count"], 1)
        self.assertAlmostEqual(mixed[2]["selective_risk"], 0.5, places=4)

        # Hand-calculated AURC across two positive-coverage points (cov 1/3 risk 0.0 -> cov 2/3 risk 0.5):
        # 0.5 * (0.0 + 0.5) * (0.6667 - 0.3333) = 0.08335
        aurc_val = compute_aurc(mixed)
        self.assertIsNotNone(aurc_val)
        self.assertAlmostEqual(aurc_val, 0.5 * (0.0 + 0.5) * (0.6667 - 0.3333), places=5)

        # Ties group into single threshold deterministically
        ties = compute_risk_coverage_curve(["ANSWER", "CONFLICT", "ABSTAIN"], ["ANSWER", "ANSWER", "CONFLICT"], [0.8, 0.8, 0.8])
        self.assertEqual(len(ties), 1)
        self.assertEqual(ties[0]["selected_count"], 3)

        # Invalid confidences rejected
        for bad_c in ([float("nan")], [float("inf")], [True], ["0.5"]):
            with self.assertRaises(ValueError):
                compute_risk_coverage_curve(["ANSWER"], ["ANSWER"], bad_c)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compute_risk_coverage_curve(["ANSWER"], ["ANSWER"], [1.2], require_unit_interval=True)


class TestPhase3CalibrationRunnerAndShadow(unittest.TestCase):
    def setUp(self):
        self.extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))
        self.cos_cfg = GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY)
        )
        self.low_case = [{
            "case_id": "LOW-1",
            "query": "What is the pathophysiology of atherosclerosis?",
            "evidence": [{"id": "D1", "title": "Review", "text": "Comprehensive review in adults.", "score": 0.9, "year": 2024}],
            "expected_decision": "ANSWER",
        }]

    def test_threshold_sensitivity_preserves_base_config_and_rejects_invalid(self):
        # Custom LOW min_cumulative_validity=0.95 must NOT be clobbered by DEFAULT_RISK_THRESHOLDS (0.25)
        custom_cfg = GateConfig(
            risk_thresholds={
                "LOW": RiskThresholds(
                    min_score=4.0,
                    min_quorum=1,
                    min_cumulative_validity=0.95,
                    min_paper_validity=0.15,
                    min_normalized_relevance=0.35,
                )
            },
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
        )
        sweep = run_threshold_sensitivity(
            self.low_case,
            "min_normalized_relevance",
            [0.35],
            risk_tier=RiskLevel.LOW,
            base_config=custom_cfg,
        )
        # Single doc ~ 0.9 * 0.6 = 0.54 < 0.95 custom floor -> must ABSTAIN
        self.assertEqual(sweep[0]["metrics"]["decision_distribution"]["ABSTAIN"], 1)
        self.assertEqual(sweep[0]["effective_thresholds"]["LOW"]["min_cumulative_validity"], 0.95)
        self.assertEqual(sweep[0]["sample_count"], 1)
        self.assertIn("leakage", sweep[0]["leakage_warning"].lower())

        # Heldout flag removes leakage warning
        held = run_threshold_sensitivity(
            self.low_case,
            "min_normalized_relevance",
            [0.35],
            risk_tier=RiskLevel.LOW,
            base_config=custom_cfg,
            is_heldout_eval_set=True,
        )
        self.assertIsNone(held[0]["leakage_warning"])

        # Reject invalid / duplicate thresholds & malformed cases
        for bad_vals in ([], [0.5, 0.5], [float("nan")], [float("inf")], [True], [1.5]):
            with self.assertRaises(ValueError):
                run_threshold_sensitivity(
                    self.low_case,
                    "min_normalized_relevance",
                    bad_vals,  # type: ignore[arg-type]
                    base_config=self.cos_cfg,
                )
        with self.assertRaises(ValueError):
            run_threshold_sensitivity(self.low_case, "nonexistent_param", [0.5], base_config=self.cos_cfg)
        with self.assertRaises(ValueError):
            run_threshold_sensitivity(
                [{"query": "Q", "expected_decision": "ACCEPT"}],
                "min_normalized_relevance",
                [0.5],
                base_config=self.cos_cfg,
            )

    def test_ablation_detects_identical_variants_and_isolates_failures(self):
        def broken_factory():
            raise RuntimeError("broken factory")

        ab = run_ablation_study(
            self.low_case,
            {
                "v1": lambda: TriStateEvidenceGate(config=self.cos_cfg, metadata_validator=self.extractor),
                "v1_clone": lambda: TriStateEvidenceGate(config=self.cos_cfg, metadata_validator=self.extractor),
                "broken": broken_factory,
            },
        )
        self.assertEqual(ab["evaluated_variants_count"], 2)
        self.assertEqual(ab["failed_variants_count"], 1)
        self.assertEqual(ab["variants"]["broken"]["status"], "failed")
        self.assertIn("v1", ab["identical_config_groups"][0])
        self.assertIn("v1_clone", ab["identical_config_groups"][0])
        self.assertIn("v1", ab["identical_output_groups"][0])
        self.assertTrue(len(ab["warnings"]) >= 2)
        json.dumps(ab, allow_nan=False)

    def test_retraction_evaluation_confusion_matrix_and_query_propagation(self):
        ev = EvidenceEvaluator(gate=TriStateEvidenceGate(config=self.cos_cfg, metadata_validator=self.extractor))
        # Case with 1 TP (RETRACTED '111'), 1 FN (unmarked expected '112'), 1 FP ('222' flagged as RETRACTED), 1 TN ('223' clean)
        cases = [
            {
                "case_id": "RET-MIXED",
                "query": "What is the mechanism of drug Z?",
                "docs": [
                    {"source_id": "111", "title": "RETRACTED: Study 1", "text": "RETRACTED: data invalid.", "score": 0.9, "year": 2024},
                    {"source_id": "112", "title": "Study 2", "text": "Randomized trial in adults.", "score": 0.9, "year": 2024},
                    {"source_id": "222", "title": "RETRACTED: False-positive marker on control doc", "text": "Statement of retraction attached in error.", "score": 0.9, "year": 2024},
                    {"source_id": "223", "title": "Clean RCT", "text": "Randomized controlled trial in adults.", "score": 0.9, "year": 2024},
                ],
                "expected_quarantined": {"111", "112"},
            }
        ]
        res = ev.evaluate_retraction_exclusion(cases)
        self.assertEqual(res.total, 4)
        self.assertEqual(res.correct, 2)  # TP=1 + TN=1
        self.assertEqual(res.accuracy, 0.5)  # Not aliased as recall!
        self.assertEqual(res.per_class["tp"], 1)
        self.assertEqual(res.per_class["fn"], 1)
        self.assertEqual(res.per_class["fp"], 1)
        self.assertEqual(res.per_class["tn"], 1)
        self.assertEqual(res.per_class["precision"], 0.5)
        self.assertEqual(res.per_class["recall"], 0.5)
        self.assertEqual(res.per_class["false_quarantine_rate"], 0.5)

        empty_ret = ev.evaluate_retraction_exclusion([])
        self.assertEqual(empty_ret.total, 0)
        self.assertIsNone(empty_ret.accuracy)
        self.assertIsNone(empty_ret.per_class["precision"])

    def test_shadow_compare_all_six_transitions(self):
        gate = TriStateEvidenceGate(config=self.cos_cfg, metadata_validator=self.extractor)
        # 1. Legacy ABSTAIN (<5.0) -> New CONFLICT (cosine opposing HIGH risk)
        c_abstain_conflict = gate.shadow_compare(
            "Does Drug Alpha improve survival in acute myocardial infarction?",
            [
                {"id": "A", "title": "Drug Alpha Significantly Improved Survival: RCT", "text": "In adults, Drug Alpha significantly reduced mortality.", "score": 0.9, "year": 2024},
                {"id": "B", "title": "Drug Alpha Failed to Improve Survival: RCT", "text": "In adults, Drug Alpha failed to reduce mortality.", "score": 0.88, "year": 2024},
            ],
        )
        self.assertEqual(c_abstain_conflict["legacy_decision"], "ABSTAIN")
        self.assertEqual(c_abstain_conflict["new_decision"], "CONFLICT")
        self.assertFalse(c_abstain_conflict["agrees"])
        self.assertIn("CONFLICT_DETECTED_FROM_ABSTAIN", c_abstain_conflict["divergence_type"])

        # Compare summary across ABSTAIN->CONFLICT, ABSTAIN->ANSWER, ACCEPT->CONFLICT, ACCEPT->ABSTAIN, ACCEPT->ANSWER, ABSTAIN->ABSTAIN
        logit_gate = TriStateEvidenceGate(metadata_validator=self.extractor)
        ev = EvidenceEvaluator(gate=logit_gate)
        comp = ev.compare_legacy_vs_tristate([
            {   # ACCEPT->CONFLICT (scores >=5.0, HIGH opposing)
                "query": "Does Drug Alpha improve survival in acute myocardial infarction?",
                "evidence": [
                    {"id": "1", "title": "Drug Alpha Improved Survival: RCT", "text": "In adults, Drug Alpha significantly reduced mortality.", "score": 10.5, "year": 2024},
                    {"id": "2", "title": "Drug Alpha Failed to Improve Survival: RCT", "text": "In adults, Drug Alpha failed to reduce mortality.", "score": 10.2, "year": 2024},
                ],
            },
            {   # ACCEPT->ABSTAIN (scores >=5.0, HIGH concordant uncalibrated blocked by Phase 2)
                "query": "Emergency treatment for acute myocardial infarction",
                "evidence": [
                    {"id": "3", "title": "RCT 1", "text": "Randomized controlled trial in adults.", "score": 10.5, "year": 2024},
                    {"id": "4", "title": "RCT 2", "text": "Randomized controlled trial in adults.", "score": 10.2, "year": 2024},
                ],
            },
            {   # ABSTAIN->ANSWER (1 doc >=4.0 LOW risk)
                "query": "What is the cellular definition of atherosclerosis?",
                "evidence": [{"id": "5", "title": "Pathophysiology of Atherosclerosis: A Systematic Review", "text": "Comprehensive systematic review in adults.", "score": 4.8, "year": 2024}],
            },
            {   # ACCEPT->ANSWER (2 docs >=5.0 MEDIUM)
                "query": "What are the benefits of SGLT2 inhibitors in heart failure?",
                "evidence": [
                    {"id": "6", "title": "RCT A", "text": "Randomized controlled trial in adults.", "score": 9.0, "year": 2024},
                    {"id": "7", "title": "RCT B", "text": "Randomized controlled trial in adults.", "score": 8.5, "year": 2024},
                ],
            },
            {   # ABSTAIN->ABSTAIN
                "query": "Fictional disease dose",
                "evidence": [{"id": "8", "title": "Unrelated", "text": "Cooking recipe.", "score": -5.0}],
            },
        ])
        self.assertEqual(comp["transitions"]["ACCEPT->CONFLICT"], 1)
        self.assertEqual(comp["transitions"]["ACCEPT->ABSTAIN"], 1)
        self.assertEqual(comp["transitions"]["ABSTAIN->ANSWER"], 1)
        self.assertEqual(comp["transitions"]["ACCEPT->ANSWER"], 1)
        self.assertEqual(comp["transitions"]["ABSTAIN->ABSTAIN"], 1)
        self.assertEqual(comp["agreement_rate"], 0.4)

    def test_runner_validation_duplicate_ids_stratification_partial_failures_and_json(self):
        class FlakyGate(TriStateEvidenceGate):
            def evaluate(self, query, evidence):
                if "EXPLODE" in query:
                    raise RuntimeError("boom during eval")
                return super().evaluate(query, evidence)

        ev = EvidenceEvaluator(gate=FlakyGate(config=self.cos_cfg, metadata_validator=self.extractor))
        batch = [
            {
                "case_id": "C-LOW",
                "query": "What is atherosclerosis?",
                "evidence": [{"id": "1", "title": "Review", "text": "Comprehensive review in adults.", "score": 0.9, "year": 2024}],
                "expected_decision": "ANSWER",
            },
            {   # Duplicate explicit ID
                "case_id": "C-LOW",
                "query": "Duplicate ID",
                "evidence": [],
                "expected_decision": "ABSTAIN",
            },
            {   # Invalid decision label
                "case_id": "C-BAD",
                "query": "Valid query",
                "evidence": [],
                "expected_decision": "ACCEPT",
            },
            {   # Runtime failure
                "case_id": "C-ERR",
                "query": "EXPLODE this query",
                "evidence": [],
                "expected_decision": "ABSTAIN",
            },
            {
                "case_id": "C-HIGH",
                "query": "Emergency treatment protocol for acute myocardial infarction",
                "evidence": [
                    {"id": "H1", "title": "RCT 1", "text": "RCT in adults.", "score": 0.9, "year": 2024},
                    {"id": "H2", "title": "RCT 2", "text": "RCT in adults.", "score": 0.9, "year": 2024},
                ],
                "expected_decision": "ABSTAIN",
            },
        ]
        res = ev.evaluate_gate_decisions(batch)
        self.assertEqual(res.counts["submitted"], 5)
        self.assertEqual(res.counts["evaluated"], 2)
        self.assertEqual(res.counts["invalid"], 2)
        self.assertEqual(res.counts["failed"], 1)
        self.assertEqual(res.counts["excluded"], 3)
        self.assertEqual(res.counts["duplicate_ids"], ["C-LOW"])
        self.assertIn("LOW", res.risk_tier_metrics)
        self.assertIn("HIGH", res.risk_tier_metrics)
        self.assertIsNone(res.extra["risk_coverage_curve"])
        self.assertIsInstance(res.extra["unbounded_validity_risk_coverage"], list)
        self.assertTrue(any("Excluded 3" in w for w in res.warnings))

        with tempfile.TemporaryDirectory() as tmp:
            saved = ev.save_report(res.to_dict(), str(Path(tmp) / "report.json"))
            parsed = json.loads(Path(saved).read_text(encoding="utf-8"))
            self.assertEqual(parsed["counts"]["excluded"], 3)

        # Strict mode rejects invalid case upfront
        with self.assertRaises(ValueError):
            ev.evaluate_gate_decisions([{"case_id": "X", "query": "Q", "expected_decision": "MAYBE"}], strict=True)

        # Reject non-finite save_report
        with self.assertRaises(ValueError):
            ev.save_report({"bad": float("nan")}, "ignored.json")


class TestExperimentalClaimIntelligenceDI(unittest.TestCase):
    def test_analyze_with_injected_llm_client_no_network(self):
        client = _FakeLLMClient({
            "D1": {
                "claims": [{
                    "intervention": "Drug A",
                    "comparator": "placebo",
                    "population": "adults with heart failure",
                    "outcome": "mortality",
                    "effect_direction": "BENEFICIAL",
                    "effect_measure": "HR 0.75",
                }]
            },
            "D2": {
                "claims": [{
                    "intervention": "Drug A",
                    "comparator": "placebo",
                    "population": "adults with heart failure",
                    "outcome": "mortality",
                    "effect_direction": "HARMFUL",
                    "effect_measure": "HR 1.25",
                }]
            },
        })
        docs = [
            {"id": "D1", "title": "Trial 1", "text": "Drug A lowered mortality vs placebo."},
            {"id": "D2", "title": "Trial 2", "text": "Drug A increased mortality vs placebo."},
        ]
        out = analyze_claim_evidence(docs, llm_client=client)
        self.assertEqual(out["status"], "success")
        self.assertEqual(out["claims_extracted"], 2)
        self.assertEqual(len(out["comparisons"]), 1)
        self.assertEqual(out["comparisons"][0]["comparison"]["decision"], "POTENTIAL_CONTRADICTION")

    def test_extract_claims_without_client_fails_gracefully(self):
        res = extract_claims("Title", "Abstract", pmid="1")
        self.assertEqual(res["status"], "failed")
        self.assertIn("configured", res["error"].lower())


class TestPhase3AuditTargetedCorrections(unittest.TestCase):
    def setUp(self):
        self.extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))
        self.cos_cfg = GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY)
        )
        self.low_case = [{
            "case_id": "LOW-1",
            "query": "What is the pathophysiology of atherosclerosis?",
            "evidence": [{"id": "D1", "title": "Review", "text": "Comprehensive review in adults.", "score": 0.9, "year": 2024}],
            "expected_decision": "ANSWER",
        }]

    def test_wilson_z_and_counts_validation_and_hand_checked_levels(self):
        for bad_z in (float("nan"), float("inf"), float("-inf"), -1.96, 0.0, True, False, "1.96"):
            with self.assertRaises(ValueError):
                wilson_confidence_interval(5, 10, z=bad_z)  # type: ignore[arg-type]

        for bad_s, bad_n in ((-1, 10), (11, 10), (True, 10), (5, False), (5, -1)):
            with self.assertRaises(ValueError):
                wilson_confidence_interval(bad_s, bad_n)  # type: ignore[arg-type]

        self.assertIsNone(wilson_confidence_interval(0, 0))

        # Hand-checked zero and all successes (n=10, z=1.959964 -> z^2/10 = 0.3841459, denom = 1.3841459)
        w0 = wilson_confidence_interval(0, 10)
        assert w0 is not None
        self.assertEqual(w0["lower"], 0.0)
        self.assertAlmostEqual(w0["upper"], 0.2775, places=4)
        self.assertEqual(w0["confidence_level"], 0.95)

        w10 = wilson_confidence_interval(10, 10)
        assert w10 is not None
        self.assertAlmostEqual(w10["lower"], 0.7225, places=4)
        self.assertEqual(w10["upper"], 1.0)
        self.assertEqual(w10["confidence_level"], 0.95)

        # 90%, 95%, 99% critical values -> exact implied confidence_level = erf(z / sqrt(2))
        w90 = wilson_confidence_interval(5, 10, z=1.6448536269514722)
        w95 = wilson_confidence_interval(5, 10, z=1.959963984540054)
        w99 = wilson_confidence_interval(5, 10, z=2.5758293035489004)
        assert w90 is not None and w95 is not None and w99 is not None
        self.assertEqual(w90["confidence_level"], 0.9)
        self.assertEqual(w95["confidence_level"], 0.95)
        self.assertEqual(w99["confidence_level"], 0.99)
        self.assertLess(w99["lower"], w95["lower"])
        self.assertLess(w95["lower"], w90["lower"])
        self.assertGreater(w99["upper"], w95["upper"])
        self.assertGreater(w95["upper"], w90["upper"])
        # Exact 90%: p=0.5, z^2=2.705543, n=10 -> half=(1.644854*sqrt((0.25+2.705543/40)/10))/(1+2.705543/10) = 0.2308
        self.assertAlmostEqual(w90["lower"], 0.2692, places=3)
        self.assertAlmostEqual(w90["upper"], 0.7308, places=3)

    def test_retraction_input_validation_strict_and_nonstrict(self):
        ev = EvidenceEvaluator(gate=TriStateEvidenceGate(config=self.cos_cfg, metadata_validator=self.extractor))
        valid_docs = [
            {"pmid": "111", "title": "RETRACTED: Bad", "text": "RETRACTED: invalid.", "score": 0.9, "year": 2024},
            {"pmid": "222", "title": "Clean RCT", "text": "Randomized trial in adults.", "score": 0.9, "year": 2024},
        ]

        invalid_cases = [
            {"case_id": "STR-EXP", "docs": valid_docs, "expected_quarantined": "111"},
            {"case_id": "BYTES-EXP", "docs": valid_docs, "expected_quarantined": b"111"},
            {"case_id": "INT-EXP", "docs": valid_docs, "expected_quarantined": 123},
            {"case_id": "BAD-Q", "query": 123, "docs": valid_docs, "expected_quarantined": {"111"}},
            {"case_id": "EMPTY-Q", "query": "   ", "docs": valid_docs, "expected_quarantined": {"111"}},
            {"case_id": "DUP-DOC", "docs": [valid_docs[0], valid_docs[0]], "expected_quarantined": {"111"}},
            {
                "case_id": "DUP-CONFLICT",
                "docs": [valid_docs[0], {"pmid": "111", "title": "Clean copy", "text": "Adult study.", "score": 0.9, "year": 2024}],
                "expected_quarantined": {"111"},
            },
        ]
        for bad_case in invalid_cases:
            with self.assertRaises(ValueError):
                ev.evaluate_retraction_exclusion([bad_case], strict=True)

        # Mixed valid (set/list + omitted query) + invalid cases under strict=False
        mixed_batch = invalid_cases + [
            {"case_id": "VALID-SET", "query": "Does therapy work?", "docs": valid_docs, "expected_quarantined": {"111"}},
            {"case_id": "VALID-LIST-NO-Q", "docs": valid_docs, "expected_quarantined": ["111"]},
        ]
        res = ev.evaluate_retraction_exclusion(mixed_batch, strict=False)
        self.assertEqual(res.counts["submitted"], 9)
        self.assertEqual(res.counts["invalid"], 7)
        self.assertEqual(res.counts["evaluated_cases"], 2)
        self.assertEqual(res.counts["excluded"], 7)
        self.assertEqual(res.total, 4)  # 2 valid docs x 2 valid cases
        self.assertEqual(res.correct, 4)
        self.assertEqual(res.accuracy, 1.0)
        self.assertTrue(any("omitted 'query'" in w for w in res.warnings))
        self.assertTrue(any("Excluded 7" in w for w in res.warnings))
        json.dumps(res.to_dict(), allow_nan=False)

    def test_runner_confidence_validation_strict_and_nonstrict(self):
        ev = EvidenceEvaluator(gate=TriStateEvidenceGate(config=self.cos_cfg, metadata_validator=self.extractor))
        bad_conf_values = [float("nan"), float("inf"), float("-inf"), -0.1, 1.2, True, False, "0.8"]
        for bad_c in bad_conf_values:
            with self.assertRaises(ValueError):
                ev.evaluate_gate_decisions(
                    [{
                        "case_id": "BAD-CONF",
                        "query": "What is asthma?",
                        "evidence": [],
                        "expected_decision": "ABSTAIN",
                        "confidence": bad_c,
                    }],
                    strict=True,
                )

        # Mixed batch under strict=False: invalid confidence cases excluded; valid cases with confidences still produce prob curve
        batch = [
            {"case_id": "C-NAN", "query": "What is asthma?", "evidence": [], "expected_decision": "ABSTAIN", "confidence": float("nan")},
            {"case_id": "C-GT1", "query": "What is asthma?", "evidence": [], "expected_decision": "ABSTAIN", "confidence": 1.5},
            {"case_id": "C-BOOL", "query": "What is asthma?", "evidence": [], "expected_decision": "ABSTAIN", "confidence": True},
            {"case_id": "C-STR", "query": "What is asthma?", "evidence": [], "expected_decision": "ABSTAIN", "confidence": "0.5"},
            {
                "case_id": "C-GOOD-1",
                "query": "What is atherosclerosis?",
                "evidence": [{"id": "1", "title": "Review", "text": "Comprehensive review in adults.", "score": 0.9, "year": 2024}],
                "expected_decision": "ANSWER",
                "confidence": 0.9,
            },
            {
                "case_id": "C-GOOD-2",
                "query": "Unknown condition",
                "evidence": [],
                "expected_decision": "ABSTAIN",
                "confidence": 0.2,
            },
        ]
        res = ev.evaluate_gate_decisions(batch, strict=False)
        self.assertEqual(res.counts["submitted"], 6)
        self.assertEqual(res.counts["invalid"], 4)
        self.assertEqual(res.counts["evaluated"], 2)
        self.assertEqual(res.counts["excluded"], 4)
        self.assertIsNotNone(res.extra["risk_coverage_curve"])
        json.dumps(res.to_dict(), allow_nan=False)

        # Missing confidence on one valid case omits probability-based curve without fabricating values
        missing_conf_res = ev.evaluate_gate_decisions([batch[4], {"case_id": "C-NOCONF", "query": "Unknown", "evidence": [], "expected_decision": "ABSTAIN"}], strict=False)
        self.assertEqual(missing_conf_res.counts["evaluated"], 2)
        self.assertIsNone(missing_conf_res.extra["risk_coverage_curve"])

    def test_ablation_fingerprinting_distinguishes_known_different_and_opaque_configs(self):
        class OpaqueRiskClassifier:
            def __init__(self, tag: str):
                self.tag = tag

            def classify(self, query: str):
                return RuleBasedRiskClassifier().classify(query)

        def fn_a(score: float) -> NormalizedScore:
            return NormalizedScore(score, 0.8, "custom")

        def fn_b(score: float) -> NormalizedScore:
            return NormalizedScore(score, 0.3, "custom")

        ab = run_ablation_study(
            self.low_case,
            {
                "known_a": lambda: TriStateEvidenceGate(
                    config=self.cos_cfg,
                    risk_classifier=RuleBasedRiskClassifier(enforce_high_threshold=False),
                    metadata_validator=MetadataExtractor(config=MetadataConfig(reference_year=2026)),
                    conflict_detector=ClinicalConflictDetector(min_validity_for_conflict=0.35),
                ),
                "known_a_clone": lambda: TriStateEvidenceGate(
                    config=self.cos_cfg,
                    risk_classifier=RuleBasedRiskClassifier(enforce_high_threshold=False),
                    metadata_validator=MetadataExtractor(config=MetadataConfig(reference_year=2026)),
                    conflict_detector=ClinicalConflictDetector(min_validity_for_conflict=0.35),
                ),
                "diff_classifier_flag": lambda: TriStateEvidenceGate(
                    config=self.cos_cfg,
                    risk_classifier=RuleBasedRiskClassifier(enforce_high_threshold=True),
                    metadata_validator=MetadataExtractor(config=MetadataConfig(reference_year=2026)),
                ),
                "diff_meta_year": lambda: TriStateEvidenceGate(
                    config=self.cos_cfg,
                    metadata_validator=MetadataExtractor(config=MetadataConfig(reference_year=2020)),
                ),
                "diff_conflict_thresh": lambda: TriStateEvidenceGate(
                    config=self.cos_cfg,
                    conflict_detector=ClinicalConflictDetector(min_validity_for_conflict=0.75),
                ),
                "custom_fn_a": lambda: TriStateEvidenceGate(config=self.cos_cfg, custom_score_fn=fn_a),
                "custom_fn_b": lambda: TriStateEvidenceGate(config=self.cos_cfg, custom_score_fn=fn_b),
                "opaque_1": lambda: TriStateEvidenceGate(config=self.cos_cfg, risk_classifier=OpaqueRiskClassifier("A")),
                "opaque_2": lambda: TriStateEvidenceGate(config=self.cos_cfg, risk_classifier=OpaqueRiskClassifier("B")),
                "opaque_1_same_class": lambda: TriStateEvidenceGate(config=self.cos_cfg, risk_classifier=OpaqueRiskClassifier("A")),
            },
        )
        # Only genuinely identical known configs are grouped
        self.assertEqual(ab["identical_config_groups"], [["known_a", "known_a_clone"]])
        self.assertIn("custom_fn_a", ab["opaque_config_variants"])
        self.assertIn("custom_fn_b", ab["opaque_config_variants"])
        self.assertIn("opaque_1", ab["opaque_config_variants"])
        self.assertIn("opaque_2", ab["opaque_config_variants"])
        self.assertIn("opaque_1_same_class", ab["opaque_config_variants"])
        # Stability of known fingerprint across runs and zero memory address strings
        fp1 = ab["variants"]["known_a"]["config"]
        fp2 = ab["variants"]["known_a_clone"]["config"]
        self.assertEqual(fp1, fp2)
        serialized = json.dumps(ab, allow_nan=False)
        self.assertNotIn("0x", serialized)

    def test_aurc_range_and_monotonic_ordering_validation(self):
        # Valid curve with zero-coverage endpoint + positive points (0.25 -> 0.0, 0.75 -> 0.4) -> 0.5*0.4*0.5 = 0.1
        valid = [
            {"coverage": 0.0, "selective_risk": None, "selective_accuracy": None},
            {"coverage": 0.25, "selective_risk": 0.0},
            {"coverage": 0.75, "selective_risk": 0.4},
        ]
        self.assertEqual(compute_aurc(valid), 0.1)
        # Deterministic repeated computation
        self.assertEqual(compute_aurc(valid), compute_aurc(valid))

        self.assertIsNone(compute_aurc([]))
        self.assertIsNone(compute_aurc([{"coverage": 0.0, "selective_risk": None}, {"coverage": 0.5, "selective_risk": 0.2}]))

        # Duplicate coverage averages deterministically: at cov=0.5 avg(0.0, 0.2)=0.1; at cov=1.0 risk=0.3 -> 0.5*(0.1+0.3)*0.5 = 0.1
        dup_cov = [
            {"coverage": 0.5, "selective_risk": 0.0},
            {"coverage": 0.5, "selective_risk": 0.2},
            {"coverage": 1.0, "selective_risk": 0.3},
        ]
        self.assertAlmostEqual(compute_aurc(dup_cov), 0.1, places=6)

        invalid_curves = [
            [{"coverage": -0.1, "selective_risk": 0.1}, {"coverage": 0.5, "selective_risk": 0.2}],
            [{"coverage": 0.5, "selective_risk": 0.1}, {"coverage": 1.2, "selective_risk": 0.2}],
            [{"coverage": 0.5, "selective_risk": -0.05}, {"coverage": 0.8, "selective_risk": 0.2}],
            [{"coverage": 0.5, "selective_risk": 1.05}, {"coverage": 0.8, "selective_risk": 0.2}],
            [{"coverage": float("nan"), "selective_risk": 0.1}, {"coverage": 0.8, "selective_risk": 0.2}],
            [{"coverage": 0.5, "selective_risk": float("inf")}, {"coverage": 0.8, "selective_risk": 0.2}],
            [{"coverage": True, "selective_risk": 0.1}, {"coverage": 0.8, "selective_risk": 0.2}],
            [{"coverage": 0.5, "selective_risk": False}, {"coverage": 0.8, "selective_risk": 0.2}],
            [{"coverage": 0.8, "selective_risk": 0.2}, {"coverage": 0.4, "selective_risk": 0.1}],  # Decreasing
            [{"coverage": 0.0, "selective_risk": 0.0}, {"coverage": 0.5, "selective_risk": 0.1}],  # Zero cov non-null risk
            [{"coverage": 0.5, "selective_risk": None}, {"coverage": 0.8, "selective_risk": 0.1}],  # Pos cov null risk
        ]
        for bad_curve in invalid_curves:
            with self.assertRaises(ValueError):
                compute_aurc(bad_curve)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main(verbosity=2)
