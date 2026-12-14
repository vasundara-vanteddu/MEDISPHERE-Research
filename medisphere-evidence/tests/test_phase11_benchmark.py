"""
Tests for Phase 11 Expanded Synthetic Benchmark, Robustness Slices, and Ablations.
"""

import json
import unittest

from medisphere_evidence.evaluation import (
    BENCHMARK_CATEGORIES,
    BENCHMARK_SEED,
    BENCHMARK_VERSION,
    check_eligibility_invariants,
    compute_dataset_fingerprint,
    get_synthetic_benchmark_cases,
    run_expanded_benchmark,
    run_phase11_ablation_suite,
    validate_benchmark_cases,
)


class TestPhase11SyntheticBenchmark(unittest.TestCase):
    def test_benchmark_completeness_schema_and_all_14_categories_covered(self) -> None:
        cases = get_synthetic_benchmark_cases()
        summary = validate_benchmark_cases(cases)
        self.assertEqual(len(BENCHMARK_CATEGORIES), 14)
        self.assertEqual(summary["missing_categories"], [])
        self.assertEqual(summary["total_cases"], 41)
        self.assertEqual(summary["scored_cases"], 40)
        self.assertEqual(summary["ambiguous_cases"], 1)

    def test_deterministic_repeated_runs_and_fingerprints(self) -> None:
        r1 = run_expanded_benchmark(seed=BENCHMARK_SEED, include_ablations=True)
        r2 = run_expanded_benchmark(seed=BENCHMARK_SEED, include_ablations=True)
        self.assertEqual(r1["benchmark_metadata"]["benchmark_version"], BENCHMARK_VERSION)
        self.assertEqual(r1["benchmark_metadata"]["dataset_sha256"], r2["benchmark_metadata"]["dataset_sha256"])
        self.assertEqual(
            r1["benchmark_metadata"]["preset_config_fingerprints_sha256"],
            r2["benchmark_metadata"]["preset_config_fingerprints_sha256"],
        )
        self.assertEqual(r1["aggregate_metrics"], r2["aggregate_metrics"])
        self.assertEqual(r1["per_scenario_outcomes"], r2["per_scenario_outcomes"])
        self.assertEqual(r1["ablation_study"], r2["ablation_study"])
        json.dumps(r1, allow_nan=False)

    def test_aggregate_invariants_conflict_separation_and_category_grouping(self) -> None:
        report = run_expanded_benchmark(include_ablations=False)
        agg = report["aggregate_metrics"]
        dm = agg["decision_metrics"]

        self.assertEqual(dm["total"], 40)
        self.assertEqual(dm["accuracy"], 1.0)
        self.assertEqual(dm["false_acceptance_rate"], 0.0)
        self.assertEqual(agg["eligibility_invariant_rate"], 1.0)
        self.assertEqual(agg["risk_rationale_consistency_rate"], 1.0)
        self.assertEqual(agg["reason_code_suite_pass_rate"], 1.0)

        cm = agg["conflict_metrics"]
        self.assertEqual(cm["conflict_precision"], 1.0)
        self.assertEqual(cm["conflict_recall"], 1.0)
        self.assertEqual(cm["incomparable_as_conflict_count"], 0)
        self.assertEqual(cm["incomparable_as_conflict_rate"], 0.0)
        self.assertEqual(cm["conflict_as_incomparable_count"], 0)
        self.assertEqual(cm["conflict_as_incomparable_rate"], 0.0)

        per_cat = report["per_category_breakdown"]
        self.assertEqual(set(per_cat.keys()), set(BENCHMARK_CATEGORIES.keys()))
        # Ambiguous duplicate category keeps ambiguous_scenarios separate from scored denominator
        dup_cat = per_cat["duplicate_insufficient_low_validity"]
        self.assertEqual(dup_cat["total_scenarios"], 3)
        self.assertEqual(dup_cat["scored_scenarios"], 2)
        self.assertEqual(dup_cat["ambiguous_scenarios"], 1)

        # Calibrated subset ECE is explicitly scoped to calibrated contract subset only
        cal_ece = agg["calibration_metrics"]
        self.assertEqual(cal_ece["status"], "computed_calibrated_subset_only")
        self.assertGreater(cal_ece["n_cases"], 0)

    def test_zero_denominator_safety_on_single_class_slice(self) -> None:
        # Take only uncalibrated ANSWER-expected cases; false_acceptance_rate and calibrated ECE are None
        answer_only = [
            c
            for c in get_synthetic_benchmark_cases()
            if c["expected_decision"] == "ANSWER" and "calibrated_contract" not in c.get("scenario_tags", [])
        ][:2]
        report = run_expanded_benchmark(cases=answer_only, include_ablations=False)
        dm = report["aggregate_metrics"]["decision_metrics"]
        self.assertIsNone(dm["false_acceptance_rate"])
        self.assertIsNone(report["aggregate_metrics"]["conflict_metrics"]["conflict_recall"])
        self.assertEqual(report["aggregate_metrics"]["calibration_metrics"]["status"], "omitted_no_calibrated_subset")
        self.assertIsNone(report["aggregate_metrics"]["calibration_metrics"]["ece"])

    def test_controlled_ablations_show_factor_isolation_and_distinct_fingerprints(self) -> None:
        cases = get_synthetic_benchmark_cases()
        ablation = run_phase11_ablation_suite(cases)
        variants = ablation["variants"]

        prod = variants["production_default"]
        app_off = variants["ablation_applicability_disabled"]
        eoc_off = variants["ablation_eoc_quarantine_disabled"]
        q_only = variants["ablation_conflict_over_quorum_only"]
        uncal_allow = variants["ablation_allow_uncalibrated_high_risk"]

        # Distinct configuration changes yield distinct config fingerprints
        self.assertNotEqual(prod["config_fingerprint_sha256"], app_off["config_fingerprint_sha256"])
        self.assertNotEqual(prod["config_fingerprint_sha256"], eoc_off["config_fingerprint_sha256"])
        self.assertNotEqual(prod["config_fingerprint_sha256"], uncal_allow["config_fingerprint_sha256"])

        # Disabling applicability increases false acceptance / collapses applicability exclusion recall
        self.assertEqual(app_off["applicability_exclusion_metrics"]["recall"], 0.0)
        self.assertGreater(app_off["false_acceptance_rate"], prod["false_acceptance_rate"])

        # Disabling EoC quarantine in GateConfig still triggers defense-in-depth validity floor in MetadataExtractor
        self.assertIsNotNone(eoc_off["quarantine_metrics"]["recall"])
        self.assertEqual(eoc_off["config_summary"]["quarantine_expression_of_concern"], False)

        # Screening conflict over quorum-only misses conflict in SB41 (secondary opposing RCTs)
        self.assertLess(q_only["conflict_recall"], prod["conflict_recall"])

        # Allowing uncalibrated HIGH-risk causes SB15 to falsely accept
        self.assertGreater(uncal_allow["false_acceptance_rate"], prod["false_acceptance_rate"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
