"""
Phase 7 regression and adversarial tests: Conflict Comparability and Reason-Code Honesty.

Covers all 15 Phase 7 properties across ClinicalConflictDetector, TriStateEvidenceGate,
Claim Intelligence compare_claims, Phase 6 unified eligibility integration, and strict JSON.
"""

import json
import unittest

from medisphere_evidence import (
    CalibrationProvenance,
    ClinicalConflictDetector,
    EligibilityStatus,
    EvidenceItem,
    GateConfig,
    GateDecision,
    MetadataConfig,
    MetadataExtractor,
    ReasonCode,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    TriStateEvidenceGate,
)
from medisphere_evidence.experimental import analyze_claim_evidence, compare_claims


def _calibrated_cosine_contract(contract_id: str = "phase7-cos") -> ScoreContract:
    return ScoreContract(
        contract_id=contract_id,
        scale_name=ScoreScale.COSINE_SIMILARITY.value,
        normalization_method="cosine_clamped_[0,1]",
        domain_min=-1.0,
        domain_max=1.0,
        is_bounded=True,
        is_calibrated=True,
        calibration_provenance=CalibrationProvenance(
            method="isotonic_regression",
            calibration_dataset="synthetic-phase7-split",
        ),
        allows_high_risk=True,
    )


class TestPhase7ConflictComparability(unittest.TestCase):
    HIGH_QUERY = "Does Drug X reduce mortality in heart failure?"
    MED_QUERY = "What are the clinical effects of Drug X in heart failure?"
    LOW_QUERY = "What is the cellular mechanism of Drug X?"

    def _cosine_gate(self, *, conflict_detector=None, min_validity_for_conflict=None) -> TriStateEvidenceGate:
        return TriStateEvidenceGate(
            metadata_validator=MetadataExtractor(config=MetadataConfig(reference_year=2026)),
            conflict_detector=conflict_detector,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=_calibrated_cosine_contract(),
                min_validity_for_conflict=min_validity_for_conflict,
            ),
        )

    def test_01_p0_c_verified_papers_not_silently_skipped_by_conflict_detector(self):
        gate = TriStateEvidenceGate()
        docs = [
            EvidenceItem(
                source_id="CG-1",
                title="Drug X Trial 1",
                text="Drug X significantly improved survival in adult patients.",
                score=12.0,
                metadata={"year": 1995, "study_type": "cohort"},
            ),
            EvidenceItem(
                source_id="CG-2",
                title="Drug X Trial 2",
                text="Drug X failed to improve survival in adult patients.",
                score=12.0,
                metadata={"year": 1995, "study_type": "cohort"},
            ),
            EvidenceItem(
                source_id="CG-3",
                title="Drug X Trial 3",
                text="Drug X significantly improved survival in adult patients.",
                score=12.0,
                metadata={"year": 1995, "study_type": "cohort"},
            ),
        ]
        res = gate.evaluate(self.HIGH_QUERY, docs)
        self.assertEqual(res.decision, GateDecision.CONFLICT)
        self.assertIn(ReasonCode.CLINICAL_CONFLICT_DETECTED, res.reason_codes)
        self.assertEqual(res.conflict_assessment.comparison_outcome, "CONFLICTING")
        json.dumps(res.to_dict(), allow_nan=False)

    def test_02_single_document_cannot_establish_concordance(self):
        gate = self._cosine_gate()
        res = gate.evaluate(
            self.LOW_QUERY,
            [
                EvidenceItem(
                    source_id="ONE-1",
                    title="Drug X Survival Review",
                    text="Drug X significantly improved survival in adult patients.",
                    score=0.92,
                    metadata={"year": 2025, "study_type": "review"},
                )
            ],
        )
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertNotIn(ReasonCode.CONFLICT_CONCORDANT_EVIDENCE, res.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_CONFLICT_CONTEXT, res.reason_codes)
        self.assertEqual(res.conflict_assessment.comparison_outcome, "INSUFFICIENT_CONTEXT")
        json.dumps(res.to_dict(), allow_nan=False)

    def test_03_missing_pico_or_unclear_findings_cannot_establish_concordance(self):
        gate = self._cosine_gate()
        docs = [
            EvidenceItem(
                source_id="MP-1",
                title="Descriptive Cohort 1",
                text="Prospective cohort study of adults published recently.",
                score=0.92,
                metadata={"year": 2025, "study_type": "cohort"},
            ),
            EvidenceItem(
                source_id="MP-2",
                title="Descriptive Cohort 2",
                text="Retrospective cohort study of adults examining baseline factors.",
                score=0.91,
                metadata={"year": 2025, "study_type": "cohort"},
            ),
        ]
        res = gate.evaluate(self.MED_QUERY, docs)
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertNotIn(ReasonCode.CONFLICT_CONCORDANT_EVIDENCE, res.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_CONFLICT_CONTEXT, res.reason_codes)
        self.assertEqual(res.conflict_assessment.comparison_outcome, "INSUFFICIENT_CONTEXT")

        # Claim comparator also rejects missing / whitespace PICO fields as INSUFFICIENT_CONTEXT
        comp = compare_claims(
            {
                "intervention": "   ",
                "comparator": "placebo",
                "population": "adults with heart failure",
                "outcome": "mortality",
                "effect_direction": "BENEFICIAL",
            },
            {
                "intervention": "Drug X",
                "comparator": "placebo",
                "population": "adults with heart failure",
                "outcome": "mortality",
                "effect_direction": "HARMFUL",
            },
        )
        self.assertEqual(comp["decision"], "INSUFFICIENT_CONTEXT")
        self.assertEqual(comp["category"], "INSUFFICIENT_CONTEXT")

    def test_04_empty_or_whitespace_intervention_titles_cannot_declare_contradiction_or_divergence(self):
        detector = ClinicalConflictDetector()
        docs = [
            {
                "source_id": "ET-1",
                "title": "A randomized controlled trial in adult patients",
                "abstract": "Aspirin significantly improved survival in adult patients.",
                "score": 0.95,
                "year": 2025,
                "study_type": "rct",
                "validity_weight": 0.90,
                "metadata": {"intervention": "   "},
            },
            {
                "source_id": "ET-2",
                "title": "A multicenter clinical trial in adult patients",
                "abstract": "Ibuprofen failed to improve survival in adult patients.",
                "score": 0.94,
                "year": 2025,
                "study_type": "rct",
                "validity_weight": 0.90,
                "metadata": {"intervention": ""},
            },
        ]
        assessment = detector.detect_conflicts(docs)
        self.assertFalse(assessment.has_conflict)
        self.assertFalse(assessment.is_intervention_divergence)
        self.assertEqual(assessment.comparison_outcome, "INSUFFICIENT_CONTEXT")

        res = self._cosine_gate().evaluate(self.MED_QUERY, docs)
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertNotIn(ReasonCode.CLINICAL_CONFLICT_DETECTED, res.reason_codes)
        self.assertNotIn(ReasonCode.INTERVENTION_DIVERGENCE, res.reason_codes)
        self.assertNotIn(ReasonCode.CONFLICT_CONCORDANT_EVIDENCE, res.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_CONFLICT_CONTEXT, res.reason_codes)

    def test_05_explicitly_different_interventions_are_incomparable_not_contradictory(self):
        res = self._cosine_gate().evaluate(
            self.MED_QUERY,
            [
                EvidenceItem(
                    source_id="INT-1",
                    title="Aspirin Mortality Trial",
                    text="In adult patients, aspirin significantly improved survival.",
                    score=0.92,
                    metadata={"year": 2025, "study_type": "rct", "intervention": "Aspirin"},
                ),
                EvidenceItem(
                    source_id="INT-2",
                    title="Warfarin Mortality Trial",
                    text="In adult patients, warfarin failed to reduce mortality.",
                    score=0.91,
                    metadata={"year": 2025, "study_type": "rct", "intervention": "Warfarin"},
                ),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertFalse(res.conflict_assessment.has_conflict)
        self.assertEqual(res.conflict_assessment.comparison_outcome, "INCOMPARABLE")
        self.assertIn(ReasonCode.INTERVENTION_DIVERGENCE, res.reason_codes)
        self.assertIn(ReasonCode.INCOMPARABLE_EVIDENCE, res.reason_codes)
        self.assertNotIn(ReasonCode.CONFLICT_CONCORDANT_EVIDENCE, res.reason_codes)

    def test_06_07_different_populations_and_divergence_remain_distinct_from_conflict(self):
        res = self._cosine_gate().evaluate(
            self.MED_QUERY,
            [
                EvidenceItem(
                    source_id="POP-1",
                    title="Drug X Pediatric Asthma Trial",
                    text="In pediatric children, Drug X significantly improved survival.",
                    score=0.93,
                    metadata={"year": 2025, "study_type": "rct"},
                ),
                EvidenceItem(
                    source_id="POP-2",
                    title="Drug X Geriatric Asthma Trial",
                    text="In elderly geriatric patients, Drug X failed to improve survival.",
                    score=0.92,
                    metadata={"year": 2025, "study_type": "rct"},
                ),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertFalse(res.conflict_assessment.has_conflict)
        self.assertTrue(res.conflict_assessment.is_population_divergence)
        self.assertEqual(res.conflict_assessment.comparison_outcome, "INCOMPARABLE")
        self.assertIn(ReasonCode.POPULATION_DIVERGENCE, res.reason_codes)
        self.assertIn(ReasonCode.INCOMPARABLE_EVIDENCE, res.reason_codes)
        self.assertNotIn(ReasonCode.CLINICAL_CONFLICT_DETECTED, res.reason_codes)
        self.assertNotIn(ReasonCode.CONFLICT_CONCORDANT_EVIDENCE, res.reason_codes)

    def test_08_09_comparable_opposing_vs_compatible_findings(self):
        opposing = [
            EvidenceItem(
                source_id="OPP-1",
                title="Drug Alpha Reduced Mortality in Adult AMI",
                text="Double-blind randomized controlled trial in adults showed Drug Alpha significantly improved survival.",
                score=0.95,
                metadata={"year": 2025, "study_type": "rct"},
            ),
            EvidenceItem(
                source_id="OPP-2",
                title="Drug Alpha Failed to Reduce Mortality in Adult AMI",
                text="Double-blind randomized controlled trial in adults showed Drug Alpha failed to reduce mortality.",
                score=0.94,
                metadata={"year": 2025, "study_type": "rct"},
            ),
        ]
        res_conf = self._cosine_gate().evaluate(self.HIGH_QUERY, opposing)
        self.assertEqual(res_conf.decision, GateDecision.CONFLICT)
        self.assertEqual(res_conf.conflict_assessment.comparison_outcome, "CONFLICTING")
        self.assertIn(ReasonCode.CLINICAL_CONFLICT_DETECTED, res_conf.reason_codes)
        self.assertNotIn(ReasonCode.CONFLICT_CONCORDANT_EVIDENCE, res_conf.reason_codes)

        compatible = [
            EvidenceItem(
                source_id="CON-1",
                title="Drug Alpha Survival Trial 1",
                text="Randomized controlled trial in adults showed Drug Alpha significantly improved survival.",
                score=0.95,
                metadata={"year": 2025, "study_type": "rct"},
            ),
            EvidenceItem(
                source_id="CON-2",
                title="Drug Alpha Survival Trial 2",
                text="Randomized controlled trial in adults showed Drug Alpha reduced mortality.",
                score=0.94,
                metadata={"year": 2025, "study_type": "rct"},
            ),
        ]
        res_ok = self._cosine_gate().evaluate(self.HIGH_QUERY, compatible)
        self.assertEqual(res_ok.decision, GateDecision.ANSWER)
        self.assertEqual(res_ok.conflict_assessment.comparison_outcome, "CONSISTENT")
        self.assertGreaterEqual(res_ok.conflict_assessment.consistent_pair_count, 1)
        self.assertIn(ReasonCode.CONFLICT_CONCORDANT_EVIDENCE, res_ok.reason_codes)

    def test_10_missing_outcomes_produce_insufficient_context(self):
        detector = ClinicalConflictDetector()
        docs = [
            {
                "source_id": "MO-1",
                "title": "Drug X Trial 1",
                "abstract": "Drug X demonstrated efficacy in adult patients.",
                "validity_weight": 0.90,
                "metadata": {"outcome": ""},
            },
            {
                "source_id": "MO-2",
                "title": "Drug X Trial 2",
                "abstract": "Drug X failed to improve clinical measures in adult patients.",
                "validity_weight": 0.90,
                "metadata": {"outcome": None},
            },
        ]
        assessment = detector.detect_conflicts(docs)
        self.assertFalse(assessment.has_conflict)
        self.assertEqual(assessment.comparison_outcome, "INSUFFICIENT_CONTEXT")

        comp = compare_claims(
            {
                "intervention": "Drug X",
                "comparator": "placebo",
                "population": "adults",
                "outcome": " ",
                "effect_direction": "BENEFICIAL",
            },
            {
                "intervention": "Drug X",
                "comparator": "placebo",
                "population": "adults",
                "outcome": "mortality",
                "effect_direction": "HARMFUL",
            },
        )
        self.assertEqual(comp["decision"], "INSUFFICIENT_CONTEXT")

    def test_11_12_13_phase6_eligibility_conflict_and_quorum_accounting_preserved(self):
        captured = []

        class SpyDetector:
            def __init__(self):
                self._inner = ClinicalConflictDetector()

            def detect_conflicts(self, docs):
                captured.append([d["source_id"] for d in docs])
                return self._inner.detect_conflicts(docs)

        # 11 & 13: Excluded valid EHR opposes human RCT -> both enter conflict detection,
        # while human quorum has 1 item and EHR is VALID_BUT_INELIGIBLE.
        spy_mixed = SpyDetector()
        res_mixed = self._cosine_gate(conflict_detector=spy_mixed).evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="H-RCT",
                    title="Drug X Survival Trial",
                    text="Randomized controlled trial in adults showed Drug X significantly improved survival.",
                    score=0.95,
                    metadata={"year": 2025, "study_type": "rct"},
                ),
                EvidenceItem(
                    source_id="EHR-INELIG",
                    title="Drug X Observational EHR Study",
                    text="Retrospective EHR cohort study of hospital records from 5000 diabetic patients showed Drug X failed to reduce mortality.",
                    score=0.94,
                    metadata={"year": 2025},
                ),
                EvidenceItem(
                    source_id="INV-BAD",
                    title="Drug X Bad Score",
                    text="Randomized controlled trial in adults showed Drug X failed to improve survival.",
                    score=float("nan"),
                    metadata={"year": 2025, "study_type": "rct"},
                ),
                EvidenceItem(
                    source_id="RET-BAD",
                    title="RETRACTED: Drug X",
                    text="This article has been retracted.",
                    score=0.99,
                    metadata={"year": 2025, "study_type": "rct", "is_retracted": True},
                ),
            ],
        )
        self.assertEqual(captured, [["H-RCT", "EHR-INELIG"]])
        self.assertEqual(res_mixed.decision, GateDecision.CONFLICT)
        self.assertEqual([d["source_id"] for d in res_mixed.quorum_evidence], ["H-RCT"])
        self.assertEqual([d["source_id"] for d in res_mixed.ineligible_evidence], ["EHR-INELIG"])
        statuses = {r["source_id"]: r["status"] for r in res_mixed.eligibility_records}
        self.assertEqual(statuses["INV-BAD"], EligibilityStatus.INVALID.value)
        self.assertEqual(statuses["RET-BAD"], EligibilityStatus.QUARANTINED.value)
        self.assertEqual(statuses["EHR-INELIG"], EligibilityStatus.VALID_BUT_INELIGIBLE.value)
        self.assertEqual(statuses["H-RCT"], EligibilityStatus.QUORUM_ELIGIBLE.value)

        cstep = next(s for s in res_mixed.trace if s.stage == "conflict_detection")
        self.assertEqual(cstep.details["valid_source_ids"], ["H-RCT", "EHR-INELIG"])
        self.assertEqual(cstep.details["quorum_source_ids"], ["H-RCT"])

    def test_14_15_strict_json_and_claim_intelligence_compatibility(self):
        docs = [
            {
                "pmid": "CI-1",
                "title": "Drug A Heart Failure RCT",
                "abstract": "Drug A improved mortality vs placebo.",
            },
            {
                "pmid": "CI-2",
                "title": "Drug A Heart Failure Follow-Up",
                "abstract": "Drug A worsened mortality vs placebo.",
            },
        ]
        extracted = {
            "CI-1": {
                "status": "success",
                "pmid": "CI-1",
                "claims": [{
                    "intervention": "Drug A",
                    "comparator": "placebo",
                    "population": "adults with heart failure",
                    "outcome": "mortality",
                    "effect_direction": "BENEFICIAL",
                    "effect_measure": "HR 0.78",
                }],
                "error": None,
            },
            "CI-2": {
                "status": "success",
                "pmid": "CI-2",
                "claims": [{
                    "intervention": "Drug A",
                    "comparator": "placebo",
                    "population": "adults with heart failure",
                    "outcome": "mortality",
                    "effect_direction": "HARMFUL",
                    "effect_measure": "HR 1.30",
                }],
                "error": None,
            },
        }
        summary = analyze_claim_evidence(
            docs,
            extract_fn=lambda title, abstract, pmid, **kw: extracted[str(pmid)],
        )
        self.assertEqual(summary["claims_extracted"], 2)
        self.assertEqual(summary["comparisons"][0]["comparison"]["decision"], "POTENTIAL_CONTRADICTION")
        json.dumps(summary, allow_nan=False)

        # Gate outputs also serialize strictly with allow_nan=False across all conflict outcomes
        res = self._cosine_gate().evaluate(self.MED_QUERY, [
            EvidenceItem(source_id="J1", title="Drug X Trial 1", text="Drug X significantly improved survival in adults.", score=0.95, metadata={"year": 2025, "study_type": "rct"}),
            EvidenceItem(source_id="J2", title="Drug X Trial 2", text="Drug X reduced mortality in adults.", score=0.94, metadata={"year": 2025, "study_type": "rct"}),
        ])
        json.dumps(res.to_dict(), allow_nan=False)
        json.dumps(res.conflict_assessment.to_dict(), allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
