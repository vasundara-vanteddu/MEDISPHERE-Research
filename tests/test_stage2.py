"""
Unit tests and Shadow-Mode Verification for Stage 2: Tri-State Evidence Gate.

Verifies:
1. Risk classification and validity weighting integration.
2. Correct outputs for ANSWER, CONFLICT, and ABSTAIN.
3. Discrimination between insufficient evidence and genuine disagreement.
4. Prevention of false contradictions across different populations (pediatric vs geriatric, animal vs human).
5. Prevention of false contradictions across different outcomes (biomarker vs mortality).
6. Preservation and comparison against the legacy evidence gate baseline.
"""

import os
import sys
import unittest

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evidence.risk_classifier import RiskLevel
from evidence.conflict_detector import (
    ClinicalConflictDetector,
    ClinicalPolarity,
    PopulationTier,
    OutcomeCategory,
)
from evidence.tri_state_gate import (
    evaluate_tri_state_gate,
    shadow_mode_comparison,
    GateDecision,
    TriStateEvidenceGate,
)


class TestStage2ConflictDetector(unittest.TestCase):
    """Test suite for clinical contradiction detection."""

    def setUp(self):
        self.detector = ClinicalConflictDetector()

    def test_genuine_clinical_conflict(self):
        """Two trials in adult patients measuring mortality with opposing findings."""
        doc1 = {
            "pmid": "20001",
            "title": "Empagliflozin Significantly Reduced Mortality in Adult Heart Failure: A Multicenter Randomized Trial",
            "abstract": "In this double-blind randomized trial of adults, empagliflozin significantly improved survival and reduced mortality.",
            "validity_weight": 0.90,
        }
        doc2 = {
            "pmid": "20002",
            "title": "Empagliflozin Failed to Reduce Mortality in Adult Heart Failure",
            "abstract": "In this randomized trial of adult patients, empagliflozin failed to improve survival and did not significantly reduce all-cause mortality.",
            "validity_weight": 0.85,
        }
        assessment = self.detector.detect_conflicts([doc1, doc2])
        self.assertTrue(assessment.has_conflict)
        self.assertEqual(len(assessment.conflicting_pairs), 1)
        self.assertIn("20001", assessment.conflicting_pairs[0])

    def test_no_conflict_on_different_populations(self):
        """Pediatric benefit vs elderly lack of effect is NOT a contradiction."""
        doc_pediatric = {
            "pmid": "30001",
            "title": "Drug X Significantly Improved Asthma Outcomes in Pediatric Patients",
            "abstract": "A randomized trial in children and pediatric adolescents demonstrated significant efficacy.",
            "validity_weight": 0.85,
        }
        doc_elderly = {
            "pmid": "30002",
            "title": "Drug X Failed to Improve Asthma in Elderly Geriatric Cohort",
            "abstract": "In elderly geriatric patients over 75 years, Drug X showed no effect and failed to improve outcomes.",
            "validity_weight": 0.85,
        }
        assessment = self.detector.detect_conflicts([doc_pediatric, doc_elderly])
        self.assertFalse(assessment.has_conflict, "Should NOT flag conflict for pediatric vs geriatric populations")
        self.assertTrue(assessment.is_population_divergence)

    def test_no_conflict_on_different_outcomes(self):
        """Biomarker reduction vs lack of mortality benefit is NOT a contradiction."""
        doc_biomarker = {
            "pmid": "40001",
            "title": "Drug Y Significantly Reduced Fasting Blood Glucose and HbA1c",
            "abstract": "In adult diabetics, Drug Y significantly improved glycemic control and reduced HbA1c levels.",
            "validity_weight": 0.80,
        }
        doc_mortality = {
            "pmid": "40002",
            "title": "Drug Y Did Not Significantly Reduce 5-Year All-Cause Mortality",
            "abstract": "Long-term follow-up showed Drug Y failed to improve overall survival and did not significantly reduce mortality.",
            "validity_weight": 0.80,
        }
        assessment = self.detector.detect_conflicts([doc_biomarker, doc_mortality])
        self.assertFalse(assessment.has_conflict, "Should NOT flag conflict for surrogate biomarker vs hard mortality")
        self.assertTrue(assessment.is_outcome_divergence)

    def test_no_conflict_on_preclinical_vs_human(self):
        """In vitro / mouse finding vs human trial is NOT a contradiction."""
        doc_animal = {
            "pmid": "50001",
            "title": "Compound Z In Vitro and in Murine Models Inhibited Tumor Proliferation",
            "abstract": "In mouse models and cell lines, Compound Z demonstrated efficacy and significantly improved tumor regression.",
            "validity_weight": 0.35,
        }
        doc_human = {
            "pmid": "50002",
            "title": "Compound Z Failed to Demonstrate Efficacy in Phase 3 Human Trial",
            "abstract": "In adult oncology patients, Compound Z was ineffective and failed to improve response rate.",
            "validity_weight": 0.90,
        }
        assessment = self.detector.detect_conflicts([doc_animal, doc_human])
        self.assertFalse(assessment.has_conflict, "Preclinical vs human trial should NOT be flagged as conflict")


class TestStage2TriStateGate(unittest.TestCase):
    """Test suite for the integrated Tri-State Evidence Gate."""

    def setUp(self):
        self.gate = TriStateEvidenceGate()

    def test_concordant_evidence_yields_answer(self):
        """Two high-quality concordant papers yield ANSWER."""
        query = "What are the benefits of SGLT2 inhibitors in heart failure?"
        candidates = [
            {
                "pmid": "60001",
                "title": "SGLT2 Inhibitors Reduce Mortality in Heart Failure: A Meta-Analysis",
                "abstract": "Pooled analysis of randomized trials demonstrates significantly improved survival and reduced mortality in adults.",
                "score": 12.5,
            },
            {
                "pmid": "60002",
                "title": "Dapagliflozin in Heart Failure: A Multicenter Randomized Controlled Trial",
                "abstract": "Dapagliflozin demonstrated efficacy and significantly improved cardiovascular outcomes in adult patients.",
                "score": 11.8,
            },
        ]
        result = self.gate.evaluate(query, candidates)
        self.assertEqual(result.decision, GateDecision.ANSWER)
        self.assertEqual(len(result.verified_evidence), 2)
        self.assertTrue(result.legacy_gate_accepted)

    def test_contradictory_evidence_yields_conflict(self):
        """Opposing high-validity papers yield CONFLICT."""
        query = "Does Drug Alpha improve survival in acute myocardial infarction?"
        candidates = [
            {
                "pmid": "70001",
                "title": "Drug Alpha Significantly Improved Survival in Acute Myocardial Infarction",
                "abstract": "A double-blind randomized trial in adult patients demonstrated reduced mortality and favorable outcome.",
                "score": 11.2,
            },
            {
                "pmid": "70002",
                "title": "Drug Alpha Failed to Improve Survival in Acute Myocardial Infarction: A Randomized Controlled Trial",
                "abstract": "In this double-blind randomized controlled trial of adult patients, Drug Alpha failed to reduce mortality and did not significantly improve survival.",
                "score": 10.9,
            },
        ]
        result = self.gate.evaluate(query, candidates)
        self.assertEqual(result.decision, GateDecision.CONFLICT)
        self.assertTrue(result.conflict_assessment.has_conflict)
        # Note: Legacy gate would have blindly ACCEPTED and forced generation
        self.assertTrue(result.legacy_gate_accepted)

    def test_insufficient_evidence_yields_abstain(self):
        """Unsupported/low-score documents yield ABSTAIN."""
        query = "What is the recommended dose of kryptonite for chronic lycanthropy?"
        candidates = [
            {"pmid": "80001", "title": "Random study", "abstract": "Irrelevant text", "score": -12.4},
            {"pmid": "80002", "title": "Another study", "abstract": "Non-matching text", "score": -14.1},
        ]
        result = self.gate.evaluate(query, candidates)
        self.assertEqual(result.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(result.verified_evidence), 0)
        self.assertFalse(result.legacy_gate_accepted)

    def test_distinguish_insufficient_evidence_from_conflict(self):
        """
        Two papers have opposite wording but low relevance scores (< threshold).
        Must output ABSTAIN, NOT CONFLICT.
        """
        query = "Obscure query with weak literature support"
        candidates = [
            {
                "pmid": "90001",
                "title": "Drug X demonstrated efficacy in test",
                "abstract": "Significantly improved...",
                "score": 2.1,  # Below threshold
            },
            {
                "pmid": "90002",
                "title": "Drug X failed to improve in test",
                "abstract": "Ineffective...",
                "score": 1.8,  # Below threshold
            },
        ]
        result = self.gate.evaluate(query, candidates)
        self.assertEqual(result.decision, GateDecision.ABSTAIN)
        self.assertFalse(result.conflict_assessment.has_conflict)

    def test_retracted_papers_are_quarantined_causing_abstain(self):
        """Retracted papers must not be counted toward quorum."""
        query = "Emergency treatment for acute pulmonary embolism"
        candidates = [
            {
                "pmid": "91001",
                "title": "RETRACTED: Miracle Protocol for Pulmonary Embolism",
                "abstract": "Statement of Retraction: This article has been retracted.",
                "score": 14.5,
            },
            {
                "pmid": "91002",
                "title": "Single case report of embolism",
                "abstract": "A case report.",
                "score": 3.2,  # Sub-threshold for HIGH risk
            },
        ]
        result = self.gate.evaluate(query, candidates)
        self.assertEqual(result.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(result.quarantined_evidence), 2)

    def test_low_risk_sensitivity(self):
        """Low risk queries accept single high-quality review/guideline."""
        query = "What is the cellular definition of atherosclerosis?"
        candidates = [
            {
                "pmid": "92001",
                "title": "Pathophysiology and Cellular Definition of Atherosclerosis: A Comprehensive Review",
                "abstract": "In this review, we synthesize the cellular mechanisms of plaque formation.",
                "score": 8.5,
            }
        ]
        result = self.gate.evaluate(query, candidates)
        self.assertEqual(result.risk_level, RiskLevel.LOW)
        self.assertEqual(result.decision, GateDecision.ANSWER)
        # Note: Legacy gate required min 2 documents, so it would have abstained!
        self.assertFalse(result.legacy_gate_accepted)
    def test_metadata_validity_is_passed_to_conflict_detector(self):
        """Conflict detector must receive actual metadata validity."""
        captured_docs = []

        class CapturingConflictDetector:
            def detect_conflicts(self, docs):
                captured_docs.extend(docs)
                from evidence.conflict_detector import ConflictAssessment
                return ConflictAssessment(has_conflict=False)

        gate = TriStateEvidenceGate(
            conflict_detector=CapturingConflictDetector()
        )

        candidates = [
            {
                "pmid": "99001",
                "title": "Comprehensive Meta-Analysis of Cardiovascular Outcomes",
                "abstract": "A systematic review and meta-analysis of clinical trials.",
                "score": 12.0,
            },
            {
                "pmid": "99002",
                "title": "Randomized Controlled Trial of Cardiovascular Treatment",
                "abstract": "A randomized controlled trial in adult patients.",
                "score": 11.0,
            },
        ]

        result = gate.evaluate(
            "What is the cellular mechanism of cardiovascular disease?",
            candidates,
        )

        self.assertEqual(result.decision, GateDecision.ANSWER)
        self.assertEqual(len(captured_docs), 2)

        for doc in captured_docs:
            expected = doc["metadata"]["validity_weight"]
            self.assertIn("validity_weight", doc)
            self.assertAlmostEqual(doc["validity_weight"], expected)


class TestShadowModeDiagnostic(unittest.TestCase):
    """Test suite for shadow-mode side-by-side diagnostic execution."""

    def test_shadow_mode_runs_cleanly(self):
        query = "Is metformin effective in polycystic ovary syndrome?"
        candidates = [
            {
                "pmid": "93001",
                "title": "Metformin in PCOS: A Systematic Review and Meta-Analysis",
                "abstract": "Demonstrated efficacy in reducing insulin resistance in women.",
                "score": 11.5,
            },
            {
                "pmid": "93002",
                "title": "Metformin versus Placebo in Adult PCOS: A Randomized Controlled Trial",
                "abstract": "Significantly improved metabolic parameters and ovulation.",
                "score": 10.8,
            },
        ]
        diagnostic = shadow_mode_comparison(query, candidates)
        self.assertIn("legacy_decision", diagnostic)
        self.assertIn("new_decision", diagnostic)
        self.assertIn("divergence_type", diagnostic)
        self.assertEqual(diagnostic["legacy_decision"], "ACCEPT")
        self.assertEqual(diagnostic["new_decision"], "ANSWER")
        self.assertTrue(diagnostic["agrees"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
