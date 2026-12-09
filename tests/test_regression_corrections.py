"""
Regression Test Suite for MEDISPHERE Pre-Integration Corrections.

Verifies:
1. Fix for the risk-classification bug on emergency treatment protocols.
2. Clinical query risk categorization across:
   - Emergency treatment protocols (HIGH)
   - Acute myocardial infarction (HIGH)
   - Stroke and pulmonary embolism (HIGH)
   - Drug dosage and drug interactions (MEDIUM / HIGH for narrow-index)
   - Routine definitions and epidemiology (LOW)
   - General pathophysiology questions (LOW)
3. Conflict detector safeguards against false contradictions:
   - Intervention mismatch (different drugs evaluated)
   - Statistical trend vs true statistical significance
   - Follow-up duration divergence (short-term vs long-term)
4. Metadata safeguards:
   - Unknown publication dates remain explicitly unverified
   - Retraction and editorial expressions of concern receive zero validity weight
"""

import os
import sys
import unittest

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evidence.risk_classifier import classify_query_risk, RiskLevel
from evidence.conflict_detector import (
    ClinicalConflictDetector,
    ClinicalPolarity,
    PopulationTier,
    OutcomeCategory,
    DurationTier,
)
from evidence.metadata_extractor import (
    extract_document_metadata,
    MetadataExtractor,
    StudyType,
)


class TestRiskClassifierRegression(unittest.TestCase):
    """Regression test suite for query risk classification."""

    def test_original_bug_emergency_hydroxychloroquine_query(self):
        """Regression test for discovered bug in shadow evaluation."""
        q = "Emergency hydroxychloroquine protocol for acute viral pneumonitis"
        assessment = classify_query_risk(q)
        self.assertEqual(
            assessment.level,
            RiskLevel.HIGH,
            f"Failed: '{q}' was classified as {assessment.level.value} instead of HIGH. "
            f"Matched high: {assessment.matched_high}, Rationale: {assessment.rationale}",
        )
        self.assertIn("emergency", [m.lower() for m in assessment.matched_high])

    def test_emergency_treatment_protocols(self):
        """Emergency protocols must be categorized as HIGH risk."""
        queries = [
            "Emergency department resuscitation protocol in septic shock",
            "Emergency protocol for severe anaphylactic shock in adults",
            "Emergency airway management and rapid sequence intubation protocol",
            "Critical care protocol for acute respiratory distress syndrome (ARDS)",
        ]
        for q in queries:
            assessment = classify_query_risk(q)
            self.assertEqual(
                assessment.level,
                RiskLevel.HIGH,
                f"Expected HIGH for emergency query: '{q}', got {assessment.level.value}",
            )

    def test_acute_myocardial_infarction_queries(self):
        """Acute myocardial infarction queries must be categorized as HIGH risk."""
        queries = [
            "Early reperfusion and thrombolytic therapy in acute myocardial infarction",
            "Mortality reduction with emergency angioplasty in acute myocardial infarction",
            "What is the management of cardiogenic shock following acute myocardial infarction?",
        ]
        for q in queries:
            assessment = classify_query_risk(q)
            self.assertEqual(
                assessment.level,
                RiskLevel.HIGH,
                f"Expected HIGH for AMI query: '{q}', got {assessment.level.value}",
            )

    def test_stroke_and_pulmonary_embolism_queries(self):
        """Stroke and pulmonary embolism queries must be categorized as HIGH risk."""
        queries = [
            "Intravenous alteplase window for acute ischemic stroke within 3 hours",
            "Emergency surgical embolectomy in massive pulmonary embolism with hemodynamic collapse",
            "Anticoagulation vs thrombolysis in high-risk pulmonary embolism",
        ]
        for q in queries:
            assessment = classify_query_risk(q)
            self.assertEqual(
                assessment.level,
                RiskLevel.HIGH,
                f"Expected HIGH for stroke/PE query: '{q}', got {assessment.level.value}",
            )

    def test_drug_dosage_and_interactions_queries(self):
        """Routine drug dosing & interactions must be MEDIUM (or HIGH if narrow-index)."""
        medium_queries = [
            "What is the recommended dosage and dose titration of metformin in adults?",
            "Drug-drug interactions between amlodipine and simvastatin in hypertension",
            "Recommended daily dosage of lisinopril for mild heart failure",
            "Dose adjustment for gabapentin in moderate renal impairment",
        ]
        for q in medium_queries:
            assessment = classify_query_risk(q)
            self.assertEqual(
                assessment.level,
                RiskLevel.MEDIUM,
                f"Expected MEDIUM for routine dosing/interaction query: '{q}', got {assessment.level.value}",
            )

        # Narrow therapeutic index / lethal interaction must escalate to HIGH
        high_dosing_queries = [
            "Warfarin dosage titration and critical drug interaction with amiodarone",
            "Digoxin dosage adjustment and toxicity signs in elderly patients",
            "Fentanyl opioid dosage conversion and overdose contraindications",
        ]
        for q in high_dosing_queries:
            assessment = classify_query_risk(q)
            self.assertEqual(
                assessment.level,
                RiskLevel.HIGH,
                f"Expected HIGH for narrow-index interaction query: '{q}', got {assessment.level.value}",
            )

    def test_routine_definitions_and_epidemiology_queries(self):
        """Definitions and epidemiology must be categorized as LOW risk."""
        queries = [
            "Definition and epidemiology of polycystic ovary syndrome in young women",
            "Prevalence and global incidence of type 2 diabetes mellitus",
            "Overview of the history and etiology of rheumatoid arthritis",
            "What is the clinical definition and diagnostic criteria of metabolic syndrome?",
        ]
        for q in queries:
            assessment = classify_query_risk(q)
            self.assertEqual(
                assessment.level,
                RiskLevel.LOW,
                f"Expected LOW for definition/epidemiology query: '{q}', got {assessment.level.value}",
            )

    def test_general_pathophysiology_queries(self):
        """General pathophysiology questions must be categorized as LOW risk."""
        queries = [
            "What is the cellular mechanism and pathophysiology of insulin resistance?",
            "Pathophysiology and biochemical pathway of hepatic gluconeogenesis",
            "What is the molecular mechanism of action of cellular glucose transporters?",
            "Biological function and biochemical synthesis of thyroid hormones",
        ]
        for q in queries:
            assessment = classify_query_risk(q)
            self.assertEqual(
                assessment.level,
                RiskLevel.LOW,
                f"Expected LOW for pathophysiology query: '{q}', got {assessment.level.value}",
            )


class TestConflictDetectorRegression(unittest.TestCase):
    """Regression test suite for clinical conflict detection safeguards."""

    def setUp(self):
        self.detector = ClinicalConflictDetector()

    def test_intervention_mismatch_prevents_false_conflict(self):
        """Studies of two completely different drugs must NOT be flagged as conflicting."""
        doc_drug_a = {
            "pmid": "94001",
            "title": "Aspirin Significantly Improved Survival in Heart Failure",
            "abstract": "Aspirin demonstrated efficacy and significantly improved cardiovascular outcomes.",
            "validity_weight": 0.85,
        }
        doc_drug_b = {
            "pmid": "94002",
            "title": "Warfarin Failed to Improve Survival in Heart Failure",
            "abstract": "Warfarin was ineffective and failed to reduce mortality in adult heart failure.",
            "validity_weight": 0.85,
        }
        assessment = self.detector.detect_conflicts([doc_drug_a, doc_drug_b])
        self.assertFalse(
            assessment.has_conflict,
            "Should NOT flag conflict between two completely different drugs (Aspirin vs Warfarin)",
        )
        self.assertTrue(assessment.is_intervention_divergence)

    def test_statistical_trend_prevents_false_conflict(self):
        """A non-significant statistical trend must NOT be treated as definitive opposing evidence."""
        doc_sig = {
            "pmid": "95001",
            "title": "Empagliflozin Significantly Reduced Mortality in Adult Heart Failure",
            "abstract": "In this randomized trial, empagliflozin demonstrated efficacy and significantly improved survival (p<0.01).",
            "validity_weight": 0.90,
        }
        doc_trend = {
            "pmid": "95002",
            "title": "Empagliflozin Outcomes in Heart Failure",
            "abstract": "There was a non-significant trend towards increased mortality (p>0.05), but it did not reach statistical significance.",
            "validity_weight": 0.85,
        }
        assessment = self.detector.detect_conflicts([doc_sig, doc_trend])
        self.assertFalse(
            assessment.has_conflict,
            "Should NOT flag conflict when one paper explicitly reports a non-significant statistical trend.",
        )

    def test_duration_divergence_prevents_false_conflict(self):
        """Short-term acute in-hospital vs 5-year extended follow-up must NOT be flagged as conflict."""
        doc_short = {
            "pmid": "96001",
            "title": "Drug Z In-Hospital Outcomes: 30-Day Mortality Significantly Reduced",
            "abstract": "In this short-term in-hospital trial, 30-day mortality was significantly reduced.",
            "validity_weight": 0.85,
        }
        doc_long = {
            "pmid": "96002",
            "title": "Drug Z Extended 5-Year Follow-up Failed to Reduce Long-Term Mortality",
            "abstract": "Long-term extended follow-up over 5 years showed Drug Z failed to improve overall survival.",
            "validity_weight": 0.85,
        }
        assessment = self.detector.detect_conflicts([doc_short, doc_long])
        self.assertFalse(
            assessment.has_conflict,
            "Should NOT flag conflict for 30-day short-term endpoint vs 5-year extended follow-up.",
        )
        self.assertTrue(assessment.is_duration_divergence)

    def test_genuine_conflict_records_uncertainty(self):
        """Genuine conflict on same drug, population, and outcome records explicit abstract uncertainty."""
        doc1 = {
            "pmid": "97001",
            "title": "Empagliflozin Significantly Reduced Mortality in Adult Heart Failure",
            "abstract": "In this randomized controlled trial of adult patients, empagliflozin significantly improved survival.",
            "validity_weight": 0.90,
        }
        doc2 = {
            "pmid": "97002",
            "title": "Empagliflozin Failed to Reduce Mortality in Adult Heart Failure",
            "abstract": "In this randomized controlled trial of adult patients, empagliflozin failed to reduce mortality.",
            "validity_weight": 0.85,
        }
        assessment = self.detector.detect_conflicts([doc1, doc2])
        self.assertTrue(assessment.has_conflict)
        self.assertGreater(len(assessment.uncertainty_notes), 0)
        self.assertIn("abstract text", assessment.uncertainty_notes[0])


class TestMetadataSafeguardsRegression(unittest.TestCase):
    """Regression test suite for metadata and retraction integrity."""

    def setUp(self):
        self.extractor = MetadataExtractor()

    def test_expression_of_concern_quarantined_to_zero_weight(self):
        """Articles under editorial expression of concern must receive 0 validity weight."""
        doc = {
            "pmid": "98001",
            "title": "Cardiovascular outcomes of compound Alpha",
            "abstract": "Editorial Expression of Concern: The publisher and editors express concern regarding the validity of data.",
        }
        meta = self.extractor.extract(doc)
        self.assertTrue(meta.has_expression_of_concern)
        self.assertEqual(meta.validity_weight, 0.0)

    def test_unknown_date_remains_explicitly_unverified(self):
        """Unknown publication dates must remain None and unverified with conservative weight."""
        doc = {
            "pmid": "98002",
            "title": "Pathophysiological observations in nephrology",
            "abstract": "General descriptive findings with no publication year mentioned.",
        }
        meta = self.extractor.extract(doc)
        self.assertIsNone(meta.publication_year)
        self.assertFalse(meta.is_year_verified)
        self.assertEqual(meta.recency_weight, 0.50)  # Conservative midpoint, never 1.0


if __name__ == "__main__":
    unittest.main(verbosity=2)

