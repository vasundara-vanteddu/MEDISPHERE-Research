"""
Unit tests for Stage 1: Risk Classifier & Metadata Extractor.

Verifies:
1. Risk classification for HIGH, MEDIUM, and LOW clinical risk queries.
2. Rule-based extraction of study designs (Meta-Analysis, RCT, Cohort, Case Report).
3. Publication year extraction and recency exponential decay weighting.
4. Retraction detection and weight quarantine.
5. Cache lookup priority and graceful fallback behavior.
6. Configurability of weights and decay parameters.
"""

import os
import sys
import unittest

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evidence.risk_classifier import (
    classify_query_risk,
    RiskLevel,
    RuleBasedRiskClassifier,
)
from evidence.metadata_extractor import (
    extract_document_metadata,
    MetadataConfig,
    MetadataExtractor,
    StudyType,
)
from enrich_pubmed_metadata import parse_ncbi_esummary_item


class TestRiskClassifier(unittest.TestCase):
    """Test suite for clinical query risk classification."""

    def test_high_risk_queries(self):
        high_risk_queries = [
            "What is the recommended anticoagulation protocol after acute myocardial infarction?",
            "What should I consider before iodinated contrast in a patient with acute kidney injury?",
            "Is warfarin strictly contraindicated during pregnancy?",
            "Emergency surgical management and mortality in ruptured aortic aneurysm",
            "Chemotherapy cytotoxic dosing toxicity in acute leukemia",
            "Thrombolysis guidelines for acute ischemic stroke within 4.5 hours",
            "Management of severe anaphylactic shock in the emergency room",
        ]
        for query in high_risk_queries:
            assessment = classify_query_risk(query)
            self.assertEqual(
                assessment.level,
                RiskLevel.HIGH,
                f"Expected HIGH risk for query: '{query}', got {assessment.level} (reasons: {assessment.matched_high})",
            )
            self.assertGreater(len(assessment.matched_high), 0)

    def test_medium_risk_queries(self):
        medium_risk_queries = [
            "Diagnostic criteria and differential diagnosis for polycystic ovary syndrome",
            "Metformin titration protocol and HbA1c monitoring in type 2 diabetes",
            "What are common adverse side effects of ACE inhibitors in chronic hypertension?",
            "Prognostic biomarkers for heart failure with reduced ejection fraction",
            "Ultrasound and MRI screening sensitivity for non-alcoholic fatty liver disease",
            "Staging and guideline-directed medical therapy in chronic kidney disease",
        ]
        for query in medium_risk_queries:
            assessment = classify_query_risk(query)
            self.assertEqual(
                assessment.level,
                RiskLevel.MEDIUM,
                f"Expected MEDIUM risk for query: '{query}', got {assessment.level}",
            )
            self.assertGreater(len(assessment.matched_medium), 0)

    def test_low_risk_queries(self):
        low_risk_queries = [
            "What is the cellular mechanism of action of insulin receptors?",
            "Etiology and prevalence of asthma in pediatric populations",
            "What lifestyle and dietary changes help prevent cardiovascular disease?",
            "Overview of the biochemical pathway of lipid metabolism in the liver",
            "What is the definition and history of polycystic ovary syndrome?",
        ]
        for query in low_risk_queries:
            assessment = classify_query_risk(query)
            self.assertEqual(
                assessment.level,
                RiskLevel.LOW,
                f"Expected LOW risk for query: '{query}', got {assessment.level}",
            )

    def test_edge_cases(self):
        # Empty query
        res_empty = classify_query_risk("")
        self.assertEqual(res_empty.level, RiskLevel.LOW)

        # Whitespace query
        res_spaces = classify_query_risk("   \n\t  ")
        self.assertEqual(res_spaces.level, RiskLevel.LOW)

        # Generic non-clinical query
        res_generic = classify_query_risk("Can physical exercise improve sleep quality?")
        self.assertEqual(res_generic.level, RiskLevel.LOW)

    def test_custom_classifier_config(self):
        # Test configurability with customized thresholds
        custom_classifier = RuleBasedRiskClassifier(
            high_risk_weight=5.0,
            medium_threshold=1.0,
        )
        res = custom_classifier.classify("emergency stroke treatment")
        self.assertEqual(res.level, RiskLevel.HIGH)


class TestMetadataExtractor(unittest.TestCase):
    """Test suite for document metadata extraction and validity weighting."""

    def setUp(self):
        self.extractor = MetadataExtractor()

    def test_study_type_meta_analysis(self):
        doc = {
            "pmid": "1001",
            "title": "Efficacy of SGLT2 Inhibitors: A Systematic Review and Meta-Analysis of Randomized Trials",
            "abstract": "We conducted a pooled analysis of 14 trials following PRISMA guidelines.",
        }
        meta = self.extractor.extract(doc)
        self.assertEqual(meta.publication_type, StudyType.META_ANALYSIS.value)
        self.assertEqual(meta.type_weight, 1.00)

    def test_study_type_rct(self):
        doc = {
            "pmid": "1002",
            "title": "Empagliflozin in Heart Failure: A Double-Blind Placebo-Controlled Trial",
            "abstract": "Patients were randomly assigned in a 1:1 ratio in this phase 3 randomized controlled trial.",
        }
        meta = self.extractor.extract(doc)
        self.assertEqual(meta.publication_type, StudyType.RCT.value)
        self.assertEqual(meta.type_weight, 0.90)

    def test_study_type_cohort(self):
        doc = {
            "pmid": "1003",
            "title": "Long-Term Outcomes in Diabetics: A Prospective Cohort Study",
            "abstract": "In this longitudinal follow-up study of 12,000 patients over 10 years...",
        }
        meta = self.extractor.extract(doc)
        self.assertEqual(meta.publication_type, StudyType.COHORT.value)
        self.assertEqual(meta.type_weight, 0.70)

    def test_study_type_case_report(self):
        doc = {
            "pmid": "1004",
            "title": "A Rare Presentation of SGLT2-Induced Euglycemic DKA: A Case Report",
            "abstract": "We report a case of a 45-year-old female presenting with atypical symptoms.",
        }
        meta = self.extractor.extract(doc)
        self.assertEqual(meta.publication_type, StudyType.CASE_REPORT.value)
        self.assertEqual(meta.type_weight, 0.35)

    def test_study_type_preclinical(self):
        doc = {
            "pmid": "1005",
            "title": "In Vitro and Mouse Model Analysis of SGLT2 Transporters",
            "abstract": "Murine models were injected with inhibitor compounds to assess cellular uptake.",
        }
        meta = self.extractor.extract(doc)
        self.assertEqual(meta.publication_type, StudyType.PRECLINICAL.value)
        self.assertEqual(meta.type_weight, 0.25)

    def test_retraction_detection(self):
        doc = {
            "pmid": "1006",
            "title": "RETRACTED: Hydroxychloroquine in COVID-19 Inpatients",
            "abstract": "Statement of Retraction: This article has been retracted by the editor due to data integrity concerns.",
        }
        meta = self.extractor.extract(doc)
        self.assertTrue(meta.is_retracted)
        self.assertEqual(meta.validity_weight, 0.0)

    def test_publication_year_and_recency_decay(self):
        # Recent paper (e.g. 2026) -> recency weight ~ 1.0
        doc_2026 = {
            "pmid": "1007",
            "title": "Cardiovascular Prevention Guidelines 2026 Update",
            "abstract": "Published in 2026. A prospective cohort study.",
        }
        meta_2026 = self.extractor.extract(doc_2026)
        self.assertEqual(meta_2026.publication_year, 2026)
        self.assertAlmostEqual(meta_2026.recency_weight, 1.0, delta=0.05)

        # Older paper (2010) -> decayed weight
        doc_2010 = {
            "pmid": "1008",
            "title": "Historical Treatment of Hypertension (2010)",
            "abstract": "Copyright 2010 by the American Heart Association. A prospective cohort study.",
        }
        meta_2010 = self.extractor.extract(doc_2010)
        self.assertEqual(meta_2010.publication_year, 2010)
        self.assertLess(meta_2010.recency_weight, meta_2026.recency_weight)
        self.assertGreaterEqual(meta_2010.recency_weight, 0.40)
        
    def test_narrative_review_not_misclassified_as_meta_analysis(self):
        doc = {
            "pmid": "2001",
            "title": "A Focused Narrative Review of Cardiovascular Risk",
            "abstract": (
                "A previous meta-analysis included 300000 patients. "
                "This focused narrative review discusses current evidence."
            ),
        }
        meta = self.extractor.extract(doc)
        self.assertEqual(meta.publication_type, StudyType.REVIEW.value)

    def test_background_in_vivo_mention_not_preclinical(self):
        doc = {
            "pmid": "2002",
            "title": "Biomechanical Assessment of Aortic Replacements",
            "abstract": (
                "This study evaluates material strength. "
                "Limited data hinder predictions of in vivo performance."
            ),
        }
        meta = self.extractor.extract(doc)
        self.assertEqual(meta.publication_type, StudyType.UNKNOWN.value)

    def test_in_vitro_mention_not_preclinical(self):
        doc = {
            "pmid": "2003",
            "title": "Clinical Outcomes in Patients With Stroke",
            "abstract": (
                "Patient outcomes were analyzed. "
                "In vitro, increased thrombin was associated with "
                "denser fibrin clot structure."
            ),
        }
        meta = self.extractor.extract(doc)
        self.assertEqual(meta.publication_type, StudyType.UNKNOWN.value)
 # min recency threshold

    def test_metadata_cache_priority(self):
        cache = {
            "9999": {
                "pmid": "9999",
                "publication_year": 2023,
                "publication_type": StudyType.META_ANALYSIS.value,
                "is_retracted": False,
                "journal": "The Lancet",
                "source": "ncbi_esummary",
            }
        }
        # Title/abstract look generic or like a case report, but cache has authoritative metadata
        doc = {
            "pmid": "9999",
            "title": "Brief communication on cardiology",
            "abstract": "General observations.",
        }
        meta = extract_document_metadata(doc, metadata_cache=cache)
        self.assertEqual(meta.metadata_source, "cache")
        self.assertEqual(meta.publication_year, 2023)
        self.assertEqual(meta.publication_type, StudyType.META_ANALYSIS.value)
        self.assertEqual(meta.journal, "The Lancet")
        self.assertEqual(meta.type_weight, 1.00)

    def test_configurable_weights(self):
        custom_config = MetadataConfig(
            type_weights={StudyType.CASE_REPORT.value: 0.10},
            recency_decay=0.08,  # Faster decay
            min_recency_weight=0.20,
        )
        extractor = MetadataExtractor(config=custom_config)
        doc = {
            "pmid": "1010",
            "title": "Case report of rare disease",
            "abstract": "We report a case.",
        }
        meta = extractor.extract(doc)
        self.assertEqual(meta.type_weight, 0.10)
class TestNCBIPublicationTypeMapping(unittest.TestCase):

    def test_clinical_trial_protocol_is_not_clinical_trial(self):
        item = {
            "uid": "2001",
            "pubtype": ["Journal Article", "Clinical Trial Protocol"],
            "pubdate": "2024",
            "title": "Clinical Trial Protocol",
        }
        result = parse_ncbi_esummary_item(item)
        self.assertEqual(result["publication_type"], StudyType.UNKNOWN.value)

    def test_multicenter_study_is_not_clinical_trial(self):
        item = {
            "uid": "2002",
            "pubtype": ["Journal Article", "Multicenter Study"],
            "pubdate": "2024",
            "title": "Multicenter Research",
        }
        result = parse_ncbi_esummary_item(item)
        self.assertEqual(result["publication_type"], StudyType.UNKNOWN.value)

    def test_randomized_controlled_trial_is_detected(self):
        item = {
            "uid": "2003",
            "pubtype": ["Journal Article", "Randomized Controlled Trial"],
            "pubdate": "2024",
            "title": "Randomized Trial",
        }
        result = parse_ncbi_esummary_item(item)
        self.assertEqual(result["publication_type"], StudyType.RCT.value)

    def test_systematic_review_is_detected(self):
        item = {
            "uid": "2004",
            "pubtype": ["Journal Article", "Systematic Review"],
            "pubdate": "2024",
            "title": "Systematic Review",
        }
        result = parse_ncbi_esummary_item(item)
        self.assertEqual(result["publication_type"], StudyType.META_ANALYSIS.value)


if __name__ == "__main__":
    unittest.main(verbosity=2)

