"""
Standalone unit and integration tests for medisphere-evidence.

Runs completely independently of FastAPI, Next.js, PyTorch, Transformers,
FAISS, BM25, llama.cpp, or any PubMed corpus/index.
"""

import sys
import unittest

from medisphere_evidence import (
    ConflictAssessment,
    EvidenceItem,
    GateConfig,
    GateDecision,
    NormalizedScore,
    ReasonCode,
    RiskAssessment,
    RiskLevel,
    RuleBasedRiskClassifier,
    ScoreNormalizationConfig,
    ScoreScale,
    TriStateEvidenceGate,
    normalize_retrieval_score,
)


class TestEngineIndependence(unittest.TestCase):
    def test_no_host_application_or_ml_dependencies_loaded(self):
        forbidden = ("fastapi", "torch", "transformers", "faiss", "rank_bm25", "generation", "pipeline")
        for mod in forbidden:
            self.assertNotIn(mod, sys.modules, f"Toolkit unexpectedly imported '{mod}'")


class TestGenericEvidenceAndScoreNormalization(unittest.TestCase):
    def test_accepts_external_evidence_schema_variants(self):
        item1 = EvidenceItem.from_dict({
            "id": "VEC-101",
            "content": "Double-blind randomized controlled trial in adults published in 2024.",
            "score": 0.88,
            "score_scale": "cosine_similarity",
            "year": 2024,
        })
        self.assertEqual(item1.source_id, "VEC-101")
        self.assertIn("randomized", item1.text)
        self.assertEqual(item1.metadata["year"], 2024)

    def test_score_scales_never_claim_calibrated_probability(self):
        scales = [
            (7.5, ScoreScale.CROSS_ENCODER_LOGIT.value),
            (0.82, ScoreScale.COSINE_SIMILARITY.value),
            (14.0, ScoreScale.BM25.value),
            (0.75, ScoreScale.NORMALIZED.value),
            (0.65, "unknown_vendor_scale"),
        ]
        for raw, scale in scales:
            ns = normalize_retrieval_score(raw, scale_override=scale)
            self.assertGreaterEqual(ns.normalized_score, 0.0)
            self.assertLessEqual(ns.normalized_score, 1.0)
            self.assertFalse(ns.is_calibrated_probability)
            self.assertTrue(ns.uncertainty_note)

    def test_cosine_scale_answers_low_risk_and_tracks_uncertainty(self):
        gate = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY)
            )
        )
        items = [
            EvidenceItem(
                source_id="DOC-001",
                title="Pathophysiology Overview",
                text="A systematic review of cellular lipid metabolism in adult patients.",
                score=0.85,
                metadata={"year": 2024},
            )
        ]
        res = gate.evaluate("What is the pathophysiology of atherosclerosis?", items)
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertIn(ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE, res.reason_codes)
        self.assertIn(ReasonCode.UNCALIBRATED_SCORE_SCALE, res.reason_codes)
        self.assertIn(ReasonCode.UNVERIFIED_RETRACTION_STATUS, res.reason_codes)
        self.assertTrue(res.uncertainty.has_uncertainty)
        self.assertEqual(res.uncertainty.uncalibrated_score_scales, ["cosine_similarity"])
        self.assertEqual(res.uncertainty.unverified_retraction_sources, ["DOC-001"])
        self.assertGreaterEqual(len(res.trace), 3)


class TestTriStateGateAndUncertainty(unittest.TestCase):
    def test_answer_conflict_abstain_with_external_evidence(self):
        gate = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.BM25)
            )
        )

        # ANSWER on concordant BM25 scores
        ans = gate.evaluate(
            "What are the cardiovascular effects of SGLT2 inhibitors in heart failure?",
            [
                EvidenceItem(
                    source_id="EXT-A",
                    title="Empagliflozin Trial",
                    text="In this randomized controlled trial in adult patients, empagliflozin significantly improved survival.",
                    score=18.0,
                    metadata={"year": 2024, "study_type": "randomized_controlled_trial", "is_retracted": False, "retraction_verified": True},
                ),
                EvidenceItem(
                    source_id="EXT-B",
                    title="Dapagliflozin Meta-Analysis",
                    text="Systematic review and meta-analysis showing reduced mortality in adults.",
                    score=16.5,
                    metadata={"year": 2023, "study_type": "meta_analysis", "is_retracted": False, "retraction_verified": True},
                ),
            ],
        )
        self.assertEqual(ans.decision, GateDecision.ANSWER)
        self.assertEqual(ans.uncertainty.unverified_retraction_sources, [])

        # CONFLICT on opposing comparable outcomes
        conf = gate.evaluate(
            "Does Drug X reduce mortality in heart failure?",
            [
                EvidenceItem(
                    source_id="EXT-C1",
                    title="Drug X Survival RCT",
                    text="Drug X significantly improved survival in adult patients.",
                    score=18.0,
                    metadata={"year": 2024, "study_type": "rct"},
                ),
                EvidenceItem(
                    source_id="EXT-C2",
                    title="Drug X Mortality Study",
                    text="Drug X failed to improve survival in adult patients.",
                    score=17.0,
                    metadata={"year": 2024, "study_type": "rct"},
                ),
            ],
        )
        self.assertEqual(conf.decision, GateDecision.CONFLICT)
        self.assertIn(ReasonCode.CLINICAL_CONFLICT_DETECTED, conf.reason_codes)
        self.assertIn(ReasonCode.HEURISTIC_CONFLICT_USED, conf.reason_codes)

        # ABSTAIN on retracted quarantine
        abst = gate.evaluate(
            "Emergency treatment of acute stroke",
            [
                EvidenceItem(
                    source_id="EXT-RET",
                    title="Retracted Miracle Protocol",
                    text="Study claiming benefit.",
                    score=25.0,
                    metadata={"year": 2024, "study_type": "rct", "is_retracted": True},
                )
            ],
        )
        self.assertEqual(abst.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.RETRACTED_SOURCE_QUARANTINED, abst.reason_codes)
        self.assertEqual(abst.quarantined_evidence[0]["composite_validity"], 0.0)

    def test_unknown_year_remains_uncertain(self):
        gate = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.NORMALIZED)
            )
        )
        res = gate.evaluate(
            "What is the mechanism of insulin action?",
            [
                EvidenceItem(
                    source_id="NO-YEAR-1",
                    title="Insulin Review",
                    text="A comprehensive review of receptor signaling.",
                    score=0.90,
                )
            ],
        )
        meta = res.verified_evidence[0]["metadata"]
        self.assertIsNone(meta["publication_year"])
        self.assertFalse(meta["is_year_verified"])
        self.assertIn("NO-YEAR-1", res.uncertainty.unknown_year_sources)
        self.assertIn(ReasonCode.UNKNOWN_PUBLICATION_YEAR, res.reason_codes)


class TestDependencyInjectionAndControlledRefinements(unittest.TestCase):
    def test_custom_injected_components(self):
        class CustomClassifier:
            def classify(self, query: str) -> RiskAssessment:
                return RiskAssessment(level=RiskLevel.LOW, score=0.0, rationale="Injected override")

        class CustomNormalizer:
            def normalize(self, raw_score: float, item=None) -> NormalizedScore:
                return NormalizedScore(
                    raw_score=raw_score,
                    normalized_score=0.95,
                    scale="custom_calibrated_stub",
                    is_calibrated_probability=False,
                    method="stub",
                )

        class CustomConflict:
            def detect_conflicts(self, docs):
                return ConflictAssessment(has_conflict=False, is_heuristic_only=False)

        gate = TriStateEvidenceGate(
            risk_classifier=CustomClassifier(),
            score_normalizer=CustomNormalizer(),
            conflict_detector=CustomConflict(),
        )
        res = gate.evaluate(
            "Emergency acute stroke",
            [EvidenceItem(source_id="INJ-1", title="Study", text="Review of stroke.", score=0.5, metadata={"year": 2024})],
        )
        self.assertEqual(res.risk_level, RiskLevel.LOW)
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertIn(ReasonCode.CUSTOM_COMPONENT_INJECTED, res.reason_codes)

    def test_controlled_risk_classifier_comparison(self):
        legacy = RuleBasedRiskClassifier()
        refined = RuleBasedRiskClassifier(include_historical_taxonomy_low_rules=True)
        q = "History and classification of non-alcoholic fatty liver disease"
        # Legacy preserved for backward compatibility
        self.assertEqual(legacy.classify(q).level, RiskLevel.MEDIUM)
        # Controlled refinement resolves historical/taxonomy overlap
        self.assertEqual(refined.classify(q).level, RiskLevel.LOW)


if __name__ == "__main__":
    unittest.main(verbosity=2)
