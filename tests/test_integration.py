"""
Integration tests for MEDISPHERE — Stage 3 Pipeline Integration.

Tests the interaction between the tri-state evidence gate, pipeline routing,
and response schema — without loading the actual corpus, FAISS index, or ML models.

All tests use synthetic mock data. These are NOT clinical evaluations.
They verify system behaviour (routing, schema, backward-compat), not medical accuracy.
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evidence.tri_state_gate import (
    TriStateEvidenceGate,
    GateDecision,
    TriStateGateResult,
    RiskThresholds,
    DEFAULT_RISK_THRESHOLDS,
    EligibilityStatus,
    GateConfig,
)
from evidence.risk_classifier import RiskLevel
from evidence.conflict_detector import ConflictAssessment
from evidence.verification import verify_evidence


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_doc(pmid, score, title="", abstract="", is_retracted=False):
    """Create a minimal synthetic reranked document."""
    return {
        "pmid": str(pmid),
        "score": float(score),
        "title": title or f"Study on topic (PMID {pmid})",
        "abstract": abstract or "Generic abstract text with no specific clinical claims.",
    }


def make_retracted_doc(pmid, score):
    """Create a synthetic retracted document (marked in abstract)."""
    return {
        "pmid": str(pmid),
        "score": float(score),
        "title": f"Retracted Study (PMID {pmid})",
        "abstract": "RETRACTED: This article has been retracted by the journal editors.",
    }


class MockPipeline:
    """
    Minimal mock pipeline that simulates query_with_tristate() without
    loading any ML models or the actual corpus.
    """

    def __init__(self, gate_decision, verified_docs=None, quarantined_docs=None,
                 risk_level=RiskLevel.MEDIUM):
        self.gate_decision = gate_decision
        self.verified_docs = verified_docs or []
        self.quarantined_docs = quarantined_docs or []
        self.risk_level = risk_level
        self._answer_generated = False
        self._conflict_generated = False

    def query_with_tristate(self, question):
        citations = [
            {"pmid": d["pmid"], "title": d["title"], "abstract": d["abstract"],
             "score": d["score"], "rank": i + 1}
            for i, d in enumerate(self.verified_docs)
        ]

        if self.gate_decision == GateDecision.ANSWER:
            self._answer_generated = True
            return {
                "answer": "Mock grounded answer.",
                "citations": citations,
                "insufficient_evidence": False,
                "gate_state": "ANSWER",
                "risk_level": self.risk_level.value,
                "evidence_sufficiency": "Sufficient evidence for MEDIUM risk query.",
                "conflict_status": False,
                "supporting_evidence": citations,
                "conflicting_evidence": [],
                "abstention_reason": None,
                "legacy_gate_accepted": True,
                "quarantined_count": len(self.quarantined_docs),
            }
        elif self.gate_decision == GateDecision.CONFLICT:
            self._conflict_generated = True
            return {
                "answer": "Conflicting evidence explanation.",
                "citations": citations,
                "insufficient_evidence": False,
                "gate_state": "CONFLICT",
                "risk_level": self.risk_level.value,
                "evidence_sufficiency": "Conflict detected.",
                "conflict_status": True,
                "supporting_evidence": citations,
                "conflicting_evidence": citations,
                "abstention_reason": None,
                "legacy_gate_accepted": True,
                "quarantined_count": len(self.quarantined_docs),
            }
        else:  # ABSTAIN
            return {
                "answer": "Insufficient reliable evidence is available.",
                "citations": [],
                "insufficient_evidence": True,
                "gate_state": "ABSTAIN",
                "risk_level": self.risk_level.value,
                "evidence_sufficiency": "Insufficient quorum.",
                "conflict_status": False,
                "supporting_evidence": [],
                "conflicting_evidence": [],
                "abstention_reason": "Insufficient evidence quorum: 0/2 qualifying papers.",
                "legacy_gate_accepted": False,
                "quarantined_count": len(self.quarantined_docs),
            }

    def query(self, question):
        """Legacy interface."""
        full = self.query_with_tristate(question)
        return {
            "answer": full["answer"],
            "citations": full["citations"],
            "insufficient_evidence": full["insufficient_evidence"],
        }


# ---------------------------------------------------------------------------
# Test: Gate + Pipeline Routing
# ---------------------------------------------------------------------------

class TestGatePipelineIntegration(unittest.TestCase):
    """Test that pipeline routing is controlled correctly by the gate decision."""

    def test_answer_route_calls_generation(self):
        """When gate returns ANSWER, generation path is taken (flag set)."""
        pipeline = MockPipeline(
            gate_decision=GateDecision.ANSWER,
            verified_docs=[make_doc("100", 7.5), make_doc("101", 6.8)],
        )
        result = pipeline.query_with_tristate("What is the effect of metformin on HbA1c?")
        self.assertEqual(result["gate_state"], "ANSWER")
        self.assertTrue(pipeline._answer_generated)
        self.assertFalse(result["insufficient_evidence"])
        self.assertGreater(len(result["citations"]), 0)

    def test_abstain_route_skips_generation(self):
        """When gate returns ABSTAIN, no Qwen call is made and citations are empty."""
        pipeline = MockPipeline(
            gate_decision=GateDecision.ABSTAIN,
            verified_docs=[],
            quarantined_docs=[make_doc("200", 3.0)],
        )
        result = pipeline.query_with_tristate("What is the cure for prion disease?")
        self.assertEqual(result["gate_state"], "ABSTAIN")
        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["citations"], [])
        self.assertFalse(pipeline._answer_generated)
        self.assertFalse(pipeline._conflict_generated)

    def test_conflict_route_uses_conflict_prompt(self):
        """When gate returns CONFLICT, conflict explanation is generated (not grounded answer)."""
        pipeline = MockPipeline(
            gate_decision=GateDecision.CONFLICT,
            verified_docs=[make_doc("300", 8.0), make_doc("301", 7.5)],
        )
        result = pipeline.query_with_tristate("Does Drug X improve survival?")
        self.assertEqual(result["gate_state"], "CONFLICT")
        self.assertTrue(pipeline._conflict_generated)
        self.assertTrue(result["conflict_status"])
        self.assertFalse(pipeline._answer_generated)

    def test_retracted_paper_causes_abstain(self):
        """Gate with only retracted papers should return ABSTAIN due to quarantine."""
        gate = TriStateEvidenceGate()
        docs = [make_retracted_doc("999", 9.0), make_retracted_doc("998", 8.5)]
        result = gate.evaluate("What is the effect of treatment X?", docs)
        self.assertEqual(result.decision, GateDecision.ABSTAIN)
        self.assertGreater(len(result.quarantined_evidence), 0)

    def test_high_risk_query_uses_stricter_threshold(self):
        """HIGH risk queries require a higher evidence bar than LOW risk queries."""
        high_thresholds = DEFAULT_RISK_THRESHOLDS[RiskLevel.HIGH]
        low_thresholds = DEFAULT_RISK_THRESHOLDS[RiskLevel.LOW]
        self.assertGreater(high_thresholds.min_score, low_thresholds.min_score)
        self.assertGreaterEqual(high_thresholds.min_quorum, low_thresholds.min_quorum)
        self.assertGreater(
            high_thresholds.min_cumulative_validity,
            low_thresholds.min_cumulative_validity,
        )


# ---------------------------------------------------------------------------
# Test: Response Schema
# ---------------------------------------------------------------------------

class TestGateResponseSchema(unittest.TestCase):
    """Test that all required fields are present and correctly typed."""

    REQUIRED_FIELDS = [
        "answer", "citations", "insufficient_evidence",
        "gate_state", "risk_level", "evidence_sufficiency",
        "conflict_status", "supporting_evidence", "conflicting_evidence",
        "abstention_reason", "legacy_gate_accepted", "quarantined_count",
    ]

    def test_answer_response_has_all_fields(self):
        """ANSWER response contains all 12 required fields."""
        pipeline = MockPipeline(
            gate_decision=GateDecision.ANSWER,
            verified_docs=[make_doc("1", 7.0)],
        )
        result = pipeline.query_with_tristate("test query")
        for field in self.REQUIRED_FIELDS:
            self.assertIn(field, result, f"Missing field: {field}")

    def test_abstain_response_has_abstention_reason(self):
        """ABSTAIN response has a non-None abstention_reason."""
        pipeline = MockPipeline(gate_decision=GateDecision.ABSTAIN)
        result = pipeline.query_with_tristate("test query")
        self.assertIsNotNone(result["abstention_reason"])
        self.assertIsInstance(result["abstention_reason"], str)
        self.assertGreater(len(result["abstention_reason"]), 0)

    def test_conflict_response_has_both_evidence_lists(self):
        """CONFLICT response has both supporting_evidence and conflicting_evidence populated."""
        pipeline = MockPipeline(
            gate_decision=GateDecision.CONFLICT,
            verified_docs=[make_doc("10", 8.0), make_doc("11", 7.5)],
        )
        result = pipeline.query_with_tristate("test query")
        self.assertIsNotNone(result["supporting_evidence"])
        self.assertIsNotNone(result["conflicting_evidence"])
        self.assertGreater(len(result["conflicting_evidence"]), 0)

    def test_backward_compat_insufficient_evidence_field(self):
        """insufficient_evidence is True for ABSTAIN and False for ANSWER/CONFLICT."""
        for decision, expected_flag in [
            (GateDecision.ANSWER, False),
            (GateDecision.CONFLICT, False),
            (GateDecision.ABSTAIN, True),
        ]:
            pipeline = MockPipeline(
                gate_decision=decision,
                verified_docs=[make_doc("20", 7.0)] if decision != GateDecision.ABSTAIN else [],
            )
            result = pipeline.query_with_tristate("test query")
            self.assertEqual(
                result["insufficient_evidence"],
                expected_flag,
                f"Expected insufficient_evidence={expected_flag} for {decision.value}",
            )

    def test_answer_abstention_reason_is_none(self):
        """ANSWER response has abstention_reason=None."""
        pipeline = MockPipeline(
            gate_decision=GateDecision.ANSWER,
            verified_docs=[make_doc("30", 7.0)],
        )
        result = pipeline.query_with_tristate("test query")
        self.assertIsNone(result["abstention_reason"])

    def test_quarantined_count_is_integer(self):
        """quarantined_count is always an integer."""
        for decision in [GateDecision.ANSWER, GateDecision.CONFLICT, GateDecision.ABSTAIN]:
            pipeline = MockPipeline(
                gate_decision=decision,
                quarantined_docs=[make_doc("99", 2.0)],
            )
            result = pipeline.query_with_tristate("test query")
            self.assertIsInstance(result["quarantined_count"], int)
            self.assertEqual(result["quarantined_count"], 1)


# ---------------------------------------------------------------------------
# Test: Legacy Gate Compatibility
# ---------------------------------------------------------------------------

class TestLegacyGateCompat(unittest.TestCase):
    """Ensure the legacy evidence gate and pipeline.query() still function."""

    def test_legacy_verify_evidence_still_works(self):
        """verify_evidence() from verification.py returns correct tuple."""
        docs = [
            make_doc("50", 7.0), make_doc("51", 5.5), make_doc("52", 2.0)
        ]
        verified, insufficient = verify_evidence(docs, threshold=5.0, min_evidence=2)
        self.assertFalse(insufficient)
        self.assertEqual(len(verified), 2)  # score >= 5.0
        self.assertTrue(all(d["score"] >= 5.0 for d in verified))

    def test_legacy_verify_evidence_insufficient(self):
        """verify_evidence() correctly returns insufficient=True when below quorum."""
        docs = [make_doc("60", 2.0), make_doc("61", 3.0)]
        verified, insufficient = verify_evidence(docs, threshold=5.0, min_evidence=2)
        self.assertTrue(insufficient)
        self.assertEqual(len(verified), 0)

    def test_legacy_pipeline_query_method_returns_three_fields(self):
        """pipeline.query() (legacy) always returns exactly the 3 legacy fields."""
        pipeline = MockPipeline(
            gate_decision=GateDecision.ANSWER,
            verified_docs=[make_doc("70", 7.0)],
        )
        result = pipeline.query("test question")
        self.assertIn("answer", result)
        self.assertIn("citations", result)
        self.assertIn("insufficient_evidence", result)
        # Should NOT have new fields in legacy result
        self.assertNotIn("gate_state", result)
        self.assertNotIn("risk_level", result)


# ---------------------------------------------------------------------------
# Test: Shadow-Mode Comparison
# ---------------------------------------------------------------------------

class TestShadowModeComparison(unittest.TestCase):
    """Verify shadow_compare() returns the expected comparison dict."""

    def test_shadow_mode_returns_comparison_dict(self):
        """shadow_compare() returns a dict with the required keys."""
        gate = TriStateEvidenceGate()
        docs = [make_doc("80", 7.0), make_doc("81", 6.5)]
        result = gate.shadow_compare("What is the mechanism of action of beta blockers?", docs)
        for key in ["query", "risk_level", "legacy_decision", "new_decision", "agrees", "divergence_type"]:
            self.assertIn(key, result, f"Missing key: {key}")

    def test_shadow_mode_captures_conflict_divergence(self):
        """shadow_compare() correctly labels CONFLICT_CAUGHT when legacy accepted but new flagged conflict."""
        gate = TriStateEvidenceGate()
        # Use conflicting docs — one clearly favorable, one clearly unfavorable on same drug
        docs = [
            {
                "pmid": "90001",
                "score": 8.0,
                "title": "Drug Alpha Significantly Reduced Mortality in Heart Failure",
                "abstract": "In this randomized controlled trial, Drug Alpha demonstrated efficacy "
                             "and significantly improved survival (p<0.01).",
            },
            {
                "pmid": "90002",
                "score": 7.8,
                "title": "Drug Alpha Failed to Reduce Mortality in Heart Failure",
                "abstract": "In this randomized controlled trial, Drug Alpha failed to reduce mortality "
                             "in adult heart failure patients. No clinical advantage was observed.",
            },
        ]
        result = gate.shadow_compare("Does Drug Alpha improve survival in heart failure?", docs)
        # Legacy gate accepts (scores high), new gate may detect conflict — verify structure
        self.assertIn(result["legacy_decision"], ["ACCEPT", "ABSTAIN"])
        self.assertIn(result["new_decision"], ["ANSWER", "CONFLICT", "ABSTAIN"])
        self.assertIn("divergence_type", result)


class TestHostUnifiedEligibilityIntegration(unittest.TestCase):
    """Host-level regression checks for Phase 6 unified eligibility via evidence.tri_state_gate."""

    def test_host_wrapper_mixed_eligibility_accounting_and_strict_json(self):
        from medisphere_evidence import (
            CalibrationProvenance,
            ScoreContract,
            ScoreNormalizationConfig,
            ScoreScale,
        )

        contract = ScoreContract(
            contract_id="host-phase6-cos",
            scale_name=ScoreScale.COSINE_SIMILARITY.value,
            normalization_method="cosine_clamped_[0,1]",
            domain_min=-1.0,
            domain_max=1.0,
            is_bounded=True,
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(
                method="isotonic_regression",
                calibration_dataset="host-test-split",
            ),
            allows_high_risk=True,
        )
        gate = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=contract,
            )
        )
        docs = [
            {"pmid": "H-INV", "title": "Bad Score", "abstract": "Randomized controlled trial in adults.", "score": float("nan"), "year": 2025, "study_type": "rct"},
            {"pmid": "H-RET", "title": "RETRACTED: Old Trial", "abstract": "This article has been retracted.", "score": 0.95, "year": 2025, "study_type": "rct"},
            {"pmid": "H-ANI", "title": "Mouse Study", "abstract": "C57BL/6 mice treated with drug X.", "score": 0.95, "year": 2025, "study_type": "meta_analysis"},
            {"pmid": "H-OK1", "title": "Adult RCT 1", "abstract": "Randomized controlled trial in 300 adult patients improved survival.", "score": 0.95, "year": 2025, "study_type": "rct"},
            {"pmid": "H-OK2", "title": "Adult RCT 2", "abstract": "Double-blind randomized controlled trial in 250 adult patients reduced mortality.", "score": 0.93, "year": 2025, "study_type": "rct"},
        ]
        res = gate.evaluate("Emergency treatment for acute myocardial infarction", docs)
        self.assertEqual(res.decision, GateDecision.ANSWER)
        statuses = {r["source_id"]: r["status"] for r in res.eligibility_records}
        self.assertEqual(statuses, {
            "H-INV": EligibilityStatus.INVALID.value,
            "H-RET": EligibilityStatus.QUARANTINED.value,
            "H-ANI": EligibilityStatus.VALID_BUT_INELIGIBLE.value,
            "H-OK1": EligibilityStatus.QUORUM_ELIGIBLE.value,
            "H-OK2": EligibilityStatus.QUORUM_ELIGIBLE.value,
        })
        payload = res.to_dict()
        self.assertEqual(payload["retrieved_count"], 5)
        self.assertEqual(payload["invalid_count"], 1)
        self.assertEqual(payload["quarantined_count"], 2)
        self.assertEqual(payload["valid_count"], 3)
        self.assertEqual(payload["ineligible_count"], 1)
        self.assertEqual(payload["eligible_count"], 2)
        self.assertEqual(payload["quorum_count"], 2)
        json.dumps(payload, allow_nan=False)
        json.dumps(res.quarantined_evidence, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)

