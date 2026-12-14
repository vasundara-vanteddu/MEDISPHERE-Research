"""
Phase 9 tests: Risk Downgrade Rationale Honesty (P1-E).

Verifies:
- Genuinely matched risk terms and source context are accurately reported.
- Configured but unmatched terms never appear in matched_* or rationale.
- Contextual LOW signals are distinguished from direct HIGH/MEDIUM risk triggers.
- Genuine risk downgrades identify initial tier, final tier, policy rule, and matched terms.
- Non-downgraded assessments report initial == final, downgraded=False, and never imply downgrade.
- Empty or unrecognized queries mark is_uncertain=True with honest uncertainty rationale.
- Gate diagnostics, traces, reason codes, UncertaintyInfo, and strict JSON agree while
  preserving HIGH-risk fail-closed behavior and host wrapper compatibility.
"""

import importlib.util
import json
from pathlib import Path
import unittest

from medisphere_evidence import (
    EvidenceItem,
    GateDecision,
    ReasonCode,
    RiskLevel,
    RuleBasedRiskClassifier,
    TriStateEvidenceGate,
)


class TestPhase9RiskRationaleHonesty(unittest.TestCase):
    def test_matched_high_term_rationale_and_unmatched_terms_absent(self):
        clf = RuleBasedRiskClassifier()
        query = "Emergency treatment protocol for acute ischemic stroke"
        res = clf.classify(query)
        self.assertEqual(res.level, RiskLevel.HIGH)
        self.assertEqual(res.initial_level, RiskLevel.HIGH)
        self.assertFalse(res.downgraded)
        self.assertIsNone(res.downgrade_reason)
        self.assertFalse(res.is_uncertain)
        self.assertNotIn("downgrad", res.rationale.lower())
        # Matched terms present in query and match_evidence
        for term in res.matched_high:
            self.assertIn(term.lower(), query.lower())
        for ev in res.match_evidence:
            s, e = ev["span"]
            self.assertEqual(query[s:e].lower(), ev["term"].lower())
        # Configured but unmatched HIGH terms must never appear
        for unmatched in ("warfarin", "digoxin", "sepsis", "anaphylaxis"):
            self.assertNotIn(unmatched, [m.lower() for m in res.matched_high])
            self.assertNotIn(unmatched, res.rationale.lower())

    def test_contextual_signals_distinguished_from_direct_triggers_no_downgrade(self):
        clf = RuleBasedRiskClassifier(enforce_high_threshold=False)
        query = "What is the pathophysiology of acute myocardial infarction?"
        res = clf.classify(query)
        self.assertEqual(res.initial_level, RiskLevel.HIGH)
        self.assertEqual(res.level, RiskLevel.HIGH)
        self.assertFalse(res.downgraded)
        self.assertIn("myocardial infarction", [m.lower() for m in res.matched_high])
        self.assertEqual(res.matched_medium, [])
        self.assertTrue(len(res.contextual_signals) >= 1)
        roles = {ev["term"].lower(): ev["role"] for ev in res.match_evidence}
        self.assertEqual(roles["myocardial infarction"], "direct_risk_indicator")
        self.assertEqual(roles["pathophysiology"], "contextual_signal")
        self.assertNotIn("downgrad", res.rationale.lower())
        self.assertNotIn("diagnosis/management", res.rationale.lower())

    def test_genuine_high_to_medium_downgrade_reports_truthful_initial_final_and_rule(self):
        clf = RuleBasedRiskClassifier(enforce_high_threshold=True)
        query = "What is the pathophysiology of acute myocardial infarction?"
        res = clf.classify(query)
        self.assertEqual(res.initial_level, RiskLevel.HIGH)
        self.assertEqual(res.level, RiskLevel.MEDIUM)
        self.assertTrue(res.downgraded)
        self.assertIsNotNone(res.downgrade_reason)
        self.assertIn("enforce_high_threshold", res.downgrade_reason)
        self.assertIn("high", res.rationale.lower())
        self.assertIn("medium", res.rationale.lower())
        self.assertIn("myocardial infarction", res.rationale.lower())
        self.assertIn("critical clinical indicators", res.rationale.lower())
        self.assertNotIn("due to matched clinical diagnosis/management terms", res.rationale.lower())

    def test_medium_to_low_downgrade_reports_matched_medium_and_offsetting_low(self):
        clf = RuleBasedRiskClassifier()
        query = "What is the etiology and definition of asthma?"
        res = clf.classify(query)
        self.assertEqual(res.initial_level, RiskLevel.MEDIUM)
        self.assertEqual(res.level, RiskLevel.LOW)
        self.assertTrue(res.downgraded)
        self.assertIn("asthma", [m.lower() for m in res.matched_medium])
        self.assertIn("asthma", res.rationale.lower())
        self.assertIn("medium", res.rationale.lower())
        self.assertIn("low", res.rationale.lower())
        self.assertIsNotNone(res.downgrade_reason)

    def test_missing_and_ambiguous_queries_report_uncertainty_without_fabricating(self):
        clf = RuleBasedRiskClassifier()
        for q in ("", "   ", "Explain general cellular structures in biology"):
            res = clf.classify(q)
            self.assertEqual(res.level, RiskLevel.LOW)
            self.assertEqual(res.initial_level, RiskLevel.LOW)
            self.assertFalse(res.downgraded)
            self.assertTrue(res.is_uncertain)
            self.assertIn("uncertain", res.rationale.lower())
            self.assertNotIn("downgrad", res.rationale.lower())

    def test_gate_diagnostics_preserve_fail_closed_behavior_and_agree_on_downgrade(self):
        # Default HIGH-risk fail-closed behavior unchanged
        default_gate = TriStateEvidenceGate()
        high_res = default_gate.evaluate(
            "What is the pathophysiology of acute myocardial infarction?",
            [
                EvidenceItem(source_id="H1", title="AMI RCT 1", text="Randomized controlled trial in adults improved survival.", score=9.5, metadata={"year": 2025, "study_type": "rct"}),
                EvidenceItem(source_id="H2", title="AMI RCT 2", text="Randomized controlled trial in adults reduced mortality.", score=9.2, metadata={"year": 2025, "study_type": "rct"}),
            ],
        )
        self.assertEqual(high_res.risk_level, RiskLevel.HIGH)
        self.assertEqual(high_res.decision, GateDecision.ABSTAIN)
        self.assertNotIn(ReasonCode.RISK_TIER_DOWNGRADED, high_res.reason_codes)

        # Downgraded classifier propagates initial/final/downgrade_reason across result, trace, uncertainty
        down_gate = TriStateEvidenceGate(
            risk_classifier=RuleBasedRiskClassifier(enforce_high_threshold=True),
        )
        down_res = down_gate.evaluate(
            "What is the pathophysiology of acute myocardial infarction?",
            [
                EvidenceItem(source_id="D1", title="AMI RCT 1", text="Randomized controlled trial in adults significantly improved survival.", score=9.5, metadata={"year": 2025, "study_type": "rct"}),
                EvidenceItem(source_id="D2", title="AMI RCT 2", text="Randomized controlled trial in adults reduced mortality.", score=9.2, metadata={"year": 2025, "study_type": "rct"}),
            ],
        )
        self.assertEqual(down_res.risk_level, RiskLevel.MEDIUM)
        self.assertEqual(down_res.risk_assessment.initial_level, RiskLevel.HIGH)
        self.assertTrue(down_res.risk_assessment.downgraded)
        self.assertIn(ReasonCode.MEDIUM_RISK_QUERY, down_res.reason_codes)
        self.assertIn(ReasonCode.RISK_TIER_DOWNGRADED, down_res.reason_codes)
        self.assertEqual(down_res.uncertainty.risk_initial_level, "HIGH")
        self.assertEqual(down_res.uncertainty.risk_final_level, "MEDIUM")
        self.assertTrue(down_res.uncertainty.risk_downgraded)
        self.assertIsNotNone(down_res.uncertainty.risk_downgrade_reason)
        risk_step = next(s for s in down_res.trace if s.stage == "risk_classification")
        self.assertEqual(risk_step.details["initial_level"], "HIGH")
        self.assertEqual(risk_step.details["final_level"], "MEDIUM")
        self.assertTrue(risk_step.details["downgraded"])
        self.assertEqual(risk_step.details["matched_high"], ["myocardial infarction"])
        payload = down_res.to_dict()
        self.assertEqual(payload["risk_assessment"]["initial_level"], "HIGH")
        self.assertEqual(payload["risk_assessment"]["level"], "MEDIUM")
        self.assertTrue(payload["risk_assessment"]["downgraded"])
        json.dumps(payload, allow_nan=False)

    def test_host_wrapper_risk_classifier_exposes_honest_downgrade_fields(self):
        wrapper_path = Path(__file__).resolve().parents[2] / "evidence" / "risk_classifier.py"
        if not wrapper_path.exists():
            self.skipTest("Host evidence/risk_classifier.py not present")
        spec = importlib.util.spec_from_file_location("host_risk_classifier", str(wrapper_path))
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)

        clf = mod.RuleBasedRiskClassifier(enforce_high_threshold=True)
        res = clf.classify("What is the pathophysiology of acute myocardial infarction?")
        self.assertEqual(res.level.value, "MEDIUM")
        self.assertEqual(res.initial_level.value, "HIGH")
        self.assertTrue(res.downgraded)
        self.assertIn("enforce_high_threshold", res.downgrade_reason)


if __name__ == "__main__":
    unittest.main(verbosity=2)
