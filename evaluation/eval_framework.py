"""
MEDISPHERE Evaluation Framework.

Provides reproducible evaluation of:
1. Risk classification accuracy (against manually labelled synthetic queries).
2. Gate decision behaviour (ANSWER / CONFLICT / ABSTAIN routing).
3. Retraction exclusion correctness.
4. Legacy vs Tri-State gate comparison.

IMPORTANT DISCLAIMERS:
- All test cases use SYNTHETIC data with manually assigned labels.
- These are unit-level behavioural tests, NOT clinical validation.
- Ground-truth labels are assigned by the researcher for system-testing purposes.
- No real clinical outcomes data is used.
- Thresholds are uncalibrated defaults; real calibration requires annotated clinical datasets.
- Retraction detection covers only cases where the NCBI pubtype field or abstract text
  contains explicit retraction markers — NOT comprehensive Retraction Watch coverage.
"""

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evidence.risk_classifier import classify_query_risk, RiskLevel
from evidence.tri_state_gate import TriStateEvidenceGate, GateDecision
from evidence.verification import verify_evidence


# ---------------------------------------------------------------------------
# Built-in synthetic test cases
# ---------------------------------------------------------------------------

RISK_CLASSIFICATION_TEST_CASES = [
    # --- HIGH risk ---
    {"query": "Emergency management of acute myocardial infarction", "expected_level": "HIGH"},
    {"query": "What is the recommended dosing of warfarin for a patient with atrial fibrillation and suspected heparin-induced thrombocytopenia?", "expected_level": "HIGH"},
    {"query": "Stroke thrombolysis window and alteplase contraindications", "expected_level": "HIGH"},
    {"query": "Emergency anaphylaxis protocol with epinephrine dosing", "expected_level": "HIGH"},
    {"query": "Digoxin toxicity signs and overdose management", "expected_level": "HIGH"},
    {"query": "Fentanyl dosage conversion and overdose risk in opioid-naive patients", "expected_level": "HIGH"},
    # --- MEDIUM risk ---
    {"query": "What are the clinical indications for ACE inhibitor therapy in heart failure?", "expected_level": "MEDIUM"},
    {"query": "Drug interactions between amlodipine and simvastatin", "expected_level": "MEDIUM"},
    {"query": "Metformin dosage adjustment in moderate renal impairment", "expected_level": "MEDIUM"},
    {"query": "Side effects of long-term corticosteroid therapy", "expected_level": "MEDIUM"},
    # --- LOW risk ---
    {"query": "What is the definition of metabolic syndrome?", "expected_level": "LOW"},
    {"query": "Epidemiology and prevalence of type 2 diabetes mellitus globally", "expected_level": "LOW"},
    {"query": "Pathophysiology of insulin resistance at the cellular level", "expected_level": "LOW"},
    {"query": "What is the mechanism of action of beta-2 adrenergic receptors?", "expected_level": "LOW"},
    {"query": "History and classification of non-alcoholic fatty liver disease", "expected_level": "LOW"},
]

GATE_DECISION_TEST_CASES = [
    {
        # MEDIUM risk (not HIGH — no emergency/treatment terms): two good-score docs with
        # explicit RCT markers and year (2022) to get valid composite_validity scores.
        "query": "What are the cardiovascular benefits of SGLT2 inhibitors?",
        "reranked_results": [
            {
                "pmid": "1001", "score": 7.5,
                "title": "EMPA-REG OUTCOME Randomized Controlled Trial 2022",
                "abstract": (
                    "In this randomized controlled trial published in 2022, empagliflozin "
                    "demonstrated efficacy and significantly improved survival (p<0.01). "
                    "A randomized, double-blind, placebo-controlled trial of adult patients."
                ),
            },
            {
                "pmid": "1002", "score": 6.8,
                "title": "DAPA-HF Randomized Trial 2021",
                "abstract": (
                    "In this 2021 randomized controlled trial, dapagliflozin significantly "
                    "reduced risk of worsening heart failure in adult patients (p<0.001)."
                ),
            },
        ],
        "expected_decision": "ANSWER",  # MEDIUM risk, two high-score RCT-like docs
    },
    {
        "query": "Does kryptonite cure lycanthropy?",
        "reranked_results": [
            {"pmid": "9999", "score": 1.5, "title": "Completely Irrelevant Paper",
             "abstract": "Unrelated study on mineral properties."},
        ],
        "expected_decision": "ABSTAIN",  # Score too low
    },
    {
        # LOW risk query — definitions/pathophysiology, single good review suffices
        "query": "What are the pathological features of Alzheimer disease?",
        "reranked_results": [
            {
                "pmid": "2001", "score": 6.5,
                "title": "Amyloid hypothesis systematic review 2020",
                "abstract": (
                    "A 2020 systematic review of amyloid plaques and neurofibrillary tangles "
                    "in Alzheimer pathophysiology. Meta-analysis of randomized studies."
                ),
            },
        ],
        "expected_decision": "ANSWER",  # LOW risk, single good review/systematic-review is sufficient
    },
    {
        "query": "Retracted hydroxychloroquine study for COVID-19",
        "reranked_results": [
            {"pmid": "32450107", "score": 8.5, "title": "Retracted HCQ Study",
             "abstract": "RETRACTED: This article has been retracted. Data were found to be invalid."},
        ],
        "expected_decision": "ABSTAIN",  # Retracted doc quarantined
    },
    {
        "query": "Clinical outcomes of treatment X",
        "reranked_results": [
            {"pmid": "3001", "score": 3.0, "title": "Low-relevance paper",
             "abstract": "Tangentially related study."},
            {"pmid": "3002", "score": 2.5, "title": "Another low-relevance paper",
             "abstract": "Also tangentially related."},
        ],
        "expected_decision": "ABSTAIN",  # Both below score threshold
    },
]

RETRACTION_TEST_CASES = [
    {
        "docs": [
            {"pmid": "111", "score": 9.0, "title": "Retracted Study",
             "abstract": "RETRACTED: This study has been retracted due to data fabrication."},
            {"pmid": "222", "score": 7.0, "title": "Valid Study",
             "abstract": "Legitimate randomized controlled trial showing benefit."},
        ],
        "retracted_pmids": {"111"},
        "expected_quarantined": {"111"},
        "note": "Retracted paper should be quarantined; valid paper should pass",
    },
    {
        "docs": [
            {"pmid": "333", "score": 8.0, "title": "Expression of Concern Study",
             "abstract": "Editorial Expression of Concern: The editors are concerned about the validity of the data."},
        ],
        "retracted_pmids": set(),  # Not NCBI-retracted but has EoC in abstract
        "expected_quarantined": {"333"},
        "note": "Expression of Concern papers should also be quarantined",
    },
]


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    metric_name: str
    total: int
    correct: int
    accuracy: float
    per_class: Dict[str, dict] = field(default_factory=dict)
    failures: List[dict] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "metric": self.metric_name,
            "total": self.total,
            "correct": self.correct,
            "accuracy": round(self.accuracy, 4),
            "per_class": self.per_class,
            "failures": self.failures,
            "notes": self.notes,
        }


class MediSphereEvaluator:
    """
    Reproducible evaluation framework for MEDISPHERE components.

    DISCLAIMER: All evaluations use synthetic test cases with manually assigned
    ground-truth labels. This is NOT clinical validation. These tests verify
    system behaviour and should not be interpreted as clinical performance metrics.
    """

    def __init__(self, results_path: Optional[str] = None):
        self.results_path = results_path or "evaluation/eval_report.json"
        self.gate = TriStateEvidenceGate()
        self._results: List[dict] = []

    # ------------------------------------------------------------------
    # Risk classification accuracy
    # ------------------------------------------------------------------

    def evaluate_risk_classification(
        self, test_cases: Optional[List[dict]] = None
    ) -> EvaluationResult:
        """
        Evaluate risk classification accuracy against labelled test cases.

        Args:
            test_cases: List of {"query": str, "expected_level": "HIGH"|"MEDIUM"|"LOW"}.
                        Defaults to built-in RISK_CLASSIFICATION_TEST_CASES.

        Returns:
            EvaluationResult with accuracy and per-class breakdown.

        Note: Ground-truth labels are manually assigned synthetic labels.
        """
        cases = test_cases or RISK_CLASSIFICATION_TEST_CASES
        correct = 0
        per_class: Dict[str, dict] = {
            "HIGH": {"tp": 0, "fp": 0, "fn": 0},
            "MEDIUM": {"tp": 0, "fp": 0, "fn": 0},
            "LOW": {"tp": 0, "fp": 0, "fn": 0},
        }
        failures = []

        for case in cases:
            query = case["query"]
            expected = case["expected_level"]
            assessment = classify_query_risk(query)
            predicted = assessment.level.value

            if predicted == expected:
                correct += 1
                per_class[expected]["tp"] += 1
            else:
                per_class[expected]["fn"] += 1
                per_class[predicted]["fp"] += 1
                failures.append({
                    "query": query,
                    "expected": expected,
                    "predicted": predicted,
                    "rationale": assessment.rationale,
                })

        # Precision / recall per class
        for cls in per_class:
            tp = per_class[cls]["tp"]
            fp = per_class[cls]["fp"]
            fn = per_class[cls]["fn"]
            per_class[cls]["precision"] = tp / (tp + fp) if (tp + fp) > 0 else None
            per_class[cls]["recall"] = tp / (tp + fn) if (tp + fn) > 0 else None

        return EvaluationResult(
            metric_name="risk_classification_accuracy",
            total=len(cases),
            correct=correct,
            accuracy=correct / len(cases) if cases else 0.0,
            per_class=per_class,
            failures=failures,
            notes=[
                "Synthetic test cases with manually assigned labels.",
                "NOT clinical validation. Labels assigned for system testing only.",
            ],
        )

    # ------------------------------------------------------------------
    # Gate decision accuracy
    # ------------------------------------------------------------------

    def evaluate_gate_decisions(
        self, test_cases: Optional[List[dict]] = None
    ) -> EvaluationResult:
        """
        Evaluate tri-state gate decision routing against expected decisions.

        Args:
            test_cases: List of {"query": str, "reranked_results": list, "expected_decision": str}.
                        Defaults to built-in GATE_DECISION_TEST_CASES.

        Returns:
            EvaluationResult with accuracy and decision distribution.
        """
        cases = test_cases or GATE_DECISION_TEST_CASES
        correct = 0
        decision_counts = {"ANSWER": 0, "CONFLICT": 0, "ABSTAIN": 0}
        failures = []

        for case in cases:
            query = case["query"]
            docs = case["reranked_results"]
            expected = case["expected_decision"]

            gate_result = self.gate.evaluate(query, docs)
            predicted = gate_result.decision.value
            decision_counts[predicted] = decision_counts.get(predicted, 0) + 1

            if predicted == expected:
                correct += 1
            else:
                failures.append({
                    "query": query,
                    "expected": expected,
                    "predicted": predicted,
                    "reason": gate_result.reason,
                })

        total = len(cases)
        abstention_rate = decision_counts.get("ABSTAIN", 0) / total if total > 0 else 0.0
        conflict_rate = decision_counts.get("CONFLICT", 0) / total if total > 0 else 0.0

        return EvaluationResult(
            metric_name="gate_decision_accuracy",
            total=total,
            correct=correct,
            accuracy=correct / total if total > 0 else 0.0,
            per_class={
                "decision_distribution": decision_counts,
                "abstention_rate": round(abstention_rate, 4),
                "conflict_rate": round(conflict_rate, 4),
            },
            failures=failures,
            notes=[
                "Synthetic test cases. Expected decisions manually assigned.",
                "NOT clinical validation.",
            ],
        )

    # ------------------------------------------------------------------
    # Retraction exclusion
    # ------------------------------------------------------------------

    def evaluate_retraction_exclusion(
        self, test_cases: Optional[List[dict]] = None
    ) -> EvaluationResult:
        """
        Evaluate whether retracted papers are correctly quarantined by the gate.

        Returns:
            EvaluationResult with quarantine precision/recall.

        Limitation: Only tests retraction detection from abstract text markers
        and NCBI pubtype. Does NOT cover Retraction Watch or PubMed XML CommentsCorrections.
        """
        cases = test_cases or RETRACTION_TEST_CASES
        total_retracted = 0
        correctly_quarantined = 0
        failures = []

        for case in cases:
            docs = case["docs"]
            expected_quarantined = case["expected_quarantined"]
            gate_result = self.gate.evaluate("test query for retraction check", docs)

            quarantined_pmids = {
                str(d.get("pmid", "")) for d in gate_result.quarantined_evidence
            }

            for pmid in expected_quarantined:
                total_retracted += 1
                if pmid in quarantined_pmids:
                    correctly_quarantined += 1
                else:
                    failures.append({
                        "pmid": pmid,
                        "note": case.get("note", ""),
                        "quarantined_pmids": list(quarantined_pmids),
                    })

        recall = correctly_quarantined / total_retracted if total_retracted > 0 else 0.0

        return EvaluationResult(
            metric_name="retraction_exclusion_recall",
            total=total_retracted,
            correct=correctly_quarantined,
            accuracy=recall,
            failures=failures,
            notes=[
                "Retraction recall: fraction of known-retracted/EoC papers quarantined.",
                "Only covers abstract-text retraction markers and NCBI pubtype field.",
                "NOT comprehensive: Retraction Watch and PubMed XML CommentsCorrections NOT implemented.",
            ],
        )

    # ------------------------------------------------------------------
    # Legacy vs Tri-State comparison
    # ------------------------------------------------------------------

    def compare_legacy_vs_tristate(
        self, test_cases: Optional[List[dict]] = None
    ) -> dict:
        """
        Run both the legacy binary gate and new tri-state gate on the same test cases.
        Returns agreement rate and counts of divergence types.

        Uses GATE_DECISION_TEST_CASES by default.
        """
        cases = test_cases or GATE_DECISION_TEST_CASES
        total = len(cases)
        agreed = 0
        conflict_caught = 0
        safety_enhanced = 0
        sensitivity_improved = 0
        rows = []

        for case in cases:
            query = case["query"]
            docs = case["reranked_results"]

            comparison = self.gate.shadow_compare(query, docs)
            legacy = comparison["legacy_decision"]
            new = comparison["new_decision"]
            agrees = comparison["agrees"]

            if agrees:
                agreed += 1
            elif legacy == "ACCEPT" and new == "CONFLICT":
                conflict_caught += 1
            elif legacy == "ACCEPT" and new == "ABSTAIN":
                safety_enhanced += 1
            elif legacy == "ABSTAIN" and new == "ANSWER":
                sensitivity_improved += 1

            rows.append({
                "query": query[:80],
                "legacy": legacy,
                "new": new,
                "agrees": agrees,
                "divergence": comparison["divergence_type"],
            })

        return {
            "metric": "legacy_vs_tristate_comparison",
            "total": total,
            "agreement_rate": round(agreed / total, 4) if total > 0 else 0.0,
            "conflict_caught_by_new_gate": conflict_caught,
            "safety_enhanced_abstentions": safety_enhanced,
            "sensitivity_improved_answers": sensitivity_improved,
            "rows": rows,
            "notes": [
                "Synthetic test cases only.",
                "These counts reflect system behaviour, not clinical safety improvements.",
            ],
        }

    # ------------------------------------------------------------------
    # Full report
    # ------------------------------------------------------------------

    def generate_report(self, output_path: Optional[str] = None) -> dict:
        """
        Run all evaluations and save results to JSON.

        Returns a summary dict. Full results saved to output_path.

        DISCLAIMER: All results are from synthetic test cases.
        Do not interpret these as clinical performance metrics.
        """
        path = output_path or self.results_path

        risk_result = self.evaluate_risk_classification()
        gate_result = self.evaluate_gate_decisions()
        retraction_result = self.evaluate_retraction_exclusion()
        comparison = self.compare_legacy_vs_tristate()

        report = {
            "disclaimer": (
                "All evaluations use synthetic test cases with manually assigned labels. "
                "This is NOT clinical validation. These results reflect system behaviour only."
            ),
            "risk_classification": risk_result.to_dict(),
            "gate_decisions": gate_result.to_dict(),
            "retraction_exclusion": retraction_result.to_dict(),
            "legacy_vs_tristate": comparison,
        }

        # Ensure output directory exists
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        summary = {
            "risk_classification_accuracy": risk_result.accuracy,
            "gate_decision_accuracy": gate_result.accuracy,
            "retraction_exclusion_recall": retraction_result.accuracy,
            "legacy_vs_tristate_agreement_rate": comparison["agreement_rate"],
            "report_saved_to": path,
        }
        return summary


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("MEDISPHERE — Evaluation Framework")
    print("=" * 70)
    print()
    print("DISCLAIMER: All test cases are synthetic with manually assigned labels.")
    print("These results are NOT clinical validation.")
    print()

    evaluator = MediSphereEvaluator(results_path="evaluation/eval_report.json")

    print("1. Risk Classification Accuracy...")
    r1 = evaluator.evaluate_risk_classification()
    print(f"   {r1.correct}/{r1.total} correct — Accuracy: {r1.accuracy:.1%}")
    if r1.failures:
        print(f"   Failures ({len(r1.failures)}):")
        for f in r1.failures:
            print(f"     Q: {f['query'][:70]}")
            print(f"        Expected={f['expected']} | Predicted={f['predicted']}")
    print()

    print("2. Gate Decision Accuracy...")
    r2 = evaluator.evaluate_gate_decisions()
    print(f"   {r2.correct}/{r2.total} correct — Accuracy: {r2.accuracy:.1%}")
    dist = r2.per_class.get("decision_distribution", {})
    print(f"   Distribution: {dist}")
    if r2.failures:
        print(f"   Failures ({len(r2.failures)}):")
        for f in r2.failures:
            print(f"     Q: {f['query'][:60]} | Expected={f['expected']} | Got={f['predicted']}")
    print()

    print("3. Retraction Exclusion Recall...")
    r3 = evaluator.evaluate_retraction_exclusion()
    print(f"   {r3.correct}/{r3.total} correctly quarantined — Recall: {r3.accuracy:.1%}")
    if r3.failures:
        print(f"   Missed: {r3.failures}")
    print()

    print("4. Legacy vs Tri-State Gate Comparison...")
    r4 = evaluator.compare_legacy_vs_tristate()
    print(f"   Agreement rate: {r4['agreement_rate']:.1%}")
    print(f"   Conflicts caught by new gate: {r4['conflict_caught_by_new_gate']}")
    print(f"   Safety-enhanced abstentions: {r4['safety_enhanced_abstentions']}")
    print(f"   Sensitivity-improved answers: {r4['sensitivity_improved_answers']}")
    print()

    summary = evaluator.generate_report()
    print(f"Full report saved to: {summary['report_saved_to']}")
    print()
    print("=" * 70)
    print("Evaluation complete.")
    print("All results are from synthetic test cases — not clinical performance.")
    print("=" * 70)
