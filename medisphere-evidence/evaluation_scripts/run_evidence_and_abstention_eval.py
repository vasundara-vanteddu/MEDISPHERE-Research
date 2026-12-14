"""
Reproducible Evidence Sufficiency, Eligibility, Applicability, and Abstention
Evaluation Script for medisphere-evidence.

Clearly separates:
  1. Researcher-defined synthetic benchmark (`run_expanded_benchmark`, 41 scenarios).
  2. Optional human-annotated pooled PubMed relevance dataset (`batch5.csv`, 20 queries / 100 docs).

Usage:
  python evaluation_scripts/run_evidence_and_abstention_eval.py
  python evaluation_scripts/run_evidence_and_abstention_eval.py --human-batch5-csv ../experiments/relevance_threshold_100_doc_labels_batch5.csv
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from medisphere_evidence.config import GateConfig, ScoreScale, ValidityConfig
from medisphere_evidence.evaluation.benchmark import run_expanded_benchmark
from medisphere_evidence.evaluation.metrics import compute_classification_metrics, compute_gate_metrics
from medisphere_evidence.evaluation.runner import _check_json_finite
from medisphere_evidence.gate import TriStateEvidenceGate
from medisphere_evidence.schemas import EvidenceItem


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def evaluate_human_batch5_sufficiency_and_abstention(
    csv_path: Path,
    *,
    allow_uncalibrated_high_risk: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate TriStateEvidenceGate on the 20 human-labeled PubMed queries
    (`relevance_threshold_100_doc_labels_batch5.csv`).

    Important methodological boundary:
    The CSV annotations mark topical relevance (`Relevant`, `Partially Relevant`,
    `Irrelevant`), NOT retraction or formal clinical sufficiency. We construct an
    explicit binary topical-sufficiency proxy (`>=2 Relevant` for MEDIUM/HIGH,
    `>=1 Relevant` for LOW) strictly as an exploratory diagnostic alongside full
    eligibility/applicability/reason-code telemetry.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            grouped[str(row["query_id"])].append(dict(row))

    gate = TriStateEvidenceGate(
        config=GateConfig(
            validity=ValidityConfig(reference_year=2026),
            allow_uncalibrated_high_risk=allow_uncalibrated_high_risk,
        )
    )

    rows_out: List[Dict[str, Any]] = []
    proxy_truth: List[str] = []
    gate_pred_binary: List[str] = []
    gate_decisions: List[str] = []
    legacy_decisions: List[str] = []
    elig_totals: Counter = Counter()

    for qid, rows in grouped.items():
        query = rows[0]["query"]
        items = [
            EvidenceItem(
                source_id=str(r["pmid"]).strip(),
                title=r["title"],
                text=r["abstract"],
                score=float(r["score"]),
                source_type="pubmed",
                score_scale=ScoreScale.CROSS_ENCODER_LOGIT.value,
                metadata={"pmid": str(r["pmid"]).strip()},
            )
            for r in rows
        ]
        res = gate.evaluate(query, items)
        legacy_acc = gate.evaluate_legacy_baseline(items)

        rel_cnt = sum(1 for r in rows if r["relevance_label"] == "Relevant")
        part_cnt = sum(1 for r in rows if r["relevance_label"] == "Partially Relevant")
        min_req = 1 if res.risk_level.value == "LOW" else 2
        human_proxy_label = "SUFFICIENT_TOPICAL" if rel_cnt >= min_req else "ABSTAIN"
        gate_bin = "ABSTAIN" if res.decision.value == "ABSTAIN" else "SUFFICIENT_TOPICAL"

        proxy_truth.append(human_proxy_label)
        gate_pred_binary.append(gate_bin)
        gate_decisions.append(res.decision.value)
        legacy_decisions.append("ACCEPT" if legacy_acc else "ABSTAIN")

        for rec in res.eligibility_records:
            elig_totals[rec.get("status", "UNKNOWN")] += 1

        rows_out.append({
            "query_id": qid,
            "query": query,
            "risk_level": res.risk_level.value,
            "relevant_count": rel_cnt,
            "partially_relevant_count": part_cnt,
            "human_topical_proxy": human_proxy_label,
            "gate_decision": res.decision.value,
            "legacy_decision": "ACCEPT" if legacy_acc else "ABSTAIN",
            "verified_count": len(res.verified_evidence),
            "quarantined_count": len(res.quarantined_evidence),
            "ineligible_count": len(res.ineligible_evidence),
            "reason_codes": [rc.value for rc in res.reason_codes],
        })

    abst_cls = compute_classification_metrics(
        proxy_truth, gate_pred_binary, labels=["SUFFICIENT_TOPICAL", "ABSTAIN"]
    )
    return {
        "evaluation_type": "human_annotated_evidence_and_abstention",
        "dataset_metadata": {
            "dataset_name": Path(csv_path).name,
            "is_synthetic": False,
            "query_count": len(grouped),
            "document_count": sum(len(v) for v in grouped.values()),
            "allow_uncalibrated_high_risk": allow_uncalibrated_high_risk,
        },
        "methodology_disclaimer": (
            "Human CSV labels judge topical relevance ONLY, not clinical outcome validity or retraction. "
            "Proxy ground truth compares gate ANSWER/CONFLICT vs ABSTAIN against human Relevant-doc quorum; "
            "HIGH-risk queries abstain under strict default contract policy unless calibrated ScoreContract is provided."
        ),
        "gate_decision_counts": dict(Counter(gate_decisions)),
        "legacy_decision_counts": dict(Counter(legacy_decisions)),
        "eligibility_status_counts": dict(elig_totals),
        "topical_proxy_classification": abst_cls,
        "per_query": rows_out,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible evidence verification & abstention evaluation.")
    parser.add_argument("--human-batch5-csv", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=PACKAGE_ROOT / "benchmarks" / "evidence_abstention_eval_report.json")
    args = parser.parse_args(argv)

    synthetic_report = run_expanded_benchmark(include_ablations=True)
    dm = synthetic_report["aggregate_metrics"]["decision_metrics"]
    abstention_summary = {
        "answer_acceptance_recall": dm["per_class"]["ANSWER"]["recall"],
        "correct_abstention_recall": dm["per_class"]["ABSTAIN"]["recall"],
        "unnecessary_abstention_rate": dm["unnecessary_abstention_rate"],
        "failure_to_abstain_on_abstain_cases": dm["unsupported_answer_rate"],
        "false_acceptance_rate_over_non_answer": dm["false_acceptance_rate"],
    }

    bundle: Dict[str, Any] = {
        "synthetic_benchmark_summary": {
            "metadata": synthetic_report["benchmark_metadata"],
            "decision_metrics": dm,
            "abstention_summary": abstention_summary,
            "conflict_metrics": synthetic_report["aggregate_metrics"]["conflict_metrics"],
            "quarantine_metrics": synthetic_report["aggregate_metrics"]["quarantine_metrics"],
            "applicability_exclusion_metrics": synthetic_report["aggregate_metrics"]["applicability_exclusion_metrics"],
            "eligibility_invariant_rate": synthetic_report["aggregate_metrics"]["eligibility_invariant_rate"],
            "risk_rationale_consistency_rate": synthetic_report["aggregate_metrics"]["risk_rationale_consistency_rate"],
            "per_category_breakdown": synthetic_report["per_category_breakdown"],
            "ablation_study": synthetic_report["ablation_study"],
        },
        "synthetic_disclaimers": synthetic_report["scientific_disclaimers"],
    }

    if args.human_batch5_csv is not None:
        bundle["human_annotated_batch5_default_policy"] = evaluate_human_batch5_sufficiency_and_abstention(
            args.human_batch5_csv, allow_uncalibrated_high_risk=False
        )
        bundle["human_annotated_batch5_logit_mode"] = evaluate_human_batch5_sufficiency_and_abstention(
            args.human_batch5_csv, allow_uncalibrated_high_risk=True
        )

    _check_json_finite(bundle, "evidence_abstention_eval_report")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved evidence & abstention evaluation report to {args.output}")
    print(
        f"[SYNTHETIC 41 cases] Accuracy={dm['accuracy']} | FAR={dm['false_acceptance_rate']} | "
        f"Conflict F1={synthetic_report['aggregate_metrics']['conflict_metrics']['conflict_f1']} | "
        f"Invariants={synthetic_report['aggregate_metrics']['eligibility_invariant_rate']}"
    )
    if "human_annotated_batch5_logit_mode" in bundle:
        hl = bundle["human_annotated_batch5_logit_mode"]
        print(
            f"[HUMAN-BATCH5 logit mode] Decisions={hl['gate_decision_counts']} | "
            f"ProxyAcc={hl['topical_proxy_classification']['accuracy']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
