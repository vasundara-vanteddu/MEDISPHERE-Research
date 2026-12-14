"""
Standalone Evaluation Runner for medisphere-evidence.

Accepts externally supplied test cases and produces reproducible, schema-validated
metric summaries without hardcoding corpus or repository paths.

NOTE: Outputs reflect software behavior on caller-supplied benchmarks ONLY and
never constitute clinical validation.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from medisphere_evidence.evaluation.metrics import (
    GATE_DECISION_LABELS,
    _validate_finite_float,
    compute_aurc,
    compute_classification_metrics,
    compute_gate_metrics,
    compute_risk_coverage_curve,
)
from medisphere_evidence.gate import TriStateEvidenceGate
from medisphere_evidence.interfaces import RiskClassifier
from medisphere_evidence.risk import RuleBasedRiskClassifier

VALID_RISK_LEVELS = ("HIGH", "MEDIUM", "LOW")


def _check_json_finite(obj: Any, path: str = "report") -> Any:
    """Recursively verify zero NaN/Inf floats exist prior to strict JSON serialization."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _check_json_finite(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_check_json_finite(v, f"{path}[{idx}]") for idx, v in enumerate(obj)]
    return obj


@dataclass
class EvaluationResult:
    metric_name: str
    total: int
    correct: int
    accuracy: Optional[float]
    per_class: Dict[str, Any] = field(default_factory=dict)
    failures: List[dict] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    risk_tier_metrics: Dict[str, Any] = field(default_factory=dict)
    counts: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        acc_out: Optional[float]
        if self.accuracy is None:
            acc_out = None
        else:
            acc_val = _validate_finite_float(self.accuracy, field_name="EvaluationResult.accuracy")
            acc_out = round(acc_val, 4)

        out: Dict[str, Any] = {
            "metric": self.metric_name,
            "total": self.total,
            "correct": self.correct,
            "accuracy": acc_out,
            "per_class": _check_json_finite(self.per_class, "per_class"),
            "failures": _check_json_finite(self.failures, "failures"),
            "notes": list(self.notes),
        }
        if self.warnings:
            out["warnings"] = list(self.warnings)
        if self.risk_tier_metrics:
            out["risk_tier_metrics"] = _check_json_finite(self.risk_tier_metrics, "risk_tier_metrics")
        if self.counts:
            out["counts"] = _check_json_finite(self.counts, "counts")
        if self.extra:
            out.update(_check_json_finite(self.extra, "extra"))
        return out


class EvidenceEvaluator:
    """
    Dataset-agnostic evaluation harness for MEDISPHERE evidence verification.
    """

    def __init__(
        self,
        gate: Optional[TriStateEvidenceGate] = None,
        risk_classifier: Optional[RiskClassifier] = None,
    ):
        self.gate = gate or TriStateEvidenceGate()
        self.risk_classifier = risk_classifier or RuleBasedRiskClassifier()

    @staticmethod
    def _inspect_cases(
        test_cases: Sequence[Mapping[str, Any]],
        *,
        required_label_key: Optional[str],
        allowed_labels: Optional[Sequence[str]],
        strict: bool,
    ) -> Tuple[List[Tuple[int, str, Mapping[str, Any]]], List[dict], Dict[str, Any]]:
        seen_ids: Dict[str, int] = {}
        duplicate_ids: List[str] = []
        valid_cases: List[Tuple[int, str, Mapping[str, Any]]] = []
        invalid_records: List[dict] = []
        allowed_set = set(allowed_labels) if allowed_labels is not None else None

        for idx, case in enumerate(test_cases):
            if not isinstance(case, Mapping):
                msg = f"Case at index {idx} is not a mapping."
                if strict:
                    raise ValueError(msg)
                invalid_records.append({"index": idx, "case_id": None, "status": "invalid_case", "reason": msg})
                continue

            raw_id = case.get("case_id") if "case_id" in case else case.get("id")
            explicit_id = str(raw_id) if raw_id is not None else None
            effective_id = explicit_id if explicit_id is not None else f"case_{idx}"
            if explicit_id is not None:
                if explicit_id in seen_ids:
                    duplicate_ids.append(explicit_id)
                    msg = f"Duplicate case_id {explicit_id!r} (first seen at index {seen_ids[explicit_id]})."
                    if strict:
                        raise ValueError(msg)
                    invalid_records.append({
                        "index": idx,
                        "case_id": explicit_id,
                        "status": "duplicate_case_id",
                        "reason": msg,
                    })
                    continue
                seen_ids[explicit_id] = idx

            if required_label_key is not None:
                query = case.get("query")
                if not isinstance(query, str):
                    msg = f"Case {effective_id!r} missing valid string 'query'."
                    if strict:
                        raise ValueError(msg)
                    invalid_records.append({
                        "index": idx,
                        "case_id": effective_id,
                        "status": "invalid_case",
                        "reason": msg,
                    })
                    continue
                exp = case.get(required_label_key)
                if not isinstance(exp, str) or (allowed_set is not None and exp not in allowed_set):
                    msg = (
                        f"Case {effective_id!r} has invalid {required_label_key}={exp!r}; "
                        f"expected one of {sorted(allowed_set) if allowed_set else 'non-empty str'}."
                    )
                    if strict:
                        raise ValueError(msg)
                    invalid_records.append({
                        "index": idx,
                        "case_id": effective_id,
                        "status": "invalid_case",
                        "reason": msg,
                    })
                    continue

            valid_cases.append((idx, effective_id, case))

        counts: Dict[str, Any] = {
            "submitted": len(test_cases),
            "invalid": len(invalid_records),
            "duplicate_ids": sorted(set(duplicate_ids)),
        }
        return valid_cases, invalid_records, counts

    def evaluate_risk_classification(
        self,
        test_cases: Sequence[Mapping[str, Any]],
        *,
        strict: bool = False,
    ) -> EvaluationResult:
        valid_cases, failures, counts = self._inspect_cases(
            test_cases,
            required_label_key="expected_level",
            allowed_labels=VALID_RISK_LEVELS,
            strict=strict,
        )
        y_true: List[str] = []
        y_pred: List[str] = []
        failed_count = 0

        for idx, cid, case in valid_cases:
            query = case["query"]
            expected = case["expected_level"]
            try:
                assessment = self.risk_classifier.classify(query)
                predicted = assessment.level.value
            except Exception as exc:
                if strict:
                    raise
                failed_count += 1
                failures.append({
                    "index": idx,
                    "case_id": cid,
                    "query": query,
                    "status": "evaluation_error",
                    "reason": f"{type(exc).__name__}: {exc}",
                })
                continue

            y_true.append(expected)
            y_pred.append(predicted)
            if predicted != expected:
                failures.append({
                    "index": idx,
                    "case_id": cid,
                    "query": query,
                    "expected": expected,
                    "predicted": predicted,
                    "rationale": assessment.rationale,
                })

        summary = compute_classification_metrics(y_true, y_pred, labels=VALID_RISK_LEVELS)
        counts["invalid"] = counts["invalid"] + invalid_conf_count
        counts.update({
            "evaluated": len(y_true),
            "failed": failed_count,
            "excluded": counts["invalid"] + failed_count,
        })
        warnings: List[str] = []
        if counts["excluded"] > 0:
            warnings.append(
                f"Excluded {counts['excluded']} of {counts['submitted']} submitted cases "
                f"({counts['invalid']} invalid, {failed_count} failed); see counts and failures."
            )
        if counts["evaluated"] < 20:
            warnings.append(
                f"Small evaluation set (n={counts['evaluated']}); metrics have high variance."
            )
        return EvaluationResult(
            metric_name="risk_classification_accuracy",
            total=summary["total"],
            correct=summary["correct"],
            accuracy=summary["accuracy"],
            per_class=summary["per_class"],
            failures=failures,
            notes=["User-supplied evaluation dataset; NOT clinical validation."],
            warnings=warnings,
            counts=counts,
        )

    def evaluate_gate_decisions(
        self,
        test_cases: Sequence[Mapping[str, Any]],
        *,
        strict: bool = False,
    ) -> EvaluationResult:
        valid_cases, failures, counts = self._inspect_cases(
            test_cases,
            required_label_key="expected_decision",
            allowed_labels=GATE_DECISION_LABELS,
            strict=strict,
        )
        y_true: List[str] = []
        y_pred: List[str] = []
        unbounded_validities: List[float] = []
        explicit_confidences: List[Optional[float]] = []
        by_tier: Dict[str, Dict[str, List[str]]] = {
            lvl: {"y_true": [], "y_pred": []} for lvl in VALID_RISK_LEVELS
        }
        invalid_conf_count = 0
        failed_count = 0

        for idx, cid, case in valid_cases:
            query = case["query"]
            docs = case["evidence"] if "evidence" in case else case.get("reranked_results", [])
            if docs is None:
                docs = []
            expected = case["expected_decision"]

            conf_val: Optional[float] = None
            if "confidence" in case and case["confidence"] is not None:
                try:
                    conf_val = _validate_finite_float(
                        case["confidence"], field_name=f"cases[{idx}].confidence"
                    )
                    if conf_val < 0.0 or conf_val > 1.0:
                        raise ValueError(
                            f"cases[{idx}].confidence={conf_val} must lie within [0.0, 1.0]."
                        )
                except ValueError as exc:
                    if strict:
                        raise
                    invalid_conf_count += 1
                    failures.append({
                        "index": idx,
                        "case_id": cid,
                        "query": query,
                        "status": "invalid_case",
                        "reason": str(exc),
                    })
                    continue

            try:
                gate_result = self.gate.evaluate(query, docs)
                predicted = gate_result.decision.value
            except Exception as exc:
                if strict:
                    raise
                failed_count += 1
                failures.append({
                    "index": idx,
                    "case_id": cid,
                    "query": query,
                    "status": "evaluation_error",
                    "reason": f"{type(exc).__name__}: {exc}",
                })
                continue

            tier = gate_result.risk_level.value
            y_true.append(expected)
            y_pred.append(predicted)
            unbounded_validities.append(round(float(gate_result.cumulative_validity), 4))
            by_tier.setdefault(tier, {"y_true": [], "y_pred": []})
            by_tier[tier]["y_true"].append(expected)
            by_tier[tier]["y_pred"].append(predicted)
            explicit_confidences.append(conf_val)

            if predicted != expected:
                failures.append({
                    "index": idx,
                    "case_id": cid,
                    "query": query,
                    "risk_level": tier,
                    "expected": expected,
                    "predicted": predicted,
                    "reason": gate_result.reason,
                    "reason_codes": [rc.value for rc in gate_result.reason_codes],
                })

        metrics = compute_gate_metrics(y_true, y_pred)
        unbounded_curve = compute_risk_coverage_curve(
            y_true, y_pred, unbounded_validities, require_unit_interval=False
        )

        have_all_explicit_conf = bool(y_true) and all(c is not None for c in explicit_confidences)
        prob_curve: Optional[List[Dict[str, Any]]] = None
        aurc: Optional[float] = None
        rc_note: str
        if have_all_explicit_conf:
            conf_vals = [float(c) for c in explicit_confidences if c is not None]
            prob_curve = compute_risk_coverage_curve(
                y_true, y_pred, conf_vals, require_unit_interval=True
            )
            aurc = compute_aurc(prob_curve)
            rc_note = "Computed over caller-supplied [0, 1] case confidences."
        else:
            rc_note = (
                "Probability-based risk_coverage_curve omitted because gate cumulative_validity "
                "is an unbounded heuristic sum, not a calibrated probability in [0, 1]; see "
                "unbounded_validity_risk_coverage or supply explicit [0, 1] case confidence values."
            )

        tier_metrics = {
            lvl: compute_gate_metrics(data["y_true"], data["y_pred"])
            for lvl, data in by_tier.items()
            if data["y_true"]
        }

        counts["invalid"] = counts["invalid"] + invalid_conf_count
        counts.update({
            "evaluated": len(y_true),
            "failed": failed_count,
            "excluded": counts["invalid"] + failed_count,
        })
        warnings = list(metrics.get("warnings", []))
        if counts["excluded"] > 0:
            warnings.append(
                f"Excluded {counts['excluded']} of {counts['submitted']} submitted cases "
                f"({counts['invalid']} invalid, {failed_count} failed); see counts and failures."
            )
        if not have_all_explicit_conf and y_true:
            warnings.append(rc_note)
        warnings.append(
            "Aggregate metrics combine risk tiers; inspect risk_tier_metrics before interpreting HIGH-risk performance."
        )

        return EvaluationResult(
            metric_name="gate_decision_accuracy",
            total=metrics["total"],
            correct=metrics["correct"],
            accuracy=metrics["accuracy"],
            per_class={
                "decision_distribution": metrics["decision_distribution"],
                "class_support": metrics["class_support"],
                "abstention_rate": metrics["abstention_rate"],
                "acceptance_rate": metrics["acceptance_rate"],
                "conflict_rate": metrics["conflict_rate"],
                "unsupported_answer_rate": metrics["unsupported_answer_rate"],
                "conflict_masked_as_answer_rate": metrics["conflict_masked_as_answer_rate"],
                "unnecessary_abstention_rate": metrics["unnecessary_abstention_rate"],
                "abstention_on_conflict_rate": metrics["abstention_on_conflict_rate"],
                "false_acceptance_rate": metrics["false_acceptance_rate"],
                "false_conflict_rate": metrics["false_conflict_rate"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "confusion_matrix": metrics["confusion_matrix"],
                "per_class_details": metrics["per_class"],
                "confidence_intervals": metrics["confidence_intervals"],
            },
            failures=failures,
            notes=[
                "User-supplied evaluation dataset; NOT clinical validation.",
                "Synthetic benchmark results verify software behavior, not medical safety.",
            ],
            extra={
                "risk_coverage_curve": prob_curve,
                "aurc": aurc,
                "risk_coverage_note": rc_note,
                "unbounded_validity_risk_coverage": unbounded_curve,
            },
            warnings=warnings,
            risk_tier_metrics=tier_metrics,
            counts=counts,
        )

    def evaluate_retraction_exclusion(
        self,
        test_cases: Sequence[Mapping[str, Any]],
        *,
        strict: bool = False,
    ) -> EvaluationResult:
        valid_cases, failures, counts = self._inspect_cases(
            test_cases,
            required_label_key=None,
            allowed_labels=None,
            strict=strict,
        )

        tp = 0
        fn = 0
        fp = 0
        tn = 0
        failed_count = 0
        invalid_ret_cases = 0
        used_default_query_count = 0

        for idx, cid, case in valid_cases:
            docs = case["docs"] if "docs" in case else case.get("evidence")
            expected_raw = case.get("expected_quarantined")
            if not isinstance(docs, Sequence) or isinstance(docs, (str, bytes, bytearray)) or expected_raw is None:
                msg = f"Retraction case {cid!r} requires sequence 'docs'/'evidence' and 'expected_quarantined'."
                if strict:
                    raise ValueError(msg)
                invalid_ret_cases += 1
                failures.append({"index": idx, "case_id": cid, "status": "invalid_case", "reason": msg})
                continue

            if (
                isinstance(expected_raw, (str, bytes, bytearray, Mapping))
                or not isinstance(expected_raw, Iterable)
            ):
                msg = (
                    f"Retraction case {cid!r} 'expected_quarantined' must be a non-string, "
                    f"non-mapping iterable collection of document IDs; got {type(expected_raw).__name__}."
                )
                if strict:
                    raise ValueError(msg)
                invalid_ret_cases += 1
                failures.append({"index": idx, "case_id": cid, "status": "invalid_case", "reason": msg})
                continue

            expected_quarantined: set = set()
            bad_expected_item: Optional[str] = None
            for raw_item in expected_raw:
                if isinstance(raw_item, bool):
                    bad_expected_item = f"Boolean item {raw_item!r} is not a valid document ID."
                    break
                if isinstance(raw_item, int):
                    expected_quarantined.add(str(raw_item))
                elif isinstance(raw_item, str) and raw_item.strip():
                    expected_quarantined.add(raw_item.strip())
                else:
                    bad_expected_item = f"Invalid document ID in expected_quarantined: {raw_item!r}."
                    break
            if bad_expected_item is not None:
                msg = f"Retraction case {cid!r}: {bad_expected_item}"
                if strict:
                    raise ValueError(msg)
                invalid_ret_cases += 1
                failures.append({"index": idx, "case_id": cid, "status": "invalid_case", "reason": msg})
                continue

            if "query" in case:
                raw_q = case["query"]
                if not isinstance(raw_q, str) or not raw_q.strip():
                    msg = (
                        f"Retraction case {cid!r} supplied invalid 'query'={raw_q!r}; "
                        "when provided, 'query' must be a non-empty string."
                    )
                    if strict:
                        raise ValueError(msg)
                    invalid_ret_cases += 1
                    failures.append({"index": idx, "case_id": cid, "status": "invalid_case", "reason": msg})
                    continue
                query = raw_q
            else:
                query = "test query for retraction check"
                used_default_query_count += 1

            doc_ids: List[str] = []
            seen_doc_ids: set = set()
            dup_doc_id: Optional[str] = None
            invalid_doc_msg: Optional[str] = None
            for d_idx, d in enumerate(docs):
                if isinstance(d, Mapping):
                    raw_did = None
                    for key in ("source_id", "pmid", "id", "doc_id"):
                        if key in d and d[key] is not None:
                            raw_did = d[key]
                            break
                    if raw_did is None:
                        did = f"doc_{d_idx}"
                    elif isinstance(raw_did, bool):
                        invalid_doc_msg = f"Document at index {d_idx} has Boolean document ID {raw_did!r}."
                        break
                    else:
                        did = str(raw_did).strip()
                        if not did:
                            invalid_doc_msg = f"Document at index {d_idx} has empty document ID."
                            break
                else:
                    raw_did = getattr(d, "source_id", None)
                    did = str(raw_did).strip() if raw_did is not None else f"doc_{d_idx}"
                    if not did:
                        invalid_doc_msg = f"Document at index {d_idx} has empty source_id."
                        break

                if did in seen_doc_ids:
                    dup_doc_id = did
                    break
                seen_doc_ids.add(did)
                doc_ids.append(did)

            if invalid_doc_msg is not None:
                msg = f"Retraction case {cid!r}: {invalid_doc_msg}"
                if strict:
                    raise ValueError(msg)
                invalid_ret_cases += 1
                failures.append({"index": idx, "case_id": cid, "status": "invalid_case", "reason": msg})
                continue

            if dup_doc_id is not None:
                msg = (
                    f"Retraction case {cid!r} contains duplicate document ID {dup_doc_id!r}; "
                    "duplicate document IDs within a single case cannot be scored unambiguously."
                )
                if strict:
                    raise ValueError(msg)
                invalid_ret_cases += 1
                failures.append({"index": idx, "case_id": cid, "status": "duplicate_doc_id", "reason": msg})
                continue

            try:
                gate_result = self.gate.evaluate(query, docs)
            except Exception as exc:
                if strict:
                    raise
                failed_count += 1
                failures.append({
                    "index": idx,
                    "case_id": cid,
                    "status": "evaluation_error",
                    "reason": f"{type(exc).__name__}: {exc}",
                })
                continue

            quarantined_ids = {
                str(d.get("source_id") or d.get("pmid") or "").strip()
                for d in gate_result.quarantined_evidence
            }

            for doc_id in doc_ids:
                is_expected_retracted = doc_id in expected_quarantined
                is_quarantined = doc_id in quarantined_ids
                if is_expected_retracted and is_quarantined:
                    tp += 1
                elif is_expected_retracted and not is_quarantined:
                    fn += 1
                    failures.append({
                        "index": idx,
                        "case_id": cid,
                        "source_id": doc_id,
                        "pmid": doc_id,
                        "status": "missed_retraction",
                        "note": case.get("note", ""),
                        "quarantined_ids": sorted(quarantined_ids),
                    })
                elif not is_expected_retracted and is_quarantined:
                    fp += 1
                    failures.append({
                        "index": idx,
                        "case_id": cid,
                        "source_id": doc_id,
                        "pmid": doc_id,
                        "status": "false_positive_quarantine",
                        "note": case.get("note", ""),
                        "quarantined_ids": sorted(quarantined_ids),
                    })
                else:
                    tn += 1

            # Also check any expected ID missing from docs altogether
            doc_id_set = set(doc_ids)
            for missing_exp in sorted(expected_quarantined - doc_id_set):
                fn += 1
                failures.append({
                    "index": idx,
                    "case_id": cid,
                    "source_id": missing_exp,
                    "pmid": missing_exp,
                    "status": "expected_doc_absent",
                    "note": case.get("note", ""),
                })

        total_docs = tp + fp + fn + tn
        correct_docs = tp + tn
        accuracy = (correct_docs / total_docs) if total_docs > 0 else None
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else None
        specificity = (tn / (tn + fp)) if (tn + fp) > 0 else None
        false_quarantine_rate = (fp / (fp + tn)) if (fp + tn) > 0 else None

        counts.update({
            "invalid": counts["invalid"] + invalid_ret_cases,
            "evaluated_cases": len(valid_cases) - invalid_ret_cases - failed_count,
            "failed": failed_count,
            "excluded": counts["invalid"] + invalid_ret_cases + failed_count,
            "total_documents": total_docs,
        })
        warnings: List[str] = []
        if used_default_query_count:
            warnings.append(
                f"{used_default_query_count} retraction case(s) omitted 'query' and used the fallback query."
            )
        if counts["excluded"] > 0:
            warnings.append(
                f"Excluded {counts['excluded']} invalid/failed retraction case(s); see counts and failures."
            )

        return EvaluationResult(
            metric_name="retraction_exclusion_confusion",
            total=total_docs,
            correct=correct_docs,
            accuracy=accuracy,
            per_class={
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(precision, 4) if precision is not None else None,
                "recall": round(recall, 4) if recall is not None else None,
                "specificity": round(specificity, 4) if specificity is not None else None,
                "false_quarantine_rate": (
                    round(false_quarantine_rate, 4) if false_quarantine_rate is not None else None
                ),
            },
            failures=failures,
            notes=[
                "Confusion metrics evaluate supplied retraction labels and text/metadata markers ONLY.",
                "Does NOT verify real-world external registry retraction status.",
            ],
            warnings=warnings,
            counts=counts,
        )

    def compare_legacy_vs_tristate(
        self,
        test_cases: Sequence[Mapping[str, Any]],
        *,
        strict: bool = False,
    ) -> dict:
        valid_cases, failures, counts = self._inspect_cases(
            test_cases,
            required_label_key=None,
            allowed_labels=None,
            strict=strict,
        )

        transitions = {
            "ACCEPT->ANSWER": 0,
            "ACCEPT->CONFLICT": 0,
            "ACCEPT->ABSTAIN": 0,
            "ABSTAIN->ANSWER": 0,
            "ABSTAIN->CONFLICT": 0,
            "ABSTAIN->ABSTAIN": 0,
        }
        agreed = 0
        failed_count = 0
        rows: List[dict] = []

        for idx, cid, case in valid_cases:
            query = case.get("query")
            docs = case["evidence"] if "evidence" in case else case.get("reranked_results", [])
            if not isinstance(query, str) or docs is None:
                if strict:
                    raise ValueError(f"Case {cid!r} invalid for shadow comparison.")
                failed_count += 1
                failures.append({"index": idx, "case_id": cid, "status": "invalid_case", "reason": "Missing query"})
                continue

            try:
                comparison = self.gate.shadow_compare(query, docs)
            except Exception as exc:
                if strict:
                    raise
                failed_count += 1
                failures.append({
                    "index": idx,
                    "case_id": cid,
                    "status": "evaluation_error",
                    "reason": f"{type(exc).__name__}: {exc}",
                })
                continue

            legacy = comparison["legacy_decision"]
            new = comparison["new_decision"]
            agrees = comparison["agrees"]
            t_key = f"{legacy}->{new}"
            transitions[t_key] = transitions.get(t_key, 0) + 1
            if agrees:
                agreed += 1

            rows.append({
                "case_id": cid,
                "risk_level": comparison["risk_level"],
                "legacy": legacy,
                "new": new,
                "agrees": agrees,
                "divergence": comparison["divergence_type"],
            })

        evaluated = len(rows)
        counts.update({
            "evaluated": evaluated,
            "failed": failed_count,
            "excluded": counts["invalid"] + failed_count,
        })
        return {
            "metric": "legacy_vs_tristate_comparison",
            "total": evaluated,
            "agreement_rate": round(agreed / evaluated, 4) if evaluated > 0 else None,
            "conflict_caught_by_new_gate": transitions["ACCEPT->CONFLICT"],
            "conflict_detected_from_abstain": transitions["ABSTAIN->CONFLICT"],
            "safety_enhanced_abstentions": transitions["ACCEPT->ABSTAIN"],
            "sensitivity_improved_answers": transitions["ABSTAIN->ANSWER"],
            "transitions": transitions,
            "counts": counts,
            "failures": failures,
            "rows": rows,
            "notes": [
                "Reflects behavioral differences on supplied dataset only.",
                "Legacy binary (ACCEPT/ABSTAIN) and tri-state (ANSWER/CONFLICT/ABSTAIN) lack a 1:1 semantic mapping.",
            ],
        }

    def save_report(self, report: Mapping[str, Any], output_path: str) -> str:
        _check_json_finite(report, "report")
        serialized = json.dumps(report, indent=2, allow_nan=False)
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized, encoding="utf-8")
        return str(path)
