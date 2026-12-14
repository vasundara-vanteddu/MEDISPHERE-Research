"""
Evaluation metrics for MEDISPHERE evidence verification.

All helpers are pure Python stdlib and accept arbitrary caller-supplied labels and
predictions. These compute software/behavioral evaluation metrics only—never
clinical validation claims.
"""

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

GATE_DECISION_LABELS: Tuple[str, str, str] = ("ANSWER", "CONFLICT", "ABSTAIN")


def _validate_finite_float(value: Any, *, field_name: str) -> float:
    """Validate non-Boolean finite numeric input without silent coercion or clamping."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a non-Boolean numeric value; got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite; got {value!r}.")
    return fval


def _validate_binary_outcome(value: Any, index: int) -> int:
    """Strictly accept integer 0 or 1 (reject Booleans, floats like 0.9, strings, and other ints)."""
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ValueError(
            f"binary_outcomes[{index}] must be integer 0 or 1 (non-Boolean); got {value!r}."
        )
    return value


def wilson_confidence_interval(
    successes: int,
    total: int,
    z: float = 1.959963984540054,
) -> Optional[Dict[str, Any]]:
    """
    Compute two-sided Wilson score confidence interval for a binomial proportion
    with explicit numerator and denominator. Returns None when total == 0.

    `z` must be a non-Boolean finite float strictly greater than 0. The returned
    `confidence_level` is derived from the supplied normal critical value via
    `erf(z / sqrt(2))` (0.95 for default z=1.959963984540054).
    """
    z_val = _validate_finite_float(z, field_name="z")
    if z_val <= 0.0:
        raise ValueError(f"z must be strictly positive (> 0); got {z!r}.")
    if isinstance(successes, bool) or isinstance(total, bool):
        raise ValueError("Wilson CI counts must be non-Boolean integers.")
    if not isinstance(successes, int) or not isinstance(total, int):
        raise ValueError("Wilson CI counts must be integers.")
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"Invalid binomial counts: successes={successes}, total={total}.")
    if total == 0:
        return None
    p = successes / total
    z2 = z_val * z_val
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z_val * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    implied_conf_level = round(math.erf(z_val / math.sqrt(2.0)), 6)
    return {
        "numerator": successes,
        "denominator": total,
        "proportion": round(p, 4),
        "lower": round(max(0.0, center - half), 4),
        "upper": round(min(1.0, center + half), 4),
        "z": round(z_val, 6),
        "confidence_level": implied_conf_level,
        "method": "wilson",
    }


def _validate_labels(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    allowed: Optional[Sequence[str]],
) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    allowed_set = set(allowed) if allowed is not None else None
    for idx, (truth, pred) in enumerate(zip(y_true, y_pred)):
        for role, val in (("y_true", truth), ("y_pred", pred)):
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{role}[{idx}] must be a non-empty string label; got {val!r}.")
            if allowed_set is not None and val not in allowed_set:
                raise ValueError(
                    f"{role}[{idx}]={val!r} is not in allowed labels {sorted(allowed_set)}."
                )


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Compute classification accuracy, confusion matrix (TP/FP/FN/TN per class),
    per-class precision/recall/F1/specificity, macro averages, and balanced accuracy.

    Undefined denominators return None rather than 0.0. When `labels` is supplied,
    all values in `y_true` and `y_pred` are strictly validated against `labels`.
    Macro averages are computed arithmetically across classes where the metric
    denominator is defined (explicitly reported in `absent_classes`).
    """
    _validate_labels(y_true, y_pred, labels)

    total = len(y_true)
    label_list = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    if total == 0:
        return {
            "total": 0,
            "correct": 0,
            "accuracy": None,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
            "balanced_accuracy": None,
            "averaging_method": "macro_over_defined_classes",
            "absent_expected_classes": list(label_list),
            "confusion_matrix": {t: {p: 0 for p in label_list} for t in label_list},
            "per_class": {},
        }

    confusion: Dict[str, Dict[str, int]] = {
        t: {p: 0 for p in label_list} for t in label_list
    }
    for truth, pred in zip(y_true, y_pred):
        confusion[truth][pred] += 1

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    per_class: Dict[str, Dict[str, Any]] = {}
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    absent_expected: List[str] = []

    for lbl in label_list:
        tp = confusion[lbl][lbl]
        fp = sum(confusion[other][lbl] for other in label_list if other != lbl)
        fn = sum(confusion[lbl][other] for other in label_list if other != lbl)
        tn = total - tp - fp - fn
        support = tp + fn
        predicted_count = tp + fp
        if support == 0:
            absent_expected.append(lbl)

        prec = tp / predicted_count if predicted_count > 0 else None
        rec = tp / support if support > 0 else None
        spec = tn / (tn + fp) if (tn + fp) > 0 else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None

        if prec is not None:
            precisions.append(prec)
        if rec is not None:
            recalls.append(rec)
        if f1 is not None:
            f1s.append(f1)

        per_class[lbl] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "support": support,
            "predicted_count": predicted_count,
            "precision": round(prec, 4) if prec is not None else None,
            "recall": round(rec, 4) if rec is not None else None,
            "specificity": round(spec, 4) if spec is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
        }

    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4),
        "macro_precision": round(sum(precisions) / len(precisions), 4) if precisions else None,
        "macro_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
        "balanced_accuracy": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "averaging_method": "macro_over_defined_classes",
        "absent_expected_classes": absent_expected,
        "confusion_matrix": confusion,
        "per_class": per_class,
    }


def compute_gate_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> Dict[str, Any]:
    """
    Compute tri-state gate metrics enforcing valid decisions (ANSWER, CONFLICT, ABSTAIN):
      - unsupported_answer_rate:        P(pred == ANSWER | expected == ABSTAIN)
      - conflict_masked_as_answer_rate: P(pred == ANSWER | expected == CONFLICT)
      - unnecessary_abstention_rate:    P(pred == ABSTAIN | expected == ANSWER)
      - abstention_on_conflict_rate:    P(pred == ABSTAIN | expected == CONFLICT)
      - false_acceptance_rate:          P(pred == ANSWER | expected in {CONFLICT, ABSTAIN})
      - false_conflict_rate:            P(pred == CONFLICT | expected in {ANSWER, ABSTAIN})
    All undefined denominators return None.
    """
    cls_metrics = compute_classification_metrics(
        y_true, y_pred, labels=GATE_DECISION_LABELS
    )
    total = cls_metrics["total"]
    if total == 0:
        return {
            **cls_metrics,
            "abstention_rate": None,
            "acceptance_rate": None,
            "conflict_rate": None,
            "unsupported_answer_rate": None,
            "conflict_masked_as_answer_rate": None,
            "unnecessary_abstention_rate": None,
            "abstention_on_conflict_rate": None,
            "false_acceptance_rate": None,
            "false_conflict_rate": None,
            "decision_distribution": {"ANSWER": 0, "CONFLICT": 0, "ABSTAIN": 0},
            "class_support": {"ANSWER": 0, "CONFLICT": 0, "ABSTAIN": 0},
            "confidence_intervals": {},
            "warnings": ["No samples supplied; rates are undefined (None)."],
        }

    cm = cls_metrics["confusion_matrix"]
    dist = {lbl: sum(cm[t][lbl] for t in GATE_DECISION_LABELS) for lbl in GATE_DECISION_LABELS}
    support = {lbl: sum(cm[lbl][p] for p in GATE_DECISION_LABELS) for lbl in GATE_DECISION_LABELS}

    non_answer_total = support["CONFLICT"] + support["ABSTAIN"]
    false_accepts = cm["CONFLICT"]["ANSWER"] + cm["ABSTAIN"]["ANSWER"]

    non_conflict_total = support["ANSWER"] + support["ABSTAIN"]
    false_conflicts = cm["ANSWER"]["CONFLICT"] + cm["ABSTAIN"]["CONFLICT"]

    unsupported_ans_rate = (
        cm["ABSTAIN"]["ANSWER"] / support["ABSTAIN"] if support["ABSTAIN"] > 0 else None
    )
    conflict_masked_rate = (
        cm["CONFLICT"]["ANSWER"] / support["CONFLICT"] if support["CONFLICT"] > 0 else None
    )
    unnecessary_abstain_rate = (
        cm["ANSWER"]["ABSTAIN"] / support["ANSWER"] if support["ANSWER"] > 0 else None
    )
    abstain_on_conflict_rate = (
        cm["CONFLICT"]["ABSTAIN"] / support["CONFLICT"] if support["CONFLICT"] > 0 else None
    )
    far = false_accepts / non_answer_total if non_answer_total > 0 else None
    fcr = false_conflicts / non_conflict_total if non_conflict_total > 0 else None

    warnings: List[str] = []
    if total < 20:
        warnings.append(
            f"Small evaluation sample (n={total}); estimated error rates have wide statistical uncertainty."
        )
    nonzero_supports = [v for v in support.values() if v > 0]
    if cls_metrics["absent_expected_classes"]:
        warnings.append(
            f"Missing expected classes in dataset: {cls_metrics['absent_expected_classes']}."
        )
    if nonzero_supports and max(nonzero_supports) >= 5 * min(nonzero_supports):
        warnings.append(
            f"Severe class imbalance across expected classes {support}; inspect per-class recall and balanced accuracy."
        )
    if dist["ABSTAIN"] == total and (support["ANSWER"] > 0 or support["CONFLICT"] > 0):
        warnings.append(
            "All-ABSTAIN predictions achieve 0% false acceptance/conflict solely by refusing all answers and conflicts (0% ANSWER/CONFLICT recall)."
        )

    confidence_intervals: Dict[str, Any] = {
        "accuracy": wilson_confidence_interval(cls_metrics["correct"], total),
        "false_acceptance_rate": wilson_confidence_interval(false_accepts, non_answer_total),
        "false_conflict_rate": wilson_confidence_interval(false_conflicts, non_conflict_total),
        "unsupported_answer_rate": wilson_confidence_interval(cm["ABSTAIN"]["ANSWER"], support["ABSTAIN"]),
        "unnecessary_abstention_rate": wilson_confidence_interval(cm["ANSWER"]["ABSTAIN"], support["ANSWER"]),
    }

    return {
        **cls_metrics,
        "decision_distribution": dist,
        "class_support": support,
        "abstention_rate": round(dist["ABSTAIN"] / total, 4),
        "acceptance_rate": round(dist["ANSWER"] / total, 4),
        "conflict_rate": round(dist["CONFLICT"] / total, 4),
        "unsupported_answer_rate": round(unsupported_ans_rate, 4) if unsupported_ans_rate is not None else None,
        "conflict_masked_as_answer_rate": round(conflict_masked_rate, 4) if conflict_masked_rate is not None else None,
        "unnecessary_abstention_rate": round(unnecessary_abstain_rate, 4) if unnecessary_abstain_rate is not None else None,
        "abstention_on_conflict_rate": round(abstain_on_conflict_rate, 4) if abstain_on_conflict_rate is not None else None,
        "false_acceptance_rate": round(far, 4) if far is not None else None,
        "false_conflict_rate": round(fcr, 4) if fcr is not None else None,
        "confidence_intervals": confidence_intervals,
        "warnings": warnings,
    }


def compute_risk_coverage_curve(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    confidences: Sequence[float],
    *,
    require_unit_interval: bool = False,
) -> List[Dict[str, Any]]:
    """
    Compute a selective prediction risk-coverage curve over non-abstained predictions.

    At each finite unique confidence threshold `tau` (sorted descending):
      - `selected_count` (`answered_count`): predictions != "ABSTAIN" with score >= `tau`.
      - `answer_selected_count` / `conflict_selected_count`: separated ANSWER vs CONFLICT coverage.
      - `coverage`: selected_count / total (actionable non-abstain coverage).
      - `answer_coverage`: answer_selected_count / total.
      - `selective_risk`: selected_error_count / selected_count, or None when selected_count == 0.
      - `selective_accuracy`: 1 - selective_risk, or None when selected_count == 0.
    """
    if not (len(y_true) == len(y_pred) == len(confidences)):
        raise ValueError("y_true, y_pred, and confidences must have equal length.")
    _validate_labels(y_true, y_pred, GATE_DECISION_LABELS)

    total = len(y_true)
    if total == 0:
        return []

    validated_confs: List[float] = []
    for idx, conf in enumerate(confidences):
        fconf = _validate_finite_float(conf, field_name=f"confidences[{idx}]")
        if require_unit_interval and (fconf < 0.0 or fconf > 1.0):
            raise ValueError(f"confidences[{idx}]={fconf} must lie within [0.0, 1.0].")
        validated_confs.append(fconf)

    thresholds = sorted(set(validated_confs), reverse=True)
    points: List[Dict[str, Any]] = []

    for tau in thresholds:
        selected = 0
        answer_selected = 0
        conflict_selected = 0
        selected_errors = 0
        selected_correct = 0

        for truth, pred, conf_val in zip(y_true, y_pred, validated_confs):
            if pred != "ABSTAIN" and conf_val >= tau:
                selected += 1
                if pred == "ANSWER":
                    answer_selected += 1
                elif pred == "CONFLICT":
                    conflict_selected += 1
                if pred == truth:
                    selected_correct += 1
                else:
                    selected_errors += 1

        coverage = selected / total
        answer_cov = answer_selected / total
        abstain_prop = (total - selected) / total
        selective_risk = (selected_errors / selected) if selected > 0 else None
        selective_acc = (1.0 - selective_risk) if selective_risk is not None else None

        points.append({
            "threshold": round(tau, 6),
            "answered_count": selected,
            "selected_count": selected,
            "answer_selected_count": answer_selected,
            "conflict_selected_count": conflict_selected,
            "selected_correct_count": selected_correct,
            "selected_error_count": selected_errors,
            "coverage": round(coverage, 4),
            "answer_coverage": round(answer_cov, 4),
            "abstain_proportion": round(abstain_prop, 4),
            "selective_risk": round(selective_risk, 4) if selective_risk is not None else None,
            "selective_accuracy": round(selective_acc, 4) if selective_acc is not None else None,
        })

    return points


def compute_aurc(curve: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """
    Compute Area Under the Risk-Coverage Curve (trapezoidal integration over covered
    points where coverage > 0 and selective_risk is defined).

    Validates every point:
      - `coverage` must be finite numeric (non-Boolean) in [0.0, 1.0] and nondecreasing.
      - Zero-coverage endpoints (`coverage == 0.0` with `selective_risk=None`) are
        validated and excluded from integration rather than treated as zero risk.
      - Positive-coverage points (`coverage > 0.0`) must have finite non-Boolean
        `selective_risk` in [0.0, 1.0]. Duplicate positive coverage values are averaged
        before trapezoidal integration.

    Returns None when fewer than 2 distinct positive-coverage points exist. Note: lower
    AURC reflects both selective accuracy and threshold coverage; uncalibrated input
    scores remain heuristic.
    """
    if not curve:
        return None
    by_cov: Dict[float, List[float]] = {}
    prev_cov: Optional[float] = None
    for idx, pt in enumerate(curve):
        if not isinstance(pt, Mapping):
            raise ValueError(f"curve[{idx}] must be a mapping; got {type(pt).__name__}.")
        cov = pt.get("coverage")
        risk = pt.get("selective_risk")
        if cov is None:
            raise ValueError(f"curve[{idx}] is missing required 'coverage' value.")
        fcov = _validate_finite_float(cov, field_name=f"curve[{idx}].coverage")
        if fcov < 0.0 or fcov > 1.0:
            raise ValueError(f"curve[{idx}].coverage={fcov} must lie within [0.0, 1.0].")
        if prev_cov is not None and fcov < prev_cov:
            raise ValueError(
                f"curve[{idx}].coverage={fcov} decreases below previous coverage {prev_cov}; "
                "risk-coverage curve points must have nondecreasing coverage."
            )
        prev_cov = fcov

        if risk is not None:
            frisk = _validate_finite_float(risk, field_name=f"curve[{idx}].selective_risk")
            if frisk < 0.0 or frisk > 1.0:
                raise ValueError(
                    f"curve[{idx}].selective_risk={frisk} must lie within [0.0, 1.0]."
                )
        else:
            frisk = None

        if fcov == 0.0:
            if frisk is not None:
                raise ValueError(
                    f"curve[{idx}] has zero coverage (0.0) with defined selective_risk={frisk}; "
                    "zero-coverage endpoints must report selective_risk=None."
                )
            continue

        if frisk is None:
            raise ValueError(
                f"curve[{idx}] has positive coverage ({fcov}) with selective_risk=None."
            )
        by_cov.setdefault(fcov, []).append(frisk)

    if len(by_cov) < 2:
        return None

    ordered = sorted((c, sum(rs) / len(rs)) for c, rs in by_cov.items())
    area = 0.0
    for (c0, r0), (c1, r1) in zip(ordered[:-1], ordered[1:]):
        area += 0.5 * (r0 + r1) * (c1 - c0)
    return round(area, 6)


def compute_ece(
    probabilities: Sequence[float],
    binary_outcomes: Sequence[int],
    n_bins: int = 10,
    *,
    probability_provenance: Optional[str] = None,
    is_calibrated_source: bool = False,
) -> Dict[str, Any]:
    """
    Compute Expected Calibration Error (ECE) over probability estimates in [0, 1]
    paired with strict binary integer correctness labels (0 or 1).

    Raises ValueError on mismatched lengths, non-integer/Boolean `n_bins < 1`,
    non-finite/Boolean/out-of-[0, 1] probabilities, or non-binary outcomes.
    Empty paired input returns `ece=None` rather than 0.0.
    """
    if len(probabilities) != len(binary_outcomes):
        raise ValueError("probabilities and binary_outcomes must have equal length.")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be a non-Boolean integer >= 1; got {n_bins!r}.")

    prov_label = (
        probability_provenance.strip()
        if isinstance(probability_provenance, str) and probability_provenance.strip()
        else "unspecified"
    )
    warnings: List[str] = []
    if prov_label == "unspecified" or not is_calibrated_source:
        warnings.append(
            "Probability provenance is unspecified or not declared calibrated; scores in [0, 1] "
            "(such as normalized retrieval scores) are NOT empirically calibrated probabilities."
        )

    validated_probs: List[float] = []
    validated_outcomes: List[int] = []
    for idx, (raw_p, raw_y) in enumerate(zip(probabilities, binary_outcomes)):
        fp = _validate_finite_float(raw_p, field_name=f"probabilities[{idx}]")
        if fp < 0.0 or fp > 1.0:
            raise ValueError(f"probabilities[{idx}]={fp} must lie within [0.0, 1.0].")
        iy = _validate_binary_outcome(raw_y, idx)
        validated_probs.append(fp)
        validated_outcomes.append(iy)

    n = len(validated_probs)
    if n == 0:
        warnings.append("Empty evaluation input; ECE is undefined (None), not 0.0.")
        return {
            "ece": None,
            "n": 0,
            "n_bins": n_bins,
            "bins": [],
            "status": "empty",
            "probability_provenance": prov_label,
            "is_calibrated_source": bool(is_calibrated_source),
            "is_empirically_verified_by_toolkit": False,
            "warnings": warnings,
            "disclaimer": "Calibration metrics reflect supplied evaluation dataset only.",
        }

    bins: List[Dict[str, Any]] = []
    ece = 0.0

    for b in range(n_bins):
        low = b / n_bins
        high = (b + 1) / n_bins
        indices = [
            i for i, p in enumerate(validated_probs)
            if (p >= low and p < high) or (b == n_bins - 1 and p == 1.0)
        ]
        if not indices:
            bins.append({"bin": b, "range": [round(low, 3), round(high, 3)], "count": 0})
            continue

        avg_conf = sum(validated_probs[i] for i in indices) / len(indices)
        avg_acc = sum(validated_outcomes[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)
        bins.append({
            "bin": b,
            "range": [round(low, 3), round(high, 3)],
            "count": len(indices),
            "avg_confidence": round(avg_conf, 4),
            "empirical_accuracy": round(avg_acc, 4),
        })

    return {
        "ece": round(ece, 6),
        "n": n,
        "n_bins": n_bins,
        "bins": bins,
        "status": "ok",
        "probability_provenance": prov_label,
        "is_calibrated_source": bool(is_calibrated_source),
        "is_empirically_verified_by_toolkit": False,
        "warnings": warnings,
        "disclaimer": (
            "Calibration metrics reflect the supplied evaluation dataset only; caller provenance "
            "declarations do not constitute independent empirical verification by the toolkit."
        ),
    }


def _dedupe_ranked_ids(ranked_ids: Sequence[Any]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for raw in ranked_ids:
        sid = str(raw).strip()
        if not sid or sid in seen:
            continue
        seen.add(sid)
        ordered.append(sid)
    return ordered


def _validate_relevance_map(relevance_map: Mapping[Any, Any]) -> Dict[str, float]:
    clean: Dict[str, float] = {}
    for raw_id, raw_rel in relevance_map.items():
        sid = str(raw_id).strip()
        if not sid:
            raise ValueError(f"Relevance map contains empty document ID: {raw_id!r}.")
        val = _validate_finite_float(raw_rel, field_name=f"relevance_map[{sid!r}]")
        if val < 0.0:
            raise ValueError(f"relevance_map[{sid!r}] must be >= 0.0; got {val}.")
        clean[sid] = val
    return clean


def recall_at_k(
    ranked_ids: Sequence[Any],
    relevance_map: Mapping[Any, Any],
    k: int,
    *,
    binary_relevance_threshold: float = 1.0,
) -> Optional[float]:
    """
    Fraction of all relevant documents (relevance >= binary_relevance_threshold)
    retrieved within the top-k unique ranked results. Returns None if no relevant documents exist.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a non-Boolean integer >= 1; got {k!r}.")
    rel_clean = _validate_relevance_map(relevance_map)
    relevant_ids = {sid for sid, grade in rel_clean.items() if grade >= binary_relevance_threshold}
    if not relevant_ids:
        return None
    top_ids = _dedupe_ranked_ids(ranked_ids)[:k]
    hits = sum(1 for sid in top_ids if sid in relevant_ids)
    return round(hits / len(relevant_ids), 4)


def precision_at_k(
    ranked_ids: Sequence[Any],
    relevance_map: Mapping[Any, Any],
    k: int,
    *,
    binary_relevance_threshold: float = 1.0,
) -> Optional[float]:
    """
    Fraction of top-k slots occupied by relevant documents: `hits@k / k`.
    Returns None if `ranked_ids` is empty.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a non-Boolean integer >= 1; got {k!r}.")
    rel_clean = _validate_relevance_map(relevance_map)
    deduped = _dedupe_ranked_ids(ranked_ids)
    if not deduped:
        return None
    top_ids = deduped[:k]
    relevant_ids = {sid for sid, grade in rel_clean.items() if grade >= binary_relevance_threshold}
    hits = sum(1 for sid in top_ids if sid in relevant_ids)
    return round(hits / float(k), 4)


def reciprocal_rank(
    ranked_ids: Sequence[Any],
    relevance_map: Mapping[Any, Any],
    *,
    binary_relevance_threshold: float = 1.0,
) -> Optional[float]:
    """
    Reciprocal of the 1-based rank of the first relevant document.
    Returns None if no relevant document exists in `relevance_map`, else 0.0 if none retrieved.
    """
    rel_clean = _validate_relevance_map(relevance_map)
    relevant_ids = {sid for sid, grade in rel_clean.items() if grade >= binary_relevance_threshold}
    if not relevant_ids:
        return None
    for rank, sid in enumerate(_dedupe_ranked_ids(ranked_ids), start=1):
        if sid in relevant_ids:
            return round(1.0 / rank, 6)
    return 0.0


def ndcg_at_k(
    ranked_ids: Sequence[Any],
    relevance_map: Mapping[Any, Any],
    k: int,
) -> Optional[float]:
    """
    Normalized Discounted Cumulative Gain at cutoff k using exponential gain:
      DCG@k  = sum_{i=1..min(k,len)} (2^{rel_i} - 1) / log2(i + 1)
      IDCG@k = ideal DCG@k over descending sorted ground-truth gains
    Returns None when IDCG@k == 0.0 (no positive relevance labels).
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a non-Boolean integer >= 1; got {k!r}.")
    rel_clean = _validate_relevance_map(relevance_map)
    ideal_grades = sorted((g for g in rel_clean.values() if g > 0.0), reverse=True)[:k]
    idcg = sum(((2.0 ** g) - 1.0) / math.log2(rank + 1) for rank, g in enumerate(ideal_grades, start=1))
    if idcg <= 0.0:
        return None
    top_ids = _dedupe_ranked_ids(ranked_ids)[:k]
    dcg = sum(
        ((2.0 ** rel_clean.get(sid, 0.0)) - 1.0) / math.log2(rank + 1)
        for rank, sid in enumerate(top_ids, start=1)
        if rel_clean.get(sid, 0.0) > 0.0
    )
    return round(dcg / idcg, 4)


def evaluate_retrieval_metrics(
    query_records: Sequence[Mapping[str, Any]],
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    binary_relevance_threshold: float = 1.0,
) -> Dict[str, Any]:
    """
    Compute Recall@K, Precision@K, MRR, and nDCG@K across retrieval query records.

    Each element of `query_records` must supply:
      - `ranked_ids`: ordered sequence of retrieved doc/source IDs
      - `relevance_map` (or `qrels`): mapping of `doc_id -> relevance_grade` (>= 0)
    Undefined denominators (e.g. queries with 0 relevant documents) are excluded
    cleanly from the affected metric mean and tracked in `metric_denominators`.
    """
    if not ks:
        raise ValueError("ks must not be empty.")
    for k in ks:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"Every cutoff in ks must be an integer >= 1; got {k!r}.")

    mrr_vals: List[float] = []
    recall_vals: Dict[int, List[float]] = {k: [] for k in ks}
    prec_vals: Dict[int, List[float]] = {k: [] for k in ks}
    ndcg_vals: Dict[int, List[float]] = {k: [] for k in ks}
    per_query: List[Dict[str, Any]] = []

    for idx, rec in enumerate(query_records):
        if not isinstance(rec, Mapping):
            raise ValueError(f"query_records[{idx}] must be a mapping.")
        qid = str(rec.get("query_id") or rec.get("id") or f"q_{idx}")
        ranked = rec.get("ranked_ids")
        qrels = rec.get("relevance_map") if "relevance_map" in rec else rec.get("qrels")
        if ranked is None or qrels is None:
            raise ValueError(f"query_records[{idx}] ({qid}) requires 'ranked_ids' and 'relevance_map'/'qrels'.")

        rr = reciprocal_rank(ranked, qrels, binary_relevance_threshold=binary_relevance_threshold)
        if rr is not None:
            mrr_vals.append(rr)

        row_metrics: Dict[str, Any] = {
            "query_id": qid,
            "reciprocal_rank": rr,
            "recall_at_k": {},
            "precision_at_k": {},
            "ndcg_at_k": {},
        }
        for k in ks:
            r_k = recall_at_k(ranked, qrels, k, binary_relevance_threshold=binary_relevance_threshold)
            p_k = precision_at_k(ranked, qrels, k, binary_relevance_threshold=binary_relevance_threshold)
            n_k = ndcg_at_k(ranked, qrels, k)
            if r_k is not None:
                recall_vals[k].append(r_k)
            if p_k is not None:
                prec_vals[k].append(p_k)
            if n_k is not None:
                ndcg_vals[k].append(n_k)
            row_metrics["recall_at_k"][str(k)] = r_k
            row_metrics["precision_at_k"][str(k)] = p_k
            row_metrics["ndcg_at_k"][str(k)] = n_k
        per_query.append(row_metrics)

    def _mean_or_none(vals: List[float]) -> Optional[float]:
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "query_count": len(query_records),
        "binary_relevance_threshold": float(binary_relevance_threshold),
        "mrr": _mean_or_none(mrr_vals),
        "recall_at_k": {str(k): _mean_or_none(recall_vals[k]) for k in ks},
        "precision_at_k": {str(k): _mean_or_none(prec_vals[k]) for k in ks},
        "ndcg_at_k": {str(k): _mean_or_none(ndcg_vals[k]) for k in ks},
        "metric_denominators": {
            "mrr": len(mrr_vals),
            "recall_at_k": {str(k): len(recall_vals[k]) for k in ks},
            "precision_at_k": {str(k): len(prec_vals[k]) for k in ks},
            "ndcg_at_k": {str(k): len(ndcg_vals[k]) for k in ks},
        },
        "per_query": per_query,
    }
