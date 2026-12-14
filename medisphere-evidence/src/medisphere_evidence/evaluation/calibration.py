"""
Threshold sensitivity analysis and ablation experiment runners.

Runs user-configured gate variants on validated evaluation datasets without
bundling external benchmarks inside the core library.
"""

from dataclasses import asdict, is_dataclass
from enum import Enum
import hashlib
import inspect
import json
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from medisphere_evidence.config import GateConfig, RiskThresholds
from medisphere_evidence.conflict import ClinicalConflictDetector
from medisphere_evidence.evaluation.metrics import (
    GATE_DECISION_LABELS,
    _validate_finite_float,
    compute_gate_metrics,
)
from medisphere_evidence.evaluation.runner import EvidenceEvaluator
from medisphere_evidence.gate import DEFAULT_RISK_THRESHOLDS, TriStateEvidenceGate
from medisphere_evidence.risk import RiskLevel, RuleBasedRiskClassifier
from medisphere_evidence.validation import MetadataExtractor


def _validate_threshold_value(parameter: str, raw_val: Any) -> float:
    val = _validate_finite_float(raw_val, field_name=f"values[{parameter}]")
    if parameter in ("min_normalized_relevance", "min_paper_validity"):
        if val < 0.0 or val > 1.0:
            raise ValueError(f"{parameter}={val} must lie within [0.0, 1.0].")
    elif parameter == "min_cumulative_validity":
        if val < 0.0:
            raise ValueError(f"{parameter}={val} must be >= 0.0.")
    return val


def _thresholds_to_dict(thresholds: Mapping[RiskLevel, RiskThresholds]) -> Dict[str, Any]:
    return {
        lvl.value: {
            "min_score": thr.min_score,
            "min_quorum": thr.min_quorum,
            "min_cumulative_validity": thr.min_cumulative_validity,
            "min_paper_validity": thr.min_paper_validity,
            "min_normalized_relevance": thr.min_normalized_relevance,
        }
        for lvl, thr in thresholds.items()
    }


def _sanitize_fingerprint_value(value: Any, _seen: Optional[set] = None) -> Any:
    """Convert inspectable config values to deterministic, JSON-safe representations without memory addresses."""
    if _seen is None:
        _seen = set()
    if value is None or isinstance(value, (bool, str, int)):
        if isinstance(value, Enum):
            return value.value
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if is_dataclass(value) and not isinstance(value, type):
        obj_id = id(value)
        if obj_id in _seen:
            return "<cyclic>"
        _seen.add(obj_id)
        return _sanitize_fingerprint_value(asdict(value), _seen)
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in _seen:
            return "<cyclic>"
        _seen.add(obj_id)
        return {
            str(k): _sanitize_fingerprint_value(v, _seen)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in _seen:
            return "<cyclic>"
        _seen.add(obj_id)
        return [_sanitize_fingerprint_value(v, _seen) for v in value]
    if isinstance(value, set):
        return sorted(
            (_sanitize_fingerprint_value(v, _seen) for v in value),
            key=lambda x: json.dumps(x, sort_keys=True),
        )
    if callable(value):
        return _summarize_callable(value)
    return {
        "__opaque_type__": f"{type(value).__module__}.{type(value).__qualname__}",
    }


def _summarize_callable(fn: Optional[Callable[..., Any]]) -> Optional[Dict[str, Any]]:
    """Capture inspectable callable identity without leaking unstable memory addresses."""
    if fn is None:
        return None
    module = getattr(fn, "__module__", None) or type(fn).__module__
    qualname = getattr(fn, "__qualname__", None) or type(fn).__qualname__
    info: Dict[str, Any] = {
        "module": str(module),
        "qualname": str(qualname),
        "identity_status": "opaque",
    }
    code = getattr(fn, "__code__", None)
    if code is not None:
        info["co_consts"] = _sanitize_fingerprint_value(list(code.co_consts))
        try:
            closure = inspect.getclosurevars(fn)
            info["nonlocals"] = _sanitize_fingerprint_value(dict(closure.nonlocals))
        except Exception:
            pass
    elif hasattr(fn, "__dict__"):
        raw_state = {k: v for k, v in vars(fn).items() if not callable(v)}
        info["state"] = _sanitize_fingerprint_value(raw_state)
    return info


def _summarize_component(comp: Any, builtin_cls: type) -> Dict[str, Any]:
    """Summarize known built-in component configuration or mark custom components opaque."""
    if type(comp) is builtin_cls:
        if builtin_cls is RuleBasedRiskClassifier:
            return {
                "type": builtin_cls.__name__,
                "identity_status": "known",
                "high_risk_weight": comp.high_risk_weight,
                "medium_risk_weight": comp.medium_risk_weight,
                "low_risk_weight": comp.low_risk_weight,
                "high_threshold": comp.high_threshold,
                "medium_threshold": comp.medium_threshold,
                "enforce_high_threshold": comp.enforce_high_threshold,
                "include_historical_taxonomy_low_rules": comp.include_historical_taxonomy_low_rules,
                "high_patterns": [p.pattern for p in comp.high_patterns],
                "medium_patterns": [p.pattern for p in comp.medium_patterns],
                "low_patterns": [p.pattern for p in comp.low_patterns],
            }
        if builtin_cls is MetadataExtractor:
            cache_digest = None
            if comp.cache:
                canonical_cache = json.dumps(comp.cache, sort_keys=True, ensure_ascii=True)
                cache_digest = hashlib.sha256(canonical_cache.encode("utf-8")).hexdigest()
            return {
                "type": builtin_cls.__name__,
                "identity_status": "known",
                "config": _sanitize_fingerprint_value(comp.config),
                "cache_size": len(comp.cache),
                "cache_sha256": cache_digest,
            }
        if builtin_cls is ClinicalConflictDetector:
            return {
                "type": builtin_cls.__name__,
                "identity_status": "known",
                "min_validity_for_conflict": comp.min_validity_for_conflict,
                "llm_server_url": comp.llm_server_url,
                "use_llm": comp.use_llm,
                "legacy_confidence_labels": comp.legacy_confidence_labels,
            }

    inspectable_state: Any = None
    if hasattr(comp, "to_dict") and callable(comp.to_dict):
        try:
            inspectable_state = _sanitize_fingerprint_value(comp.to_dict())
        except Exception:
            inspectable_state = None
    elif hasattr(comp, "__dict__"):
        inspectable_state = _sanitize_fingerprint_value(vars(comp))

    return {
        "type": f"{type(comp).__module__}.{type(comp).__qualname__}",
        "identity_status": "opaque",
        "inspectable_state": inspectable_state,
    }


def _summarize_gate_config(gate: TriStateEvidenceGate) -> Dict[str, Any]:
    cfg = gate.config
    sn = cfg.score_normalization
    contract = getattr(cfg, "score_contract", None)

    contract_summary: Optional[Dict[str, Any]] = None
    opaque_components: List[str] = []

    if contract is not None:
        contract_summary = {
            "contract_id": contract.contract_id,
            "scale_name": contract.scale_name,
            "normalization_method": contract.normalization_method,
            "domain_min": contract.domain_min,
            "domain_max": contract.domain_max,
            "is_bounded": contract.is_bounded,
            "is_calibrated": contract.is_calibrated,
            "allows_high_risk": contract.allows_high_risk,
            "calibration_provenance": _sanitize_fingerprint_value(contract.calibration_provenance),
            "normalizer": _summarize_callable(contract.normalizer),
        }
        if contract.normalizer is not None:
            opaque_components.append("score_contract.normalizer")

    risk_summary = _summarize_component(gate.risk_classifier, RuleBasedRiskClassifier)
    meta_summary = _summarize_component(gate.metadata_extractor, MetadataExtractor)
    conflict_summary = _summarize_component(gate.conflict_detector, ClinicalConflictDetector)

    for comp_name, comp_dict in (
        ("risk_classifier", risk_summary),
        ("metadata_extractor", meta_summary),
        ("conflict_detector", conflict_summary),
    ):
        if comp_dict.get("identity_status") != "known":
            opaque_components.append(comp_name)

    normalizer_summary: Optional[Dict[str, Any]] = None
    if gate.score_normalizer is not None:
        normalizer_summary = _summarize_component(gate.score_normalizer, object)
        opaque_components.append("score_normalizer")

    custom_fn_summary = _summarize_callable(gate.custom_score_fn)
    if custom_fn_summary is not None:
        opaque_components.append("custom_score_fn")

    return {
        "config_identity_status": "opaque" if opaque_components else "known",
        "opaque_components": opaque_components,
        "gate_class": f"{type(gate).__module__}.{type(gate).__qualname__}",
        "scale": sn.scale.value,
        "score_normalization": _sanitize_fingerprint_value(sn),
        "validity_config": _sanitize_fingerprint_value(cfg.validity),
        "min_validity_for_conflict": cfg.min_validity_for_conflict,
        "legacy_relevance_threshold": cfg.legacy_relevance_threshold,
        "legacy_min_evidence": cfg.legacy_min_evidence,
        "enforce_raw_score_for_all_scales": cfg.enforce_raw_score_for_all_scales,
        "thresholds_calibrated": cfg.thresholds_calibrated,
        "legacy_compatibility_mode": cfg.legacy_compatibility_mode,
        "require_calibrated_contract_for_high_risk": cfg.require_calibrated_contract_for_high_risk,
        "allow_uncalibrated_high_risk": cfg.allow_uncalibrated_high_risk,
        "applicability_policy": _sanitize_fingerprint_value(getattr(cfg, "applicability_policy", None)),
        "quarantine_expression_of_concern": getattr(cfg, "quarantine_expression_of_concern", True),
        "score_contract_id": contract.contract_id if contract is not None else None,
        "score_contract_scale": contract.scale_name if contract is not None else None,
        "score_contract_calibrated": contract.is_calibrated if contract is not None else False,
        "score_contract": contract_summary,
        "thresholds": _thresholds_to_dict(gate.thresholds),
        "components": {
            "risk_classifier": risk_summary,
            "metadata_extractor": meta_summary,
            "conflict_detector": conflict_summary,
            "score_normalizer": normalizer_summary,
            "custom_score_fn": custom_fn_summary,
            "has_custom_score_fn": gate.custom_score_fn is not None,
        },
    }


def run_threshold_sensitivity(
    cases: Sequence[Mapping[str, Any]],
    parameter: str,
    values: Sequence[float],
    *,
    risk_tier: Optional[RiskLevel] = None,
    base_config: Optional[GateConfig] = None,
    is_heldout_eval_set: bool = False,
) -> List[Dict[str, Any]]:
    """
    Sweep a single threshold parameter (`min_score`, `min_normalized_relevance`,
    `min_cumulative_validity`, or `min_paper_validity`) across distinct finite `values`.

    Preserves `base_config.risk_thresholds` for all untouched fields/tiers.
    Rejects invalid or duplicate threshold values and malformed evaluation cases.
    """
    allowed = {
        "min_score",
        "min_normalized_relevance",
        "min_cumulative_validity",
        "min_paper_validity",
    }
    if not isinstance(parameter, str) or parameter not in allowed:
        raise ValueError(f"Unsupported sweep parameter '{parameter}'. Choose from {sorted(allowed)}.")
    if not values:
        raise ValueError("Threshold values sequence must not be empty.")
    if not cases:
        raise ValueError("Evaluation cases sequence must not be empty.")

    validated_cases, _, _ = EvidenceEvaluator._inspect_cases(
        cases,
        required_label_key="expected_decision",
        allowed_labels=GATE_DECISION_LABELS,
        strict=True,
    )

    validated_values: List[float] = []
    seen_values = set()
    for raw_v in values:
        val = _validate_threshold_value(parameter, raw_v)
        if val in seen_values:
            raise ValueError(
                f"Duplicate threshold value {val} supplied for parameter '{parameter}'."
            )
        seen_values.add(val)
        validated_values.append(val)

    # Resolve starting thresholds from base_config.risk_thresholds first, preserving user config
    base_threshold_map: Dict[RiskLevel, RiskThresholds] = {
        lvl: RiskThresholds(
            min_score=thr.min_score,
            min_quorum=thr.min_quorum,
            min_cumulative_validity=thr.min_cumulative_validity,
            min_paper_validity=thr.min_paper_validity,
            min_normalized_relevance=thr.min_normalized_relevance,
        )
        for lvl, thr in DEFAULT_RISK_THRESHOLDS.items()
    }
    if base_config is not None and base_config.risk_thresholds:
        for raw_key, thr in base_config.risk_thresholds.items():
            lvl = raw_key if isinstance(raw_key, RiskLevel) else RiskLevel(str(raw_key).upper())
            base_threshold_map[lvl] = RiskThresholds(
                min_score=thr.min_score,
                min_quorum=thr.min_quorum,
                min_cumulative_validity=thr.min_cumulative_validity,
                min_paper_validity=thr.min_paper_validity,
                min_normalized_relevance=thr.min_normalized_relevance,
            )

    base_summary = _summarize_gate_config(TriStateEvidenceGate(config=base_config))
    leakage_warning = (
        None
        if is_heldout_eval_set
        else (
            "Threshold sweep evaluated without declaring is_heldout_eval_set=True; selecting "
            "thresholds on the final evaluation set introduces hyperparameter leakage."
        )
    )

    rows: List[Dict[str, Any]] = []
    y_true = [case["expected_decision"] for _, _, case in validated_cases]
    case_ids = [cid for _, cid, _ in validated_cases]

    for val in validated_values:
        custom_thresholds: Dict[RiskLevel, RiskThresholds] = {}
        for lvl, base_thr in base_threshold_map.items():
            thr_copy = RiskThresholds(
                min_score=base_thr.min_score,
                min_quorum=base_thr.min_quorum,
                min_cumulative_validity=base_thr.min_cumulative_validity,
                min_paper_validity=base_thr.min_paper_validity,
                min_normalized_relevance=base_thr.min_normalized_relevance,
            )
            if risk_tier is None or lvl == risk_tier:
                setattr(thr_copy, parameter, val)
            custom_thresholds[lvl] = thr_copy

        gate = TriStateEvidenceGate(risk_thresholds=custom_thresholds, config=base_config)
        y_pred: List[str] = []
        by_tier: Dict[str, Dict[str, List[str]]] = {"HIGH": {"t": [], "p": []}, "MEDIUM": {"t": [], "p": []}, "LOW": {"t": [], "p": []}}

        for _, _, case in validated_cases:
            docs = case["evidence"] if "evidence" in case else case.get("reranked_results", [])
            res = gate.evaluate(case["query"], docs or [])
            pred_val = res.decision.value
            y_pred.append(pred_val)
            tl = res.risk_level.value
            by_tier.setdefault(tl, {"t": [], "p": []})
            by_tier[tl]["t"].append(case["expected_decision"])
            by_tier[tl]["p"].append(pred_val)

        metrics = compute_gate_metrics(y_true, y_pred)
        tier_metrics = {
            lvl: compute_gate_metrics(d["t"], d["p"])
            for lvl, d in by_tier.items()
            if d["t"]
        }
        rows.append({
            "parameter": parameter,
            "value": val,
            "risk_tier": risk_tier.value if risk_tier else "ALL",
            "sample_count": len(validated_cases),
            "evaluated_case_ids": case_ids,
            "is_heldout_eval_set": bool(is_heldout_eval_set),
            "leakage_warning": leakage_warning,
            "base_config": base_summary,
            "effective_thresholds": _thresholds_to_dict(custom_thresholds),
            "metrics": metrics,
            "risk_tier_metrics": tier_metrics,
        })

    return rows


def run_ablation_study(
    cases: Sequence[Mapping[str, Any]],
    variants: Dict[str, Callable[[], TriStateEvidenceGate]],
) -> Dict[str, Any]:
    """
    Run named gate configurations / ablations side-by-side on the same validated dataset.

    Records each variant's effective configuration summary, isolates variant exceptions
    explicitly, and flags duplicate configurations or identical output vectors.
    """
    if not cases:
        raise ValueError("Evaluation cases sequence must not be empty.")
    if not variants:
        raise ValueError("Ablation variants mapping must not be empty.")

    validated_cases, _, _ = EvidenceEvaluator._inspect_cases(
        cases,
        required_label_key="expected_decision",
        allowed_labels=GATE_DECISION_LABELS,
        strict=True,
    )

    y_true = [case["expected_decision"] for _, _, case in validated_cases]
    results: Dict[str, Any] = {}
    failed_variants: List[Dict[str, str]] = []
    output_signatures: Dict[tuple, List[str]] = {}
    config_signatures: Dict[str, List[str]] = {}
    opaque_variants: List[str] = []

    for name, factory in variants.items():
        try:
            gate = factory()
            cfg_summary = _summarize_gate_config(gate)
            y_pred: List[str] = []
            legacy_accepts = 0
            by_tier: Dict[str, Dict[str, List[str]]] = {"HIGH": {"t": [], "p": []}, "MEDIUM": {"t": [], "p": []}, "LOW": {"t": [], "p": []}}

            for _, _, case in validated_cases:
                docs = case["evidence"] if "evidence" in case else case.get("reranked_results", [])
                res = gate.evaluate(case["query"], docs or [])
                pred_val = res.decision.value
                y_pred.append(pred_val)
                if res.legacy_gate_accepted:
                    legacy_accepts += 1
                tl = res.risk_level.value
                by_tier.setdefault(tl, {"t": [], "p": []})
                by_tier[tl]["t"].append(case["expected_decision"])
                by_tier[tl]["p"].append(pred_val)

            gate_metrics = compute_gate_metrics(y_true, y_pred)
            tier_metrics = {
                lvl: compute_gate_metrics(d["t"], d["p"])
                for lvl, d in by_tier.items()
                if d["t"]
            }
            results[name] = {
                **gate_metrics,
                "status": "ok",
                "legacy_acceptance_rate": round(legacy_accepts / len(validated_cases), 4),
                "config_identity_status": cfg_summary["config_identity_status"],
                "config": cfg_summary,
                "risk_tier_metrics": tier_metrics,
            }
            output_signatures.setdefault(tuple(y_pred), []).append(name)
            if cfg_summary["config_identity_status"] == "known":
                cfg_key = json.dumps(cfg_summary, sort_keys=True, allow_nan=False)
                config_signatures.setdefault(cfg_key, []).append(name)
            else:
                opaque_variants.append(name)
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            failed_variants.append({"variant": name, "error": err_msg})
            results[name] = {
                "status": "failed",
                "error": err_msg,
            }

    identical_output_groups = [names for names in output_signatures.values() if len(names) > 1]
    identical_config_groups = [names for names in config_signatures.values() if len(names) > 1]
    warnings: List[str] = []
    if identical_config_groups:
        warnings.append(
            f"Identical variant configurations detected across {identical_config_groups}; cannot serve as independent ablation evidence."
        )
    if opaque_variants:
        warnings.append(
            f"Ablation variants {opaque_variants} contain opaque custom components or callables; static config equivalence is not claimed."
        )
    if identical_output_groups:
        warnings.append(
            f"Identical prediction outputs produced across variants {identical_output_groups}."
        )
    if failed_variants:
        warnings.append(f"{len(failed_variants)} ablation variant(s) failed during evaluation.")

    return {
        "total_cases": len(validated_cases),
        "evaluated_variants_count": len(variants) - len(failed_variants),
        "failed_variants_count": len(failed_variants),
        "failed_variants": failed_variants,
        "identical_config_groups": identical_config_groups,
        "opaque_config_variants": opaque_variants,
        "identical_output_groups": identical_output_groups,
        "variants": results,
        "warnings": warnings,
        "disclaimer": "Ablation outcomes reflect supplied cases only; not clinical validation.",
    }
