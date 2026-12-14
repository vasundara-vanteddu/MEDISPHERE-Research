"""
Configuration and retrieval-score normalization interfaces for medisphere-evidence.

All threshold defaults are explicitly marked as uncalibrated research starting
points and can be overridden or calibrated via configuration.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Callable, Dict, List, Optional, Tuple
import warnings


class ScoreScale(str, Enum):
    """Supported retrieval score distributions."""

    CROSS_ENCODER_LOGIT = "cross_encoder_logit"
    COSINE_SIMILARITY = "cosine_similarity"
    BM25 = "bm25"
    NORMALIZED = "normalized"
    RAW_UNCALIBRATED = "raw_uncalibrated"
    CUSTOM = "custom"


class ScoreValidationStatus(str, Enum):
    """Validation status emitted by checked retrieval-score normalization."""

    OK = "OK"
    NONFINITE = "NONFINITE"
    OUT_OF_DOMAIN = "OUT_OF_DOMAIN"
    INVALID_INPUT = "INVALID_INPUT"
    INVALID_NORMALIZED_OUTPUT = "INVALID_NORMALIZED_OUTPUT"
    UNKNOWN_SCALE = "UNKNOWN_SCALE"
    INVALID_SCORE_CONTRACT = "INVALID_SCORE_CONTRACT"


@dataclass(frozen=True)
class ScoreScaleSemantics:
    """
    Explicit semantic contract for a retrieval score scale.

    Documents expected input domain, boundedness, normalization assumptions,
    default probabilistic calibration status, and default HIGH-risk suitability.
    """

    scale: str
    domain_min: Optional[float]
    domain_max: Optional[float]
    is_bounded: bool
    normalization_applicable: bool
    is_calibrated_by_default: bool
    allows_high_risk_by_default: bool
    default_normalization_method: str
    assumptions: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scale": self.scale,
            "domain_min": self.domain_min,
            "domain_max": self.domain_max,
            "is_bounded": self.is_bounded,
            "normalization_applicable": self.normalization_applicable,
            "is_calibrated_by_default": self.is_calibrated_by_default,
            "allows_high_risk_by_default": self.allows_high_risk_by_default,
            "default_normalization_method": self.default_normalization_method,
            "assumptions": self.assumptions,
        }


BUILTIN_SCORE_SCALE_SEMANTICS: Dict[str, ScoreScaleSemantics] = {
    ScoreScale.CROSS_ENCODER_LOGIT.value: ScoreScaleSemantics(
        scale=ScoreScale.CROSS_ENCODER_LOGIT.value,
        domain_min=None,
        domain_max=None,
        is_bounded=False,
        normalization_applicable=True,
        is_calibrated_by_default=False,
        allows_high_risk_by_default=False,
        default_normalization_method="logistic_sigmoid",
        assumptions=(
            "Model-specific unbounded ranking logit; sigmoid transformation shifts "
            "monotonic rank onto (0, 1) and is NOT an empirically calibrated probability."
        ),
    ),
    ScoreScale.COSINE_SIMILARITY.value: ScoreScaleSemantics(
        scale=ScoreScale.COSINE_SIMILARITY.value,
        domain_min=-1.0,
        domain_max=1.0,
        is_bounded=True,
        normalization_applicable=True,
        is_calibrated_by_default=False,
        allows_high_risk_by_default=False,
        default_normalization_method="cosine_clamp_or_affine_rescale",
        assumptions=(
            "Vector cosine similarity strictly bounded in [-1.0, 1.0]; out-of-domain values "
            "are rejected rather than clamped, and similarity is NOT a calibrated probability."
        ),
    ),
    ScoreScale.BM25.value: ScoreScaleSemantics(
        scale=ScoreScale.BM25.value,
        domain_min=0.0,
        domain_max=None,
        is_bounded=False,
        normalization_applicable=True,
        is_calibrated_by_default=False,
        allows_high_risk_by_default=False,
        default_normalization_method="saturating_rational",
        assumptions=(
            "Unbounded lexical retrieval score nominally >= 0 (non-positive values map to 0.0); "
            "saturating transform x/(x+k) depends on corpus statistics and is NOT calibrated probability."
        ),
    ),
    ScoreScale.NORMALIZED.value: ScoreScaleSemantics(
        scale=ScoreScale.NORMALIZED.value,
        domain_min=0.0,
        domain_max=1.0,
        is_bounded=True,
        normalization_applicable=True,
        is_calibrated_by_default=False,
        allows_high_risk_by_default=False,
        default_normalization_method="unit_interval_passthrough_or_minmax",
        assumptions=(
            "Value nominally in [0.0, 1.0] (or configured [min_raw_score, max_raw_score]); "
            "unit-interval normalization alone does NOT establish probabilistic calibration."
        ),
    ),
    ScoreScale.RAW_UNCALIBRATED.value: ScoreScaleSemantics(
        scale=ScoreScale.RAW_UNCALIBRATED.value,
        domain_min=None,
        domain_max=None,
        is_bounded=False,
        normalization_applicable=False,
        is_calibrated_by_default=False,
        allows_high_risk_by_default=False,
        default_normalization_method="none_requires_explicit_normalizer",
        assumptions=(
            "Raw uncalibrated score with unknown semantics and no standardized domain or ranking "
            "interpretation; never transformed via arbitrary sigmoid/passthrough and cannot enter "
            "verified evidence or trigger conflicts/answers without an explicit normalizer or contract."
        ),
    ),
}


def get_score_scale_semantics(scale: Any) -> Optional[ScoreScaleSemantics]:
    """Return explicit built-in semantics for a declared scale, or None if unknown."""
    if isinstance(scale, ScoreScale):
        key = scale.value
    elif isinstance(scale, str):
        key = scale.strip().lower()
    else:
        return None
    if not key:
        return None
    return BUILTIN_SCORE_SCALE_SEMANTICS.get(key)


@dataclass(frozen=True)
class CalibrationProvenance:
    """
    Structured provenance describing how retrieval scores were calibrated.

    Note: The toolkit validates structural completeness of provenance metadata,
    not the empirical soundness or clinical validity of external calibration.
    """

    method: str
    calibration_dataset: str = ""
    validation_reference: str = ""
    calibrated_at: Optional[str] = None
    ece: Optional[float] = None
    notes: Optional[str] = None

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not isinstance(self.method, str) or not self.method.strip():
            errors.append("CalibrationProvenance.method must be a non-empty string.")
        elif self.method.strip().lower() in {"none", "unknown", "uncalibrated", "heuristic"}:
            errors.append(
                f"CalibrationProvenance.method='{self.method}' cannot assert empirical calibration."
            )

        has_dataset = isinstance(self.calibration_dataset, str) and bool(self.calibration_dataset.strip())
        has_ref = isinstance(self.validation_reference, str) and bool(self.validation_reference.strip())
        if not (has_dataset or has_ref):
            errors.append(
                "CalibrationProvenance requires non-empty calibration_dataset or validation_reference."
            )

        if self.ece is not None:
            if (
                isinstance(self.ece, bool)
                or not isinstance(self.ece, (int, float))
                or not math.isfinite(self.ece)
                or self.ece < 0.0
                or self.ece > 1.0
            ):
                errors.append("CalibrationProvenance.ece must be a finite float in [0.0, 1.0].")
        return errors

    def to_dict(self) -> Dict[str, Any]:
        ece_out: Optional[float] = None
        if (
            self.ece is not None
            and not isinstance(self.ece, bool)
            and isinstance(self.ece, (int, float))
            and math.isfinite(self.ece)
        ):
            ece_out = round(float(self.ece), 6)
        return {
            "method": self.method,
            "calibration_dataset": self.calibration_dataset,
            "validation_reference": self.validation_reference,
            "calibrated_at": self.calibrated_at,
            "ece": ece_out,
            "notes": self.notes,
        }


@dataclass
class ScoreContract:
    """
    Explicit score-scale and calibration contract supplied by a retriever integrator.

    Structural validation checks internal consistency and required provenance fields
    (`validate()`). It does NOT empirically verify statistical calibration quality.
    """

    scale_name: str
    normalization_method: str
    contract_id: Optional[str] = None
    domain_min: Optional[float] = None
    domain_max: Optional[float] = None
    is_bounded: Optional[bool] = None
    is_calibrated: bool = False
    calibration_provenance: Optional[CalibrationProvenance] = None
    allows_high_risk: Optional[bool] = None
    normalizer: Optional[Callable[[float], Any]] = None

    @property
    def is_empirically_verified_by_toolkit(self) -> bool:
        """Structural contract validation never proves empirical calibration correctness."""
        return False

    @property
    def effective_allows_high_risk(self) -> bool:
        if self.validate():
            return False
        if self.allows_high_risk is not None:
            return bool(self.allows_high_risk) and bool(self.is_calibrated)
        return bool(self.is_calibrated)

    def validate(self) -> List[str]:
        errors: List[str] = []
        if not isinstance(self.scale_name, str) or not self.scale_name.strip():
            errors.append("ScoreContract.scale_name must be a non-empty string.")
            norm_scale = ""
        else:
            norm_scale = self.scale_name.strip().lower()
            if norm_scale in {"unknown", "none", "null"}:
                errors.append(f"ScoreContract.scale_name='{self.scale_name}' is not an explicit valid scale.")

        if not isinstance(self.normalization_method, str) or not self.normalization_method.strip():
            errors.append("ScoreContract.normalization_method must be a non-empty string.")

        if self.contract_id is not None and (not isinstance(self.contract_id, str) or not self.contract_id.strip()):
            errors.append("ScoreContract.contract_id cannot be empty/whitespace when provided.")

        if self.normalizer is not None and not callable(self.normalizer):
            errors.append("ScoreContract.normalizer must be callable when provided.")

        recognized_builtin_with_transform = norm_scale in {
            ScoreScale.CROSS_ENCODER_LOGIT.value,
            ScoreScale.COSINE_SIMILARITY.value,
            ScoreScale.BM25.value,
            ScoreScale.NORMALIZED.value,
        }
        if norm_scale and not recognized_builtin_with_transform and self.normalizer is None:
            errors.append(
                f"ScoreContract for custom/unstandardized scale '{self.scale_name}' requires an explicit callable normalizer."
            )

        for bound_name, bound_val in (("domain_min", self.domain_min), ("domain_max", self.domain_max)):
            if bound_val is not None:
                if (
                    isinstance(bound_val, bool)
                    or not isinstance(bound_val, (int, float))
                    or not math.isfinite(bound_val)
                ):
                    errors.append(f"ScoreContract.{bound_name} must be a finite number.")

        valid_bounds = (
            self.domain_min is not None
            and self.domain_max is not None
            and not isinstance(self.domain_min, bool)
            and not isinstance(self.domain_max, bool)
            and isinstance(self.domain_min, (int, float))
            and isinstance(self.domain_max, (int, float))
            and math.isfinite(self.domain_min)
            and math.isfinite(self.domain_max)
        )
        if valid_bounds and self.domain_min >= self.domain_max:
            errors.append("ScoreContract.domain_min must be strictly less than domain_max.")

        if self.is_bounded is True and not valid_bounds:
            errors.append("ScoreContract with is_bounded=True must declare valid domain_min and domain_max.")
        if self.is_bounded is False and (self.domain_min is not None and self.domain_max is not None):
            errors.append("ScoreContract cannot declare is_bounded=False alongside both domain_min and domain_max.")

        if norm_scale == ScoreScale.COSINE_SIMILARITY.value:
            if self.domain_min is not None and not isinstance(self.domain_min, bool) and self.domain_min < -1.0:
                errors.append("Cosine similarity contract domain_min cannot be below -1.0.")
            if self.domain_max is not None and not isinstance(self.domain_max, bool) and self.domain_max > 1.0:
                errors.append("Cosine similarity contract domain_max cannot exceed 1.0.")
        elif norm_scale == ScoreScale.NORMALIZED.value:
            if self.domain_min is not None and not isinstance(self.domain_min, bool) and self.domain_min < 0.0:
                errors.append("Normalized contract domain_min cannot be below 0.0.")
            if self.domain_max is not None and not isinstance(self.domain_max, bool) and self.domain_max > 1.0:
                errors.append("Normalized contract domain_max cannot exceed 1.0.")

        if self.is_calibrated:
            if norm_scale in {ScoreScale.RAW_UNCALIBRATED.value, "unknown", "custom"}:
                errors.append(
                    f"ScoreContract cannot mark unstandardized scale '{self.scale_name}' as calibrated without an explicit calibrated scale name."
                )
            if self.calibration_provenance is None or not isinstance(self.calibration_provenance, CalibrationProvenance):
                errors.append("Calibrated ScoreContract requires a CalibrationProvenance object.")
            else:
                errors.extend(self.calibration_provenance.validate())
        else:
            if self.allows_high_risk is True:
                errors.append("ScoreContract cannot set allows_high_risk=True when is_calibrated=False.")

        return errors

    def is_valid(self) -> bool:
        return len(self.validate()) == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "scale_name": self.scale_name,
            "normalization_method": self.normalization_method,
            "domain_min": self.domain_min,
            "domain_max": self.domain_max,
            "is_bounded": self.is_bounded,
            "is_calibrated": self.is_calibrated,
            "allows_high_risk": self.effective_allows_high_risk,
            "is_empirically_verified_by_toolkit": self.is_empirically_verified_by_toolkit,
            "calibration_provenance": (
                self.calibration_provenance.to_dict() if self.calibration_provenance is not None else None
            ),
            "validation_errors": self.validate(),
        }


@dataclass(frozen=True)
class NormalizedScore:
    """
    Represents a retrieval score paired with its normalization provenance and
    validation status.

    Explicitly separates a monotonic normalized relevance score in [0, 1] from a
    calibrated probability.
    """

    raw_score: float
    normalized_score: float
    scale: str
    is_calibrated_probability: bool = False
    method: str = ""
    uncertainty_note: Optional[str] = None
    status: ScoreValidationStatus = ScoreValidationStatus.OK
    is_valid: bool = True
    raw_score_repr: Optional[str] = None
    contract_id: Optional[str] = None
    calibration_provenance: Optional[CalibrationProvenance] = None

    def to_dict(self) -> Dict[str, Any]:
        if self.raw_score_repr is not None:
            raw_out: Any = self.raw_score_repr
        elif isinstance(self.raw_score, bool):
            raw_out = repr(self.raw_score)
        elif isinstance(self.raw_score, (int, float)) and math.isfinite(self.raw_score):
            raw_out = round(float(self.raw_score), 6)
        else:
            raw_out = str(self.raw_score)

        is_ok_status = self.status == ScoreValidationStatus.OK
        has_valid_norm = (
            self.is_valid
            and is_ok_status
            and not isinstance(self.normalized_score, bool)
            and isinstance(self.normalized_score, (int, float))
            and math.isfinite(self.normalized_score)
            and 0.0 <= float(self.normalized_score) <= 1.0
        )
        if not has_valid_norm:
            norm_out = 0.0
            cal_out = False
        else:
            norm_out = round(float(self.normalized_score), 6)
            cal_out = bool(self.is_calibrated_probability)
        out: Dict[str, Any] = {
            "raw_score": raw_out,
            "normalized_score": norm_out,
            "scale": self.scale,
            "is_calibrated_probability": cal_out,
            "method": self.method,
            "uncertainty_note": self.uncertainty_note,
            "status": self.status.value,
            "is_valid": self.is_valid and has_valid_norm,
        }
        if self.contract_id is not None:
            out["contract_id"] = self.contract_id
        if self.calibration_provenance is not None:
            out["calibration_provenance"] = self.calibration_provenance.to_dict()
        return out


@dataclass
class ScoreNormalizationConfig:
    """
    Configuration for transforming arbitrary retriever scores onto [0, 1].

    IMPORTANT: Unless an empirically validated external calibrator is injected,
    normalized outputs represent heuristic relevance transformations—NOT
    calibrated posterior probabilities.
    """

    scale: ScoreScale = ScoreScale.CROSS_ENCODER_LOGIT
    sigmoid_midpoint: float = 5.0
    sigmoid_scale: float = 0.5
    bm25_saturation: float = 10.0
    cosine_clamp_negative: bool = True
    min_raw_score: float = 0.0
    max_raw_score: float = 1.0
    treat_unknown_as_uncalibrated: bool = True


def _sigmoid(x: float, midpoint: float, scale: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-scale * (x - midpoint)))
    except OverflowError:
        return 0.0 if x < midpoint else 1.0


def validate_custom_normalized_result(
    raw_score: float,
    result: Any,
    scale_hint: Optional[str] = None,
    score_contract: Optional[ScoreContract] = None,
) -> NormalizedScore:
    """
    Validate output from a custom normalizer callable or ScoreNormalizer.

    Enforces finite, non-Boolean normalized scores within [0.0, 1.0] without clamping,
    and rejects bare is_calibrated_probability=True claims unless backed by a
    structurally validated calibrated ScoreContract for that scale.
    """
    fallback_scale = scale_hint or ScoreScale.CUSTOM.value
    contract_errors = score_contract.validate() if score_contract is not None else []
    if score_contract is not None and contract_errors:
        return NormalizedScore(
            raw_score=raw_score if not isinstance(raw_score, bool) and isinstance(raw_score, (int, float)) and math.isfinite(raw_score) else float("nan"),
            normalized_score=0.0,
            scale=fallback_scale,
            is_calibrated_probability=False,
            method="rejected_invalid_score_contract",
            uncertainty_note=f"Invalid ScoreContract: {'; '.join(contract_errors)}",
            status=ScoreValidationStatus.INVALID_SCORE_CONTRACT,
            is_valid=False,
        )

    def _has_valid_calibrated_contract(target_scale: str) -> bool:
        if score_contract is None or contract_errors or not score_contract.is_calibrated:
            return False
        # Built-in contracts with normalizer=None own the built-in transformation directly and
        # must never grant calibrated status to an external custom normalizer output.
        if score_contract.normalizer is None:
            return False
        return target_scale.strip().lower() == score_contract.scale_name.strip().lower()

    if isinstance(result, NormalizedScore):
        if isinstance(result.raw_score, bool) or isinstance(result.normalized_score, bool):
            return NormalizedScore(
                raw_score=float(raw_score) if not isinstance(raw_score, bool) and math.isfinite(raw_score) else float("nan"),
                normalized_score=0.0,
                scale=result.scale or fallback_scale,
                is_calibrated_probability=False,
                method="rejected_custom_boolean",
                uncertainty_note="Custom normalizer returned a Boolean value; failed closed to 0.0.",
                status=ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT,
                is_valid=False,
                raw_score_repr=repr(result.raw_score) if isinstance(result.raw_score, bool) else result.raw_score_repr,
            )
        if not isinstance(result.normalized_score, (int, float)) or not math.isfinite(result.normalized_score):
            return NormalizedScore(
                raw_score=raw_score,
                normalized_score=0.0,
                scale=result.scale or fallback_scale,
                is_calibrated_probability=False,
                method="rejected_custom_nonfinite",
                uncertainty_note="Custom normalizer returned a non-finite normalized_score; failed closed to 0.0.",
                status=ScoreValidationStatus.NONFINITE,
                is_valid=False,
            )
        if not isinstance(result.raw_score, (int, float)) or not math.isfinite(result.raw_score):
            return NormalizedScore(
                raw_score=raw_score,
                normalized_score=0.0,
                scale=result.scale or fallback_scale,
                is_calibrated_probability=False,
                method="rejected_custom_nonfinite",
                uncertainty_note="Custom normalizer reported a non-finite raw_score; failed closed to 0.0.",
                status=ScoreValidationStatus.NONFINITE,
                is_valid=False,
            )
        if result.normalized_score < 0.0 or result.normalized_score > 1.0:
            return NormalizedScore(
                raw_score=raw_score,
                normalized_score=0.0,
                scale=result.scale or fallback_scale,
                is_calibrated_probability=False,
                method="rejected_custom_out_of_range",
                uncertainty_note=(
                    f"Custom normalizer returned out-of-range normalized_score ({result.normalized_score}) "
                    "outside [0.0, 1.0]; rejected without clamping."
                ),
                status=ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT,
                is_valid=False,
            )
        if not result.is_valid or result.status != ScoreValidationStatus.OK:
            eff_status = (
                ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT
                if result.status == ScoreValidationStatus.OK
                else result.status
            )
            return NormalizedScore(
                raw_score=result.raw_score,
                normalized_score=0.0,
                scale=result.scale or fallback_scale,
                is_calibrated_probability=False,
                method=result.method or "rejected_custom_invalid",
                uncertainty_note=(
                    result.uncertainty_note
                    or f"Custom normalizer marked score invalid ({eff_status.value}); failed closed to 0.0."
                ),
                status=eff_status,
                is_valid=False,
                raw_score_repr=result.raw_score_repr,
            )
        resolved_scale = (result.scale or fallback_scale).strip() or fallback_scale
        contract_backed = _has_valid_calibrated_contract(resolved_scale)
        if result.is_calibrated_probability and not contract_backed:
            stripped_note = "Bare is_calibrated_probability=True flag ignored without validated ScoreContract."
            combined_note = f"{result.uncertainty_note} {stripped_note}".strip() if result.uncertainty_note else stripped_note
            return NormalizedScore(
                raw_score=result.raw_score,
                normalized_score=result.normalized_score,
                scale=resolved_scale,
                is_calibrated_probability=False,
                method=result.method,
                uncertainty_note=combined_note,
                status=result.status,
                is_valid=True,
                raw_score_repr=result.raw_score_repr,
            )
        if contract_backed:
            assert score_contract is not None
            return NormalizedScore(
                raw_score=result.raw_score,
                normalized_score=result.normalized_score,
                scale=resolved_scale,
                is_calibrated_probability=True,
                method=result.method or score_contract.normalization_method,
                uncertainty_note=(
                    result.uncertainty_note
                    or "Calibrated per user ScoreContract (structural validation only; not independently verified by toolkit)."
                ),
                status=ScoreValidationStatus.OK,
                is_valid=True,
                raw_score_repr=result.raw_score_repr,
                contract_id=score_contract.contract_id,
                calibration_provenance=score_contract.calibration_provenance,
            )
        return result

    if isinstance(result, bool):
        return NormalizedScore(
            raw_score=raw_score,
            normalized_score=0.0,
            scale=fallback_scale,
            is_calibrated_probability=False,
            method="rejected_custom_boolean",
            uncertainty_note=f"Custom normalizer returned Boolean value ({result}); rejected without coercion.",
            status=ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT,
            is_valid=False,
        )

    try:
        custom_float = float(result)
    except (TypeError, ValueError):
        return NormalizedScore(
            raw_score=raw_score,
            normalized_score=0.0,
            scale=fallback_scale,
            is_calibrated_probability=False,
            method="rejected_custom_invalid",
            uncertainty_note=f"Custom normalizer returned non-numeric value ({result!r}); failed closed to 0.0.",
            status=ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT,
            is_valid=False,
        )

    if not math.isfinite(custom_float):
        return NormalizedScore(
            raw_score=raw_score,
            normalized_score=0.0,
            scale=fallback_scale,
            is_calibrated_probability=False,
            method="rejected_custom_nonfinite",
            uncertainty_note="Custom normalizer returned a non-finite value; failed closed to 0.0.",
            status=ScoreValidationStatus.NONFINITE,
            is_valid=False,
        )

    if custom_float < 0.0 or custom_float > 1.0:
        return NormalizedScore(
            raw_score=raw_score,
            normalized_score=0.0,
            scale=fallback_scale,
            is_calibrated_probability=False,
            method="rejected_custom_out_of_range",
            uncertainty_note=(
                f"Custom normalizer returned out-of-range normalized value ({custom_float}) "
                "outside [0.0, 1.0]; rejected without clamping."
            ),
            status=ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT,
            is_valid=False,
        )

    contract_backed = _has_valid_calibrated_contract(fallback_scale)
    if contract_backed:
        assert score_contract is not None
        return NormalizedScore(
            raw_score=raw_score,
            normalized_score=custom_float,
            scale=fallback_scale,
            is_calibrated_probability=True,
            method=score_contract.normalization_method,
            uncertainty_note="Calibrated per user ScoreContract (structural validation only; not independently verified by toolkit).",
            status=ScoreValidationStatus.OK,
            is_valid=True,
            contract_id=score_contract.contract_id,
            calibration_provenance=score_contract.calibration_provenance,
        )

    return NormalizedScore(
        raw_score=raw_score,
        normalized_score=custom_float,
        scale=fallback_scale,
        is_calibrated_probability=False,
        method="custom_callable",
        uncertainty_note="Custom normalizer applied; calibration status not asserted.",
        status=ScoreValidationStatus.OK,
        is_valid=True,
    )


def normalize_retrieval_score_checked(
    raw_score: Any,
    config: Optional[ScoreNormalizationConfig] = None,
    scale_override: Optional[Any] = None,
    custom_normalizer: Optional[Callable[[float], Any]] = None,
    raw_score_diagnostic: Optional[str] = None,
    score_contract: Optional[ScoreContract] = None,
) -> NormalizedScore:
    """
    Checked retrieval score normalization with explicit validation status and semantics.

    Rejects missing/empty/malformed/unknown scale declarations, Boolean or malformed
    inputs, non-finite scores (`NaN`, `+Inf`, `-Inf`), out-of-domain cosine similarity
    or contract-bounded values, invalid `ScoreContract` definitions, and invalid custom
    normalizer outputs outside `[0.0, 1.0]`.
    """
    cfg = config or ScoreNormalizationConfig()
    raw_scale = cfg.scale if scale_override is None else scale_override
    if isinstance(raw_scale, ScoreScale):
        active_scale = raw_scale.value
    elif isinstance(raw_scale, str):
        active_scale = raw_scale.strip().lower()
        if not active_scale or active_scale in {"unknown", "none", "null"}:
            return NormalizedScore(
                raw_score=float("nan"),
                normalized_score=0.0,
                scale=raw_scale if raw_scale.strip() else "missing_or_empty_scale",
                is_calibrated_probability=False,
                method="rejected_unknown_or_empty_scale",
                uncertainty_note=f"Missing, empty, or unknown score scale ({raw_scale!r}) rejected; failed closed to 0.0.",
                status=ScoreValidationStatus.UNKNOWN_SCALE,
                is_valid=False,
                raw_score_repr=raw_score_diagnostic,
            )
    else:
        return NormalizedScore(
            raw_score=float("nan"),
            normalized_score=0.0,
            scale=repr(raw_scale),
            is_calibrated_probability=False,
            method="rejected_malformed_scale",
            uncertainty_note=f"Malformed score scale metadata ({raw_scale!r}) rejected; failed closed to 0.0.",
            status=ScoreValidationStatus.UNKNOWN_SCALE,
            is_valid=False,
            raw_score_repr=raw_score_diagnostic,
        )

    contract_errors = score_contract.validate() if score_contract is not None else []
    if score_contract is not None and contract_errors:
        return NormalizedScore(
            raw_score=float("nan"),
            normalized_score=0.0,
            scale=active_scale,
            is_calibrated_probability=False,
            method="rejected_invalid_score_contract",
            uncertainty_note=f"ScoreContract failed structural validation: {'; '.join(contract_errors)}",
            status=ScoreValidationStatus.INVALID_SCORE_CONTRACT,
            is_valid=False,
            raw_score_repr=raw_score_diagnostic,
        )

    if raw_score_diagnostic is not None:
        return NormalizedScore(
            raw_score=float("nan"),
            normalized_score=0.0,
            scale=active_scale,
            is_calibrated_probability=False,
            method="rejected_invalid_input",
            uncertainty_note=(
                f"Malformed, missing, or Boolean retrieval score ({raw_score_diagnostic}) "
                "rejected; failed closed to 0.0."
            ),
            status=ScoreValidationStatus.INVALID_INPUT,
            is_valid=False,
            raw_score_repr=raw_score_diagnostic,
        )

    if isinstance(raw_score, bool):
        return NormalizedScore(
            raw_score=float("nan"),
            normalized_score=0.0,
            scale=active_scale,
            is_calibrated_probability=False,
            method="rejected_boolean_input",
            uncertainty_note=f"Boolean retrieval score ({raw_score!r}) rejected; failed closed to 0.0.",
            status=ScoreValidationStatus.INVALID_INPUT,
            is_valid=False,
            raw_score_repr=repr(raw_score),
        )

    if raw_score is None or (isinstance(raw_score, str) and not raw_score.strip()):
        return NormalizedScore(
            raw_score=float("nan"),
            normalized_score=0.0,
            scale=active_scale,
            is_calibrated_probability=False,
            method="rejected_invalid_input",
            uncertainty_note=f"Missing or empty retrieval score ({raw_score!r}) rejected; failed closed to 0.0.",
            status=ScoreValidationStatus.INVALID_INPUT,
            is_valid=False,
            raw_score_repr=repr(raw_score),
        )

    try:
        score_val = float(raw_score)
    except (TypeError, ValueError):
        return NormalizedScore(
            raw_score=float("nan"),
            normalized_score=0.0,
            scale=active_scale,
            is_calibrated_probability=False,
            method="rejected_invalid_input",
            uncertainty_note=f"Non-numeric retrieval score ({raw_score!r}) rejected; failed closed to 0.0.",
            status=ScoreValidationStatus.INVALID_INPUT,
            is_valid=False,
            raw_score_repr=repr(raw_score),
        )

    if not math.isfinite(score_val):
        return NormalizedScore(
            raw_score=score_val,
            normalized_score=0.0,
            scale=active_scale,
            is_calibrated_probability=False,
            method="rejected_nonfinite",
            uncertainty_note="Non-finite retrieval score (NaN or Inf) rejected; failed closed to 0.0.",
            status=ScoreValidationStatus.NONFINITE,
            is_valid=False,
        )

    contract_matches = (
        score_contract is not None
        and not contract_errors
        and active_scale == score_contract.scale_name.strip().lower()
    )

    if contract_matches:
        assert score_contract is not None
        if score_contract.domain_min is not None and score_val < score_contract.domain_min:
            return NormalizedScore(
                raw_score=score_val,
                normalized_score=0.0,
                scale=active_scale,
                is_calibrated_probability=False,
                method="rejected_contract_out_of_domain",
                uncertainty_note=(
                    f"Score ({score_val}) is below ScoreContract domain_min ({score_contract.domain_min})."
                ),
                status=ScoreValidationStatus.OUT_OF_DOMAIN,
                is_valid=False,
            )
        if score_contract.domain_max is not None and score_val > score_contract.domain_max:
            return NormalizedScore(
                raw_score=score_val,
                normalized_score=0.0,
                scale=active_scale,
                is_calibrated_probability=False,
                method="rejected_contract_out_of_domain",
                uncertainty_note=(
                    f"Score ({score_val}) exceeds ScoreContract domain_max ({score_contract.domain_max})."
                ),
                status=ScoreValidationStatus.OUT_OF_DOMAIN,
                is_valid=False,
            )

    if contract_matches and score_contract is not None and score_contract.normalizer is not None:
        try:
            result = score_contract.normalizer(score_val)
        except Exception as exc:
            return NormalizedScore(
                raw_score=score_val,
                normalized_score=0.0,
                scale=active_scale,
                is_calibrated_probability=False,
                method="rejected_normalizer_exception",
                uncertainty_note=(
                    f"ScoreContract normalizer raised {type(exc).__name__}: {exc}; failed closed to 0.0."
                ),
                status=ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT,
                is_valid=False,
            )
        return validate_custom_normalized_result(
            score_val,
            result,
            scale_hint=active_scale,
            score_contract=score_contract,
        )

    builtin_calibrated_contract_owns_transform = (
        contract_matches
        and score_contract is not None
        and score_contract.is_calibrated
        and score_contract.normalizer is None
    )

    if custom_normalizer is not None and not builtin_calibrated_contract_owns_transform:
        try:
            result = custom_normalizer(score_val)
        except Exception as exc:
            hint = active_scale if scale_override is not None else ScoreScale.CUSTOM.value
            return NormalizedScore(
                raw_score=score_val,
                normalized_score=0.0,
                scale=hint,
                is_calibrated_probability=False,
                method="rejected_normalizer_exception",
                uncertainty_note=(
                    f"Custom score normalizer raised {type(exc).__name__}: {exc}; failed closed to 0.0."
                ),
                status=ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT,
                is_valid=False,
            )
        hint = active_scale if scale_override is not None else ScoreScale.CUSTOM.value
        return validate_custom_normalized_result(
            score_val,
            result,
            scale_hint=hint,
            score_contract=score_contract if contract_matches else None,
        )

    def _finalize_builtin(
        norm_val: float,
        scale_name: str,
        method_name: str,
        default_note: str,
    ) -> NormalizedScore:
        if contract_matches and score_contract is not None and score_contract.is_calibrated:
            return NormalizedScore(
                raw_score=score_val,
                normalized_score=norm_val,
                scale=scale_name,
                is_calibrated_probability=True,
                method=score_contract.normalization_method or method_name,
                uncertainty_note=(
                    f"Calibrated per user ScoreContract ({score_contract.contract_id or score_contract.calibration_provenance.calibration_dataset}); "
                    "structural validation only, not independently verified by toolkit."
                ),
                status=ScoreValidationStatus.OK,
                is_valid=True,
                contract_id=score_contract.contract_id,
                calibration_provenance=score_contract.calibration_provenance,
            )
        return NormalizedScore(
            raw_score=score_val,
            normalized_score=norm_val,
            scale=scale_name,
            is_calibrated_probability=False,
            method=method_name,
            uncertainty_note=default_note,
            status=ScoreValidationStatus.OK,
            is_valid=True,
        )

    if active_scale == ScoreScale.CROSS_ENCODER_LOGIT.value:
        norm = _sigmoid(score_val, cfg.sigmoid_midpoint, cfg.sigmoid_scale)
        return _finalize_builtin(
            norm,
            ScoreScale.CROSS_ENCODER_LOGIT.value,
            f"sigmoid(midpoint={cfg.sigmoid_midpoint}, scale={cfg.sigmoid_scale})",
            "Cross-encoder logit sigmoid mapping is monotonic, not an empirically calibrated probability.",
        )

    if active_scale == ScoreScale.COSINE_SIMILARITY.value:
        if score_val < -1.0 or score_val > 1.0:
            return NormalizedScore(
                raw_score=score_val,
                normalized_score=0.0,
                scale=ScoreScale.COSINE_SIMILARITY.value,
                is_calibrated_probability=False,
                method="rejected_cosine_out_of_domain",
                uncertainty_note=(
                    f"Out-of-domain cosine similarity score ({score_val}) is outside valid [-1.0, 1.0] range; "
                    "rejected rather than silently clamped."
                ),
                status=ScoreValidationStatus.OUT_OF_DOMAIN,
                is_valid=False,
            )
        if cfg.cosine_clamp_negative:
            norm = max(0.0, min(1.0, score_val))
            method = "cosine_clamped_[0,1]"
        else:
            norm = max(0.0, min(1.0, (score_val + 1.0) / 2.0))
            method = "cosine_rescaled_[-1,1]"
        return _finalize_builtin(
            norm,
            ScoreScale.COSINE_SIMILARITY.value,
            method,
            "Cosine similarity is geometry-dependent and uncalibrated as probability.",
        )

    if active_scale == ScoreScale.BM25.value:
        k = max(1e-6, cfg.bm25_saturation)
        norm = 0.0 if score_val <= 0.0 else score_val / (score_val + k)
        return _finalize_builtin(
            norm,
            ScoreScale.BM25.value,
            f"bm25_saturating(k={k})",
            "BM25 scores depend on corpus length/IDF; saturating transform is heuristic and uncalibrated.",
        )

    if active_scale == ScoreScale.NORMALIZED.value:
        min_raw = cfg.min_raw_score
        max_raw = cfg.max_raw_score
        if (
            isinstance(min_raw, bool)
            or isinstance(max_raw, bool)
            or not isinstance(min_raw, (int, float))
            or not isinstance(max_raw, (int, float))
            or not math.isfinite(min_raw)
            or not math.isfinite(max_raw)
            or max_raw <= min_raw
        ):
            return NormalizedScore(
                raw_score=score_val,
                normalized_score=0.0,
                scale=ScoreScale.NORMALIZED.value,
                is_calibrated_probability=False,
                method="rejected_invalid_normalized_bounds",
                uncertainty_note=(
                    f"Invalid ScoreNormalizationConfig bounds [{min_raw}, {max_raw}]; failed closed to 0.0."
                ),
                status=ScoreValidationStatus.INVALID_INPUT,
                is_valid=False,
            )
        domain_low = float(min_raw)
        domain_high = float(max_raw)
        if score_val < domain_low or score_val > domain_high:
            return NormalizedScore(
                raw_score=score_val,
                normalized_score=0.0,
                scale=ScoreScale.NORMALIZED.value,
                is_calibrated_probability=False,
                method="rejected_normalized_out_of_domain",
                uncertainty_note=(
                    f"Out-of-domain normalized score ({score_val}) is outside declared "
                    f"[{domain_low}, {domain_high}] range; rejected rather than silently clamped."
                ),
                status=ScoreValidationStatus.OUT_OF_DOMAIN,
                is_valid=False,
            )
        has_custom_bounds = domain_low != 0.0 or domain_high != 1.0
        if has_custom_bounds:
            norm = (score_val - domain_low) / (domain_high - domain_low)
            method = f"min_max_[{domain_low},{domain_high}]"
        else:
            norm = float(score_val)
            method = "pre_normalized_[0,1]"
        return _finalize_builtin(
            norm,
            ScoreScale.NORMALIZED.value,
            method,
            "Pre-normalized score accepted within declared domain; unit range alone does not establish probabilistic calibration.",
        )

    if active_scale == ScoreScale.RAW_UNCALIBRATED.value:
        return NormalizedScore(
            raw_score=score_val,
            normalized_score=0.0,
            scale=ScoreScale.RAW_UNCALIBRATED.value,
            is_calibrated_probability=False,
            method="rejected_raw_uncalibrated_without_normalizer",
            uncertainty_note=(
                "RAW_UNCALIBRATED scores lack a standardized domain or monotonic transform; "
                "arbitrary sigmoid/passthrough is not applied and an explicit normalizer is required."
            ),
            status=ScoreValidationStatus.UNKNOWN_SCALE,
            is_valid=False,
        )

    if contract_matches and score_contract is not None:
        return NormalizedScore(
            raw_score=score_val,
            normalized_score=0.0,
            scale=active_scale,
            is_calibrated_probability=False,
            method="rejected_contract_missing_normalizer",
            uncertainty_note=(
                f"Custom ScoreContract '{active_scale}' lacks a callable normalizer; "
                "cannot fall back to built-in sigmoid or passthrough."
            ),
            status=ScoreValidationStatus.INVALID_SCORE_CONTRACT,
            is_valid=False,
        )

    return NormalizedScore(
        raw_score=score_val,
        normalized_score=0.0,
        scale=active_scale,
        is_calibrated_probability=False,
        method="rejected_unknown_scale",
        uncertainty_note=(
            f"Unknown retrieval score scale '{active_scale}' lacks semantics, custom normalizer, "
            "or validated ScoreContract; rejected safely."
        ),
        status=ScoreValidationStatus.UNKNOWN_SCALE,
        is_valid=False,
    )


def normalize_retrieval_score(
    raw_score: float,
    config: Optional[ScoreNormalizationConfig] = None,
    scale_override: Optional[str] = None,
    custom_normalizer: Optional[Callable[[float], Any]] = None,
    score_contract: Optional[ScoreContract] = None,
) -> NormalizedScore:
    """
    Backward-compatible score normalization wrapper.

    Prefer `normalize_retrieval_score_checked()` in new code to inspect
    `status` (`OK`, `NONFINITE`, `OUT_OF_DOMAIN`, `UNKNOWN_SCALE`, `INVALID_SCORE_CONTRACT`)
    directly. This wrapper fails closed (`normalized_score=0.0`) and emits a
    `RuntimeWarning` on invalid inputs.
    """
    result = normalize_retrieval_score_checked(
        raw_score=raw_score,
        config=config,
        scale_override=scale_override,
        custom_normalizer=custom_normalizer,
        score_contract=score_contract,
    )
    if not result.is_valid:
        warnings.warn(
            result.uncertainty_note or f"Invalid retrieval score ({result.status.value}).",
            RuntimeWarning,
            stacklevel=2,
        )
    return result


DEFAULT_STUDY_TYPE_WEIGHTS: Dict[str, float] = {
    "Systematic Review / Meta-Analysis": 1.00,
    "Randomized Controlled Trial": 0.90,
    "Clinical Trial": 0.80,
    "Cohort / Observational Study": 0.70,
    "Case-Control Study": 0.65,
    "Cross-Sectional Study": 0.55,
    "Review Article": 0.60,
    "Case Report / Series": 0.35,
    "In Vitro / Animal Study": 0.25,
    "Unknown / General Biomedical": 0.50,
}


@dataclass
class ValidityConfig:
    """
    Configurable weights for study-type prior and exponential recency decay.

    Note: Study design weight is a coarse evidence-pyramid heuristic, NOT a
    measure of methodological quality or risk of bias (e.g., GRADE).
    """

    type_weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_STUDY_TYPE_WEIGHTS))
    recency_decay: float = 0.035
    min_recency_weight: float = 0.40
    unknown_recency_weight: float = 0.50
    reference_year: Optional[int] = None
    retracted_weight_penalty: float = 0.0
    prefer_explicit_metadata: bool = True
    min_valid_year: int = 1665
    max_valid_year: Optional[int] = None


@dataclass
class RiskThresholds:
    """
    Threshold settings for a clinical risk tier.

    When evaluating cross-encoder logits (default MedCPT mode), `min_score` compares
    directly against the raw score and `min_normalized_relevance` is optional.
    When evaluating non-logit retriever scales (e.g. cosine, BM25, normalized),
    `min_normalized_relevance` can gate normalized scores independently of raw scale.
    """

    min_score: float
    min_quorum: int
    min_cumulative_validity: float
    min_paper_validity: float
    min_normalized_relevance: Optional[float] = None


DEFAULT_RISK_THRESHOLDS: Dict[str, RiskThresholds] = {
    "HIGH": RiskThresholds(
        min_score=6.0,
        min_quorum=2,
        min_cumulative_validity=0.80,
        min_paper_validity=0.25,
        min_normalized_relevance=0.60,
    ),
    "MEDIUM": RiskThresholds(
        min_score=5.0,
        min_quorum=2,
        min_cumulative_validity=0.55,
        min_paper_validity=0.20,
        min_normalized_relevance=0.50,
    ),
    "LOW": RiskThresholds(
        min_score=4.0,
        min_quorum=1,
        min_cumulative_validity=0.25,
        min_paper_validity=0.15,
        min_normalized_relevance=0.35,
    ),
}


class ApplicabilityEnforcementMode(str, Enum):
    """Operating mode for clinical evidence applicability enforcement in TriStateEvidenceGate."""

    DISABLED = "disabled"
    HIGH_RISK_ONLY = "high_risk_only"
    CONFIGURABLE = "configurable"


@dataclass
class RiskTierApplicabilityPolicy:
    """
    Per-risk-tier applicability eligibility and quorum policy.

    Explicitly separates human clinical participants, human secondary data
    (EHR/registries), human-derived laboratory materials (HeLa/PBMC/ex-vivo/organoids),
    animal, cell/tissue, non-cellular biological, computational/synthetic, mixed,
    unknown, and expression-of-concern sources.
    """

    enforce_eligibility: bool = False
    require_human_applicability: bool = False
    allow_human_participants: bool = True
    allow_human_secondary_data: bool = False
    allow_human_derived_material: bool = False
    allow_animal: bool = True
    allow_cell_tissue: bool = True
    allow_non_cellular_biological: bool = True
    allow_computational_synthetic: bool = True
    allow_mixed: bool = True
    allow_unknown: bool = True
    abstain_on_unknown: bool = False
    allow_expression_of_concern_in_quorum: bool = False
    emit_scope_warnings: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enforce_eligibility": bool(self.enforce_eligibility),
            "require_human_applicability": bool(self.require_human_applicability),
            "allow_human_participants": bool(self.allow_human_participants),
            "allow_human_secondary_data": bool(self.allow_human_secondary_data),
            "allow_human_derived_material": bool(self.allow_human_derived_material),
            "allow_animal": bool(self.allow_animal),
            "allow_cell_tissue": bool(self.allow_cell_tissue),
            "allow_non_cellular_biological": bool(self.allow_non_cellular_biological),
            "allow_computational_synthetic": bool(self.allow_computational_synthetic),
            "allow_mixed": bool(self.allow_mixed),
            "allow_unknown": bool(self.allow_unknown),
            "abstain_on_unknown": bool(self.abstain_on_unknown),
            "allow_expression_of_concern_in_quorum": bool(self.allow_expression_of_concern_in_quorum),
            "emit_scope_warnings": bool(self.emit_scope_warnings),
        }


def _default_high_risk_applicability_policy() -> RiskTierApplicabilityPolicy:
    return RiskTierApplicabilityPolicy(
        enforce_eligibility=True,
        require_human_applicability=True,
        allow_human_participants=True,
        allow_human_secondary_data=False,
        allow_human_derived_material=False,
        allow_animal=False,
        allow_cell_tissue=False,
        allow_non_cellular_biological=False,
        allow_computational_synthetic=False,
        allow_mixed=False,
        allow_unknown=False,
        abstain_on_unknown=True,
        allow_expression_of_concern_in_quorum=False,
        emit_scope_warnings=True,
    )


def _default_medium_risk_applicability_policy() -> RiskTierApplicabilityPolicy:
    return RiskTierApplicabilityPolicy(
        enforce_eligibility=False,
        require_human_applicability=False,
        allow_human_participants=True,
        allow_human_secondary_data=True,
        allow_human_derived_material=True,
        allow_animal=True,
        allow_cell_tissue=True,
        allow_non_cellular_biological=True,
        allow_computational_synthetic=True,
        allow_mixed=True,
        allow_unknown=True,
        abstain_on_unknown=False,
        allow_expression_of_concern_in_quorum=False,
        emit_scope_warnings=True,
    )


def _default_low_risk_applicability_policy() -> RiskTierApplicabilityPolicy:
    return RiskTierApplicabilityPolicy(
        enforce_eligibility=False,
        require_human_applicability=False,
        allow_human_participants=True,
        allow_human_secondary_data=True,
        allow_human_derived_material=True,
        allow_animal=True,
        allow_cell_tissue=True,
        allow_non_cellular_biological=True,
        allow_computational_synthetic=True,
        allow_mixed=True,
        allow_unknown=True,
        abstain_on_unknown=False,
        allow_expression_of_concern_in_quorum=False,
        emit_scope_warnings=True,
    )


@dataclass
class ApplicabilityPolicyConfig:
    """
    Configurable applicability eligibility policy across HIGH, MEDIUM, and LOW risk tiers.

    Default `CONFIGURABLE` mode enforces conservative HIGH-risk human-evidence requirements
    while preserving permissive warning-tracked LOW and MEDIUM research workflows.
    Setting `mode=ApplicabilityEnforcementMode.DISABLED` restores Phase 4 observational-only mode.
    """

    mode: ApplicabilityEnforcementMode = ApplicabilityEnforcementMode.CONFIGURABLE
    high_risk: RiskTierApplicabilityPolicy = field(default_factory=_default_high_risk_applicability_policy)
    medium_risk: RiskTierApplicabilityPolicy = field(default_factory=_default_medium_risk_applicability_policy)
    low_risk: RiskTierApplicabilityPolicy = field(default_factory=_default_low_risk_applicability_policy)

    def for_risk_level(self, risk_level: Any) -> RiskTierApplicabilityPolicy:
        lvl = risk_level.value if hasattr(risk_level, "value") else str(risk_level).upper()
        if lvl == "HIGH":
            return self.high_risk
        if lvl == "MEDIUM":
            return self.medium_risk
        return self.low_risk

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode.value,
            "high_risk": self.high_risk.to_dict(),
            "medium_risk": self.medium_risk.to_dict(),
            "low_risk": self.low_risk.to_dict(),
        }


@dataclass
class GateConfig:
    """
    Top-level configuration for TriStateEvidenceGate.
    """

    risk_thresholds: Dict[str, RiskThresholds] = field(
        default_factory=lambda: {k: RiskThresholds(**vars(v)) for k, v in DEFAULT_RISK_THRESHOLDS.items()}
    )
    score_normalization: ScoreNormalizationConfig = field(default_factory=ScoreNormalizationConfig)
    validity: ValidityConfig = field(default_factory=ValidityConfig)
    # None aligns conflict screening with all candidates admitted as valid by the gate's
    # per-paper validity threshold (fixing P0-C); explicit float values remain honored.
    min_validity_for_conflict: Optional[float] = None
    legacy_relevance_threshold: float = 5.0
    legacy_min_evidence: int = 2
    # When True, raw_score >= tier.min_score matches legacy MedCPT logit behavior.
    # When False for non-logit scales, uses tier.min_normalized_relevance if set.
    enforce_raw_score_for_all_scales: bool = False
    thresholds_calibrated: bool = False
    legacy_compatibility_mode: bool = False
    score_contract: Optional[ScoreContract] = None
    require_calibrated_contract_for_high_risk: bool = True
    allow_uncalibrated_high_risk: bool = False
    emit_applicability_reason_codes: bool = False
    applicability_policy: ApplicabilityPolicyConfig = field(default_factory=ApplicabilityPolicyConfig)
    quarantine_expression_of_concern: bool = True
