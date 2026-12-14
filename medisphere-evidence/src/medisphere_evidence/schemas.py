"""
Core schemas and normalized evidence/provenance containers for medisphere-evidence.

These dataclasses carry explicit uncertainty and provenance information so
downstream RAG applications never mistake missing metadata or uncalibrated
retrieval scores for validated clinical certainty.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Mapping, Optional, Set

from medisphere_evidence.config import NormalizedScore
from medisphere_evidence.reason_codes import ReasonCode


class EligibilityStatus(str, Enum):
    """Unified lifecycle and eligibility status of a retrieved evidence candidate."""

    RETRIEVED = "RETRIEVED"
    INVALID = "INVALID"
    QUARANTINED = "QUARANTINED"
    VALID_BUT_INELIGIBLE = "VALID_BUT_INELIGIBLE"
    ELIGIBLE = "ELIGIBLE"
    QUORUM_ELIGIBLE = "QUORUM_ELIGIBLE"


def _clone_metadata_value(value: Any, _seen: Optional[Set[int]] = None) -> Any:
    """
    Deep-copy caller metadata containers so caller mutations cannot affect an
    already-constructed EvidenceItem, while safely breaking cycles and preserving
    valid immutable leaves.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    seen = _seen if _seen is not None else set()
    obj_id = id(value)

    if isinstance(value, Mapping):
        if obj_id in seen:
            return "[cyclic_reference]"
        seen.add(obj_id)
        try:
            return {k: _clone_metadata_value(v, seen) for k, v in value.items()}
        finally:
            seen.discard(obj_id)

    if isinstance(value, list):
        if obj_id in seen:
            return "[cyclic_reference]"
        seen.add(obj_id)
        try:
            return [_clone_metadata_value(item, seen) for item in value]
        finally:
            seen.discard(obj_id)

    if isinstance(value, tuple):
        if obj_id in seen:
            return ("[cyclic_reference]",)
        seen.add(obj_id)
        try:
            return tuple(_clone_metadata_value(item, seen) for item in value)
        finally:
            seen.discard(obj_id)

    if isinstance(value, set):
        if obj_id in seen:
            return "[cyclic_reference]"
        seen.add(obj_id)
        try:
            return {_clone_metadata_value(item, seen) for item in value}
        finally:
            seen.discard(obj_id)

    return value


def _sanitize_json_value(value: Any, _seen: Optional[Set[int]] = None) -> Any:
    """
    Recursively convert metadata into strictly JSON-safe values without mutating
    the caller's objects or looping on cyclic containers.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)

    seen = _seen if _seen is not None else set()
    obj_id = id(value)
    if isinstance(value, Mapping):
        if obj_id in seen:
            return "[cyclic_reference]"
        seen.add(obj_id)
        try:
            return {str(k): _sanitize_json_value(v, seen) for k, v in value.items()}
        finally:
            seen.discard(obj_id)

    if isinstance(value, (list, tuple, set)):
        if obj_id in seen:
            return "[cyclic_reference]"
        seen.add(obj_id)
        try:
            items = sorted(value, key=lambda x: str(x)) if isinstance(value, set) else value
            return [_sanitize_json_value(item, seen) for item in items]
        finally:
            seen.discard(obj_id)

    return f"<unsupported:{type(value).__name__}>"


def _parse_evidence_score(raw_value: Any) -> tuple:
    """
    Parse an incoming raw retrieval score without silently accepting Booleans,
    None, malformed strings, or arbitrary objects.
    Returns (float_score, raw_invalid_diagnostic_or_None).
    """
    if isinstance(raw_value, bool) or raw_value is None:
        return float("nan"), repr(raw_value)
    if isinstance(raw_value, (int, float)):
        return float(raw_value), None
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if not stripped:
            return float("nan"), repr(raw_value)
        try:
            return float(stripped), None
        except ValueError:
            return float("nan"), repr(raw_value)
    return float("nan"), repr(raw_value)


@dataclass
class EvidenceItem:
    """
    Retriever-agnostic representation of a retrieved biomedical document or chunk.

    Supports arbitrary external retrievers (FAISS, BM25, hybrid, vector DBs, APIs)
    without assuming PubMed corpus formatting or MedCPT logits.
    """

    source_id: str
    text: str
    score: float
    title: str = ""
    source_type: str = "generic"
    score_scale: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw_score_diagnostic: Optional[str] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.raw_score_diagnostic is None:
            parsed_score, diag = _parse_evidence_score(self.score)
            self.score = parsed_score
            if diag is not None:
                self.raw_score_diagnostic = diag
        if isinstance(self.metadata, Mapping):
            self.metadata = _clone_metadata_value(dict(self.metadata))
        else:
            self.metadata = {}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EvidenceItem":
        """
        Normalize a dict-like document from MEDISPHERE or an external retriever.

        Recognizes keys such as:
          - source_id / pmid / id / doc_id
          - text / abstract / content / passage
          - title
          - score
          - metadata (nested dict) plus top-level publication_year, year,
            publication_type, study_type, is_retracted, has_expression_of_concern,
            journal, source_type, score_scale
        """
        if isinstance(raw, cls):
            return raw

        source_id = (
            raw.get("source_id")
            or raw.get("pmid")
            or raw.get("id")
            or raw.get("doc_id")
            or ""
        )
        text = (
            raw.get("text")
            or raw.get("abstract")
            or raw.get("content")
            or raw.get("passage")
            or ""
        )
        title = raw.get("title") or ""
        if "score" in raw:
            score, raw_diag = _parse_evidence_score(raw["score"])
        else:
            score, raw_diag = 0.0, None
        source_type = raw.get("source_type") or ("pubmed" if "pmid" in raw else "generic")
        score_scale = raw.get("score_scale")

        nested_meta = raw.get("metadata")
        meta: Dict[str, Any] = _clone_metadata_value(dict(nested_meta)) if isinstance(nested_meta, Mapping) else {}

        # Preserve top-level provenance and applicability hints without overwriting
        # explicitly supplied nested metadata or inserting empty top-level strings.
        for key in (
            "publication_year",
            "year",
            "publication_type",
            "study_type",
            "study_design",
            "pub_type",
            "is_retracted",
            "has_expression_of_concern",
            "retraction_verified",
            "retraction_checked",
            "retraction_source",
            "retraction_signal",
            "comments_corrections",
            "pubtype",
            "publication_types",
            "journal",
            "population",
            "setting",
            "human_subject_status",
            "evidence_applicability",
            "applicability",
            "organism",
            "species",
            "mesh_terms",
            "intervention",
            "comparator",
            "outcome",
            "duration",
            "validity_weight",
            "metadata_source",
        ):
            if key not in raw or key in meta or raw[key] is None:
                continue
            val = raw[key]
            if isinstance(val, str) and not val.strip():
                continue
            if isinstance(val, (list, tuple, set)) and len(val) == 0:
                continue
            meta[key] = _clone_metadata_value(val)

        return cls(
            source_id=str(source_id),
            text=str(text),
            score=score,
            title=str(title),
            source_type=str(source_type),
            score_scale=str(score_scale) if score_scale is not None else None,
            metadata=meta,
            raw_score_diagnostic=raw_diag,
        )

    def to_legacy_doc(self) -> Dict[str, Any]:
        """Convert back to a host-compatible dict retaining both generic and legacy keys."""
        out: Dict[str, Any] = {
            "source_id": self.source_id,
            "pmid": self.source_id,
            "title": self.title,
            "text": self.text,
            "abstract": self.text,
            "score": self.score,
            "source_type": self.source_type,
        }
        if self.raw_score_diagnostic is not None:
            out["raw_score_diagnostic"] = self.raw_score_diagnostic
        if self.score_scale is not None:
            out["score_scale"] = self.score_scale
        if self.metadata:
            out["metadata"] = _clone_metadata_value(dict(self.metadata))
            if "validity_weight" in self.metadata:
                out["validity_weight"] = _clone_metadata_value(self.metadata["validity_weight"])
        return out


@dataclass
class UncertaintyInfo:
    """
    First-class uncertainty & provenance report attached to every GateResult.
    """

    missing_metadata_sources: List[str] = field(default_factory=list)
    unknown_year_sources: List[str] = field(default_factory=list)
    unknown_study_design_sources: List[str] = field(default_factory=list)
    unverified_retraction_sources: List[str] = field(default_factory=list)
    metadata_retrieved_sources: List[str] = field(default_factory=list)
    retraction_checked_sources: List[str] = field(default_factory=list)
    retraction_verified_sources: List[str] = field(default_factory=list)
    retraction_confirmed_sources: List[str] = field(default_factory=list)
    missing_pico_sources: List[str] = field(default_factory=list)
    uncalibrated_score_scales: List[str] = field(default_factory=list)
    invalid_score_sources: List[str] = field(default_factory=list)
    unknown_score_scale_sources: List[str] = field(default_factory=list)
    missing_calibration_sources: List[str] = field(default_factory=list)
    non_human_evidence_sources: List[str] = field(default_factory=list)
    unknown_applicability_sources: List[str] = field(default_factory=list)
    conflicting_applicability_sources: List[str] = field(default_factory=list)
    human_derived_material_sources: List[str] = field(default_factory=list)
    human_secondary_data_sources: List[str] = field(default_factory=list)
    inferred_applicability_sources: List[str] = field(default_factory=list)
    applicability_enforcement_mode: str = "configurable"
    applicability_policy_applied: Optional[Dict[str, Any]] = None
    applicability_eligible_sources: List[str] = field(default_factory=list)
    applicability_excluded_sources: List[str] = field(default_factory=list)
    applicability_quorum_sources: List[str] = field(default_factory=list)
    expression_of_concern_excluded_sources: List[str] = field(default_factory=list)
    invalid_score_contract: bool = False
    score_contract_errors: List[str] = field(default_factory=list)
    high_risk_score_authorization_blocked: bool = False
    configured_contract_id: Optional[str] = None
    configured_contract_scale: Optional[str] = None
    calibrated_contract_id: Optional[str] = None
    calibration_method: Optional[str] = None
    calibration_provenance: Optional[Dict[str, Any]] = None
    calibrated_sources: List[str] = field(default_factory=list)
    heuristic_components_used: List[str] = field(default_factory=list)
    thresholds_calibrated: bool = False
    risk_initial_level: Optional[str] = None
    risk_final_level: Optional[str] = None
    risk_downgraded: bool = False
    risk_downgrade_reason: Optional[str] = None
    risk_rationale_uncertain: bool = False
    warnings: List[str] = field(default_factory=list)

    @property
    def has_uncertainty(self) -> bool:
        return bool(
            self.missing_metadata_sources
            or self.unknown_year_sources
            or self.unknown_study_design_sources
            or self.unverified_retraction_sources
            or self.missing_pico_sources
            or self.uncalibrated_score_scales
            or self.invalid_score_sources
            or self.unknown_score_scale_sources
            or self.missing_calibration_sources
            or self.unknown_applicability_sources
            or self.conflicting_applicability_sources
            or self.applicability_excluded_sources
            or self.expression_of_concern_excluded_sources
            or self.inferred_applicability_sources
            or self.invalid_score_contract
            or self.score_contract_errors
            or self.high_risk_score_authorization_blocked
            or self.heuristic_components_used
            or self.risk_downgraded
            or self.risk_rationale_uncertain
            or not self.thresholds_calibrated
            or self.warnings
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_uncertainty": self.has_uncertainty,
            "missing_metadata_sources": list(self.missing_metadata_sources),
            "unknown_year_sources": list(self.unknown_year_sources),
            "unknown_study_design_sources": list(self.unknown_study_design_sources),
            "unverified_retraction_sources": list(self.unverified_retraction_sources),
            "metadata_retrieved_sources": list(self.metadata_retrieved_sources),
            "retraction_checked_sources": list(self.retraction_checked_sources),
            "retraction_verified_sources": list(self.retraction_verified_sources),
            "retraction_confirmed_sources": list(self.retraction_confirmed_sources),
            "missing_pico_sources": list(self.missing_pico_sources),
            "uncalibrated_score_scales": list(self.uncalibrated_score_scales),
            "invalid_score_sources": list(self.invalid_score_sources),
            "unknown_score_scale_sources": list(self.unknown_score_scale_sources),
            "missing_calibration_sources": list(self.missing_calibration_sources),
            "non_human_evidence_sources": list(self.non_human_evidence_sources),
            "unknown_applicability_sources": list(self.unknown_applicability_sources),
            "conflicting_applicability_sources": list(self.conflicting_applicability_sources),
            "human_derived_material_sources": list(self.human_derived_material_sources),
            "human_secondary_data_sources": list(self.human_secondary_data_sources),
            "inferred_applicability_sources": list(self.inferred_applicability_sources),
            "applicability_enforcement_mode": self.applicability_enforcement_mode,
            "applicability_policy_applied": (
                _sanitize_json_value(self.applicability_policy_applied)
                if self.applicability_policy_applied is not None
                else None
            ),
            "applicability_eligible_sources": list(self.applicability_eligible_sources),
            "applicability_excluded_sources": list(self.applicability_excluded_sources),
            "applicability_quorum_sources": list(self.applicability_quorum_sources),
            "expression_of_concern_excluded_sources": list(self.expression_of_concern_excluded_sources),
            "invalid_score_contract": self.invalid_score_contract,
            "score_contract_errors": list(self.score_contract_errors),
            "high_risk_score_authorization_blocked": self.high_risk_score_authorization_blocked,
            "configured_contract_id": self.configured_contract_id,
            "configured_contract_scale": self.configured_contract_scale,
            "calibrated_contract_id": self.calibrated_contract_id,
            "calibration_method": self.calibration_method,
            "calibration_provenance": (
                _sanitize_json_value(self.calibration_provenance)
                if self.calibration_provenance is not None
                else None
            ),
            "calibrated_sources": list(self.calibrated_sources),
            "heuristic_components_used": list(self.heuristic_components_used),
            "thresholds_calibrated": self.thresholds_calibrated,
            "risk_initial_level": self.risk_initial_level,
            "risk_final_level": self.risk_final_level,
            "risk_downgraded": bool(self.risk_downgraded),
            "risk_downgrade_reason": self.risk_downgrade_reason,
            "risk_rationale_uncertain": bool(self.risk_rationale_uncertain),
            "warnings": list(self.warnings),
        }


@dataclass
class DecisionTraceStep:
    """Single step in a traceable evidence verification decision trace."""

    stage: str
    outcome: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "outcome": self.outcome,
            "details": _sanitize_json_value(dict(self.details)),
        }


@dataclass
class EvaluatedEvidence:
    """Evaluation details for one candidate evidence item."""

    item: EvidenceItem
    normalized_score: NormalizedScore
    metadata: Dict[str, Any]
    composite_validity: float
    status: str  # "verified" | "quarantined"
    quarantine_reason: Optional[str] = None
    reason_codes: List[ReasonCode] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        out = self.item.to_legacy_doc()
        raw_val = out.get("score")
        raw_diag = getattr(self.item, "raw_score_diagnostic", None)
        if (
            raw_diag is not None
            or isinstance(raw_val, bool)
            or not isinstance(raw_val, (int, float))
            or not math.isfinite(raw_val)
        ):
            out["raw_score"] = (
                raw_diag
                if raw_diag is not None
                else self.normalized_score.to_dict()["raw_score"]
            )
            out["score"] = None

        raw_weight = self.metadata.get("validity_weight", 0.0)
        safe_weight = (
            float(raw_weight)
            if not isinstance(raw_weight, bool)
            and isinstance(raw_weight, (int, float))
            and math.isfinite(raw_weight)
            else 0.0
        )
        safe_comp = (
            self.composite_validity
            if not isinstance(self.composite_validity, bool)
            and isinstance(self.composite_validity, (int, float))
            and math.isfinite(self.composite_validity)
            else 0.0
        )
        score_norm_dict = self.normalized_score.to_dict()
        safe_norm = round(float(score_norm_dict["normalized_score"]), 3)
        sanitized_metadata = _sanitize_json_value(dict(self.metadata))

        out["metadata"] = sanitized_metadata
        out["validity_weight"] = safe_weight
        out["composite_validity"] = safe_comp
        out["normalized_relevance"] = safe_norm
        out["score_normalization"] = score_norm_dict
        out["status"] = self.status
        out["reason_codes"] = [rc.value for rc in self.reason_codes]
        if self.quarantine_reason:
            out["quarantine_reason"] = self.quarantine_reason
        return out
