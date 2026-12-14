"""
Document metadata extraction, provenance tracking, and validity weighting.

Accepts both:
1. Generic external `EvidenceItem` or dict objects with optional `metadata`.
2. Optional precomputed metadata cache dictionaries (e.g. NCBI eSummary cache).
3. Conservative rule-based NLP fallback when structured metadata is absent.

Missing publication years remain explicitly unverified (`is_year_verified=False`).
Unverified retraction status is reported explicitly (`retraction_verified=False`).
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from medisphere_evidence.applicability import (
    StructuredApplicability,
    assess_evidence_applicability,
    classify_evidence_applicability,
)
from medisphere_evidence.config import DEFAULT_STUDY_TYPE_WEIGHTS
from medisphere_evidence.schemas import _sanitize_json_value


class StudyType(str, Enum):
    META_ANALYSIS = "Systematic Review / Meta-Analysis"
    RCT = "Randomized Controlled Trial"
    CLINICAL_TRIAL = "Clinical Trial"
    COHORT = "Cohort / Observational Study"
    CASE_CONTROL = "Case-Control Study"
    CROSS_SECTIONAL = "Cross-Sectional Study"
    REVIEW = "Review Article"
    CASE_REPORT = "Case Report / Series"
    PRECLINICAL = "In Vitro / Animal Study"
    UNKNOWN = "Unknown / General Biomedical"


STUDY_TYPE_ALIASES: Dict[str, str] = {
    "meta_analysis": StudyType.META_ANALYSIS.value,
    "meta-analysis": StudyType.META_ANALYSIS.value,
    "systematic_review": StudyType.META_ANALYSIS.value,
    "systematic review": StudyType.META_ANALYSIS.value,
    "systematic review / meta-analysis": StudyType.META_ANALYSIS.value,
    "randomized_controlled_trial": StudyType.RCT.value,
    "randomized controlled trial": StudyType.RCT.value,
    "rct": StudyType.RCT.value,
    "clinical_trial": StudyType.CLINICAL_TRIAL.value,
    "clinical trial": StudyType.CLINICAL_TRIAL.value,
    "cohort": StudyType.COHORT.value,
    "cohort_study": StudyType.COHORT.value,
    "cohort study": StudyType.COHORT.value,
    "cohort / observational study": StudyType.COHORT.value,
    "observational_study": StudyType.COHORT.value,
    "case_control": StudyType.CASE_CONTROL.value,
    "case-control": StudyType.CASE_CONTROL.value,
    "case-control study": StudyType.CASE_CONTROL.value,
    "cross_sectional": StudyType.CROSS_SECTIONAL.value,
    "cross-sectional": StudyType.CROSS_SECTIONAL.value,
    "cross-sectional study": StudyType.CROSS_SECTIONAL.value,
    "review": StudyType.REVIEW.value,
    "review_article": StudyType.REVIEW.value,
    "review article": StudyType.REVIEW.value,
    "narrative review": StudyType.REVIEW.value,
    "case_report": StudyType.CASE_REPORT.value,
    "case report": StudyType.CASE_REPORT.value,
    "case report / series": StudyType.CASE_REPORT.value,
    "preclinical": StudyType.PRECLINICAL.value,
    "in vitro / animal study": StudyType.PRECLINICAL.value,
    "unknown": StudyType.UNKNOWN.value,
    "unknown / general biomedical": StudyType.UNKNOWN.value,
}

DEFAULT_TYPE_WEIGHTS: Dict[str, float] = dict(DEFAULT_STUDY_TYPE_WEIGHTS)
DEFAULT_RECENCY_DECAY = 0.035
DEFAULT_MIN_RECENCY_WEIGHT = 0.40
DEFAULT_UNKNOWN_RECENCY_WEIGHT = 0.50
DEFAULT_REFERENCE_YEAR = datetime.now().year
# Founding era of indexed scholarly scientific/biomedical journals (e.g., 1665 Phil. Trans.)
MIN_PLAUSIBLE_PUBLICATION_YEAR = 1665


def normalize_study_type(raw_type: Optional[str]) -> str:
    """Normalize snake_case or free-text study type labels to canonical StudyType values."""
    if not raw_type:
        return StudyType.UNKNOWN.value
    cleaned = str(raw_type).strip()
    if cleaned in DEFAULT_TYPE_WEIGHTS:
        return cleaned
    return STUDY_TYPE_ALIASES.get(cleaned.lower(), cleaned)


@dataclass
class MetadataConfig:
    """Configurable parameters for validity weighting."""

    type_weights: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_TYPE_WEIGHTS)
    )
    recency_decay: float = DEFAULT_RECENCY_DECAY
    min_recency_weight: float = DEFAULT_MIN_RECENCY_WEIGHT
    unknown_recency_weight: float = DEFAULT_UNKNOWN_RECENCY_WEIGHT
    reference_year: Optional[int] = None
    retracted_weight_penalty: float = 0.0
    prefer_explicit_metadata: bool = True
    min_valid_year: int = MIN_PLAUSIBLE_PUBLICATION_YEAR
    max_valid_year: Optional[int] = None

    def __post_init__(self) -> None:
        self.type_weights = dict(self.type_weights) if self.type_weights else dict(DEFAULT_TYPE_WEIGHTS)

    def effective_reference_year(self) -> int:
        return self.reference_year if self.reference_year is not None else datetime.now().year

    def effective_min_valid_year(self) -> int:
        return int(self.min_valid_year)

    def effective_max_valid_year(self) -> int:
        if self.max_valid_year is not None:
            return int(self.max_valid_year)
        return max(datetime.now().year, self.effective_reference_year()) + 1

    @classmethod
    def from_validity_config(cls, validity: Any) -> "MetadataConfig":
        """Build an independent MetadataConfig from a GateConfig.validity (ValidityConfig)."""
        if validity is None:
            return cls()
        raw_weights = getattr(validity, "type_weights", None)
        copied_weights = dict(raw_weights) if isinstance(raw_weights, Mapping) else dict(DEFAULT_TYPE_WEIGHTS)
        return cls(
            type_weights=copied_weights,
            recency_decay=float(getattr(validity, "recency_decay", DEFAULT_RECENCY_DECAY)),
            min_recency_weight=float(getattr(validity, "min_recency_weight", DEFAULT_MIN_RECENCY_WEIGHT)),
            unknown_recency_weight=float(getattr(validity, "unknown_recency_weight", DEFAULT_UNKNOWN_RECENCY_WEIGHT)),
            reference_year=getattr(validity, "reference_year", None),
            retracted_weight_penalty=float(getattr(validity, "retracted_weight_penalty", 0.0)),
            prefer_explicit_metadata=bool(getattr(validity, "prefer_explicit_metadata", True)),
            min_valid_year=int(getattr(validity, "min_valid_year", MIN_PLAUSIBLE_PUBLICATION_YEAR)),
            max_valid_year=getattr(validity, "max_valid_year", None),
        )


@dataclass
class DocumentMetadata:
    """Structured metadata, provenance, and validity weighting for a document."""

    pmid: str
    publication_year: Optional[int]
    publication_type: str
    is_retracted: bool
    evidence_applicability: str = "UNKNOWN"
    has_expression_of_concern: bool = False
    journal: Optional[str] = None
    is_year_verified: bool = False
    retraction_verified: bool = False
    metadata_retrieved: bool = False
    retraction_status_checked: bool = False
    retraction_confirmed: bool = False
    retraction_source: str = "none"
    retraction_signal: str = "not_checked"
    type_weight: float = 0.50
    recency_weight: float = 1.00
    validity_weight: float = 0.50
    metadata_source: str = "rule_based_fallback"
    source_id: Optional[str] = None
    applicability_assessment: Optional[StructuredApplicability] = None
    raw_publication_year: Any = None
    extracted_year_candidate: Optional[int] = None
    year_source: str = "none"
    year_validation_status: str = "missing"
    year_validation_note: Optional[str] = None

    def __post_init__(self) -> None:
        if self.source_id is None:
            self.source_id = self.pmid

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "pmid": self.pmid,
            "publication_year": self.publication_year,
            "is_year_verified": self.is_year_verified,
            "raw_publication_year": _sanitize_json_value(self.raw_publication_year),
            "extracted_year_candidate": self.extracted_year_candidate,
            "year_source": self.year_source,
            "year_validation_status": self.year_validation_status,
            "year_validation_note": self.year_validation_note,
            "publication_type": self.publication_type,
            "evidence_applicability": self.evidence_applicability,
            "applicability_assessment": (
                self.applicability_assessment.to_dict()
                if self.applicability_assessment is not None
                else None
            ),
            "is_retracted": self.is_retracted,
            "has_expression_of_concern": self.has_expression_of_concern,
            "retraction_verified": self.retraction_verified,
            "metadata_retrieved": self.metadata_retrieved,
            "retraction_status_checked": self.retraction_status_checked,
            "retraction_confirmed": self.retraction_confirmed,
            "retraction_source": self.retraction_source,
            "retraction_signal": self.retraction_signal,
            "journal": self.journal,
            "type_weight": round(self.type_weight, 3),
            "recency_weight": round(self.recency_weight, 3),
            "validity_weight": round(self.validity_weight, 3),
            "metadata_source": self.metadata_source,
        }


STUDY_TYPE_PATTERNS: List[Tuple[StudyType, List[re.Pattern]]] = [
    (
        StudyType.META_ANALYSIS,
        [
            re.compile(r"\b(systematic review|meta-analys[ie]s|meta analys[ie]s|cochrane review|prisma statement|prisma guidelines)\b", re.IGNORECASE),
            re.compile(r"\b(pooled analysis|meta-regression|network meta-analysis)\b", re.IGNORECASE),
        ],
    ),
    (
        StudyType.RCT,
        [
            re.compile(r"\b(randomized controlled trial|randomised controlled trial|double-blind|triple-blind|placebo-controlled)\b", re.IGNORECASE),
            re.compile(r"\b(randomized clinical trial|randomly assigned|random allocation|phase [234] clinical trial|phase iii trial)\b", re.IGNORECASE),
        ],
    ),
    (
        StudyType.CLINICAL_TRIAL,
        [
            re.compile(r"\b(clinical trial|multicenter trial|controlled clinical trial|open-label trial|phase 1 clinical trial|phase i trial)\b", re.IGNORECASE),
        ],
    ),
    (
        StudyType.COHORT,
        [
            re.compile(r"\b(prospective cohort|retrospective cohort|cohort study|longitudinal study|follow-up study|population-based cohort)\b", re.IGNORECASE),
        ],
    ),
    (
        StudyType.CASE_CONTROL,
        [
            re.compile(r"\b(case-control study|case control study|matched case-control)\b", re.IGNORECASE),
        ],
    ),
    (
        StudyType.CROSS_SECTIONAL,
        [
            re.compile(r"\b(cross-sectional study|cross sectional study|prevalence study|survey study)\b", re.IGNORECASE),
        ],
    ),
    (
        StudyType.REVIEW,
        [
            re.compile(r"\b(narrative review|literature review|scoping review|comprehensive review|mini-review|state-of-the-art review)\b", re.IGNORECASE),
            re.compile(r"\b(in this review|we review|current review synthesizes)\b", re.IGNORECASE),
        ],
    ),
    (
        StudyType.CASE_REPORT,
        [
            re.compile(r"\b(case report|case series|a case of|we report a case|single case report)\b", re.IGNORECASE),
        ],
    ),
    (
        StudyType.PRECLINICAL,
        [
            re.compile(
                r"\b(murine model|mouse model|rat model|animal model|animal experiment|xenograft model)\b",
                re.IGNORECASE,
            ),
        ],
    ),
]

RETRACTION_PATTERNS = [
    re.compile(r"\b(retraction notice|statement of retraction|this article has been retracted)\b|\bretracted\s*:", re.IGNORECASE),
    re.compile(r"^retracted article\b", re.IGNORECASE),
    re.compile(r"\bhas been retracted by the editor|publisher retraction\b", re.IGNORECASE),
]

EXPRESSION_OF_CONCERN_PATTERNS = [
    re.compile(r"\b(expression of concern|editorial expression of concern|editorial concern|publisher notice of concern)\b", re.IGNORECASE),
]

_MONTH_OR_SEASON_RE = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"spring|summer|autumn|fall|winter)"
)

YEAR_SEARCH_PATTERNS = [
    re.compile(r"(?:copyright\s*(?:©|\(c\))?|©)\s*(\d{4})\b", re.IGNORECASE),
    re.compile(
        rf"(?:^|[.\n;])\s*(?:published|e-?published|epub|accepted|received)\s+(?:online\s+)?(?:in\s+)?(?:{_MONTH_OR_SEASON_RE}\s+)?(\d{{4}})\b",
        re.IGNORECASE,
    ),
]

_REFERENCE_YEAR_PREFIX_RE = re.compile(
    r"\b(?:previously|earlier|prior|originally|first|already|et\s+al\.?|ref(?:erence)?s?|cited|guidelines?|criteria)\s*[:.,]?\s*$",
    re.IGNORECASE,
)
_REFERENCE_YEAR_SUFFIX_RE = re.compile(
    r"^\s*(?:[:;]\s*\d+\s*[-–]\s*\d+|\s+et\s+al\b)",
    re.IGNORECASE,
)
_MISSING_YEAR_TOKENS = {
    "",
    "unknown",
    "n/a",
    "na",
    "none",
    "null",
    "tbd",
    "unpublished",
    "forthcoming",
    "in press",
    "?",
}
_ISO_DATE_YEAR_RE = re.compile(r"^(\d{4})-(?:0?[1-9]|1[0-2])(?:-(?:0?[1-9]|[12]\d|3[01]))?$")
_PUBMED_PUBDATE_YEAR_RE = re.compile(
    rf"^(\d{{4}})(?:\s+{_MONTH_OR_SEASON_RE}(?:[-/]\s*{_MONTH_OR_SEASON_RE})?(?:\s+\d{{1,2}})?)?$",
    re.IGNORECASE,
)


def _validate_publication_year(
    raw_year: Any,
    *,
    min_year: int,
    max_year: int,
) -> Tuple[Optional[int], Optional[int], str, Optional[str]]:
    """
    Parse and validate an explicit publication year value.

    Returns (validated_year, parsed_candidate, status, note) where status is one of:
    'valid', 'missing', 'implausible', 'malformed', or 'ambiguous'.
    """
    if raw_year is None:
        return None, None, "missing", None

    if isinstance(raw_year, bool):
        return (
            None,
            None,
            "malformed",
            f"Boolean value {raw_year!r} is not a valid publication year.",
        )

    if isinstance(raw_year, int):
        if min_year <= raw_year <= max_year:
            return raw_year, raw_year, "valid", None
        return (
            None,
            raw_year,
            "implausible",
            f"Explicit publication year {raw_year} is outside plausible range [{min_year}, {max_year}].",
        )

    if isinstance(raw_year, float):
        if not math.isfinite(raw_year) or not raw_year.is_integer():
            return (
                None,
                None,
                "malformed",
                f"Non-integer or non-finite publication year {raw_year!r} rejected.",
            )
        cand = int(raw_year)
        if min_year <= cand <= max_year:
            return cand, cand, "valid", None
        return (
            None,
            cand,
            "implausible",
            f"Explicit publication year {cand} is outside plausible range [{min_year}, {max_year}].",
        )

    if isinstance(raw_year, str):
        stripped = raw_year.strip()
        if stripped.lower() in _MISSING_YEAR_TOKENS:
            return None, None, "missing", None

        four_digit_matches = re.findall(r"\b\d{4}\b", stripped)
        if len(set(four_digit_matches)) > 1:
            return (
                None,
                None,
                "ambiguous",
                f"Ambiguous publication year string {raw_year!r} contains multiple distinct years.",
            )

        if re.fullmatch(r"[+-]?\d+", stripped):
            cand = int(stripped)
            if min_year <= cand <= max_year:
                return cand, cand, "valid", None
            return (
                None,
                cand,
                "implausible",
                f"Explicit publication year {cand} is outside plausible range [{min_year}, {max_year}].",
            )

        iso_m = _ISO_DATE_YEAR_RE.fullmatch(stripped)
        if iso_m:
            cand = int(iso_m.group(1))
            if min_year <= cand <= max_year:
                return cand, cand, "valid", None
            return (
                None,
                cand,
                "implausible",
                f"Explicit publication year {cand} is outside plausible range [{min_year}, {max_year}].",
            )

        pm_m = _PUBMED_PUBDATE_YEAR_RE.fullmatch(stripped)
        if pm_m:
            cand = int(pm_m.group(1))
            if min_year <= cand <= max_year:
                return cand, cand, "valid", None
            return (
                None,
                cand,
                "implausible",
                f"Explicit publication year {cand} is outside plausible range [{min_year}, {max_year}].",
            )

        if "?" in stripped or "~" in stripped or re.search(r"\b(?:c\.|ca\.|circa)\b", stripped, re.IGNORECASE):
            return (
                None,
                None,
                "ambiguous",
                f"Approximate or uncertain publication year string {raw_year!r} cannot be treated as verified.",
            )

        return (
            None,
            None,
            "malformed",
            f"Malformed publication year string {raw_year!r} rejected.",
        )

    return (
        None,
        None,
        "malformed",
        f"Unsupported publication year type '{type(raw_year).__name__}' rejected.",
    )


AUTHORITATIVE_RETRACTION_SOURCES = {
    "retraction_watch",
    "pubmed_xml",
    "pubmed_xml_comments_corrections",
    "pubmed_comments_corrections",
    "crossref",
    "crossref_update",
}

_SELF_RETRACTION_TITLE_PATTERNS = [
    re.compile(r"^\s*retracted(?:\s+article)?\b(?:\s*[:\-]|$)", re.IGNORECASE),
    re.compile(r"\bretracted\s*:", re.IGNORECASE),
    re.compile(r"^\s*(?:retraction notice|statement of retraction)\s*:", re.IGNORECASE),
    re.compile(r"^\s*retraction of\b", re.IGNORECASE),
]

_SELF_RETRACTION_SENTENCE_PATTERNS = [
    re.compile(r"\bthis\s+(?:article|paper|study|manuscript|publication|report|trial)\s+has\s+been\s+retracted\b", re.IGNORECASE),
    re.compile(r"^\s*(?:retracted(?:\s+article)?|statement of retraction|retraction notice)\s*:", re.IGNORECASE),
    re.compile(r"\b(?:editors?|publishers?|authors?)\s+(?:hereby\s+)?retract(?:s|ed)?\s+this\s+(?:article|paper|study|manuscript|publication)\b", re.IGNORECASE),
]

_OTHER_STUDY_RETRACTION_CONTEXT_PATTERN = re.compile(
    r"\b(?:prior|previous|earlier|cited|excluded|removed|referenced|another|other|"
    r"one\s+(?:trial|study|paper|article)|two\s+(?:trials|studies|papers|articles)|"
    r"several\s+(?:trials|studies|papers|articles)|et\s+al\.?|impacts?\s+of|analysis\s+of)\b",
    re.IGNORECASE,
)


def _detect_self_retraction(title: str, abstract: str) -> bool:
    """
    Detect whether title/abstract indicates THIS document is retracted without
    falsely flagging papers that merely discuss or exclude another retracted study.
    """
    t = (title or "").strip()
    a = (abstract or "").strip()

    if any(p.search(t) for p in _SELF_RETRACTION_TITLE_PATTERNS):
        return True

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", a) if s.strip()]
    for sent in sentences:
        if any(p.search(sent) for p in _SELF_RETRACTION_SENTENCE_PATTERNS):
            return True
        if any(p.search(sent) for p in RETRACTION_PATTERNS):
            if not _OTHER_STUDY_RETRACTION_CONTEXT_PATTERN.search(sent):
                if re.search(r"\b(?:this|hereby)\b", sent, re.IGNORECASE) or re.match(
                    r"^(?:retracted\s*:|retracted article\b|statement of retraction\b|retraction notice\b)",
                    sent,
                    re.IGNORECASE,
                ):
                    return True
    return False


class MetadataExtractor:
    """Extracts and assigns validity weights to biomedical evidence documents."""

    def __init__(
        self,
        config: Optional[MetadataConfig] = None,
        cache_path: Optional[str] = None,
    ):
        self.config = config or MetadataConfig()
        self.cache: Dict[str, dict] = {}

        if cache_path:
            self.load_cache(cache_path)

    def load_cache(self, cache_path: str) -> int:
        """Load precomputed metadata cache JSON. Returns count of loaded records."""
        path = Path(cache_path)
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as f:
                    self.cache = json.load(f)
                return len(self.cache)
            except Exception:
                self.cache = {}
        return 0

    def compute_recency_weight(self, year: Optional[int]) -> float:
        """
        Compute continuous exponential decay weight based on publication recency.
        Unknown or implausible years receive conservative baseline weight and are never treated as recent.
        """
        if year is None:
            return self.config.unknown_recency_weight

        validated_year, _, status, _ = _validate_publication_year(
            year,
            min_year=self.config.effective_min_valid_year(),
            max_year=self.config.effective_max_valid_year(),
        )
        if validated_year is None or status != "valid":
            return self.config.unknown_recency_weight

        ref_year = self.config.effective_reference_year()
        delta_years = max(0, ref_year - validated_year)
        decayed = math.exp(-self.config.recency_decay * delta_years)
        return round(
            max(self.config.min_recency_weight, min(1.0, decayed)), 3
        )

    def compute_type_weight(self, publication_type: str) -> float:
        """Look up study design weight from configuration."""
        canonical = normalize_study_type(publication_type)
        return self.config.type_weights.get(
            canonical,
            self.config.type_weights.get(StudyType.UNKNOWN.value, 0.50),
        )

    def _extract_year_from_text(
        self, title: str, abstract: str
    ) -> Tuple[Optional[int], Optional[int], Any, str, Optional[str]]:
        """
        Extract candidate publication year strictly from explicit publication/copyright cues.
        Rejects reference citations, study periods, and ambiguous multi-year matches.
        """
        full_text = f"{title}\n{abstract}"
        min_y = self.config.effective_min_valid_year()
        max_y = self.config.effective_max_valid_year()
        matched_cands: List[int] = []

        for idx, pattern in enumerate(YEAR_SEARCH_PATTERNS):
            for m in pattern.finditer(full_text):
                prefix = full_text[max(0, m.start() - 50) : m.start()]
                suffix = full_text[m.end() : m.end() + 30]
                if idx == 1:
                    if _REFERENCE_YEAR_PREFIX_RE.search(prefix) or _REFERENCE_YEAR_SUFFIX_RE.search(suffix):
                        continue
                    if re.search(r"\b(?:et\s+al|doi\s*:|vol\b)", prefix[-45:], re.IGNORECASE):
                        continue
                try:
                    matched_cands.append(int(m.group(1)))
                except (TypeError, ValueError):
                    continue

        if not matched_cands:
            return None, None, None, "missing", None

        unique_cands = sorted(set(matched_cands))
        if len(unique_cands) > 1:
            return (
                None,
                None,
                unique_cands,
                "ambiguous",
                f"Multiple conflicting publication year cues extracted from text: {unique_cands}.",
            )

        cand = unique_cands[0]
        if min_y <= cand <= max_y:
            return (
                cand,
                cand,
                str(cand),
                "text_extracted_unverified",
                "Publication year was extracted heuristically from text cues and is not registry-verified.",
            )
        return (
            None,
            cand,
            str(cand),
            "implausible",
            f"Text-extracted year cue {cand} is outside plausible range [{min_y}, {max_y}].",
        )

    def extract_from_rules(self, title: str, abstract: str) -> Tuple[str, Optional[int], bool, bool]:
        """Rule-based heuristic parsing for study type, year, retraction, and EoC."""
        full_text = f"{title}\n{abstract}"

        is_retracted = _detect_self_retraction(title, abstract)
        has_concern = any(p.search(full_text) for p in EXPRESSION_OF_CONCERN_PATTERNS)

        detected_type = StudyType.UNKNOWN.value
        narrative_review_pattern = re.compile(
            r"\b(?:focused\s+)?narrative review\b",
            re.IGNORECASE,
        )
        if narrative_review_pattern.search(full_text):
            detected_type = StudyType.REVIEW.value
        else:
            for study_type, patterns in STUDY_TYPE_PATTERNS:
                if any(p.search(full_text) for p in patterns):
                    detected_type = study_type.value
                    break

        detected_year, _, _, _, _ = self._extract_year_from_text(title, abstract)

        return detected_type, detected_year, is_retracted, has_concern

    def extract(self, doc: Any) -> DocumentMetadata:
        """
        Extract metadata prioritizing:
        1. Precomputed cache indexed by source_id/pmid.
        2. Explicit user-supplied `metadata` dict on the document/EvidenceItem.
        3. Rule-based NLP fallback from title + text/abstract.
        """
        if hasattr(doc, "source_id") and hasattr(doc, "text") and not isinstance(doc, Mapping):
            source_id = str(doc.source_id).strip()
            title = str(getattr(doc, "title", "") or "")
            abstract = str(getattr(doc, "text", "") or "")
            supplied_meta = dict(getattr(doc, "metadata", {}) or {})
        else:
            source_id = str(doc.get("source_id") or doc.get("pmid") or doc.get("id") or "").strip()
            title = str(doc.get("title") or "")
            abstract = str(doc.get("text") or doc.get("abstract") or "")
            nested = doc.get("metadata")
            supplied_meta = dict(nested) if isinstance(nested, Mapping) else {}
            if isinstance(doc, Mapping):
                for top_key in (
                    "publication_year",
                    "year",
                    "publication_type",
                    "study_type",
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
                ):
                    if top_key in doc and top_key not in supplied_meta and doc[top_key] is not None:
                        val = doc[top_key]
                        if isinstance(val, str) and not val.strip():
                            continue
                        if isinstance(val, (list, tuple, set)) and len(val) == 0:
                            continue
                        supplied_meta[top_key] = val

        rule_type, rule_year, rule_retracted, rule_concern = self.extract_from_rules(title, abstract)
        _, rule_cand, rule_raw, rule_year_status, rule_year_note = self._extract_year_from_text(
            title, abstract
        )

        cached_entry = self.cache.get(source_id) if source_id else None
        active_meta: Optional[Mapping[str, Any]] = None
        meta_origin = "rule_based_fallback"

        if cached_entry:
            active_meta = cached_entry
            meta_origin = "cache"
        elif supplied_meta:
            active_meta = supplied_meta
            meta_origin = "supplied_metadata"

        if active_meta is not None:
            raw_type = active_meta.get("publication_type") or active_meta.get("study_type")
            normalized_type = normalize_study_type(raw_type) if raw_type else StudyType.UNKNOWN.value

            has_pub_year = "publication_year" in active_meta and active_meta.get("publication_year") is not None
            has_year = "year" in active_meta and active_meta.get("year") is not None
            min_y = self.config.effective_min_valid_year()
            max_y = self.config.effective_max_valid_year()

            explicit_year: Optional[int] = None
            raw_pub_year: Any = None
            extracted_year_candidate: Optional[int] = None
            year_status = "missing"
            year_note: Optional[str] = None
            explicit_year_invalid = False

            if has_pub_year and has_year:
                raw_py = active_meta.get("publication_year")
                raw_y = active_meta.get("year")
                v_py, c_py, s_py, n_py = _validate_publication_year(raw_py, min_year=min_y, max_year=max_y)
                v_y, c_y, s_y, n_y = _validate_publication_year(raw_y, min_year=min_y, max_year=max_y)
                if s_py == "missing" and s_y == "missing":
                    raw_pub_year = raw_py
                    year_status = "missing"
                elif s_py == "missing":
                    explicit_year, extracted_year_candidate, year_status, year_note = v_y, c_y, s_y, n_y
                    raw_pub_year = raw_y
                    explicit_year_invalid = year_status in ("implausible", "malformed", "ambiguous")
                elif s_y == "missing":
                    explicit_year, extracted_year_candidate, year_status, year_note = v_py, c_py, s_py, n_py
                    raw_pub_year = raw_py
                    explicit_year_invalid = year_status in ("implausible", "malformed", "ambiguous")
                elif v_py is not None and v_y is not None and v_py == v_y:
                    explicit_year, extracted_year_candidate, year_status, year_note = v_py, c_py, "valid", None
                    raw_pub_year = raw_py
                else:
                    raw_pub_year = {"publication_year": raw_py, "year": raw_y}
                    year_status = "ambiguous"
                    year_note = (
                        f"Conflicting or invalid explicit publication_year ({raw_py!r}) and year ({raw_y!r}) "
                        "cannot be treated as verified."
                    )
                    explicit_year_invalid = True
            elif has_pub_year or has_year:
                raw_pub_year = active_meta.get("publication_year") if has_pub_year else active_meta.get("year")
                explicit_year, extracted_year_candidate, year_status, year_note = _validate_publication_year(
                    raw_pub_year, min_year=min_y, max_year=max_y
                )
                explicit_year_invalid = year_status in ("implausible", "malformed", "ambiguous")

            if not raw_type or normalized_type == StudyType.UNKNOWN.value:
                pub_type = rule_type
            else:
                pub_type = normalized_type

            # Never allow cached False values to hide text self-retraction/concern signals.
            raw_ret_source = str(active_meta.get("retraction_source") or "").strip().lower()
            raw_meta_source = str(active_meta.get("source") or "").strip().lower()
            pubtypes_raw = active_meta.get("pubtype") or active_meta.get("publication_types") or []
            pubtypes_lower = (
                {str(pt).strip().lower() for pt in pubtypes_raw}
                if isinstance(pubtypes_raw, (list, tuple, set))
                else set()
            )
            comments_corrections = active_meta.get("comments_corrections")
            cc_retracted = False
            if isinstance(comments_corrections, (list, tuple)):
                for cc in comments_corrections:
                    cc_text = (
                        str(cc.get("reftype") or cc.get("type") or "")
                        if isinstance(cc, Mapping)
                        else str(cc)
                    ).lower()
                    if "retract" in cc_text:
                        cc_retracted = True

            is_ret_pubtype = "retracted publication" in pubtypes_lower
            meta_is_retracted = bool(active_meta.get("is_retracted", False)) or is_ret_pubtype or cc_retracted
            is_retracted = bool(meta_is_retracted or rule_retracted)
            has_concern = bool(active_meta.get("has_expression_of_concern", False)) or rule_concern

            metadata_retrieved = raw_meta_source != "offline_rule_based"
            explicit_verified = bool(active_meta.get("retraction_verified", False))
            explicit_checked = bool(active_meta.get("retraction_checked", False))
            has_authoritative_registry = (
                raw_ret_source in AUTHORITATIVE_RETRACTION_SOURCES
                or raw_meta_source in AUTHORITATIVE_RETRACTION_SOURCES
                or isinstance(comments_corrections, (list, tuple))
            )

            if explicit_verified or has_authoritative_registry or is_ret_pubtype:
                retraction_status_checked = True
                retraction_verified = True
                retraction_source = (
                    raw_ret_source
                    or raw_meta_source
                    or ("pubmed_pubtype" if is_ret_pubtype else "explicit_verified_metadata")
                )
                retraction_signal = str(
                    active_meta.get("retraction_signal")
                    or (
                        "retracted_publication_pubtype"
                        if is_ret_pubtype
                        else (
                            "authoritative_registry_retracted"
                            if is_retracted
                            else "authoritative_registry_clear"
                        )
                    )
                )
            else:
                retraction_status_checked = bool(explicit_checked)
                retraction_verified = False
                if rule_retracted or rule_concern:
                    retraction_source = "rule_based_text_heuristic"
                elif meta_origin == "cache":
                    retraction_source = raw_ret_source or raw_meta_source or "cache_unverified"
                else:
                    retraction_source = raw_ret_source or "supplied_metadata_unverified"

                if active_meta.get("retraction_signal"):
                    retraction_signal = str(active_meta["retraction_signal"])
                elif is_retracted and meta_is_retracted:
                    retraction_signal = "metadata_retraction_flag_unverified_registry"
                elif rule_retracted:
                    retraction_signal = "text_self_retraction_cue"
                elif has_concern:
                    retraction_signal = "expression_of_concern_cue"
                elif raw_meta_source == "ncbi_esummary":
                    retraction_signal = "esummary_metadata_only"
                else:
                    retraction_signal = "no_authoritative_retraction_check"

            retraction_confirmed = bool(is_retracted)
            journal = active_meta.get("journal")

            if explicit_year is not None:
                pub_year = explicit_year
                if meta_origin == "cache":
                    is_year_verified = active_meta.get("source") == "ncbi_esummary"
                    if is_year_verified:
                        year_source = "cache_ncbi_esummary"
                        year_validation_status = "verified"
                        year_validation_note = None
                    else:
                        year_source = f"cache:{raw_meta_source or 'unknown'}"
                        year_validation_status = "unverified_cache_source"
                        year_validation_note = "Cached publication year did not originate from NCBI eSummary."
                else:
                    is_year_verified = True
                    year_source = "supplied_metadata"
                    year_validation_status = "verified"
                    year_validation_note = None
            elif explicit_year_invalid:
                pub_year = None
                is_year_verified = False
                year_source = meta_origin
                year_validation_status = year_status
                year_validation_note = year_note
            else:
                is_year_verified = False
                if rule_year is not None:
                    pub_year = rule_year
                    extracted_year_candidate = rule_cand
                    raw_pub_year = rule_raw
                    year_source = "rule_based_text_cue"
                    year_validation_status = rule_year_status
                    year_validation_note = rule_year_note
                else:
                    pub_year = None
                    extracted_year_candidate = rule_cand
                    if raw_pub_year is None:
                        raw_pub_year = rule_raw
                    year_source = "rule_based_text_cue" if rule_year_status != "missing" else "none"
                    year_validation_status = rule_year_status
                    year_validation_note = rule_year_note

            used_fallback = (
                not raw_type
                or normalized_type == StudyType.UNKNOWN.value
                or explicit_year is None
            )
            if meta_origin == "cache":
                source = "cache_with_rule_fallback" if used_fallback else "cache"
            else:
                source = "supplied_metadata_with_rule_fallback" if used_fallback else "supplied_metadata"
        else:
            pub_type = rule_type
            pub_year = rule_year
            is_retracted = rule_retracted
            has_concern = rule_concern
            metadata_retrieved = False
            retraction_status_checked = False
            retraction_verified = False
            retraction_confirmed = bool(rule_retracted)
            retraction_source = (
                "rule_based_text_heuristic" if (rule_retracted or rule_concern) else "none"
            )
            retraction_signal = (
                "text_self_retraction_cue"
                if rule_retracted
                else ("expression_of_concern_cue" if rule_concern else "not_checked")
            )
            journal = None
            is_year_verified = False
            raw_pub_year = rule_raw
            extracted_year_candidate = rule_cand
            year_source = "rule_based_text_cue" if (rule_year is not None or rule_year_status != "missing") else "none"
            year_validation_status = rule_year_status
            year_validation_note = rule_year_note
            source = "rule_based_fallback"

        type_weight = self.compute_type_weight(pub_type)
        recency_weight = self.compute_recency_weight(pub_year)
        applicability_assessment = assess_evidence_applicability(
            title,
            abstract,
            metadata=supplied_meta if supplied_meta else None,
            cache_entry=cached_entry if cached_entry else None,
        )
        evidence_applicability = applicability_assessment.legacy_tier.value

        if is_retracted or has_concern:
            validity_weight = self.config.retracted_weight_penalty
        else:
            validity_weight = round(type_weight * recency_weight, 3)

        return DocumentMetadata(
            pmid=source_id,
            source_id=source_id,
            publication_year=pub_year,
            is_year_verified=is_year_verified,
            raw_publication_year=raw_pub_year,
            extracted_year_candidate=extracted_year_candidate,
            year_source=year_source,
            year_validation_status=year_validation_status,
            year_validation_note=year_validation_note,
            publication_type=pub_type,
            is_retracted=is_retracted,
            has_expression_of_concern=has_concern,
            retraction_verified=retraction_verified,
            metadata_retrieved=metadata_retrieved,
            retraction_status_checked=retraction_status_checked,
            retraction_confirmed=retraction_confirmed,
            retraction_source=retraction_source,
            retraction_signal=retraction_signal,
            journal=journal,
            type_weight=type_weight,
            recency_weight=recency_weight,
            validity_weight=validity_weight,
            metadata_source=source,
            evidence_applicability=evidence_applicability,
            applicability_assessment=applicability_assessment,
        )


_DEFAULT_EXTRACTOR = MetadataExtractor()


def extract_document_metadata(
    doc: Any,
    metadata_cache: Optional[dict] = None,
    config: Optional[MetadataConfig] = None,
) -> DocumentMetadata:
    """Convenience functional interface to extract document metadata."""
    if metadata_cache is not None or config is not None:
        extractor = MetadataExtractor(config=config)
        if metadata_cache is not None:
            extractor.cache = metadata_cache
        return extractor.extract(doc)
    return _DEFAULT_EXTRACTOR.extract(doc)
