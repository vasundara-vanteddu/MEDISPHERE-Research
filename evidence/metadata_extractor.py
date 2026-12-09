"""
Document Metadata Extractor for MEDISPHERE.

Extracts publication year, study design/type, and retraction status
for retrieved PubMed documents.

Architecture:
1. Prioritizes exact cached metadata (populated via PubMed API / NCBI e-utilities).
2. Gracefully falls back to rule-based NLP heuristic extraction from title and abstract.
3. Computes validity weights (study type weight, recency decay, retraction filter).
4. All thresholds and weights are configurable for subsequent calibration.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Any
from evidence.evidence_applicability import classify_evidence_applicability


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


# ---------------------------------------------------------------------------
# Default Configurable Weights & Decay Parameters
# (Configurable for calibration; not hardcoded as fixed truth)
# ---------------------------------------------------------------------------

DEFAULT_TYPE_WEIGHTS: Dict[str, float] = {
    StudyType.META_ANALYSIS.value: 1.00,
    StudyType.RCT.value: 0.90,
    StudyType.CLINICAL_TRIAL.value: 0.80,
    StudyType.COHORT.value: 0.70,
    StudyType.CASE_CONTROL.value: 0.65,
    StudyType.CROSS_SECTIONAL.value: 0.55,
    StudyType.REVIEW.value: 0.60,
    StudyType.CASE_REPORT.value: 0.35,
    StudyType.PRECLINICAL.value: 0.25,
    StudyType.UNKNOWN.value: 0.50,
}

DEFAULT_RECENCY_DECAY = 0.035
DEFAULT_MIN_RECENCY_WEIGHT = 0.40
DEFAULT_UNKNOWN_RECENCY_WEIGHT = 0.50
DEFAULT_REFERENCE_YEAR = datetime.now().year


@dataclass
class MetadataConfig:
    """
    Configurable parameters for validity weighting.
    """
    type_weights: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_TYPE_WEIGHTS)
    )
    recency_decay: float = DEFAULT_RECENCY_DECAY
    min_recency_weight: float = DEFAULT_MIN_RECENCY_WEIGHT
    unknown_recency_weight: float = DEFAULT_UNKNOWN_RECENCY_WEIGHT
    reference_year: int = DEFAULT_REFERENCE_YEAR
    retracted_weight_penalty: float = 0.0  # Retracted papers get zero weight


@dataclass
class DocumentMetadata:
    """
    Structured metadata and validity weighting for a single PubMed article.
    """
    pmid: str
    publication_year: Optional[int]
    publication_type: str
    is_retracted: bool
    evidence_applicability: str = "UNKNOWN"
    has_expression_of_concern: bool = False
    journal: Optional[str] = None
    is_year_verified: bool = False
    type_weight: float = 0.50
    recency_weight: float = 1.00
    validity_weight: float = 0.50
    metadata_source: str = "rule_based_fallback"  # "cache" or "rule_based_fallback"

    def to_dict(self) -> dict:
        return {
            "pmid": self.pmid,
            "publication_year": self.publication_year,
            "is_year_verified": self.is_year_verified,
            "publication_type": self.publication_type,
        "evidence_applicability": self.evidence_applicability,
            "is_retracted": self.is_retracted,
            "has_expression_of_concern": self.has_expression_of_concern,
            "journal": self.journal,
            "type_weight": round(self.type_weight, 3),
            "recency_weight": round(self.recency_weight, 3),
            "validity_weight": round(self.validity_weight, 3),
            "metadata_source": self.metadata_source,
        }


# ---------------------------------------------------------------------------
# Rule-Based Pattern Lexicons for Fallback Extraction
# ---------------------------------------------------------------------------

# Ordered from highest methodological rigor to lowest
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
    r"\b(murine model|mouse model|rat model|animal model|"
    r"animal experiment|xenograft model)\b",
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

# Year extraction regex (matches 4-digit years from 1950 to 2030)
YEAR_SEARCH_PATTERNS = [
    re.compile(r"\b(19[5-9]\d|20[0-2]\d)\b"),
    re.compile(r"copyright\s*(?:©)?\s*(19[5-9]\d|20[0-2]\d)", re.IGNORECASE),
    re.compile(r"\b(?:published|accepted|received)\s+(?:online\s+)?(?:in\s+)?(?:[a-zA-Z]+\s+)?(19[5-9]\d|20[0-2]\d)\b", re.IGNORECASE),
]


class MetadataExtractor:
    """
    Extracts and assigns validity weights to PubMed documents.
    """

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
        """
        Load precomputed metadata cache JSON.
        Returns the count of loaded records.
        """
        path = Path(cache_path)
        if path.exists():
            try:
                with path.open("r", encoding="utf-8") as f:
                    self.cache = json.load(f)
                return len(self.cache)
            except Exception as e:
                print(f"Warning: Failed to load metadata cache from {cache_path}: {e}")
                self.cache = {}
        return 0

    def compute_recency_weight(self, year: Optional[int]) -> float:
        """
        Compute continuous exponential decay weight based on publication recency.
        w = max(min_weight, exp(-lambda * delta_years))
        """
        if year is None:
            # Explicitly unknown publication year receives conservative baseline weight
            # and is never treated as verified recent evidence
            return self.config.unknown_recency_weight

        delta_years = max(0, self.config.reference_year - year)
        decayed = math.exp(-self.config.recency_decay * delta_years)
        return round(
            max(self.config.min_recency_weight, min(1.0, decayed)), 3
        )

    def compute_type_weight(self, publication_type: str) -> float:
        """
        Look up study design weight from configuration.
        """
        return self.config.type_weights.get(
            publication_type,
            self.config.type_weights.get(StudyType.UNKNOWN.value, 0.50),
        )

    def extract_from_rules(self, title: str, abstract: str) -> Tuple[str, Optional[int], bool, bool]:
        """
        Rule-based heuristic parsing for study type, year, retraction, and expressions of concern.
        """
        full_text = f"{title}\n{abstract}"

        # 1. Retraction and Expression of Concern check
        is_retracted = any(p.search(full_text) for p in RETRACTION_PATTERNS)
        has_concern = any(p.search(full_text) for p in EXPRESSION_OF_CONCERN_PATTERNS)

        
        # 2. Study type classification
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

        # 3. Year extraction heuristic
        detected_year = None

        title_match = re.search(r"\b(19[89]\d|20[0-2]\d)\b", title)
        if title_match:
            try:
                cand_year = int(title_match.group(1))
                if 1980 <= cand_year <= self.config.reference_year + 1:
                    detected_year = cand_year
            except ValueError:
                pass

        if detected_year is None:
            for p in YEAR_SEARCH_PATTERNS:
                m = p.search(abstract)
                if m:
                    cand_year = int(m.group(1))
                    if 1980 <= cand_year <= self.config.reference_year + 1:
                        detected_year = cand_year
                        break

        return detected_type, detected_year, is_retracted, has_concern


    
    def extract(self, doc: dict) -> DocumentMetadata:
        """
        Extract metadata using NCBI cache with rule-based fallback.
        """
        pmid = str(doc.get("pmid", "")).strip()
        title = doc.get("title", "")
        abstract = doc.get("abstract", "")
        rule_type, rule_year, rule_retracted, rule_concern = (
            self.extract_from_rules(title, abstract)
            )

        cached_entry = self.cache.get(pmid) if pmid else None

        if cached_entry:
            cached_type = cached_entry.get(
                "publication_type", StudyType.UNKNOWN.value
            )
            cached_year = cached_entry.get("publication_year")

            # Prefer meaningful NCBI study types.
            if (
                not cached_type
                or cached_type == StudyType.UNKNOWN.value
            ):
                pub_type = rule_type
            else:
                pub_type = cached_type

            # Prefer NCBI year; use heuristic year only when missing.
            if cached_year is not None:
                pub_year = cached_year
            else:
                pub_year = rule_year

            # Never allow cached False values to hide warning signals.
            is_retracted = (
                bool(cached_entry.get("is_retracted", False))
                or rule_retracted
            )
            has_concern = (
                bool(cached_entry.get("has_expression_of_concern", False))
                or rule_concern
            )

            journal = cached_entry.get("journal")

            # Only NCBI eSummary years count as verified.
            is_year_verified = (
                cached_year is not None
                and cached_entry.get("source") == "ncbi_esummary"
            )

            used_fallback = (
                not cached_type
                or cached_type == StudyType.UNKNOWN.value
                or cached_year is None
            )

            source = (
                "cache_with_rule_fallback"
                if used_fallback
                else "cache"
            )

        else:
            pub_type = rule_type
            pub_year = rule_year
            is_retracted = rule_retracted
            has_concern = rule_concern
            journal = None
            is_year_verified = False
            source = "rule_based_fallback"

        # Calculate validity weights.
        type_weight = self.compute_type_weight(pub_type)
        recency_weight = self.compute_recency_weight(pub_year)
        evidence_applicability = classify_evidence_applicability(
            title, abstract
        ).value

        if is_retracted or has_concern:
            validity_weight = self.config.retracted_weight_penalty
        else:
            validity_weight = round(type_weight * recency_weight, 3)

        return DocumentMetadata(
            pmid=pmid,
            publication_year=pub_year,
            is_year_verified=is_year_verified,
            publication_type=pub_type,
            is_retracted=is_retracted,
            has_expression_of_concern=has_concern,
            journal=journal,
            type_weight=type_weight,
            recency_weight=recency_weight,
            validity_weight=validity_weight,
            metadata_source=source,
            evidence_applicability=evidence_applicability,
        )



# Global default instance
_DEFAULT_EXTRACTOR = MetadataExtractor()


def extract_document_metadata(
    doc: dict,
    metadata_cache: Optional[dict] = None,
    config: Optional[MetadataConfig] = None,
) -> DocumentMetadata:
    """
    Convenience functional interface to extract document metadata.
    """
    if metadata_cache is not None or config is not None:
        extractor = MetadataExtractor(config=config)
        if metadata_cache is not None:
            extractor.cache = metadata_cache
        return extractor.extract(doc)
    return _DEFAULT_EXTRACTOR.extract(doc)

