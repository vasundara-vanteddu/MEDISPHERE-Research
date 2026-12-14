"""
Heuristic Clinical Conflict and Contradiction Detector for medisphere-evidence.

Detects opposing clinical findings between verified documents while avoiding
false contradictions caused by differing populations, outcomes, interventions,
or follow-up horizons.

IMPORTANT SCIENTIFIC NOTE:
This rule-based detector operates on surface-text polarity and heuristic PICO
extraction when structured metadata is unavailable. It does NOT establish
statistically or clinically validated scientific contradictions.
"""

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple


class ClinicalPolarity(str, Enum):
    FAVORABLE = "FAVORABLE"
    UNFAVORABLE = "UNFAVORABLE"
    NEUTRAL = "NEUTRAL"
    UNCLEAR = "UNCLEAR"


class PopulationTier(str, Enum):
    PEDIATRIC = "pediatric"
    GERIATRIC = "geriatric"
    PREGNANCY = "pregnancy"
    RENAL_IMPAIRED = "renal_impaired"
    ANIMAL_PRECLINICAL = "animal_preclinical"
    GENERAL_ADULT = "general_adult"


class OutcomeCategory(str, Enum):
    MORTALITY = "mortality_survival"
    ADVERSE_EVENTS = "adverse_events_toxicity"
    CLINICAL_EFFICACY = "clinical_efficacy_symptoms"
    SURROGATE_BIOMARKER = "surrogate_biomarker"
    GENERAL = "general_unspecified"


class DurationTier(str, Enum):
    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"
    UNSPECIFIED = "unspecified"


FAVORABLE_PATTERNS = [
    r"\b(significantly improved|demonstrated efficacy|effective in reducing|superior to placebo|favorable outcome)\b",
    r"\b(reduced mortality|decreased risk of death|prolonged survival|prevented adverse events)\b",
    r"\b(safe and effective|well-tolerated and effective|statistically significant benefit|promising therapy)\b",
    r"\b(beneficial effect|positive association|protective effect|successful treatment)\b",
]

UNFAVORABLE_PATTERNS = [
    r"\b(failed to improve|failed to reduce|failed to prevent|failed to decrease)\b",
    r"\b(did not significantly reduce|did not reduce|did not improve|did not prevent)\b",
    r"\b(no significant benefit|ineffective|unable to reduce|unable to improve)\b",
    r"\b(increased mortality|higher risk of death|excess adverse events|harmful effect|toxic)\b",
    r"\b(worsened outcomes|discontinued due to adverse|inferior to|no clinical advantage)\b",
    r"\b(showed no effect|no difference compared to placebo|not recommended due to)\b",
]

POPULATION_PATTERNS = {
    PopulationTier.PEDIATRIC: [
        r"\b(pediatric|children|infant|adolescent|neonatal|newborn|toddler)\b"
    ],
    PopulationTier.GERIATRIC: [
        r"\b(elderly|geriatric|older adults|octogenarian|nursing home)\b"
    ],
    PopulationTier.PREGNANCY: [
        r"\b(pregnant|gestational|maternal|trimester|postpartum)\b"
    ],
    PopulationTier.RENAL_IMPAIRED: [
        r"\b(hemodialysis|dialysis|end-stage renal|ckd stage [45]|renal failure|impaired renal|egfr\s*<\s*30)\b"
    ],
    PopulationTier.ANIMAL_PRECLINICAL: [
        r"\b(in vitro|in vivo|murine|mouse model|rat model|animal model|cell culture|xenograft)\b"
    ],
}

OUTCOME_PATTERNS = {
    OutcomeCategory.MORTALITY: [
        r"\b(mortality|death|fatality|fatalities|survival rate|death rate|hazard ratio for death|overall survival)\b"
    ],
    OutcomeCategory.ADVERSE_EVENTS: [
        r"\b(adverse event|side effect|toxicity|bleeding risk|hepatotoxicity|acute kidney injury|hypoglycemia)\b"
    ],
    OutcomeCategory.SURROGATE_BIOMARKER: [
        r"\b(hba1c|ldl-c|blood pressure|troponin|bnp|crp|biomarker level|ejection fraction)\b"
    ],
    OutcomeCategory.CLINICAL_EFFICACY: [
        r"\b(symptom relief|response rate|pain reduction|functional improvement|remission|clinical cure)\b"
    ],
}

CLINICAL_STOPWORDS = {
    "a", "an", "the", "in", "on", "of", "for", "with", "to", "and", "or", "is", "are", "was",
    "were", "by", "at", "as", "from",
    "trial", "trials", "study", "studies", "clinical", "randomized", "randomised", "controlled",
    "double-blind", "multicenter", "placebo", "versus", "vs", "meta-analysis", "systematic",
    "review", "cohort", "analysis", "data",
    "patient", "patients", "adult", "adults", "human", "humans", "subjects",
    "survival", "mortality", "morbidity", "outcome", "outcomes", "effect", "effects",
    "efficacy", "safety", "benefit", "risk", "rate", "rates", "results",
    "heart", "failure", "cardiac", "cardiovascular", "disease", "syndrome", "condition",
    "acute", "chronic", "severe", "mild", "moderate",
    "significantly", "improved", "failed", "reduce", "reducing", "reduced", "decreased",
    "increased", "associated", "compared", "evaluate", "assessment",
    "new", "novel", "based", "type", "first", "second", "use", "using",
}

SHORT_TERM_PATTERNS = [
    r"\b(short-term|in-hospital|30-day|1-month|28-day|acute phase|initial [0-9]+ hours)\b"
]

LONG_TERM_PATTERNS = [
    r"\b(long-term|1-year|2-year|5-year|10-year|extended follow-up|longitudinal follow-up)\b"
]

TREND_PATTERNS = [
    r"\b(non-significant|not statistically significant|trend towards|trend toward|did not reach statistical significance|p\s*>\s*0\.05|trended towards)\b"
]


_MISSING_PLACEHOLDERS = {"", "n/a", "na", "none", "null", "unknown", "unspecified", "not reported", "not specified"}


def _clean_text_field(value: Any) -> Optional[str]:
    """Normalize blank or placeholder metadata strings to None."""
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned or cleaned.lower() in _MISSING_PLACEHOLDERS:
        return None
    return cleaned


@dataclass
class PaperProfile:
    """Extracted clinical stance, target population, outcome domain, and trial context."""

    pmid: str
    title: str
    polarity: ClinicalPolarity
    populations: Set[PopulationTier] = field(default_factory=set)
    outcomes: Set[OutcomeCategory] = field(default_factory=set)
    duration: DurationTier = DurationTier.UNSPECIFIED
    intervention_tokens: Set[str] = field(default_factory=set)
    has_statistical_trend_only: bool = False
    validity_weight: float = 0.50
    key_finding_excerpt: str = ""
    missing_pico_fields: List[str] = field(default_factory=list)
    explicit_outcome_missing: bool = False


@dataclass
class ConflictAssessment:
    """Result of pairwise and aggregate conflict analysis with explicit uncertainty tracking."""

    has_conflict: bool
    confidence: str = "NONE"
    conflicting_pairs: List[Tuple[str, str]] = field(default_factory=list)
    conflict_summary: Optional[str] = None
    divergence_reasons: List[str] = field(default_factory=list)
    uncertainty_notes: List[str] = field(default_factory=list)
    is_population_divergence: bool = False
    is_outcome_divergence: bool = False
    is_duration_divergence: bool = False
    is_intervention_divergence: bool = False
    is_heuristic_only: bool = True
    missing_pico_sources: List[str] = field(default_factory=list)
    comparison_outcome: str = "UNSPECIFIED"
    evaluated_pair_count: int = 0
    comparable_pair_count: int = 0
    consistent_pair_count: int = 0
    incomparable_pair_count: int = 0
    insufficient_context_pair_count: int = 0
    has_trend_only_exclusion: bool = False
    skipped_low_validity_sources: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.has_conflict and self.comparison_outcome == "UNSPECIFIED":
            self.comparison_outcome = "CONFLICTING"

    def to_dict(self) -> dict:
        return {
            "has_conflict": self.has_conflict,
            "comparison_outcome": self.comparison_outcome,
            "confidence": self.confidence,
            "conflicting_pairs": self.conflicting_pairs,
            "conflict_summary": self.conflict_summary,
            "divergence_reasons": self.divergence_reasons,
            "uncertainty_notes": self.uncertainty_notes,
            "is_population_divergence": self.is_population_divergence,
            "is_outcome_divergence": self.is_outcome_divergence,
            "is_duration_divergence": self.is_duration_divergence,
            "is_intervention_divergence": self.is_intervention_divergence,
            "is_heuristic_only": self.is_heuristic_only,
            "missing_pico_sources": self.missing_pico_sources,
            "evaluated_pair_count": self.evaluated_pair_count,
            "comparable_pair_count": self.comparable_pair_count,
            "consistent_pair_count": self.consistent_pair_count,
            "incomparable_pair_count": self.incomparable_pair_count,
            "insufficient_context_pair_count": self.insufficient_context_pair_count,
            "has_trend_only_exclusion": self.has_trend_only_exclusion,
            "skipped_low_validity_sources": self.skipped_low_validity_sources,
        }


class ClinicalConflictDetector:
    """
    Heuristic engine to detect clinical contradictions among verified evidence items.

    Accepts generic dict/EvidenceItem objects. Uses optional PICO metadata if supplied,
    falling back to conservative surface-text heuristics otherwise.
    """

    def __init__(
        self,
        min_validity_for_conflict: float = 0.0,
        llm_server_url: Optional[str] = None,
        use_llm: bool = False,
        legacy_confidence_labels: bool = True,
    ):
        self.min_validity_for_conflict = min_validity_for_conflict
        self.llm_server_url = llm_server_url
        self.use_llm = use_llm
        self.legacy_confidence_labels = legacy_confidence_labels

        self.favorable_regexes = [re.compile(p, re.IGNORECASE) for p in FAVORABLE_PATTERNS]
        self.unfavorable_regexes = [re.compile(p, re.IGNORECASE) for p in UNFAVORABLE_PATTERNS]
        self.trend_regexes = [re.compile(p, re.IGNORECASE) for p in TREND_PATTERNS]
        self.short_term_regexes = [re.compile(p, re.IGNORECASE) for p in SHORT_TERM_PATTERNS]
        self.long_term_regexes = [re.compile(p, re.IGNORECASE) for p in LONG_TERM_PATTERNS]

        self.population_regexes: Dict[PopulationTier, List[re.Pattern]] = {
            tier: [re.compile(p, re.IGNORECASE) for p in patterns]
            for tier, patterns in POPULATION_PATTERNS.items()
        }
        self.outcome_regexes: Dict[OutcomeCategory, List[re.Pattern]] = {
            cat: [re.compile(p, re.IGNORECASE) for p in patterns]
            for cat, patterns in OUTCOME_PATTERNS.items()
        }

    def extract_interventions(self, title: str, explicit_intervention: Optional[str] = None) -> Set[str]:
        """Extract candidate intervention/drug tokens from explicit metadata or title."""
        clean_explicit = _clean_text_field(explicit_intervention) or ""
        clean_title = _clean_text_field(title) or ""
        source = f"{clean_explicit} {clean_title}".strip().lower()
        if not source:
            return set()
        words = re.findall(r"\b[a-zA-Z]{3,}\b", source)
        return {w for w in words if w not in CLINICAL_STOPWORDS}

    def analyze_paper_profile(self, doc: Any) -> PaperProfile:
        """Analyze a document to determine polarity, population, outcome, duration, and missing PICO."""
        if hasattr(doc, "source_id") and hasattr(doc, "text") and not isinstance(doc, Mapping):
            pmid = str(doc.source_id)
            title = str(getattr(doc, "title", "") or "")
            abstract = str(getattr(doc, "text", "") or "")
            supplied_meta = dict(getattr(doc, "metadata", {}) or {})
            validity_weight = float(supplied_meta.get("validity_weight", 0.50))
        else:
            pmid = str(doc.get("source_id") or doc.get("pmid") or doc.get("id") or "")
            title = str(doc.get("title") or "")
            abstract = str(doc.get("text") or doc.get("abstract") or "")
            nested = doc.get("metadata")
            supplied_meta = dict(nested) if isinstance(nested, Mapping) else {}
            validity_weight = float(doc.get("validity_weight", supplied_meta.get("validity_weight", 0.50)))

        full_text = f"{title}\n{abstract}"

        has_trend_only = any(r.search(full_text) for r in self.trend_regexes)
        fav_count = sum(len(r.findall(full_text)) for r in self.favorable_regexes)
        unfav_count = sum(len(r.findall(full_text)) for r in self.unfavorable_regexes)

        if has_trend_only and not ("p<0.05" in full_text.lower() or "statistically significant" in full_text.lower()):
            polarity = ClinicalPolarity.NEUTRAL
        elif fav_count > unfav_count and fav_count >= 1:
            polarity = ClinicalPolarity.FAVORABLE
        elif unfav_count > fav_count and unfav_count >= 1:
            polarity = ClinicalPolarity.UNFAVORABLE
        elif fav_count == unfav_count and fav_count >= 1:
            polarity = ClinicalPolarity.NEUTRAL
        else:
            polarity = ClinicalPolarity.UNCLEAR

        pop_hint = _clean_text_field(supplied_meta.get("population")) or ""
        pop_text = f"{pop_hint}\n{full_text}".strip()
        detected_populations: Set[PopulationTier] = set()
        for tier, regexes in self.population_regexes.items():
            if any(r.search(pop_text) for r in regexes):
                detected_populations.add(tier)
        if not detected_populations:
            detected_populations.add(PopulationTier.GENERAL_ADULT)

        has_outcome_key = "outcome" in supplied_meta
        out_hint_clean = _clean_text_field(supplied_meta.get("outcome"))
        out_hint = out_hint_clean or ""
        out_text = f"{out_hint}\n{full_text}".strip()
        detected_outcomes: Set[OutcomeCategory] = set()
        for cat, regexes in self.outcome_regexes.items():
            if any(r.search(out_text) for r in regexes):
                detected_outcomes.add(cat)
        if not detected_outcomes:
            detected_outcomes.add(OutcomeCategory.GENERAL)
        explicit_outcome_missing = (
            has_outcome_key
            and out_hint_clean is None
            and OutcomeCategory.GENERAL in detected_outcomes
            and len(detected_outcomes) == 1
        )

        dur_hint = _clean_text_field(supplied_meta.get("duration")) or ""
        dur_text = f"{dur_hint}\n{full_text}".strip()
        if any(r.search(dur_text) for r in self.short_term_regexes):
            duration = DurationTier.SHORT_TERM
        elif any(r.search(dur_text) for r in self.long_term_regexes):
            duration = DurationTier.LONG_TERM
        else:
            duration = DurationTier.UNSPECIFIED

        interventions = self.extract_interventions(title, supplied_meta.get("intervention"))

        missing_pico: List[str] = []
        if not pop_hint:
            missing_pico.append("population")
        if not _clean_text_field(supplied_meta.get("intervention")) and not interventions:
            missing_pico.append("intervention")
        if not _clean_text_field(supplied_meta.get("comparator")):
            missing_pico.append("comparator")
        if not out_hint_clean and OutcomeCategory.GENERAL in detected_outcomes and len(detected_outcomes) == 1:
            missing_pico.append("outcome")
        if duration == DurationTier.UNSPECIFIED:
            missing_pico.append("duration")

        return PaperProfile(
            pmid=pmid,
            title=title,
            polarity=polarity,
            populations=detected_populations,
            outcomes=detected_outcomes,
            duration=duration,
            intervention_tokens=interventions,
            has_statistical_trend_only=has_trend_only,
            validity_weight=validity_weight,
            key_finding_excerpt=title[:150],
            missing_pico_fields=missing_pico,
            explicit_outcome_missing=explicit_outcome_missing,
        )

    def are_interventions_comparable(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[bool, Optional[str]]:
        """
        Check whether two papers share explicit comparable intervention tokens.
        Missing or empty intervention tokens are NOT treated as a match and NOT
        treated as explicit intervention divergence; callers distinguish missing
        context from explicit non-overlapping interventions.
        """
        if not p1.intervention_tokens or not p2.intervention_tokens:
            return False, "Intervention context is missing or unspecified in at least one study."
        shared = p1.intervention_tokens.intersection(p2.intervention_tokens)
        if not shared:
            return False, (
                f"Discrepancy in intervention: studies evaluate non-overlapping therapies "
                f"({', '.join(sorted(list(p1.intervention_tokens))[:2])} vs "
                f"{', '.join(sorted(list(p2.intervention_tokens))[:2])})."
            )
        return True, None

    def are_durations_comparable(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[bool, Optional[str]]:
        if (p1.duration == DurationTier.SHORT_TERM and p2.duration == DurationTier.LONG_TERM) or \
           (p1.duration == DurationTier.LONG_TERM and p2.duration == DurationTier.SHORT_TERM):
            return False, "Follow-up duration divergence: acute short-term endpoint versus extended long-term follow-up."
        return True, None

    def are_populations_compatible(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[bool, Optional[str]]:
        if (PopulationTier.ANIMAL_PRECLINICAL in p1.populations) != (PopulationTier.ANIMAL_PRECLINICAL in p2.populations):
            return False, "Discrepancy due to preclinical (in vitro/animal) vs human clinical models."
        if (PopulationTier.PEDIATRIC in p1.populations) and (PopulationTier.GERIATRIC in p2.populations):
            return False, "Differing target demographics: pediatric population versus geriatric population."
        if (PopulationTier.GERIATRIC in p1.populations) and (PopulationTier.PEDIATRIC in p2.populations):
            return False, "Differing target demographics: geriatric population versus pediatric population."
        if (PopulationTier.RENAL_IMPAIRED in p1.populations) != (PopulationTier.RENAL_IMPAIRED in p2.populations):
            return False, "Differing organ risk profiles: end-stage renal disease versus non-renal cohorts."
        if (PopulationTier.PREGNANCY in p1.populations) != (PopulationTier.PREGNANCY in p2.populations):
            return False, "Differing clinical context: pregnant patients versus general population."
        return True, None

    def are_outcomes_comparable(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[bool, Optional[str]]:
        if (OutcomeCategory.SURROGATE_BIOMARKER in p1.outcomes and OutcomeCategory.MORTALITY not in p1.outcomes) and \
           (OutcomeCategory.MORTALITY in p2.outcomes and OutcomeCategory.SURROGATE_BIOMARKER not in p2.outcomes):
            return False, "Outcome divergence: surrogate biomarker modulation versus all-cause mortality."
        if (OutcomeCategory.SURROGATE_BIOMARKER in p2.outcomes and OutcomeCategory.MORTALITY not in p2.outcomes) and \
           (OutcomeCategory.MORTALITY in p1.outcomes and OutcomeCategory.SURROGATE_BIOMARKER not in p1.outcomes):
            return False, "Outcome divergence: all-cause mortality versus surrogate biomarker modulation."
        return True, None

    def _evaluate_pair(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[str, str, Optional[str]]:
        """
        Conservatively evaluate a pair of PaperProfiles.
        Returns (outcome, summary, uncertainty_note) where outcome is one of:
          CONFLICTING | CONSISTENT | INCOMPARABLE | INSUFFICIENT_CONTEXT
        """
        if p1.has_statistical_trend_only or p2.has_statistical_trend_only:
            return (
                "INSUFFICIENT_CONTEXT",
                "Non-conflicting: finding represents a non-statistically significant trend.",
                None,
            )

        pop_compat, pop_reason = self.are_populations_compatible(p1, p2)
        if not pop_compat:
            return ("INCOMPARABLE", f"Non-conflicting: {pop_reason}", None)

        out_compat, out_reason = self.are_outcomes_comparable(p1, p2)
        if not out_compat:
            return ("INCOMPARABLE", f"Non-conflicting: {out_reason}", None)

        dur_compat, dur_reason = self.are_durations_comparable(p1, p2)
        if not dur_compat:
            return ("INCOMPARABLE", f"Non-conflicting: {dur_reason}", None)

        if not p1.intervention_tokens or not p2.intervention_tokens:
            return (
                "INSUFFICIENT_CONTEXT",
                "Insufficient context: intervention is missing or unspecified in one or both studies.",
                None,
            )

        int_compat, int_reason = self.are_interventions_comparable(p1, p2)
        if not int_compat:
            return ("INCOMPARABLE", f"Non-conflicting: {int_reason}", None)

        if p1.explicit_outcome_missing or p2.explicit_outcome_missing:
            return (
                "INSUFFICIENT_CONTEXT",
                "Insufficient context: explicit outcome metadata is missing in one or both studies.",
                None,
            )

        if p1.polarity == ClinicalPolarity.UNCLEAR or p2.polarity == ClinicalPolarity.UNCLEAR:
            return (
                "INSUFFICIENT_CONTEXT",
                "Insufficient context: clinical effect direction is unclear in at least one study.",
                None,
            )

        is_polar_opposite = (
            (p1.polarity == ClinicalPolarity.FAVORABLE and p2.polarity == ClinicalPolarity.UNFAVORABLE) or
            (p1.polarity == ClinicalPolarity.UNFAVORABLE and p2.polarity == ClinicalPolarity.FAVORABLE)
        )
        if is_polar_opposite:
            summary = (
                f"Potential clinical contradiction (heuristic) between {p1.pmid} "
                f"({p1.polarity.value}: '{p1.title[:75]}...') and {p2.pmid} "
                f"({p2.polarity.value}: '{p2.title[:75]}...')."
            )
            uncertainty = (
                f"Source {p1.pmid} vs {p2.pmid}: Heuristic text comparison detected opposing findings, "
                f"but exact dosing, protocol details, and verified statistical parameters are unextracted from raw abstract text."
            )
            return ("CONFLICTING", summary, uncertainty)

        if p1.polarity == p2.polarity:
            return (
                "CONSISTENT",
                f"Comparable findings appear consistent ({p1.polarity.value}).",
                None,
            )

        return (
            "INSUFFICIENT_CONTEXT",
            "Insufficient context: mixed or neutral intra-study polarity prevents reliable concordance.",
            None,
        )

    def detect_pairwise_conflict(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[bool, str, Optional[str]]:
        outcome, summary, note = self._evaluate_pair(p1, p2)
        return outcome == "CONFLICTING", summary, note

    def detect_conflicts(self, verified_docs: Sequence[Any]) -> ConflictAssessment:
        """Evaluate a set of verified evidence documents for contradictory conclusions."""
        if len(verified_docs) < 2:
            return ConflictAssessment(
                has_conflict=False,
                comparison_outcome="INSUFFICIENT_CONTEXT",
                uncertainty_notes=(
                    ["Single document supplied; cross-study comparison requires at least two valid documents."]
                    if len(verified_docs) == 1
                    else []
                ),
            )

        profiles = [self.analyze_paper_profile(doc) for doc in verified_docs]
        missing_pico_sources = [p.pmid for p in profiles if p.missing_pico_fields]

        eligible_profiles: List[PaperProfile] = []
        skipped_low_validity: List[str] = []
        for p in profiles:
            if p.validity_weight >= self.min_validity_for_conflict:
                eligible_profiles.append(p)
            else:
                skipped_low_validity.append(p.pmid)

        skip_notes: List[str] = []
        if skipped_low_validity:
            skip_notes.append(
                f"Source(s) {', '.join(skipped_low_validity)} excluded from conflict comparison because "
                f"validity_weight < min_validity_for_conflict ({self.min_validity_for_conflict:.2f})."
            )

        if len(eligible_profiles) < 2:
            return ConflictAssessment(
                has_conflict=False,
                comparison_outcome="INSUFFICIENT_CONTEXT",
                uncertainty_notes=skip_notes,
                missing_pico_sources=missing_pico_sources,
                skipped_low_validity_sources=skipped_low_validity,
            )

        conflicting_pairs: List[Tuple[str, str]] = []
        conflict_summaries: List[str] = []
        divergence_reasons: List[str] = []
        uncertainty_notes: List[str] = list(skip_notes)
        has_pop_divergence = False
        has_out_divergence = False
        has_dur_divergence = False
        has_int_divergence = False
        has_trend_only_exclusion = False
        evaluated_pair_count = 0
        comparable_pair_count = 0
        consistent_pair_count = 0
        incomparable_pair_count = 0
        insufficient_context_pair_count = 0

        for i in range(len(eligible_profiles)):
            for j in range(i + 1, len(eligible_profiles)):
                p1 = eligible_profiles[i]
                p2 = eligible_profiles[j]
                evaluated_pair_count += 1

                if p1.intervention_tokens and p2.intervention_tokens:
                    int_compat, int_reason = self.are_interventions_comparable(p1, p2)
                    if not int_compat:
                        has_int_divergence = True
                        divergence_reasons.append(f"Source {p1.pmid} vs {p2.pmid}: {int_reason}")

                pop_compat, pop_reason = self.are_populations_compatible(p1, p2)
                if not pop_compat:
                    has_pop_divergence = True
                    divergence_reasons.append(f"Source {p1.pmid} vs {p2.pmid}: {pop_reason}")

                out_compat, out_reason = self.are_outcomes_comparable(p1, p2)
                if not out_compat:
                    has_out_divergence = True
                    divergence_reasons.append(f"Source {p1.pmid} vs {p2.pmid}: {out_reason}")

                dur_compat, dur_reason = self.are_durations_comparable(p1, p2)
                if not dur_compat:
                    has_dur_divergence = True
                    divergence_reasons.append(f"Source {p1.pmid} vs {p2.pmid}: {dur_reason}")

                if p1.has_statistical_trend_only or p2.has_statistical_trend_only:
                    has_trend_only_exclusion = True

                pair_outcome, summary, note = self._evaluate_pair(p1, p2)
                if pair_outcome == "CONFLICTING":
                    comparable_pair_count += 1
                    conflicting_pairs.append((p1.pmid, p2.pmid))
                    conflict_summaries.append(summary)
                    if note:
                        uncertainty_notes.append(note)
                elif pair_outcome == "CONSISTENT":
                    comparable_pair_count += 1
                    consistent_pair_count += 1
                elif pair_outcome == "INCOMPARABLE":
                    incomparable_pair_count += 1
                else:
                    insufficient_context_pair_count += 1

        if conflicting_pairs:
            conf_label = ("HIGH" if not uncertainty_notes else "MODERATE") if self.legacy_confidence_labels else "MODERATE_HEURISTIC"
            return ConflictAssessment(
                has_conflict=True,
                comparison_outcome="CONFLICTING",
                confidence=conf_label,
                conflicting_pairs=conflicting_pairs,
                conflict_summary=" | ".join(conflict_summaries),
                divergence_reasons=divergence_reasons,
                uncertainty_notes=uncertainty_notes,
                is_population_divergence=has_pop_divergence,
                is_outcome_divergence=has_out_divergence,
                is_duration_divergence=has_dur_divergence,
                is_intervention_divergence=has_int_divergence,
                is_heuristic_only=True,
                missing_pico_sources=missing_pico_sources,
                evaluated_pair_count=evaluated_pair_count,
                comparable_pair_count=comparable_pair_count,
                consistent_pair_count=consistent_pair_count,
                incomparable_pair_count=incomparable_pair_count,
                insufficient_context_pair_count=insufficient_context_pair_count,
                has_trend_only_exclusion=has_trend_only_exclusion,
                skipped_low_validity_sources=skipped_low_validity,
            )

        if consistent_pair_count > 0:
            overall_outcome = "CONSISTENT"
        elif incomparable_pair_count > 0:
            overall_outcome = "INCOMPARABLE"
        else:
            overall_outcome = "INSUFFICIENT_CONTEXT"

        return ConflictAssessment(
            has_conflict=False,
            comparison_outcome=overall_outcome,
            confidence="NONE",
            conflicting_pairs=[],
            conflict_summary=None,
            divergence_reasons=divergence_reasons,
            uncertainty_notes=uncertainty_notes,
            is_population_divergence=has_pop_divergence,
            is_outcome_divergence=has_out_divergence,
            is_duration_divergence=has_dur_divergence,
            is_intervention_divergence=has_int_divergence,
            is_heuristic_only=True,
            missing_pico_sources=missing_pico_sources,
            evaluated_pair_count=evaluated_pair_count,
            comparable_pair_count=comparable_pair_count,
            consistent_pair_count=consistent_pair_count,
            incomparable_pair_count=incomparable_pair_count,
            insufficient_context_pair_count=insufficient_context_pair_count,
            has_trend_only_exclusion=has_trend_only_exclusion,
            skipped_low_validity_sources=skipped_low_validity,
        )


_DEFAULT_CONFLICT_DETECTOR = ClinicalConflictDetector()


def detect_evidence_conflict(verified_docs: Sequence[Any]) -> ConflictAssessment:
    """Convenience functional interface to detect clinical conflict."""
    return _DEFAULT_CONFLICT_DETECTOR.detect_conflicts(verified_docs)
