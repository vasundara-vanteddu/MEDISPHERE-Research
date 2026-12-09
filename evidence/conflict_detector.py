"""
Clinical Conflict and Contradiction Detector for MEDISPHERE.

Detects genuine medical evidence conflict between top retrieved research papers
while strictly avoiding false contradictions caused by:
1. Different patient populations (e.g. pediatric vs geriatric, normal renal vs CKD, animal vs human).
2. Different clinical endpoints or outcomes (e.g. surrogate biomarker reduction vs all-cause mortality).
3. Complementary or non-overlapping study contexts.

Architecture:
- Stance and polarity extraction (Favorable, Unfavorable, Neutral).
- Population compatibility filter.
- Endpoint/Outcome comparability filter.
- Optional zero-temperature LLM verification via local llama.cpp when available.
"""

from dataclasses import dataclass, field
from enum import Enum
import json
import re
from typing import Dict, List, Optional, Set, Tuple
import urllib.request
import urllib.error


class ClinicalPolarity(str, Enum):
    FAVORABLE = "FAVORABLE"          # Demonstrated efficacy, benefit, improved survival, positive effect
    UNFAVORABLE = "UNFAVORABLE"      # Ineffective, lack of benefit, adverse harm, increased mortality
    NEUTRAL = "NEUTRAL"              # Equivalence, non-inferiority, inconclusive, no difference
    UNCLEAR = "UNCLEAR"              # Purely descriptive, non-interventional, or ambiguous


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


# ---------------------------------------------------------------------------
# Lexicons for Clinical Polarity, Population, and Outcomes
# ---------------------------------------------------------------------------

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


# Clinical stop words to ignore when comparing primary intervention names.
# These are domain-generic words that appear in titles regardless of which drug is studied
# and must NOT be used as shared-token evidence of intervention overlap.
CLINICAL_STOPWORDS = {
    # Articles and prepositions
    "a", "an", "the", "in", "on", "of", "for", "with", "to", "and", "or", "is", "are", "was",
    "were", "by", "at", "as", "from",
    # Study design terms
    "trial", "trials", "study", "studies", "clinical", "randomized", "randomised", "controlled",
    "double-blind", "multicenter", "placebo", "versus", "vs", "meta-analysis", "systematic",
    "review", "cohort", "analysis", "data",
    # Generic population descriptors
    "patient", "patients", "adult", "adults", "human", "humans", "subjects",
    # Generic outcome words that appear across all drug studies
    "survival", "mortality", "morbidity", "outcome", "outcomes", "effect", "effects",
    "efficacy", "safety", "benefit", "risk", "rate", "rates", "results",
    # Generic anatomical and disease-category terms that appear across many cardiac/metabolic/oncology studies
    "heart", "failure", "cardiac", "cardiovascular", "disease", "syndrome", "condition",
    "acute", "chronic", "severe", "mild", "moderate",
    # Generic action words used in titles regardless of drug
    "significantly", "improved", "failed", "reduce", "reducing", "reduced", "decreased",
    "increased", "associated", "compared", "evaluate", "assessment",
    # Miscellaneous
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


class DurationTier(str, Enum):
    SHORT_TERM = "short_term"      # In-hospital, 30-day, acute phase (< 90 days)
    LONG_TERM = "long_term"        # 1-year, 5-year, 10-year, extended follow-up
    UNSPECIFIED = "unspecified"


@dataclass
class PaperProfile:
    """
    Extracted clinical stance, target population, outcome domain, and trial context.
    """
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


@dataclass
class ConflictAssessment:
    """
    Result of pairwise and aggregate conflict analysis with explicit uncertainty tracking.
    """
    has_conflict: bool
    confidence: str = "NONE"  # "HIGH", "MODERATE", "LOW", "NONE"
    conflicting_pairs: List[Tuple[str, str]] = field(default_factory=list)
    conflict_summary: Optional[str] = None
    divergence_reasons: List[str] = field(default_factory=list)
    uncertainty_notes: List[str] = field(default_factory=list)
    is_population_divergence: bool = False
    is_outcome_divergence: bool = False
    is_duration_divergence: bool = False
    is_intervention_divergence: bool = False

    def to_dict(self) -> dict:
        return {
            "has_conflict": self.has_conflict,
            "confidence": self.confidence,
            "conflicting_pairs": self.conflicting_pairs,
            "conflict_summary": self.conflict_summary,
            "divergence_reasons": self.divergence_reasons,
            "uncertainty_notes": self.uncertainty_notes,
            "is_population_divergence": self.is_population_divergence,
            "is_outcome_divergence": self.is_outcome_divergence,
            "is_duration_divergence": self.is_duration_divergence,
            "is_intervention_divergence": self.is_intervention_divergence,
        }


class ClinicalConflictDetector:
    """
    Engine to identify true clinical contradictions among verified evidence papers.
    Accounts for intervention comparability, population compatibility, outcome definitions,
    follow-up duration, and statistical significance.
    """

    def __init__(
        self,
        min_validity_for_conflict: float = 0.35,
        llm_server_url: Optional[str] = "http://127.0.0.1:8080/v1/chat/completions",
        use_llm: bool = False,
    ):
        self.min_validity_for_conflict = min_validity_for_conflict
        self.llm_server_url = llm_server_url
        self.use_llm = use_llm

        # Compile regexes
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

    def extract_interventions(self, title: str) -> Set[str]:
        """Extract candidate intervention/drug tokens from title."""
        words = re.findall(r"\b[a-zA-Z]{3,}\b", title.lower())
        return {w for w in words if w not in CLINICAL_STOPWORDS}

    def analyze_paper_profile(self, doc: dict) -> PaperProfile:
        """
        Analyze a document to determine its clinical polarity, population, outcome focus,
        follow-up duration, and statistical certainty.
        """
        pmid = str(doc.get("pmid", ""))
        title = doc.get("title", "")
        abstract = doc.get("abstract", "")
        full_text = f"{title}\n{abstract}"

        # 1. Check statistical trend vs true significance
        has_trend_only = any(r.search(full_text) for r in self.trend_regexes)

        # 2. Determine clinical polarity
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

        # 3. Identify target populations
        detected_populations: Set[PopulationTier] = set()
        for tier, regexes in self.population_regexes.items():
            if any(r.search(full_text) for r in regexes):
                detected_populations.add(tier)
        if not detected_populations:
            detected_populations.add(PopulationTier.GENERAL_ADULT)

        # 4. Identify outcome categories
        detected_outcomes: Set[OutcomeCategory] = set()
        for cat, regexes in self.outcome_regexes.items():
            if any(r.search(full_text) for r in regexes):
                detected_outcomes.add(cat)
        if not detected_outcomes:
            detected_outcomes.add(OutcomeCategory.GENERAL)

        # 5. Identify follow-up duration
        if any(r.search(full_text) for r in self.short_term_regexes):
            duration = DurationTier.SHORT_TERM
        elif any(r.search(full_text) for r in self.long_term_regexes):
            duration = DurationTier.LONG_TERM
        else:
            duration = DurationTier.UNSPECIFIED

        # 6. Extract candidate interventions
        interventions = self.extract_interventions(title)

        validity_weight = float(doc.get("validity_weight", 0.50))
        excerpt = title[:150]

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
            key_finding_excerpt=excerpt,
        )

    def are_interventions_comparable(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[bool, Optional[str]]:
        """
        Check if two papers evaluate the same or overlapping clinical intervention.
        Papers studying completely different drugs do NOT contradict each other.
        """
        if not p1.intervention_tokens or not p2.intervention_tokens:
            # Cannot confirm mismatch from title tokens alone; allow downstream checks
            return True, None

        shared = p1.intervention_tokens.intersection(p2.intervention_tokens)
        if not shared:
            return False, (
                f"Discrepancy in intervention: studies evaluate non-overlapping therapies "
                f"({', '.join(sorted(list(p1.intervention_tokens))[:2])} vs "
                f"{', '.join(sorted(list(p2.intervention_tokens))[:2])})."
            )

        return True, None

    def are_durations_comparable(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[bool, Optional[str]]:
        """
        Check if two papers evaluate comparable follow-up time horizons.
        Short-term in-hospital mortality vs 5-year extended survival do NOT directly contradict.
        """
        if (p1.duration == DurationTier.SHORT_TERM and p2.duration == DurationTier.LONG_TERM) or \
           (p1.duration == DurationTier.LONG_TERM and p2.duration == DurationTier.SHORT_TERM):
            return False, "Follow-up duration divergence: acute short-term endpoint versus extended long-term follow-up."
        return True, None

    def are_populations_compatible(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[bool, Optional[str]]:
        """
        Check if two papers study compatible populations.
        Different populations (e.g. pediatric vs elderly, animal vs human) do NOT contradict each other.
        """
        # Animal vs Human is NOT a clinical conflict
        if (PopulationTier.ANIMAL_PRECLINICAL in p1.populations) != (PopulationTier.ANIMAL_PRECLINICAL in p2.populations):
            return False, "Discrepancy due to preclinical (in vitro/animal) vs human clinical models."

        # Pediatric vs Geriatric is NOT a contradiction
        if (PopulationTier.PEDIATRIC in p1.populations) and (PopulationTier.GERIATRIC in p2.populations):
            return False, "Differing target demographics: pediatric population versus geriatric population."
        if (PopulationTier.GERIATRIC in p1.populations) and (PopulationTier.PEDIATRIC in p2.populations):
            return False, "Differing target demographics: geriatric population versus pediatric population."

        # Renal failure vs General population
        if (PopulationTier.RENAL_IMPAIRED in p1.populations) != (PopulationTier.RENAL_IMPAIRED in p2.populations):
            return False, "Differing organ risk profiles: end-stage renal disease versus non-renal cohorts."

        # Pregnancy cohort vs General
        if (PopulationTier.PREGNANCY in p1.populations) != (PopulationTier.PREGNANCY in p2.populations):
            return False, "Differing clinical context: pregnant patients versus general population."

        return True, None

    def are_outcomes_comparable(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[bool, Optional[str]]:
        """
        Check if two papers evaluate comparable clinical endpoints.
        Surrogate biomarkers (e.g. LDL lowering) vs Mortality (survival) do NOT contradict each other.
        """
        # If one measures solely surrogate biomarkers and the other measures mortality
        if (OutcomeCategory.SURROGATE_BIOMARKER in p1.outcomes and OutcomeCategory.MORTALITY not in p1.outcomes) and \
           (OutcomeCategory.MORTALITY in p2.outcomes and OutcomeCategory.SURROGATE_BIOMARKER not in p2.outcomes):
            return False, "Outcome divergence: surrogate biomarker modulation versus all-cause mortality."

        if (OutcomeCategory.SURROGATE_BIOMARKER in p2.outcomes and OutcomeCategory.MORTALITY not in p2.outcomes) and \
           (OutcomeCategory.MORTALITY in p1.outcomes and OutcomeCategory.SURROGATE_BIOMARKER not in p1.outcomes):
            return False, "Outcome divergence: all-cause mortality versus surrogate biomarker modulation."

        return True, None

    def detect_pairwise_conflict(self, p1: PaperProfile, p2: PaperProfile) -> Tuple[bool, str, Optional[str]]:
        """
        Evaluate if two papers directly contradict each other.
        Returns: (is_conflict, summary, uncertainty_note)
        """
        # Statistical certainty check
        if p1.has_statistical_trend_only or p2.has_statistical_trend_only:
            return False, "Non-conflicting: finding represents a non-statistically significant trend.", None

        # Opposite polarity check: One favorable, one unfavorable
        is_polar_opposite = (
            (p1.polarity == ClinicalPolarity.FAVORABLE and p2.polarity == ClinicalPolarity.UNFAVORABLE) or
            (p1.polarity == ClinicalPolarity.UNFAVORABLE and p2.polarity == ClinicalPolarity.FAVORABLE)
        )
        if not is_polar_opposite:
            return False, "No opposite claim polarity detected.", None

        # 1. Intervention comparability check
        int_compat, int_reason = self.are_interventions_comparable(p1, p2)
        if not int_compat:
            return False, f"Non-conflicting: {int_reason}", None

        # 2. Population compatibility check
        pop_compat, pop_reason = self.are_populations_compatible(p1, p2)
        if not pop_compat:
            return False, f"Non-conflicting: {pop_reason}", None

        # 3. Outcome comparability check
        out_compat, out_reason = self.are_outcomes_comparable(p1, p2)
        if not out_compat:
            return False, f"Non-conflicting: {out_reason}", None

        # 4. Duration comparability check
        dur_compat, dur_reason = self.are_durations_comparable(p1, p2)
        if not dur_compat:
            return False, f"Non-conflicting: {dur_reason}", None

        # Direct contradiction confirmed
        summary = (
            f"Genuine clinical contradiction between PMID {p1.pmid} "
            f"({p1.polarity.value}: '{p1.title[:75]}...') and PMID {p2.pmid} "
            f"({p2.polarity.value}: '{p2.title[:75]}...')."
        )
        uncertainty = (
            f"PMID {p1.pmid} vs {p2.pmid}: Intervention and primary outcome match, but exact dosing "
            f"and protocol parameters are unextracted from raw abstract text."
        )
        return True, summary, uncertainty

    def detect_conflicts(self, verified_docs: List[dict]) -> ConflictAssessment:
        """
        Evaluate a set of verified evidence documents for contradictory conclusions.
        """
        if len(verified_docs) < 2:
            return ConflictAssessment(has_conflict=False)

        # Profile all papers
        profiles = [self.analyze_paper_profile(doc) for doc in verified_docs]

        # Only evaluate papers with sufficient validity
        eligible_profiles = [
            p for p in profiles
            if p.validity_weight >= self.min_validity_for_conflict
        ]

        if len(eligible_profiles) < 2:
            return ConflictAssessment(has_conflict=False)

        conflicting_pairs: List[Tuple[str, str]] = []
        conflict_summaries: List[str] = []
        divergence_reasons: List[str] = []
        uncertainty_notes: List[str] = []
        has_pop_divergence = False
        has_out_divergence = False
        has_dur_divergence = False
        has_int_divergence = False

        # Check all unique pairs
        for i in range(len(eligible_profiles)):
            for j in range(i + 1, len(eligible_profiles)):
                p1 = eligible_profiles[i]
                p2 = eligible_profiles[j]

                # Check intervention compatibility
                int_compat, int_reason = self.are_interventions_comparable(p1, p2)
                if not int_compat:
                    has_int_divergence = True
                    divergence_reasons.append(f"PMID {p1.pmid} vs {p2.pmid}: {int_reason}")

                # Check population compatibility
                pop_compat, pop_reason = self.are_populations_compatible(p1, p2)
                if not pop_compat:
                    has_pop_divergence = True
                    divergence_reasons.append(f"PMID {p1.pmid} vs {p2.pmid}: {pop_reason}")

                # Check outcome compatibility
                out_compat, out_reason = self.are_outcomes_comparable(p1, p2)
                if not out_compat:
                    has_out_divergence = True
                    divergence_reasons.append(f"PMID {p1.pmid} vs {p2.pmid}: {out_reason}")

                # Check duration compatibility
                dur_compat, dur_reason = self.are_durations_comparable(p1, p2)
                if not dur_compat:
                    has_dur_divergence = True
                    divergence_reasons.append(f"PMID {p1.pmid} vs {p2.pmid}: {dur_reason}")

                # Check direct contradiction
                is_conflict, summary, note = self.detect_pairwise_conflict(p1, p2)
                if is_conflict:
                    conflicting_pairs.append((p1.pmid, p2.pmid))
                    conflict_summaries.append(summary)
                    if note:
                        uncertainty_notes.append(note)

        if conflicting_pairs:
            return ConflictAssessment(
                has_conflict=True,
                confidence="HIGH" if not uncertainty_notes else "MODERATE",
                conflicting_pairs=conflicting_pairs,
                conflict_summary=" | ".join(conflict_summaries),
                divergence_reasons=divergence_reasons,
                uncertainty_notes=uncertainty_notes,
                is_population_divergence=has_pop_divergence,
                is_outcome_divergence=has_out_divergence,
                is_duration_divergence=has_dur_divergence,
                is_intervention_divergence=has_int_divergence,
            )

        return ConflictAssessment(
            has_conflict=False,
            confidence="NONE",
            conflicting_pairs=[],
            conflict_summary=None,
            divergence_reasons=divergence_reasons,
            uncertainty_notes=uncertainty_notes,
            is_population_divergence=has_pop_divergence,
            is_outcome_divergence=has_out_divergence,
            is_duration_divergence=has_dur_divergence,
            is_intervention_divergence=has_int_divergence,
        )


# Global default detector instance
_DEFAULT_CONFLICT_DETECTOR = ClinicalConflictDetector()


def detect_evidence_conflict(verified_docs: List[dict]) -> ConflictAssessment:
    """
    Convenience functional interface to detect clinical conflict.
    """
    return _DEFAULT_CONFLICT_DETECTOR.detect_conflicts(verified_docs)

