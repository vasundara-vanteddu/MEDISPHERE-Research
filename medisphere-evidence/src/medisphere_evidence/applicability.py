"""
Clinical evidence applicability classification and provenance representation.

Separates study population, experimental setting, and human-subject status so
background mentions of patients, human-derived biological materials, secondary
human datasets, and preclinical/computational models are not conflated with
human clinical participant evidence.

Supports field-level merging across cache_entry, user-supplied metadata, and
contextual text inference with explicit cross-source and cross-dimensional
conflict detection.

All rules are deterministic heuristics; uncertainty tiers reflect structural
and contextual agreement rather than calibrated empirical probabilities.
Phase 4 provides applicability classification and traceability only; gate-level
applicability enforcement is deferred to Phase 5.
"""

from collections.abc import Iterable as AbcIterable
from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

RULESET_VERSION = "applicability-v2.1-contextual"


class EvidenceApplicability(str, Enum):
    """Coarse legacy applicability tier retained for backward compatibility."""

    HUMAN = "HUMAN"
    PRECLINICAL = "PRECLINICAL"
    IN_VITRO = "IN_VITRO"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


class ApplicabilityPopulation(str, Enum):
    """Biological population or system directly studied."""

    HUMAN = "HUMAN"
    ANIMAL = "ANIMAL"
    CELL_TISSUE = "CELL_TISSUE"
    NON_CELLULAR_BIOLOGICAL = "NON_CELLULAR_BIOLOGICAL"
    COMPUTATIONAL_SYNTHETIC = "COMPUTATIONAL_SYNTHETIC"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


class ExperimentalSetting(str, Enum):
    """Primary investigative setting of the source evidence."""

    CLINICAL_INTERVENTIONAL = "CLINICAL_INTERVENTIONAL"
    CLINICAL_OBSERVATIONAL = "CLINICAL_OBSERVATIONAL"
    IN_VIVO_ANIMAL = "IN_VIVO_ANIMAL"
    IN_VITRO = "IN_VITRO"
    EX_VIVO = "EX_VIVO"
    ORGANOID = "ORGANOID"
    IN_SILICO = "IN_SILICO"
    SYNTHESIS = "SYNTHESIS"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


class HumanSubjectStatus(str, Enum):
    """Distinguishes clinical human participants from tissue/cells and secondary records."""

    HUMAN_PARTICIPANTS = "HUMAN_PARTICIPANTS"
    HUMAN_DERIVED_MATERIAL = "HUMAN_DERIVED_MATERIAL"
    HUMAN_SECONDARY_DATA = "HUMAN_SECONDARY_DATA"
    NO_HUMAN_SUBJECTS = "NO_HUMAN_SUBJECTS"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


def _require_enum_instance(enum_cls: Any, value: Any, *, field_name: str) -> Any:
    if not isinstance(value, enum_cls):
        raise TypeError(
            f"{field_name} must be a {enum_cls.__name__} member; got {type(value).__name__} ({value!r})."
        )
    return value


def _freeze_str_tuple(raw: Any, *, field_name: str) -> Tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, (str, bytes, bytearray, Mapping)) or not isinstance(raw, AbcIterable):
        raise TypeError(f"{field_name} must be a sequence or iterable of strings; got {type(raw).__name__}.")
    out: List[str] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, str):
            raise TypeError(f"{field_name}[{idx}] must be a str; got {type(item).__name__}.")
        if not item.strip():
            raise ValueError(f"{field_name}[{idx}] must be a non-empty string.")
        out.append(item.strip())
    return tuple(out)


@dataclass(frozen=True)
class StructuredApplicability:
    """
    Authoritative, deeply immutable multi-dimensional evidence applicability assessment.

    Validates all enum dimensions, types, and signal tuples at construction time.
    `legacy_tier` is derived conservatively as a backward-compatible summary and
    never overwrites the underlying structured dimensions.
    """

    population: ApplicabilityPopulation
    setting: ExperimentalSetting
    human_subject_status: HumanSubjectStatus
    legacy_tier: EvidenceApplicability
    evidence_scope: str
    source: str
    uncertainty_tier: str
    is_inferred: bool
    is_uncertain: bool
    matched_signals: Tuple[str, ...] = ()
    conflicting_signals: Tuple[str, ...] = ()
    missing_signals: Tuple[str, ...] = ()
    ruleset_version: str = RULESET_VERSION

    def __post_init__(self) -> None:
        pop = _require_enum_instance(ApplicabilityPopulation, self.population, field_name="population")
        setting = _require_enum_instance(ExperimentalSetting, self.setting, field_name="setting")
        status = _require_enum_instance(HumanSubjectStatus, self.human_subject_status, field_name="human_subject_status")
        legacy = _require_enum_instance(EvidenceApplicability, self.legacy_tier, field_name="legacy_tier")

        for fname, val in (
            ("evidence_scope", self.evidence_scope),
            ("source", self.source),
            ("uncertainty_tier", self.uncertainty_tier),
            ("ruleset_version", self.ruleset_version),
        ):
            if not isinstance(val, str):
                raise TypeError(f"{fname} must be a str; got {type(val).__name__}.")
            if not val.strip():
                raise ValueError(f"{fname} must be a non-empty string.")

        if type(self.is_inferred) is not bool:
            raise TypeError(f"is_inferred must be a strict bool; got {type(self.is_inferred).__name__}.")
        if type(self.is_uncertain) is not bool:
            raise TypeError(f"is_uncertain must be a strict bool; got {type(self.is_uncertain).__name__}.")

        matched = _freeze_str_tuple(self.matched_signals, field_name="matched_signals")
        conflicting = _freeze_str_tuple(self.conflicting_signals, field_name="conflicting_signals")
        missing = _freeze_str_tuple(self.missing_signals, field_name="missing_signals")

        # Validate impossible combinations and inconsistent legacy projections are not constructed without uncertainty+conflict
        incompatible = (
            pop in (ApplicabilityPopulation.ANIMAL, ApplicabilityPopulation.CELL_TISSUE, ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL, ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC)
            and status == HumanSubjectStatus.HUMAN_PARTICIPANTS
        ) or (
            setting in (ExperimentalSetting.IN_VITRO, ExperimentalSetting.EX_VIVO, ExperimentalSetting.ORGANOID, ExperimentalSetting.IN_VIVO_ANIMAL)
            and status == HumanSubjectStatus.HUMAN_PARTICIPANTS
        ) or (
            pop == ApplicabilityPopulation.HUMAN
            and (
                status == HumanSubjectStatus.NO_HUMAN_SUBJECTS
                or setting == ExperimentalSetting.IN_VIVO_ANIMAL
            )
        ) or (
            legacy == EvidenceApplicability.HUMAN
            and (
                pop in (
                    ApplicabilityPopulation.ANIMAL,
                    ApplicabilityPopulation.CELL_TISSUE,
                    ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL,
                    ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC,
                    ApplicabilityPopulation.MIXED,
                    ApplicabilityPopulation.UNKNOWN,
                )
                or setting in (
                    ExperimentalSetting.IN_VITRO,
                    ExperimentalSetting.EX_VIVO,
                    ExperimentalSetting.ORGANOID,
                    ExperimentalSetting.IN_VIVO_ANIMAL,
                    ExperimentalSetting.IN_SILICO,
                    ExperimentalSetting.MIXED,
                )
                or status in (
                    HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                    HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                    HumanSubjectStatus.MIXED,
                    HumanSubjectStatus.UNKNOWN,
                )
            )
        ) or (
            legacy in (EvidenceApplicability.PRECLINICAL, EvidenceApplicability.IN_VITRO)
            and pop == ApplicabilityPopulation.HUMAN
            and status == HumanSubjectStatus.HUMAN_PARTICIPANTS
        )
        if incompatible and (not self.is_uncertain or not conflicting):
            raise ValueError(
                f"Incompatible applicability dimensions ({pop.value} / {setting.value} / {status.value} -> {legacy.value}) "
                "cannot be constructed without is_uncertain=True and conflicting_signals."
            )

        object.__setattr__(self, "population", pop)
        object.__setattr__(self, "setting", setting)
        object.__setattr__(self, "human_subject_status", status)
        object.__setattr__(self, "legacy_tier", legacy)
        object.__setattr__(self, "matched_signals", matched)
        object.__setattr__(self, "conflicting_signals", conflicting)
        object.__setattr__(self, "missing_signals", missing)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "population": self.population.value,
            "setting": self.setting.value,
            "human_subject_status": self.human_subject_status.value,
            "legacy_tier": self.legacy_tier.value,
            "evidence_scope": self.evidence_scope,
            "source": self.source,
            "uncertainty_tier": self.uncertainty_tier,
            "is_inferred": self.is_inferred,
            "is_uncertain": self.is_uncertain,
            "matched_signals": list(self.matched_signals),
            "conflicting_signals": list(self.conflicting_signals),
            "missing_signals": list(self.missing_signals),
            "ruleset_version": self.ruleset_version,
        }


# Preserve legacy pattern tuples for compatibility imports.
ANIMAL_PATTERNS = [
    r"\banimal models?\b",
    r"\banimal studies\b",
    r"\banimal experiments?\b",
    r"\bmurine models?\b",
    r"\bmouse models?\b",
    r"\bmice\b",
    r"\brat models?\b",
    r"\bnon-human primates?\b",
    r"\bxenograft models?\b",
]

IN_VITRO_PATTERNS = [
    r"\bin[- ]vitro\b",
    r"\bcell culture\b",
    r"\bcultured cells\b",
    r"\bcell lines?\b",
    r"\blaboratory experiments?\b",
]

HUMAN_PATTERNS = [
    r"\bhuman participants?\b",
    r"\bhuman patients?\b",
    r"\bclinical trials?\b",
    r"\bcohort study\b",
    r"\bpopulation-based study\b",
    r"\bhuman studies\b",
]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Strip only explicit prior/historical background clauses, NEVER "preclinical mouse model".
_BACKGROUND_ANIMAL_RE = re.compile(
    r"\b(?:prior|previous|earlier|historical)\s+"
    r"(?:mouse|mice|murine|rat|animal|preclinical)\s+(?:stud(?:y|ies)|models?|experiments?|data|work)\b"
    r"(?:\s+(?:suggested|motivated|indicated)\b[^.;!\n]*)?",
    re.IGNORECASE,
)

# Strip prior/background clinical trial & cohort phrasing without swallowing current laboratory/trial clauses.
_BACKGROUND_TRIAL_RE = re.compile(
    r"\b(?:(?:prior|previous|earlier|historical)\s+"
    r"(?:(?:randomized|randomised)\s+(?:controlled\s+|clinical\s+)?trials?|clinical\s+trials?|observational\s+cohorts?|cohort\s+stud(?:y|ies))"
    r"(?:\s+(?:are|were)\s+discussed\b[^.;!\n]*|\s+(?:suggested|indicated|showed|demonstrated)\s+(?:vascular\s+|clinical\s+)?(?:benefit|efficacy|outcomes?|results?)\b[^.;!\n]*)?|"
    r"(?:the\s+introduction|background)\s+(?:discusses|describes|reviews|summarizes)\s+"
    r"(?:(?:prior|previous|earlier)\s+)?(?:(?:randomized|randomised)\s+(?:controlled\s+|clinical\s+)?trials?|clinical\s+trials?|observational\s+cohorts?|cohort\s+stud(?:y|ies)))",
    re.IGNORECASE,
)

_BACKGROUND_HUMAN_MENTION_RE = re.compile(
    r"\b(?:(?:the\s+introduction\s+(?:discusses|describes|reviews)\s+human\s+disease|"
    r"patients?\s+with\s+[a-z0-9\-\s]{1,35}\s+(?:have|exhibit|show)\s+(?:elevated|poor|increased|high)\s+[a-z0-9\-\s]{1,25}|"
    r"patients?\s+were\s+mentioned\s+in\s+(?:the\s+)?abstract|"
    r"(?:affect(?:s|ing)?|kill(?:s|ing)?|burden(?:s|ing)?|prevalent\s+in|common\s+in|leading\s+cause\s+of\s+death\s+in)\s+(?:millions\s+of\s+)?patients?))",
    re.IGNORECASE,
)

_NEGATED_HUMAN_COLLECTION_RE = re.compile(
    r"\bno\s+(?:human\s+(?:data|subjects?|participants?|patients?)|new\s+participant\s+recruitment)\s+(?:were\s+collected|was\s+collected)?\b",
    re.IGNORECASE,
)

_NEGATED_SYNTHETIC_DATASET_RE = re.compile(
    r"\b(?:not|no|without|neither|never|rather\s+than)\s+(?:a\s+|an\s+|using\s+|based\s+on\s+)?synthetic\s+datasets?\b",
    re.IGNORECASE,
)

_CLINICAL_NOISE_PHRASE_RE = re.compile(
    r"\bclinical\s+(?:implications?|relevance|potential|promise|significance|rationale)\b",
    re.IGNORECASE,
)

_CLINICAL_INTERVENTION_RES = [
    re.compile(r"\b((?:randomized|randomised)\s+(?:controlled\s+|clinical\s+)?trials?)\b", re.IGNORECASE),
    re.compile(r"\b(double-blind|triple-blind|placebo-controlled|open-label trial|multicenter trial)\b", re.IGNORECASE),
    re.compile(r"\b(phase\s+(?:i|ii|iii|iv|1|2|3|4)(?:/(?:ii|iii|2|3))?\s+(?:clinical\s+)?trials?)\b", re.IGNORECASE),
    re.compile(r"\bclinical trials?\b", re.IGNORECASE),
    re.compile(r"\b(?:enrolled|recruited|randomized|randomised|allocated|assigned)\s+(?:\d+\s+)?(?:adult\s+|pediatric\s+)?(?:patients|participants|human subjects|adults|children)\b", re.IGNORECASE),
    re.compile(r"\b(?:trials?\s+in\s+(?:\d+\s+)?(?:adult\s+|pediatric\s+)?(?:adults|patients|participants|human subjects))\b", re.IGNORECASE),
    re.compile(r"\b(?:patients|participants|subjects)\s+were\s+(?:enrolled|recruited|randomized|randomised|assigned|allocated|treated)\b", re.IGNORECASE),
]

_CLINICAL_OBSERVATIONAL_RES = [
    re.compile(
        r"\b((?:human\s+clinical\s+)?observational\s+cohorts?|"
        r"(?:prospective|retrospective)\s+(?:human\s+)?cohorts?(?:\s+of\s+(?:\d+\s+)?(?:adult\s+)?(?:adults|patients|participants|human\s+subjects))?|"
        r"(?:adult|human|patient)\s+cohorts?(?:\s+of\s+(?:\d+\s+)?(?:adults|patients|participants))?|"
        r"cohorts?\s+of\s+(?:\d+\s+)?(?:adult\s+)?(?:adults|patients|participants|human\s+subjects)|"
        r"(?:adult\s+)?patients\s+in\s+(?:a|an|this)\s+cohort|"
        r"cohort\s+stud(?:y|ies)|cohort\s+analysis|population-based\s+(?:cohort|stud(?:y|ies))|longitudinal\s+stud(?:y|ies))\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(case-control\s+stud(?:y|ies)|case\s+control\s+stud(?:y|ies)|cross-sectional\s+stud(?:y|ies)|human\s+participants?|human\s+subjects?|human\s+volunteers?|participant\s+follow-up)\b", re.IGNORECASE),
    re.compile(r"\b(outpatients?|inpatients?)\s+(?:with|evaluated|followed|studied)\b", re.IGNORECASE),
]

_SECONDARY_RECORD_RES = [
    re.compile(r"\b(electronic health records?|ehr\b|ehr\s+datasets?|hospital\s+records?|medical\s+records?|human\s+clinical\s+records?|patient\s+records?|claims\s+database|registry\s+database)\b", re.IGNORECASE),
    re.compile(r"\b(mimic-iii|mimic-iv|uk biobank|physionet|seer database|nhanes|(?:de-identified\s+)?patient\s+imaging\s+datasets?|human\s+genomic\s+data(?:sets?)?)\b", re.IGNORECASE),
    re.compile(r"\bretrospective\s+(?:ehr|database|registry|records?)\s+(?:cohort|analysis|stud(?:y|ies))\b", re.IGNORECASE),
]

_ML_MODEL_RES = [
    re.compile(r"\b(machine learning|deep learning|neural network|trained on|predictive model|prediction model|prediction\b|random forest|gradient boosting|transformer model|segmentation)\b", re.IGNORECASE),
]

_IN_SILICO_RES = [
    re.compile(r"\b(molecular dynamics|molecular docking|molecular simulations?|docking simulation|in[- ]silico|qsar model|monte carlo simulation|finite element|computational fluid dynamics|pk/pd simulation|agent-based model)\b", re.IGNORECASE),
    re.compile(r"\b(computational\s+(?:stud(?:y|ies)|simulations?|models?|pipelines?)|synthetic\s+datasets?)\b", re.IGNORECASE),
]

_SYNTHESIS_RES = [
    re.compile(r"\b(systematic review|meta-analys[ie]s|meta analys[ie]s|cochrane review|prisma|network meta-analysis)\b", re.IGNORECASE),
    re.compile(r"\b(narrative review|literature review|scoping review|comprehensive review)\b", re.IGNORECASE),
]

_EX_VIVO_RES = [
    re.compile(r"\bex[- ]vivo\b", re.IGNORECASE),
    re.compile(
        r"\b(?:blood|serum|plasma|pbmcs?|mononuclear cells|platelets?|neutrophils?|tissues?|biops(?:y|ies)|specimens?|samples?)\s+"
        r"(?:drawn|obtained|isolated|collected|harvested|taken|acquired)\s+from\s+"
        r"(?:(?:healthy|human)\s+)?(?:volunteers?|patients?|donors?|subjects?|adults?|biobanks?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bhuman\s+tissue\s+obtained\s+from\s+(?:a\s+)?biobanks?\b", re.IGNORECASE),
]

_ORGANOID_RES = [
    re.compile(r"\b(patient-derived organoids?|pdos?\b|human organoids?|tumor organoids?|cerebral organoids?|intestinal organoids?|organoids?)\b", re.IGNORECASE),
]

_PDX_RES = [
    re.compile(r"\b(patient-derived xenografts?|pdx\s+(?:model|mice|tumors?)|xenograft(?:ed)?\s+in\s+(?:nsg|nude|scid|immunodeficient)\s+mice|xenograft models?)\b", re.IGNORECASE),
]

_HUMAN_CELL_LINE_RES = [
    re.compile(r"\b(hela|hek293|hek-293|hepg2|jurkat|mcf-7|mcf7|a549|u87|u2os|thp-1|caco-2|caco2|sh-sy5y|k562|hl-60|lncap|pc-3|huvec)\b", re.IGNORECASE),
    re.compile(r"\b(hipsc(?:-derived)?|human ipsc(?:-derived)?|ipsc-derived|human embryonic stem cells?|hescs?)\b", re.IGNORECASE),
    re.compile(r"\b(?:human\s+)?pbmcs?\s+cultures?\b", re.IGNORECASE),
    re.compile(r"\bhuman[^.;\n]{0,40}\b(?:cell lines?|cell cultures?|cultured cells|endothelial cells?|cardiomyocytes?|hepatocytes?|fibroblasts?)\b", re.IGNORECASE),
]

_ANIMAL_CELL_LINE_RES = [
    re.compile(r"\b(raw\s*264\.?7|nih/?3t3|3t3-l1|cho cells?|bhk-21|b16-f10|4t1|pc12)\b", re.IGNORECASE),
    re.compile(r"\b(?:murine|mouse|rat|animal)\b[^.;\n]{0,40}\b(?:cell cultures?|cell lines?|cultured cells|macrophages?|cardiomyocytes?|fibroblasts?|hepatocytes?)\b", re.IGNORECASE),
]

_GENERIC_IN_VITRO_RES = [
    re.compile(r"\b(in[- ]vitro|cell cultures?|cultured cells|cell lines?|primary cells|cellular uptake|laboratory\s+(?:cell\s+|in[- ]vitro\s+)?experiments?)\b", re.IGNORECASE),
]

_CELL_FREE_RES = [
    re.compile(r"\b(cell-free|recombinant\s+(?:enzyme|kinase|protein|receptor)|purified\s+(?:recombinant\s+)?proteins?|spectrophotometric assay|ic50\s+(?:determination|inhibition)|surface plasmon resonance|biochemical assay|enzyme inhibition assay)\b", re.IGNORECASE),
]

_ANIMAL_IN_VIVO_RES = [
    re.compile(r"\b(animal models?|animal studies|animal experiments?|murine models?|mouse models?|rat models?|preclinical\s+(?:mouse|rat|murine|animal)\s+models?|non-human primates?|cynomolgus macaques?|rhesus macaques?|c57bl/6|balb/c|sprague-dawley|wistar rats?|zebrafish)\b", re.IGNORECASE),
    re.compile(r"\b(?:mouse|rat|murine|animal)\s+experiments?\b", re.IGNORECASE),
    re.compile(r"\b(?:mice|rats|macaques|rabbits|hamsters|dogs|pigs)\s+(?:were|are|received)\s+(?:treated|dosed|injected|administered|fed|exposed|sacrificed)\b", re.IGNORECASE),
    re.compile(r"\b(?:dosed|treated|injected|administered)\s+(?:to\s+|into\s+)?(?:mice|rats|macaques)\b", re.IGNORECASE),
    re.compile(r"\b(?:in[- ]vivo\s+(?:mouse|rat|murine|animal)|murine\s+(?:in[- ]vivo|colitis|model)|mouse\s+model\s+of)\b", re.IGNORECASE),
    re.compile(r"\b(mice|rats|macaques)\b", re.IGNORECASE),
]

_HUMAN_MENTION_RES = [
    re.compile(r"\b(human|patients?|volunteers?|donors?|adults)\b", re.IGNORECASE),
]

_ANIMAL_MENTION_RES = [
    re.compile(r"\b(murine|mouse|mice|rat|rats|animal|porcine|canine|macaque|primate|xenograft|zebrafish)\b", re.IGNORECASE),
]


def _normalize_str_list(raw: Any, *, field_name: str = "field") -> Tuple[List[str], List[str]]:
    """
    Safely normalize string or sequence of strings without calling str() or repr()
    on arbitrary unsupported objects (which could leak runtime memory addresses).
    Returns (values, invalid_diagnostics).
    """
    if raw is None:
        return [], []
    if isinstance(raw, str):
        return [part.strip() for part in re.split(r"[;,|]", raw) if part.strip()], []
    if isinstance(raw, AbcIterable) and not isinstance(raw, (bytes, bytearray, Mapping)):
        vals: List[str] = []
        invalid: List[str] = []
        for idx, item in enumerate(raw):
            if item is None:
                continue
            if isinstance(item, str):
                if item.strip():
                    vals.append(item.strip())
            else:
                invalid.append(f"invalid_non_string_{field_name}[{idx}]:{type(item).__name__}")
        return vals, invalid
    return [], [f"invalid_{field_name}_type:{type(raw).__name__}"]


def _parse_enum(enum_cls: Any, raw: Any) -> Any:
    if isinstance(raw, enum_cls):
        return raw
    if isinstance(raw, str) and raw.strip():
        norm = raw.strip().upper()
        for member in enum_cls:
            if member.value == norm or member.name == norm:
                return member
    return None


def _clean_text_for_context(title: str, text: str) -> Tuple[str, str, List[str]]:
    """
    Remove known background phrasing and misleading noise without deleting real
    animal-model signals inside preclinical studies or synthesis reviews.
    """
    notes: List[str] = []
    cleaned_title = _CLINICAL_NOISE_PHRASE_RE.sub(" ", title or "")
    if cleaned_title != (title or ""):
        notes.append("background_title_clinical_phrase_ignored")

    raw_text = text or ""
    cleaned_text = _CLINICAL_NOISE_PHRASE_RE.sub(" ", raw_text)
    if cleaned_text != raw_text:
        notes.append("background_text_clinical_phrase_ignored")

    kept_sentences: List[str] = []
    for sent in _SENTENCE_SPLIT_RE.split(cleaned_text):
        s = sent.strip()
        if not s:
            continue
        if _BACKGROUND_ANIMAL_RE.search(s):
            notes.append("background_prior_animal_mention_ignored")
            s = _BACKGROUND_ANIMAL_RE.sub(" ", s)
        if _BACKGROUND_TRIAL_RE.search(s):
            notes.append("background_prior_clinical_trial_mention_ignored")
            s = _BACKGROUND_TRIAL_RE.sub(" ", s)
        if _BACKGROUND_HUMAN_MENTION_RE.search(s):
            notes.append("background_patient_burden_mention_ignored")
            s = _BACKGROUND_HUMAN_MENTION_RE.sub(" ", s)
        if s.strip():
            kept_sentences.append(s)

    return cleaned_title.strip(), " ".join(kept_sentences).strip(), notes


def _derive_scope(
    population: ApplicabilityPopulation,
    setting: ExperimentalSetting,
    status: HumanSubjectStatus,
    conflicting: Sequence[str],
) -> str:
    if conflicting and (
        population == ApplicabilityPopulation.UNKNOWN or status == HumanSubjectStatus.UNKNOWN
    ):
        return "conflicting_applicability_signals"
    if status == HumanSubjectStatus.HUMAN_PARTICIPANTS and setting == ExperimentalSetting.CLINICAL_INTERVENTIONAL:
        return "clinical_interventional_human_participants"
    if status == HumanSubjectStatus.HUMAN_PARTICIPANTS and setting == ExperimentalSetting.SYNTHESIS:
        return "clinical_evidence_synthesis"
    if status == HumanSubjectStatus.HUMAN_PARTICIPANTS and setting == ExperimentalSetting.CLINICAL_OBSERVATIONAL:
        return "clinical_observational_human_participants"
    if status == HumanSubjectStatus.HUMAN_SECONDARY_DATA and setting == ExperimentalSetting.IN_SILICO:
        return "computational_secondary_human_data"
    if status == HumanSubjectStatus.HUMAN_SECONDARY_DATA:
        return "observational_secondary_human_records"
    if status == HumanSubjectStatus.HUMAN_DERIVED_MATERIAL and setting == ExperimentalSetting.ORGANOID:
        return "human_derived_organoid_model"
    if status == HumanSubjectStatus.HUMAN_DERIVED_MATERIAL and setting == ExperimentalSetting.EX_VIVO:
        return "human_derived_ex_vivo_assay"
    if status == HumanSubjectStatus.HUMAN_DERIVED_MATERIAL and setting == ExperimentalSetting.IN_VIVO_ANIMAL:
        return "animal_host_human_xenograft_model"
    if status == HumanSubjectStatus.HUMAN_DERIVED_MATERIAL:
        return "human_derived_in_vitro_material"
    if population == ApplicabilityPopulation.MIXED or status == HumanSubjectStatus.MIXED:
        return "mixed_human_and_non_human_evidence"
    if population == ApplicabilityPopulation.ANIMAL:
        return "non_human_animal_preclinical"
    if setting == ExperimentalSetting.IN_SILICO or population == ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC:
        return "computational_in_silico_model"
    if population == ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL:
        return "cell_free_biochemical_assay"
    if population == ApplicabilityPopulation.CELL_TISSUE:
        return "non_human_or_unspecified_cell_assay"
    return "unspecified_applicability"


def _derive_legacy_tier(
    population: ApplicabilityPopulation,
    setting: ExperimentalSetting,
    status: HumanSubjectStatus,
    conflicting: Sequence[str],
) -> EvidenceApplicability:
    """Conservatively project structured dimensions onto the legacy 5-value enum."""
    has_conflict = bool(conflicting)
    if (
        population == ApplicabilityPopulation.MIXED
        or setting == ExperimentalSetting.MIXED
        or status == HumanSubjectStatus.MIXED
    ):
        return EvidenceApplicability.MIXED
    if has_conflict and (
        population == ApplicabilityPopulation.UNKNOWN
        or status == HumanSubjectStatus.UNKNOWN
    ):
        return EvidenceApplicability.UNKNOWN
    if population in (ApplicabilityPopulation.ANIMAL, ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC):
        return EvidenceApplicability.PRECLINICAL
    if setting in (ExperimentalSetting.IN_VITRO, ExperimentalSetting.EX_VIVO, ExperimentalSetting.ORGANOID):
        return EvidenceApplicability.IN_VITRO
    if population in (ApplicabilityPopulation.CELL_TISSUE, ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL):
        return EvidenceApplicability.IN_VITRO
    if setting in (ExperimentalSetting.IN_VIVO_ANIMAL, ExperimentalSetting.IN_SILICO):
        return EvidenceApplicability.PRECLINICAL
    if population == ApplicabilityPopulation.HUMAN and status in (
        HumanSubjectStatus.HUMAN_PARTICIPANTS,
        HumanSubjectStatus.HUMAN_SECONDARY_DATA,
    ):
        if not has_conflict:
            return EvidenceApplicability.HUMAN
        return EvidenceApplicability.UNKNOWN
    return EvidenceApplicability.UNKNOWN


def _infer_from_text(title: str, text: str) -> Tuple[
    ApplicabilityPopulation,
    ExperimentalSetting,
    HumanSubjectStatus,
    List[str],
    List[str],
]:
    clean_title, clean_text, bg_notes = _clean_text_for_context(title, text)
    combined = f"{clean_title}\n{clean_text}".strip()
    signals: List[str] = list(bg_notes)

    if not combined:
        return (
            ApplicabilityPopulation.UNKNOWN,
            ExperimentalSetting.UNKNOWN,
            HumanSubjectStatus.UNKNOWN,
            signals,
            [],
        )

    negated_human = bool(_NEGATED_HUMAN_COLLECTION_RE.search(combined))
    combined_for_human = _NEGATED_HUMAN_COLLECTION_RE.sub(" ", combined) if negated_human else combined
    if negated_human:
        signals.append("text:negated_human_collection")

    negated_synth_ds = bool(_NEGATED_SYNTHETIC_DATASET_RE.search(combined))
    combined_for_silico = _NEGATED_SYNTHETIC_DATASET_RE.sub(" ", combined) if negated_synth_ds else combined
    if negated_synth_ds:
        signals.append("text:negated_synthetic_dataset")

    is_synthesis = any(r.search(combined) for r in _SYNTHESIS_RES)
    is_interventional = any(r.search(combined_for_human) for r in _CLINICAL_INTERVENTION_RES)
    is_observational = any(r.search(combined_for_human) for r in _CLINICAL_OBSERVATIONAL_RES)
    has_secondary_records = any(r.search(combined) for r in _SECONDARY_RECORD_RES)
    has_ml_model = any(r.search(combined) for r in _ML_MODEL_RES)
    is_in_silico = any(r.search(combined_for_silico) for r in _IN_SILICO_RES)
    is_ex_vivo = any(r.search(combined) for r in _EX_VIVO_RES)
    is_organoid = any(r.search(combined) for r in _ORGANOID_RES)
    is_pdx = any(r.search(combined) for r in _PDX_RES)
    is_human_cell = any(r.search(combined) for r in _HUMAN_CELL_LINE_RES)
    is_animal_cell = any(r.search(combined) for r in _ANIMAL_CELL_LINE_RES)
    is_generic_invitro = any(r.search(combined) for r in _GENERIC_IN_VITRO_RES)
    is_cell_free = any(r.search(combined) for r in _CELL_FREE_RES)
    is_animal_vivo = any(r.search(combined) for r in _ANIMAL_IN_VIVO_RES)
    mentions_human = (not negated_human) and any(r.search(combined_for_human) for r in _HUMAN_MENTION_RES)
    mentions_animal = any(r.search(combined) for r in _ANIMAL_MENTION_RES)

    if is_synthesis:
        signals.append("text:synthesis")
    if is_interventional:
        signals.append("text:clinical_interventional")
    if is_observational:
        signals.append("text:clinical_observational")
    if has_secondary_records:
        signals.append("text:secondary_human_records")
    if has_ml_model:
        signals.append("text:ml_modeling")
    if is_in_silico:
        signals.append("text:in_silico_simulation")
    if is_ex_vivo:
        signals.append("text:ex_vivo")
    if is_organoid:
        signals.append("text:organoid")
    if is_pdx:
        signals.append("text:xenograft")
    if is_human_cell:
        signals.append("text:human_cell_line")
    if is_animal_cell:
        signals.append("text:animal_cell_culture")
    if is_generic_invitro:
        signals.append("text:in_vitro")
    if is_cell_free:
        signals.append("text:cell_free_assay")
    if is_animal_vivo:
        signals.append("text:animal_in_vivo")

    # PDX models in mice
    if is_pdx and not (is_interventional or is_observational):
        human_pdx = bool(re.search(r"\b(patient-derived|pdx|human)\b", combined, re.IGNORECASE))
        if human_pdx:
            return (
                ApplicabilityPopulation.MIXED,
                ExperimentalSetting.IN_VIVO_ANIMAL,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                signals,
                [],
            )
        return (
            ApplicabilityPopulation.ANIMAL,
            ExperimentalSetting.IN_VIVO_ANIMAL,
            HumanSubjectStatus.NO_HUMAN_SUBJECTS,
            signals,
            [],
        )

    # Secondary record analyses (EHR/biobank datasets) are NOT clinical interventional enrollment
    has_clinical_humans = (
        is_interventional
        or (is_observational and not (is_ex_vivo or is_organoid or is_human_cell or has_secondary_records))
    )

    # Pure synthesis reviews before translational mixed rule so reviews stay SYNTHESIS / MIXED
    if is_synthesis:
        if (is_animal_vivo or is_animal_cell or mentions_animal) and not (has_clinical_humans or mentions_human):
            return (
                ApplicabilityPopulation.ANIMAL,
                ExperimentalSetting.SYNTHESIS,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                signals,
                [],
            )
        if has_clinical_humans and not (is_animal_vivo or is_generic_invitro or is_human_cell or is_animal_cell):
            return (
                ApplicabilityPopulation.HUMAN,
                ExperimentalSetting.SYNTHESIS,
                HumanSubjectStatus.HUMAN_PARTICIPANTS,
                signals,
                [],
            )
        if (is_generic_invitro or is_animal_vivo or is_human_cell or is_animal_cell or mentions_animal) and (
            mentions_human or has_clinical_humans
        ):
            if (is_human_cell or is_generic_invitro) and not has_clinical_humans and not is_animal_vivo and not is_animal_cell and not mentions_animal:
                return (
                    ApplicabilityPopulation.CELL_TISSUE,
                    ExperimentalSetting.SYNTHESIS,
                    HumanSubjectStatus.HUMAN_DERIVED_MATERIAL if (is_human_cell or mentions_human) else HumanSubjectStatus.UNKNOWN,
                    signals,
                    [],
                )
            return (
                ApplicabilityPopulation.MIXED,
                ExperimentalSetting.MIXED,
                HumanSubjectStatus.MIXED,
                signals,
                [],
            )
        if mentions_human:
            return (
                ApplicabilityPopulation.HUMAN,
                ExperimentalSetting.SYNTHESIS,
                HumanSubjectStatus.HUMAN_PARTICIPANTS,
                signals,
                [],
            )
        return (
            ApplicabilityPopulation.UNKNOWN,
            ExperimentalSetting.SYNTHESIS,
            HumanSubjectStatus.UNKNOWN,
            signals,
            [],
        )

    # Genuine mixed translational studies: clinical enrollment/cohort + animal/bench experiment
    if has_clinical_humans and (is_animal_vivo or is_animal_cell or is_human_cell or is_generic_invitro or is_ex_vivo or is_organoid):
        return (
            ApplicabilityPopulation.MIXED,
            ExperimentalSetting.MIXED,
            HumanSubjectStatus.MIXED,
            signals,
            [],
        )

    # Biobank tissue without intervention is EX_VIVO HUMAN_DERIVED_MATERIAL
    if is_ex_vivo and not is_interventional:
        if mentions_human or re.search(r"\b(volunteers?|patients?|donors?|pbmcs?|biobanks?|human)\b", combined, re.IGNORECASE):
            return (
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.EX_VIVO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                signals,
                [],
            )
        if mentions_animal:
            return (
                ApplicabilityPopulation.ANIMAL,
                ExperimentalSetting.EX_VIVO,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                signals,
                [],
            )
        return (
            ApplicabilityPopulation.CELL_TISSUE,
            ExperimentalSetting.EX_VIVO,
            HumanSubjectStatus.UNKNOWN,
            signals,
            [],
        )

    # Secondary-record ML/computational models (before generic EHR cohort and in-silico)
    if has_secondary_records and (has_ml_model or is_in_silico) and not is_interventional:
        return (
            ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC,
            ExperimentalSetting.IN_SILICO,
            HumanSubjectStatus.HUMAN_SECONDARY_DATA,
            signals,
            [],
        )

    # Pure computational simulation / docking
    if is_in_silico and not has_clinical_humans and not is_animal_vivo and not is_generic_invitro:
        status = HumanSubjectStatus.HUMAN_SECONDARY_DATA if has_secondary_records else HumanSubjectStatus.NO_HUMAN_SUBJECTS
        return (
            ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC,
            ExperimentalSetting.IN_SILICO,
            status,
            signals,
            [],
        )

    # Organoids
    if is_organoid and not is_interventional:
        if re.search(r"\b(patient-derived|pdos?|human)\b", combined, re.IGNORECASE):
            return (
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.ORGANOID,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                signals,
                [],
            )
        if mentions_animal:
            return (
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.ORGANOID,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                signals,
                [],
            )
        return (
            ApplicabilityPopulation.CELL_TISSUE,
            ExperimentalSetting.ORGANOID,
            HumanSubjectStatus.UNKNOWN,
            signals,
            [],
        )

    # Animal in-vivo combined with human cell-line/in-vitro assays (preserve mixed translational without HUMAN_PARTICIPANTS)
    if (is_human_cell or is_generic_invitro) and is_animal_vivo and not has_clinical_humans:
        status = HumanSubjectStatus.HUMAN_DERIVED_MATERIAL if (is_human_cell or mentions_human) else HumanSubjectStatus.NO_HUMAN_SUBJECTS
        return (
            ApplicabilityPopulation.MIXED,
            ExperimentalSetting.MIXED,
            status,
            signals,
            [],
        )

    # Human-derived cell lines / hiPSCs / PBMC cultures
    if is_human_cell and not has_clinical_humans:
        return (
            ApplicabilityPopulation.CELL_TISSUE,
            ExperimentalSetting.IN_VITRO,
            HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
            signals,
            [],
        )

    # Animal-derived cell culture
    if is_animal_cell and not has_clinical_humans:
        return (
            ApplicabilityPopulation.CELL_TISSUE,
            ExperimentalSetting.IN_VITRO,
            HumanSubjectStatus.NO_HUMAN_SUBJECTS,
            signals,
            [],
        )

    # Cell-free biochemical assay
    if is_cell_free and not is_animal_vivo and not is_generic_invitro and not has_clinical_humans:
        return (
            ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL,
            ExperimentalSetting.IN_VITRO,
            HumanSubjectStatus.NO_HUMAN_SUBJECTS,
            signals,
            [],
        )

    # Animal in-vivo
    if is_animal_vivo and not has_clinical_humans:
        return (
            ApplicabilityPopulation.ANIMAL,
            ExperimentalSetting.IN_VIVO_ANIMAL,
            HumanSubjectStatus.NO_HUMAN_SUBJECTS,
            signals,
            [],
        )

    # Generic in-vitro culture
    if is_generic_invitro and not has_clinical_humans:
        status = HumanSubjectStatus.NO_HUMAN_SUBJECTS if mentions_animal else (
            HumanSubjectStatus.HUMAN_DERIVED_MATERIAL if mentions_human else HumanSubjectStatus.UNKNOWN
        )
        return (
            ApplicabilityPopulation.CELL_TISSUE,
            ExperimentalSetting.IN_VITRO,
            status,
            signals,
            [],
        )

    # Secondary-record observational studies (e.g. EHR / hospital records retrospective cohort)
    if has_secondary_records and not is_interventional:
        return (
            ApplicabilityPopulation.HUMAN,
            ExperimentalSetting.CLINICAL_OBSERVATIONAL,
            HumanSubjectStatus.HUMAN_SECONDARY_DATA,
            signals,
            [],
        )

    # Clinical interventional trial
    if is_interventional:
        return (
            ApplicabilityPopulation.HUMAN,
            ExperimentalSetting.CLINICAL_INTERVENTIONAL,
            HumanSubjectStatus.HUMAN_PARTICIPANTS,
            signals,
            [],
        )

    # Clinical observational study (with direct participant follow-up)
    if is_observational:
        return (
            ApplicabilityPopulation.HUMAN,
            ExperimentalSetting.CLINICAL_OBSERVATIONAL,
            HumanSubjectStatus.HUMAN_PARTICIPANTS,
            signals,
            [],
        )

    return (
        ApplicabilityPopulation.UNKNOWN,
        ExperimentalSetting.UNKNOWN,
        HumanSubjectStatus.UNKNOWN,
        signals,
        [],
    )


def _extract_metadata_hints(meta: Mapping[str, Any], *, origin: str) -> Dict[str, Any]:
    """
    Extract field-level normalized applicability dimensions and direction classification
    from a cache or supplied metadata mapping without mutating it.
    """
    invalid: List[str] = []

    raw_pop = meta.get("population")
    exp_pop = _parse_enum(ApplicabilityPopulation, raw_pop)
    if raw_pop is not None and (not isinstance(raw_pop, str) or raw_pop.strip()) and exp_pop is None:
        invalid.append(f"{origin}:invalid_population={raw_pop!r}")

    raw_set = meta.get("setting")
    exp_set = _parse_enum(ExperimentalSetting, raw_set)
    if raw_set is not None and (not isinstance(raw_set, str) or raw_set.strip()) and exp_set is None:
        invalid.append(f"{origin}:invalid_setting={raw_set!r}")

    raw_status = meta.get("human_subject_status")
    exp_status = _parse_enum(HumanSubjectStatus, raw_status)
    if raw_status is not None and (not isinstance(raw_status, str) or raw_status.strip()) and exp_status is None:
        invalid.append(f"{origin}:invalid_human_subject_status={raw_status!r}")

    raw_legacy = meta.get("evidence_applicability") if "evidence_applicability" in meta else meta.get("applicability")
    exp_legacy = _parse_enum(EvidenceApplicability, raw_legacy)
    if raw_legacy is not None and (not isinstance(raw_legacy, str) or raw_legacy.strip()) and exp_legacy is None:
        invalid.append(f"{origin}:invalid_legacy_applicability={raw_legacy!r}")

    organism_vals, org_err = _normalize_str_list(meta.get("organism") or meta.get("species"), field_name=f"{origin}.organism")
    mesh_vals, mesh_err = _normalize_str_list(meta.get("mesh_terms"), field_name=f"{origin}.mesh_terms")
    invalid.extend(org_err)
    invalid.extend(mesh_err)

    raw_study = meta.get("publication_type") or meta.get("study_type") or meta.get("study_design")
    study_raw = raw_study.strip() if isinstance(raw_study, str) else ""

    org_text = " ".join(organism_vals).lower()
    mesh_text = " | ".join(mesh_vals).lower()
    study_lower = study_raw.lower()

    signals: List[str] = []
    if exp_pop is not None:
        signals.append(f"{origin}:population={exp_pop.value}")
    if exp_set is not None:
        signals.append(f"{origin}:setting={exp_set.value}")
    if exp_status is not None:
        signals.append(f"{origin}:human_subject_status={exp_status.value}")
    if exp_legacy is not None:
        signals.append(f"{origin}:legacy_tier={exp_legacy.value}")
    if organism_vals:
        signals.append(f"{origin}:organism={','.join(organism_vals)}")
    if mesh_vals:
        signals.append(f"{origin}:mesh_terms={','.join(mesh_vals[:6])}")
    if study_raw:
        signals.append(f"{origin}:study_type={study_raw}")

    org_animal = bool(re.search(r"\b(mus musculus|rattus|mouse|mice|rat|animal|macaca|canis|sus scrofa|danio)\b", org_text))
    org_human = bool(re.search(r"\b(homo sapiens|human)\b", org_text))

    mesh_animal = bool(re.search(r"\b(animals|mice|rats|macaca|xenograft)\b", mesh_text))
    mesh_humans = bool(re.search(r"\bhumans?\b", mesh_text))
    mesh_cell_culture = bool(re.search(r"\b(cells?,?\s*cultured|cell line|hela cells?|hek293|organoids?)\b", mesh_text))
    mesh_rct_or_clinical = bool(re.search(r"\b(randomized controlled trial|clinical trial|cohort studies|case-control studies|cross-sectional studies|prospective studies|retrospective studies)\b", mesh_text))

    study_is_clinical_int = bool(re.search(r"\b(rct|randomized controlled trial|clinical trial)\b", study_lower))
    study_is_clinical_obs = bool(re.search(r"\b(cohort|case-control|cross-sectional|observational)\b", study_lower))
    study_is_preclinical = bool(re.search(r"\b(preclinical|in vivo / animal study|animal)\b", study_lower))
    study_is_in_vitro = bool(re.search(r"\b(in vitro|cell culture|cell line)\b", study_lower))
    study_is_organoid = "organoid" in study_lower
    study_is_silico = bool(re.search(r"\b(computational|in silico)\b", study_lower))

    # Derive inferred source dimensions & internal conflicts
    internal_conflicts: List[str] = []
    if exp_legacy == EvidenceApplicability.HUMAN and (org_animal or mesh_animal or study_is_preclinical or study_is_in_vitro or mesh_cell_culture):
        internal_conflicts.append(f"{origin}:HUMAN_label_conflicts_with_non_human_metadata")
    if exp_pop == ApplicabilityPopulation.HUMAN and (org_animal or mesh_animal):
        internal_conflicts.append(f"{origin}:HUMAN_population_conflicts_with_animal_metadata")

    pop = exp_pop
    if pop is None:
        if org_animal and org_human:
            pop = ApplicabilityPopulation.MIXED
        elif org_animal or (mesh_animal and not mesh_humans):
            pop = ApplicabilityPopulation.ANIMAL
        elif mesh_cell_culture or study_is_in_vitro or study_is_organoid:
            pop = ApplicabilityPopulation.CELL_TISSUE
        elif study_is_silico:
            pop = ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC
        elif study_is_preclinical:
            pop = ApplicabilityPopulation.ANIMAL
        elif exp_legacy == EvidenceApplicability.HUMAN:
            pop = ApplicabilityPopulation.HUMAN
        elif exp_legacy == EvidenceApplicability.PRECLINICAL:
            pop = ApplicabilityPopulation.ANIMAL
        elif exp_legacy == EvidenceApplicability.IN_VITRO:
            pop = ApplicabilityPopulation.CELL_TISSUE
        elif exp_legacy == EvidenceApplicability.MIXED:
            pop = ApplicabilityPopulation.MIXED
        elif org_human or mesh_humans or mesh_rct_or_clinical or study_is_clinical_int or study_is_clinical_obs:
            # Note: organism='Homo sapiens' alone is broad (can also be human cell line) unless clinical context present
            pop = ApplicabilityPopulation.HUMAN

    setting = exp_set
    if setting is None:
        if study_is_organoid:
            setting = ExperimentalSetting.ORGANOID
        elif study_is_in_vitro or mesh_cell_culture:
            setting = ExperimentalSetting.IN_VITRO
        elif study_is_silico:
            setting = ExperimentalSetting.IN_SILICO
        elif org_animal or (mesh_animal and not mesh_humans) or study_is_preclinical:
            setting = ExperimentalSetting.IN_VIVO_ANIMAL
        elif study_is_clinical_int or "randomized controlled trial" in mesh_text:
            setting = ExperimentalSetting.CLINICAL_INTERVENTIONAL
        elif study_is_clinical_obs or mesh_rct_or_clinical:
            setting = ExperimentalSetting.CLINICAL_OBSERVATIONAL
        elif exp_legacy == EvidenceApplicability.IN_VITRO:
            setting = ExperimentalSetting.IN_VITRO
        elif exp_legacy == EvidenceApplicability.PRECLINICAL:
            setting = ExperimentalSetting.IN_VIVO_ANIMAL

    status = exp_status
    if status is None:
        if pop == ApplicabilityPopulation.ANIMAL:
            status = HumanSubjectStatus.NO_HUMAN_SUBJECTS
        elif pop == ApplicabilityPopulation.CELL_TISSUE and (org_human or mesh_humans):
            status = HumanSubjectStatus.HUMAN_DERIVED_MATERIAL
        elif pop == ApplicabilityPopulation.HUMAN and (
            mesh_rct_or_clinical or study_is_clinical_int or study_is_clinical_obs
        ):
            status = HumanSubjectStatus.HUMAN_PARTICIPANTS

    has_strong_human_clinical = bool(
        exp_legacy == EvidenceApplicability.HUMAN
        or exp_pop == ApplicabilityPopulation.HUMAN
        or status == HumanSubjectStatus.HUMAN_PARTICIPANTS
        or mesh_rct_or_clinical
        or study_is_clinical_int
        or study_is_clinical_obs
    )
    is_broad_organism_only = (
        org_human
        and not has_strong_human_clinical
        and not mesh_cell_culture
        and not org_animal
    )

    has_strong_animal_clinical_or_vivo = bool(
        exp_legacy == EvidenceApplicability.PRECLINICAL
        or exp_pop == ApplicabilityPopulation.ANIMAL
        or exp_set == ExperimentalSetting.IN_VIVO_ANIMAL
        or mesh_animal
        or study_is_preclinical
    )
    is_broad_animal_organism_only = (
        org_animal
        and not has_strong_animal_clinical_or_vivo
        and not org_human
    )

    has_any = any([
        pop is not None,
        setting is not None,
        status is not None,
        exp_legacy is not None,
    ])
    return {
        "origin": origin,
        "pop": pop,
        "setting": setting,
        "status": status,
        "exp_legacy": exp_legacy,
        "org_animal": org_animal,
        "org_human": org_human,
        "mesh_animal": mesh_animal,
        "mesh_humans": mesh_humans,
        "mesh_cell_culture": mesh_cell_culture,
        "mesh_rct_or_clinical": mesh_rct_or_clinical,
        "study_is_clinical_int": study_is_clinical_int,
        "study_is_clinical_obs": study_is_clinical_obs,
        "is_broad_organism_only": is_broad_organism_only,
        "is_broad_animal_organism_only": is_broad_animal_organism_only,
        "has_strong_human_clinical": has_strong_human_clinical,
        "has_any": has_any,
        "signals": signals,
        "invalid": invalid,
        "internal_conflicts": internal_conflicts,
        "organism_raw": ",".join(organism_vals),
    }


def _semantic_direction(
    pop: Optional[ApplicabilityPopulation],
    setting: Optional[ExperimentalSetting],
    status: Optional[HumanSubjectStatus],
    *,
    broad_only: bool = False,
) -> str:
    if broad_only:
        return "UNKNOWN"
    if pop is None and setting is None and status is None:
        return "UNKNOWN"
    if pop == ApplicabilityPopulation.MIXED or setting == ExperimentalSetting.MIXED or status == HumanSubjectStatus.MIXED:
        return "MIXED"
    if pop == ApplicabilityPopulation.ANIMAL or setting == ExperimentalSetting.IN_VIVO_ANIMAL:
        return "ANIMAL_PRECLINICAL"
    if pop in (ApplicabilityPopulation.CELL_TISSUE, ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL) or setting in (
        ExperimentalSetting.IN_VITRO, ExperimentalSetting.EX_VIVO, ExperimentalSetting.ORGANOID
    ):
        return "BENCH_CELL_TISSUE"
    if pop == ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC or setting == ExperimentalSetting.IN_SILICO:
        return "COMPUTATIONAL"
    if pop == ApplicabilityPopulation.HUMAN or status in (
        HumanSubjectStatus.HUMAN_PARTICIPANTS, HumanSubjectStatus.HUMAN_SECONDARY_DATA
    ):
        return "CLINICAL_HUMAN"
    return "UNKNOWN"


def assess_evidence_applicability(
    title: str,
    text: str,
    metadata: Optional[Mapping[str, Any]] = None,
    cache_entry: Optional[Mapping[str, Any]] = None,
) -> StructuredApplicability:
    """
    Context-aware, field-level applicability classifier with explicit multi-source
    precedence and conflict preservation.

    Precedence per dimension: `cache_entry` -> `metadata` -> contextual text fallback.
    Partial cache or metadata records fill missing dimensions from lower-priority
    sources without erasing valid structured fields. Strong disagreements across
    cache, metadata, and text always populate `conflicting_signals` and set
    `is_uncertain=True` rather than silently overwriting contradictions.
    """
    t_pop, t_set, t_status, t_signals, t_missing = _infer_from_text(title or "", text or "")
    t_dir = _semantic_direction(t_pop, t_set, t_status)

    c_hints = _extract_metadata_hints(cache_entry, origin="cache") if cache_entry else None
    m_hints = _extract_metadata_hints(metadata, origin="supplied_metadata") if metadata else None

    all_signals: List[str] = []
    conflicts: List[str] = []
    missing: List[str] = list(t_missing)

    for h in (c_hints, m_hints):
        if h is not None:
            all_signals.extend(h["signals"])
            conflicts.extend(h["internal_conflicts"])
            missing.extend(h["invalid"])
    all_signals.extend(t_signals)

    c_dir = (
        _semantic_direction(
            c_hints["pop"],
            c_hints["setting"],
            c_hints["status"],
            broad_only=c_hints["is_broad_organism_only"],
        )
        if c_hints and c_hints["has_any"]
        else "UNKNOWN"
    )
    m_dir = (
        _semantic_direction(
            m_hints["pop"],
            m_hints["setting"],
            m_hints["status"],
            broad_only=m_hints["is_broad_organism_only"],
        )
        if m_hints and m_hints["has_any"]
        else "UNKNOWN"
    )

    def _is_ex_vivo_animal_compatible(hints: Optional[Dict[str, Any]], other_dir: str) -> bool:
        return bool(
            hints
            and other_dir == "ANIMAL_PRECLINICAL"
            and hints["pop"] is None
            and hints["setting"] == ExperimentalSetting.EX_VIVO
            and hints["status"] in (None, HumanSubjectStatus.NO_HUMAN_SUBJECTS)
        )

    # Pairwise cross-source conflict detection
    if c_dir != "UNKNOWN" and m_dir != "UNKNOWN" and c_dir != m_dir and not (
        _is_ex_vivo_animal_compatible(m_hints, c_dir) or _is_ex_vivo_animal_compatible(c_hints, m_dir)
    ):
        conflicts.append(f"cache({c_dir})_conflicts_with_supplied_metadata({m_dir})")
    if c_dir != "UNKNOWN" and t_dir != "UNKNOWN" and c_dir != t_dir and not (
        # Systematic review / meta-analysis synthesis is compatible with clinical human evidence
        (c_dir == "CLINICAL_HUMAN" and t_set == ExperimentalSetting.SYNTHESIS and t_pop == ApplicabilityPopulation.HUMAN)
        or (c_hints and c_hints["is_broad_animal_organism_only"] and t_dir == "BENCH_CELL_TISSUE" and t_status == HumanSubjectStatus.NO_HUMAN_SUBJECTS)
        or _is_ex_vivo_animal_compatible(c_hints, t_dir)
    ):
        conflicts.append(f"cache({c_dir})_conflicts_with_text({t_dir})")
    if m_dir != "UNKNOWN" and t_dir != "UNKNOWN" and m_dir != t_dir and not (
        (m_dir == "CLINICAL_HUMAN" and t_set == ExperimentalSetting.SYNTHESIS and t_pop == ApplicabilityPopulation.HUMAN)
        or (m_hints and m_hints["is_broad_animal_organism_only"] and t_dir == "BENCH_CELL_TISSUE" and t_status == HumanSubjectStatus.NO_HUMAN_SUBJECTS)
        or _is_ex_vivo_animal_compatible(m_hints, t_dir)
    ):
        conflicts.append(f"supplied_metadata({m_dir})_conflicts_with_text({t_dir})")

    # Dimension-level merging: cache -> supplied_metadata -> text
    pop_source: Optional[str] = None
    used_sources: List[str] = []

    def _pick_dim(
        field_key: str,
        text_val: Any,
        *,
        allow_broad_human_org: bool = True,
        allow_broad_animal_set_or_pop: bool = True,
    ) -> Tuple[Any, Optional[str]]:
        if c_hints and c_hints[field_key] is not None:
            if not (field_key == "pop" and not allow_broad_human_org and c_hints["is_broad_organism_only"]):
                if not (field_key in ("pop", "setting") and not allow_broad_animal_set_or_pop and c_hints["is_broad_animal_organism_only"]):
                    return c_hints[field_key], "cache"
        if m_hints and m_hints[field_key] is not None:
            if not (field_key == "pop" and not allow_broad_human_org and m_hints["is_broad_organism_only"]):
                if not (field_key in ("pop", "setting") and not allow_broad_animal_set_or_pop and m_hints["is_broad_animal_organism_only"]):
                    return m_hints[field_key], "supplied_metadata"
        return text_val, ("rule_based_fallback" if text_val not in (ApplicabilityPopulation.UNKNOWN, ExperimentalSetting.UNKNOWN, HumanSubjectStatus.UNKNOWN) else None)

    allow_broad = t_pop not in (
        ApplicabilityPopulation.CELL_TISSUE,
        ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL,
        ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC,
    )
    allow_broad_animal_pop = t_pop not in (
        ApplicabilityPopulation.CELL_TISSUE,
        ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL,
    )
    allow_broad_animal_set = t_set not in (
        ExperimentalSetting.EX_VIVO,
        ExperimentalSetting.IN_VITRO,
        ExperimentalSetting.ORGANOID,
    )
    final_pop, src_p = _pick_dim(
        "pop",
        t_pop,
        allow_broad_human_org=allow_broad,
        allow_broad_animal_set_or_pop=allow_broad_animal_pop,
    )
    final_set, src_s = _pick_dim(
        "setting",
        t_set,
        allow_broad_animal_set_or_pop=allow_broad_animal_set,
    )
    # Never let text's HUMAN_PARTICIPANTS leak onto non-human or bench population/setting
    compatible_t_status = t_status
    if (
        final_pop in (ApplicabilityPopulation.ANIMAL, ApplicabilityPopulation.CELL_TISSUE, ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL, ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC)
        or final_set in (ExperimentalSetting.IN_VITRO, ExperimentalSetting.EX_VIVO, ExperimentalSetting.ORGANOID, ExperimentalSetting.IN_VIVO_ANIMAL)
    ) and t_status == HumanSubjectStatus.HUMAN_PARTICIPANTS:
        compatible_t_status = HumanSubjectStatus.UNKNOWN
        if not conflicts:
            conflicts.append("text_HUMAN_PARTICIPANTS_conflicts_with_non_clinical_population_or_setting")

    final_status, src_st = _pick_dim("status", compatible_t_status)

    # Final cross-dimensional safety guard: prevent incompatible combinations cleanly
    incompatible_pair = (
        final_pop in (ApplicabilityPopulation.ANIMAL, ApplicabilityPopulation.CELL_TISSUE, ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL, ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC)
        and final_status == HumanSubjectStatus.HUMAN_PARTICIPANTS
    ) or (
        final_set in (ExperimentalSetting.IN_VITRO, ExperimentalSetting.EX_VIVO, ExperimentalSetting.ORGANOID, ExperimentalSetting.IN_VIVO_ANIMAL)
        and final_status == HumanSubjectStatus.HUMAN_PARTICIPANTS
    )
    if incompatible_pair:
        conflicts.append(f"incompatible_dimensions({final_pop.value},{final_set.value},{final_status.value})")
        final_status = HumanSubjectStatus.UNKNOWN

    # Never allow conflicting HUMAN vs non-human signals to project cleanly to clinical HUMAN
    if conflicts:
        # Preserve bench cell-line material when text explicitly shows human-derived cells conflicting with RCT metadata
        if t_pop == ApplicabilityPopulation.CELL_TISSUE and t_status == HumanSubjectStatus.HUMAN_DERIVED_MATERIAL and any("BENCH_CELL_TISSUE" in c for c in conflicts):
            final_pop = ApplicabilityPopulation.CELL_TISSUE
            final_set = t_set
            final_status = HumanSubjectStatus.HUMAN_DERIVED_MATERIAL
        elif (
            "CLINICAL_HUMAN" in (c_dir, m_dir, t_dir)
            and any(d in ("ANIMAL_PRECLINICAL", "BENCH_CELL_TISSUE", "MIXED", "COMPUTATIONAL") for d in (c_dir, m_dir, t_dir))
        ) or any("HUMAN_label_conflicts" in c or "HUMAN_population_conflicts" in c for c in conflicts):
            final_pop = ApplicabilityPopulation.UNKNOWN
            final_status = HumanSubjectStatus.UNKNOWN
            if not (final_set == ExperimentalSetting.IN_VIVO_ANIMAL and m_hints and m_hints["exp_legacy"] == EvidenceApplicability.HUMAN and (m_hints["org_animal"] or m_hints["mesh_animal"])):
                if c_dir != m_dir or c_dir != t_dir:
                    final_set = ExperimentalSetting.UNKNOWN

    for src in (src_p, src_s, src_st):
        if src and src not in used_sources:
            used_sources.append(src)

    if conflicts:
        origin = "conflicting"
    elif "cache" in used_sources and "supplied_metadata" in used_sources:
        origin = "cache+supplied_metadata"
    elif "cache" in used_sources:
        origin = "cache"
    elif "supplied_metadata" in used_sources:
        origin = "supplied_metadata"
    else:
        origin = "rule_based_fallback"

    if final_pop == ApplicabilityPopulation.UNKNOWN:
        missing.append("no_identifiable_population_or_setting")

    has_invalid_meta = any("invalid_" in m for m in missing)
    has_structured_non_broad = any(
        s in ("cache", "supplied_metadata") for s in (src_p, src_s, src_st)
    )
    is_inferred = (not has_structured_non_broad) or bool(conflicts)
    is_uncertain = bool(
        conflicts
        or has_invalid_meta
        or final_pop == ApplicabilityPopulation.UNKNOWN
        or final_status == HumanSubjectStatus.UNKNOWN
        or final_pop == ApplicabilityPopulation.MIXED
        or is_inferred
    )
    uncertainty_tier = (
        "high_conflicting" if conflicts
        else ("high_ambiguous" if (final_pop == ApplicabilityPopulation.UNKNOWN or has_invalid_meta)
              else ("low_structured" if not is_uncertain else "moderate_textual"))
    )

    legacy = _derive_legacy_tier(final_pop, final_set, final_status, conflicts)
    return StructuredApplicability(
        population=final_pop,
        setting=final_set,
        human_subject_status=final_status,
        legacy_tier=legacy,
        evidence_scope=_derive_scope(final_pop, final_set, final_status, conflicts),
        source=origin,
        uncertainty_tier=uncertainty_tier,
        is_inferred=is_inferred,
        is_uncertain=is_uncertain,
        matched_signals=tuple(all_signals),
        conflicting_signals=tuple(conflicts),
        missing_signals=tuple(missing),
    )


def classify_evidence_applicability(title: str, abstract: str) -> EvidenceApplicability:
    """
    Backward-compatible applicability classifier delegating to the context-aware
    structured classifier and returning the conservative `EvidenceApplicability` summary tier.
    """
    return assess_evidence_applicability(title, abstract).legacy_tier
