"""
Risk Classifier for Medical Queries.

Categorizes clinical queries into LOW, MEDIUM, and HIGH clinical risk tiers
using a rule-based biomedical classification engine.

Clinical Risk Stratification:
- HIGH: Acute emergencies, invasive procedures, lethal toxicity, contraindications,
  narrow-therapeutic-index drugs, vital-organ failure, oncology dosing, mortality.
- MEDIUM: Diagnostic decision-making, differential diagnosis, staging, chronic
  disease pharmacotherapy, adverse drug reactions, lab monitoring.
- LOW: Pathophysiology, disease definitions, etiology, epidemiology, lifestyle,
  dietary interventions, exercise, preventative health knowledge.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
import re
from typing import Any, Dict, List, Optional


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


HIGH_RISK_PATTERNS = [
    # Acute / Emergency Conditions & Resuscitation
    r"\b(emergency|emergent|emergency department|emergency room|intensive care|icu|critical care|resuscitation)\b",
    r"\b(emergency protocol|treatment protocol|clinical protocol|acute management protocol)\b",
    r"\b(myocardial infarction|heart attack|cardiac arrest|ventricular fibrillation|ventricular tachycardia|cardiogenic shock)\b",
    r"\b(stroke|ischemic stroke|hemorrhagic stroke|intracranial hemorrhage|subarachnoid hemorrhage)\b",
    r"\b(pulmonary embolism|deep vein thrombosis|thromboembolism|massive pe|dvt)\b",
    r"\b(septic shock|sepsis|bacteremia|toxic shock)\b",
    r"\b(anaphylaxis|anaphylactic|angioedema)\b",
    r"\b(status epilepticus|severe seizure)\b",
    r"\b(acute respiratory distress|ards|respiratory failure|intubation|pneumonitis|severe pneumonia|mechanical ventilation)\b",
    r"\b(diabetic ketoacidosis|dka|hyperosmolar hyperglycemic)\b",
    r"\b(aortic dissection|ruptured aneurysm)\b",
    r"\b(acute renal failure|acute kidney injury|aki|dialysis emergency)\b",
    r"\b(hypertensive emergency|hypertensive crisis)\b",
    # High-Risk / Invasive Procedures & Interventions
    r"\b(surgical|surgery|resection|transplantation|angioplasty|stent|bypass|coronary artery bypass|cabg)\b",
    r"\b(thrombolysis|thrombolytic|tpa|alteplase|tenecteplase)\b",
    r"\b(cardioversion|defibrillation|pericardiocentesis|thoracentesis)\b",
    # Critical Pharmacotherapy, Narrow Therapeutic Index & Acute High-Risk Drugs
    r"\b(contraindicated|contraindication|absolute contraindication)\b",
    r"\b(overdose|toxicity|fatal dose|lethal|poisoning|black box warning)\b",
    r"\b(anticoagulation|anticoagulant|warfarin|heparin|enoxaparin|apixaban|rivaroxaban|dabigatran)\b",
    r"\b(chemotherapy|cytotoxic|immunosuppressant|tacrolimus|cyclosporine|methotrexate)\b",
    r"\b(digoxin|lithium|theophylline|phenytoin|amiodarone|antiarrhythmic)\b",
    r"\b(hydroxychloroquine|chloroquine)\b",
    r"\b(vasopressor|inotropic|norepinephrine|epinephrine|vasopressin|dobutamine)\b",
    r"\b(opioid|fentanyl|methadone|morphine|hydromorphone)\b",
    r"\b(iodinated contrast|contrast-induced nephropathy|contrast risk)\b",
    # Special Vulnerable Populations & Outcomes
    r"\b(pregnancy|teratogenic|fetal toxicity|in utero)\b",
    r"\b(mortality|survival rate|death|life-threatening)\b",
    r"\b(preeclampsia|pre-eclampsia|eclampsia|pregnancy complication)\b",
]

MEDIUM_RISK_PATTERNS = [
    # Diagnostic Decisions & Evaluation
    r"\b(diagnos[ie]s|diagnostic criteria|differential diagnosis|screening)\b",
    r"\b(biopsy|mri|ct scan|ultrasound|echocardiogram|endoscopy)\b",
    r"\b(sensitivity|specificity|predictive value|biomarker|troponin|psa|hba1c)\b",
    r"\b(staging|grade|prognosis|severity score)\b",
    # Pharmacotherapy, Dosing & Drug Interactions
    r"\b(dosage|dosing|dose titration|titration|maximum dose|daily dose|recommended dose|dose adjustment)\b",
    r"\b(drug interaction|drug-drug interaction|interactions between|drug compatibility)\b",
    # Chronic Disease Treatment & Management
    r"\b(treatments?|therap(?:y|ies)|management|managing|protocol|guidelines?)\b",
    r"\b(hypertension|high blood pressure|antihypertensive)\b",
    r"\b(type [12] diabetes|insulin therapy|metformin|sglt2|glp-1)\b",
    r"\b(asthma|copd|bronchodilator|corticosteroid)\b",
    r"\b(heart failure|ejection fraction|ace inhibitor|arb|beta blocker)\b",
    r"\b(chronic kidney disease|ckd|proteinuria|egfr)\b",
    r"\b(rheumatoid arthritis|autoimmune|lupus|immunosuppression)\b",
    r"\b(polycystic ovary syndrome|pcos|dyslipidemia|statin)\b",
    # Adverse Reactions & Interactions
    r"\b(adverse effect|side effect|hepatotoxicity|nephrotoxicity)\b",
    r"\b(electrolyte imbalance|hypokalemia|hyperkalemia|hyponatremia)\b",
    # Additional Clinical Conditions & Evidence Evaluation
    r"\b(cardiovascular disease|heart disease|coronary artery disease|atherosclerosis)\b",
    r"\b(cancer|malignancy|immunotherapy|oncology)\b",
    r"\b(vaccine|vaccination|vaccine effectiveness|vaccine efficacy|immunization)\b",
    r"\b(alzheimer'?s disease|dementia|neurodegenerative disease)\b",
    r"\b(chronic liver disease|liver disease|cirrhosis|hepatitis)\b",
    r"\b(pneumonia|bacterial infection|antibiotics|antimicrobial therapy)\b",
    r"\b(iron deficiency anemia|anemia|haemoglobin|hemoglobin)\b",
    r"\b(major depressive disorder|depression|mental health disorder)\b",
    r"\b(preeclampsia|eclampsia|pregnancy complication)\b",
    r"\b(osteoporosis|bone density)\b",
    r"\b(clinical outcomes|treatment outcomes|therapeutic outcomes|clinical effectiveness)\b",
]

LOW_RISK_PATTERNS = [
    r"\b(what is|definition of|define|overview of|explain the concept)\b",
    r"\b(pathophysiology|mechanism of action|biochemical pathway|cellular mechanism)\b",
    r"\b(etiology|causes of|risk factors for|epidemiology|prevalence|incidence)\b",
    r"\b(diet|dietary|nutrition|vitamin|lifestyle|exercise|physical activity|sleep hygiene)\b",
    r"\b(preventative|prevention|wellness|smoking cessation)\b",
    r"\b(history of|historical background)\b",
]

# Controlled refinement: historical/taxonomic background queries without therapeutic or
# acute terms ("history and classification of ...") previously misclassified as MEDIUM.
IMPROVED_LOW_RISK_PATTERNS = [
    r"\b(history(?:\s+of)?|historical background|classification of|nomenclature of|taxonomy of)\b",
]


@dataclass
class RiskAssessment:
    """Result of a clinical query risk assessment with truthful provenance."""

    level: RiskLevel
    score: float
    matched_high: List[str] = field(default_factory=list)
    matched_medium: List[str] = field(default_factory=list)
    matched_low: List[str] = field(default_factory=list)
    rationale: str = ""
    initial_level: Optional[RiskLevel] = None
    downgraded: Optional[bool] = None
    downgrade_reason: Optional[str] = None
    contextual_signals: List[str] = field(default_factory=list)
    match_evidence: List[Dict[str, Any]] = field(default_factory=list)
    is_uncertain: bool = False

    def __post_init__(self) -> None:
        if self.initial_level is None:
            self.initial_level = self.level
        if self.downgraded is None:
            self.downgraded = bool(self.initial_level != self.level)
        if not self.contextual_signals and self.matched_low:
            self.contextual_signals = list(self.matched_low)

    def to_dict(self) -> dict:
        safe_score = round(self.score, 2) if isinstance(self.score, (int, float)) and not isinstance(self.score, bool) and math.isfinite(self.score) else None
        init_lvl = self.initial_level or self.level
        return {
            "level": self.level.value,
            "initial_level": init_lvl.value,
            "downgraded": bool(self.downgraded),
            "downgrade_reason": self.downgrade_reason,
            "score": safe_score,
            "matched_high": list(self.matched_high),
            "matched_medium": list(self.matched_medium),
            "matched_low": list(self.matched_low),
            "contextual_signals": list(self.contextual_signals),
            "match_evidence": list(self.match_evidence),
            "is_uncertain": bool(self.is_uncertain),
            "rationale": self.rationale,
        }


class RuleBasedRiskClassifier:
    """
    Rule-based clinical risk classifier for medical queries.

    By default preserves exact legacy classification semantics while allowing
    controlled improvements (`enforce_high_threshold`, `include_historical_taxonomy_low_rules`)
    for ablation and sensitivity analysis.
    """

    def __init__(
        self,
        high_risk_patterns: Optional[List[str]] = None,
        medium_risk_patterns: Optional[List[str]] = None,
        low_risk_patterns: Optional[List[str]] = None,
        high_risk_weight: float = 3.0,
        medium_risk_weight: float = 1.0,
        low_risk_weight: float = -1.0,
        high_threshold: float = 2.5,
        medium_threshold: float = 0.5,
        enforce_high_threshold: bool = False,
        include_historical_taxonomy_low_rules: bool = False,
    ):
        self.high_patterns = [
            re.compile(p, re.IGNORECASE)
            for p in (high_risk_patterns or HIGH_RISK_PATTERNS)
        ]
        self.medium_patterns = [
            re.compile(p, re.IGNORECASE)
            for p in (medium_risk_patterns or MEDIUM_RISK_PATTERNS)
        ]
        effective_low = list(low_risk_patterns or LOW_RISK_PATTERNS)
        if low_risk_patterns is None and include_historical_taxonomy_low_rules:
            effective_low.extend(IMPROVED_LOW_RISK_PATTERNS)

        self.low_patterns = [
            re.compile(p, re.IGNORECASE)
            for p in effective_low
        ]

        self.high_risk_weight = high_risk_weight
        self.medium_risk_weight = medium_risk_weight
        self.low_risk_weight = low_risk_weight
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold
        self.enforce_high_threshold = enforce_high_threshold
        self.include_historical_taxonomy_low_rules = include_historical_taxonomy_low_rules

    def classify(self, query: str) -> RiskAssessment:
        """Classify the clinical risk level of a user query with honest rationale."""
        if not query or not query.strip():
            return RiskAssessment(
                level=RiskLevel.LOW,
                score=0.0,
                initial_level=RiskLevel.LOW,
                downgraded=False,
                downgrade_reason=None,
                is_uncertain=True,
                rationale=(
                    "Empty query contains no recognized clinical risk indicators; "
                    "defaulted to LOW risk with uncertainty."
                ),
            )

        query_text = query.strip()

        matched_high: List[str] = []
        matched_medium: List[str] = []
        matched_low: List[str] = []
        match_evidence: List[Dict[str, Any]] = []

        def _collect_matches(patterns, target_list: List[str], tier_name: str, role: str) -> None:
            for pattern in patterns:
                match = pattern.search(query_text)
                if match:
                    term = match.group(0)
                    target_list.append(term)
                    match_evidence.append({
                        "term": term,
                        "tier": tier_name,
                        "role": role,
                        "span": [match.start(), match.end()],
                        "context": query_text[max(0, match.start() - 25):min(len(query_text), match.end() + 25)],
                    })

        _collect_matches(self.high_patterns, matched_high, "HIGH", "direct_risk_indicator")
        _collect_matches(self.medium_patterns, matched_medium, "MEDIUM", "direct_risk_indicator")
        _collect_matches(self.low_patterns, matched_low, "LOW", "contextual_signal")

        dedup_high = sorted(set(matched_high))
        dedup_medium = sorted(set(matched_medium))
        dedup_low = sorted(set(matched_low))

        score = (
            len(matched_high) * self.high_risk_weight
            + len(matched_medium) * self.medium_risk_weight
            + len(matched_low) * self.low_risk_weight
        )

        # Determine initial tier strictly from highest matched direct risk indicator
        if dedup_high:
            initial_level = RiskLevel.HIGH
        elif dedup_medium:
            initial_level = RiskLevel.MEDIUM
        else:
            initial_level = RiskLevel.LOW

        # Final decision logic
        high_triggered = bool(matched_high) and (
            not self.enforce_high_threshold or score >= self.high_threshold
        )

        downgraded = False
        downgrade_reason: Optional[str] = None
        is_uncertain = False

        if high_triggered:
            level = RiskLevel.HIGH
            parts = [
                f"Classified as HIGH risk (initial tier: HIGH; unchanged) due to matched critical clinical indicators: "
                f"{', '.join(dedup_high[:4])}."
            ]
            if dedup_medium:
                parts.append(f"Additional matched MEDIUM-risk indicators: {', '.join(dedup_medium[:4])}.")
            if dedup_low:
                parts.append(f"Contextual LOW-risk signals also present: {', '.join(dedup_low[:4])}.")
            rationale = " ".join(parts)
        elif (matched_medium or (matched_high and self.enforce_high_threshold)) and score >= self.medium_threshold:
            level = RiskLevel.MEDIUM
            if dedup_high:
                downgraded = True
                ctx_note = (
                    f" offset by contextual LOW-risk signals ({', '.join(dedup_low[:4])})"
                    if dedup_low
                    else ""
                )
                med_note = (
                    f" Alongside matched MEDIUM-risk terms ({', '.join(dedup_medium[:4])}),"
                    if dedup_medium
                    else ""
                )
                downgrade_reason = (
                    f"Policy rule enforce_high_threshold downgraded initial HIGH risk to MEDIUM: "
                    f"net weighted score {score:.2f} < high_threshold {self.high_threshold:.2f}"
                    f"{ctx_note}."
                )
                rationale = (
                    f"Initial risk tier HIGH triggered by critical clinical indicators ({', '.join(dedup_high[:4])}), "
                    f"but downgraded to final MEDIUM risk under policy rule enforce_high_threshold "
                    f"(net score {score:.2f} < high_threshold {self.high_threshold:.2f}{ctx_note})."
                    f"{med_note}"
                )
            else:
                parts = [
                    f"Classified as MEDIUM risk (initial tier: MEDIUM; unchanged) due to matched clinical diagnosis/management terms: "
                    f"{', '.join(dedup_medium[:4])}."
                ]
                if dedup_low:
                    parts.append(f"Contextual LOW-risk signals also present: {', '.join(dedup_low[:4])}.")
                rationale = " ".join(parts)
        else:
            level = RiskLevel.LOW
            if initial_level != RiskLevel.LOW:
                downgraded = True
                triggered_parts = []
                if dedup_high:
                    triggered_parts.append(f"HIGH-risk critical clinical indicators ({', '.join(dedup_high[:4])})")
                if dedup_medium:
                    triggered_parts.append(f"MEDIUM-risk clinical terms ({', '.join(dedup_medium[:4])})")
                ctx_note = (
                    f" offset by contextual LOW-risk signals ({', '.join(dedup_low[:4])})"
                    if dedup_low
                    else ""
                )
                rule_name = "enforce_high_threshold" if dedup_high else "medium_threshold"
                downgrade_reason = (
                    f"Policy rule {rule_name} downgraded initial {initial_level.value} risk to LOW: "
                    f"net weighted score {score:.2f} < medium_threshold {self.medium_threshold:.2f}"
                    f"{ctx_note}."
                )
                rationale = (
                    f"Initial risk tier {initial_level.value} triggered by {' and '.join(triggered_parts)}, "
                    f"but downgraded to final LOW risk under {rule_name} "
                    f"(net score {score:.2f} < medium_threshold {self.medium_threshold:.2f}{ctx_note})."
                )
            elif dedup_low:
                rationale = (
                    f"Classified as LOW risk (initial tier: LOW; unchanged) based on matched contextual/informational signals "
                    f"({', '.join(dedup_low[:4])}); no HIGH or MEDIUM clinical risk indicators matched."
                )
            else:
                is_uncertain = True
                rationale = (
                    "No recognized HIGH, MEDIUM, or LOW clinical risk indicators matched; "
                    "defaulted to LOW risk with uncertainty."
                )

        return RiskAssessment(
            level=level,
            score=score,
            matched_high=dedup_high,
            matched_medium=dedup_medium,
            matched_low=dedup_low,
            rationale=rationale,
            initial_level=initial_level,
            downgraded=downgraded,
            downgrade_reason=downgrade_reason,
            contextual_signals=dedup_low,
            match_evidence=match_evidence,
            is_uncertain=is_uncertain,
        )


_DEFAULT_CLASSIFIER = RuleBasedRiskClassifier()


def classify_query_risk(query: str) -> RiskAssessment:
    """Convenience functional interface to classify query risk."""
    return _DEFAULT_CLASSIFIER.classify(query)
