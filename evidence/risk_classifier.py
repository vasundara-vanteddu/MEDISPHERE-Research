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
import re
from typing import List, Optional, Set


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


# ---------------------------------------------------------------------------
# Default Clinical Keyword & Pattern Lexicons
# ---------------------------------------------------------------------------

# Patterns indicating critical, acute, or potentially fatal clinical decisions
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

# Patterns indicating clinical diagnosis, chronic treatment adjustments, or monitoring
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

# Patterns indicating general pathophysiology, epidemiology, definitions, or lifestyle
LOW_RISK_PATTERNS = [
    r"\b(what is|definition of|define|overview of|explain the concept)\b",
    r"\b(pathophysiology|mechanism of action|biochemical pathway|cellular mechanism)\b",
    r"\b(etiology|causes of|risk factors for|epidemiology|prevalence|incidence)\b",
    r"\b(diet|dietary|nutrition|vitamin|lifestyle|exercise|physical activity|sleep hygiene)\b",
    r"\b(preventative|prevention|wellness|smoking cessation)\b",
    r"\b(history of|historical background)\b",
]


@dataclass
class RiskAssessment:
    """
    Result of a clinical query risk assessment.
    """
    level: RiskLevel
    score: float
    matched_high: List[str] = field(default_factory=list)
    matched_medium: List[str] = field(default_factory=list)
    matched_low: List[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> dict:
        return {
            "level": self.level.value,
            "score": round(self.score, 2),
            "matched_high": self.matched_high,
            "matched_medium": self.matched_medium,
            "matched_low": self.matched_low,
            "rationale": self.rationale,
        }


class RuleBasedRiskClassifier:
    """
    Rule-based clinical risk classifier for medical queries.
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
    ):
        self.high_patterns = [
            re.compile(p, re.IGNORECASE)
            for p in (high_risk_patterns or HIGH_RISK_PATTERNS)
        ]
        self.medium_patterns = [
            re.compile(p, re.IGNORECASE)
            for p in (medium_risk_patterns or MEDIUM_RISK_PATTERNS)
        ]
        self.low_patterns = [
            re.compile(p, re.IGNORECASE)
            for p in (low_risk_patterns or LOW_RISK_PATTERNS)
        ]

        self.high_risk_weight = high_risk_weight
        self.medium_risk_weight = medium_risk_weight
        self.low_risk_weight = low_risk_weight
        self.high_threshold = high_threshold
        self.medium_threshold = medium_threshold

    def classify(self, query: str) -> RiskAssessment:
        """
        Classify the clinical risk level of a user query.
        """
        if not query or not query.strip():
            return RiskAssessment(
                level=RiskLevel.LOW,
                score=0.0,
                rationale="Empty query defaulted to LOW risk.",
            )

        query_text = query.strip()

        matched_high: List[str] = []
        for pattern in self.high_patterns:
            match = pattern.search(query_text)
            if match:
                matched_high.append(match.group(0))

        matched_medium: List[str] = []
        for pattern in self.medium_patterns:
            match = pattern.search(query_text)
            if match:
                matched_medium.append(match.group(0))

        matched_low: List[str] = []
        for pattern in self.low_patterns:
            match = pattern.search(query_text)
            if match:
                matched_low.append(match.group(0))

                # Scoring: Clinical indicators determine the risk score.
        # General educational phrases do not cancel clinical indicators.
        score = (
            len(matched_high) * self.high_risk_weight
            + len(matched_medium) * self.medium_risk_weight
            + len(matched_low) * self.low_risk_weight
        )

        # Decision logic
        if matched_high:
            level = RiskLevel.HIGH
            rationale = (
                f"Classified as HIGH risk due to critical clinical indicators: "
                f"{', '.join(sorted(set(matched_high))[:4])}."
            )

        elif matched_medium and score >= self.medium_threshold:
            level = RiskLevel.MEDIUM
            rationale = (
                f"Classified as MEDIUM risk due to clinical diagnosis/management terms: "
                f"{', '.join(sorted(set(matched_medium))[:4])}."
            )

        else:
            level = RiskLevel.LOW
            if matched_low:
                rationale = (
                    "Classified as LOW risk due to general knowledge/lifestyle/"
                    "epidemiological phrasing without sufficient clinical risk indicators."
                )
            else:
                rationale = (
                    "Classified as LOW risk because no recognized clinical risk "
                    "indicators were detected."
                )

        return RiskAssessment(
            level=level,
            score=score,
            matched_high=sorted(list(set(matched_high))),
            matched_medium=sorted(list(set(matched_medium))),
            matched_low=sorted(list(set(matched_low))),
            rationale=rationale,
        )


# Global default classifier instance
_DEFAULT_CLASSIFIER = RuleBasedRiskClassifier()


def classify_query_risk(query: str) -> RiskAssessment:
    """
    Convenience functional interface to classify query risk.
    """
    return _DEFAULT_CLASSIFIER.classify(query)
