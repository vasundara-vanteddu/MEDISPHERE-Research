
import re
from enum import Enum


class EvidenceApplicability(str, Enum):
    HUMAN = "HUMAN"
    PRECLINICAL = "PRECLINICAL"
    IN_VITRO = "IN_VITRO"
    MIXED = "MIXED"
    UNKNOWN = "UNKNOWN"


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
    r"\bin vitro\b",
    r"\bcell culture\b",
    r"\bcultured cells\b",
    r"\bcell lines?\b",
    r"\blaboratory experiments?\b",
]

HUMAN_PATTERNS = [
    r"\bhuman participants?\b",
    r"\bhuman patients?\b",
    r"\bpatients\b",
    r"\bparticipants\b",
    r"\bmedical records\b",
    r"\bclinical trial\b",
    r"\bcohort study\b",
    r"\bretrospective analysis\b",
    r"\bprospective study\b",
    r"\bpopulation-based study\b",
    r"\bhuman studies\b",
]


def classify_evidence_applicability(title: str, abstract: str):
    text = f"{title} {abstract}".lower()

    animal = any(re.search(p, text) for p in ANIMAL_PATTERNS)
    in_vitro = any(re.search(p, text) for p in IN_VITRO_PATTERNS)
    human = any(re.search(p, text) for p in HUMAN_PATTERNS)

    evidence_types = sum([human, animal, in_vitro])

    if evidence_types > 1:
        return EvidenceApplicability.MIXED

    if animal:
        return EvidenceApplicability.PRECLINICAL

    if in_vitro:
        return EvidenceApplicability.IN_VITRO

    if human:
        return EvidenceApplicability.HUMAN

    return EvidenceApplicability.UNKNOWN
