"""
MEDISPHERE — Claim-Level Evidence Comparator

Conservatively compares structured clinical claims.
Does not assume that different clinical contexts, outcomes, timepoints,
or effect measures are directly comparable.
"""

import re

_SPELLING_MAP = {
    "ischaemic": "ischemic",
    "haemorrhage": "hemorrhage",
    "haemorrhagic": "hemorrhagic",
    "paediatric": "pediatric",
    "randomised": "randomized",
    "oedema": "edema",
    "anaemia": "anemia",
    "tumour": "tumor",
}


def normalize(value):
    """Normalize text for conservative comparison."""
    if not value:
        return None

    value = str(value).lower().strip()
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value)

    if not value:
        return None

    tokens = [_SPELLING_MAP.get(tok, tok) for tok in value.split()]
    return " ".join(tokens) or None


def population_tokens(value):
    """Remove sample-size numbers before comparing populations."""
    value = normalize(value)

    if not value:
        return set()

    value = re.sub(r"\b\d+\b", " ", value)

    ignored = {"patients", "participants", "subjects", "people", "with", "and", "or", "of", "the", "in"}

    return {
        token for token in value.split()
        if token not in ignored
    }


def extract_population_modifiers(population):
    """Extract explicit population characteristics from a study description."""
    text = normalize(population)
    if not text:
        return {}

    modifiers = {}

    # Check older adults before the general adult category.
    if re.search(r"\b(older adults?|elderly|geriatric|aged 65|65 years and older)\b", text):
        modifiers["age_group"] = "OLDER_ADULT"
    elif re.search(r"\b(children?|pediatric|adolescents?|teenagers?)\b", text):
        modifiers["age_group"] = "PEDIATRIC"
    elif re.search(r"\b(adults?|adult participants?)\b", text):
        modifiers["age_group"] = "ADULT"

    if re.search(r"\b(non pregnant|not pregnant)\b", text):
        modifiers["pregnancy"] = "NOT_PREGNANT"
    elif re.search(r"\b(pregnant|pregnancy)\b", text):
        modifiers["pregnancy"] = "PREGNANT"

    if re.search(r"\b(severe|advanced)\b", text):
        modifiers["severity"] = "SEVERE"
    elif re.search(r"\b(mild|early stage)\b", text):
        modifiers["severity"] = "MILD"
    elif re.search(r"\b(moderate)\b", text):
        modifiers["severity"] = "MODERATE"

    if re.search(r"\b(renal impairment|kidney disease|chronic kidney disease|ckd)\b", text):
        modifiers["renal_status"] = "RENAL_IMPAIRMENT"
    elif re.search(r"\b(normal renal function|normal kidney function)\b", text):
        modifiers["renal_status"] = "NORMAL"

    return modifiers


def extract_dose(claim):
    """Extract an explicitly stated dose and unit from a claim."""
    text = " ".join(
        str(claim.get(field) or "")
        for field in ("intervention", "effect_measure", "supporting_text")
    ).lower()

    match = re.search(
        r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|µg|ug|g|ml|iu)\b",
        text,
    )

    if not match:
        return None

    value = float(match.group(1))
    unit = match.group(2)

    if unit in {"mcg", "µg", "ug"}:
        unit = "mcg"

    return {"value": value, "unit": unit}


def extract_effect_measure_type(claim):
    """
    Identify explicit statistical effect-measure scale when stated (OR, RR, HR, IRR, RD, MD, SMD).
    Returns None if not explicitly specified.
    """
    raw = claim.get("effect_measure")
    if not raw:
        return None

    text = str(raw).lower()
    patterns = [
        ("IRR", r"\b(irr|incidence rate ratio)\b"),
        ("HR", r"\b(hr|hazard ratio)\b"),
        ("OR", r"\b(or|odds ratio|aor)\b"),
        ("RR", r"\b(rr|risk ratio|relative risk)\b"),
        ("RD", r"\b(rd|risk difference|arr)\b"),
        ("SMD", r"\b(smd|standardized mean difference)\b"),
        ("MD", r"\b(md|wmd|mean difference)\b"),
    ]
    for label, pat in patterns:
        if re.search(pat, text):
            return label
    return None


def extract_timepoint_days(claim):
    """
    Normalize explicit follow-up timepoints to approximate days for comparability checks.
    Returns None when omitted or unparseable.
    """
    raw = claim.get("timepoint")
    if not raw:
        return None
    text = str(raw).lower().strip()
    match = re.search(r"(\d+(?:\.\d+)?)\s*(hour|hr|day|week|wk|month|mo|year|yr)s?\b", text)
    if not match:
        return None
    num = float(match.group(1))
    unit = match.group(2)
    if unit in ("hour", "hr"):
        return num / 24.0
    if unit == "day":
        return num
    if unit in ("week", "wk"):
        return num * 7.0
    if unit in ("month", "mo"):
        return num * 30.0
    if unit in ("year", "yr"):
        return num * 365.0
    return None


def _normalize_intervention(value):
    value = normalize(value)
    if not value:
        return None
    value = re.sub(
        r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|ug|g|ml|iu)\b",
        " ",
        value,
    )
    value = re.sub(r"\s+", " ", value).strip()
    return value or None


def compare_claims(claim_a, claim_b):
    """
    Compare two extracted clinical claims conservatively.

    Returns dict with:
      decision: CONSISTENT | POTENTIAL_CONTRADICTION | DISCORDANT_FINDINGS | INCOMPARABLE | INSUFFICIENT_CONTEXT
      category: CONSISTENT | CONFLICTING | INCOMPARABLE | INSUFFICIENT_CONTEXT
      confidence: LOW | MODERATE | HIGH
      reasons: list[str]
    """
    required_fields = [
        "intervention",
        "comparator",
        "population",
        "outcome",
        "effect_direction",
    ]

    missing = []
    for field in required_fields:
        if not claim_a.get(field) or not claim_b.get(field):
            missing.append(field)

    if missing:
        return {
            "decision": "INSUFFICIENT_CONTEXT",
            "category": "INSUFFICIENT_CONTEXT",
            "confidence": "LOW",
            "reasons": [
                f"Missing information: {', '.join(missing)}"
            ],
        }

    # Compare comparator and outcome conservatively.
    for field in ("comparator", "outcome"):
        value_a = normalize(claim_a[field])
        value_b = normalize(claim_b[field])

        if value_a != value_b:
            return {
                "decision": "INCOMPARABLE",
                "category": "INCOMPARABLE",
                "confidence": "HIGH",
                "reasons": [
                    f"Different {field}: {value_a} versus {value_b}."
                ],
            }

    # Compare normalized intervention names (with explicit dose removed).
    intervention_a = _normalize_intervention(claim_a["intervention"])
    intervention_b = _normalize_intervention(claim_b["intervention"])

    if intervention_a != intervention_b:
        return {
            "decision": "INCOMPARABLE",
            "category": "INCOMPARABLE",
            "confidence": "HIGH",
            "reasons": [
                f"Different interventions: {intervention_a} versus {intervention_b}."
            ],
        }

    # Compare explicitly reported doses.
    dose_a = extract_dose(claim_a)
    dose_b = extract_dose(claim_b)

    if dose_a is not None and dose_b is not None:
        if dose_a != dose_b:
            return {
                "decision": "INCOMPARABLE",
                "category": "INCOMPARABLE",
                "confidence": "LOW",
                "reasons": [
                    f"Different intervention doses: {dose_a['value']}{dose_a['unit']} versus {dose_b['value']}{dose_b['unit']}."
                ],
            }
    elif dose_a is not None or dose_b is not None:
        return {
            "decision": "INSUFFICIENT_CONTEXT",
            "category": "INSUFFICIENT_CONTEXT",
            "confidence": "LOW",
            "reasons": [
                "Dose information is missing from one study."
            ],
        }

    # Do not assume different effect measure scales (e.g., OR vs HR vs IRR) are directly comparable.
    measure_a = extract_effect_measure_type(claim_a)
    measure_b = extract_effect_measure_type(claim_b)
    if measure_a and measure_b and measure_a != measure_b:
        return {
            "decision": "INCOMPARABLE",
            "category": "INCOMPARABLE",
            "confidence": "MODERATE",
            "reasons": [
                f"Different effect measures ({measure_a} versus {measure_b}) are not directly comparable."
            ],
        }

    # Compare follow-up timepoints if both explicitly specify different horizons (>2x difference).
    days_a = extract_timepoint_days(claim_a)
    days_b = extract_timepoint_days(claim_b)
    if days_a is not None and days_b is not None and days_a > 0 and days_b > 0:
        ratio = max(days_a, days_b) / min(days_a, days_b)
        if ratio >= 2.0:
            return {
                "decision": "INCOMPARABLE",
                "category": "INCOMPARABLE",
                "confidence": "MODERATE",
                "reasons": [
                    f"Different follow-up timepoints ({claim_a.get('timepoint')} versus {claim_b.get('timepoint')})."
                ],
            }

    # Compare populations conservatively.
    pop_a = population_tokens(claim_a["population"])
    pop_b = population_tokens(claim_b["population"])

    if not pop_a or not pop_b:
        return {
            "decision": "INSUFFICIENT_CONTEXT",
            "category": "INSUFFICIENT_CONTEXT",
            "confidence": "LOW",
            "reasons": ["Population could not be compared."],
        }

    modifiers_a = extract_population_modifiers(claim_a["population"])
    modifiers_b = extract_population_modifiers(claim_b["population"])

    for modifier in sorted(set(modifiers_a) | set(modifiers_b)):
        value_a = modifiers_a.get(modifier)
        value_b = modifiers_b.get(modifier)

        if value_a is None or value_b is None:
            return {
                "decision": "INSUFFICIENT_CONTEXT",
                "category": "INSUFFICIENT_CONTEXT",
                "confidence": "LOW",
                "reasons": [
                    f"Population modifier '{modifier}' is specified in only one study."
                ],
            }

        if value_a != value_b:
            return {
                "decision": "INCOMPARABLE",
                "category": "INCOMPARABLE",
                "confidence": "LOW",
                "reasons": [
                    f"Different population modifier '{modifier}': {value_a} versus {value_b}."
                ],
            }

    overlap = len(pop_a & pop_b) / len(pop_a | pop_b)

    if overlap < 0.5:
        return {
            "decision": "INCOMPARABLE",
            "category": "INCOMPARABLE",
            "confidence": "LOW",
            "reasons": [
                "Study populations differ or cannot be reliably matched.",
                f"Population token overlap: {overlap:.2f}.",
            ],
        }

    # Compare effect directions.
    direction_a = str(claim_a["effect_direction"]).strip().upper()
    direction_b = str(claim_b["effect_direction"]).strip().upper()

    valid_directions = {
        "BENEFICIAL",
        "HARMFUL",
        "NEUTRAL",
        "UNCERTAIN",
    }

    if direction_a not in valid_directions or direction_b not in valid_directions:
        return {
            "decision": "INSUFFICIENT_CONTEXT",
            "category": "INSUFFICIENT_CONTEXT",
            "confidence": "LOW",
            "reasons": ["Unrecognized effect direction."],
        }

    if "UNCERTAIN" in {direction_a, direction_b}:
        return {
            "decision": "INSUFFICIENT_CONTEXT",
            "category": "INSUFFICIENT_CONTEXT",
            "confidence": "LOW",
            "reasons": [
                f"Effect direction is uncertain in at least one study ({direction_a} vs {direction_b})."
            ],
        }

    if direction_a == direction_b:
        decision = "CONSISTENT"
        category = "CONSISTENT"
    elif {direction_a, direction_b} == {"BENEFICIAL", "HARMFUL"}:
        decision = "POTENTIAL_CONTRADICTION"
        category = "CONFLICTING"
    else:
        decision = "DISCORDANT_FINDINGS"
        category = "CONFLICTING"

    return {
        "decision": decision,
        "category": category,
        "confidence": "MODERATE",
        "reasons": [
            "Intervention, comparator and outcome match.",
            f"Population overlap: {overlap:.2f}.",
            f"Effect directions: {direction_a} vs {direction_b}.",
        ],
    }
