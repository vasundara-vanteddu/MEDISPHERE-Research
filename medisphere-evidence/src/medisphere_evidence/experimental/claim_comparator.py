"""
Experimental Claim-Level Evidence Comparator.

Conservatively compares structured clinical claims. Does not assume that
different clinical contexts, outcomes, timepoints, or effect measures are
directly comparable. Pure Python stdlib.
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


_MISSING_CLAIM_VALUES = {
    "",
    "na",
    "n a",
    "none",
    "null",
    "unknown",
    "unspecified",
    "not reported",
    "not specified",
}


def normalize(value):
    """Normalize text for conservative comparison, treating empty/placeholders as None."""
    if not value:
        return None

    value = str(value).lower().strip()
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()

    if not value or value in _MISSING_CLAIM_VALUES:
        return None

    tokens = [_SPELLING_MAP.get(tok, tok) for tok in value.split()]
    cleaned = " ".join(tokens) or None
    if cleaned in _MISSING_CLAIM_VALUES:
        return None
    return cleaned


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
    """Identify explicit statistical effect-measure scale (OR, RR, HR, IRR, RD, MD, SMD)."""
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
    """Normalize explicit follow-up timepoints to approximate days."""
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


def _normalize_study_design_family(value):
    text = normalize(value)
    if not text:
        return None
    if any(k in text for k in ("preclinical", "animal", "in vitro", "murine", "mouse", "rat", "cell line")):
        return "PRECLINICAL"
    if any(k in text for k in ("systematic review", "meta analysis", "pooled analysis")):
        return "SYNTHESIS"
    if any(k in text for k in ("randomized", "randomised", "rct", "clinical trial")):
        return "INTERVENTIONAL_TRIAL"
    if any(k in text for k in ("cohort", "case control", "cross sectional", "observational", "registry")):
        return "OBSERVATIONAL"
    if any(k in text for k in ("case report", "case series")):
        return "CASE_REPORT"
    return text


def _is_non_significant_p_value(claim):
    raw = claim.get("p_value")
    if raw is None:
        return False
    text = str(raw).strip().lower()
    if not text or normalize(text) is None:
        return False
    if text in ("ns", "not significant", "non-significant", "non significant"):
        return True
    match_gt = re.search(r"p\s*>\s*(0(?:\.\d+)?)", text)
    if match_gt and float(match_gt.group(1)) >= 0.05:
        return True
    match_eq = re.search(r"(?:p\s*=?\s*)?(0(?:\.\d+)?)", text)
    if match_eq and "<" not in text:
        try:
            val = float(match_eq.group(1))
            if val > 0.05:
                return True
        except ValueError:
            return False
    return False


def _ci_crosses_null(claim, measure_type):
    raw = claim.get("confidence_interval")
    if not raw or not measure_type:
        return False
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", str(raw))
    if len(nums) < 2:
        return False
    try:
        low, high = float(nums[0]), float(nums[1])
    except ValueError:
        return False
    if low > high:
        low, high = high, low
    if measure_type in ("OR", "RR", "HR", "IRR"):
        return low <= 1.0 <= high
    if measure_type in ("RD", "MD", "SMD"):
        return low <= 0.0 <= high
    return False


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
    norm_a = {}
    norm_b = {}
    for field in required_fields:
        val_a = _normalize_intervention(claim_a.get(field)) if field == "intervention" else normalize(claim_a.get(field))
        val_b = _normalize_intervention(claim_b.get(field)) if field == "intervention" else normalize(claim_b.get(field))
        norm_a[field] = val_a
        norm_b[field] = val_b
        if not val_a or not val_b:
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

    for field in ("comparator", "outcome"):
        value_a = norm_a[field]
        value_b = norm_b[field]
        if value_a != value_b:
            return {
                "decision": "INCOMPARABLE",
                "category": "INCOMPARABLE",
                "confidence": "HIGH",
                "reasons": [
                    f"Different {field}: {value_a} versus {value_b}."
                ],
            }

    intervention_a = norm_a["intervention"]
    intervention_b = norm_b["intervention"]
    if intervention_a != intervention_b:
        return {
            "decision": "INCOMPARABLE",
            "category": "INCOMPARABLE",
            "confidence": "HIGH",
            "reasons": [
                f"Different interventions: {intervention_a} versus {intervention_b}."
            ],
        }

    design_a = _normalize_study_design_family(claim_a.get("study_design"))
    design_b = _normalize_study_design_family(claim_b.get("study_design"))
    if design_a and design_b and design_a != design_b:
        return {
            "decision": "INCOMPARABLE",
            "category": "INCOMPARABLE",
            "confidence": "MODERATE",
            "reasons": [
                f"Different study designs ({claim_a.get('study_design')} versus {claim_b.get('study_design')})."
            ],
        }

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

    direction_a = str(claim_a["effect_direction"]).strip().upper()
    direction_b = str(claim_b["effect_direction"]).strip().upper()
    valid_directions = {"BENEFICIAL", "HARMFUL", "NEUTRAL", "UNCERTAIN"}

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

    if direction_a != direction_b:
        non_sig_a = _is_non_significant_p_value(claim_a) or _ci_crosses_null(claim_a, measure_a)
        non_sig_b = _is_non_significant_p_value(claim_b) or _ci_crosses_null(claim_b, measure_b)
        if (direction_a in ("BENEFICIAL", "HARMFUL") and non_sig_a) or (
            direction_b in ("BENEFICIAL", "HARMFUL") and non_sig_b
        ):
            return {
                "decision": "INSUFFICIENT_CONTEXT",
                "category": "INSUFFICIENT_CONTEXT",
                "confidence": "LOW",
                "reasons": [
                    "At least one directional finding is statistically non-significant or crosses the null confidence interval; insufficient support for formal contradiction."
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
