
import pytest

from evidence.claim_comparator import compare_claims


@pytest.fixture
def base_claim():
    return {
        "intervention": "Drug A",
        "comparator": "placebo",
        "population": "adults with hypertension",
        "outcome": "systolic blood pressure",
        "effect_direction": "BENEFICIAL",
    }


def test_consistent_claims(base_claim):
    other = base_claim.copy()

    result = compare_claims(base_claim, other)

    assert result["decision"] == "CONSISTENT"


def test_potential_contradiction(base_claim):
    other = base_claim.copy()
    other["effect_direction"] = "HARMFUL"

    result = compare_claims(base_claim, other)

    assert result["decision"] == "POTENTIAL_CONTRADICTION"


def test_different_intervention(base_claim):
    other = base_claim.copy()
    other["intervention"] = "Drug B"

    result = compare_claims(base_claim, other)

    assert result["decision"] == "INCOMPARABLE"


def test_different_outcome(base_claim):
    other = base_claim.copy()
    other["outcome"] = "mortality"

    result = compare_claims(base_claim, other)

    assert result["decision"] == "INCOMPARABLE"


def test_missing_population(base_claim):
    other = base_claim.copy()
    other["population"] = None

    result = compare_claims(base_claim, other)

    assert result["decision"] == "INSUFFICIENT_CONTEXT"


def test_beneficial_vs_neutral(base_claim):
    other = base_claim.copy()
    other["effect_direction"] = "NEUTRAL"

    result = compare_claims(base_claim, other)

    assert result["decision"] == "DISCORDANT_FINDINGS"

def test_adults_vs_children_are_incomparable(base_claim):
    other = base_claim.copy()
    other["population"] = "children with hypertension"

    result = compare_claims(base_claim, other)

    assert result["decision"] == "INCOMPARABLE"

def test_adults_vs_older_adults_are_incomparable(base_claim):
    other = base_claim.copy()
    other["population"] = "older adults with hypertension"

    result = compare_claims(base_claim, other)

    assert result["decision"] == "INCOMPARABLE"

def test_pregnant_vs_unspecified_is_insufficient(base_claim):
    base_claim["population"] = "pregnant adults with hypertension"
    other = base_claim.copy()
    other["population"] = "adults with hypertension"

    result = compare_claims(base_claim, other)

    assert result["decision"] == "INSUFFICIENT_CONTEXT"

def test_severe_vs_mild_are_incomparable(base_claim):
    base_claim["population"] = "adults with severe hypertension"
    other = base_claim.copy()
    other["population"] = "adults with mild hypertension"

    result = compare_claims(base_claim, other)

    assert result["decision"] == "INCOMPARABLE"

def test_different_doses_are_incomparable(base_claim):
    claim_a = base_claim.copy()
    claim_b = base_claim.copy()

    claim_a["intervention"] = "Drug A 10 mg"
    claim_b["intervention"] = "Drug A 20 mg"

    result = compare_claims(claim_a, claim_b)

    assert result["decision"] == "INCOMPARABLE"

def test_missing_dose_information_is_insufficient(base_claim):
    claim_a = base_claim.copy()
    claim_b = base_claim.copy()

    claim_a["intervention"] = "Drug A 10 mg"
    claim_b["intervention"] = "Drug A"

    result = compare_claims(claim_a, claim_b)

    assert result["decision"] == "INSUFFICIENT_CONTEXT"

def test_same_dose_is_comparable(base_claim):
    claim_a = base_claim.copy()
    claim_b = base_claim.copy()

    claim_a["intervention"] = "Drug A 10 mg"
    claim_b["intervention"] = "Drug A 10 mg"

    result = compare_claims(claim_a, claim_b)

    assert result["decision"] == "CONSISTENT"


def test_different_effect_measures_are_incomparable(base_claim):
    claim_a = base_claim.copy()
    claim_b = base_claim.copy()
    claim_a["effect_measure"] = "OR 0.79"
    claim_b["effect_measure"] = "HR 0.82"

    result = compare_claims(claim_a, claim_b)

    assert result["decision"] == "INCOMPARABLE"
    assert "effect measures" in " ".join(result["reasons"]).lower()


def test_different_timepoints_are_incomparable(base_claim):
    claim_a = base_claim.copy()
    claim_b = base_claim.copy()
    claim_a["timepoint"] = "90 days"
    claim_b["timepoint"] = "1 year"

    result = compare_claims(claim_a, claim_b)

    assert result["decision"] == "INCOMPARABLE"
    assert "timepoints" in " ".join(result["reasons"]).lower()


def test_us_uk_spelling_canonicalized(base_claim):
    claim_a = base_claim.copy()
    claim_b = base_claim.copy()
    claim_a["outcome"] = "ischaemic stroke"
    claim_b["outcome"] = "ischemic stroke"

    result = compare_claims(claim_a, claim_b)

    assert result["decision"] == "CONSISTENT"


def test_tesla_vs_evt_af_are_incomparable():
    tesla = {
        "intervention": "intra-arterial thrombectomy",
        "comparator": "medical management",
        "population": "patients with acute ischemic stroke with large-core infarcts",
        "outcome": "1-year safety and efficacy outcomes",
        "effect_direction": "UNCERTAIN",
    }
    evt_af = {
        "intervention": "endovascular thrombectomy with atrial fibrillation",
        "comparator": "endovascular thrombectomy without atrial fibrillation",
        "population": "patients with acute ischemic stroke",
        "outcome": "90-day mortality",
        "effect_direction": "HARMFUL",
    }

    result = compare_claims(tesla, evt_af)

    assert result["decision"] == "INCOMPARABLE"
    assert result["category"] == "INCOMPARABLE"