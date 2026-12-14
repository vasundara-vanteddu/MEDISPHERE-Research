"""Compatibility wrapper delegating claim comparison to medisphere_evidence.experimental."""

from medisphere_evidence.experimental.claim_comparator import (
    compare_claims,
    extract_dose,
    extract_effect_measure_type,
    extract_population_modifiers,
    extract_timepoint_days,
    normalize,
    population_tokens,
)

__all__ = [
    "compare_claims",
    "extract_dose",
    "extract_effect_measure_type",
    "extract_population_modifiers",
    "extract_timepoint_days",
    "normalize",
    "population_tokens",
]
