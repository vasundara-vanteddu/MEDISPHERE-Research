"""
Phase 10 regression tests for Metadata Hygiene (P2-1) and GateConfig Validity
Propagation (P2-3).
"""

import json
import math
import unittest

from medisphere_evidence import (
    EvidenceItem,
    GateConfig,
    MetadataConfig,
    MetadataExtractor,
    ReasonCode,
    ScoreNormalizationConfig,
    ScoreScale,
    StudyType,
    TriStateEvidenceGate,
    ValidityConfig,
)


class TestPhase10PublicationYearHygiene(unittest.TestCase):
    """Verify conservative publication year extraction, validation, and provenance."""

    def setUp(self) -> None:
        self.extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))

    def test_valid_historical_biomedical_years_preserved_without_narrow_cutoff(self) -> None:
        """Historical 18th/19th/mid-20th-century biomedical literature remains valid."""
        historical_years = [1753, 1798, 1848, 1895, 1928, 1953, 1967, 1979]
        for year in historical_years:
            with self.subTest(year=year):
                item = EvidenceItem(
                    source_id=f"HIST-{year}",
                    title="Historical Biomedical Study",
                    text="Clinical observations.",
                    score=1.0,
                    metadata={"publication_year": year, "study_type": "cohort"},
                )
                meta = self.extractor.extract(item)
                self.assertEqual(meta.publication_year, year)
                self.assertTrue(meta.is_year_verified)
                self.assertEqual(meta.year_validation_status, "verified")
                self.assertEqual(meta.year_source, "supplied_metadata")
                self.assertEqual(meta.extracted_year_candidate, year)
                self.assertGreaterEqual(meta.recency_weight, self.extractor.config.min_recency_weight)

    def test_text_extracted_historical_and_ahead_of_print_cues_remain_unverified(self) -> None:
        """Years extracted from text publication cues are distinguished from verified years."""
        doc_hist = {
            "pmid": "TEXT-1753",
            "title": "A Treatise of the Scurvy",
            "abstract": "Published in May 1753. Controlled clinical observations in sailors.",
        }
        meta_hist = self.extractor.extract(doc_hist)
        self.assertEqual(meta_hist.publication_year, 1753)
        self.assertEqual(meta_hist.extracted_year_candidate, 1753)
        self.assertFalse(meta_hist.is_year_verified)
        self.assertEqual(meta_hist.year_source, "rule_based_text_cue")
        self.assertEqual(meta_hist.year_validation_status, "text_extracted_unverified")

        doc_epub = {
            "pmid": "TEXT-NEXT",
            "title": "Forthcoming Clinical Trial",
            "abstract": "Published online in 2027. Randomized controlled trial.",
        }
        meta_epub = self.extractor.extract(doc_epub)
        self.assertEqual(meta_epub.publication_year, 2027)
        self.assertFalse(meta_epub.is_year_verified)
        self.assertEqual(meta_epub.year_validation_status, "text_extracted_unverified")

    def test_clearly_implausible_years_rejected_without_fallback_or_guessing(self) -> None:
        """Implausible years remain None/unverified, keep unknown recency, and do not fall back to text cues."""
        implausible_values = [9999, 3000, 2099, 1400, 999, 24, 0, -2020, "9999", 9999.0]
        for raw_year in implausible_values:
            with self.subTest(raw_year=raw_year):
                item = EvidenceItem(
                    source_id=f"BAD-{raw_year}",
                    title="Trial 2024",
                    text="Published in 2024. Randomized controlled trial in adults.",
                    score=8.5,
                    metadata={"year": raw_year, "study_type": "rct"},
                )
                meta = self.extractor.extract(item)
                self.assertIsNone(meta.publication_year)
                self.assertFalse(meta.is_year_verified)
                self.assertEqual(meta.year_validation_status, "implausible")
                self.assertEqual(meta.recency_weight, self.extractor.config.unknown_recency_weight)
                self.assertEqual(meta.raw_publication_year, raw_year)
                self.assertEqual(meta.extracted_year_candidate, int(raw_year))
                self.assertIn("outside plausible range", (meta.year_validation_note or "").lower())
                json.dumps(meta.to_dict(), allow_nan=False)

    def test_direct_recency_weight_rejects_implausible_and_boolean_years(self) -> None:
        """Direct calls to compute_recency_weight reject implausible or non-integer years safely."""
        unknown_w = self.extractor.config.unknown_recency_weight
        self.assertEqual(self.extractor.compute_recency_weight(9999), unknown_w)
        self.assertEqual(self.extractor.compute_recency_weight(-100), unknown_w)
        self.assertEqual(self.extractor.compute_recency_weight(True), unknown_w)  # type: ignore[arg-type]

    def test_missing_malformed_and_ambiguous_years_remain_unverified(self) -> None:
        """Missing, malformed, conflicting, or ambiguous years are never coerced into verified dates."""
        missing_cases = [
            ("MISSING-NONE", {"year": None}, "missing"),
            ("MISSING-EMPTY", {"year": "   "}, "missing"),
            ("MISSING-UNKNOWN", {"year": "unknown"}, "missing"),
        ]
        for sid, meta_payload, expected_status in missing_cases:
            with self.subTest(sid=sid):
                # Without explicit text publication cue, missing year stays None and unverified
                item = EvidenceItem(
                    source_id=sid,
                    title="Clinical Study",
                    text="Prospective cohort study analyzing patient outcomes.",
                    score=7.0,
                    metadata=meta_payload,
                )
                meta = self.extractor.extract(item)
                self.assertIsNone(meta.publication_year)
                self.assertFalse(meta.is_year_verified)
                self.assertEqual(meta.year_validation_status, expected_status)
                self.assertEqual(meta.recency_weight, self.extractor.config.unknown_recency_weight)
                json.dumps(meta.to_dict(), allow_nan=False)

                # Even with an explicit text cue fallback, year remains unverified
                item_with_cue = EvidenceItem(
                    source_id=f"{sid}-CUE",
                    title="Clinical Study",
                    text="Published in 2024. Prospective cohort study.",
                    score=7.0,
                    metadata=meta_payload,
                )
                meta_cue = self.extractor.extract(item_with_cue)
                self.assertEqual(meta_cue.publication_year, 2024)
                self.assertFalse(meta_cue.is_year_verified)
                self.assertEqual(meta_cue.year_validation_status, "text_extracted_unverified")

        invalid_cases = [
            ("MALFORMED-BOOL-T", {"year": True}, "malformed"),
            ("MALFORMED-BOOL-F", {"year": False}, "malformed"),
            ("MALFORMED-NAN", {"year": float("nan")}, "malformed"),
            ("MALFORMED-INF", {"year": float("inf")}, "malformed"),
            ("MALFORMED-FLOAT", {"year": 2024.5}, "malformed"),
            ("MALFORMED-STR", {"year": "not-a-year"}, "malformed"),
            ("AMBIGUOUS-RANGE", {"year": "2020-2024"}, "ambiguous"),
            ("AMBIGUOUS-SLASH", {"year": "2021/2022"}, "ambiguous"),
            ("AMBIGUOUS-CIRCA", {"year": "circa 2020"}, "ambiguous"),
            ("AMBIGUOUS-CONFLICT", {"publication_year": 2020, "year": 2024}, "ambiguous"),
        ]
        for sid, meta_payload, expected_status in invalid_cases:
            with self.subTest(sid=sid):
                item = EvidenceItem(
                    source_id=sid,
                    title="Clinical Study",
                    text="Published in 2024. Prospective cohort study.",
                    score=7.0,
                    metadata=meta_payload,
                )
                meta = self.extractor.extract(item)
                self.assertIsNone(meta.publication_year)
                self.assertFalse(meta.is_year_verified)
                self.assertEqual(meta.year_validation_status, expected_status)
                self.assertEqual(meta.recency_weight, self.extractor.config.unknown_recency_weight)
                serialized = json.dumps(meta.to_dict(), allow_nan=False)
                self.assertIsInstance(serialized, str)

    def test_conflicting_text_publication_cues_marked_ambiguous(self) -> None:
        """Conflicting publication/copyright years in text yield None rather than picking arbitrarily."""
        doc = {
            "pmid": "TEXT-CONFLICT",
            "title": "Study Title",
            "abstract": "Published in 2020. Copyright 2024 by Medical Press.",
        }
        meta = self.extractor.extract(doc)
        self.assertIsNone(meta.publication_year)
        self.assertFalse(meta.is_year_verified)
        self.assertEqual(meta.year_validation_status, "ambiguous")
        self.assertEqual(meta.raw_publication_year, [2020, 2024])

    def test_abstract_study_and_reference_years_not_mistaken_for_publication_year(self) -> None:
        """Study enrollment windows, guidelines, and references inside abstracts are not treated as pub year."""
        abstracts = [
            "Between 2015 and 2019, we enrolled 420 adult patients across three hospitals.",
            "Therapy followed the 2018 AHA/ACC clinical practice guidelines.",
            "As previously published in 2016 (Smith et al., Lancet 2016; 387:100-110), risk declined.",
            "Patients were followed from 2010 through 2022 in a retrospective registry.",
            "In 1918, pandemic influenza caused substantial cardiopulmonary mortality.",
        ]
        for idx, abstract in enumerate(abstracts):
            with self.subTest(idx=idx):
                meta = self.extractor.extract(
                    {
                        "pmid": f"ABS-{idx}",
                        "title": "Clinical Cohort Evaluation",
                        "abstract": abstract,
                    }
                )
                self.assertIsNone(meta.publication_year)
                self.assertFalse(meta.is_year_verified)
                self.assertEqual(meta.year_validation_status, "missing")
                self.assertEqual(meta.recency_weight, self.extractor.config.unknown_recency_weight)

    def test_untrusted_cache_source_year_remains_unverified(self) -> None:
        """Cached non-eSummary records keep publication_year unverified even when year is plausible."""
        extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))
        extractor.cache = {
            "CACHED-OFFLINE": {
                "publication_year": 2023,
                "publication_type": StudyType.RCT.value,
                "source": "offline_rule_based",
            }
        }
        meta = extractor.extract(
            EvidenceItem(
                source_id="CACHED-OFFLINE",
                title="Trial",
                text="Randomized controlled trial in adults.",
                score=8.0,
            )
        )
        self.assertEqual(meta.publication_year, 2023)
        self.assertFalse(meta.is_year_verified)
        self.assertEqual(meta.year_validation_status, "unverified_cache_source")

    def test_gate_records_unknown_year_and_json_safe_diagnostics_for_implausible_year(self) -> None:
        """Implausible year in gate evaluation sets UNKNOWN_PUBLICATION_YEAR and JSON-safe diagnostics."""
        gate = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.NORMALIZED),
                validity=ValidityConfig(unknown_recency_weight=0.10, reference_year=2026),
            )
        )
        res = gate.evaluate(
            "What is the mechanism of lipid signaling?",
            [
                EvidenceItem(
                    source_id="FUT-9999",
                    title="Lipid Review",
                    text="Comprehensive review of cellular lipid metabolism.",
                    score=0.90,
                    metadata={"year": 9999, "study_type": "review"},
                )
            ],
        )
        doc_meta = res.eligibility_records[0]["validity_result"]
        self.assertIsNone(doc_meta["publication_year"])
        self.assertFalse(doc_meta["is_year_verified"])
        self.assertEqual(doc_meta["year_validation_status"], "implausible")
        self.assertIn("FUT-9999", res.uncertainty.unknown_year_sources)
        self.assertIn(ReasonCode.UNKNOWN_PUBLICATION_YEAR, res.reason_codes)
        self.assertEqual(doc_meta["validity_weight"], round(0.60 * 0.10, 3))
        json.dumps(res.to_dict(), allow_nan=False)


class TestPhase10GateConfigValidityPropagation(unittest.TestCase):
    """Verify GateConfig.validity propagation and custom extractor precedence."""

    def test_gate_config_validity_reaches_default_extractor_and_affects_evaluation(self) -> None:
        """All GateConfig.validity parameters reach default MetadataExtractor and drive weights."""
        caller_weights = dict(MetadataConfig().type_weights)
        caller_weights[StudyType.REVIEW.value] = 0.80
        custom_validity = ValidityConfig(
            type_weights=caller_weights,
            recency_decay=0.10,
            min_recency_weight=0.25,
            unknown_recency_weight=0.15,
            reference_year=2020,
            retracted_weight_penalty=0.05,
            prefer_explicit_metadata=False,
            min_valid_year=1800,
            max_valid_year=2025,
        )
        gate_cfg = GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.NORMALIZED),
            validity=custom_validity,
        )
        gate = TriStateEvidenceGate(config=gate_cfg)
        cfg = gate.metadata_extractor.config

        self.assertEqual(cfg.type_weights[StudyType.REVIEW.value], 0.80)
        self.assertEqual(cfg.recency_decay, 0.10)
        self.assertEqual(cfg.min_recency_weight, 0.25)
        self.assertEqual(cfg.unknown_recency_weight, 0.15)
        self.assertEqual(cfg.effective_reference_year(), 2020)
        self.assertEqual(cfg.retracted_weight_penalty, 0.05)
        self.assertFalse(cfg.prefer_explicit_metadata)
        self.assertEqual(cfg.effective_min_valid_year(), 1800)
        self.assertEqual(cfg.effective_max_valid_year(), 2025)

        # Runtime check: unknown year uses custom unknown_recency_weight=0.15 and Review weight=0.80 -> 0.12
        res = gate.evaluate(
            "What is cellular insulin signaling?",
            [
                EvidenceItem(
                    source_id="UNK-1",
                    title="Insulin Review",
                    text="Comprehensive review.",
                    score=0.90,
                    metadata={"study_type": "review"},
                )
            ],
        )
        self.assertAlmostEqual(res.eligibility_records[0]["validity_result"]["validity_weight"], 0.12, places=3)

        # Runtime check: min_valid_year / max_valid_year enforced via default extractor
        too_old = gate.metadata_extractor.extract(
            EvidenceItem(source_id="OLD-1790", title="S", text="T", score=0.9, metadata={"year": 1790})
        )
        self.assertIsNone(too_old.publication_year)
        self.assertFalse(too_old.is_year_verified)
        self.assertEqual(too_old.year_validation_status, "implausible")

    def test_custom_metadata_extractor_and_validator_take_precedence_unchanged(self) -> None:
        """Explicit metadata_extractor or metadata_validator is never overwritten or mutated."""
        gate_cfg = GateConfig(
            validity=ValidityConfig(
                unknown_recency_weight=0.10,
                reference_year=2020,
            )
        )
        custom_ext = MetadataExtractor(
            config=MetadataConfig(
                unknown_recency_weight=0.45,
                reference_year=2026,
            )
        )
        gate_via_ext = TriStateEvidenceGate(config=gate_cfg, metadata_extractor=custom_ext)
        self.assertIs(gate_via_ext.metadata_extractor, custom_ext)
        self.assertEqual(gate_via_ext.metadata_extractor.config.unknown_recency_weight, 0.45)
        self.assertEqual(gate_via_ext.metadata_extractor.config.effective_reference_year(), 2026)

        class CustomDuckValidator:
            def extract(self, doc):
                return MetadataExtractor().extract(doc)

        duck = CustomDuckValidator()
        gate_via_val = TriStateEvidenceGate(config=gate_cfg, metadata_validator=duck)
        self.assertIs(gate_via_val.metadata_extractor, duck)

    def test_no_unintended_mutation_of_caller_owned_config(self) -> None:
        """Constructing gate or mutating extractor config never mutates caller-owned ValidityConfig."""
        caller_weights = {StudyType.RCT.value: 0.92, StudyType.UNKNOWN.value: 0.50}
        caller_validity = ValidityConfig(
            type_weights=caller_weights,
            unknown_recency_weight=0.22,
            reference_year=2022,
        )
        gate_cfg = GateConfig(validity=caller_validity)
        gate = TriStateEvidenceGate(config=gate_cfg)

        self.assertIsNot(gate.metadata_extractor.config.type_weights, caller_weights)
        gate.metadata_extractor.config.type_weights[StudyType.RCT.value] = 0.11
        gate.metadata_extractor.config.unknown_recency_weight = 0.99

        self.assertEqual(caller_weights[StudyType.RCT.value], 0.92)
        self.assertEqual(caller_validity.type_weights[StudyType.RCT.value], 0.92)
        self.assertEqual(caller_validity.unknown_recency_weight, 0.22)
        self.assertEqual(caller_validity.reference_year, 2022)


if __name__ == "__main__":
    unittest.main(verbosity=2)
