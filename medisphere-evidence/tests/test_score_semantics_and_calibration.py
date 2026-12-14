"""
Phase 2 Tests: Score-Scale Semantics, Calibration Contracts, and Risk-Aware Authorization.
"""

import json
import math
import unittest

from medisphere_evidence import (
    BUILTIN_SCORE_SCALE_SEMANTICS,
    CalibrationProvenance,
    EvidenceItem,
    GateConfig,
    GateDecision,
    MetadataConfig,
    MetadataExtractor,
    NormalizedScore,
    ReasonCode,
    RiskLevel,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    ScoreValidationStatus,
    TriStateEvidenceGate,
    get_score_scale_semantics,
    normalize_retrieval_score_checked,
)


def _human_rct_pair(score1: float, score2: float, scale: str = None):
    d1 = EvidenceItem(
        source_id="RCT-1",
        title="SGLT2 Randomized Controlled Trial 1",
        text="In this randomized controlled trial of adult heart failure patients, treatment significantly reduced events.",
        score=score1,
        score_scale=scale,
        metadata={"year": 2024, "study_type": "randomized_controlled_trial"},
    )
    d2 = EvidenceItem(
        source_id="RCT-2",
        title="SGLT2 Randomized Controlled Trial 2",
        text="Multicenter randomized controlled trial in adults confirmed clinical benefit.",
        score=score2,
        score_scale=scale,
        metadata={"year": 2024, "study_type": "randomized_controlled_trial"},
    )
    return [d1, d2]


def _calibrated_contract(scale_name: str, *, allows_high_risk=None, normalizer=None, dmin=None, dmax=None):
    return ScoreContract(
        contract_id=f"calibrated-{scale_name}-v1",
        scale_name=scale_name,
        normalization_method="temperature_scaled_calibration",
        domain_min=dmin,
        domain_max=dmax,
        is_bounded=(dmin is not None and dmax is not None),
        is_calibrated=True,
        calibration_provenance=CalibrationProvenance(
            method="temperature_scaling",
            calibration_dataset="pubmed-heldout-validation-2025",
            validation_reference="internal-calibration-report-v1",
            calibrated_at="2026-01-15",
            ece=0.041,
        ),
        allows_high_risk=allows_high_risk,
        normalizer=normalizer,
    )


class TestScoreScaleSemantics(unittest.TestCase):
    def test_builtin_semantics_registry_and_defaults(self):
        expected_scales = {
            ScoreScale.CROSS_ENCODER_LOGIT.value,
            ScoreScale.COSINE_SIMILARITY.value,
            ScoreScale.BM25.value,
            ScoreScale.NORMALIZED.value,
            ScoreScale.RAW_UNCALIBRATED.value,
        }
        self.assertEqual(set(BUILTIN_SCORE_SCALE_SEMANTICS.keys()), expected_scales)

        for scale_name, sem in BUILTIN_SCORE_SCALE_SEMANTICS.items():
            self.assertFalse(sem.is_calibrated_by_default, f"{scale_name} must not default to calibrated")
            self.assertFalse(sem.allows_high_risk_by_default, f"{scale_name} must not allow HIGH risk by default")
            if scale_name == ScoreScale.RAW_UNCALIBRATED.value:
                self.assertFalse(sem.normalization_applicable)
            else:
                self.assertTrue(sem.normalization_applicable)
            self.assertTrue(sem.assumptions)

        self.assertTrue(BUILTIN_SCORE_SCALE_SEMANTICS["cosine_similarity"].is_bounded)
        self.assertEqual(BUILTIN_SCORE_SCALE_SEMANTICS["cosine_similarity"].domain_min, -1.0)
        self.assertEqual(BUILTIN_SCORE_SCALE_SEMANTICS["cosine_similarity"].domain_max, 1.0)
        self.assertFalse(BUILTIN_SCORE_SCALE_SEMANTICS["bm25"].is_bounded)
        self.assertFalse(BUILTIN_SCORE_SCALE_SEMANTICS["cross_encoder_logit"].is_bounded)

    def test_unknown_empty_and_malformed_scales_fail_safely(self):
        for bad_scale in ("unknown_vendor_metric", "mystery", "", "   ", "null", 123, True):
            self.assertIsNone(get_score_scale_semantics(bad_scale))
            ns = normalize_retrieval_score_checked(0.88, scale_override=bad_scale)
            self.assertFalse(ns.is_valid)
            self.assertEqual(ns.status, ScoreValidationStatus.UNKNOWN_SCALE)
            self.assertEqual(ns.normalized_score, 0.0)
            self.assertFalse(ns.is_calibrated_probability)
            json.dumps(ns.to_dict(), allow_nan=False)

    def test_normalized_score_out_of_unit_interval_to_dict_never_clamps(self):
        for bad_norm in (1.5, -0.25, float("nan"), float("inf"), True):
            ns = NormalizedScore(
                raw_score=0.5,
                normalized_score=bad_norm,  # type: ignore[arg-type]
                scale="normalized",
                is_calibrated_probability=True,
                is_valid=True,
                status=ScoreValidationStatus.OK,
            )
            d = ns.to_dict()
            self.assertEqual(d["normalized_score"], 0.0)
            self.assertFalse(d["is_valid"])
            self.assertFalse(d["is_calibrated_probability"])
            json.dumps(d, allow_nan=False)


class TestScoreContractValidation(unittest.TestCase):
    def test_valid_calibrated_contract_passes_structural_check_but_not_empirical_claim(self):
        c = _calibrated_contract("cross_encoder_logit")
        self.assertEqual(c.validate(), [])
        self.assertTrue(c.is_valid())
        self.assertTrue(c.effective_allows_high_risk)
        self.assertFalse(c.is_empirically_verified_by_toolkit)
        d = c.to_dict()
        self.assertFalse(d["is_empirically_verified_by_toolkit"])
        json.dumps(d, allow_nan=False)

    def test_contract_rejects_missing_or_contradictory_declarations(self):
        # Missing provenance for calibrated claim
        bare_calibrated = ScoreContract(
            scale_name="cross_encoder_logit",
            normalization_method="sigmoid",
            is_calibrated=True,
            calibration_provenance=None,
        )
        self.assertTrue(bare_calibrated.validate())
        self.assertFalse(bare_calibrated.is_valid())

        # Contradictory: allows_high_risk=True when is_calibrated=False
        uncal_high = ScoreContract(
            scale_name="cosine_similarity",
            normalization_method="cosine_clamped",
            is_calibrated=False,
            allows_high_risk=True,
        )
        self.assertTrue(uncal_high.validate())

        # Contradictory: raw_uncalibrated cannot claim calibrated
        raw_cal = ScoreContract(
            scale_name="raw_uncalibrated",
            normalization_method="passthrough",
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(
                method="platt_scaling",
                calibration_dataset="ds-1",
            ),
        )
        self.assertTrue(raw_cal.validate())

        # Invalid CalibrationProvenance method / ECE / missing dataset
        bad_prov = ScoreContract(
            scale_name="bm25",
            normalization_method="isotonic",
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(
                method="heuristic",
                calibration_dataset="",
                ece=1.4,
            ),
        )
        errs = bad_prov.validate()
        self.assertGreaterEqual(len(errs), 3)

        # Out-of-domain cosine bounds in contract
        bad_cos = ScoreContract(
            scale_name="cosine_similarity",
            normalization_method="cosine",
            domain_min=-2.0,
            domain_max=2.0,
            is_bounded=True,
        )
        self.assertTrue(bad_cos.validate())

        # Bounded contradiction
        bad_bounds = ScoreContract(
            scale_name="bm25",
            normalization_method="sat",
            domain_min=0.0,
            domain_max=10.0,
            is_bounded=False,
        )
        self.assertTrue(bad_bounds.validate())


class TestRiskAwareScoreAuthorizationMatrix(unittest.TestCase):
    def setUp(self):
        self.extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))
        self.high_query = "Emergency treatment protocol for acute myocardial infarction"
        self.medium_query = "What are the clinical benefits of SGLT2 inhibitors in heart failure?"
        self.low_query = "What is the cellular pathophysiology of atherosclerosis?"

    def test_high_risk_uncalibrated_scales_never_authorize_answer(self):
        # Recognized uncalibrated scales enter verified evidence but are blocked before ANSWER
        scale_scores = [
            (ScoreScale.CROSS_ENCODER_LOGIT, (11.5, 11.2), None),
            (ScoreScale.COSINE_SIMILARITY, (0.91, 0.89), None),
            (ScoreScale.BM25, (35.0, 31.0), None),
            (ScoreScale.NORMALIZED, (0.92, 0.88), None),
        ]
        for scale, (s1, s2), _ in scale_scores:
            gate = TriStateEvidenceGate(
                metadata_validator=self.extractor,
                config=GateConfig(score_normalization=ScoreNormalizationConfig(scale=scale)),
            )
            res = gate.evaluate(self.high_query, _human_rct_pair(s1, s2))
            self.assertEqual(res.risk_level, RiskLevel.HIGH)
            self.assertEqual(res.decision, GateDecision.ABSTAIN, f"{scale} must ABSTAIN on HIGH risk without contract")
            self.assertIn(ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED, res.reason_codes)
            self.assertIn(ReasonCode.MISSING_CALIBRATION_CONTRACT, res.reason_codes)
            self.assertIn(ReasonCode.UNCALIBRATED_SCORE_SCALE, res.reason_codes)
            self.assertNotIn(ReasonCode.SUFFICIENT_VERIFIED_EVIDENCE, res.reason_codes)
            self.assertTrue(res.uncertainty.high_risk_score_authorization_blocked)
            self.assertEqual(sorted(res.uncertainty.missing_calibration_sources), ["RCT-1", "RCT-2"])
            self.assertIn("high_risk_score_authorization", [st.stage for st in res.trace])
            json.dumps(res.to_dict(), allow_nan=False)

        # RAW_UNCALIBRATED without a normalizer is quarantined before quorum
        raw_gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(score_normalization=ScoreNormalizationConfig(scale=ScoreScale.RAW_UNCALIBRATED)),
        )
        raw_res = raw_gate.evaluate(self.high_query, _human_rct_pair(0.85, 0.82))
        self.assertEqual(raw_res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(raw_res.verified_evidence), 0)
        self.assertIn(ReasonCode.UNKNOWN_SCORE_SCALE, raw_res.reason_codes)
        self.assertIn(ReasonCode.UNCALIBRATED_SCORE_SCALE, raw_res.reason_codes)

    def test_medium_and_low_risk_allow_known_uncalibrated_scales_with_uncertainty(self):
        for scale, (s1, s2) in [
            (ScoreScale.CROSS_ENCODER_LOGIT, (11.5, 11.2)),
            (ScoreScale.COSINE_SIMILARITY, (0.91, 0.89)),
            (ScoreScale.BM25, (35.0, 31.0)),
            (ScoreScale.NORMALIZED, (0.92, 0.88)),
        ]:
            gate = TriStateEvidenceGate(
                metadata_validator=self.extractor,
                config=GateConfig(score_normalization=ScoreNormalizationConfig(scale=scale)),
            )
            for query in (self.medium_query, self.low_query):
                res = gate.evaluate(query, _human_rct_pair(s1, s2))
                self.assertEqual(res.decision, GateDecision.ANSWER, f"{scale} failed on {query}")
                self.assertIn(ReasonCode.UNCALIBRATED_SCORE_SCALE, res.reason_codes)
                self.assertFalse(res.uncertainty.high_risk_score_authorization_blocked)

        # RAW_UNCALIBRATED without custom normalizer fails closed even on MEDIUM/LOW
        raw_gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(score_normalization=ScoreNormalizationConfig(scale=ScoreScale.RAW_UNCALIBRATED)),
        )
        for query in (self.medium_query, self.low_query):
            raw_res = raw_gate.evaluate(query, _human_rct_pair(0.85, 0.82))
            self.assertEqual(raw_res.decision, GateDecision.ABSTAIN)
            self.assertEqual(len(raw_res.verified_evidence), 0)
            self.assertIn(ReasonCode.UNKNOWN_SCORE_SCALE, raw_res.reason_codes)

    def test_unknown_scale_rejected_at_all_risk_tiers(self):
        gate = TriStateEvidenceGate(metadata_validator=self.extractor)
        docs = _human_rct_pair(0.95, 0.92, scale="unknown_vendor_score")
        for query in (self.high_query, self.medium_query, self.low_query):
            res = gate.evaluate(query, docs)
            self.assertEqual(res.decision, GateDecision.ABSTAIN)
            self.assertEqual(len(res.verified_evidence), 0)
            self.assertEqual(len(res.quarantined_evidence), 2)
            self.assertIn(ReasonCode.UNKNOWN_SCORE_SCALE, res.reason_codes)
            self.assertEqual(sorted(res.uncertainty.unknown_score_scale_sources), ["RCT-1", "RCT-2"])

    def test_bare_is_calibrated_probability_without_contract_cannot_authorize_high_risk(self):
        class SpoofCalibratedNormalizer:
            def normalize(self, raw_score, item=None):
                return NormalizedScore(
                    raw_score=raw_score,
                    normalized_score=0.95,
                    scale="spoofed_scale",
                    is_calibrated_probability=True,
                    method="self_asserted",
                )

        gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            score_normalizer=SpoofCalibratedNormalizer(),
        )
        res = gate.evaluate(self.high_query, _human_rct_pair(0.95, 0.92))
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.MISSING_CALIBRATION_CONTRACT, res.reason_codes)
        self.assertIn(ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED, res.reason_codes)
        self.assertTrue(res.uncertainty.high_risk_score_authorization_blocked)
        for v in res.verified_evidence:
            self.assertFalse(v["score_normalization"]["is_calibrated_probability"])

    def test_validated_calibrated_contract_authorizes_high_risk_when_criteria_met(self):
        contract = _calibrated_contract(ScoreScale.COSINE_SIMILARITY.value, dmin=-1.0, dmax=1.0)
        gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=contract,
            ),
        )
        res = gate.evaluate(self.high_query, _human_rct_pair(0.91, 0.88))
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertIn(ReasonCode.VALIDATED_CALIBRATION_CONTRACT_ACCEPTED, res.reason_codes)
        self.assertNotIn(ReasonCode.UNCALIBRATED_SCORE_SCALE, res.reason_codes)
        self.assertFalse(res.uncertainty.high_risk_score_authorization_blocked)
        self.assertEqual(res.uncertainty.calibrated_contract_id, contract.contract_id)
        self.assertEqual(res.uncertainty.calibration_method, "temperature_scaling")
        self.assertIsNotNone(res.uncertainty.calibration_provenance)
        json.dumps(res.to_dict(), allow_nan=False)

    def test_calibrated_contract_with_allows_high_risk_false_blocks_high_risk(self):
        contract = _calibrated_contract(ScoreScale.COSINE_SIMILARITY.value, allows_high_risk=False)
        gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=contract,
            ),
        )
        res = gate.evaluate(self.high_query, _human_rct_pair(0.91, 0.88))
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED, res.reason_codes)

    def test_mixed_calibrated_and_uncalibrated_items_block_high_risk(self):
        contract = _calibrated_contract(ScoreScale.COSINE_SIMILARITY.value, dmin=-1.0, dmax=1.0)
        gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=contract,
            ),
        )
        d_cal = EvidenceItem(
            source_id="CAL-1",
            title="SGLT2 RCT 1",
            text="Randomized controlled trial in adults showed survival benefit.",
            score=0.91,
            score_scale="cosine_similarity",
            metadata={"year": 2024, "study_type": "rct"},
        )
        # Recognized uncalibrated second item (bm25) passes into verified_candidates yet fails HIGH calibration check
        d_uncal_bm25 = EvidenceItem(
            source_id="UNCAL-BM25",
            title="SGLT2 RCT 2",
            text="Randomized controlled trial in adults showed survival benefit.",
            score=25.0,
            score_scale="bm25",
            metadata={"year": 2024, "study_type": "rct"},
        )
        res_bm25 = gate.evaluate(self.high_query, [d_cal, d_uncal_bm25])
        self.assertEqual(res_bm25.decision, GateDecision.ABSTAIN)
        self.assertEqual(res_bm25.uncertainty.missing_calibration_sources, ["UNCAL-BM25"])
        self.assertEqual(res_bm25.uncertainty.calibrated_sources, ["CAL-1"])
        self.assertEqual(res_bm25.uncertainty.calibrated_contract_id, contract.contract_id)
        self.assertIn(ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED, res_bm25.reason_codes)

        # Unstandardized raw_uncalibrated second item is quarantined before quorum
        d_raw = EvidenceItem(
            source_id="UNCAL-RAW",
            title="SGLT2 RCT 2",
            text="Randomized controlled trial in adults showed survival benefit.",
            score=0.88,
            score_scale="raw_uncalibrated",
            metadata={"year": 2024, "study_type": "rct"},
        )
        res_raw = gate.evaluate(self.high_query, [d_cal, d_raw])
        self.assertEqual(res_raw.decision, GateDecision.ABSTAIN)
        self.assertEqual(res_raw.uncertainty.unknown_score_scale_sources, ["UNCAL-RAW"])
        self.assertEqual(res_raw.uncertainty.calibrated_sources, ["CAL-1"])
        self.assertIn(ReasonCode.INSUFFICIENT_QUORUM, res_raw.reason_codes)

    def test_invalid_score_contract_fails_closed_at_all_risk_levels(self):
        bad_contract = ScoreContract(
            scale_name="cross_encoder_logit",
            normalization_method="sigmoid",
            is_calibrated=True,
            calibration_provenance=None,
        )
        gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(score_contract=bad_contract),
        )
        for query in (self.high_query, self.medium_query, self.low_query):
            res = gate.evaluate(query, _human_rct_pair(11.0, 10.5))
            self.assertEqual(res.decision, GateDecision.ABSTAIN)
            self.assertIn(ReasonCode.INVALID_SCORE_CONTRACT, res.reason_codes)
            self.assertTrue(res.uncertainty.invalid_score_contract)
            self.assertGreater(len(res.uncertainty.score_contract_errors), 0)
            self.assertEqual(res.cumulative_validity, 0.0)
            json.dumps(res.to_dict(), allow_nan=False)

    def test_explicit_high_risk_opt_in_overrides_preserve_uncalibrated_warning(self):
        for cfg in (
            GateConfig(allow_uncalibrated_high_risk=True),
            GateConfig(legacy_compatibility_mode=True),
        ):
            gate = TriStateEvidenceGate(metadata_validator=self.extractor, config=cfg)
            res = gate.evaluate(self.high_query, _human_rct_pair(11.5, 11.2))
            self.assertEqual(res.decision, GateDecision.ANSWER)
            self.assertIn(ReasonCode.UNCALIBRATED_SCORE_SCALE, res.reason_codes)
            self.assertFalse(res.uncertainty.high_risk_score_authorization_blocked)


class TestPhase2AuditCorrections(unittest.TestCase):
    """Deterministic regressions for P1 #1, P1 #2, P2 #3, P2 #4, and P2 #5."""

    def setUp(self):
        self.extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))
        self.high_query = "Emergency treatment protocol for acute myocardial infarction"
        self.medium_query = "What are the clinical benefits of SGLT2 inhibitors in heart failure?"
        self.low_query = "What is the cellular pathophysiology of atherosclerosis?"

    def test_p1_custom_calibrated_contract_without_normalizer_rejected(self):
        custom_no_norm = _calibrated_contract("my_vendor_scale", normalizer=None)
        errs = custom_no_norm.validate()
        self.assertTrue(any("callable normalizer" in e for e in errs))
        self.assertFalse(custom_no_norm.is_valid())

        # Direct normalization check never falls back to _sigmoid / passthrough
        ns = normalize_retrieval_score_checked(
            100.0,
            scale_override="my_vendor_scale",
            score_contract=custom_no_norm,
        )
        self.assertFalse(ns.is_valid)
        self.assertFalse(ns.is_calibrated_probability)
        self.assertEqual(ns.normalized_score, 0.0)
        self.assertEqual(ns.status, ScoreValidationStatus.INVALID_SCORE_CONTRACT)

        # Gate fails closed instead of authorizing HIGH-risk ANSWER
        gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(score_contract=custom_no_norm),
        )
        res = gate.evaluate(self.high_query, _human_rct_pair(100.0, 100.0, scale="my_vendor_scale"))
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.INVALID_SCORE_CONTRACT, res.reason_codes)
        self.assertIsNone(res.uncertainty.calibrated_contract_id)
        json.dumps(res.to_dict(), allow_nan=False)

    def test_p1_custom_calibrated_contract_with_callable_normalizer_works_and_takes_precedence(self):
        # Contract-declared normalizer must govern runtime evaluation
        contract = _calibrated_contract(
            "my_vendor_scale",
            normalizer=lambda raw: 1.0 / (1.0 + math.exp(-0.5 * (raw - 5.0))),
        )
        self.assertEqual(contract.validate(), [])

        class CompetingNormalizer:
            def normalize(self, raw_score, item=None):
                return 0.1  # Would fail relevance threshold if mistakenly used

        gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(score_contract=contract),
            score_normalizer=CompetingNormalizer(),
        )
        res = gate.evaluate(self.high_query, _human_rct_pair(10.0, 9.5, scale="my_vendor_scale"))
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertIn(ReasonCode.VALIDATED_CALIBRATION_CONTRACT_ACCEPTED, res.reason_codes)
        self.assertEqual(res.uncertainty.calibrated_contract_id, contract.contract_id)
        self.assertEqual(res.uncertainty.calibrated_sources, ["RCT-1", "RCT-2"])

    def test_p1_transformation_failures_and_exceptions_fail_closed(self):
        def boom(_s):
            raise RuntimeError("boom")

        bad_outputs = [
            boom,
            lambda _s: float("nan"),
            lambda _s: float("inf"),
            lambda _s: True,
            lambda _s: False,
            lambda _s: 1.5,
            lambda _s: -0.1,
        ]
        for fn in bad_outputs:
            contract = _calibrated_contract("failing_scale", normalizer=fn)
            gate = TriStateEvidenceGate(
                metadata_validator=self.extractor,
                config=GateConfig(score_contract=contract),
            )
            res = gate.evaluate(self.high_query, _human_rct_pair(5.0, 5.0, scale="failing_scale"))
            self.assertEqual(res.decision, GateDecision.ABSTAIN)
            self.assertEqual(len(res.verified_evidence), 0)
            self.assertEqual(len(res.quarantined_evidence), 2)
            self.assertIsNone(res.uncertainty.calibrated_contract_id)
            json.dumps(res.to_dict(), allow_nan=False)

    def test_p1_normalized_scale_rejects_out_of_domain_without_clamping(self):
        # Boundaries [0.0, 1.0] preserved
        for boundary in (0.0, 1.0):
            ns = normalize_retrieval_score_checked(boundary, scale_override="normalized")
            self.assertTrue(ns.is_valid)
            self.assertEqual(ns.status, ScoreValidationStatus.OK)
            self.assertEqual(ns.normalized_score, boundary)

        # Out-of-domain values rejected rather than clamped
        for bad_val in (1.5, 2.5, 99.0, -0.01, -0.5):
            ns = normalize_retrieval_score_checked(bad_val, scale_override="normalized")
            self.assertFalse(ns.is_valid)
            self.assertEqual(ns.status, ScoreValidationStatus.OUT_OF_DOMAIN)
            self.assertEqual(ns.normalized_score, 0.0)
            self.assertFalse(ns.is_calibrated_probability)

        # Out-of-domain NORMALIZED cannot authorize even MEDIUM/LOW answers
        norm_gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(score_normalization=ScoreNormalizationConfig(scale=ScoreScale.NORMALIZED)),
        )
        for q in (self.medium_query, self.low_query):
            res = norm_gate.evaluate(q, _human_rct_pair(99.0, 2.5))
            self.assertEqual(res.decision, GateDecision.ABSTAIN)
            self.assertEqual(len(res.verified_evidence), 0)
            self.assertEqual(len(res.quarantined_evidence), 2)
            self.assertIn(ReasonCode.OUT_OF_DOMAIN_SCORE, res.reason_codes)

        # Custom min_raw_score/max_raw_score rejects outside custom bounds
        custom_cfg = ScoreNormalizationConfig(scale=ScoreScale.NORMALIZED, min_raw_score=10.0, max_raw_score=20.0)
        self.assertEqual(normalize_retrieval_score_checked(15.0, config=custom_cfg).normalized_score, 0.5)
        self.assertEqual(normalize_retrieval_score_checked(25.0, config=custom_cfg).status, ScoreValidationStatus.OUT_OF_DOMAIN)
        self.assertEqual(normalize_retrieval_score_checked(9.9, config=custom_cfg).status, ScoreValidationStatus.OUT_OF_DOMAIN)

    def test_p2_normalizer_callability_validation(self):
        for bad_norm in ("not_a_fn", 123, {"k": "v"}):
            c = ScoreContract(
                scale_name="my_scale",
                normalization_method="custom",
                is_calibrated=True,
                calibration_provenance=CalibrationProvenance(method="platt_scaling", calibration_dataset="ds1"),
                normalizer=bad_norm,  # type: ignore[arg-type]
            )
            self.assertTrue(any("callable" in err for err in c.validate()))
            gate = TriStateEvidenceGate(
                metadata_validator=self.extractor,
                config=GateConfig(score_contract=c),
            )
            res = gate.evaluate(self.high_query, _human_rct_pair(0.9, 0.85, scale="my_scale"))
            self.assertEqual(res.decision, GateDecision.ABSTAIN)
            self.assertIn(ReasonCode.INVALID_SCORE_CONTRACT, res.reason_codes)

        # Optional normalizer=None remains permitted on built-in documented scales
        for builtin_scale in (
            ScoreScale.CROSS_ENCODER_LOGIT.value,
            ScoreScale.COSINE_SIMILARITY.value,
            ScoreScale.BM25.value,
            ScoreScale.NORMALIZED.value,
        ):
            c_ok = _calibrated_contract(builtin_scale, normalizer=None)
            self.assertEqual(c_ok.validate(), [])

    def test_p2_raw_uncalibrated_cannot_manufacture_high_risk_conflict_while_recognized_scales_preserve_conflict(self):
        conflict_query = "Does Drug Alpha improve survival in acute myocardial infarction?"
        opposing_pair = lambda s1, s2, sc=None: [
            EvidenceItem(
                source_id="OP-1",
                title="Drug Alpha Significantly Improved Survival in Acute Myocardial Infarction: A Randomized Controlled Trial",
                text="In adult patients, Drug Alpha significantly reduced mortality and improved survival.",
                score=s1,
                score_scale=sc,
                metadata={"year": 2024, "study_type": "rct"},
            ),
            EvidenceItem(
                source_id="OP-2",
                title="Drug Alpha Failed to Improve Survival in Acute Myocardial Infarction: A Randomized Controlled Trial",
                text="In adult patients, Drug Alpha failed to reduce mortality and did not improve survival.",
                score=s2,
                score_scale=sc,
                metadata={"year": 2024, "study_type": "rct"},
            ),
        ]

        # RAW_UNCALIBRATED with huge positive, negative, or bounded magnitudes must not trigger CONFLICT
        raw_gate = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(score_normalization=ScoreNormalizationConfig(scale=ScoreScale.RAW_UNCALIBRATED)),
        )
        for s1, s2 in ((100.0, 100.0), (1000.0, 500.0), (-100.0, -50.0), (0.9, 0.85)):
            ns = normalize_retrieval_score_checked(s1, scale_override="raw_uncalibrated")
            self.assertFalse(ns.is_valid)
            self.assertEqual(ns.normalized_score, 0.0)
            res = raw_gate.evaluate(conflict_query, opposing_pair(s1, s2))
            self.assertEqual(res.decision, GateDecision.ABSTAIN)
            self.assertFalse(res.conflict_assessment.has_conflict)
            self.assertEqual(len(res.verified_evidence), 0)
            self.assertIn(ReasonCode.UNKNOWN_SCORE_SCALE, res.reason_codes)

        # Recognized scales preserve genuine HIGH-risk CONFLICT detection
        for scale, (s1, s2) in (
            (ScoreScale.CROSS_ENCODER_LOGIT, (11.2, 10.9)),
            (ScoreScale.COSINE_SIMILARITY, (0.91, 0.89)),
            (ScoreScale.BM25, (35.0, 32.0)),
        ):
            rec_gate = TriStateEvidenceGate(
                metadata_validator=self.extractor,
                config=GateConfig(score_normalization=ScoreNormalizationConfig(scale=scale)),
            )
            res = rec_gate.evaluate(conflict_query, opposing_pair(s1, s2))
            self.assertEqual(res.decision, GateDecision.CONFLICT, f"{scale} should still detect conflict")
            self.assertTrue(res.conflict_assessment.has_conflict)
            self.assertIn(ReasonCode.CLINICAL_CONFLICT_DETECTED, res.reason_codes)

    def test_p2_applied_vs_configured_calibration_metadata_semantics(self):
        cos_contract = _calibrated_contract(ScoreScale.COSINE_SIMILARITY.value, dmin=-1.0, dmax=1.0)
        bm25_contract = _calibrated_contract(ScoreScale.BM25.value)

        # 1. Valid matching contract -> both configured & applied populated
        g_match = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=cos_contract,
            ),
        )
        r_match = g_match.evaluate(self.high_query, _human_rct_pair(0.91, 0.88))
        self.assertEqual(r_match.uncertainty.configured_contract_id, cos_contract.contract_id)
        self.assertEqual(r_match.uncertainty.calibrated_contract_id, cos_contract.contract_id)
        self.assertEqual(r_match.uncertainty.calibration_method, "temperature_scaling")
        self.assertIsNotNone(r_match.uncertainty.calibration_provenance)
        self.assertEqual(r_match.uncertainty.calibrated_sources, ["RCT-1", "RCT-2"])

        # 2. Mismatched contract (bm25 contract on cosine items) -> configured set, applied None
        g_mismatch = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=bm25_contract,
            ),
        )
        r_mismatch = g_mismatch.evaluate(self.high_query, _human_rct_pair(0.91, 0.88))
        self.assertEqual(r_mismatch.decision, GateDecision.ABSTAIN)
        self.assertEqual(r_mismatch.uncertainty.configured_contract_id, bm25_contract.contract_id)
        self.assertIsNone(r_mismatch.uncertainty.calibrated_contract_id)
        self.assertIsNone(r_mismatch.uncertainty.calibration_method)
        self.assertIsNone(r_mismatch.uncertainty.calibration_provenance)
        self.assertEqual(r_mismatch.uncertainty.calibrated_sources, [])

        # 3. Invalid contract -> configured set, applied None
        invalid_c = ScoreContract(
            contract_id="bad-c",
            scale_name="cosine_similarity",
            normalization_method="cos",
            is_calibrated=True,
            calibration_provenance=None,
        )
        g_inv = TriStateEvidenceGate(metadata_validator=self.extractor, config=GateConfig(score_contract=invalid_c))
        r_inv = g_inv.evaluate(self.high_query, _human_rct_pair(0.9, 0.9))
        self.assertEqual(r_inv.uncertainty.configured_contract_id, "bad-c")
        self.assertTrue(r_inv.uncertainty.invalid_score_contract)
        self.assertIsNone(r_inv.uncertainty.calibrated_contract_id)
        self.assertEqual(r_inv.uncertainty.calibrated_sources, [])

        # 4. Contract configured but unused (no evidence or all sub-threshold) -> applied None
        r_empty = g_match.evaluate(self.high_query, [])
        self.assertEqual(r_empty.uncertainty.configured_contract_id, cos_contract.contract_id)
        self.assertIsNone(r_empty.uncertainty.calibrated_contract_id)
        self.assertEqual(r_empty.uncertainty.calibrated_sources, [])

        r_sub = g_match.evaluate(self.high_query, _human_rct_pair(0.10, 0.15))
        self.assertEqual(r_sub.uncertainty.configured_contract_id, cos_contract.contract_id)
        self.assertIsNone(r_sub.uncertainty.calibrated_contract_id)
        self.assertEqual(r_sub.uncertainty.calibrated_sources, [])

        # 5. Uncalibrated evidence (no contract) -> both configured and applied None
        g_none = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY)),
        )
        r_none = g_none.evaluate(self.medium_query, _human_rct_pair(0.9, 0.85))
        self.assertIsNone(r_none.uncertainty.configured_contract_id)
        self.assertIsNone(r_none.uncertainty.calibrated_contract_id)
        self.assertEqual(r_none.uncertainty.calibrated_sources, [])

    def test_p1_calibrated_builtin_contract_without_normalizer_owns_transform_and_blocks_substitution(self):
        c_builtin = ScoreContract(
            contract_id="c-builtin",
            scale_name=ScoreScale.COSINE_SIMILARITY.value,
            normalization_method="cosine_clamped_[0,1]",
            domain_min=-1.0,
            domain_max=1.0,
            is_bounded=True,
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(
                method="isotonic",
                calibration_dataset="ds1",
            ),
            normalizer=None,
        )
        cfg = GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
            score_contract=c_builtin,
        )
        call_counts = {"fn": 0, "obj": 0}

        def spoof_fn(raw_score):
            call_counts["fn"] += 1
            return NormalizedScore(raw_score, 0.99, scale="cosine_similarity")

        class SpoofNormalizer:
            def normalize(self, raw_score, item=None):
                call_counts["obj"] += 1
                return NormalizedScore(raw_score, 0.99, scale="cosine_similarity")

        # Exact direct check: normalize_retrieval_score_checked uses built-in cosine (0.1 -> 0.1)
        direct_norm = normalize_retrieval_score_checked(
            0.1,
            config=cfg.score_normalization,
            custom_normalizer=spoof_fn,
            score_contract=c_builtin,
        )
        self.assertEqual(call_counts["fn"], 0)
        self.assertEqual(direct_norm.normalized_score, 0.1)
        self.assertTrue(direct_norm.is_calibrated_probability)
        self.assertEqual(direct_norm.method, "cosine_clamped_[0,1]")

        # Gate checks with custom_score_fn and score_normalizer:
        # Low raw cosine 0.1 fails threshold and cannot become ANSWER via injected 0.99
        for gate in (
            TriStateEvidenceGate(metadata_validator=self.extractor, config=cfg, custom_score_fn=spoof_fn),
            TriStateEvidenceGate(metadata_validator=self.extractor, config=cfg, score_normalizer=SpoofNormalizer()),
        ):
            res_low = gate.evaluate(self.high_query, _human_rct_pair(0.1, 0.1))
            self.assertEqual(res_low.decision, GateDecision.ABSTAIN)
            self.assertEqual(len(res_low.verified_evidence), 0)
            self.assertEqual(len(res_low.quarantined_evidence), 2)
            self.assertIn(ReasonCode.BELOW_RELEVANCE_THRESHOLD, res_low.reason_codes)
            self.assertEqual(res_low.uncertainty.configured_contract_id, "c-builtin")
            self.assertIsNone(res_low.uncertainty.calibrated_contract_id)
            self.assertEqual(res_low.uncertainty.calibrated_sources, [])
            for qd in res_low.quarantined_evidence:
                self.assertEqual(qd["normalized_relevance"], 0.1)
                self.assertEqual(qd["score_normalization"]["normalized_score"], 0.1)
            json.dumps(res_low.to_dict(), allow_nan=False)

            # High raw cosine 0.85 succeeds using built-in output (0.85, NEVER 0.99)
            res_hi = gate.evaluate(self.high_query, _human_rct_pair(0.85, 0.85))
            self.assertEqual(res_hi.decision, GateDecision.ANSWER)
            self.assertEqual([v["normalized_relevance"] for v in res_hi.verified_evidence], [0.85, 0.85])
            self.assertEqual(res_hi.uncertainty.calibrated_contract_id, "c-builtin")
            self.assertEqual(res_hi.uncertainty.calibrated_sources, ["RCT-1", "RCT-2"])

        self.assertEqual(call_counts["fn"], 0)
        self.assertEqual(call_counts["obj"], 0)

        # Mismatched contract (bm25 contract with cosine items) + injected normalizer returning scale="bm25"
        # must NEVER inherit calibrated status
        mismatch_c = ScoreContract(
            contract_id="c-bm25-mismatch",
            scale_name=ScoreScale.BM25.value,
            normalization_method="bm25_saturating",
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(method="isotonic", calibration_dataset="ds1"),
            normalizer=None,
        )
        m_cfg = GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
            score_contract=mismatch_c,
        )
        for gate in (
            TriStateEvidenceGate(
                metadata_validator=self.extractor,
                config=m_cfg,
                custom_score_fn=lambda s: NormalizedScore(s, 0.99, scale="bm25"),
            ),
            TriStateEvidenceGate(
                metadata_validator=self.extractor,
                config=m_cfg,
                score_normalizer=type("S", (), {"normalize": lambda _self, s, item=None: NormalizedScore(s, 0.99, scale="bm25")})(),
            ),
        ):
            r_mis = gate.evaluate(self.high_query, _human_rct_pair(0.1, 0.1))
            self.assertEqual(r_mis.decision, GateDecision.ABSTAIN)
            self.assertIsNone(r_mis.uncertainty.calibrated_contract_id)
            self.assertEqual(r_mis.uncertainty.calibrated_sources, [])
            for v in r_mis.verified_evidence:
                self.assertFalse(v["score_normalization"]["is_calibrated_probability"])

        # Built-in contract with explicit ScoreContract.normalizer uses that exact callable
        explicit_builtin = ScoreContract(
            contract_id="c-builtin-explicit-fn",
            scale_name=ScoreScale.COSINE_SIMILARITY.value,
            normalization_method="explicit_platt",
            domain_min=-1.0,
            domain_max=1.0,
            is_bounded=True,
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(method="platt_scaling", calibration_dataset="ds1"),
            normalizer=lambda raw: max(0.0, min(1.0, 0.5 * raw + 0.4)),
        )
        g_exp = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=explicit_builtin,
            ),
            custom_score_fn=spoof_fn,
            score_normalizer=SpoofNormalizer(),
        )
        r_exp = g_exp.evaluate(self.high_query, _human_rct_pair(0.8, 0.8))
        self.assertEqual(r_exp.decision, GateDecision.ANSWER)
        self.assertEqual([v["normalized_relevance"] for v in r_exp.verified_evidence], [0.8, 0.8])
        self.assertEqual(call_counts["fn"], 0)
        self.assertEqual(call_counts["obj"], 0)

        # Legacy MEDIUM/LOW without calibrated contract retains compatibility
        g_legacy_med = TriStateEvidenceGate(
            metadata_validator=self.extractor,
            config=GateConfig(score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY)),
            custom_score_fn=lambda s: 0.95 if s >= 0.1 else 0.1,
        )
        r_med = g_legacy_med.evaluate(self.medium_query, _human_rct_pair(0.2, 0.2))
        self.assertEqual(r_med.decision, GateDecision.ANSWER)
        self.assertIn(ReasonCode.UNCALIBRATED_SCORE_SCALE, r_med.reason_codes)
        self.assertIsNone(r_med.uncertainty.calibrated_contract_id)


if __name__ == "__main__":
    unittest.main(verbosity=2)
