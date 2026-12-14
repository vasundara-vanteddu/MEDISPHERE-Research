"""
Phase 1 Focused Tests: Numeric Validity and Score Safety (P0-A and P2-2).

Covers:
1-5. Non-finite scores (NaN, +Inf, -Inf) across all supported scales.
6-9. Cosine similarity domain validation (<-1, >+1, exact boundaries -1/+1, interior).
10-12. Valid BM25, cross-encoder logit, and normalized scores.
13-15. Gate quarantine, cumulative validity isolation, mixed/all-invalid HIGH-risk behavior.
16. Backward-compatible `normalize_retrieval_score` RuntimeWarning + fail-closed checks.
"""

import json
import math
import unittest
import warnings

from medisphere_evidence import (
    CalibrationProvenance,
    EvaluatedEvidence,
    EvidenceItem,
    GateConfig,
    GateDecision,
    NormalizedScore,
    ReasonCode,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    ScoreValidationStatus,
    TriStateEvidenceGate,
    normalize_retrieval_score,
    normalize_retrieval_score_checked,
)


ALL_SCALES = (
    ScoreScale.CROSS_ENCODER_LOGIT.value,
    ScoreScale.COSINE_SIMILARITY.value,
    ScoreScale.BM25.value,
    ScoreScale.NORMALIZED.value,
    ScoreScale.RAW_UNCALIBRATED.value,
)


class TestCheckedScoreNormalization(unittest.TestCase):
    def test_nan_rejected_across_all_scales(self):
        for scale in ALL_SCALES:
            res = normalize_retrieval_score_checked(float("nan"), scale_override=scale)
            self.assertFalse(res.is_valid)
            self.assertEqual(res.status, ScoreValidationStatus.NONFINITE)
            self.assertEqual(res.normalized_score, 0.0)
            # Safe JSON serialization without NaN token
            serialized = json.dumps(res.to_dict(), allow_nan=False)
            self.assertIn("NONFINITE", serialized)

    def test_pos_and_neg_inf_rejected_across_all_scales(self):
        for inf_val in (float("inf"), float("-inf")):
            for scale in ALL_SCALES:
                res = normalize_retrieval_score_checked(inf_val, scale_override=scale)
                self.assertFalse(res.is_valid)
                self.assertEqual(res.status, ScoreValidationStatus.NONFINITE)
                self.assertEqual(res.normalized_score, 0.0)
                serialized = json.dumps(res.to_dict(), allow_nan=False)
                self.assertIn("NONFINITE", serialized)

    def test_cosine_out_of_domain_below_minus_one_and_above_plus_one(self):
        for invalid_cos in (-1.0001, -2.5, 1.0001, 2.5):
            res = normalize_retrieval_score_checked(
                invalid_cos,
                scale_override=ScoreScale.COSINE_SIMILARITY.value,
            )
            self.assertFalse(res.is_valid)
            self.assertEqual(res.status, ScoreValidationStatus.OUT_OF_DOMAIN)
            self.assertEqual(res.normalized_score, 0.0)
            self.assertIn("outside valid [-1.0, 1.0]", res.uncertainty_note)

    def test_cosine_valid_boundaries_and_interior(self):
        # Clamp-negative default
        neg_b = normalize_retrieval_score_checked(-1.0, scale_override="cosine_similarity")
        pos_b = normalize_retrieval_score_checked(1.0, scale_override="cosine_similarity")
        zero = normalize_retrieval_score_checked(0.0, scale_override="cosine_similarity")
        mid = normalize_retrieval_score_checked(0.75, scale_override="cosine_similarity")
        neg_mid = normalize_retrieval_score_checked(-0.25, scale_override="cosine_similarity")

        for r in (neg_b, pos_b, zero, mid, neg_mid):
            self.assertTrue(r.is_valid)
            self.assertEqual(r.status, ScoreValidationStatus.OK)
            self.assertFalse(r.is_calibrated_probability)

        self.assertEqual(neg_b.normalized_score, 0.0)
        self.assertEqual(pos_b.normalized_score, 1.0)
        self.assertEqual(zero.normalized_score, 0.0)
        self.assertEqual(mid.normalized_score, 0.75)
        self.assertEqual(neg_mid.normalized_score, 0.0)

        # Rescaled [-1, 1] mode preserves semantics
        cfg_rescale = ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY, cosine_clamp_negative=False)
        self.assertEqual(normalize_retrieval_score_checked(-1.0, config=cfg_rescale).normalized_score, 0.0)
        self.assertEqual(normalize_retrieval_score_checked(0.0, config=cfg_rescale).normalized_score, 0.5)
        self.assertEqual(normalize_retrieval_score_checked(1.0, config=cfg_rescale).normalized_score, 1.0)

    def test_valid_bm25_logit_and_normalized_scores(self):
        bm25_hi = normalize_retrieval_score_checked(250.0, scale_override="bm25")
        bm25_neg = normalize_retrieval_score_checked(-3.0, scale_override="bm25")
        self.assertTrue(bm25_hi.is_valid and 0.9 < bm25_hi.normalized_score < 1.0)
        self.assertTrue(bm25_neg.is_valid and bm25_neg.normalized_score == 0.0)

        logit_neg = normalize_retrieval_score_checked(-12.0, scale_override="cross_encoder_logit")
        logit_pos = normalize_retrieval_score_checked(14.5, scale_override="cross_encoder_logit")
        self.assertTrue(logit_neg.is_valid and 0.0 < logit_neg.normalized_score < 0.01)
        self.assertTrue(logit_pos.is_valid and 0.99 < logit_pos.normalized_score <= 1.0)

        norm_mid = normalize_retrieval_score_checked(0.65, scale_override="normalized")
        self.assertTrue(norm_mid.is_valid and norm_mid.normalized_score == 0.65)

    def test_legacy_normalize_emits_runtime_warning_and_fails_closed(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res_nan = normalize_retrieval_score(float("nan"), scale_override="bm25")
            res_oos = normalize_retrieval_score(1.8, scale_override="cosine_similarity")

        self.assertEqual(res_nan.normalized_score, 0.0)
        self.assertFalse(res_nan.is_valid)
        self.assertEqual(res_oos.normalized_score, 0.0)
        self.assertFalse(res_oos.is_valid)
        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(len(runtime_warnings), 2)


class TestGateScoreSafetyIntegration(unittest.TestCase):
    def test_mixed_valid_and_invalid_evidence_excludes_invalid_from_validity_and_quorum(self):
        cosine_contract = ScoreContract(
            contract_id="phase1-cosine-test-contract",
            scale_name=ScoreScale.COSINE_SIMILARITY.value,
            normalization_method="cosine_clamped_[0,1]",
            domain_min=-1.0,
            domain_max=1.0,
            is_bounded=True,
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(
                method="isotonic_regression",
                calibration_dataset="synthetic-phase1-isolation",
            ),
            allows_high_risk=True,
        )
        gate = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=cosine_contract,
            )
        )
        valid_1 = EvidenceItem(
            source_id="V1",
            title="AMI Anticoagulation RCT 1",
            text="Randomized controlled trial in adults showed survival benefit.",
            score=0.90,
            metadata={"year": 2024, "study_type": "rct"},
        )
        valid_2 = EvidenceItem(
            source_id="V2",
            title="AMI Anticoagulation RCT 2",
            text="Randomized controlled trial in adults confirmed survival benefit.",
            score=0.85,
            metadata={"year": 2024, "study_type": "rct"},
        )
        invalid_nan = EvidenceItem(
            source_id="BAD-NAN",
            title="Corrupted Trial",
            text="Randomized controlled trial in adults.",
            score=float("nan"),
            metadata={"year": 2024, "study_type": "rct"},
        )
        invalid_cos = EvidenceItem(
            source_id="BAD-COS",
            title="Out of Domain Cosine Trial",
            text="Randomized controlled trial in adults.",
            score=2.5,
            metadata={"year": 2024, "study_type": "rct"},
        )

        # Evaluate pure valid baseline vs mixed with invalid items
        pure_res = gate.evaluate("Emergency acute myocardial infarction management", [valid_1, valid_2])
        mixed_res = gate.evaluate(
            "Emergency acute myocardial infarction management",
            [valid_1, invalid_nan, invalid_cos, valid_2],
        )

        self.assertEqual(mixed_res.decision, GateDecision.ANSWER)
        self.assertEqual(len(mixed_res.verified_evidence), 2)
        self.assertEqual(len(mixed_res.quarantined_evidence), 2)
        self.assertAlmostEqual(mixed_res.cumulative_validity, pure_res.cumulative_validity, places=6)
        self.assertIn(ReasonCode.NON_FINITE_SCORE, mixed_res.reason_codes)
        self.assertIn(ReasonCode.OUT_OF_DOMAIN_SCORE, mixed_res.reason_codes)
        self.assertEqual(sorted(mixed_res.uncertainty.invalid_score_sources), ["BAD-COS", "BAD-NAN"])
        trace_stages = [step.stage for step in mixed_res.trace]
        self.assertIn("score_validation", trace_stages)

    def test_all_invalid_scores_high_risk_abstain(self):
        gate_cos = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY)
            )
        )
        for bad_pair in (
            [
                EvidenceItem(source_id="B1", title="RCT", text="Randomized controlled trial in adults.", score=float("nan"), metadata={"year": 2024, "study_type": "rct"}),
                EvidenceItem(source_id="B2", title="RCT", text="Randomized controlled trial in adults.", score=float("-inf"), metadata={"year": 2024, "study_type": "rct"}),
            ],
            [
                EvidenceItem(source_id="O1", title="RCT", text="Randomized controlled trial in adults.", score=1.5, metadata={"year": 2024, "study_type": "rct"}),
                EvidenceItem(source_id="O2", title="RCT", text="Randomized controlled trial in adults.", score=-1.5, metadata={"year": 2024, "study_type": "rct"}),
            ],
        ):
            res = gate_cos.evaluate("Emergency stroke management", bad_pair)
            self.assertEqual(res.decision, GateDecision.ABSTAIN)
            self.assertEqual(len(res.verified_evidence), 0)
            self.assertEqual(res.cumulative_validity, 0.0)
            self.assertEqual(len(res.quarantined_evidence), 2)

    def test_invalid_score_cannot_complete_quorum_or_cause_conflict(self):
        gate = TriStateEvidenceGate()
        valid_only = EvidenceItem(
            source_id="ONLY-1",
            title="Drug X Improved Survival Trial",
            text="Drug X significantly improved survival in adult AMI patients.",
            score=9.0,
            metadata={"year": 2024, "study_type": "rct"},
        )
        invalid_opposing = EvidenceItem(
            source_id="INF-OPP",
            title="Drug X Failed to Improve Survival Trial",
            text="Drug X failed to improve survival in adult AMI patients.",
            score=float("inf"),
            metadata={"year": 2024, "study_type": "rct"},
        )
        res = gate.evaluate("Acute myocardial infarction anticoagulation protocol", [valid_only, invalid_opposing])
        # Only 1 valid doc (quorum 2 required for HIGH risk); +inf cannot complete quorum or trigger CONFLICT
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res.verified_evidence), 1)
        self.assertIn(ReasonCode.NON_FINITE_SCORE, res.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_QUORUM, res.reason_codes)


class TestPhase1ClosureNumericBoundaries(unittest.TestCase):
    def test_from_dict_none_malformed_and_non_numeric_scores(self):
        gate = TriStateEvidenceGate()
        for idx, bad in enumerate((None, "not-a-number", "", object())):
            item = EvidenceItem.from_dict({
                "id": f"BAD-{idx}",
                "title": "RCT Study",
                "text": "Randomized controlled trial in adults.",
                "score": bad,
                "year": 2024,
                "study_type": "rct",
            })
            self.assertTrue(math.isnan(item.score))
            self.assertIsNotNone(item.raw_score_diagnostic)

            res = gate.evaluate("Emergency acute stroke protocol", [item])
            self.assertEqual(res.decision, GateDecision.ABSTAIN)
            self.assertEqual(len(res.verified_evidence), 0)
            self.assertIn(ReasonCode.INVALID_SCORE, res.reason_codes)
            self.assertEqual(res.quarantined_evidence[0]["score"], None)
            self.assertEqual(res.quarantined_evidence[0]["raw_score"], repr(bad))

    def test_boolean_raw_scores_rejected_in_from_dict_direct_item_and_checked_norm(self):
        gate = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.NORMALIZED)
            )
        )
        for flag in (True, False):
            # Checked normalizer directly
            ns = normalize_retrieval_score_checked(flag, scale_override="normalized")
            self.assertFalse(ns.is_valid)
            self.assertEqual(ns.status, ScoreValidationStatus.INVALID_INPUT)
            self.assertEqual(ns.normalized_score, 0.0)

            # Direct EvidenceItem and from_dict consistency
            direct_item = EvidenceItem(
                source_id=f"BOOL-DIR-{flag}",
                title="Review",
                text="Comprehensive review.",
                score=flag,  # type: ignore[arg-type]
                metadata={"year": 2024, "study_type": "review"},
            )
            dict_item = EvidenceItem.from_dict({
                "source_id": f"BOOL-DICT-{flag}",
                "title": "Review",
                "text": "Comprehensive review.",
                "score": flag,
                "year": 2024,
                "study_type": "review",
            })
            for item in (direct_item, dict_item):
                res = gate.evaluate("What is atherosclerosis?", [item])
                self.assertEqual(res.decision, GateDecision.ABSTAIN)
                self.assertIn(ReasonCode.INVALID_SCORE, res.reason_codes)
                self.assertEqual(res.quarantined_evidence[0]["raw_score"], repr(flag))

    def test_omitted_score_in_from_dict_retains_zero_backward_compat(self):
        item = EvidenceItem.from_dict({"id": "OMIT-1", "title": "Study", "text": "Text"})
        self.assertEqual(item.score, 0.0)
        self.assertIsNone(item.raw_score_diagnostic)

    def test_custom_normalizer_out_of_range_and_boolean_rejected_without_clamping(self):
        for bad_out in (1.5, -0.5, True, False):
            # Returning NormalizedScore
            if isinstance(bad_out, (int, float)) and not isinstance(bad_out, bool):
                ns_obj = normalize_retrieval_score_checked(
                    5.0,
                    custom_normalizer=lambda s, v=bad_out: NormalizedScore(raw_score=s, normalized_score=v, scale="custom"),
                )
                self.assertFalse(ns_obj.is_valid)
                self.assertEqual(ns_obj.status, ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT)
                self.assertEqual(ns_obj.normalized_score, 0.0)

            # Returning scalar / bool
            ns_scalar = normalize_retrieval_score_checked(
                5.0,
                custom_normalizer=lambda _s, v=bad_out: v,
            )
            self.assertFalse(ns_scalar.is_valid)
            self.assertEqual(ns_scalar.status, ScoreValidationStatus.INVALID_NORMALIZED_OUTPUT)
            self.assertEqual(ns_scalar.normalized_score, 0.0)

    def test_valid_custom_normalizer_in_unit_interval_preserved(self):
        for ok_val in (0.0, 0.42, 1.0):
            ns = normalize_retrieval_score_checked(5.0, custom_normalizer=lambda _s, v=ok_val: v)
            self.assertTrue(ns.is_valid)
            self.assertEqual(ns.status, ScoreValidationStatus.OK)
            self.assertEqual(ns.normalized_score, ok_val)

    def test_injected_score_normalizer_invalid_outputs_fail_closed_in_gate(self):
        class OutOfRangeNormalizer:
            def __init__(self, out_val):
                self.out_val = out_val

            def normalize(self, raw_score, item=None):
                return NormalizedScore(raw_score=raw_score, normalized_score=self.out_val, scale="custom_bad")

        for out_val in (1.5, -0.5, True):
            gate = TriStateEvidenceGate(score_normalizer=OutOfRangeNormalizer(out_val))
            res = gate.evaluate(
                "Emergency acute stroke management",
                [
                    EvidenceItem(source_id="C1", title="RCT 1", text="Randomized controlled trial in adults.", score=0.9, metadata={"year": 2024, "study_type": "rct"}),
                    EvidenceItem(source_id="C2", title="RCT 2", text="Randomized controlled trial in adults.", score=0.8, metadata={"year": 2024, "study_type": "rct"}),
                ],
            )
            self.assertEqual(res.decision, GateDecision.ABSTAIN)
            self.assertEqual(res.cumulative_validity, 0.0)
            self.assertEqual(len(res.verified_evidence), 0)
            self.assertEqual(len(res.quarantined_evidence), 2)
            self.assertIn(ReasonCode.INVALID_NORMALIZED_SCORE, res.reason_codes)

    def test_gate_result_and_quarantined_evidence_json_serializable_allow_nan_false(self):
        gate = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY)
            )
        )
        docs = [
            {"id": "S-NAN", "title": "Paper", "text": "Text", "score": float("nan")},
            {"id": "S-INF", "title": "Paper", "text": "Text", "score": float("inf")},
            {"id": "S-NONE", "title": "Paper", "text": "Text", "score": None},
            {"id": "S-BOOL", "title": "Paper", "text": "Text", "score": True},
            {"id": "S-STR", "title": "Paper", "text": "Text", "score": "bad"},
            {"id": "S-OOD", "title": "Paper", "text": "Text", "score": 2.5},
            {"id": "S-RET-NAN", "title": "RETRACTED: Bad", "text": "This article has been retracted.", "score": float("nan")},
        ]
        res = gate.evaluate("Emergency treatment for acute myocardial infarction", docs)
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res.quarantined_evidence), len(docs))

        dumped_result = json.dumps(res.to_dict(), allow_nan=False)
        dumped_quarantined = json.dumps(res.quarantined_evidence, allow_nan=False)
        self.assertIn("ABSTAIN", dumped_result)
        self.assertIn("S-NAN", dumped_quarantined)
        self.assertIn("S-RET-NAN", dumped_quarantined)

    def test_evaluated_evidence_to_dict_strict_json_serialization(self):
        # Valid finite score retains normal representation
        valid_item = EvidenceItem(source_id="EV-OK", title="Study", text="Text", score=0.82)
        valid_ev = EvaluatedEvidence(
            item=valid_item,
            normalized_score=normalize_retrieval_score_checked(0.82, scale_override="cosine_similarity"),
            metadata={"validity_weight": 0.9},
            composite_validity=0.738,
            status="verified",
        )
        valid_dict = valid_ev.to_dict()
        self.assertEqual(valid_dict["score"], 0.82)
        self.assertAlmostEqual(valid_dict["normalized_relevance"], 0.82)
        json.dumps(valid_dict, allow_nan=False)

        # Invalid/non-finite raw scores serialize safely without NaN/Inf
        for label, bad in (("nan", float("nan")), ("inf", float("inf")), ("ninf", float("-inf")), ("none", None)):
            bad_item = EvidenceItem.from_dict({"id": f"EV-{label}", "title": "Study", "text": "Text", "score": bad})
            # Legacy to_legacy_doc behavior remains untouched
            legacy_doc = bad_item.to_legacy_doc()
            self.assertTrue(math.isnan(legacy_doc["score"]) if bad is None or (isinstance(bad, float) and math.isnan(bad)) else math.isinf(legacy_doc["score"]))

            bad_ev = EvaluatedEvidence(
                item=bad_item,
                normalized_score=normalize_retrieval_score_checked(
                    bad_item.score,
                    raw_score_diagnostic=bad_item.raw_score_diagnostic,
                ),
                metadata={"validity_weight": 0.0},
                composite_validity=0.0,
                status="quarantined",
                quarantine_reason="Invalid score",
            )
            bad_dict = bad_ev.to_dict()
            self.assertIsNone(bad_dict["score"])
            self.assertEqual(bad_dict["normalized_relevance"], 0.0)
            self.assertIn("raw_score", bad_dict)
            serialized = json.dumps(bad_dict, allow_nan=False)
            self.assertIn(f"EV-{label}", serialized)

    def test_custom_normalizer_is_valid_false_zeros_normalized_relevance(self):
        def marked_invalid_callable(raw_score):
            return NormalizedScore(
                raw_score=raw_score,
                normalized_score=0.8,
                scale="custom",
                is_valid=False,
                status=ScoreValidationStatus.OUT_OF_DOMAIN,
                uncertainty_note="Outside domain.",
            )

        # Callable check
        checked = normalize_retrieval_score_checked(5.0, custom_normalizer=marked_invalid_callable)
        self.assertFalse(checked.is_valid)
        self.assertEqual(checked.status, ScoreValidationStatus.OUT_OF_DOMAIN)
        self.assertEqual(checked.raw_score, 5.0)
        self.assertEqual(checked.normalized_score, 0.0)

        # Gate with callable & injected ScoreNormalizer
        class MarkedInvalidScoreNormalizer:
            def normalize(self, raw_score, item=None):
                return marked_invalid_callable(raw_score)

        docs = [
            EvidenceItem(source_id="INV-1", title="RCT 1", text="Randomized controlled trial in adults.", score=5.0, metadata={"year": 2024, "study_type": "rct"}),
            EvidenceItem(source_id="INV-2", title="RCT 2", text="Randomized controlled trial in adults.", score=5.0, metadata={"year": 2024, "study_type": "rct"}),
        ]
        for gate in (
            TriStateEvidenceGate(custom_score_fn=marked_invalid_callable),
            TriStateEvidenceGate(score_normalizer=MarkedInvalidScoreNormalizer()),
        ):
            res = gate.evaluate("Emergency acute myocardial infarction treatment", docs)
            self.assertEqual(res.decision, GateDecision.ABSTAIN)
            self.assertEqual(len(res.verified_evidence), 0)
            self.assertEqual(res.cumulative_validity, 0.0)
            self.assertIn(ReasonCode.OUT_OF_DOMAIN_SCORE, res.reason_codes)
            for qd in res.quarantined_evidence:
                self.assertEqual(qd["normalized_relevance"], 0.0)
                self.assertEqual(qd["score_normalization"]["normalized_score"], 0.0)
                self.assertEqual(qd["score_normalization"]["status"], ScoreValidationStatus.OUT_OF_DOMAIN.value)
                self.assertEqual(qd["raw_score"], 5.0)
                self.assertEqual(qd["composite_validity"], 0.0)

        # Valid custom normalizer output remains unchanged when backed by a calibrated ScoreContract
        ok_norm_fn = lambda s: NormalizedScore(
            raw_score=s,
            normalized_score=0.8,
            scale="custom_ok",
            is_valid=True,
            status=ScoreValidationStatus.OK,
        )
        ok_contract = ScoreContract(
            contract_id="phase1-custom-ok-contract",
            scale_name="custom_ok",
            normalization_method="unit_passthrough",
            domain_min=0.0,
            domain_max=10.0,
            is_bounded=True,
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(
                method="platt_scaling",
                calibration_dataset="synthetic-phase1-custom",
            ),
            allows_high_risk=True,
            normalizer=ok_norm_fn,
        )
        ok_gate = TriStateEvidenceGate(
            config=GateConfig(score_contract=ok_contract),
            custom_score_fn=ok_norm_fn,
        )
        ok_docs = [
            EvidenceItem(source_id="OK-1", title="RCT 1", text="Randomized controlled trial in adults.", score=5.0, score_scale="custom_ok", metadata={"year": 2024, "study_type": "rct"}),
            EvidenceItem(source_id="OK-2", title="RCT 2", text="Randomized controlled trial in adults.", score=5.0, score_scale="custom_ok", metadata={"year": 2024, "study_type": "rct"}),
        ]
        ok_res = ok_gate.evaluate("Emergency acute myocardial infarction treatment", ok_docs)
        self.assertEqual(ok_res.decision, GateDecision.ANSWER)
        self.assertEqual(ok_res.verified_evidence[0]["normalized_relevance"], 0.8)

    def test_evaluated_evidence_metadata_recursive_sanitization_and_immutability(self):
        class SecretCarrier:
            def __repr__(self):
                return "SecretToken(XYZ)"

        cyclic_list = [1.0, float("nan")]
        cyclic_list.append(cyclic_list)

        cyclic_dict = {"inner_inf": float("-inf")}
        cyclic_dict["self"] = cyclic_dict

        orig_meta = {
            "validity_weight": float("nan"),
            "finite_int": 2024,
            "finite_float": 0.92,
            "flag": True,
            "note": None,
            "nested_dict": {
                "score": float("inf"),
                "neg": float("-inf"),
                "label": "ok",
            },
            "nested_list": [0.5, float("nan"), {"deep": float("inf")}],
            "opaque": SecretCarrier(),
            "cyclic_list": cyclic_list,
            "cyclic_dict": cyclic_dict,
        }

        ev = EvaluatedEvidence(
            item=EvidenceItem(source_id="EV-META", title="Study", text="Text", score=0.85),
            normalized_score=NormalizedScore(
                raw_score=0.85,
                normalized_score=0.8,
                scale="custom",
                is_valid=False,
                status=ScoreValidationStatus.OUT_OF_DOMAIN,
                uncertainty_note="Invalid scale.",
            ),
            metadata=orig_meta,
            composite_validity=float("inf"),
            status="quarantined",
        )

        serialized_dict = ev.to_dict()
        dumped = json.dumps(serialized_dict, allow_nan=False)
        self.assertIn("EV-META", dumped)

        # Original metadata must NOT be mutated
        self.assertTrue(math.isnan(orig_meta["validity_weight"]))
        self.assertEqual(orig_meta["nested_dict"]["score"], float("inf"))

        # Finite values preserved, non-finite/opaque/cyclic sanitized safely
        meta_out = serialized_dict["metadata"]
        self.assertEqual(meta_out["finite_int"], 2024)
        self.assertEqual(meta_out["finite_float"], 0.92)
        self.assertIs(meta_out["flag"], True)
        self.assertIsNone(meta_out["note"])
        self.assertEqual(meta_out["validity_weight"], "nan")
        self.assertEqual(meta_out["nested_dict"]["score"], "inf")
        self.assertEqual(meta_out["nested_dict"]["neg"], "-inf")
        self.assertEqual(meta_out["nested_dict"]["label"], "ok")
        self.assertEqual(meta_out["nested_list"], [0.5, "nan", {"deep": "inf"}])
        self.assertNotIn("SecretToken", meta_out["opaque"])
        self.assertEqual(meta_out["opaque"], "<unsupported:SecretCarrier>")
        self.assertEqual(meta_out["cyclic_list"][-1], "[cyclic_reference]")
        self.assertEqual(meta_out["cyclic_dict"]["self"], "[cyclic_reference]")

        # Top-level safety & consistency between normalized_relevance and score_normalization
        self.assertEqual(serialized_dict["validity_weight"], 0.0)
        self.assertEqual(serialized_dict["composite_validity"], 0.0)
        self.assertEqual(serialized_dict["normalized_relevance"], 0.0)
        self.assertEqual(serialized_dict["score_normalization"]["normalized_score"], 0.0)

    def test_normalized_score_to_dict_consistency_on_invalid_and_valid(self):
        # is_valid=False with OK status and nonzero normalized_score -> 0.0
        ns_invalid_flag = NormalizedScore(
            raw_score=5.0,
            normalized_score=0.8,
            scale="custom",
            is_valid=False,
            status=ScoreValidationStatus.OK,
            uncertainty_note="Invalid marker.",
        )
        d1 = ns_invalid_flag.to_dict()
        self.assertEqual(d1["normalized_score"], 0.0)
        self.assertFalse(d1["is_valid"])
        self.assertEqual(d1["raw_score"], 5.0)
        json.dumps(d1, allow_nan=False)

        # is_valid=True with non-OK status and nonzero normalized_score -> 0.0
        ns_bad_status = NormalizedScore(
            raw_score=5.0,
            normalized_score=0.8,
            scale="custom",
            is_valid=True,
            status=ScoreValidationStatus.OUT_OF_DOMAIN,
            uncertainty_note="Out of domain.",
        )
        d2 = ns_bad_status.to_dict()
        self.assertEqual(d2["normalized_score"], 0.0)
        self.assertEqual(d2["status"], "OUT_OF_DOMAIN")
        json.dumps(d2, allow_nan=False)

        # NaN and +/-Inf raw scores with invalid status serialize cleanly
        for bad_raw in (float("nan"), float("inf"), float("-inf")):
            ns_nonfin = NormalizedScore(
                raw_score=bad_raw,
                normalized_score=0.75,
                scale="bm25",
                is_valid=False,
                status=ScoreValidationStatus.NONFINITE,
            )
            dn = ns_nonfin.to_dict()
            self.assertEqual(dn["normalized_score"], 0.0)
            self.assertIsInstance(dn["raw_score"], str)
            json.dumps(dn, allow_nan=False)

        # Valid finite score inside [0, 1] preserved unchanged
        ns_ok = NormalizedScore(
            raw_score=0.82,
            normalized_score=0.82,
            scale="cosine_similarity",
            is_valid=True,
            status=ScoreValidationStatus.OK,
        )
        dok = ns_ok.to_dict()
        self.assertEqual(dok["normalized_score"], 0.82)
        self.assertTrue(dok["is_valid"])
        json.dumps(dok, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
