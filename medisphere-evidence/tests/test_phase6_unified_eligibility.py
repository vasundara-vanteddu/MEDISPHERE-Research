"""
Phase 6 integration tests: Unified Evidence Eligibility inside TriStateEvidenceGate.

Verifies the 17 Phase 6 properties across numeric validity, score contracts,
applicability enforcement, quarantine, quorum/cumulative-validity accounting,
independent conflict detection, trace/result consistency, and strict JSON.
"""

import json
import math
import unittest

from medisphere_evidence import (
    ApplicabilityEnforcementMode,
    ApplicabilityPolicyConfig,
    CalibrationProvenance,
    ConflictAssessment,
    EligibilityStatus,
    EvidenceItem,
    GateConfig,
    GateDecision,
    MetadataConfig,
    MetadataExtractor,
    NormalizedScore,
    ReasonCode,
    RiskLevel,
    RiskTierApplicabilityPolicy,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    ScoreValidationStatus,
    TriStateEvidenceGate,
    ValidityConfig,
)


def _calibrated_cosine_contract(
    contract_id: str = "phase6-cos",
    allows_high_risk: bool = True,
) -> ScoreContract:
    return ScoreContract(
        contract_id=contract_id,
        scale_name=ScoreScale.COSINE_SIMILARITY.value,
        normalization_method="cosine_clamped_[0,1]",
        domain_min=-1.0,
        domain_max=1.0,
        is_bounded=True,
        is_calibrated=True,
        calibration_provenance=CalibrationProvenance(
            method="isotonic_regression",
            calibration_dataset="synthetic-phase6-split",
        ),
        allows_high_risk=allows_high_risk,
    )


def _assert_result_accounting_consistent(testcase: unittest.TestCase, res) -> None:
    """Verify strict set-partition, ID/count agreement, trace agreement, and JSON safety."""
    d = res.to_dict()

    valid_ids = [item["source_id"] for item in res.valid_evidence]
    eligible_ids = [item["source_id"] for item in res.eligible_evidence]
    ineligible_ids = [item["source_id"] for item in res.ineligible_evidence]
    quorum_ids = [item["source_id"] for item in res.quorum_evidence]
    verified_ids = [item["source_id"] for item in res.verified_evidence]
    quarantined_ids = [item["source_id"] for item in res.quarantined_evidence]
    rec_ids = [rec["source_id"] for rec in res.eligibility_records]

    testcase.assertEqual(verified_ids, quorum_ids)
    testcase.assertEqual(len(res.valid_evidence) + len(res.quarantined_evidence), len(res.eligibility_records))
    testcase.assertEqual(len(res.eligible_evidence) + len(res.ineligible_evidence), len(res.valid_evidence))
    testcase.assertTrue(set(quorum_ids).issubset(set(eligible_ids)))
    testcase.assertTrue(set(eligible_ids).issubset(set(valid_ids)))
    testcase.assertTrue(set(ineligible_ids).isdisjoint(set(eligible_ids)))
    testcase.assertTrue(set(quarantined_ids).isdisjoint(set(valid_ids)))

    expected_cv = sum(item["composite_validity"] for item in res.quorum_evidence)
    testcase.assertAlmostEqual(res.cumulative_validity, expected_cv, places=6)

    # Check to_dict() alignment
    testcase.assertEqual(d["retrieved_count"], len(rec_ids))
    testcase.assertEqual(d["valid_count"], len(valid_ids))
    testcase.assertEqual(d["eligible_count"], len(eligible_ids))
    testcase.assertEqual(d["ineligible_count"], len(ineligible_ids))
    testcase.assertEqual(d["quorum_count"], len(quorum_ids))
    testcase.assertEqual(d["verified_count"], len(verified_ids))
    testcase.assertEqual(d["quarantined_count"], len(quarantined_ids))
    testcase.assertEqual(d["valid_source_ids"], valid_ids)
    testcase.assertEqual(d["eligible_source_ids"], eligible_ids)
    testcase.assertEqual(d["ineligible_source_ids"], ineligible_ids)
    testcase.assertEqual(d["quorum_source_ids"], quorum_ids)
    testcase.assertEqual(d["verified_source_ids"], verified_ids)
    testcase.assertEqual(d["quarantined_source_ids"], quarantined_ids)

    # Check per-record reason code deduplication and field completeness
    for rec in res.eligibility_records:
        for req_key in (
            "source_id",
            "status",
            "quorum_eligible",
            "valid_for_conflict",
            "validity_result",
            "score_calibration_result",
            "applicability_result",
            "quarantine_result",
            "reason_codes",
        ):
            testcase.assertIn(req_key, rec)
        testcase.assertEqual(len(rec["reason_codes"]), len(set(rec["reason_codes"])))
        testcase.assertIn(rec["status"], {s.value for s in EligibilityStatus})
        if rec["status"] == EligibilityStatus.QUORUM_ELIGIBLE.value:
            testcase.assertTrue(rec["quorum_eligible"])
            testcase.assertTrue(rec["valid_for_conflict"])
        elif rec["status"] in (EligibilityStatus.INVALID.value, EligibilityStatus.QUARANTINED.value):
            testcase.assertFalse(rec["quorum_eligible"])
            testcase.assertFalse(rec["valid_for_conflict"])

    # Check trace alignment
    elig_step = next(s for s in res.trace if s.stage == "evidence_eligibility")
    det = elig_step.details
    testcase.assertEqual(det["retrieved_count"], d["retrieved_count"])
    testcase.assertEqual(det["invalid_count"], d["invalid_count"])
    testcase.assertEqual(det["quarantined_count"], d["quarantined_count"])
    testcase.assertEqual(det["valid_count"], d["valid_count"])
    testcase.assertEqual(det["eligible_count"], d["eligible_count"])
    testcase.assertEqual(det["ineligible_count"], d["ineligible_count"])
    testcase.assertEqual(det["quorum_count"], d["quorum_count"])
    testcase.assertEqual(det["verified_count"], d["verified_count"])
    testcase.assertEqual(det["valid_source_ids"], valid_ids)
    testcase.assertEqual(det["eligible_source_ids"], eligible_ids)
    testcase.assertEqual(det["ineligible_source_ids"], ineligible_ids)
    testcase.assertEqual(det["quorum_source_ids"], quorum_ids)
    testcase.assertEqual(det["quarantined_source_ids"], quarantined_ids)
    testcase.assertEqual(det["invalid_source_ids"], d["invalid_source_ids"])

    # Strict JSON across all public payloads
    for payload in (
        d,
        res.quarantined_evidence,
        res.valid_evidence,
        res.eligible_evidence,
        res.ineligible_evidence,
        res.quorum_evidence,
        res.verified_evidence,
        res.eligibility_records,
    ):
        json.dumps(payload, allow_nan=False)


class TestPhase6UnifiedEligibility(unittest.TestCase):
    HIGH_QUERY = "Emergency treatment for acute myocardial infarction"
    MED_QUERY = "Metformin dosage adjustment in moderate chronic kidney disease"
    LOW_QUERY = "What is the cellular pathophysiology of myocardial ischemia?"

    def _gate(
        self,
        *,
        scale: ScoreScale = ScoreScale.COSINE_SIMILARITY,
        contract: ScoreContract | None = None,
        use_calibrated_contract: bool = True,
        policy: ApplicabilityPolicyConfig | None = None,
        quarantine_eoc: bool = True,
        retracted_penalty: float = 0.0,
        score_normalizer=None,
        conflict_detector=None,
        min_paper_validity: float | None = None,
    ) -> TriStateEvidenceGate:
        effective_contract = contract if contract is not None else (_calibrated_cosine_contract() if use_calibrated_contract else None)
        thresholds = None
        if min_paper_validity is not None:
            from medisphere_evidence import DEFAULT_RISK_THRESHOLDS, RiskThresholds
            thresholds = {
                lvl: RiskThresholds(
                    min_score=th.min_score,
                    min_quorum=th.min_quorum,
                    min_cumulative_validity=th.min_cumulative_validity,
                    min_paper_validity=min_paper_validity,
                    min_normalized_relevance=th.min_normalized_relevance,
                )
                for lvl, th in DEFAULT_RISK_THRESHOLDS.items()
            }
        return TriStateEvidenceGate(
            risk_thresholds=thresholds,
            metadata_validator=MetadataExtractor(
                config=MetadataConfig(reference_year=2026, retracted_weight_penalty=retracted_penalty)
            ),
            conflict_detector=conflict_detector,
            score_normalizer=score_normalizer,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=scale),
                score_contract=effective_contract,
                validity=ValidityConfig(reference_year=2026, retracted_weight_penalty=retracted_penalty),
                applicability_policy=policy or ApplicabilityPolicyConfig(),
                quarantine_expression_of_concern=quarantine_eoc,
            ),
        )

    def test_01_invalid_numeric_scores_cannot_become_eligible_or_quorum_eligible(self):
        gate = self._gate()
        docs = [
            {"id": "BAD-NAN", "title": "RCT", "text": "Randomized controlled trial in adults.", "score": float("nan"), "year": 2025, "study_type": "rct"},
            {"id": "BAD-INF", "title": "RCT", "text": "Randomized controlled trial in adults.", "score": float("inf"), "year": 2025, "study_type": "rct"},
            {"id": "BAD-NONE", "title": "RCT", "text": "Randomized controlled trial in adults.", "score": None, "year": 2025, "study_type": "rct"},
            {"id": "BAD-BOOL", "title": "RCT", "text": "Randomized controlled trial in adults.", "score": True, "year": 2025, "study_type": "rct"},
            {"id": "BAD-OOD", "title": "RCT", "text": "Randomized controlled trial in adults.", "score": 2.5, "year": 2025, "study_type": "rct"},
        ]
        res = gate.evaluate(self.HIGH_QUERY, docs)
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res.valid_evidence), 0)
        self.assertEqual(len(res.eligible_evidence), 0)
        self.assertEqual(len(res.quorum_evidence), 0)
        self.assertEqual(len(res.quarantined_evidence), 5)
        self.assertTrue(all(r["status"] == EligibilityStatus.INVALID.value for r in res.eligibility_records))
        _assert_result_accounting_consistent(self, res)

    def test_02_invalid_normalized_score_cannot_become_eligible(self):
        class BadNorm:
            def normalize(self, raw_score, item=None):
                return NormalizedScore(
                    raw_score=raw_score,
                    normalized_score=1.7,
                    scale="custom_bad",
                    is_calibrated_probability=False,
                    method="broken",
                )

        gate = self._gate(use_calibrated_contract=False, score_normalizer=BadNorm())
        docs = [
            EvidenceItem(source_id="BN-1", title="RCT 1", text="Randomized controlled trial in adults.", score=0.9, metadata={"year": 2025, "study_type": "rct"}),
            EvidenceItem(source_id="BN-2", title="RCT 2", text="Randomized controlled trial in adults.", score=0.9, metadata={"year": 2025, "study_type": "rct"}),
        ]
        res = gate.evaluate(self.MED_QUERY, docs)
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res.eligible_evidence), 0)
        self.assertEqual(len(res.quorum_evidence), 0)
        self.assertIn(ReasonCode.INVALID_NORMALIZED_SCORE, res.reason_codes)
        self.assertTrue(all(r["status"] == EligibilityStatus.INVALID.value for r in res.eligibility_records))
        _assert_result_accounting_consistent(self, res)

    def test_03_high_risk_uncalibrated_score_cannot_authorize_answer(self):
        human_docs = [
            EvidenceItem(source_id="HU-1", title="RCT 1", text="Randomized controlled trial in 200 adult patients.", score=0.92, metadata={"year": 2025, "study_type": "rct"}),
            EvidenceItem(source_id="HU-2", title="RCT 2", text="Double-blind randomized trial in 180 adult patients.", score=0.90, metadata={"year": 2025, "study_type": "rct"}),
        ]
        res = self._gate(use_calibrated_contract=False).evaluate(self.HIGH_QUERY, human_docs)
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED, res.reason_codes)
        _assert_result_accounting_consistent(self, res)

        # Invalid score contract quarantines all as INVALID
        bad_contract = ScoreContract(
            scale_name=ScoreScale.COSINE_SIMILARITY.value,
            normalization_method="cosine",
            is_calibrated=True,
            calibration_provenance=None,
        )
        res_bad_c = self._gate(contract=bad_contract).evaluate(self.HIGH_QUERY, human_docs)
        self.assertEqual(res_bad_c.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.INVALID_SCORE_CONTRACT, res_bad_c.reason_codes)
        self.assertEqual(len(res_bad_c.quarantined_evidence), 2)
        self.assertTrue(all(r["status"] == EligibilityStatus.INVALID.value for r in res_bad_c.eligibility_records))
        _assert_result_accounting_consistent(self, res_bad_c)

    def test_04_05_calibrated_score_and_permissive_floors_cannot_bypass_applicability_exclusion(self):
        # High score, meta-analysis, verified non-retracted, low paper validity floor, calibrated contract -> still VALID_BUT_INELIGIBLE
        gate = self._gate(min_paper_validity=0.01)
        docs = [
            EvidenceItem(
                source_id="AN-CAL",
                title="C57BL/6 Mice Infarct Meta-Analysis",
                text="In C57BL/6 mice, treatment X improved infarct recovery.",
                score=0.99,
                metadata={"year": 2026, "study_type": "meta_analysis", "is_retracted": False, "retraction_verified": True},
            ),
            EvidenceItem(
                source_id="HELA-CAL",
                title="HeLa Cell Line Meta-Analysis",
                text="HeLa cell culture treated with agent X showed lower apoptosis.",
                score=0.99,
                metadata={"year": 2026, "study_type": "meta_analysis", "is_retracted": False, "retraction_verified": True},
            ),
        ]
        res = gate.evaluate(self.HIGH_QUERY, docs)
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res.valid_evidence), 2)
        self.assertEqual(len(res.ineligible_evidence), 2)
        self.assertEqual(len(res.eligible_evidence), 0)
        self.assertEqual(len(res.quorum_evidence), 0)
        self.assertTrue(all(r["status"] == EligibilityStatus.VALID_BUT_INELIGIBLE.value for r in res.eligibility_records))
        _assert_result_accounting_consistent(self, res)

    def test_06_quarantined_evidence_cannot_reenter_quorum(self):
        gate = self._gate()
        docs = [
            EvidenceItem(
                source_id="RET-1",
                title="RETRACTED: Adult AMI Trial",
                text="This article has been retracted. Randomized controlled trial in adults improved survival.",
                score=0.99,
                metadata={"year": 2026, "study_type": "rct", "is_retracted": True, "retraction_verified": True},
            ),
            EvidenceItem(
                source_id="SUB-1",
                title="Low Relevance Adult Study",
                text="Randomized controlled trial in adults.",
                score=0.20,
                metadata={"year": 2026, "study_type": "rct"},
            ),
            EvidenceItem(
                source_id="HUM-OK",
                title="Valid Adult Trial",
                text="Randomized controlled trial in 250 adult patients improved survival.",
                score=0.95,
                metadata={"year": 2026, "study_type": "rct", "is_retracted": False, "retraction_verified": True},
            ),
        ]
        res = gate.evaluate(self.HIGH_QUERY, docs)
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual([d["source_id"] for d in res.quarantined_evidence], ["RET-1", "SUB-1"])
        self.assertEqual([d["source_id"] for d in res.quorum_evidence], ["HUM-OK"])
        statuses = {r["source_id"]: r["status"] for r in res.eligibility_records}
        self.assertEqual(statuses["RET-1"], EligibilityStatus.QUARANTINED.value)
        self.assertEqual(statuses["SUB-1"], EligibilityStatus.QUARANTINED.value)
        self.assertEqual(statuses["HUM-OK"], EligibilityStatus.QUORUM_ELIGIBLE.value)
        _assert_result_accounting_consistent(self, res)

    def test_07_expression_of_concern_policy_is_respected(self):
        eoc_docs = [
            EvidenceItem(
                source_id="EOC-A",
                title="Adult AMI Trial 1",
                text="Editorial Expression of Concern: data review. Randomized controlled trial in adults improved survival.",
                score=0.95,
                metadata={"year": 2025, "study_type": "rct", "has_expression_of_concern": True},
            ),
            EvidenceItem(
                source_id="HUM-B",
                title="Adult AMI Trial 2",
                text="Randomized controlled trial in 300 adult patients reduced mortality.",
                score=0.94,
                metadata={"year": 2025, "study_type": "rct"},
            ),
        ]
        # Quarantined by default
        res_q = self._gate(quarantine_eoc=True).evaluate(self.HIGH_QUERY, eoc_docs)
        self.assertEqual(res_q.decision, GateDecision.ABSTAIN)
        self.assertEqual({r["source_id"]: r["status"] for r in res_q.eligibility_records}["EOC-A"], EligibilityStatus.QUARANTINED.value)
        _assert_result_accounting_consistent(self, res_q)

        # Unquarantined yet excluded from quorum
        res_excl = self._gate(quarantine_eoc=False, retracted_penalty=0.8).evaluate(self.HIGH_QUERY, eoc_docs)
        self.assertEqual(res_excl.decision, GateDecision.ABSTAIN)
        self.assertEqual({r["source_id"]: r["status"] for r in res_excl.eligibility_records}["EOC-A"], EligibilityStatus.VALID_BUT_INELIGIBLE.value)
        _assert_result_accounting_consistent(self, res_excl)

        # Explicitly permitted in quorum
        allow_eoc = ApplicabilityPolicyConfig()
        allow_eoc.high_risk.allow_expression_of_concern_in_quorum = True
        res_ok = self._gate(policy=allow_eoc, quarantine_eoc=False, retracted_penalty=0.8).evaluate(self.HIGH_QUERY, eoc_docs)
        self.assertEqual(res_ok.decision, GateDecision.ANSWER)
        self.assertEqual({r["source_id"]: r["status"] for r in res_ok.eligibility_records}["EOC-A"], EligibilityStatus.QUORUM_ELIGIBLE.value)
        _assert_result_accounting_consistent(self, res_ok)

    def test_08_09_10_secondary_data_human_derived_and_valid_human_answer(self):
        ehr = EvidenceItem(
            source_id="EHR-1",
            title="EHR Cohort Study",
            text="Retrospective EHR cohort study of hospital records from 4000 diabetic patients showed improved survival.",
            score=0.95,
            metadata={"year": 2025},
        )
        hela = EvidenceItem(
            source_id="HELA-1",
            title="HeLa Assay",
            text="HeLa cell line assay showed improved marker response.",
            score=0.96,
            metadata={"year": 2025, "study_type": "cohort"},
        )
        hum1 = EvidenceItem(
            source_id="HUM-1",
            title="AMI RCT 1",
            text="Double-blind randomized controlled trial in 400 adult patients reduced mortality.",
            score=0.95,
            metadata={"year": 2025, "study_type": "rct", "is_retracted": False, "retraction_verified": True},
        )
        hum2 = EvidenceItem(
            source_id="HUM-2",
            title="AMI RCT 2",
            text="Multicenter randomized controlled trial in 350 adult patients improved survival.",
            score=0.94,
            metadata={"year": 2025, "study_type": "rct", "is_retracted": False, "retraction_verified": True},
        )

        # Default HIGH excludes EHR and HeLa
        res_def = self._gate().evaluate(self.HIGH_QUERY, [ehr, hela, hum1])
        self.assertEqual(res_def.decision, GateDecision.ABSTAIN)
        statuses_def = {r["source_id"]: r["status"] for r in res_def.eligibility_records}
        self.assertEqual(statuses_def["EHR-1"], EligibilityStatus.VALID_BUT_INELIGIBLE.value)
        self.assertEqual(statuses_def["HELA-1"], EligibilityStatus.VALID_BUT_INELIGIBLE.value)
        self.assertEqual(statuses_def["HUM-1"], EligibilityStatus.QUORUM_ELIGIBLE.value)
        _assert_result_accounting_consistent(self, res_def)

        # Allowing secondary data admits EHR yet keeps HeLa excluded
        allow_sec = ApplicabilityPolicyConfig()
        allow_sec.high_risk.allow_human_secondary_data = True
        res_sec = self._gate(policy=allow_sec).evaluate(self.HIGH_QUERY, [ehr, hela, hum1])
        self.assertEqual(res_sec.decision, GateDecision.ANSWER)
        statuses_sec = {r["source_id"]: r["status"] for r in res_sec.eligibility_records}
        self.assertEqual(statuses_sec["EHR-1"], EligibilityStatus.QUORUM_ELIGIBLE.value)
        self.assertEqual(statuses_sec["HELA-1"], EligibilityStatus.VALID_BUT_INELIGIBLE.value)
        self.assertEqual(statuses_sec["HUM-1"], EligibilityStatus.QUORUM_ELIGIBLE.value)
        _assert_result_accounting_consistent(self, res_sec)

        # Two valid human trials authorize ANSWER
        res_ans = self._gate().evaluate(self.HIGH_QUERY, [hum1, hum2])
        self.assertEqual(res_ans.decision, GateDecision.ANSWER)
        self.assertTrue(all(r["status"] == EligibilityStatus.QUORUM_ELIGIBLE.value for r in res_ans.eligibility_records))
        _assert_result_accounting_consistent(self, res_ans)

    def test_11_mixed_evidence_and_eligible_non_quorum_partition_accounting(self):
        gate = self._gate()
        docs = [
            EvidenceItem(source_id="MIX-INV", title="Bad Score RCT", text="Randomized controlled trial in adults.", score=float("nan"), metadata={"year": 2025, "study_type": "rct"}),
            EvidenceItem(source_id="MIX-RET", title="RETRACTED: Study", text="This article has been retracted.", score=0.95, metadata={"year": 2025, "study_type": "rct", "is_retracted": True}),
            EvidenceItem(source_id="MIX-ANI", title="Mouse Infarct Study", text="C57BL/6 mice treated with drug X.", score=0.95, metadata={"year": 2025, "study_type": "meta_analysis"}),
            EvidenceItem(source_id="MIX-H1", title="Human RCT 1", text="Randomized controlled trial in 300 adult patients improved survival.", score=0.94, metadata={"year": 2025, "study_type": "rct"}),
            EvidenceItem(source_id="MIX-H2", title="Human RCT 2", text="Double-blind randomized trial in 280 adult patients reduced mortality.", score=0.93, metadata={"year": 2025, "study_type": "rct"}),
        ]
        res = gate.evaluate(self.HIGH_QUERY, docs)
        self.assertEqual(res.decision, GateDecision.ANSWER)
        statuses = {r["source_id"]: r["status"] for r in res.eligibility_records}
        self.assertEqual(statuses, {
            "MIX-INV": EligibilityStatus.INVALID.value,
            "MIX-RET": EligibilityStatus.QUARANTINED.value,
            "MIX-ANI": EligibilityStatus.VALID_BUT_INELIGIBLE.value,
            "MIX-H1": EligibilityStatus.QUORUM_ELIGIBLE.value,
            "MIX-H2": EligibilityStatus.QUORUM_ELIGIBLE.value,
        })
        self.assertEqual(res.to_dict()["invalid_count"], 1)
        self.assertEqual(res.to_dict()["invalid_source_ids"], ["MIX-INV"])
        self.assertEqual([d["source_id"] for d in res.quorum_evidence], ["MIX-H1", "MIX-H2"])
        _assert_result_accounting_consistent(self, res)

        # Also verify ELIGIBLE (is_eligible=True, counted_in_quorum=False) keeps item out of quorum
        class ContextOnlyGate(TriStateEvidenceGate):
            @staticmethod
            def _evaluate_candidate_applicability_policy(category, snapshot, has_eoc, tier_policy, risk_level, enforcement_active):
                if category == "HUMAN_SECONDARY_DATA":
                    return True, False, "ELIGIBLE_CONTEXT_ONLY", [ReasonCode.HUMAN_SECONDARY_DATA]
                return TriStateEvidenceGate._evaluate_candidate_applicability_policy(
                    category, snapshot, has_eoc, tier_policy, risk_level, enforcement_active
                )

        cgate = ContextOnlyGate(
            metadata_validator=MetadataExtractor(config=MetadataConfig(reference_year=2026)),
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=_calibrated_cosine_contract(),
            ),
        )
        ehr_ctx = EvidenceItem(
            source_id="EHR-CTX",
            title="EHR Context Study",
            text="Retrospective EHR cohort study of hospital records from 5000 diabetic patients showed improved survival.",
            score=0.95,
            metadata={"year": 2025},
        )
        cres = cgate.evaluate(self.HIGH_QUERY, [docs[3], ehr_ctx])
        self.assertEqual(cres.decision, GateDecision.ABSTAIN)
        cstatuses = {r["source_id"]: r["status"] for r in cres.eligibility_records}
        self.assertEqual(cstatuses["MIX-H1"], EligibilityStatus.QUORUM_ELIGIBLE.value)
        self.assertEqual(cstatuses["EHR-CTX"], EligibilityStatus.ELIGIBLE.value)
        self.assertEqual([d["source_id"] for d in cres.eligible_evidence], ["MIX-H1", "EHR-CTX"])
        self.assertEqual([d["source_id"] for d in cres.quorum_evidence], ["MIX-H1"])
        _assert_result_accounting_consistent(self, cres)

    def test_12_13_excluded_valid_participates_in_conflict_while_invalid_and_quarantined_never_do(self):
        captured_conflict_inputs = []

        class SpyConflictDetector:
            def __init__(self):
                from medisphere_evidence.conflict import ClinicalConflictDetector
                self._inner = ClinicalConflictDetector()

            def detect_conflicts(self, docs):
                captured_conflict_inputs.append([d["source_id"] for d in docs])
                return self._inner.detect_conflicts(docs)

        # 12: Excluded valid opposing animal studies still trigger CONFLICT
        spy1 = SpyConflictDetector()
        gate1 = self._gate(conflict_detector=spy1)
        res_conf = gate1.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(source_id="AN-P", title="Agent X Significantly Improved Survival in Mice", text="In C57BL/6 mice, Agent X significantly improved survival.", score=0.95, metadata={"year": 2025, "study_type": "meta_analysis"}),
                EvidenceItem(source_id="AN-N", title="Agent X Failed to Improve Survival in Mice", text="In C57BL/6 mice, Agent X failed to improve survival.", score=0.94, metadata={"year": 2025, "study_type": "meta_analysis"}),
            ],
        )
        self.assertEqual(res_conf.decision, GateDecision.CONFLICT)
        self.assertEqual(captured_conflict_inputs, [["AN-P", "AN-N"]])
        _assert_result_accounting_consistent(self, res_conf)

        # 13: Opposing INVALID and RETRACTED items never enter conflict_detector
        captured_conflict_inputs.clear()
        spy2 = SpyConflictDetector()
        gate2 = self._gate(conflict_detector=spy2)
        res_clean = gate2.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(source_id="HUM-P", title="Agent X Significantly Improved Survival in Adults", text="Randomized controlled trial in adults significantly improved survival.", score=0.95, metadata={"year": 2025, "study_type": "rct"}),
                EvidenceItem(source_id="HUM-P2", title="Agent X Demonstrated Efficacy in Adults", text="Randomized controlled trial in adults demonstrated efficacy and improved survival.", score=0.94, metadata={"year": 2025, "study_type": "rct"}),
                EvidenceItem(source_id="INV-OPP", title="Agent X Failed to Improve Survival in Adults", text="Randomized controlled trial in adults failed to improve survival.", score=float("nan"), metadata={"year": 2025, "study_type": "rct"}),
                EvidenceItem(source_id="RET-OPP", title="RETRACTED: Agent X Failed to Improve Survival", text="This article has been retracted. Failed to improve survival in adults.", score=0.99, metadata={"year": 2025, "study_type": "rct", "is_retracted": True}),
            ],
        )
        self.assertEqual(res_clean.decision, GateDecision.ANSWER)
        self.assertEqual(captured_conflict_inputs, [["HUM-P", "HUM-P2"]])
        _assert_result_accounting_consistent(self, res_clean)

    def test_14_15_16_17_disabled_and_high_risk_only_modes_and_empty_accounting(self):
        animal_docs = [
            EvidenceItem(source_id="M1", title="Mouse Study 1", text="C57BL/6 mice improved survival.", score=0.95, metadata={"year": 2025, "study_type": "rct"}),
            EvidenceItem(source_id="M2", title="Rat Study 2", text="Wistar rats reduced mortality.", score=0.94, metadata={"year": 2025, "study_type": "rct"}),
        ]

        # 14. DISABLED mode preserves Phase 4 observational behavior
        res_dis = self._gate(policy=ApplicabilityPolicyConfig(mode=ApplicabilityEnforcementMode.DISABLED)).evaluate(self.HIGH_QUERY, animal_docs)
        self.assertEqual(res_dis.decision, GateDecision.ANSWER)
        self.assertIn(ReasonCode.APPLICABILITY_ENFORCEMENT_DISABLED, res_dis.reason_codes)
        self.assertTrue(all(r["status"] == EligibilityStatus.QUORUM_ELIGIBLE.value for r in res_dis.eligibility_records))
        _assert_result_accounting_consistent(self, res_dis)

        # 15. HIGH_RISK_ONLY ignores strict LOW/MEDIUM overrides while enforcing HIGH
        strict_low = RiskTierApplicabilityPolicy(enforce_eligibility=True, require_human_applicability=True, allow_animal=False)
        high_only = ApplicabilityPolicyConfig(mode=ApplicabilityEnforcementMode.HIGH_RISK_ONLY, low_risk=strict_low, medium_risk=strict_low)
        res_low = self._gate(policy=high_only).evaluate(self.LOW_QUERY, animal_docs)
        res_high = self._gate(policy=high_only).evaluate(self.HIGH_QUERY, animal_docs)
        self.assertEqual(res_low.decision, GateDecision.ANSWER)
        self.assertEqual(res_high.decision, GateDecision.ABSTAIN)
        _assert_result_accounting_consistent(self, res_low)
        _assert_result_accounting_consistent(self, res_high)

        # 16 & 17. Empty evidence accounting and strict JSON
        res_empty = self._gate().evaluate(self.HIGH_QUERY, [])
        self.assertEqual(res_empty.decision, GateDecision.ABSTAIN)
        self.assertEqual(res_empty.eligibility_records, [])
        _assert_result_accounting_consistent(self, res_empty)


if __name__ == "__main__":
    unittest.main(verbosity=2)
