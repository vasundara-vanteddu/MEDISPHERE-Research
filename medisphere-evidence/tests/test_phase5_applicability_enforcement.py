"""
Comprehensive Phase 5 tests for configurable applicability enforcement inside
TriStateEvidenceGate (scenarios A through R).
"""

import importlib.util
import json
from pathlib import Path
import unittest

from medisphere_evidence import (
    ApplicabilityEnforcementMode,
    ApplicabilityPolicyConfig,
    CalibrationProvenance,
    EvidenceItem,
    GateConfig,
    GateDecision,
    MetadataConfig,
    MetadataExtractor,
    ReasonCode,
    RiskLevel,
    RiskTierApplicabilityPolicy,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    TriStateEvidenceGate,
    ValidityConfig,
)


def _calibrated_cosine_contract(contract_id: str = "phase5-cos") -> ScoreContract:
    return ScoreContract(
        contract_id=contract_id,
        scale_name=ScoreScale.COSINE_SIMILARITY.value,
        normalization_method="cosine_clamped_[0,1]",
        domain_min=-1.0,
        domain_max=1.0,
        is_bounded=True,
        is_calibrated=True,
        calibration_provenance=CalibrationProvenance(
            method="isotonic_calibration",
            calibration_dataset="synthetic-phase5-split",
        ),
        allows_high_risk=True,
    )


def _calibrated_logit_contract(contract_id: str = "phase5-logit") -> ScoreContract:
    return ScoreContract(
        contract_id=contract_id,
        scale_name=ScoreScale.CROSS_ENCODER_LOGIT.value,
        normalization_method="logistic_sigmoid",
        is_bounded=False,
        is_calibrated=True,
        calibration_provenance=CalibrationProvenance(
            method="temperature_scaling",
            calibration_dataset="synthetic-phase5-logit",
        ),
        allows_high_risk=True,
    )


def _load_host_tri_state_gate():
    wrapper_path = Path(__file__).resolve().parents[2] / "evidence" / "tri_state_gate.py"
    if not wrapper_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("host_tri_state_gate", str(wrapper_path))
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestPhase5ApplicabilityEnforcement(unittest.TestCase):
    HIGH_QUERY = "Emergency treatment for acute myocardial infarction"
    MED_QUERY = "Metformin dosage adjustment in moderate chronic kidney disease"
    LOW_QUERY = "What is the cellular pathophysiology of myocardial ischemia?"

    def _cosine_gate(
        self,
        *,
        policy: ApplicabilityPolicyConfig | None = None,
        quarantine_eoc: bool = True,
        retracted_penalty: float = 0.0,
    ) -> TriStateEvidenceGate:
        return TriStateEvidenceGate(
            metadata_validator=MetadataExtractor(
                config=MetadataConfig(reference_year=2026, retracted_weight_penalty=retracted_penalty)
            ),
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=_calibrated_cosine_contract(),
                validity=ValidityConfig(reference_year=2026, retracted_weight_penalty=retracted_penalty),
                applicability_policy=policy or ApplicabilityPolicyConfig(),
                quarantine_expression_of_concern=quarantine_eoc,
            ),
        )

    def test_A_in_vitro_papers_cannot_authorize_high_risk_answer(self):
        gate = TriStateEvidenceGate(config=GateConfig(score_contract=_calibrated_logit_contract()))
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="IV-1",
                    title="In vitro cardiomyocyte assay 2024",
                    text="In vitro cell culture experiment showed improved cell viability.",
                    score=9.5,
                    metadata={"year": 2024, "study_type": "rct"},
                ),
                EvidenceItem(
                    source_id="IV-2",
                    title="Cultured cardiac cells assay 2024",
                    text="Cultured cell line assay showed protective effect.",
                    score=9.2,
                    metadata={"year": 2024, "study_type": "rct"},
                ),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res.verified_evidence), 0)
        self.assertEqual(len(res.valid_evidence), 2)
        self.assertEqual(len(res.ineligible_evidence), 2)
        self.assertEqual(len(res.quorum_evidence), 0)
        self.assertIn(ReasonCode.APPLICABILITY_ENFORCEMENT_APPLIED, res.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE, res.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_QUORUM, res.reason_codes)

    def test_B_high_scoring_animal_papers_cannot_authorize_high_risk_answer(self):
        gate = self._cosine_gate()
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="AN-1",
                    title="Murine MI Study 2025",
                    text="C57BL/6 mice treated with agent X showed reduced infarct size.",
                    score=0.98,
                    metadata={"year": 2025, "study_type": "meta_analysis"},
                ),
                EvidenceItem(
                    source_id="AN-2",
                    title="Rat Ischemia Model 2025",
                    text="Wistar rats treated with agent X showed improved cardiac output.",
                    score=0.97,
                    metadata={"year": 2025, "study_type": "meta_analysis"},
                ),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res.verified_evidence), 0)
        self.assertEqual(len(res.valid_evidence), 2)
        self.assertEqual(len(res.ineligible_evidence), 2)
        self.assertIn(ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK, res.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE, res.reason_codes)

    def test_C_computational_papers_cannot_authorize_high_risk_answer(self):
        gate = self._cosine_gate()
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="COMP-1",
                    title="Molecular Dynamics Simulation 2025",
                    text="Molecular dynamics and docking simulation of Ligand X.",
                    score=0.99,
                    metadata={"year": 2025},
                ),
                EvidenceItem(
                    source_id="COMP-2",
                    title="Synthetic Dataset Simulation 2025",
                    text="Computational study using synthetic dataset simulation of myocardial perfusion.",
                    score=0.96,
                    metadata={"year": 2025},
                ),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res.ineligible_evidence), 2)
        self.assertIn(ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK, res.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE, res.reason_codes)

    def test_D_human_derived_cell_lines_never_count_as_human_participants(self):
        gate = self._cosine_gate()
        # Even 1 genuine human RCT + 1 HeLa paper must ABSTAIN (1/2 quorum)
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="HUM-1",
                    title="Adult AMI Randomized Controlled Trial",
                    text="In this randomized controlled trial, 300 adult patients had improved survival.",
                    score=0.95,
                    metadata={"year": 2025, "study_type": "rct"},
                ),
                EvidenceItem(
                    source_id="HELA-1",
                    title="HeLa cell culture assay",
                    text="HeLa cell culture treated with agent X showed lower apoptosis.",
                    score=0.96,
                    metadata={"year": 2025, "study_type": "cohort"},
                ),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual([d["source_id"] for d in res.eligible_evidence], ["HUM-1"])
        self.assertEqual([d["source_id"] for d in res.ineligible_evidence], ["HELA-1"])
        self.assertIn(ReasonCode.HUMAN_DERIVED_MATERIAL_EXCLUDED_FROM_QUORUM, res.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE, res.reason_codes)

    def test_E_human_secondary_data_follows_configured_policy_distinct_from_cells(self):
        ehr_docs = [
            EvidenceItem(
                source_id="EHR-1",
                title="Retrospective EHR cohort study of hospital records",
                text="Retrospective EHR cohort study of hospital records from 5000 diabetic patients showed reduced mortality.",
                score=0.95,
                metadata={"year": 2025},
            ),
            EvidenceItem(
                source_id="EHR-2",
                title="NHANES Registry Cohort Analysis",
                text="Cohort study of NHANES claims database and patient records showed improved survival.",
                score=0.94,
                metadata={"year": 2025},
            ),
        ]

        # Default HIGH risk excludes secondary data
        res_default = self._cosine_gate().evaluate(self.HIGH_QUERY, ehr_docs)
        self.assertEqual(res_default.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY, res_default.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE, res_default.reason_codes)

        # Explicitly permitting HUMAN_SECONDARY_DATA on HIGH risk accepts EHR evidence
        allow_ehr_policy = ApplicabilityPolicyConfig()
        allow_ehr_policy.high_risk.allow_human_secondary_data = True
        res_allowed = self._cosine_gate(policy=allow_ehr_policy).evaluate(self.HIGH_QUERY, ehr_docs)
        self.assertEqual(res_allowed.decision, GateDecision.ANSWER)
        self.assertEqual(len(res_allowed.quorum_evidence), 2)
        self.assertIn(ReasonCode.HUMAN_SECONDARY_DATA_ACCEPTED_BY_POLICY, res_allowed.reason_codes)

        # Even with allow_human_secondary_data=True, human-derived HeLa cells stay excluded
        mixed_ehr_hela = [
            ehr_docs[0],
            EvidenceItem(
                source_id="HELA-X",
                title="HeLa cell line apoptosis",
                text="HeLa cell line treated with agent X showed lower apoptosis.",
                score=0.96,
                metadata={"year": 2025, "study_type": "cohort"},
            ),
        ]
        res_still_blocked = self._cosine_gate(policy=allow_ehr_policy).evaluate(self.HIGH_QUERY, mixed_ehr_hela)
        self.assertEqual(res_still_blocked.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.HUMAN_DERIVED_MATERIAL_EXCLUDED_FROM_QUORUM, res_still_blocked.reason_codes)

    def test_F_genuine_human_participants_qualify_and_exclude_extra_animal_from_quorum(self):
        gate = self._cosine_gate()
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="RCT-1",
                    title="AMI Reperfusion Trial 1",
                    text="Double-blind randomized controlled trial in 400 adult patients reduced mortality.",
                    score=0.95,
                    metadata={"year": 2025, "study_type": "rct"},
                ),
                EvidenceItem(
                    source_id="RCT-2",
                    title="AMI Reperfusion Meta-Analysis",
                    text="Systematic review and meta-analysis of 10 randomized trials in adults improved survival.",
                    score=0.93,
                    metadata={"year": 2024, "study_type": "meta_analysis"},
                ),
                EvidenceItem(
                    source_id="MOUSE-EXTRA",
                    title="Mouse Myocardial Infarction Model",
                    text="C57BL/6 mice treated daily showed reduced infarct size.",
                    score=0.99,
                    metadata={"year": 2026, "study_type": "meta_analysis"},
                ),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertEqual([d["source_id"] for d in res.verified_evidence], ["RCT-1", "RCT-2"])
        self.assertEqual([d["source_id"] for d in res.quorum_evidence], ["RCT-1", "RCT-2"])
        self.assertEqual([d["source_id"] for d in res.ineligible_evidence], ["MOUSE-EXTRA"])
        self.assertEqual(len(res.valid_evidence), 3)
        # cumulative_validity reflects ONLY eligible quorum papers (RCT-1 + RCT-2)
        expected_quorum_cv = sum(d["composite_validity"] for d in res.quorum_evidence)
        self.assertAlmostEqual(res.cumulative_validity, expected_quorum_cv, places=6)

    def test_G_mixed_evidence_excluded_from_high_risk_quorum_by_default(self):
        mixed_docs = [
            EvidenceItem(
                source_id="MIX-1",
                title="Translational AMI Study",
                text="Study containing a mouse experiment and an independent prospective cohort of 120 adults. Prospective cohort study design.",
                score=0.96,
                metadata={"year": 2025},
            ),
            EvidenceItem(
                source_id="MIX-2",
                title="PDX Therapy Evaluation",
                text="Comprehensive review of patient-derived xenograft tumor growth inhibition in NSG mice.",
                score=0.95,
                metadata={"year": 2025},
            ),
        ]
        res = self._cosine_gate().evaluate(self.HIGH_QUERY, mixed_docs)
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res.ineligible_evidence), 2)
        self.assertIn(ReasonCode.MIXED_APPLICABILITY_EXCLUDED_FROM_QUORUM, res.reason_codes)

    def test_H_unknown_applicability_excluded_on_high_risk(self):
        gate = self._cosine_gate()
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="UNK-1",
                    title="Biomarker Dynamics",
                    text="Comprehensive review of regulatory mediators in signaling.",
                    score=0.95,
                    metadata={"year": 2025},
                ),
                EvidenceItem(
                    source_id="UNK-2",
                    title="Pathway Analysis",
                    text="Narrative review of signaling mediator measurements.",
                    score=0.94,
                    metadata={"year": 2025},
                ),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.UNKNOWN_APPLICABILITY_EXCLUDED_FROM_QUORUM, res.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE, res.reason_codes)

    def test_I_J_K_excluded_sources_preserved_and_participate_in_conflict_detection(self):
        gate = self._cosine_gate()

        # K1: Two high-validity opposing animal papers on HIGH risk -> genuine CONFLICT (not lost!)
        animal_conflict = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="AN-POS",
                    title="Agent X Significantly Improved Survival in Murine AMI",
                    text="In C57BL/6 mice, Agent X significantly improved survival in myocardial ischemia.",
                    score=0.95,
                    metadata={"year": 2025, "study_type": "meta_analysis"},
                ),
                EvidenceItem(
                    source_id="AN-NEG",
                    title="Agent X Failed to Improve Survival in Murine AMI",
                    text="In C57BL/6 mice, Agent X failed to improve survival in myocardial ischemia.",
                    score=0.94,
                    metadata={"year": 2025, "study_type": "meta_analysis"},
                ),
            ],
        )
        self.assertEqual(animal_conflict.decision, GateDecision.CONFLICT)
        self.assertTrue(animal_conflict.conflict_assessment.has_conflict)
        self.assertEqual(len(animal_conflict.ineligible_evidence), 2)
        self.assertEqual(len(animal_conflict.valid_evidence), 2)
        self.assertIn(ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK, animal_conflict.reason_codes)
        self.assertIn(ReasonCode.CLINICAL_CONFLICT_DETECTED, animal_conflict.reason_codes)

        # Trace must contain excluded sources with applicability, eligibility status, and policy
        enf_step = next(s for s in animal_conflict.trace if s.stage == "applicability_enforcement")
        self.assertEqual(len(enf_step.details["excluded_source_ids"]), 2)
        self.assertEqual(enf_step.details["items"][0]["eligibility_status"], "EXCLUDED_ANIMAL")
        self.assertIn("NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK", enf_step.details["items"][0]["exclusion_reason_codes"])
        self.assertIn("policy_used", enf_step.details)

        # K2: 1 human RCT + 1 excluded EHR paper opposing on survival -> CONFLICT preserved
        mixed_conflict = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="RCT-POS",
                    title="Agent X Significantly Improved Survival in Adult AMI",
                    text="Randomized controlled trial in adults showed Agent X significantly improved survival.",
                    score=0.95,
                    metadata={"year": 2025, "study_type": "rct"},
                ),
                EvidenceItem(
                    source_id="EHR-NEG",
                    title="Agent X Failed to Improve Survival in Adult AMI",
                    text="Retrospective EHR cohort study of hospital records from 5000 diabetic patients showed Agent X failed to improve survival.",
                    score=0.94,
                    metadata={"year": 2025},
                ),
            ],
        )
        self.assertEqual(mixed_conflict.decision, GateDecision.CONFLICT)
        self.assertEqual([d["source_id"] for d in mixed_conflict.ineligible_evidence], ["EHR-NEG"])
        self.assertIn(ReasonCode.HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY, mixed_conflict.reason_codes)

        # Non-contradictory 1 human + 1 opposing mouse -> POPULATION_DIVERGENCE, NOT invented conflict -> ABSTAIN
        species_div = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="HUM-A",
                    title="Agent X Failed to Improve Survival in Adult AMI",
                    text="Randomized controlled trial in adult patients failed to improve survival.",
                    score=0.95,
                    metadata={"year": 2025, "study_type": "rct"},
                ),
                EvidenceItem(
                    source_id="MOU-A",
                    title="Agent X Significantly Improved Survival in Murine Models",
                    text="In murine models, Agent X significantly improved survival.",
                    score=0.94,
                    metadata={"year": 2025, "study_type": "meta_analysis"},
                ),
            ],
        )
        self.assertEqual(species_div.decision, GateDecision.ABSTAIN)
        self.assertFalse(species_div.conflict_assessment.has_conflict)
        self.assertIn(ReasonCode.POPULATION_DIVERGENCE, species_div.reason_codes)
        self.assertIn(ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE, species_div.reason_codes)

    def test_L_expression_of_concern_quorum_policy(self):
        eoc_docs = [
            EvidenceItem(
                source_id="EOC-1",
                title="AMI Trial 1",
                text="Editorial Expression of Concern: data review ongoing. Randomized controlled trial in adults improved survival.",
                score=0.95,
                metadata={"year": 2025, "study_type": "rct", "has_expression_of_concern": True},
            ),
            EvidenceItem(
                source_id="RCT-OK",
                title="AMI Trial 2",
                text="Randomized controlled trial in adults improved survival.",
                score=0.94,
                metadata={"year": 2025, "study_type": "rct"},
            ),
        ]

        # Default: EoC quarantined and excluded from quorum -> 1/2 -> ABSTAIN
        res_def = self._cosine_gate().evaluate(self.HIGH_QUERY, eoc_docs)
        self.assertEqual(res_def.decision, GateDecision.ABSTAIN)
        self.assertIn("EOC-1", res_def.uncertainty.expression_of_concern_excluded_sources)
        self.assertIn(ReasonCode.EXPRESSION_OF_CONCERN_EXCLUDED_FROM_QUORUM, res_def.reason_codes)

        # Unquarantined EoC with non-zero validity, allow_expression_of_concern_in_quorum=False -> excluded at Stage 3b -> ABSTAIN
        res_policy_excl = self._cosine_gate(quarantine_eoc=False, retracted_penalty=0.8).evaluate(self.HIGH_QUERY, eoc_docs)
        self.assertEqual(res_policy_excl.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res_policy_excl.valid_evidence), 2)
        self.assertEqual([d["source_id"] for d in res_policy_excl.ineligible_evidence], ["EOC-1"])
        self.assertIn(ReasonCode.EXPRESSION_OF_CONCERN_EXCLUDED_FROM_QUORUM, res_policy_excl.reason_codes)

        # Explicit opt-in allow_expression_of_concern_in_quorum=True & quarantine_eoc=False -> admitted with warning
        allow_eoc_policy = ApplicabilityPolicyConfig()
        allow_eoc_policy.high_risk.allow_expression_of_concern_in_quorum = True
        res_allowed = self._cosine_gate(
            policy=allow_eoc_policy,
            quarantine_eoc=False,
            retracted_penalty=0.8,
        ).evaluate(self.HIGH_QUERY, eoc_docs)
        self.assertEqual(res_allowed.decision, GateDecision.ANSWER)
        self.assertEqual(len(res_allowed.quorum_evidence), 2)
        self.assertTrue(any("expression of concern" in w.lower() for w in res_allowed.uncertainty.warnings))

    def test_M_unverified_retraction_never_treated_as_verified(self):
        gate = self._cosine_gate()
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="UNV-1",
                    title="AMI RCT 1",
                    text="Randomized controlled trial in adults improved survival.",
                    score=0.95,
                    metadata={"year": 2025, "study_type": "rct", "is_retracted": False},
                ),
                EvidenceItem(
                    source_id="UNV-2",
                    title="AMI RCT 2",
                    text="Randomized controlled trial in adults reduced mortality.",
                    score=0.94,
                    metadata={"year": 2025, "study_type": "rct", "is_retracted": False},
                ),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertEqual(res.uncertainty.unverified_retraction_sources, ["UNV-1", "UNV-2"])
        self.assertIn(ReasonCode.UNVERIFIED_RETRACTION_STATUS, res.reason_codes)

    def test_N_low_and_medium_risk_configurable_policies(self):
        animal_docs = [
            EvidenceItem(
                source_id="AN-L1",
                title="Murine Myocardial Signaling",
                text="C57BL/6 mice exhibited altered AMPK pathway activation.",
                score=0.92,
                metadata={"year": 2025, "study_type": "preclinical"},
            ),
            EvidenceItem(
                source_id="AN-L2",
                title="Mouse Ischemia Study",
                text="Murine model demonstrated cellular recovery.",
                score=0.90,
                metadata={"year": 2025, "study_type": "preclinical"},
            ),
        ]

        # Default LOW permits nonhuman with scope warning
        res_low_def = self._cosine_gate().evaluate(self.LOW_QUERY, animal_docs)
        self.assertEqual(res_low_def.decision, GateDecision.ANSWER)
        self.assertTrue(any("permitted" in w.lower() for w in res_low_def.uncertainty.warnings))

        # Strict LOW requiring human applicability excludes animal and ABSTAINs
        strict_low = ApplicabilityPolicyConfig()
        strict_low.low_risk = RiskTierApplicabilityPolicy(
            enforce_eligibility=True,
            require_human_applicability=True,
            allow_human_participants=True,
            allow_animal=False,
        )
        res_low_strict = self._cosine_gate(policy=strict_low).evaluate(self.LOW_QUERY, animal_docs)
        self.assertEqual(res_low_strict.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_BY_POLICY, res_low_strict.reason_codes)

        # MEDIUM risk with abstain_on_unknown=True abstains on UNKNOWN docs
        abstain_unk_med = ApplicabilityPolicyConfig()
        abstain_unk_med.medium_risk.abstain_on_unknown = True
        unk_docs = [
            EvidenceItem(source_id="U1", title="Signaling Note 1", text="Comprehensive review of mediators measured.", score=0.92, metadata={"year": 2025}),
            EvidenceItem(source_id="U2", title="Signaling Note 2", text="Narrative review of pathway kinetics.", score=0.91, metadata={"year": 2025}),
        ]
        res_med_unk = self._cosine_gate(policy=abstain_unk_med).evaluate(self.MED_QUERY, unk_docs)
        self.assertEqual(res_med_unk.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.UNKNOWN_APPLICABILITY_EXCLUDED_FROM_QUORUM, res_med_unk.reason_codes)

        # HIGH_RISK_ONLY ignores strict LOW setting while keeping HIGH enforced
        high_only = ApplicabilityPolicyConfig(
            mode=ApplicabilityEnforcementMode.HIGH_RISK_ONLY,
            low_risk=strict_low.low_risk,
        )
        res_high_only_low = self._cosine_gate(policy=high_only).evaluate(self.LOW_QUERY, animal_docs)
        self.assertEqual(res_high_only_low.decision, GateDecision.ANSWER)

    def test_O_disabled_mode_preserves_phase4_observational_behavior(self):
        gate = self._cosine_gate(
            policy=ApplicabilityPolicyConfig(mode=ApplicabilityEnforcementMode.DISABLED)
        )
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(source_id="A1", title="Mouse Study 1", text="C57BL/6 mice improved survival.", score=0.95, metadata={"year": 2025, "study_type": "rct"}),
                EvidenceItem(source_id="A2", title="Mouse Study 2", text="Wistar rats improved survival.", score=0.94, metadata={"year": 2025, "study_type": "rct"}),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertEqual(len(res.verified_evidence), 2)
        self.assertEqual(len(res.ineligible_evidence), 0)
        self.assertIn(ReasonCode.APPLICABILITY_ENFORCEMENT_DISABLED, res.reason_codes)

    def test_P_extreme_scores_and_validity_never_override_high_risk_exclusion(self):
        gate = TriStateEvidenceGate(config=GateConfig(score_contract=_calibrated_logit_contract()))
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(
                    source_id="EXTREME-1",
                    title="HeLa cell culture meta-analysis 2026",
                    text="HeLa cell culture assay.",
                    score=999.0,
                    metadata={"year": 2026, "study_type": "meta_analysis", "is_retracted": False, "retraction_verified": True},
                ),
                EvidenceItem(
                    source_id="EXTREME-2",
                    title="C57BL/6 mice meta-analysis 2026",
                    text="C57BL/6 mice treated daily.",
                    score=999.0,
                    metadata={"year": 2026, "study_type": "meta_analysis", "is_retracted": False, "retraction_verified": True},
                ),
            ],
        )
        self.assertEqual(res.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(res.valid_evidence), 2)
        self.assertEqual(len(res.quorum_evidence), 0)

    def test_Q_strict_json_serialization_across_all_enforcement_outcomes(self):
        gate = self._cosine_gate()
        for q, items in (
            (
                self.HIGH_QUERY,
                [
                    EvidenceItem(source_id="J1", title="HeLa study", text="HeLa cell culture.", score=0.95, metadata={"year": 2025, "study_type": "rct"}),
                    EvidenceItem(source_id="J2", title="Mouse study", text="C57BL/6 mice.", score=0.95, metadata={"year": 2025, "study_type": "rct"}),
                ],
            ),
            (
                self.HIGH_QUERY,
                [
                    EvidenceItem(source_id="J3", title="Mouse Improved Survival", text="C57BL/6 mice significantly improved survival.", score=0.95, metadata={"year": 2025, "study_type": "meta_analysis"}),
                    EvidenceItem(source_id="J4", title="Mouse Failed Survival", text="C57BL/6 mice failed to improve survival.", score=0.94, metadata={"year": 2025, "study_type": "meta_analysis"}),
                ],
            ),
        ):
            res = gate.evaluate(q, items)
            raw_json = json.dumps(res.to_dict(), allow_nan=False)
            parsed = json.loads(raw_json)
            self.assertIn("valid_count", parsed)
            self.assertIn("eligible_count", parsed)
            self.assertIn("ineligible_count", parsed)
            self.assertIn("quorum_count", parsed)

    def test_R_host_compatibility_wrapper_matches_phase5_enforcement(self):
        host_mod = _load_host_tri_state_gate()
        if host_mod is None:
            self.skipTest("Host compatibility wrapper not present in standalone-only environment")

        cfg = host_mod.GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
            score_contract=_calibrated_cosine_contract("host-wrap"),
            applicability_policy=host_mod.ApplicabilityPolicyConfig(),
        )
        gate = host_mod.TriStateEvidenceGate(config=cfg)
        res = gate.evaluate(
            self.HIGH_QUERY,
            [
                EvidenceItem(source_id="HW-1", title="Mouse Study", text="C57BL/6 mice treated daily.", score=0.95, metadata={"year": 2025, "study_type": "meta_analysis"}),
                EvidenceItem(source_id="HW-2", title="HeLa Study", text="HeLa cell culture treated.", score=0.94, metadata={"year": 2025, "study_type": "meta_analysis"}),
            ],
        )
        self.assertEqual(res.decision.value, "ABSTAIN")
        self.assertEqual(len(res.ineligible_evidence), 2)
        self.assertIn(host_mod.ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE, res.reason_codes)


    def test_step_p1_p2_require_human_and_restrictive_overrides(self):
        animal_docs = [
            EvidenceItem(source_id="OVR-AN1", title="Mouse Study 1", text="C57BL/6 mice treated with drug X.", score=0.95, metadata={"year": 2025}),
            EvidenceItem(source_id="OVR-AN2", title="Rat Study 2", text="Wistar rats treated with drug X.", score=0.94, metadata={"year": 2025}),
        ]
        human_docs = [
            EvidenceItem(source_id="OVR-HU1", title="Human RCT 1", text="Randomized controlled trial in 200 adult patients.", score=0.95, metadata={"year": 2025, "study_type": "rct"}),
            EvidenceItem(source_id="OVR-HU2", title="Human RCT 2", text="Double-blind clinical trial in 180 adult patients.", score=0.94, metadata={"year": 2025, "study_type": "rct"}),
        ]
        ehr_docs = [
            EvidenceItem(source_id="OVR-EHR1", title="EHR Study 1", text="Retrospective EHR cohort study of hospital records from 5000 diabetic patients.", score=0.95, metadata={"year": 2025}),
            EvidenceItem(source_id="OVR-EHR2", title="EHR Study 2", text="Cohort study of NHANES claims database and patient records.", score=0.94, metadata={"year": 2025}),
        ]
        hela_docs = [
            EvidenceItem(source_id="OVR-HELA1", title="HeLa Study 1", text="HeLa cell culture assay treated with drug X.", score=0.95, metadata={"year": 2025}),
            EvidenceItem(source_id="OVR-HELA2", title="HeLa Study 2", text="HeLa cell line treated with drug X.", score=0.94, metadata={"year": 2025}),
        ]
        unknown_docs = [
            EvidenceItem(source_id="OVR-UNK1", title="Pathway 1", text="Comprehensive review of mediators.", score=0.95, metadata={"year": 2025}),
            EvidenceItem(source_id="OVR-UNK2", title="Pathway 2", text="Narrative review of signaling.", score=0.94, metadata={"year": 2025}),
        ]

        # 1. HIGH policy with ONLY require_human_applicability=True excludes two animal papers -> ABSTAIN
        p1_high = ApplicabilityPolicyConfig(high_risk=RiskTierApplicabilityPolicy(require_human_applicability=True))
        r1 = self._cosine_gate(policy=p1_high).evaluate(self.HIGH_QUERY, animal_docs)
        self.assertEqual(r1.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(r1.ineligible_evidence), 2)
        self.assertIn(ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_FROM_HIGH_RISK, r1.reason_codes)

        # 2. MEDIUM policy with ONLY require_human_applicability=True excludes animal evidence -> ABSTAIN
        p2_med = ApplicabilityPolicyConfig()
        p2_med.medium_risk.require_human_applicability = True
        r2 = self._cosine_gate(policy=p2_med).evaluate(self.MED_QUERY, animal_docs)
        self.assertEqual(r2.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(r2.ineligible_evidence), 2)
        self.assertIn(ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_BY_POLICY, r2.reason_codes)

        # 3. LOW policy with ONLY require_human_applicability=True excludes animal evidence -> ABSTAIN
        p3_low = ApplicabilityPolicyConfig()
        p3_low.low_risk.require_human_applicability = True
        r3 = self._cosine_gate(policy=p3_low).evaluate(self.LOW_QUERY, animal_docs)
        self.assertEqual(r3.decision, GateDecision.ABSTAIN)
        self.assertEqual(len(r3.ineligible_evidence), 2)
        self.assertIn(ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_BY_POLICY, r3.reason_codes)

        # 4. require_human_applicability=True permits genuine human-participant evidence -> ANSWER
        r4 = self._cosine_gate(policy=p2_med).evaluate(self.MED_QUERY, human_docs)
        self.assertEqual(r4.decision, GateDecision.ANSWER)
        self.assertEqual(len(r4.quorum_evidence), 2)

        # 5. Human secondary data follows allow_human_secondary_data under require_human_applicability=True
        p5_sec_off = ApplicabilityPolicyConfig()
        p5_sec_off.medium_risk.require_human_applicability = True
        p5_sec_off.medium_risk.allow_human_secondary_data = False
        r5_off = self._cosine_gate(policy=p5_sec_off).evaluate(self.MED_QUERY, ehr_docs)
        self.assertEqual(r5_off.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.HUMAN_SECONDARY_DATA_EXCLUDED_BY_POLICY, r5_off.reason_codes)

        p5_sec_on = ApplicabilityPolicyConfig()
        p5_sec_on.medium_risk.require_human_applicability = True
        p5_sec_on.medium_risk.allow_human_secondary_data = True
        r5_on = self._cosine_gate(policy=p5_sec_on).evaluate(self.MED_QUERY, ehr_docs)
        self.assertEqual(r5_on.decision, GateDecision.ANSWER)
        self.assertIn(ReasonCode.HUMAN_SECONDARY_DATA_ACCEPTED_BY_POLICY, r5_on.reason_codes)

        # 6. Human-derived material remains excluded under require_human_applicability=True even when allow_human_derived_material=True
        p6_hdm = ApplicabilityPolicyConfig()
        p6_hdm.medium_risk.require_human_applicability = True
        p6_hdm.medium_risk.allow_human_derived_material = True
        r6 = self._cosine_gate(policy=p6_hdm).evaluate(self.MED_QUERY, hela_docs)
        self.assertEqual(r6.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.HUMAN_DERIVED_MATERIAL_EXCLUDED_FROM_QUORUM, r6.reason_codes)

        # 7. LOW policy with ONLY allow_unknown=False excludes UNKNOWN evidence -> ABSTAIN
        p7_low_unk = ApplicabilityPolicyConfig()
        p7_low_unk.low_risk.allow_unknown = False
        r7 = self._cosine_gate(policy=p7_low_unk).evaluate(self.LOW_QUERY, unknown_docs)
        self.assertEqual(r7.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.UNKNOWN_APPLICABILITY_EXCLUDED_FROM_QUORUM, r7.reason_codes)

        # 8. MEDIUM policy with ONLY allow_animal=False excludes animal evidence -> ABSTAIN
        p8_med_an = ApplicabilityPolicyConfig()
        p8_med_an.medium_risk.allow_animal = False
        r8 = self._cosine_gate(policy=p8_med_an).evaluate(self.MED_QUERY, animal_docs)
        self.assertEqual(r8.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_BY_POLICY, r8.reason_codes)

        # 9. Other restrictive category overrides (allow_mixed=False, allow_human_derived_material=False, allow_computational_synthetic=False)
        p9_hdm = ApplicabilityPolicyConfig()
        p9_hdm.low_risk.allow_human_derived_material = False
        r9_hdm = self._cosine_gate(policy=p9_hdm).evaluate(self.LOW_QUERY, hela_docs)
        self.assertEqual(r9_hdm.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.HUMAN_DERIVED_MATERIAL_EXCLUDED_FROM_QUORUM, r9_hdm.reason_codes)

        p9_comp = ApplicabilityPolicyConfig()
        p9_comp.low_risk.allow_computational_synthetic = False
        comp_docs = [
            EvidenceItem(source_id="C1", title="Docking Sim", text="Molecular dynamics and docking simulation of Ligand Q.", score=0.95, metadata={"year": 2025}),
            EvidenceItem(source_id="C2", title="Synth Sim", text="Computational study using synthetic dataset simulation.", score=0.94, metadata={"year": 2025}),
        ]
        r9_comp = self._cosine_gate(policy=p9_comp).evaluate(self.LOW_QUERY, comp_docs)
        self.assertEqual(r9_comp.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.NONHUMAN_EVIDENCE_EXCLUDED_BY_POLICY, r9_comp.reason_codes)

        # 10. Default LOW/MEDIUM configuration remains permissive with scope warnings
        r10_low = self._cosine_gate().evaluate(self.LOW_QUERY, animal_docs)
        self.assertEqual(r10_low.decision, GateDecision.ANSWER)
        self.assertTrue(any("permitted" in w.lower() for w in r10_low.uncertainty.warnings))

        r10_med = self._cosine_gate().evaluate(self.MED_QUERY, animal_docs)
        self.assertEqual(r10_med.decision, GateDecision.ANSWER)
        self.assertTrue(any("permitted" in w.lower() for w in r10_med.uncertainty.warnings))

        # 11. DISABLED mode preserves observational-only behavior even when require_human_applicability=True
        p11_dis = ApplicabilityPolicyConfig(
            mode=ApplicabilityEnforcementMode.DISABLED,
            high_risk=RiskTierApplicabilityPolicy(require_human_applicability=True),
        )
        r11 = self._cosine_gate(policy=p11_dis).evaluate(self.HIGH_QUERY, animal_docs)
        self.assertEqual(r11.decision, GateDecision.ANSWER)
        self.assertIn(ReasonCode.APPLICABILITY_ENFORCEMENT_DISABLED, r11.reason_codes)

        # 12. HIGH_RISK_ONLY does not enforce LOW/MEDIUM policies even with restrictive overrides
        p12_high_only = ApplicabilityPolicyConfig(mode=ApplicabilityEnforcementMode.HIGH_RISK_ONLY)
        p12_high_only.low_risk.allow_unknown = False
        p12_high_only.medium_risk.require_human_applicability = True
        r12_low = self._cosine_gate(policy=p12_high_only).evaluate(self.LOW_QUERY, unknown_docs)
        r12_med = self._cosine_gate(policy=p12_high_only).evaluate(self.MED_QUERY, animal_docs)
        self.assertEqual(r12_low.decision, GateDecision.ANSWER)
        self.assertEqual(r12_med.decision, GateDecision.ANSWER)
        json.dumps(r12_med.to_dict(), allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
