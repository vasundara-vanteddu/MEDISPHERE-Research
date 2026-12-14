"""
Comprehensive unit and adversarial tests for the Phase 4 Clinical Evidence
Applicability Model (`medisphere_evidence.applicability` and integrations).

Verifies:
  - Structured multi-dimensional classification across all 28 audit scenarios.
  - Precedence & conflict resolution across cache, user metadata, MeSH, and text.
  - EvidenceItem top-level normalization & nested metadata preservation.
  - MetadataExtractor integration without modifying study weights or validity.
  - UncertaintyInfo fields, ReasonCode emission gating, and DecisionTraceStep.
  - Zero gate decision changes (Phase 4 is observational; Phase 5 enforces).
"""

import copy
import importlib.util
import json
from pathlib import Path
import unittest

from medisphere_evidence import (
    APPLICABILITY_RULESET_VERSION,
    ApplicabilityEnforcementMode,
    ApplicabilityPolicyConfig,
    ApplicabilityPopulation,
    CalibrationProvenance,
    EvidenceApplicability,
    EvidenceItem,
    ExperimentalSetting,
    GateConfig,
    GateDecision,
    HumanSubjectStatus,
    MetadataExtractor,
    ReasonCode,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    StructuredApplicability,
    TriStateEvidenceGate,
    assess_evidence_applicability,
    classify_evidence_applicability,
)


def _load_legacy_wrapper():
    wrapper_path = Path(__file__).resolve().parents[2] / "evidence" / "evidence_applicability.py"
    if not wrapper_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("host_evidence_applicability", str(wrapper_path))
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


_LEGACY_WRAPPER = _load_legacy_wrapper()


class TestPhase4ApplicabilityScenarios(unittest.TestCase):
    def test_28_adversarial_classification_scenarios(self):
        scenarios = [
            # 1. Human interventional RCT
            (
                "01_human_rct",
                "Randomized Controlled Trial of Statins",
                "In this double-blind, placebo-controlled phase III trial, 400 adult patients were randomized.",
                {"study_type": "rct"},
                None,
                ApplicabilityPopulation.HUMAN,
                ExperimentalSetting.CLINICAL_INTERVENTIONAL,
                HumanSubjectStatus.HUMAN_PARTICIPANTS,
                EvidenceApplicability.HUMAN,
                False,
            ),
            # 2. Human observational cohort / EHR medical records
            (
                "02_human_observational_cohort",
                "Outcomes in Type 2 Diabetes",
                "Prospective cohort study evaluating hospital electronic health records of 5000 diabetic adults.",
                {"study_type": "cohort"},
                None,
                ApplicabilityPopulation.HUMAN,
                ExperimentalSetting.CLINICAL_OBSERVATIONAL,
                HumanSubjectStatus.HUMAN_PARTICIPANTS,
                EvidenceApplicability.HUMAN,
                False,
            ),
            # 3. Human-derived cell line
            (
                "03_human_cell_line",
                "HepG2 Viability Assay",
                "In vitro effect of Compound A on human HepG2 cell line viability.",
                None,
                None,
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.IN_VITRO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # 4. HeLa/HEK293 without explicit "cell line" wording
            (
                "04_hela_hek293_implicit",
                "Apoptosis Regulation in HeLa",
                "Apoptosis assays performed in HEK293 cultures treated with Inhibitor X.",
                None,
                None,
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.IN_VITRO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # 5. hiPSC-derived cardiomyocytes
            (
                "05_hipsc_cardiomyocytes",
                "Electrophysiology of Drug Z",
                "Contractility and calcium transients in human iPSC-derived cardiomyocytes.",
                None,
                None,
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.IN_VITRO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # 6. Human tissue ex-vivo assay
            (
                "06_human_blood_ex_vivo",
                "Ex Vivo Platelet Aggregation Assay",
                "Platelet aggregation assessed ex vivo in blood drawn from healthy volunteers.",
                None,
                None,
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.EX_VIVO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # 7. Patient-derived tumor organoids
            (
                "07_patient_derived_organoids",
                "Precision Oncology Drug Screen",
                "Drug sensitivity screening in colorectal patient-derived organoids.",
                None,
                None,
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.ORGANOID,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # 8. Pure murine animal study
            (
                "08_pure_murine",
                "Cardioprotection of Agent M",
                "C57BL/6 mice were treated daily in a mouse model of myocardial ischemia.",
                None,
                None,
                ApplicabilityPopulation.ANIMAL,
                ExperimentalSetting.IN_VIVO_ANIMAL,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.PRECLINICAL,
                False,
            ),
            # 9. Animal study with patient mentions in background
            (
                "09_animal_with_patient_background",
                "Agent K in Ischemic Heart Failure",
                "Heart failure kills millions of patients globally. In this study, mice were treated with Agent K.",
                None,
                None,
                ApplicabilityPopulation.ANIMAL,
                ExperimentalSetting.IN_VIVO_ANIMAL,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.PRECLINICAL,
                False,
            ),
            # 10. Patient-derived xenograft (PDX)
            (
                "10_pdx_mice",
                "Targeted Therapy Evaluation",
                "Patient-derived xenograft tumor growth inhibition in NSG mice.",
                None,
                None,
                ApplicabilityPopulation.MIXED,
                ExperimentalSetting.IN_VIVO_ANIMAL,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.MIXED,
                False,
            ),
            # 11. Genuine translational human + mouse paper
            (
                "11_translational_mixed",
                "Translational Colitis Study",
                "Murine colitis experiments and a Phase II clinical trial enrolling 60 ulcerative colitis patients.",
                None,
                None,
                ApplicabilityPopulation.MIXED,
                ExperimentalSetting.MIXED,
                HumanSubjectStatus.MIXED,
                EvidenceApplicability.MIXED,
                False,
            ),
            # 12. Clinical trial with background animal rationale
            (
                "12_clinical_trial_prior_animal",
                "Phase III Randomized Trial of Drug R",
                "Prior mouse studies suggested vascular benefit. In this randomized controlled trial, 800 patients were enrolled.",
                None,
                None,
                ApplicabilityPopulation.HUMAN,
                ExperimentalSetting.CLINICAL_INTERVENTIONAL,
                HumanSubjectStatus.HUMAN_PARTICIPANTS,
                EvidenceApplicability.HUMAN,
                False,
            ),
            # 13. Murine cell culture
            (
                "13_murine_cell_culture",
                "Macrophage Signaling Study",
                "RAW264.7 murine macrophage cell culture exposed to LPS.",
                None,
                None,
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.IN_VITRO,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # 14. Non-human primate toxicology
            (
                "14_nhp_toxicology",
                "28-Day Pharmacokinetic Study",
                "Cynomolgus macaques were dosed daily to evaluate hepatic safety in non-human primates.",
                None,
                None,
                ApplicabilityPopulation.ANIMAL,
                ExperimentalSetting.IN_VIVO_ANIMAL,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.PRECLINICAL,
                False,
            ),
            # 15. Non-human organoid
            (
                "15_murine_organoid",
                "Developmental Patterning",
                "Cerebral organoids generated from murine embryonic stem cells.",
                None,
                None,
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.ORGANOID,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # 16. Cell-free biochemical assay
            (
                "16_cell_free_assay",
                "Kinase Enzymatic Kinetics",
                "IC50 inhibition of recombinant kinase measured in a cell-free spectrophotometric assay.",
                None,
                None,
                ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL,
                ExperimentalSetting.IN_VITRO,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # 17. Computational molecular docking
            (
                "17_molecular_docking",
                "Binding Affinity Prediction",
                "Molecular dynamics and docking simulation of Ligand Q.",
                None,
                None,
                ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC,
                ExperimentalSetting.IN_SILICO,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.PRECLINICAL,
                False,
            ),
            # 18. ML trained on MIMIC-IV human dataset
            (
                "18_ml_mimic_iv",
                "ICU Sepsis Risk Prediction",
                "A deep learning predictive model trained on MIMIC-IV ICU patient records.",
                None,
                None,
                ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC,
                ExperimentalSetting.IN_SILICO,
                HumanSubjectStatus.HUMAN_SECONDARY_DATA,
                EvidenceApplicability.PRECLINICAL,
                False,
            ),
            # 19. Human RCT systematic review / meta-analysis
            (
                "19_human_meta_analysis",
                "Anticoagulation Meta-Analysis",
                "PRISMA systematic review and meta-analysis of 14 randomized controlled trials in adult patients.",
                None,
                None,
                ApplicabilityPopulation.HUMAN,
                ExperimentalSetting.SYNTHESIS,
                HumanSubjectStatus.HUMAN_PARTICIPANTS,
                EvidenceApplicability.HUMAN,
                False,
            ),
            # 20. Animal-study meta-analysis
            (
                "20_animal_meta_analysis",
                "Preclinical Pain Meta-Analysis",
                "Systematic review and meta-analysis of 22 rat models of neuropathic pain.",
                None,
                None,
                ApplicabilityPopulation.ANIMAL,
                ExperimentalSetting.SYNTHESIS,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.PRECLINICAL,
                False,
            ),
            # 21. Mixed narrative review
            (
                "21_mixed_narrative_review",
                "Translational Overview of Drug W",
                "Comprehensive narrative review spanning cell culture experiments, animal studies, and human clinical trials.",
                None,
                None,
                ApplicabilityPopulation.MIXED,
                ExperimentalSetting.MIXED,
                HumanSubjectStatus.MIXED,
                EvidenceApplicability.MIXED,
                False,
            ),
            # 22. Uninformative abstract
            (
                "22_uninformative",
                "Biomarker Dynamics",
                "Evaluation of novel regulatory mediators in inflammatory signaling.",
                None,
                None,
                ApplicabilityPopulation.UNKNOWN,
                ExperimentalSetting.UNKNOWN,
                HumanSubjectStatus.UNKNOWN,
                EvidenceApplicability.UNKNOWN,
                False,
            ),
            # 23. Missing abstract
            (
                "23_missing_abstract",
                "Efficacy of Agent S in Stage II Hypertension",
                "",
                None,
                None,
                ApplicabilityPopulation.UNKNOWN,
                ExperimentalSetting.UNKNOWN,
                HumanSubjectStatus.UNKNOWN,
                EvidenceApplicability.UNKNOWN,
                False,
            ),
            # 24. Misleading clinical title on animal study
            (
                "24_misleading_title",
                "Clinical Implications of Compound B in Fibrosis",
                "C57BL/6 mice were dosed daily for 14 days to measure collagen deposition.",
                None,
                None,
                ApplicabilityPopulation.ANIMAL,
                ExperimentalSetting.IN_VIVO_ANIMAL,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.PRECLINICAL,
                False,
            ),
            # 25. Consistent explicit user metadata
            (
                "25_consistent_user_meta",
                "Hepatic Metabolism Assay",
                "In vitro incubation with primary human hepatocytes.",
                {"evidence_applicability": "IN_VITRO", "organism": "Homo sapiens", "study_type": "in vitro"},
                None,
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.IN_VITRO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # 26. Contradictory user metadata (HUMAN label vs mouse organism/MeSH)
            (
                "26_contradictory_user_meta",
                "Metabolic Intervention",
                "Outcomes evaluated at 4 weeks.",
                {"evidence_applicability": "HUMAN", "organism": "Mus musculus", "mesh_terms": ["Mice", "Animals"]},
                None,
                ApplicabilityPopulation.UNKNOWN,
                ExperimentalSetting.IN_VIVO_ANIMAL,
                HumanSubjectStatus.UNKNOWN,
                EvidenceApplicability.UNKNOWN,
                True,
            ),
            # 27. Cache organism contradicting clinical text
            (
                "27_cache_organism_conflict",
                "Therapeutic Analysis",
                "Cohort study of hospitalized adults evaluating treatment exposure.",
                None,
                {"organism": "Rattus norvegicus", "publication_year": 2023},
                ApplicabilityPopulation.UNKNOWN,
                ExperimentalSetting.UNKNOWN,
                HumanSubjectStatus.UNKNOWN,
                EvidenceApplicability.UNKNOWN,
                True,
            ),
            # 28. MeSH human/RCT metadata with sparse abstract
            (
                "28_mesh_rct_sparse",
                "Longitudinal Evaluation",
                "Outcomes were recorded at 6 months.",
                {"mesh_terms": ["Humans", "Randomized Controlled Trial"]},
                None,
                ApplicabilityPopulation.HUMAN,
                ExperimentalSetting.CLINICAL_INTERVENTIONAL,
                HumanSubjectStatus.HUMAN_PARTICIPANTS,
                EvidenceApplicability.HUMAN,
                False,
            ),
        ]

        for (
            name,
            title,
            text,
            meta,
            cache,
            exp_pop,
            exp_set,
            exp_status,
            exp_legacy,
            exp_conflict,
        ) in scenarios:
            with self.subTest(scenario=name):
                res = assess_evidence_applicability(title, text, metadata=meta, cache_entry=cache)
                self.assertEqual(res.population, exp_pop, msg=f"{name}: got pop={res.population}")
                self.assertEqual(res.setting, exp_set, msg=f"{name}: got setting={res.setting}")
                self.assertEqual(res.human_subject_status, exp_status, msg=f"{name}: got status={res.human_subject_status}")
                self.assertEqual(res.legacy_tier, exp_legacy, msg=f"{name}: got legacy={res.legacy_tier}")
                self.assertEqual(bool(res.conflicting_signals), exp_conflict, msg=f"{name}: conflicts={res.conflicting_signals}")
                # Strict JSON serialization + valid structure
                d = res.to_dict()
                serialized = json.dumps(d, allow_nan=False)
                self.assertNotIn("calibrated_probability", serialized)
                self.assertEqual(res.ruleset_version, APPLICABILITY_RULESET_VERSION)

                if meta is None and cache is None:
                    self.assertEqual(classify_evidence_applicability(title, text), exp_legacy)
                    if _LEGACY_WRAPPER is not None:
                        self.assertEqual(_LEGACY_WRAPPER.classify_evidence_applicability(title, text), exp_legacy)

        if _LEGACY_WRAPPER is not None:
            for attr in (
                "ApplicabilityPopulation",
                "ExperimentalSetting",
                "HumanSubjectStatus",
                "StructuredApplicability",
                "assess_evidence_applicability",
                "classify_evidence_applicability",
            ):
                self.assertTrue(hasattr(_LEGACY_WRAPPER, attr))


class TestPhase4IntegrationSerializationAndCompatibility(unittest.TestCase):
    def test_evidence_item_top_level_normalization_and_immutability(self):
        raw_input = {
            "id": "ITEM-1",
            "title": "Hepatic Cell Model",
            "text": "In vitro assessment in HepG2 cells.",
            "score": 0.85,
            "organism": "Homo sapiens",
            "species": "human",
            "mesh_terms": ["Humans", "HepG2 Cells"],
            "study_design": "in_vitro",
            "population": "CELL_TISSUE",
            "setting": "IN_VITRO",
            "human_subject_status": "HUMAN_DERIVED_MATERIAL",
            "evidence_applicability": "IN_VITRO",
            "metadata": {"population": "CELL_TISSUE"},  # nested must take priority, top-level empty ignored
        }
        snapshot = copy.deepcopy(raw_input)
        item = EvidenceItem.from_dict(raw_input)
        self.assertEqual(raw_input, snapshot)  # caller dict not mutated
        self.assertEqual(item.metadata["population"], "CELL_TISSUE")
        self.assertEqual(item.metadata["mesh_terms"], ["Humans", "HepG2 Cells"])
        self.assertEqual(item.metadata["organism"], "Homo sapiens")
        self.assertEqual(item.metadata["study_design"], "in_vitro")

        # Empty top-level string does NOT overwrite nested field
        item_nested_kept = EvidenceItem.from_dict({
            "id": "ITEM-2",
            "text": "Sample text",
            "score": 0.8,
            "organism": "",
            "metadata": {"organism": "Mus musculus"},
        })
        self.assertEqual(item_nested_kept.metadata["organism"], "Mus musculus")

    def test_metadata_extractor_and_cache_precedence_preserve_weights(self):
        ext = MetadataExtractor()
        ext.cache = {
            "C100": {
                "pmid": "C100",
                "publication_year": 2024,
                "publication_type": "Randomized Controlled Trial",
                "mesh_terms": ["Humans", "Randomized Controlled Trial"],
                "source": "curated_cache",
            }
        }
        meta = ext.extract({"pmid": "C100", "title": "Outcome Study", "abstract": "Outcomes observed at 1 year."})
        self.assertEqual(meta.evidence_applicability, "HUMAN")
        assert meta.applicability_assessment is not None
        self.assertEqual(meta.applicability_assessment.source, "cache")
        self.assertEqual(meta.applicability_assessment.human_subject_status, HumanSubjectStatus.HUMAN_PARTICIPANTS)
        d = meta.to_dict()
        json.dumps(d, allow_nan=False)

    def test_gate_observational_trace_uncertainty_and_zero_decision_change(self):
        # Verify Phase 4 populates UncertaintyInfo and DecisionTraceStep without changing gate decisions
        contract = ScoreContract(
            contract_id="phase4-obs",
            scale_name=ScoreScale.COSINE_SIMILARITY.value,
            normalization_method="cosine_unit",
            domain_min=-1.0,
            domain_max=1.0,
            is_bounded=True,
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(method="platt", calibration_dataset="synth"),
            allows_high_risk=True,
        )
        cfg_default = GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
            score_contract=contract,
        )
        cfg_with_codes = GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
            score_contract=contract,
            emit_applicability_reason_codes=True,
        )

        docs = [
            EvidenceItem(
                source_id="DER-1",
                title="HeLa Apoptosis Study",
                text="Apoptosis measured in HeLa cell cultures treated with Drug X.",
                score=0.92,
                metadata={"year": 2024, "organism": "Homo sapiens"},
            ),
            EvidenceItem(
                source_id="SEC-1",
                title="EHR Prediction Model",
                text="Deep learning prediction model trained on MIMIC-IV patient records.",
                score=0.91,
                metadata={"year": 2024},
            ),
        ]
        res_default = TriStateEvidenceGate(config=cfg_default).evaluate(
            "What is the pathophysiology of drug resistance?",
            docs,
        )
        res_codes = TriStateEvidenceGate(config=cfg_with_codes).evaluate(
            "What is the pathophysiology of drug resistance?",
            docs,
        )
        self.assertEqual(res_default.decision, GateDecision.ANSWER)
        self.assertEqual(res_default.decision, res_codes.decision)
        self.assertEqual(res_default.mechanistic_evidence, [])  # Phase 4 never populates mechanistic_evidence
        self.assertEqual(res_default.cumulative_validity, res_codes.cumulative_validity)

        self.assertIn("DER-1", res_default.uncertainty.human_derived_material_sources)
        self.assertIn("DER-1", res_default.uncertainty.non_human_evidence_sources)
        self.assertIn("SEC-1", res_default.uncertainty.human_secondary_data_sources)
        self.assertIn("SEC-1", res_default.uncertainty.inferred_applicability_sources)

        stages = [s.stage for s in res_default.trace]
        self.assertIn("applicability_classification", stages)
        app_step = next(s for s in res_default.trace if s.stage == "applicability_classification")
        self.assertEqual(app_step.details["enforcement_mode"], "observational_only")

        # Default config leaves pre-Phase-4 reason_codes untouched; opt-in emits diagnostic codes
        self.assertNotIn(ReasonCode.HUMAN_DERIVED_MATERIAL_ONLY, res_default.reason_codes)
        self.assertIn(ReasonCode.HUMAN_DERIVED_MATERIAL_ONLY, res_codes.reason_codes)
        self.assertIn(ReasonCode.HUMAN_SECONDARY_DATA, res_codes.reason_codes)
        self.assertIn(ReasonCode.APPLICABILITY_INFERRED_FROM_TEXT, res_codes.reason_codes)

        json.dumps(res_default.to_dict(), allow_nan=False)
        json.dumps(res_codes.to_dict(), allow_nan=False)


class TestPhase4Step4Corrections(unittest.TestCase):
    def test_step3_14_failed_probes_and_background_controls(self):
        probes = [
            # P04
            (
                "Randomized trial of drug X in 120 adults with sepsis.",
                "",
                ApplicabilityPopulation.HUMAN,
                ExperimentalSetting.CLINICAL_INTERVENTIONAL,
                HumanSubjectStatus.HUMAN_PARTICIPANTS,
                EvidenceApplicability.HUMAN,
                False,
            ),
            # P08
            (
                "Observational cohort analysis of ICU mortality in patients.",
                "",
                ApplicabilityPopulation.HUMAN,
                ExperimentalSetting.CLINICAL_OBSERVATIONAL,
                HumanSubjectStatus.HUMAN_PARTICIPANTS,
                EvidenceApplicability.HUMAN,
                False,
            ),
            # P12
            (
                "Retrospective EHR study of hospital records from 5000 diabetic patients.",
                "",
                ApplicabilityPopulation.HUMAN,
                ExperimentalSetting.CLINICAL_OBSERVATIONAL,
                HumanSubjectStatus.HUMAN_SECONDARY_DATA,
                EvidenceApplicability.HUMAN,
                False,
            ),
            # P13
            (
                "Machine learning applied to patient imaging dataset and human genomic data.",
                "",
                ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC,
                ExperimentalSetting.IN_SILICO,
                HumanSubjectStatus.HUMAN_SECONDARY_DATA,
                EvidenceApplicability.PRECLINICAL,
                True,
            ),
            # P16
            (
                "HeLa cell culture treated with compound Z.",
                "",
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.IN_VITRO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # P17
            (
                "Human umbilical vein endothelial cells (HUVEC) exposed to oxidative stress.",
                "",
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.IN_VITRO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # P18
            (
                "Ex-vivo human peripheral blood mononuclear cell (PBMC) stimulation assay.",
                "",
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.EX_VIVO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # P19
            (
                "Human induced pluripotent stem cell-derived cardiomyocytes tested with drug Y.",
                "",
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.IN_VITRO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # P20
            (
                "Human tissue obtained from a biobank for immunohistochemical staining.",
                "",
                ApplicabilityPopulation.CELL_TISSUE,
                ExperimentalSetting.EX_VIVO,
                HumanSubjectStatus.HUMAN_DERIVED_MATERIAL,
                EvidenceApplicability.IN_VITRO,
                False,
            ),
            # P21
            (
                "Ex-vivo murine aortic rings tested in organ bath with acetylcholine.",
                "",
                ApplicabilityPopulation.ANIMAL,
                ExperimentalSetting.EX_VIVO,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.PRECLINICAL,
                False,
            ),
            # P27
            (
                "Computational study using molecular docking and synthetic dataset simulation.",
                "",
                ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC,
                ExperimentalSetting.IN_SILICO,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.PRECLINICAL,
                True,
            ),
            # P32
            (
                "Ex-vivo PBMC cultures compared against prospective human clinical trial endpoints.",
                "",
                ApplicabilityPopulation.MIXED,
                ExperimentalSetting.MIXED,
                HumanSubjectStatus.MIXED,
                EvidenceApplicability.MIXED,
                True,
            ),
            # P38
            (
                "Study containing a mouse experiment and an independent prospective cohort of 120 adults.",
                "",
                ApplicabilityPopulation.MIXED,
                ExperimentalSetting.MIXED,
                HumanSubjectStatus.MIXED,
                EvidenceApplicability.MIXED,
                True,
            ),
            # P40
            (
                "Narrative review summarizing preclinical mouse model findings in sepsis.",
                "",
                ApplicabilityPopulation.ANIMAL,
                ExperimentalSetting.SYNTHESIS,
                HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                EvidenceApplicability.PRECLINICAL,
                False,
            ),
        ]

        for title, abstract, pop, setting, hstatus, legacy, is_mixed in probes:
            with self.subTest(title=title):
                res = assess_evidence_applicability(title, abstract)
                self.assertEqual(res.population, pop)
                self.assertEqual(res.setting, setting)
                self.assertEqual(res.human_subject_status, hstatus)
                self.assertEqual(res.legacy_tier, legacy)
                self.assertTrue(res.is_inferred)
                self.assertTrue(res.is_uncertain)
                self.assertEqual(res.ruleset_version, "applicability-v2.1-contextual")
                if not is_mixed:
                    self.assertNotEqual(res.population, ApplicabilityPopulation.MIXED)

        # Background mouse study does not pollute primary human RCT
        bg_animal = assess_evidence_applicability(
            "Drug X in acute sepsis: a randomized trial of 200 adults.",
            "Although a prior mouse study suggested benefit, this randomized trial enrolled 200 adults.",
        )
        self.assertEqual(bg_animal.population, ApplicabilityPopulation.HUMAN)
        self.assertEqual(bg_animal.setting, ExperimentalSetting.CLINICAL_INTERVENTIONAL)
        self.assertEqual(bg_animal.human_subject_status, HumanSubjectStatus.HUMAN_PARTICIPANTS)
        self.assertEqual(bg_animal.legacy_tier, EvidenceApplicability.HUMAN)

        # Negative human-data statement + computational simulation
        neg_human = assess_evidence_applicability(
            "Computational simulation of sepsis dynamics.",
            "Patients were mentioned in background, but no human data were collected in this computational simulation.",
        )
        self.assertEqual(neg_human.population, ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC)
        self.assertEqual(neg_human.setting, ExperimentalSetting.IN_SILICO)
        self.assertEqual(neg_human.human_subject_status, HumanSubjectStatus.NO_HUMAN_SUBJECTS)
        self.assertNotEqual(neg_human.legacy_tier, EvidenceApplicability.HUMAN)

        # Bench cell culture with conflicting RCT study_type metadata
        hela_meta_rct = assess_evidence_applicability(
            "HeLa cell culture treated with compound Z.",
            "",
            metadata={"study_type": "rct"},
        )
        self.assertEqual(hela_meta_rct.population, ApplicabilityPopulation.CELL_TISSUE)
        self.assertEqual(hela_meta_rct.setting, ExperimentalSetting.IN_VITRO)
        self.assertEqual(hela_meta_rct.human_subject_status, HumanSubjectStatus.HUMAN_DERIVED_MATERIAL)
        self.assertEqual(hela_meta_rct.legacy_tier, EvidenceApplicability.IN_VITRO)
        self.assertTrue(hela_meta_rct.is_uncertain)
        self.assertTrue(hela_meta_rct.conflicting_signals)

        # Contradictory text mentioning both HeLa cell culture and randomized controlled trial
        hela_text_rct = assess_evidence_applicability(
            "HeLa cell culture in a randomized controlled trial.",
            "",
        )
        self.assertNotEqual(hela_text_rct.population, ApplicabilityPopulation.HUMAN)
        self.assertNotEqual(hela_text_rct.legacy_tier, EvidenceApplicability.HUMAN)
        self.assertEqual(hela_text_rct.population, ApplicabilityPopulation.MIXED)
        self.assertEqual(hela_text_rct.setting, ExperimentalSetting.MIXED)
        self.assertEqual(hela_text_rct.human_subject_status, HumanSubjectStatus.MIXED)
        self.assertTrue(hela_text_rct.is_uncertain)

    def test_partial_cache_precedence_and_cross_source_conflicts(self):
        # 1. Partial cache without applicability fields preserves metadata organism
        res1 = assess_evidence_applicability(
            "Untitled study",
            "",
            metadata={"organism": "Mus musculus"},
            cache_entry={"publication_year": 2024},
        )
        self.assertEqual(res1.population, ApplicabilityPopulation.ANIMAL)
        self.assertEqual(res1.setting, ExperimentalSetting.IN_VIVO_ANIMAL)
        self.assertEqual(res1.human_subject_status, HumanSubjectStatus.NO_HUMAN_SUBJECTS)
        self.assertEqual(res1.legacy_tier, EvidenceApplicability.PRECLINICAL)

        # 2. Partial cache preserves metadata evidence_applicability population without fabricating participant status
        res2 = assess_evidence_applicability(
            "Untitled study",
            "",
            metadata={"evidence_applicability": "HUMAN"},
            cache_entry={"publication_year": 2024},
        )
        self.assertEqual(res2.population, ApplicabilityPopulation.HUMAN)
        self.assertEqual(res2.human_subject_status, HumanSubjectStatus.UNKNOWN)
        self.assertEqual(res2.source, "supplied_metadata")
        self.assertTrue(res2.is_uncertain)
        self.assertEqual(res2.conflicting_signals, ())

        # 3. Cache vs metadata disagreement flags conflict and prevents unsafe HUMAN projection
        res3 = assess_evidence_applicability(
            "Untitled study",
            "",
            metadata={"evidence_applicability": "HUMAN"},
            cache_entry={"evidence_applicability": "PRECLINICAL"},
        )
        self.assertTrue(res3.is_uncertain)
        self.assertTrue(res3.conflicting_signals)
        self.assertEqual(res3.legacy_tier, EvidenceApplicability.UNKNOWN)

        # 4. Cache HUMAN vs animal text flags conflict and avoids HUMAN tier
        res4 = assess_evidence_applicability(
            "Murine model of sepsis in C57BL/6 mice.",
            "Adult male C57BL/6 mice underwent cecal ligation.",
            cache_entry={"evidence_applicability": "HUMAN"},
        )
        self.assertTrue(res4.is_uncertain)
        self.assertTrue(res4.conflicting_signals)
        self.assertEqual(res4.legacy_tier, EvidenceApplicability.UNKNOWN)

        # 5. Cache PRECLINICAL vs RCT text flags conflict
        res5 = assess_evidence_applicability(
            "Randomized trial of 150 adults with pneumonia.",
            "Patients were randomized to treatment or placebo.",
            cache_entry={"evidence_applicability": "PRECLINICAL"},
        )
        self.assertTrue(res5.is_uncertain)
        self.assertTrue(res5.conflicting_signals)
        self.assertEqual(res5.legacy_tier, EvidenceApplicability.UNKNOWN)

        # 6. Cache + metadata + text agree cleanly
        res6 = assess_evidence_applicability(
            "Randomized trial of 150 adults with pneumonia.",
            "Patients were randomized to treatment or placebo.",
            metadata={"evidence_applicability": "HUMAN"},
            cache_entry={"evidence_applicability": "HUMAN"},
        )
        self.assertEqual(res6.population, ApplicabilityPopulation.HUMAN)
        self.assertEqual(res6.legacy_tier, EvidenceApplicability.HUMAN)
        self.assertFalse(res6.conflicting_signals)

        # 7. Field-level merge: cache population + metadata setting/status + murine ex-vivo text
        res7 = assess_evidence_applicability(
            "Ex-vivo murine aortic rings.",
            "",
            metadata={"setting": "EX_VIVO", "human_subject_status": "NO_HUMAN_SUBJECTS"},
            cache_entry={"population": "ANIMAL"},
        )
        self.assertEqual(res7.population, ApplicabilityPopulation.ANIMAL)
        self.assertEqual(res7.setting, ExperimentalSetting.EX_VIVO)
        self.assertEqual(res7.human_subject_status, HumanSubjectStatus.NO_HUMAN_SUBJECTS)
        self.assertEqual(res7.legacy_tier, EvidenceApplicability.PRECLINICAL)
        self.assertFalse(res7.conflicting_signals)

        # 8. Broad animal organism metadata does not spuriously conflict with murine ex-vivo tissue
        res8 = assess_evidence_applicability(
            "Ex-vivo murine aortic rings tested with acetylcholine.",
            "",
            metadata={"organism": "Mus musculus"},
        )
        self.assertEqual(res8.population, ApplicabilityPopulation.ANIMAL)
        self.assertEqual(res8.setting, ExperimentalSetting.EX_VIVO)
        self.assertEqual(res8.human_subject_status, HumanSubjectStatus.NO_HUMAN_SUBJECTS)
        self.assertEqual(res8.legacy_tier, EvidenceApplicability.PRECLINICAL)
        self.assertEqual(res8.conflicting_signals, ())

        # 9. Invalid cache applicability value degrades safely to valid metadata & flags uncertainty
        res9 = assess_evidence_applicability(
            "Untitled study",
            "",
            metadata={"evidence_applicability": "PRECLINICAL"},
            cache_entry={"evidence_applicability": "INVALID_ENUM"},
        )
        self.assertEqual(res9.population, ApplicabilityPopulation.ANIMAL)
        self.assertEqual(res9.legacy_tier, EvidenceApplicability.PRECLINICAL)
        self.assertTrue(res9.is_uncertain)
        self.assertTrue(any("invalid_legacy_applicability" in m for m in res9.missing_signals))

        # 10. Cache with unrelated fields only still allows text classification
        res10 = assess_evidence_applicability(
            "Randomized trial of drug X in 120 adults with sepsis.",
            "",
            cache_entry={"journal": "NEJM", "is_retracted": False},
        )
        self.assertEqual(res10.population, ApplicabilityPopulation.HUMAN)
        self.assertEqual(res10.setting, ExperimentalSetting.CLINICAL_INTERVENTIONAL)
        self.assertEqual(res10.legacy_tier, EvidenceApplicability.HUMAN)

    def test_structured_applicability_validation_and_deep_immutability(self):
        # Invalid enum values
        with self.assertRaises(TypeError):
            StructuredApplicability(
                population="HUMAN",  # type: ignore[arg-type]
                setting=ExperimentalSetting.CLINICAL_INTERVENTIONAL,
                human_subject_status=HumanSubjectStatus.HUMAN_PARTICIPANTS,
                legacy_tier=EvidenceApplicability.HUMAN,
                evidence_scope="clinical",
                source="text",
                uncertainty_tier="low",
                is_inferred=True,
                is_uncertain=False,
            )

        with self.assertRaises(TypeError):
            StructuredApplicability(
                population=ApplicabilityPopulation.HUMAN,
                setting=ExperimentalSetting.CLINICAL_INTERVENTIONAL,
                human_subject_status=HumanSubjectStatus.HUMAN_PARTICIPANTS,
                legacy_tier="HUMAN",  # type: ignore[arg-type]
                evidence_scope="clinical",
                source="text",
                uncertainty_tier="low",
                is_inferred=True,
                is_uncertain=False,
            )

        # Invalid boolean / string fields
        with self.assertRaises(TypeError):
            StructuredApplicability(
                population=ApplicabilityPopulation.HUMAN,
                setting=ExperimentalSetting.CLINICAL_INTERVENTIONAL,
                human_subject_status=HumanSubjectStatus.HUMAN_PARTICIPANTS,
                legacy_tier=EvidenceApplicability.HUMAN,
                evidence_scope="clinical",
                source="text",
                uncertainty_tier="low",
                is_inferred=1,  # type: ignore[arg-type]
                is_uncertain=False,
            )

        with self.assertRaises(ValueError):
            StructuredApplicability(
                population=ApplicabilityPopulation.HUMAN,
                setting=ExperimentalSetting.CLINICAL_INTERVENTIONAL,
                human_subject_status=HumanSubjectStatus.HUMAN_PARTICIPANTS,
                legacy_tier=EvidenceApplicability.HUMAN,
                evidence_scope="",
                source="text",
                uncertainty_tier="low",
                is_inferred=True,
                is_uncertain=False,
            )

        # Incompatible dimensions rejected unless marked uncertain
        for bad_kwargs in (
            dict(
                population=ApplicabilityPopulation.CELL_TISSUE,
                setting=ExperimentalSetting.IN_VITRO,
                human_subject_status=HumanSubjectStatus.HUMAN_PARTICIPANTS,
                legacy_tier=EvidenceApplicability.HUMAN,
            ),
            dict(
                population=ApplicabilityPopulation.HUMAN,
                setting=ExperimentalSetting.IN_VIVO_ANIMAL,
                human_subject_status=HumanSubjectStatus.NO_HUMAN_SUBJECTS,
                legacy_tier=EvidenceApplicability.HUMAN,
            ),
            dict(
                population=ApplicabilityPopulation.ANIMAL,
                setting=ExperimentalSetting.CLINICAL_INTERVENTIONAL,
                human_subject_status=HumanSubjectStatus.HUMAN_PARTICIPANTS,
                legacy_tier=EvidenceApplicability.HUMAN,
            ),
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                with self.assertRaises(ValueError):
                    StructuredApplicability(
                        evidence_scope="test",
                        source="test",
                        uncertainty_tier="low",
                        is_inferred=False,
                        is_uncertain=False,
                        **bad_kwargs,
                    )

        # Tuple immutability and fresh list isolation in to_dict()
        matched_in = ["sig_a", "sig_b"]
        sa = StructuredApplicability(
            population=ApplicabilityPopulation.HUMAN,
            setting=ExperimentalSetting.CLINICAL_INTERVENTIONAL,
            human_subject_status=HumanSubjectStatus.HUMAN_PARTICIPANTS,
            legacy_tier=EvidenceApplicability.HUMAN,
            evidence_scope="clinical_interventional",
            source="text_fallback",
            uncertainty_tier="medium",
            is_inferred=True,
            is_uncertain=False,
            matched_signals=matched_in,
        )
        matched_in.append("MUTATED")
        self.assertIsInstance(sa.matched_signals, tuple)
        self.assertEqual(sa.matched_signals, ("sig_a", "sig_b"))

        d = sa.to_dict()
        d["matched_signals"].append("MUTATED_DICT")
        self.assertEqual(sa.matched_signals, ("sig_a", "sig_b"))
        json.dumps(sa.to_dict(), allow_nan=False)

    def test_evidence_item_from_dict_deep_copy_and_non_string_metadata_rejection(self):
        nested_list = ["Humans", "Aged"]
        nested_dict = {"inner": [1, 2]}
        nested_set = {"tag_a"}
        raw = {
            "pmid": "88801",
            "title": "Randomized trial in adults.",
            "text": "100 adults enrolled.",
            "score": 0.9,
            "metadata": {
                "mesh_terms": nested_list,
                "nested": nested_dict,
                "tags": nested_set,
            },
        }
        item = EvidenceItem.from_dict(raw)

        # Mutate caller-owned containers after construction
        nested_list.append("Mice")
        nested_dict["inner"].append(999)
        nested_set.add("MUTATED")
        raw["metadata"]["extra"] = "MUTATED"

        self.assertEqual(item.metadata["mesh_terms"], ["Humans", "Aged"])
        self.assertEqual(item.metadata["nested"], {"inner": [1, 2]})
        self.assertEqual(item.metadata["tags"], {"tag_a"})
        self.assertNotIn("extra", item.metadata)

        # Cyclic metadata does not raise RecursionError
        cyclic: dict = {"label": "safe"}
        cyclic["self"] = cyclic
        item_cyclic = EvidenceItem.from_dict(
            {"pmid": "88802", "title": "Study", "text": "", "score": 0.5, "metadata": {"cyc": cyclic}}
        )
        self.assertIn("cyc", item_cyclic.metadata)

        # Non-string list items do not leak object reprs into signals
        sentinel = object()
        res = assess_evidence_applicability(
            "Clinical trial in adults.",
            "",
            metadata={"mesh_terms": [sentinel, 123, None, "Humans"]},
        )
        joined = " ".join(res.matched_signals + res.conflicting_signals)
        self.assertNotIn("0x", joined)
        self.assertNotIn("object object", joined)

    def test_paired_observational_only_gate_comparison_across_six_categories(self):
        # Verify gate decisions, verified/quarantined/mechanistic/validity outputs remain identical
        # between default observational mode and opt-in applicability reason code emission.
        contract = ScoreContract(
            contract_id="step4-cal",
            scale_name=ScoreScale.COSINE_SIMILARITY.value,
            normalization_method="cosine_clamped_[0,1]",
            domain_min=-1.0,
            domain_max=1.0,
            is_bounded=True,
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(
                method="platt_scaling",
                calibration_dataset="cal-ds",
                validation_reference="cal-ref",
                calibrated_at="2026-01-01",
                ece=0.02,
            ),
            allows_high_risk=True,
        )
        norm_cfg = ScoreNormalizationConfig(
            scale=ScoreScale.COSINE_SIMILARITY,
        )
        gate_default = TriStateEvidenceGate(
            config=GateConfig(score_normalization=norm_cfg, score_contract=contract, emit_applicability_reason_codes=False)
        )
        gate_codes = TriStateEvidenceGate(
            config=GateConfig(score_normalization=norm_cfg, score_contract=contract, emit_applicability_reason_codes=True)
        )

        cases = [
            (
                "human_clinical",
                "Randomized trial of drug X in 120 adults with sepsis.",
                "Adult patients were randomized to drug X vs placebo with improved survival.",
                {},
            ),
            (
                "animal",
                "Murine model of acute kidney injury in C57BL/6 mice.",
                "Mice treated with compound A showed reduced renal tubular injury.",
                {},
            ),
            (
                "human_cell_line",
                "HeLa cell culture treated with compound Z.",
                "Cells incubated with compound Z showed reduced viability in vitro.",
                {},
            ),
            (
                "human_secondary_data",
                "Retrospective EHR study of hospital records from 5000 diabetic patients.",
                "Electronic health record analysis showed lower hospitalization rates.",
                {},
            ),
            (
                "mixed",
                "Study containing a mouse experiment and an independent prospective cohort of 120 adults.",
                "Mice and 120 adult participants both exhibited lower inflammation.",
                {},
            ),
            (
                "conflicting_metadata",
                "HeLa cell culture treated with compound Z.",
                "Cell culture assay demonstrated reduced proliferation.",
                {"study_type": "rct"},
            ),
        ]

        for label, title, text, meta in cases:
            with self.subTest(case=label):
                items = [
                    EvidenceItem(source_id=f"{label}-1", title=title, text=text, score=0.92, metadata=dict(meta)),
                    EvidenceItem(source_id=f"{label}-2", title=title, text=text, score=0.90, metadata=dict(meta)),
                ]
                r_def = gate_default.evaluate("What is the efficacy of treatment X?", items)
                r_cod = gate_codes.evaluate("What is the efficacy of treatment X?", items)

                self.assertEqual(r_def.decision, r_cod.decision)
                self.assertEqual(r_def.verified_evidence, r_cod.verified_evidence)
                self.assertEqual(r_def.quarantined_evidence, r_cod.quarantined_evidence)
                self.assertEqual(r_def.mechanistic_evidence, r_cod.mechanistic_evidence)
                self.assertAlmostEqual(r_def.cumulative_validity, r_cod.cumulative_validity, places=12)

                step = next(s for s in r_def.trace if s.stage == "applicability_classification")
                self.assertEqual(step.details["enforcement_mode"], "observational_only")

                if label == "human_secondary_data":
                    self.assertEqual(len(r_def.uncertainty.human_secondary_data_sources), 2)
                    self.assertIn(ReasonCode.HUMAN_SECONDARY_DATA, r_cod.reason_codes)
                elif label == "human_cell_line":
                    self.assertEqual(len(r_def.uncertainty.human_derived_material_sources), 2)
                    self.assertEqual(len(r_def.uncertainty.non_human_evidence_sources), 2)
                    self.assertIn(ReasonCode.HUMAN_DERIVED_MATERIAL_ONLY, r_cod.reason_codes)
                elif label == "conflicting_metadata":
                    self.assertEqual(len(r_def.uncertainty.conflicting_applicability_sources), 2)
                    self.assertIn(ReasonCode.APPLICABILITY_CONFLICTING_SIGNALS, r_cod.reason_codes)
                elif label == "animal":
                    self.assertEqual(len(r_def.uncertainty.non_human_evidence_sources), 2)

                json.dumps(r_def.to_dict(), allow_nan=False)
                json.dumps(r_cod.to_dict(), allow_nan=False)


class TestPhase4Step6MicroCorrections(unittest.TestCase):
    def test_mixed_bench_rct_with_rct_metadata_never_becomes_human_participants(self):
        # A. HeLa cell culture + RCT text + RCT metadata
        res_a = assess_evidence_applicability(
            "HeLa cell culture in a randomized controlled trial.",
            "",
            metadata={"study_type": "rct"},
        )
        self.assertNotEqual(res_a.human_subject_status, HumanSubjectStatus.HUMAN_PARTICIPANTS)
        self.assertNotEqual(res_a.population, ApplicabilityPopulation.HUMAN)
        self.assertNotEqual(res_a.legacy_tier, EvidenceApplicability.HUMAN)
        self.assertTrue(res_a.is_uncertain)
        self.assertTrue(res_a.conflicting_signals)

        # B. Human PBMC culture + RCT text + RCT metadata
        res_b = assess_evidence_applicability(
            "Human PBMC cultures stimulated with antigen in a randomized controlled trial.",
            "",
            metadata={"study_type": "rct"},
        )
        self.assertNotEqual(res_b.human_subject_status, HumanSubjectStatus.HUMAN_PARTICIPANTS)
        self.assertNotEqual(res_b.population, ApplicabilityPopulation.HUMAN)
        self.assertNotEqual(res_b.legacy_tier, EvidenceApplicability.HUMAN)
        self.assertTrue(res_b.is_uncertain)
        self.assertTrue(res_b.conflicting_signals)

        # C. Genuine clinical trial with RCT metadata
        res_c = assess_evidence_applicability(
            "Human participants enrolled in a randomized controlled trial.",
            "",
            metadata={"study_type": "rct"},
        )
        self.assertEqual(res_c.population, ApplicabilityPopulation.HUMAN)
        self.assertEqual(res_c.setting, ExperimentalSetting.CLINICAL_INTERVENTIONAL)
        self.assertEqual(res_c.human_subject_status, HumanSubjectStatus.HUMAN_PARTICIPANTS)
        self.assertEqual(res_c.legacy_tier, EvidenceApplicability.HUMAN)
        self.assertFalse(res_c.is_uncertain)
        self.assertEqual(res_c.conflicting_signals, ())

        # D. Ex-vivo human blood with RCT metadata
        res_d = assess_evidence_applicability(
            "Human blood collected from volunteers for ex-vivo assays.",
            "",
            metadata={"study_type": "rct"},
        )
        self.assertEqual(res_d.population, ApplicabilityPopulation.CELL_TISSUE)
        self.assertEqual(res_d.setting, ExperimentalSetting.EX_VIVO)
        self.assertEqual(res_d.human_subject_status, HumanSubjectStatus.HUMAN_DERIVED_MATERIAL)
        self.assertEqual(res_d.legacy_tier, EvidenceApplicability.IN_VITRO)
        self.assertTrue(res_d.is_uncertain)
        self.assertTrue(res_d.conflicting_signals)

        # E. HeLa cell culture with RCT metadata and no clinical text
        res_e = assess_evidence_applicability(
            "HeLa cell culture treated with compound Z.",
            "",
            metadata={"study_type": "rct"},
        )
        self.assertEqual(res_e.population, ApplicabilityPopulation.CELL_TISSUE)
        self.assertEqual(res_e.setting, ExperimentalSetting.IN_VITRO)
        self.assertEqual(res_e.human_subject_status, HumanSubjectStatus.HUMAN_DERIVED_MATERIAL)
        self.assertEqual(res_e.legacy_tier, EvidenceApplicability.IN_VITRO)
        self.assertTrue(res_e.is_uncertain)
        self.assertTrue(res_e.conflicting_signals)

        # F. Genuine clinical trial with prior animal background
        res_f = assess_evidence_applicability(
            "Phase III RCT of Drug R.",
            "Prior mouse studies suggested vascular benefit. In this randomized controlled trial, 200 adult patients were enrolled.",
            metadata={"study_type": "rct"},
        )
        self.assertEqual(res_f.population, ApplicabilityPopulation.HUMAN)
        self.assertEqual(res_f.setting, ExperimentalSetting.CLINICAL_INTERVENTIONAL)
        self.assertEqual(res_f.human_subject_status, HumanSubjectStatus.HUMAN_PARTICIPANTS)
        self.assertEqual(res_f.legacy_tier, EvidenceApplicability.HUMAN)
        self.assertFalse(res_f.is_uncertain)
        self.assertEqual(res_f.conflicting_signals, ())

    def test_to_legacy_doc_deep_copy_and_independent_copies(self):
        shared = ["shared"]
        item = EvidenceItem.from_dict({
            "pmid": "STEP6-LEGACY",
            "title": "Study",
            "text": "Randomized trial in 100 adults.",
            "score": 0.9,
            "metadata": {
                "nl": ["a", ["deep_a"]],
                "nd": {"k": {"inner": [1, 2]}},
                "ns": {"tag_1"},
                "shared1": shared,
                "shared2": shared,
            },
        })

        doc1 = item.to_legacy_doc()
        doc2 = item.to_legacy_doc()

        # Mutate nested list, dict, set, deeply nested value, and shared container via doc1
        doc1["metadata"]["nl"][1].append("MUTATED")
        doc1["metadata"]["nd"]["k"]["inner"].append(999)
        doc1["metadata"]["ns"].add("MUTATED_TAG")
        doc1["metadata"]["shared1"].append("MUTATED_SHARED")
        doc1["metadata"]["extra"] = "MUTATED_EXTRA"

        # Original EvidenceItem must remain completely untouched
        self.assertEqual(item.metadata["nl"], ["a", ["deep_a"]])
        self.assertEqual(item.metadata["nd"], {"k": {"inner": [1, 2]}})
        self.assertEqual(item.metadata["ns"], {"tag_1"})
        self.assertEqual(item.metadata["shared1"], ["shared"])
        self.assertEqual(item.metadata["shared2"], ["shared"])
        self.assertNotIn("extra", item.metadata)

        # Second to_legacy_doc() call must be independent of doc1 mutations
        self.assertEqual(doc2["metadata"]["nl"], ["a", ["deep_a"]])
        self.assertEqual(doc2["metadata"]["nd"], {"k": {"inner": [1, 2]}})
        self.assertEqual(doc2["metadata"]["ns"], {"tag_1"})
        self.assertEqual(doc2["metadata"]["shared1"], ["shared"])
        self.assertNotIn("extra", doc2["metadata"])

        # Cyclic metadata passed directly to EvidenceItem must not crash to_legacy_doc()
        cyc: dict = {"x": 1}
        cyc["self"] = cyc
        item_cyc = EvidenceItem(source_id="CYC-1", text="t", score=0.5, metadata={"cyc": cyc})
        doc_cyc = item_cyc.to_legacy_doc()
        self.assertEqual(doc_cyc["metadata"]["cyc"]["self"], "[cyclic_reference]")
        json.dumps(
            {k: v for k, v in doc_cyc["metadata"].items()},
            allow_nan=False,
        )

    def test_mixed_observational_cohorts_and_animal_plus_cell_line(self):
        # Positive mixed animal + human cohort phrasing
        for text in (
            "Effects of Drug X: a mouse experiment and adult cohort of 80 patients.",
            "A rat experiment and prospective human cohort evaluating biomarker A.",
            "Mouse experiments alongside an independent prospective cohort of adult participants.",
        ):
            with self.subTest(text=text):
                res = assess_evidence_applicability(text, "")
                self.assertEqual(res.population, ApplicabilityPopulation.MIXED)
                self.assertEqual(res.setting, ExperimentalSetting.MIXED)
                self.assertEqual(res.human_subject_status, HumanSubjectStatus.MIXED)
                self.assertEqual(res.legacy_tier, EvidenceApplicability.MIXED)
                self.assertTrue(res.is_uncertain)

        # Bare "cohort" in non-human context must NOT trigger human clinical
        animal_cohort = assess_evidence_applicability(
            "Age-matched cohort of 40 C57BL/6 mice treated with agent X.",
            "",
        )
        self.assertEqual(animal_cohort.population, ApplicabilityPopulation.ANIMAL)
        self.assertEqual(animal_cohort.human_subject_status, HumanSubjectStatus.NO_HUMAN_SUBJECTS)

        # Animal in-vivo + human HepG2 cell culture
        mixed_animal_cell = assess_evidence_applicability(
            "C57BL/6 mice dosed with Drug X and human HepG2 cell culture experiments.",
            "",
        )
        self.assertEqual(mixed_animal_cell.population, ApplicabilityPopulation.MIXED)
        self.assertEqual(mixed_animal_cell.setting, ExperimentalSetting.MIXED)
        self.assertEqual(mixed_animal_cell.human_subject_status, HumanSubjectStatus.HUMAN_DERIVED_MATERIAL)
        self.assertEqual(mixed_animal_cell.legacy_tier, EvidenceApplicability.MIXED)
        self.assertNotEqual(mixed_animal_cell.human_subject_status, HumanSubjectStatus.HUMAN_PARTICIPANTS)
        self.assertTrue(mixed_animal_cell.is_uncertain)

        # Negative controls must stay distinct and non-MIXED
        bg_mouse_hepg2 = assess_evidence_applicability(
            "Toxicity of Drug X.",
            "Prior mouse studies suggested hepatic effects. Human HepG2 cell culture experiments measured viability.",
        )
        self.assertEqual(bg_mouse_hepg2.population, ApplicabilityPopulation.CELL_TISSUE)
        self.assertEqual(bg_mouse_hepg2.setting, ExperimentalSetting.IN_VITRO)
        self.assertEqual(bg_mouse_hepg2.human_subject_status, HumanSubjectStatus.HUMAN_DERIVED_MATERIAL)
        self.assertEqual(bg_mouse_hepg2.legacy_tier, EvidenceApplicability.IN_VITRO)

        human_cell_only = assess_evidence_applicability("Human HepG2 cell culture viability assay.", "")
        self.assertEqual(human_cell_only.population, ApplicabilityPopulation.CELL_TISSUE)
        self.assertEqual(human_cell_only.legacy_tier, EvidenceApplicability.IN_VITRO)

        animal_bg_disease = assess_evidence_applicability(
            "Murine Heart Failure Model.",
            "Heart failure kills millions of patients globally. Mice received Agent K daily.",
        )
        self.assertEqual(animal_bg_disease.population, ApplicabilityPopulation.ANIMAL)
        self.assertEqual(animal_bg_disease.legacy_tier, EvidenceApplicability.PRECLINICAL)

        review_cell = assess_evidence_applicability(
            "Comprehensive narrative review of human HepG2 cell line findings in drug metabolism.",
            "",
        )
        self.assertEqual(review_cell.population, ApplicabilityPopulation.CELL_TISSUE)
        self.assertEqual(review_cell.setting, ExperimentalSetting.SYNTHESIS)
        self.assertEqual(review_cell.human_subject_status, HumanSubjectStatus.HUMAN_DERIVED_MATERIAL)
        self.assertNotEqual(review_cell.human_subject_status, HumanSubjectStatus.HUMAN_PARTICIPANTS)

    def test_prior_clinical_trial_background_and_negated_synthetic_dataset(self):
        # A. Prior clinical trial background
        bg_trials_cells = assess_evidence_applicability(
            "Laboratory Study of Compound X.",
            "Previous randomized trials motivated this laboratory study using cell cultures.",
        )
        self.assertEqual(bg_trials_cells.population, ApplicabilityPopulation.CELL_TISSUE)
        self.assertEqual(bg_trials_cells.setting, ExperimentalSetting.IN_VITRO)
        self.assertEqual(bg_trials_cells.legacy_tier, EvidenceApplicability.IN_VITRO)

        intro_trials = assess_evidence_applicability(
            "Methodological Notes.",
            "Prior clinical trials are discussed in the introduction.",
        )
        self.assertEqual(intro_trials.population, ApplicabilityPopulation.UNKNOWN)
        self.assertEqual(intro_trials.setting, ExperimentalSetting.UNKNOWN)

        current_rct_prior_animal = assess_evidence_applicability(
            "Current Randomized Trial.",
            "Prior mouse studies suggested benefit. In this randomized controlled trial, 200 adult patients were enrolled.",
        )
        self.assertEqual(current_rct_prior_animal.population, ApplicabilityPopulation.HUMAN)
        self.assertEqual(current_rct_prior_animal.setting, ExperimentalSetting.CLINICAL_INTERVENTIONAL)
        self.assertEqual(current_rct_prior_animal.human_subject_status, HumanSubjectStatus.HUMAN_PARTICIPANTS)

        genuine_mixed_rct_lab = assess_evidence_applicability(
            "Translational Clinical Trial.",
            "Randomized controlled trial in 120 adults incorporating laboratory cell experiments on compound X.",
        )
        self.assertEqual(genuine_mixed_rct_lab.population, ApplicabilityPopulation.MIXED)
        self.assertEqual(genuine_mixed_rct_lab.setting, ExperimentalSetting.MIXED)
        self.assertEqual(genuine_mixed_rct_lab.legacy_tier, EvidenceApplicability.MIXED)

        # B. Negated synthetic dataset vs positive controls
        for neg_title, neg_text, exp_pop in (
            (
                "Chemical Synthesis Study.",
                "The term synthetic appears in the synthesis of a chemical compound, not a synthetic dataset, tested in molecular kinetics.",
                ApplicabilityPopulation.UNKNOWN,
            ),
            (
                "Compound Kinetics.",
                "Synthetic small-molecule synthesis in a cell-free assay.",
                ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL,
            ),
            (
                "Inhibition Screen.",
                "Synthetic compound tested in a biochemical assay.",
                ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL,
            ),
        ):
            with self.subTest(neg=neg_text):
                r_neg = assess_evidence_applicability(neg_title, neg_text)
                self.assertNotEqual(r_neg.population, ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC)
                self.assertNotEqual(r_neg.setting, ExperimentalSetting.IN_SILICO)
                self.assertEqual(r_neg.population, exp_pop)

        for pos_text in (
            "Computational simulation on a synthetic dataset.",
            "A predictive model trained on a synthetic dataset.",
            "Molecular simulation of a receptor.",
        ):
            with self.subTest(pos=pos_text):
                r_pos = assess_evidence_applicability("Simulation Study", pos_text)
                self.assertEqual(r_pos.population, ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC)
                self.assertEqual(r_pos.setting, ExperimentalSetting.IN_SILICO)

    def test_structured_applicability_legacy_tier_consistency_policy(self):
        # Legitimate combinations must be accepted
        valid_states = [
            (ApplicabilityPopulation.HUMAN, ExperimentalSetting.CLINICAL_INTERVENTIONAL, HumanSubjectStatus.HUMAN_PARTICIPANTS, EvidenceApplicability.HUMAN, False, ()),
            (ApplicabilityPopulation.HUMAN, ExperimentalSetting.CLINICAL_OBSERVATIONAL, HumanSubjectStatus.HUMAN_SECONDARY_DATA, EvidenceApplicability.HUMAN, False, ()),
            (ApplicabilityPopulation.CELL_TISSUE, ExperimentalSetting.IN_VITRO, HumanSubjectStatus.HUMAN_DERIVED_MATERIAL, EvidenceApplicability.IN_VITRO, False, ()),
            (ApplicabilityPopulation.ANIMAL, ExperimentalSetting.IN_VIVO_ANIMAL, HumanSubjectStatus.NO_HUMAN_SUBJECTS, EvidenceApplicability.PRECLINICAL, False, ()),
            (ApplicabilityPopulation.ANIMAL, ExperimentalSetting.EX_VIVO, HumanSubjectStatus.NO_HUMAN_SUBJECTS, EvidenceApplicability.PRECLINICAL, False, ()),
            (ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL, ExperimentalSetting.IN_VITRO, HumanSubjectStatus.NO_HUMAN_SUBJECTS, EvidenceApplicability.IN_VITRO, False, ()),
            (ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC, ExperimentalSetting.IN_SILICO, HumanSubjectStatus.NO_HUMAN_SUBJECTS, EvidenceApplicability.PRECLINICAL, False, ()),
            (ApplicabilityPopulation.MIXED, ExperimentalSetting.MIXED, HumanSubjectStatus.MIXED, EvidenceApplicability.MIXED, True, ()),
            (ApplicabilityPopulation.MIXED, ExperimentalSetting.IN_VIVO_ANIMAL, HumanSubjectStatus.HUMAN_DERIVED_MATERIAL, EvidenceApplicability.MIXED, True, ()),
            (ApplicabilityPopulation.UNKNOWN, ExperimentalSetting.UNKNOWN, HumanSubjectStatus.UNKNOWN, EvidenceApplicability.UNKNOWN, True, ()),
            # Explicit uncertain contradiction
            (ApplicabilityPopulation.CELL_TISSUE, ExperimentalSetting.IN_VITRO, HumanSubjectStatus.HUMAN_PARTICIPANTS, EvidenceApplicability.UNKNOWN, True, ("conflict_x",)),
        ]
        for pop, setting, status, leg, unc, conf in valid_states:
            with self.subTest(valid=(pop, setting, status, leg)):
                obj = StructuredApplicability(
                    population=pop,
                    setting=setting,
                    human_subject_status=status,
                    legacy_tier=leg,
                    evidence_scope="test",
                    source="test",
                    uncertainty_tier="low" if not unc else "high",
                    is_inferred=False,
                    is_uncertain=unc,
                    conflicting_signals=conf,
                )
                self.assertEqual(obj.legacy_tier, leg)

        # Inconsistent non-human or bench dimensions claiming legacy_tier=HUMAN without uncertainty+conflict must fail
        invalid_states = [
            (ApplicabilityPopulation.CELL_TISSUE, ExperimentalSetting.IN_VITRO, HumanSubjectStatus.NO_HUMAN_SUBJECTS, EvidenceApplicability.HUMAN, False, ()),
            (ApplicabilityPopulation.CELL_TISSUE, ExperimentalSetting.IN_VITRO, HumanSubjectStatus.HUMAN_DERIVED_MATERIAL, EvidenceApplicability.HUMAN, False, ()),
            (ApplicabilityPopulation.ANIMAL, ExperimentalSetting.IN_VIVO_ANIMAL, HumanSubjectStatus.NO_HUMAN_SUBJECTS, EvidenceApplicability.HUMAN, False, ()),
            (ApplicabilityPopulation.NON_CELLULAR_BIOLOGICAL, ExperimentalSetting.IN_VITRO, HumanSubjectStatus.NO_HUMAN_SUBJECTS, EvidenceApplicability.HUMAN, False, ()),
            (ApplicabilityPopulation.COMPUTATIONAL_SYNTHETIC, ExperimentalSetting.IN_SILICO, HumanSubjectStatus.NO_HUMAN_SUBJECTS, EvidenceApplicability.HUMAN, False, ()),
            (ApplicabilityPopulation.HUMAN, ExperimentalSetting.CLINICAL_INTERVENTIONAL, HumanSubjectStatus.HUMAN_PARTICIPANTS, EvidenceApplicability.PRECLINICAL, False, ()),
        ]
        for pop, setting, status, leg, unc, conf in invalid_states:
            with self.subTest(invalid=(pop, setting, status, leg)):
                with self.assertRaises(ValueError):
                    StructuredApplicability(
                        population=pop,
                        setting=setting,
                        human_subject_status=status,
                        legacy_tier=leg,
                        evidence_scope="test",
                        source="test",
                        uncertainty_tier="low",
                        is_inferred=False,
                        is_uncertain=unc,
                        conflicting_signals=conf,
                    )

    def test_step6_paired_observational_only_gate_and_p0b_stays_observational(self):
        contract = ScoreContract(
            contract_id="step6-cal",
            scale_name=ScoreScale.COSINE_SIMILARITY.value,
            normalization_method="cosine_clamped_[0,1]",
            domain_min=-1.0,
            domain_max=1.0,
            is_bounded=True,
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(method="platt", calibration_dataset="ds"),
            allows_high_risk=True,
        )
        gate_off = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=contract,
                emit_applicability_reason_codes=False,
            )
        )
        gate_on = TriStateEvidenceGate(
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
                score_contract=contract,
                emit_applicability_reason_codes=True,
            )
        )

        items = [
            EvidenceItem(
                source_id="H-RCT-MIX",
                title="HeLa cell culture in a randomized controlled trial.",
                text="HeLa cells were assayed.",
                score=0.92,
                metadata={"year": 2024, "study_type": "rct"},
            ),
            EvidenceItem(
                source_id="NEG-SYNTH",
                title="Chemical Synthesis Study.",
                text="Not a synthetic dataset; small-molecule assay.",
                score=0.90,
                metadata={"year": 2024},
            ),
        ]
        r_off = gate_off.evaluate("What is the efficacy of drug X?", items)
        r_on = gate_on.evaluate("What is the efficacy of drug X?", items)
        self.assertEqual(r_off.decision, r_on.decision)
        self.assertEqual(r_off.verified_evidence, r_on.verified_evidence)
        self.assertEqual(r_off.quarantined_evidence, r_on.quarantined_evidence)
        self.assertEqual(r_off.mechanistic_evidence, r_on.mechanistic_evidence)
        self.assertEqual(r_off.cumulative_validity, r_on.cumulative_validity)
        self.assertIn("H-RCT-MIX", r_off.uncertainty.conflicting_applicability_sources)
        self.assertIn(ReasonCode.APPLICABILITY_CONFLICTING_SIGNALS, r_on.reason_codes)

        # P0-B observational compatibility check (DISABLED restores Phase 4 behavior; CONFIGURABLE enforces ABSTAIN)
        p0b_contract = ScoreContract(
            contract_id="p0b-step6",
            scale_name=ScoreScale.CROSS_ENCODER_LOGIT.value,
            normalization_method="logistic_sigmoid",
            is_bounded=False,
            is_calibrated=True,
            calibration_provenance=CalibrationProvenance(method="platt", calibration_dataset="ds"),
            allows_high_risk=True,
        )
        p0b_docs = [
            EvidenceItem(source_id="INV-1", title="Cell assay", text="HeLa cell culture in vitro.", score=9.0, metadata={"year": 2024, "evidence_applicability": "IN_VITRO"}),
            EvidenceItem(source_id="INV-2", title="Cell assay 2", text="HEK293 cell culture in vitro.", score=8.5, metadata={"year": 2024, "evidence_applicability": "IN_VITRO"}),
        ]
        p0b_obs = TriStateEvidenceGate(
            config=GateConfig(
                score_contract=p0b_contract,
                applicability_policy=ApplicabilityPolicyConfig(mode=ApplicabilityEnforcementMode.DISABLED),
            )
        ).evaluate("What is the emergency treatment for acute myocardial infarction?", p0b_docs)
        self.assertEqual(p0b_obs.decision, GateDecision.ANSWER)
        self.assertIn("INV-1", p0b_obs.uncertainty.non_human_evidence_sources)

        p0b_enf = TriStateEvidenceGate(
            config=GateConfig(score_contract=p0b_contract)
        ).evaluate("What is the emergency treatment for acute myocardial infarction?", p0b_docs)
        self.assertEqual(p0b_enf.decision, GateDecision.ABSTAIN)
        self.assertIn(ReasonCode.INSUFFICIENT_ELIGIBLE_HUMAN_EVIDENCE, p0b_enf.reason_codes)


if __name__ == "__main__":
    unittest.main(verbosity=2)
