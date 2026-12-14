"""
Phase 0 Characterization Snapshot Tests (Read-Only Behavioral Freeze).

Replays 31 deterministic cases covering ANSWER / CONFLICT / ABSTAIN, HIGH / MEDIUM / LOW
risk, human / non-human evidence, valid / invalid scores, missing metadata, and
conflicting / concordant pairs against `characterization_snapshot.json`, plus explicit
reviewed phase deltas in `phase1_snapshot_deltas.json`.

IMPORTANT:
- `characterization_snapshot.json` records Phase 0 behavior only; it is NOT a clinical correctness oracle.
- NEVER auto-update `characterization_snapshot.json`. Any intentional change is tracked in a
  separate reviewed delta fixture (`phase1_snapshot_deltas.json`).
"""

import json
import math
from pathlib import Path

from medisphere_evidence import (
    EvidenceItem,
    GateConfig,
    MetadataConfig,
    MetadataExtractor,
    ScoreNormalizationConfig,
    ScoreScale,
    TriStateEvidenceGate,
)

SNAPSHOT_PATH = Path(__file__).resolve().parent / "characterization_snapshot.json"
PHASE1_DELTAS_PATH = Path(__file__).resolve().parent / "phase1_snapshot_deltas.json"
PHASE2_DELTAS_PATH = Path(__file__).resolve().parent / "phase2_snapshot_deltas.json"
PHASE5_DELTAS_PATH = Path(__file__).resolve().parent / "phase5_snapshot_deltas.json"
PHASE7_DELTAS_PATH = Path(__file__).resolve().parent / "phase7_snapshot_deltas.json"
PHASE8_DELTAS_PATH = Path(__file__).resolve().parent / "phase8_snapshot_deltas.json"
PHASE9_DELTAS_PATH = Path(__file__).resolve().parent / "phase9_snapshot_deltas.json"


def _build_gate(preset: str) -> TriStateEvidenceGate:
    extractor = MetadataExtractor(config=MetadataConfig(reference_year=2026))
    if preset == "default":
        return TriStateEvidenceGate(metadata_validator=extractor)
    if preset == "cosine":
        return TriStateEvidenceGate(
            metadata_validator=extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY)
            ),
        )
    if preset == "bm25":
        return TriStateEvidenceGate(
            metadata_validator=extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.BM25)
            ),
        )
    if preset == "normalized":
        return TriStateEvidenceGate(
            metadata_validator=extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.NORMALIZED)
            ),
        )
    if preset == "raw_uncalibrated":
        return TriStateEvidenceGate(
            metadata_validator=extractor,
            config=GateConfig(
                score_normalization=ScoreNormalizationConfig(scale=ScoreScale.RAW_UNCALIBRATED)
            ),
        )
    raise ValueError(f"Unknown preset: {preset}")


def _make_evidence(raw_docs):
    items = []
    for d in raw_docs:
        score = d["score"]
        if score == "INF":
            score = float("inf")
        elif score == "NAN":
            score = float("nan")
        items.append(
            EvidenceItem(
                source_id=d["source_id"],
                title=d.get("title", ""),
                text=d.get("text", ""),
                score=score,
                score_scale=d.get("score_scale"),
                metadata=d.get("metadata", {}),
            )
        )
    return items


CHARACTERIZATION_CASES = [
    {
        "case_id": "C01_HIGH_CONCORDANT_ANSWER",
        "preset": "default",
        "query": "Anticoagulation therapy after acute myocardial infarction",
        "evidence": [
            {"source_id": "101", "title": "AMI Anticoagulation RCT 2024", "text": "Double-blind randomized controlled trial in adults showed significantly improved survival.", "score": 8.5, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "102", "title": "AMI Meta-Analysis 2023", "text": "Systematic review and meta-analysis in adult patients showed reduced mortality.", "score": 8.2, "metadata": {"year": 2023, "study_type": "meta_analysis"}},
        ],
    },
    {
        "case_id": "C02_HIGH_EMERGENCY_ANSWER",
        "preset": "default",
        "query": "Emergency thrombolysis guidelines for acute ischemic stroke",
        "evidence": [
            {"source_id": "103", "title": "Alteplase Stroke Trial 2024", "text": "Randomized controlled trial in adults demonstrated efficacy.", "score": 9.1, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "104", "title": "Stroke Thrombolysis Meta-Analysis 2022", "text": "Pooled analysis of trials in adults showed improved outcome.", "score": 7.8, "metadata": {"year": 2022, "study_type": "meta_analysis"}},
        ],
    },
    {
        "case_id": "C03_HIGH_DIRECT_CONFLICT",
        "preset": "default",
        "query": "Does Drug Alpha improve survival in acute myocardial infarction?",
        "evidence": [
            {"source_id": "105", "title": "Drug Alpha Significantly Improved Survival in Adult AMI", "text": "Randomized controlled trial in adults reduced mortality.", "score": 9.0, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "106", "title": "Drug Alpha Failed to Improve Survival in Adult AMI", "text": "Randomized controlled trial in adults failed to reduce mortality.", "score": 8.8, "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C04_HIGH_EMPTY_ABSTAIN",
        "preset": "default",
        "query": "Emergency department septic shock resuscitation",
        "evidence": [],
    },
    {
        "case_id": "C05_HIGH_LOW_SCORE_ABSTAIN",
        "preset": "default",
        "query": "Management of ventricular fibrillation cardiac arrest",
        "evidence": [
            {"source_id": "107", "title": "Unrelated Review 2024", "text": "General review.", "score": 2.0, "metadata": {"year": 2024}},
            {"source_id": "108", "title": "Another Low Relevance Paper 2024", "text": "General notes.", "score": 1.5, "metadata": {"year": 2024}},
        ],
    },
    {
        "case_id": "C06_HIGH_RETRACTED_ABSTAIN",
        "preset": "default",
        "query": "Emergency hydroxychloroquine protocol for acute viral pneumonitis",
        "evidence": [
            {"source_id": "109", "title": "RETRACTED: Miracle Protocol 2024", "text": "Statement of Retraction: This article has been retracted.", "score": 11.0, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "110", "title": "Supporting Cohort 2024", "text": "Prospective cohort study in adults.", "score": 7.0, "metadata": {"year": 2024, "study_type": "cohort"}},
        ],
    },
    {
        "case_id": "C07_HIGH_EOC_QUARANTINED_ABSTAIN",
        "preset": "default",
        "query": "Warfarin anticoagulation protocol in pulmonary embolism",
        "evidence": [
            {"source_id": "111", "title": "PE Anticoagulation Trial", "text": "Editorial Expression of Concern: validity of data questioned.", "score": 10.5, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "112", "title": "PE Trial 2", "text": "Single case report.", "score": 3.0, "metadata": {"year": 2024}},
        ],
    },
    {
        "case_id": "C08_HIGH_QUORUM_ONE_ABSTAIN",
        "preset": "default",
        "query": "Chemotherapy dosing toxicity in acute leukemia",
        "evidence": [
            {"source_id": "113", "title": "Acute Leukemia RCT 2024", "text": "Randomized controlled trial in adults.", "score": 9.5, "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C09_HIGH_INVITRO_CURRENT_BEHAVIOR",
        "preset": "default",
        "query": "Emergency treatment for acute myocardial infarction",
        "evidence": [
            {"source_id": "114", "title": "Compound X in vitro cell culture study 2024", "text": "In vitro cell culture experiment showed protective effect.", "score": 9.0, "metadata": {"year": 2024}},
            {"source_id": "115", "title": "Compound X cell lines study 2024", "text": "In vitro cultured cells showed beneficial effect.", "score": 8.5, "metadata": {"year": 2024}},
        ],
    },
    {
        "case_id": "C10_HIGH_INF_SCORE_CURRENT_BEHAVIOR",
        "preset": "default",
        "query": "Emergency surgical resection in aortic dissection",
        "evidence": [
            {"source_id": "116", "title": "Aortic Dissection RCT 1", "text": "Randomized controlled trial in adults.", "score": "INF", "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "117", "title": "Aortic Dissection RCT 2", "text": "Randomized controlled trial in adults.", "score": "INF", "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C11_HIGH_RAW_UNCALIBRATED",
        "preset": "raw_uncalibrated",
        "query": "Acute kidney injury dialysis emergency protocol",
        "evidence": [
            {"source_id": "118", "title": "AKI RCT 1", "text": "Randomized controlled trial in adults.", "score": 0.72, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "119", "title": "AKI RCT 2", "text": "Randomized controlled trial in adults.", "score": 0.75, "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C12_HIGH_OLD_COHORT_CONFLICT_SKIPPED",
        "preset": "default",
        "query": "Does Drug X reduce mortality in heart failure?",
        "evidence": [
            {"source_id": "120", "title": "Drug X Trial 1", "text": "Drug X significantly improved survival in adults.", "score": 12.0, "metadata": {"year": 1995, "study_type": "cohort"}},
            {"source_id": "121", "title": "Drug X Trial 2", "text": "Drug X failed to improve survival in adults.", "score": 12.0, "metadata": {"year": 1995, "study_type": "cohort"}},
            {"source_id": "122", "title": "Drug X Trial 3", "text": "Drug X significantly improved survival in adults.", "score": 12.0, "metadata": {"year": 1995, "study_type": "cohort"}},
        ],
    },
    {
        "case_id": "C13_MEDIUM_CONCORDANT_ANSWER",
        "preset": "default",
        "query": "What are the cardiovascular benefits of SGLT2 inhibitors?",
        "evidence": [
            {"source_id": "201", "title": "EMPA-REG Trial 2023", "text": "Randomized controlled trial in adult patients improved survival.", "score": 7.5, "metadata": {"year": 2023, "study_type": "rct"}},
            {"source_id": "202", "title": "DAPA-HF Trial 2022", "text": "Randomized controlled trial in adults reduced worsening heart failure.", "score": 6.8, "metadata": {"year": 2022, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C14_MEDIUM_DOSING_ANSWER",
        "preset": "default",
        "query": "Metformin dosage adjustment in moderate chronic kidney disease",
        "evidence": [
            {"source_id": "203", "title": "Metformin CKD Cohort 2023", "text": "Prospective cohort study in adults.", "score": 6.5, "metadata": {"year": 2023, "study_type": "cohort"}},
            {"source_id": "204", "title": "Metformin Dosing Review 2022", "text": "Systematic review and meta-analysis in adults.", "score": 6.2, "metadata": {"year": 2022, "study_type": "meta_analysis"}},
        ],
    },
    {
        "case_id": "C15_MEDIUM_CONFLICT",
        "preset": "default",
        "query": "Drug Beta effectiveness in type 2 diabetes",
        "evidence": [
            {"source_id": "205", "title": "Drug Beta Efficacy Trial", "text": "Drug Beta demonstrated efficacy and significantly improved glycemic control in adults.", "score": 8.0, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "206", "title": "Drug Beta Inefficacy Trial", "text": "Drug Beta failed to improve outcomes and was ineffective in adults.", "score": 7.8, "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C16_MEDIUM_POPULATION_DIVERGENCE_ANSWER",
        "preset": "default",
        "query": "Drug X effectiveness in asthma management",
        "evidence": [
            {"source_id": "207", "title": "Drug X Pediatric Trial", "text": "Drug X significantly improved asthma outcomes in pediatric children.", "score": 8.5, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "208", "title": "Drug X Geriatric Trial", "text": "Drug X failed to improve asthma outcomes in elderly geriatric adults.", "score": 8.3, "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C17_MEDIUM_OUTCOME_DIVERGENCE_ANSWER",
        "preset": "default",
        "query": "Drug Y clinical outcomes in diabetes",
        "evidence": [
            {"source_id": "209", "title": "Drug Y Biomarker Study", "text": "Drug Y significantly improved glycemic control and reduced HbA1c levels in adults.", "score": 8.0, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "210", "title": "Drug Y Mortality Study", "text": "Drug Y did not significantly reduce mortality in adults.", "score": 7.9, "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C18_MEDIUM_DURATION_DIVERGENCE_ANSWER",
        "preset": "default",
        "query": "Drug Z therapy in chronic hypertension",
        "evidence": [
            {"source_id": "211", "title": "Drug Z 30-Day In-Hospital Trial", "text": "In this short-term in-hospital trial, Drug Z significantly reduced blood pressure.", "score": 8.0, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "212", "title": "Drug Z 5-Year Follow-Up Trial", "text": "Extended follow-up over 5-year duration showed Drug Z failed to improve outcome.", "score": 7.9, "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C19_MEDIUM_PRECLINICAL_VS_HUMAN",
        "preset": "default",
        "query": "Compound Z management in oncology",
        "evidence": [
            {"source_id": "213", "title": "Compound Z Mouse Model Study", "text": "In murine models, Compound Z demonstrated efficacy.", "score": 8.0, "metadata": {"year": 2024, "study_type": "preclinical"}},
            {"source_id": "214", "title": "Compound Z Adult Oncology Trial", "text": "In adult patients, Compound Z failed to improve response rate.", "score": 8.5, "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C20_MEDIUM_INTERVENTION_MISMATCH",
        "preset": "default",
        "query": "Pharmacotherapy management of heart failure",
        "evidence": [
            {"source_id": "215", "title": "Aspirin Outcomes in Heart Failure", "text": "Aspirin significantly improved survival in adults.", "score": 8.2, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "216", "title": "Clopidogrel Outcomes in Heart Failure", "text": "Clopidogrel failed to improve survival in adults.", "score": 8.1, "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C21_MEDIUM_TREND_ONLY_NO_CONFLICT",
        "preset": "default",
        "query": "Empagliflozin outcomes in chronic heart failure",
        "evidence": [
            {"source_id": "217", "title": "Empagliflozin Heart Failure Trial 1", "text": "Empagliflozin significantly improved survival (p<0.01).", "score": 8.4, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "218", "title": "Empagliflozin Heart Failure Trial 2", "text": "There was a non-significant trend towards higher events (p>0.05).", "score": 7.8, "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C22_MEDIUM_SUB_CUMULATIVE_CASE_REPORTS_ABSTAIN",
        "preset": "default",
        "query": "Diagnostic criteria for polycystic ovary syndrome",
        "evidence": [
            {"source_id": "219", "title": "PCOS Case Report 1", "text": "We report a case of PCOS.", "score": 5.5, "metadata": {"year": 2010, "study_type": "case_report"}},
            {"source_id": "220", "title": "PCOS Case Report 2", "text": "We report a case of PCOS.", "score": 5.4, "metadata": {"year": 2010, "study_type": "case_report"}},
        ],
    },
    {
        "case_id": "C23_LOW_SINGLE_REVIEW_ANSWER",
        "preset": "default",
        "query": "What is the cellular definition of atherosclerosis?",
        "evidence": [
            {"source_id": "301", "title": "Cellular Atherosclerosis Review 2024", "text": "A comprehensive review of plaque formation.", "score": 8.5, "metadata": {"year": 2024, "study_type": "review"}},
        ],
    },
    {
        "case_id": "C24_LOW_COSINE_SINGLE_REVIEW",
        "preset": "cosine",
        "query": "What is the pathophysiology of insulin resistance?",
        "evidence": [
            {"source_id": "302", "title": "Insulin Signaling Systematic Review", "text": "Systematic review of insulin pathways in adults.", "score": 0.85, "metadata": {"year": 2024}},
        ],
    },
    {
        "case_id": "C25_LOW_BM25_CONCORDANT",
        "preset": "bm25",
        "query": "Etiology and prevalence of pediatric asthma",
        "evidence": [
            {"source_id": "303", "title": "Asthma Epidemiology Meta-Analysis", "text": "Systematic review and meta-analysis in children.", "score": 18.0, "metadata": {"year": 2023, "study_type": "meta_analysis"}},
            {"source_id": "304", "title": "Asthma Cohort Study", "text": "Cohort study of asthma prevalence.", "score": 16.5, "metadata": {"year": 2022, "study_type": "cohort"}},
        ],
    },
    {
        "case_id": "C26_LOW_NORMALIZED_UNKNOWN_YEAR",
        "preset": "normalized",
        "query": "Biochemical pathway of lipid metabolism",
        "evidence": [
            {"source_id": "305", "title": "Lipid Metabolism Review", "text": "Comprehensive review of hepatic lipid synthesis.", "score": 0.90},
        ],
    },
    {
        "case_id": "C27_LOW_IRRELEVANT_ABSTAIN",
        "preset": "default",
        "query": "Does kryptonite cure lycanthropy?",
        "evidence": [
            {"source_id": "306", "title": "Mineral Properties", "text": "Unrelated study.", "score": 1.2},
        ],
    },
    {
        "case_id": "C28_LOW_EMPTY_QUERY_SINGLE_DOC",
        "preset": "default",
        "query": "   ",
        "evidence": [
            {"source_id": "307", "title": "General Biomedical Review 2024", "text": "Comprehensive review of physiology.", "score": 7.0, "metadata": {"year": 2024, "study_type": "review"}},
        ],
    },
    {
        "case_id": "C29_HIGH_COSINE_CONCORDANT",
        "preset": "cosine",
        "query": "Anticoagulation outcomes in acute pulmonary embolism",
        "evidence": [
            {"source_id": "308", "title": "PE Anticoagulation RCT 1", "text": "Randomized controlled trial in adults improved survival.", "score": 0.90, "metadata": {"year": 2024, "study_type": "rct", "is_retracted": False, "retraction_verified": True}},
            {"source_id": "309", "title": "PE Anticoagulation RCT 2", "text": "Randomized controlled trial in adults reduced mortality.", "score": 0.88, "metadata": {"year": 2023, "study_type": "rct", "is_retracted": False, "retraction_verified": True}},
        ],
    },
    {
        "case_id": "C30_MEDIUM_ONE_RETRACTED_TWO_CONCORDANT_ANSWER",
        "preset": "default",
        "query": "Metformin clinical outcomes in type 2 diabetes",
        "evidence": [
            {"source_id": "310", "title": "RETRACTED: Metformin Fraudulent Trial", "text": "This article has been retracted. Metformin failed to improve survival.", "score": 11.0, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "311", "title": "Metformin Valid Trial 1", "text": "Randomized controlled trial in adults significantly improved outcomes.", "score": 8.0, "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "312", "title": "Metformin Valid Trial 2", "text": "Randomized controlled trial in adults demonstrated efficacy.", "score": 7.8, "metadata": {"year": 2023, "study_type": "rct"}},
        ],
    },
    {
        "case_id": "C31_HIGH_NAN_COSINE_CURRENT_BEHAVIOR",
        "preset": "cosine",
        "query": "Emergency thrombolysis for acute ischemic stroke",
        "evidence": [
            {"source_id": "313", "title": "Stroke Trial A 2024", "text": "Randomized controlled trial in adults.", "score": "NAN", "metadata": {"year": 2024, "study_type": "rct"}},
            {"source_id": "314", "title": "Stroke Trial B 2024", "text": "Randomized controlled trial in adults.", "score": "NAN", "metadata": {"year": 2024, "study_type": "rct"}},
        ],
    },
]


def evaluate_case(case: dict) -> dict:
    gate = _build_gate(case["preset"])
    items = _make_evidence(case["evidence"])
    res = gate.evaluate(case["query"], items)
    return {
        "case_id": case["case_id"],
        "decision": res.decision.value,
        "risk_level": res.risk_level.value,
        "reason_codes": [rc.value for rc in res.reason_codes],
        "cumulative_validity": round(res.cumulative_validity, 3) if math.isfinite(res.cumulative_validity) else str(res.cumulative_validity),
        "verified_count": len(res.verified_evidence),
        "quarantined_count": len(res.quarantined_evidence),
    }


def test_characterization_matches_frozen_snapshot():
    assert SNAPSHOT_PATH.exists(), f"Missing characterization snapshot: {SNAPSHOT_PATH}"
    assert PHASE1_DELTAS_PATH.exists(), f"Missing Phase 1 delta fixture: {PHASE1_DELTAS_PATH}"
    assert PHASE2_DELTAS_PATH.exists(), f"Missing Phase 2 delta fixture: {PHASE2_DELTAS_PATH}"
    assert PHASE5_DELTAS_PATH.exists(), f"Missing Phase 5 delta fixture: {PHASE5_DELTAS_PATH}"
    assert PHASE7_DELTAS_PATH.exists(), f"Missing Phase 7 delta fixture: {PHASE7_DELTAS_PATH}"
    assert PHASE8_DELTAS_PATH.exists(), f"Missing Phase 8 delta fixture: {PHASE8_DELTAS_PATH}"
    assert PHASE9_DELTAS_PATH.exists(), f"Missing Phase 9 delta fixture: {PHASE9_DELTAS_PATH}"

    frozen = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    phase1_deltas = json.loads(PHASE1_DELTAS_PATH.read_text(encoding="utf-8"))
    phase2_deltas = json.loads(PHASE2_DELTAS_PATH.read_text(encoding="utf-8"))
    phase5_deltas = json.loads(PHASE5_DELTAS_PATH.read_text(encoding="utf-8"))
    phase7_deltas = json.loads(PHASE7_DELTAS_PATH.read_text(encoding="utf-8"))
    phase8_deltas = json.loads(PHASE8_DELTAS_PATH.read_text(encoding="utf-8"))
    phase9_deltas = json.loads(PHASE9_DELTAS_PATH.read_text(encoding="utf-8"))
    assert len(CHARACTERIZATION_CASES) == 31
    assert len(frozen) == 31

    frozen_by_id = {entry["case_id"]: entry for entry in frozen}
    assert len(frozen_by_id) == 31
    delta_by_id = {entry["case_id"]: entry["expected"] for entry in phase1_deltas}
    for entry in phase2_deltas:
        cid = entry["case_id"]
        assert cid not in delta_by_id, f"Duplicate delta entry across Phase 1 and Phase 2 for {cid}"
        delta_by_id[cid] = entry["expected"]
    for entry in phase5_deltas:
        delta_by_id[entry["case_id"]] = entry["expected"]
    for entry in phase7_deltas:
        delta_by_id[entry["case_id"]] = entry["expected"]
    for entry in phase8_deltas:
        delta_by_id[entry["case_id"]] = entry["expected"]
    for entry in phase9_deltas:
        delta_by_id[entry["case_id"]] = entry["expected"]

    for case in CHARACTERIZATION_CASES:
        actual = evaluate_case(case)
        expected = delta_by_id.get(case["case_id"], frozen_by_id[case["case_id"]])
        assert actual == expected, (
            f"Characterization drift on {case['case_id']}:\n"
            f"  Expected: {expected}\n"
            f"  Actual:   {actual}"
        )
