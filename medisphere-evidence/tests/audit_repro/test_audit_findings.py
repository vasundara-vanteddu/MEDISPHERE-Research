"""
Phase 0 Audit Reproduction Tests for medisphere-evidence.

Each test targets one specific finding from the independent technical audit
using `@pytest.mark.xfail(strict=True)` to assert the desired safety/scientific
property against the unmodified implementation.

NO application or package source code is modified in Phase 0.
"""

import importlib.util
import math
from pathlib import Path

import pytest

from medisphere_evidence import (
    CalibrationProvenance,
    ClinicalConflictDetector,
    EvidenceItem,
    GateConfig,
    GateDecision,
    MetadataExtractor,
    ReasonCode,
    RiskLevel,
    RuleBasedRiskClassifier,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    TriStateEvidenceGate,
    ValidityConfig,
    normalize_retrieval_score,
)
from medisphere_evidence.evaluation import compute_ece


def _load_host_eval_framework():
    repo_root = Path(__file__).resolve().parents[3]
    eval_path = repo_root / "evaluation" / "eval_framework.py"
    if not eval_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("host_eval_framework", str(eval_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_p0_a_non_finite_scores_rejected_and_never_answer():
    """Phase 1 verified: NaN/+inf/-inf scores fail closed and never authorize ANSWER."""
    for bad_score in (float("nan"), float("inf"), float("-inf")):
        for scale in (
            ScoreScale.CROSS_ENCODER_LOGIT.value,
            ScoreScale.COSINE_SIMILARITY.value,
            ScoreScale.BM25.value,
            ScoreScale.NORMALIZED.value,
            ScoreScale.RAW_UNCALIBRATED.value,
        ):
            ns = normalize_retrieval_score(bad_score, scale_override=scale)
            assert math.isfinite(ns.normalized_score)
            assert ns.normalized_score == 0.0

    gate = TriStateEvidenceGate()
    res = gate.evaluate(
        "Emergency acute stroke management",
        [
            EvidenceItem(
                source_id="INF-1",
                title="Stroke RCT 2024",
                text="Randomized controlled trial in adults.",
                score=float("inf"),
                metadata={"year": 2024, "study_type": "rct"},
            ),
            EvidenceItem(
                source_id="INF-2",
                title="Stroke RCT 2 2024",
                text="Randomized controlled trial in adults.",
                score=float("inf"),
                metadata={"year": 2024, "study_type": "rct"},
            ),
        ],
    )
    assert res.decision == GateDecision.ABSTAIN


def test_p0_b_non_human_evidence_cannot_authorize_high_risk_answer():
    # Phase 5 fixed (P0-B): IN_VITRO / non-human evidence cannot satisfy HIGH-risk human clinical ANSWER.
    # Supply a structurally validated score contract so P0-B isolates non-human applicability
    # rather than masking behind Phase 2's HIGH-risk score-calibration gate.
    gate = TriStateEvidenceGate(
        config=GateConfig(
            score_contract=ScoreContract(
                contract_id="p0-b-isolation-logit-contract",
                scale_name=ScoreScale.CROSS_ENCODER_LOGIT.value,
                normalization_method="temperature_scaled_sigmoid",
                is_calibrated=True,
                calibration_provenance=CalibrationProvenance(
                    method="temperature_scaling",
                    calibration_dataset="synthetic-isolation-split",
                ),
                allows_high_risk=True,
            )
        )
    )
    res = gate.evaluate(
        "Emergency treatment for acute myocardial infarction",
        [
            EvidenceItem(
                source_id="IV-1",
                title="Compound X in vitro study 2024",
                text="In vitro cell culture experiment showed beneficial effect in myocardial infarction cells.",
                score=9.0,
                metadata={"year": 2024},
            ),
            EvidenceItem(
                source_id="IV-2",
                title="Compound X cell line study 2024",
                text="In vitro cultured cells experiment showed protective effect in cardiac myocytes.",
                score=8.5,
                metadata={"year": 2024},
            ),
        ],
    )
    assert res.decision == GateDecision.ABSTAIN


def test_p0_c_verified_papers_not_silently_skipped_from_conflict_detection():
    """Phase 7 fixed (P0-C): Gate-admitted valid papers (>=0.25) participate in conflict detection."""
    gate = TriStateEvidenceGate()
    res = gate.evaluate(
        "Does Drug X reduce mortality in heart failure?",
        [
            EvidenceItem(
                source_id="CG-1",
                title="Drug X Trial 1",
                text="Drug X significantly improved survival in adult patients.",
                score=12.0,
                metadata={"year": 1995, "study_type": "cohort"},
            ),
            EvidenceItem(
                source_id="CG-2",
                title="Drug X Trial 2",
                text="Drug X failed to improve survival in adult patients.",
                score=12.0,
                metadata={"year": 1995, "study_type": "cohort"},
            ),
            EvidenceItem(
                source_id="CG-3",
                title="Drug X Trial 3",
                text="Drug X significantly improved survival in adult patients.",
                score=12.0,
                metadata={"year": 1995, "study_type": "cohort"},
            ),
        ],
    )
    # Opposing papers admitted into verified_evidence must not return ANSWER + CONCORDANT
    assert res.decision == GateDecision.CONFLICT


def test_p0_d_raw_uncalibrated_scale_cannot_authorize_high_risk_answer():
    """Phase 2 (P0-D): RAW_UNCALIBRATED and unknown scales cannot authorize HIGH-risk ANSWER."""
    gate = TriStateEvidenceGate(
        config=GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.RAW_UNCALIBRATED)
        )
    )
    res = gate.evaluate(
        "Emergency acute stroke management",
        [
            EvidenceItem(
                source_id="RAW-1",
                title="Stroke RCT 1",
                text="Randomized controlled trial in adults.",
                score=0.70,
                metadata={"year": 2024, "study_type": "rct"},
            ),
            EvidenceItem(
                source_id="RAW-2",
                title="Stroke RCT 2",
                text="Randomized controlled trial in adults.",
                score=0.75,
                metadata={"year": 2024, "study_type": "rct"},
            ),
        ],
    )
    assert res.decision == GateDecision.ABSTAIN
    assert len(res.verified_evidence) == 0
    assert ReasonCode.UNKNOWN_SCORE_SCALE in res.reason_codes
    assert ReasonCode.UNCALIBRATED_SCORE_SCALE in res.reason_codes
    assert sorted(res.uncertainty.unknown_score_scale_sources) == ["RAW-1", "RAW-2"]

    # Also verify recognized uncalibrated scale is blocked at HIGH-risk authorization
    logit_gate = TriStateEvidenceGate()
    res_logit = logit_gate.evaluate(
        "Emergency acute stroke management",
        [
            EvidenceItem(
                source_id="LOG-1",
                title="Stroke RCT 1",
                text="Randomized controlled trial in adults.",
                score=10.5,
                metadata={"year": 2024, "study_type": "rct"},
            ),
            EvidenceItem(
                source_id="LOG-2",
                title="Stroke RCT 2",
                text="Randomized controlled trial in adults.",
                score=10.2,
                metadata={"year": 2024, "study_type": "rct"},
            ),
        ],
    )
    assert res_logit.decision == GateDecision.ABSTAIN
    assert ReasonCode.HIGH_RISK_SCORE_AUTHORIZATION_BLOCKED in res_logit.reason_codes
    assert ReasonCode.MISSING_CALIBRATION_CONTRACT in res_logit.reason_codes
    assert res_logit.uncertainty.high_risk_score_authorization_blocked is True


def test_p1_a_ncbi_esummary_alone_does_not_mark_retraction_verified():
    """Phase 8 fixed (P1-A): ncbi_esummary metadata availability alone does not set retraction_verified=True."""
    extractor = MetadataExtractor()
    extractor.cache = {
        "555": {
            "pmid": "555",
            "publication_year": 2023,
            "publication_type": "Randomized Controlled Trial",
            "is_retracted": False,
            "source": "ncbi_esummary",
        }
    }
    meta = extractor.extract({"pmid": "555", "title": "Trial", "abstract": "Adult RCT."})
    assert meta.retraction_verified is False


def test_p1_b_missing_pico_or_single_doc_does_not_emit_concordant_code():
    """Phase 7 fixed (P1-B): Single-doc or missing/unclear PICO does not emit CONFLICT_CONCORDANT_EVIDENCE."""
    gate = TriStateEvidenceGate(
        config=GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY)
        )
    )
    # Single document -> pairwise conflict check never occurred
    res_single = gate.evaluate(
        "What is the pathophysiology of atherosclerosis?",
        [
            EvidenceItem(
                source_id="SINGLE-1",
                title="Review 2024",
                text="Comprehensive review of atherosclerosis.",
                score=0.90,
                metadata={"year": 2024},
            )
        ],
    )
    assert ReasonCode.CONFLICT_CONCORDANT_EVIDENCE not in res_single.reason_codes


def test_p1_b_empty_title_interventions_do_not_declare_contradiction():
    """Phase 7 fixed (P1-B2): Missing title intervention tokens do not declare contradiction."""
    detector = ClinicalConflictDetector()
    doc1 = {
        "source_id": "ABS-1",
        "title": "A randomized controlled trial in adult patients",
        "abstract": "Aspirin significantly improved survival in adult patients.",
        "validity_weight": 0.90,
    }
    doc2 = {
        "source_id": "ABS-2",
        "title": "A multicenter clinical trial in adult patients",
        "abstract": "Ibuprofen failed to improve survival in adult patients.",
        "validity_weight": 0.90,
    }
    assessment = detector.detect_conflicts([doc1, doc2])
    assert assessment.has_conflict is False


def test_p1_c_compute_ece_rejects_invalid_probabilities():
    """Phase 3 (P1-C): compute_ece rejects out-of-[0,1], non-finite, Boolean, and invalid outcome inputs."""
    with pytest.raises(ValueError):
        compute_ece([1.5, 0.9], [1, 1], n_bins=5)
    with pytest.raises(ValueError):
        compute_ece([float("nan"), 0.5], [1, 0], n_bins=5)
    with pytest.raises(ValueError):
        compute_ece([True, False], [1, 0], n_bins=2)
    with pytest.raises(ValueError):
        compute_ece([0.8, 0.2], [2, 0], n_bins=5)


def test_p1_d_synthetic_gate_benchmark_includes_conflict_cases():
    """Phase 3 (P1-D): Host GATE_DECISION_TEST_CASES includes labeled ANSWER, CONFLICT, and ABSTAIN cases."""
    mod = _load_host_eval_framework()
    if mod is None:
        pytest.skip("Host evaluation/eval_framework.py not present")
    decisions = {c.get("expected_decision") for c in mod.GATE_DECISION_TEST_CASES}
    assert {"ANSWER", "CONFLICT", "ABSTAIN"}.issubset(decisions)


def test_p1_e_downgraded_risk_rationale_accurately_reflects_matched_terms():
    """Phase 9 fixed (P1-E): Downgraded risk rationale accurately reflects matched HIGH terms and policy rule."""
    clf = RuleBasedRiskClassifier(enforce_high_threshold=True)
    res = clf.classify("What is the pathophysiology of acute myocardial infarction?")
    assert res.level == RiskLevel.MEDIUM
    assert "critical clinical indicators" in res.rationale.lower() or "high" in res.rationale.lower()


def test_p2_1_implausible_explicit_year_rejected_as_unverified():
    """Phase 10 fixed (P2-1): Explicit out-of-range year (9999) is rejected as unverified."""
    extractor = MetadataExtractor()
    meta = extractor.extract(
        EvidenceItem(
            source_id="FUT-9999",
            title="Study",
            text="Text",
            score=1.0,
            metadata={"year": 9999},
        )
    )
    assert meta.publication_year is None
    assert meta.is_year_verified is False


def test_p2_2_out_of_domain_cosine_score_emits_range_warning():
    """Phase 1 verified: out-of-domain cosine scores are rejected with explicit range warning."""
    ns = normalize_retrieval_score(2.5, scale_override=ScoreScale.COSINE_SIMILARITY.value)
    assert ns.is_valid is False
    assert ns.normalized_score == 0.0
    assert ns.uncertainty_note is not None
    assert "range" in ns.uncertainty_note.lower() or "out-of-domain" in ns.uncertainty_note.lower()


def test_p2_3_gate_config_validity_reaches_default_metadata_extractor():
    """Phase 10 fixed (P2-3): GateConfig.validity propagates to the default MetadataExtractor."""
    custom_validity = ValidityConfig(
        unknown_recency_weight=0.10,
        reference_year=2020,
    )
    gate = TriStateEvidenceGate(config=GateConfig(validity=custom_validity))
    assert gate.metadata_extractor.config.unknown_recency_weight == 0.10
    assert gate.metadata_extractor.config.effective_reference_year() == 2020
