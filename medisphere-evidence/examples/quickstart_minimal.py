"""Minimal quickstart example using external RAG cosine-similarity outputs (no LLM)."""

from medisphere_evidence import (
    CalibrationProvenance,
    EvidenceItem,
    GateConfig,
    ScoreContract,
    ScoreNormalizationConfig,
    ScoreScale,
    TriStateEvidenceGate,
)


def main():
    evidence = [
        EvidenceItem(
            source_id="DOC-001",
            title="SGLT2 Randomized Trial",
            text="In adult patients, empagliflozin significantly improved outcomes.",
            score=0.86,
            metadata={"year": 2024, "study_type": "randomized_controlled_trial"},
        ),
        EvidenceItem(
            source_id="DOC-002",
            title="SGLT2 Meta-Analysis",
            text="Systematic review and meta-analysis showed benefit in adults.",
            score=0.84,
            metadata={"year": 2023, "study_type": "meta_analysis"},
        ),
    ]

    # Uncalibrated cosine similarity is permitted for MEDIUM-risk evaluation
    # (with UNCALIBRATED_SCORE_SCALE uncertainty flagged explicitly), whereas
    # HIGH-risk queries abstain unless backed by a validated calibrated ScoreContract.
    uncalibrated_gate = TriStateEvidenceGate(
        config=GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY)
        )
    )

    med_res = uncalibrated_gate.evaluate(
        query="What are the cardiovascular benefits of SGLT2 inhibitors in heart failure?",
        evidence=evidence,
    )
    print("MEDIUM-risk uncalibrated decision:", med_res.decision.value)
    print("MEDIUM-risk reason codes:", [rc.value for rc in med_res.reason_codes])

    high_uncal_res = uncalibrated_gate.evaluate(
        query="What are the mortality benefits of SGLT2 inhibitors in heart failure?",
        evidence=evidence,
    )
    print("HIGH-risk uncalibrated decision (fail-closed):", high_uncal_res.decision.value)

    # Supplying a structurally validated calibrated ScoreContract enables HIGH-risk evaluation
    calibrated_gate = TriStateEvidenceGate(
        config=GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.COSINE_SIMILARITY),
            score_contract=ScoreContract(
                contract_id="example-cosine-isotonic-v1",
                scale_name=ScoreScale.COSINE_SIMILARITY.value,
                normalization_method="isotonic_regression",
                domain_min=-1.0,
                domain_max=1.0,
                is_bounded=True,
                is_calibrated=True,
                calibration_provenance=CalibrationProvenance(
                    method="isotonic_regression",
                    calibration_dataset="example-heldout-biomedical-split",
                ),
            ),
        )
    )
    high_cal_res = calibrated_gate.evaluate(
        query="What are the mortality benefits of SGLT2 inhibitors in heart failure?",
        evidence=evidence,
    )
    print("HIGH-risk calibrated-contract decision:", high_cal_res.decision.value)
    print("Contract ID:", high_cal_res.uncertainty.calibrated_contract_id)


if __name__ == "__main__":
    main()
