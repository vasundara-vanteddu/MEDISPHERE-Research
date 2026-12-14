"""Example: Evidence verification demonstrating ANSWER, CONFLICT, and ABSTAIN routing."""

from medisphere_evidence import (
    EvidenceItem,
    GateConfig,
    ScoreNormalizationConfig,
    ScoreScale,
    TriStateEvidenceGate,
)


def main():
    gate = TriStateEvidenceGate(
        config=GateConfig(
            score_normalization=ScoreNormalizationConfig(scale=ScoreScale.BM25)
        )
    )

    # 1. CONFLICT: Comparable adult trials with opposing mortality findings
    conflict_res = gate.evaluate(
        "Does Drug Beta reduce mortality in chronic heart failure?",
        [
            EvidenceItem(
                source_id="ST-1",
                title="Drug Beta Significantly Reduced Mortality in Adult Heart Failure",
                text="Randomized controlled trial in adults significantly reduced mortality (p<0.01).",
                score=18.5,
                metadata={"year": 2024, "study_type": "rct", "intervention": "drug beta", "outcome": "mortality"},
            ),
            EvidenceItem(
                source_id="ST-2",
                title="Drug Beta Failed to Reduce Mortality in Adult Heart Failure",
                text="Randomized controlled trial in adults failed to reduce mortality.",
                score=17.9,
                metadata={"year": 2024, "study_type": "rct", "intervention": "drug beta", "outcome": "mortality"},
            ),
        ],
    )
    print("Conflict decision:", conflict_res.decision.value, "| reason:", conflict_res.reason)

    # 2. ABSTAIN: HIGH-risk query with uncalibrated scores fails closed safely
    abstain_res = gate.evaluate(
        "Emergency protocol for acute myocardial infarction",
        [
            EvidenceItem(
                source_id="ST-3",
                title="AMI Trial",
                text="Randomized controlled trial in adults improved survival.",
                score=22.0,
                metadata={"year": 2024, "study_type": "rct"},
            ),
            EvidenceItem(
                source_id="ST-4",
                title="AMI Meta-Analysis",
                text="Systematic review and meta-analysis in adults.",
                score=21.0,
                metadata={"year": 2023, "study_type": "meta_analysis"},
            ),
        ],
    )
    print("HIGH-risk uncalibrated decision:", abstain_res.decision.value)
    print("Abstain reason codes:", [rc.value for rc in abstain_res.reason_codes])


if __name__ == "__main__":
    main()
