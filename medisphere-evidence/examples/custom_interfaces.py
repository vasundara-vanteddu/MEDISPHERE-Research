"""Example: injecting custom RiskClassifier and ScoreNormalizer implementations."""

from medisphere_evidence import (
    EvidenceItem,
    NormalizedScore,
    RiskAssessment,
    RiskLevel,
    TriStateEvidenceGate,
)


class CustomDomainRiskClassifier:
    def classify(self, query: str) -> RiskAssessment:
        if "protocol" in query.lower():
            return RiskAssessment(level=RiskLevel.HIGH, score=3.0, rationale="Custom domain rule")
        return RiskAssessment(level=RiskLevel.LOW, score=0.0, rationale="Informational domain query")


class MinMaxNormalizer:
    def normalize(self, raw_score: float, item=None) -> NormalizedScore:
        norm = max(0.0, min(1.0, raw_score / 100.0))
        return NormalizedScore(
            raw_score=raw_score,
            normalized_score=norm,
            scale="bm25_0_to_100",
            is_calibrated_probability=False,
            method="linear_0_100",
            uncertainty_note="Example custom linear scaler; not calibrated probability.",
        )


def main():
    gate = TriStateEvidenceGate(
        risk_classifier=CustomDomainRiskClassifier(),
        score_normalizer=MinMaxNormalizer(),
    )
    res = gate.evaluate(
        "Mechanism of action review",
        [EvidenceItem(source_id="SRC-9", title="Review", text="Comprehensive review.", score=82.0, metadata={"year": 2024})],
    )
    print("Decision:", res.decision.value)
    print("Reason codes:", [c.value for c in res.reason_codes])


if __name__ == "__main__":
    main()
