"""
Integration and unit tests for `BiomedicalRAGPipeline` end-to-end orchestration,
custom component injection, generator abstention enforcement, and edge cases.
"""

import json
import unittest

from medisphere_evidence import (
    BiomedicalRAGPipeline,
    CallableReranker,
    GateConfig,
    GateDecision,
    PipelineConfig,
    RiskLevel,
    ScoreScale,
    TriStateEvidenceGate,
    ValidityConfig,
)


CORPUS = [
    {
        "pmid": "7001",
        "title": "SGLT2 Inhibitor Empagliflozin in Adult Heart Failure Trial",
        "abstract": "Randomized controlled trial in adult patients showed empagliflozin significantly improved survival.",
        "publication_year": 2024,
        "study_type": "rct",
        "is_retracted": False,
        "retraction_verified": True,
        "human_subject_status": "HUMAN_PARTICIPANTS",
    },
    {
        "pmid": "7002",
        "title": "SGLT2 Inhibitors Heart Failure Meta-Analysis",
        "abstract": "Systematic review and meta-analysis in adults confirmed reduced cardiovascular mortality with SGLT2 inhibitors.",
        "publication_year": 2023,
        "study_type": "meta_analysis",
        "is_retracted": False,
        "retraction_verified": True,
        "human_subject_status": "HUMAN_PARTICIPANTS",
    },
    {
        "pmid": "7003",
        "title": "Drug Zeta Benefit Trial in Adult Sepsis",
        "abstract": "Randomized controlled trial in adults showed Drug Zeta significantly reduced mortality (p<0.01).",
        "publication_year": 2024,
        "study_type": "rct",
        "is_retracted": False,
        "retraction_verified": True,
        "human_subject_status": "HUMAN_PARTICIPANTS",
    },
    {
        "pmid": "7004",
        "title": "Drug Zeta Harm Trial in Adult Sepsis",
        "abstract": "Randomized controlled trial in adults showed Drug Zeta failed to reduce mortality and increased mortality.",
        "publication_year": 2024,
        "study_type": "rct",
        "is_retracted": False,
        "retraction_verified": True,
        "human_subject_status": "HUMAN_PARTICIPANTS",
    },
]


class _RecordingGenerator:
    def __init__(self, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def generate(self, query, evidence, gate_result) -> str:
        self.calls += 1
        if self.fail:
            raise RuntimeError("Mock LLM offline")
        pmids = ", ".join(str(d.get("pmid")) for d in evidence)
        return f"Summary ({gate_result.decision.value}) supported by PMIDs: {pmids}"


class TestBiomedicalRAGPipeline(unittest.TestCase):
    def test_end_to_end_hybrid_pipeline_answer_and_generator_call(self) -> None:
        gen = _RecordingGenerator()
        pipeline = BiomedicalRAGPipeline.from_corpus(
            CORPUS,
            use_bm25=True,
            use_dense=True,
            generator=gen,
            config=PipelineConfig(candidate_k=4, top_k=2),
            gate_config=GateConfig(validity=ValidityConfig(reference_year=2026)),
        )
        res = pipeline.run("What are the clinical benefits of SGLT2 inhibitors in heart failure?")
        self.assertEqual(res.decision, GateDecision.ANSWER)
        self.assertEqual(res.risk_level, RiskLevel.MEDIUM)
        self.assertEqual(res.generation_status, "completed")
        self.assertEqual(gen.calls, 1)
        self.assertTrue(res.citations)
        self.assertEqual([s["stage"] for s in res.pipeline_trace], ["retrieval", "reranking", "evidence_verification", "generation"])
        json.dumps(res.to_dict(), allow_nan=False)

    def test_abstain_never_calls_generator_on_empty_query_or_irrelevant_topic(self) -> None:
        gen = _RecordingGenerator()
        pipeline = BiomedicalRAGPipeline.from_corpus(
            CORPUS,
            use_bm25=True,
            use_dense=False,
            generator=gen,
            gate_config=GateConfig(validity=ValidityConfig(reference_year=2026)),
        )
        res_empty = pipeline.run("   ")
        self.assertEqual(res_empty.decision, GateDecision.ABSTAIN)
        self.assertEqual(res_empty.generation_status, "skipped_abstain")
        self.assertIsNone(res_empty.generated_answer)
        self.assertEqual(gen.calls, 0)

        res_irrel = pipeline.run("Emergency management of fictional unretrieved protocol XYZ-999")
        self.assertEqual(res_irrel.decision, GateDecision.ABSTAIN)
        self.assertEqual(gen.calls, 0)

    def test_end_to_end_conflict_detection_and_generator_isolation(self) -> None:
        failing_gen = _RecordingGenerator(fail=True)
        reranker = CallableReranker(
            lambda q, t: 8.8 if "drug zeta" in t.lower() else 1.0,
            score_scale=ScoreScale.CROSS_ENCODER_LOGIT.value,
        )
        pipeline = BiomedicalRAGPipeline.from_corpus(
            CORPUS,
            use_bm25=True,
            use_dense=True,
            reranker=reranker,
            generator=failing_gen,
            gate=TriStateEvidenceGate(
                config=GateConfig(
                    validity=ValidityConfig(reference_year=2026),
                    allow_uncalibrated_high_risk=True,
                )
            ),
        )
        res = pipeline.query("Does Drug Zeta reduce mortality in adult sepsis?")
        self.assertEqual(res.decision, GateDecision.CONFLICT)
        self.assertEqual(failing_gen.calls, 1)
        self.assertTrue(res.generation_status.startswith("failed:RuntimeError"))
        json.dumps(res.to_dict(), allow_nan=False)

    def test_custom_retriever_protocol_and_validation_errors(self) -> None:
        class CustomDictRetriever:
            def retrieve(self, query: str, top_k: int = 10):
                return [
                    {
                        "source_id": "CUST-1",
                        "title": "Insulin Signaling Narrative Review",
                        "text": "Comprehensive review in human adults.",
                        "score": 0.90,
                        "score_scale": "cosine_similarity",
                        "year": 2024,
                    }
                ]

        pipe = BiomedicalRAGPipeline(
            retriever=CustomDictRetriever(),
            gate=TriStateEvidenceGate(
                config=GateConfig(validity=ValidityConfig(reference_year=2026))
            ),
        )
        res = pipe.run("Pathophysiology of insulin signaling")
        self.assertEqual(res.decision, GateDecision.ANSWER)

        with self.assertRaises(TypeError):
            pipe.run(123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            pipe.run("valid query", top_k=0)
        with self.assertRaises(ValueError):
            BiomedicalRAGPipeline.from_corpus(CORPUS, use_bm25=False, use_dense=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
