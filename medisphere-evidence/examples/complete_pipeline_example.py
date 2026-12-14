"""Example: Complete end-to-end BiomedicalRAGPipeline (ingestion -> hybrid RRF -> rerank -> gate -> citations)."""

from medisphere_evidence import (
    BiomedicalRAGPipeline,
    LexicalOverlapReranker,
    PipelineConfig,
)


class SimpleCitationSummarizer:
    """Minimal AnswerGenerator implementation showing deterministic grounded formatting."""

    def generate(self, query, evidence, gate_result) -> str:
        ids = ", ".join(str(d.get("source_id") or d.get("pmid")) for d in evidence)
        return f"[{gate_result.decision.value}] Synthesized response grounded in sources: {ids}"


def main():
    raw_corpus = [
        {
            "pmid": "8001",
            "title": "SGLT2 Inhibitors in Adult Heart Failure",
            "abstract": "Randomized controlled trial in adult patients showed significantly improved survival with empagliflozin.",
            "publication_year": 2024,
            "study_type": "rct",
            "human_subject_status": "HUMAN_PARTICIPANTS",
        },
        {
            "pmid": "8002",
            "title": "Empagliflozin and Dapagliflozin Heart Failure Meta-Analysis",
            "abstract": "Systematic review and meta-analysis in adults confirmed reduced mortality across trials.",
            "publication_year": 2023,
            "study_type": "meta_analysis",
            "human_subject_status": "HUMAN_PARTICIPANTS",
        },
        {
            "pmid": "8003",
            "title": "RETRACTED: Unverified Miracle Supplement Study",
            "abstract": "This article has been retracted by the editor due to data concerns.",
            "publication_year": 2024,
            "study_type": "rct",
        },
    ]

    pipeline = BiomedicalRAGPipeline.from_corpus(
        raw_corpus,
        use_bm25=True,
        use_dense=True,
        reranker=LexicalOverlapReranker(),
        generator=SimpleCitationSummarizer(),
        config=PipelineConfig(candidate_k=3, top_k=2),
    )

    ans = pipeline.run("What are the clinical benefits of SGLT2 inhibitors in heart failure?")
    print("Decision:", ans.decision.value, "| Risk:", ans.risk_level.value)
    print("Generated answer:", ans.generated_answer)
    print("Citations:", [c["pmid"] for c in ans.citations])

    abs_res = pipeline.run("Fictional protocol unsupported query XYZ")
    print("Unsupported query decision:", abs_res.decision.value, "| Gen status:", abs_res.generation_status)


if __name__ == "__main__":
    main()
