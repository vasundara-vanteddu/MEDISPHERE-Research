"""
Tests for Claim Intelligence orchestration and pipeline fault tolerance.

Uses mocked claim extraction so tests run deterministically without a live
llama.cpp server. Passing software tests verify system behavior, not clinical
or scientific accuracy.
"""

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evidence.claim_intelligence import analyze_claim_evidence
from evidence.tri_state_gate import GateDecision
from pipeline import MediRAGPipeline


def _make_bare_pipeline():
    """Instantiate MediRAGPipeline with placeholder retrieval objects for helper testing."""
    return MediRAGPipeline(
        bm25=None,
        query_tokenizer=None,
        query_model=None,
        faiss_index=None,
        reranker_tokenizer=None,
        reranker_model=None,
        corpus=[],
        device="cpu",
    )


class TestClaimIntelligence(unittest.TestCase):
    def test_analyze_claim_evidence_cross_paper_comparisons_and_skipped(self):
        docs = [
            {
                "pmid": "1001",
                "title": "Drug A in adult hypertension",
                "abstract": "Drug A lowered systolic blood pressure vs placebo.",
            },
            {
                "pmid": "1002",
                "title": "Drug A follow-up in adult hypertension",
                "abstract": "Drug A increased adverse events vs placebo.",
            },
            {
                "pmid": "1003",
                "title": "Missing abstract",
                "abstract": "",
            },
        ]

        mock_responses = {
            "1001": {
                "status": "success",
                "pmid": "1001",
                "claims": [
                    {
                        "intervention": "Drug A",
                        "comparator": "placebo",
                        "population": "adults with hypertension",
                        "outcome": "systolic blood pressure",
                        "effect_direction": "BENEFICIAL",
                    }
                ],
                "error": None,
            },
            "1002": {
                "status": "success",
                "pmid": "1002",
                "claims": [
                    {
                        "intervention": "Drug A",
                        "comparator": "placebo",
                        "population": "adults with hypertension",
                        "outcome": "systolic blood pressure",
                        "effect_direction": "HARMFUL",
                    }
                ],
                "error": None,
            },
        }

        with patch(
            "evidence.claim_intelligence.extract_claims",
            side_effect=lambda title, abstract, pmid, **kwargs: mock_responses[str(pmid)],
        ):
            result = analyze_claim_evidence(docs, max_documents=3)

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["documents_analyzed"], 3)
        self.assertEqual(result["claims_extracted"], 2)
        self.assertEqual(len(result["comparisons"]), 1)
        self.assertEqual(
            result["comparisons"][0]["comparison"]["decision"],
            "POTENTIAL_CONTRADICTION",
        )
        self.assertEqual(result["extraction_status"][2]["status"], "skipped")

    def test_pipeline_skips_claim_analysis_on_abstain(self):
        pipe = _make_bare_pipeline()
        with patch("pipeline.analyze_claim_evidence") as mock_analyze:
            res = pipe._run_claim_analysis(
                GateDecision.ABSTAIN,
                [{"pmid": "1001", "title": "T", "abstract": "A"}],
            )
        mock_analyze.assert_not_called()
        self.assertEqual(res["status"], "skipped")
        self.assertIn("abstained", res["reason"].lower())

    def test_pipeline_marks_failed_when_all_extractions_fail(self):
        pipe = _make_bare_pipeline()
        all_failed = {
            "status": "success",
            "documents_analyzed": 2,
            "claims_extracted": 0,
            "claims": [],
            "comparisons": [],
            "extraction_status": [
                {"pmid": "1", "status": "failed", "error": "Local Qwen server is unavailable."},
                {"pmid": "2", "status": "failed", "error": "Local Qwen server is unavailable."},
            ],
        }
        with patch("pipeline.analyze_claim_evidence", return_value=all_failed):
            res = pipe._run_claim_analysis(
                GateDecision.ANSWER,
                [{"pmid": "1", "title": "T1", "abstract": "A1"}],
            )
        self.assertEqual(res["status"], "failed")
        self.assertIn("unavailable", res["reason"].lower())

    def test_pipeline_marks_partial_on_mixed_extraction_status(self):
        pipe = _make_bare_pipeline()
        partial = {
            "status": "success",
            "documents_analyzed": 2,
            "claims_extracted": 1,
            "claims": [{"intervention": "Drug A", "source_pmid": "1", "source_title": "T1"}],
            "comparisons": [],
            "extraction_status": [
                {"pmid": "1", "status": "success", "error": None},
                {"pmid": "2", "status": "failed", "error": "Qwen claim extraction timed out."},
            ],
        }
        with patch("pipeline.analyze_claim_evidence", return_value=partial):
            res = pipe._run_claim_analysis(
                GateDecision.ANSWER,
                [{"pmid": "1", "title": "T1", "abstract": "A1"}],
            )
        self.assertEqual(res["status"], "partial")
        self.assertEqual(res["claims_extracted"], 1)

    def test_pipeline_catches_unexpected_exception(self):
        pipe = _make_bare_pipeline()
        with patch("pipeline.analyze_claim_evidence", side_effect=RuntimeError("boom")):
            res = pipe._run_claim_analysis(
                GateDecision.ANSWER,
                [{"pmid": "1", "title": "T1", "abstract": "A1"}],
            )
        self.assertEqual(res["status"], "failed")
        self.assertIn("boom", res["reason"])

    def test_query_with_tristate_abstain_returns_skipped_claim_analysis(self):
        pipe = _make_bare_pipeline()
        low_score_docs = [
            {
                "pmid": "555",
                "score": 1.2,
                "title": "Low relevance paper",
                "abstract": "Insufficient relevance for high-risk contrast AKI question.",
            }
        ]
        with patch.object(pipe, "_retrieve", return_value=low_score_docs), patch(
            "pipeline.analyze_claim_evidence"
        ) as mock_analyze:
            result = pipe.query_with_tristate(
                "In adults with chronic kidney disease, does intravenous iodinated contrast increase the risk of acute kidney injury compared with non-contrast imaging?"
            )

        mock_analyze.assert_not_called()
        self.assertEqual(result["gate_state"], "ABSTAIN")
        self.assertTrue(result["insufficient_evidence"])
        self.assertIn("claim_analysis", result)
        self.assertEqual(result["claim_analysis"]["status"], "skipped")
        self.assertIn("abstained", result["claim_analysis"]["reason"].lower())
        self.assertEqual(result["claim_analysis"]["claims"], [])

    def test_deduplicates_duplicate_claims_and_redundant_comparisons(self):
        docs = [
            {"pmid": "1001", "title": "Study 1", "abstract": "Abstract 1"},
            {"pmid": "1002", "title": "Study 2", "abstract": "Abstract 2"},
        ]
        dup_claim = {
            "intervention": "Drug A",
            "comparator": "placebo",
            "population": "adults with stroke",
            "outcome": "90-day mortality",
            "effect_direction": "BENEFICIAL",
        }
        mock_responses = {
            "1001": {"status": "success", "pmid": "1001", "claims": [dup_claim, dict(dup_claim)], "error": None},
            "1002": {"status": "success", "pmid": "1002", "claims": [dict(dup_claim)], "error": None},
        }
        captured_max_tokens = []

        def fake_extract(title, abstract, pmid, **kwargs):
            captured_max_tokens.append(kwargs.get("max_tokens"))
            return mock_responses[str(pmid)]

        with patch("evidence.claim_intelligence.extract_claims", side_effect=fake_extract):
            res = analyze_claim_evidence(docs, max_documents=3)

        self.assertEqual(res["claims_extracted"], 2)
        self.assertEqual(len(res["comparisons"]), 1)
        self.assertTrue(all(t >= 800 for t in captured_max_tokens))

    def test_pipeline_marks_failed_when_one_failed_and_one_skipped_zero_succeeded(self):
        pipe = _make_bare_pipeline()
        mixed_no_success = {
            "status": "success",
            "documents_analyzed": 2,
            "claims_extracted": 0,
            "claims": [],
            "comparisons": [],
            "extraction_status": [
                {"pmid": "1", "status": "failed", "error": "Qwen claim extraction timed out."},
                {"pmid": "2", "status": "skipped", "reason": "Missing title or abstract."},
            ],
        }
        with patch("pipeline.analyze_claim_evidence", return_value=mixed_no_success):
            res = pipe._run_claim_analysis(
                GateDecision.ANSWER,
                [{"pmid": "1", "title": "T1", "abstract": "A1"}],
            )
        self.assertEqual(res["status"], "failed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
