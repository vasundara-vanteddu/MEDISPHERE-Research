"""
Stage 3 Backend Integration Tests:
  - Unified retrieval adapter & legacy wrapper delegation
  - QueryResponse Stage 3 telemetry (reason_codes, eligibility, trace, breakdown, provenance)
  - POST /ingest (including chunking, deduplication, and validation)
  - GET /evidence (method filtering, retraction filtering, applicability filtering)
  - GET /evaluation & POST /evaluation/run (honest missing-report handling + in-memory execution)
"""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestUnifiedWrappersAndAdapter(unittest.TestCase):
    def test_legacy_wrappers_delegate_to_toolkit(self):
        from citations.citation_builder import build_citations
        from medisphere_evidence.retrieval.rrf import reciprocal_rank_fusion as tk_rrf
        from reranking.reranker import CrossEncoderReranker
        from retrieval.hybrid_rrf import reciprocal_rank_fusion
        from retrieval.interface import hybrid_retrieve
        from medisphere_evidence.retrieval.hybrid import hybrid_retrieve as tk_hybrid_retrieve

        self.assertIs(reciprocal_rank_fusion, tk_rrf)
        self.assertIs(hybrid_retrieve, tk_hybrid_retrieve)
        from medisphere_evidence.reranking import CrossEncoderReranker as tk_ce

        self.assertIs(CrossEncoderReranker, tk_ce)
        cits = build_citations([{"pmid": "10", "title": "T", "abstract": "A", "score": 0.9}])
        self.assertEqual(cits, [{"pmid": "10", "title": "T", "abstract": "A", "score": 0.9, "rank": 1}])

    def test_static_index_alignment_and_auxiliary_ingest(self):
        from backend.retrieval_adapter import UnifiedRetrievalAdapter

        class FakePickleBM25:
            def get_scores(self, tokens):
                # 3 docs matching corpus indices 0, 1, 2
                return [1.0, 9.0, 2.0]

        corpus = [
            {"pmid": "P0", "title": "Alpha", "abstract": "Alpha study."},
            {"pmid": "P0", "title": "Duplicate Beta", "abstract": "Target beta clinical study."},
            {"pmid": "P2", "title": "Gamma", "abstract": "Gamma study."},
        ]
        adapter = UnifiedRetrievalAdapter(corpus, mode="full", bm25_pickle=FakePickleBM25())
        # Base length preserved (3) despite duplicate pmid so static index 1 maps cleanly
        self.assertEqual(len(adapter.documents), 3)

        hits = adapter.sparse_retriever.retrieve("beta", top_k=2)
        self.assertEqual(hits[0].metadata["corpus_index"], 1)

        res = adapter.ingest_documents(
            [{"pmid": "ING-99", "title": "Novel SGLT2 Ingested Study", "abstract": "Clinical benefit in adults."}]
        )
        self.assertEqual(res["accepted_count"], 1)
        self.assertEqual(res["total_indexed"], 4)
        self.assertTrue(res["warnings"])

    def test_medi_rag_pipeline_telemetry_and_legacy_compat(self):
        from pipeline import MediRAGPipeline

        p = MediRAGPipeline(
            bm25=None,
            query_tokenizer=None,
            query_model=None,
            faiss_index=None,
            reranker_tokenizer=None,
            reranker_model=None,
            corpus=[
                {
                    "pmid": "M1",
                    "title": "Adult Heart Failure Trial",
                    "abstract": "Randomized controlled trial in adults showed improved survival.",
                    "year": 2024,
                    "study_type": "rct",
                    "human_subject_status": "HUMAN_PARTICIPANTS",
                },
                {
                    "pmid": "M2",
                    "title": "Adult Heart Failure Meta-Analysis",
                    "abstract": "Meta-analysis in adults confirmed improved survival outcomes.",
                    "year": 2024,
                    "study_type": "meta_analysis",
                    "human_subject_status": "HUMAN_PARTICIPANTS",
                },
            ],
            device="cpu",
        )
        tri = p.query_with_tristate("Adult heart failure survival")
        for key in (
            "reason_codes",
            "eligibility_counts",
            "eligibility_records",
            "uncertainty",
            "decision_trace",
            "retrieval_breakdown",
            "score_scale",
            "applicability",
            "provenance",
        ):
            self.assertIn(key, tri)
        json.dumps(tri, allow_nan=False)

        leg = p.query("Adult heart failure survival")
        self.assertEqual(set(leg.keys()), {"answer", "citations", "insufficient_evidence"})


class TestBackendStage3Endpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._tmp_db = Path(cls._tmpdir.name) / "stage3_patients.db"
        cls._prev_env = {
            "MEDISPHERE_MODE": os.environ.get("MEDISPHERE_MODE"),
            "MEDISPHERE_PATIENTS_DB": os.environ.get("MEDISPHERE_PATIENTS_DB"),
        }
        os.environ["MEDISPHERE_MODE"] = "demo"
        os.environ["MEDISPHERE_PATIENTS_DB"] = str(cls._tmp_db)

    @classmethod
    def tearDownClass(cls):
        for k, v in cls._prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        cls._tmpdir.cleanup()

    def _make_demo_client(self):
        from fastapi.testclient import TestClient
        from backend.app import create_runtime_app

        return TestClient(create_runtime_app("demo"))

    def test_query_returns_full_telemetry_and_high_risk_calibration_explanation(self):
        client = self._make_demo_client()

        resp = client.post("/query", json={"question": "SGLT2 inhibitors empagliflozin adult heart failure"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["gate_state"], "ANSWER")
        self.assertEqual(data["score_scale"], "normalized")
        self.assertIn("SUFFICIENT_VERIFIED_EVIDENCE", data["reason_codes"])
        self.assertGreaterEqual(data["eligibility_counts"]["quorum"], 2)
        self.assertGreaterEqual(len(data["retrieval_breakdown"]), 2)
        first_rb = data["retrieval_breakdown"][0]
        self.assertIn("bm25_score", first_rb)
        self.assertIn("dense_score", first_rb)
        self.assertIn("rrf_score", first_rb)
        self.assertIn("rerank_score", first_rb)
        self.assertIn("sources", data["applicability"])
        self.assertIn("sources", data["provenance"])
        json.dumps(data, allow_nan=False)

        # HIGH risk query remains cautious / abstains and explains uncalibrated scores clearly
        high_resp = client.post(
            "/query",
            json={"question": "Emergency SGLT2 empagliflozin mortality dosing protocol in adults"},
        )
        self.assertEqual(high_resp.status_code, 200)
        high_data = high_resp.json()
        self.assertEqual(high_data["risk_level"], "HIGH")
        self.assertEqual(high_data["gate_state"], "ABSTAIN")
        self.assertTrue(high_data["insufficient_evidence"])
        self.assertIn("HIGH_RISK_QUERY", high_data["reason_codes"])

    def test_ingest_and_live_evidence_endpoints(self):
        client = self._make_demo_client()

        # Browse existing evidence + retracted filter + applicability filter
        ev_all = client.get("/evidence").json()
        self.assertEqual(ev_all["mode"], "demo")
        initial_count = ev_all["total_indexed"]
        self.assertGreaterEqual(initial_count, 9)
        self.assertTrue(any(r["is_retracted"] for r in ev_all["records"]))
        self.assertTrue(all(r["is_synthetic"] for r in ev_all["records"]))

        ev_no_ret = client.get("/evidence", params={"include_retracted": "false"}).json()
        self.assertTrue(all(not r["is_retracted"] for r in ev_no_ret["records"]))

        # Search across BM25 / Dense / Hybrid / Reranked
        for m in ("bm25", "dense", "hybrid", "reranked"):
            r = client.get("/evidence", params={"q": "empagliflozin heart failure", "method": m, "limit": 3})
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(body["method"], m)
            self.assertGreaterEqual(body["returned_count"], 1)

        bad_method = client.get("/evidence", params={"method": "invalid_method"})
        self.assertEqual(bad_method.status_code, 400)

        # POST /ingest empty -> 400
        self.assertEqual(client.post("/ingest", json={"documents": []}).status_code, 400)

        # POST /ingest valid chunked document
        long_text = " ".join(["Dapagliflozin adult heart failure trial reduced hospitalization"] * 12)
        ing = client.post(
            "/ingest",
            json={
                "documents": [
                    {
                        "pmid": "ING-1001",
                        "title": "Dapagliflozin Adult Heart Failure Ingested Trial",
                        "abstract": long_text,
                        "publication_year": 2025,
                        "study_type": "rct",
                        "human_subject_status": "HUMAN_PARTICIPANTS",
                    }
                ],
                "chunk": True,
                "max_words": 40,
                "overlap_words": 10,
            },
        )
        self.assertEqual(ing.status_code, 200)
        ing_data = ing.json()
        self.assertGreaterEqual(ing_data["accepted_count"], 2)
        self.assertGreaterEqual(ing_data["chunks_created"], 1)
        self.assertGreater(ing_data["total_indexed"], initial_count)

        # Newly ingested content is immediately searchable via /evidence
        ev_new = client.get("/evidence", params={"q": "Dapagliflozin", "method": "bm25"}).json()
        self.assertTrue(any("ING-1001" in r["doc_id"] for r in ev_new["records"]))

    def test_evaluation_endpoints_honest_and_deterministic(self):
        client = self._make_demo_client()

        ev = client.get("/evaluation")
        self.assertEqual(ev.status_code, 200)
        ev_data = ev.json()
        self.assertIn("synthetic_benchmarks", ev_data)
        self.assertIn("human_relevance_assessments", ev_data)
        self.assertIn("real_corpus_experiments", ev_data)
        self.assertIn("phase11_synthetic_benchmark", ev_data["synthetic_benchmarks"])
        self.assertIn("batch5_pooled_retrieval", ev_data["human_relevance_assessments"])
        json.dumps(ev_data, allow_nan=False)

        # Verify missing reports are reported honestly rather than invented
        with patch("backend.evaluation_service._load_json_if_exists", return_value=None):
            miss = client.get("/evaluation").json()
            self.assertEqual(miss["available_reports"], [])
            self.assertEqual(len(miss["missing_reports"]), 4)
            self.assertEqual(miss["synthetic_benchmarks"], {})

        # POST /evaluation/run (both supported in-memory kinds + invalid kind)
        r_bench = client.post("/evaluation/run", json={"kind": "synthetic_benchmark", "include_ablations": False})
        self.assertEqual(r_bench.status_code, 200)
        b_data = r_bench.json()
        self.assertTrue(b_data["is_synthetic"])
        self.assertEqual(b_data["aggregate_metrics"]["decision_metrics"]["accuracy"], 1.0)

        r_ret = client.post("/evaluation/run", json={"kind": "synthetic_retrieval"})
        self.assertEqual(r_ret.status_code, 200)
        ret_data = r_ret.json()
        self.assertIn("bm25", ret_data["methods"])
        self.assertIn("hybrid_rrf", ret_data["methods"])

        self.assertEqual(
            client.post("/evaluation/run", json={"kind": "unknown_eval"}).status_code,
            400,
        )

    def test_mock_pipeline_handles_missing_stage3_methods_cleanly(self):
        from fastapi.testclient import TestClient
        from backend.main import create_app
        from tests.test_api import MockPipelineForAPI

        mock_client = TestClient(create_app(MockPipelineForAPI()))
        self.assertEqual(mock_client.get("/evidence").status_code, 501)
        self.assertEqual(
            mock_client.post("/ingest", json={"documents": [{"id": "1", "text": "x"}]}).status_code,
            501,
        )
        self.assertEqual(mock_client.get("/gate-info").status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
