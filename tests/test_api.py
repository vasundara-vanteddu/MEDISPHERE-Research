"""
API endpoint tests for MEDISPHERE FastAPI backend.

Tests FastAPI routing, request validation, response schema, and error handling.
Uses a MockPipeline — does NOT load actual ML models or corpus.

These are unit tests of the API layer, NOT clinical evaluations.
"""

import os
import sys
import json
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class MockPipelineForAPI:
    """Minimal mock pipeline for API testing."""

    def __init__(self, response_override=None, raise_on_query=False):
        self._response_override = response_override
        self._raise_on_query = raise_on_query

    def query_with_tristate(self, question):
        if self._raise_on_query:
            raise RuntimeError("Simulated pipeline failure")

        if self._response_override is not None:
            return self._response_override

        return {
            "answer": "Mock grounded answer.",
            "citations": [
                {"pmid": "12345", "title": "Mock Study", "abstract": "Mock abstract.",
                 "score": 7.5, "rank": 1}
            ],
            "insufficient_evidence": False,
            "gate_state": "ANSWER",
            "risk_level": "MEDIUM",
            "evidence_sufficiency": "2 papers met threshold for MEDIUM risk query.",
            "conflict_status": False,
            "supporting_evidence": [
                {"pmid": "12345", "title": "Mock Study", "abstract": "Mock abstract.",
                 "score": 7.5, "rank": 1}
            ],
            "conflicting_evidence": [],
            "abstention_reason": None,
            "legacy_gate_accepted": True,
            "quarantined_count": 0,
        }

    def query(self, question):
        full = self.query_with_tristate(question)
        return {
            "answer": full["answer"],
            "citations": full["citations"],
            "insufficient_evidence": full["insufficient_evidence"],
        }


def make_abstain_response():
    return {
        "answer": "Insufficient reliable evidence.",
        "citations": [],
        "insufficient_evidence": True,
        "gate_state": "ABSTAIN",
        "risk_level": "HIGH",
        "evidence_sufficiency": "Insufficient quorum: 0/2 qualifying papers.",
        "conflict_status": False,
        "supporting_evidence": [],
        "conflicting_evidence": [],
        "abstention_reason": "Insufficient evidence quorum: 0/2 qualifying papers for HIGH risk query.",
        "legacy_gate_accepted": False,
        "quarantined_count": 1,
    }


def make_conflict_response():
    return {
        "answer": "Conflicting evidence was found. Study A showed benefit; Study B showed no benefit.",
        "citations": [
            {"pmid": "111", "title": "Study A: Beneficial", "abstract": "...", "score": 8.0, "rank": 1},
            {"pmid": "222", "title": "Study B: No benefit", "abstract": "...", "score": 7.5, "rank": 2},
        ],
        "insufficient_evidence": False,
        "gate_state": "CONFLICT",
        "risk_level": "HIGH",
        "evidence_sufficiency": "Conflict detected between PMID 111 and PMID 222.",
        "conflict_status": True,
        "supporting_evidence": [
            {"pmid": "111", "title": "Study A: Beneficial", "abstract": "...", "score": 8.0, "rank": 1},
        ],
        "conflicting_evidence": [
            {"pmid": "111", "title": "Study A: Beneficial", "abstract": "...", "score": 8.0, "rank": 1},
            {"pmid": "222", "title": "Study B: No benefit", "abstract": "...", "score": 7.5, "rank": 2},
        ],
        "abstention_reason": None,
        "legacy_gate_accepted": True,
        "quarantined_count": 0,
    }


class TestAPIEndpoints(unittest.TestCase):
    """Test FastAPI endpoints via TestClient with a mock pipeline."""

    @classmethod
    def setUpClass(cls):
        try:
            from fastapi.testclient import TestClient
            from backend.main import create_app
            cls.TestClient = TestClient
            cls.create_app = staticmethod(create_app)
            cls._fastapi_available = True
        except ImportError as e:
            cls._fastapi_available = False
            cls._import_error = str(e)

    def _make_client(self, response_override=None, raise_on_query=False):
        pipeline = MockPipelineForAPI(
            response_override=response_override,
            raise_on_query=raise_on_query,
        )
        app = self.create_app(pipeline)
        return self.TestClient(app)

    def setUp(self):
        if not self._fastapi_available:
            self.skipTest(f"FastAPI/TestClient not available: {self._import_error}")

    def test_health_endpoint(self):
        """GET /health returns {status: healthy}."""
        client = self._make_client()
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "healthy"})

    def test_root_endpoint(self):
        """GET / returns name and status."""
        client = self._make_client()
        resp = client.get("/")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("name", data)
        self.assertIn("status", data)
        self.assertEqual(data["status"], "running")

    def test_query_missing_body(self):
        """POST /query with empty question returns 400."""
        client = self._make_client()
        resp = client.post("/query", json={"question": "", "query": ""})
        self.assertEqual(resp.status_code, 400)

    def test_query_no_body_fields(self):
        """POST /query with missing question and query fields returns 400."""
        client = self._make_client()
        resp = client.post("/query", json={})
        self.assertEqual(resp.status_code, 400)

    def test_query_answer_response(self):
        """POST /query with ANSWER gate state returns gate_state='ANSWER'."""
        client = self._make_client()
        resp = client.post("/query", json={"question": "What are SGLT2 inhibitors?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["gate_state"], "ANSWER")
        self.assertIn("answer", data)
        self.assertIn("citations", data)
        self.assertFalse(data["insufficient_evidence"])

    def test_query_abstain_response(self):
        """POST /query with ABSTAIN gate state returns gate_state='ABSTAIN'."""
        client = self._make_client(response_override=make_abstain_response())
        resp = client.post("/query", json={"question": "What is the cure for prions?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["gate_state"], "ABSTAIN")
        self.assertTrue(data["insufficient_evidence"])
        self.assertIsNotNone(data.get("abstention_reason"))
        self.assertEqual(data["citations"], [])

    def test_query_conflict_response(self):
        """POST /query with CONFLICT gate state returns gate_state='CONFLICT'."""
        client = self._make_client(response_override=make_conflict_response())
        resp = client.post("/query", json={"question": "Does Drug X improve survival?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["gate_state"], "CONFLICT")
        self.assertTrue(data.get("conflict_status"))
        self.assertIsNotNone(data.get("conflicting_evidence"))
        self.assertGreater(len(data["conflicting_evidence"]), 0)

    def test_query_error_handling(self):
        """POST /query returns 500 with safe message when pipeline raises exception."""
        client = self._make_client(raise_on_query=True)
        resp = client.post("/query", json={"question": "Any question"})
        self.assertEqual(resp.status_code, 500)
        data = resp.json()
        # Should have 'detail' key, not a stack trace
        self.assertIn("detail", data)
        # Must NOT contain Python traceback markers
        self.assertNotIn("Traceback", str(data))
        self.assertNotIn("File \"", str(data))

    def test_gate_info_endpoint(self):
        """GET /gate-info returns gate version info."""
        client = self._make_client()
        resp = client.get("/gate-info")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("gate", data)
        self.assertEqual(data["gate"], "tri-state")
        self.assertIn("risk_levels", data)
        self.assertIn("decisions", data)

    def test_patients_endpoint(self):
        """GET /patients returns a list (may be empty)."""
        client = self._make_client()
        resp = client.get("/patients")
        self.assertEqual(resp.status_code, 200)
        # Should be a list (possibly empty if no patient data)
        self.assertIsInstance(resp.json(), list)

    def test_backward_compat_insufficient_evidence_always_present(self):
        """Response always has insufficient_evidence boolean field."""
        client = self._make_client()
        resp = client.post("/query", json={"question": "What is hypertension?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("insufficient_evidence", data)
        self.assertIsInstance(data["insufficient_evidence"], bool)

    def test_query_accepts_query_field_alias(self):
        """POST /query accepts 'query' field as alias for 'question'."""
        client = self._make_client()
        resp = client.post("/query", json={"query": "What is hypertension?"})
        self.assertEqual(resp.status_code, 200)

    def test_claim_analysis_passes_through_response_model(self):
        """Nested claim_analysis payload survives QueryResponse validation and JSON serialization."""
        payload = MockPipelineForAPI().query_with_tristate("q")
        payload["claim_analysis"] = {
            "status": "success",
            "documents_analyzed": 2,
            "claims_extracted": 2,
            "claims": [
                {
                    "intervention": "Empagliflozin",
                    "comparator": "placebo",
                    "population": "adults with heart failure",
                    "outcome": "cardiovascular mortality",
                    "effect_direction": "BENEFICIAL",
                    "effect_measure": "HR 0.62",
                    "confidence_interval": "95% CI 0.49-0.77",
                    "p_value": "0.001",
                    "study_design": "Randomized controlled trial",
                    "sample_size": 7020,
                    "timepoint": "3.1 years",
                    "supporting_text": "Empagliflozin reduced cardiovascular death.",
                    "source_pmid": "111",
                    "source_title": "Study A",
                },
                {
                    "intervention": "Empagliflozin",
                    "comparator": "placebo",
                    "population": "adults with heart failure",
                    "outcome": "cardiovascular mortality",
                    "effect_direction": "BENEFICIAL",
                    "effect_measure": None,
                    "confidence_interval": None,
                    "p_value": None,
                    "study_design": "RCT",
                    "sample_size": None,
                    "timepoint": None,
                    "supporting_text": "Lower mortality observed.",
                    "source_pmid": "222",
                    "source_title": "Study B",
                },
            ],
            "comparisons": [
                {
                    "source_a": {"pmid": "111", "title": "Study A"},
                    "source_b": {"pmid": "222", "title": "Study B"},
                    "claim_a": {
                        "intervention": "Empagliflozin",
                        "comparator": "placebo",
                        "population": "adults with heart failure",
                        "outcome": "cardiovascular mortality",
                        "effect_direction": "BENEFICIAL",
                        "source_pmid": "111",
                    },
                    "claim_b": {
                        "intervention": "Empagliflozin",
                        "comparator": "placebo",
                        "population": "adults with heart failure",
                        "outcome": "cardiovascular mortality",
                        "effect_direction": "BENEFICIAL",
                        "source_pmid": "222",
                    },
                    "comparison": {
                        "decision": "CONSISTENT",
                        "confidence": "MODERATE",
                        "reasons": ["Intervention, comparator and outcome match."],
                    },
                }
            ],
            "extraction_status": [
                {"pmid": "111", "status": "success", "error": None},
                {"pmid": "222", "status": "success", "error": None},
            ],
        }
        client = self._make_client(response_override=payload)
        resp = client.post("/query", json={"question": "Does empagliflozin reduce mortality?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("claim_analysis", data)
        ca = data["claim_analysis"]
        self.assertEqual(ca["status"], "success")
        self.assertEqual(ca["documents_analyzed"], 2)
        self.assertEqual(ca["claims_extracted"], 2)
        self.assertEqual(len(ca["claims"]), 2)
        self.assertEqual(ca["claims"][0]["source_pmid"], "111")
        self.assertEqual(ca["claims"][0]["sample_size"], 7020)
        self.assertEqual(len(ca["comparisons"]), 1)
        self.assertEqual(ca["comparisons"][0]["comparison"]["decision"], "CONSISTENT")
        self.assertEqual(len(ca["extraction_status"]), 2)

    def test_malformed_claim_analysis_does_not_break_query(self):
        """If claim_analysis has an invalid shape, /query still succeeds with a failed status."""
        payload = MockPipelineForAPI().query_with_tristate("q")
        payload["claim_analysis"] = {"status": "success", "claims": "not-a-list"}
        client = self._make_client(response_override=payload)
        resp = client.post("/query", json={"question": "What is hypertension?"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["gate_state"], "ANSWER")
        self.assertEqual(data["claim_analysis"]["status"], "failed")

    def test_abstain_response_includes_skipped_claim_analysis(self):
        """ABSTAIN response retains skipped claim_analysis through QueryResponse validation."""
        payload = make_abstain_response()
        payload["claim_analysis"] = {
            "status": "skipped",
            "reason": "Claim extraction was not performed because the evidence gate abstained (no qualifying verified evidence available).",
            "documents_analyzed": 0,
            "claims_extracted": 0,
            "claims": [],
            "comparisons": [],
            "extraction_status": [],
        }
        client = self._make_client(response_override=payload)
        resp = client.post(
            "/query",
            json={
                "question": "In adults with chronic kidney disease, does intravenous iodinated contrast increase the risk of acute kidney injury compared with non-contrast imaging?"
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["gate_state"], "ABSTAIN")
        self.assertTrue(data["insufficient_evidence"])
        self.assertIsNotNone(data["claim_analysis"])
        self.assertEqual(data["claim_analysis"]["status"], "skipped")
        self.assertIn("abstained", data["claim_analysis"]["reason"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)

