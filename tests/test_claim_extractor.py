"""
Unit and regression tests for evidence/claim_extractor.py.

Verifies JSON parsing, truncated-response recovery, null-placeholder normalization,
and graceful failure handling without calling a live LLM.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evidence.claim_extractor import _parse_json_response, extract_claims


class TestClaimExtractorParsing(unittest.TestCase):
    def test_parses_clean_json_and_normalizes_null_strings(self):
        raw = """{
          "claims": [
            {
              "intervention": "Intra-arterial thrombectomy",
              "comparator": "medical management",
              "population": "acute ischemic stroke with large-core infarcts",
              "outcome": "1-year safety and efficacy outcomes",
              "effect_direction": "UNCERTAIN",
              "effect_measure": "Not reported",
              "confidence_interval": "null",
              "p_value": "",
              "study_design": "Randomized clinical trial",
              "sample_size": "N/A",
              "timepoint": "1 year",
              "supporting_text": "Examines 1-year safety and efficacy outcomes."
            }
          ]
        }"""
        parsed = _parse_json_response(raw)
        self.assertFalse(parsed["truncated"])
        self.assertEqual(len(parsed["claims"]), 1)
        claim = parsed["claims"][0]
        self.assertEqual(claim["intervention"], "Intra-arterial thrombectomy")
        self.assertIsNone(claim["effect_measure"])
        self.assertIsNone(claim["confidence_interval"])
        self.assertIsNone(claim["p_value"])
        self.assertIsNone(claim["sample_size"])

    def test_recovers_complete_claims_from_truncated_json(self):
        truncated = """```json
        {"claims": [
          {
            "intervention": "LAAC",
            "comparator": "OAC",
            "population": "adults with atrial fibrillation",
            "outcome": "ischemic stroke",
            "effect_direction": "HARMFUL",
            "effect_measure": "RR 1.41",
            "confidence_interval": "95% CI 1.04-1.91",
            "p_value": "0.03",
            "study_design": "Meta-analysis",
            "sample_size": "7004 patients",
            "timepoint": null,
            "supporting_text": "LAAC was associated with higher risk of ischemic stroke."
          },
          {
            "intervention": "LAAC",
            "comparator": "OAC",
            "population": "adults with atrial fibrillation",
            "outcome": "nonprocedural major bleeding",
            "effect_direction": "BENEFICIAL"
        """
        parsed = _parse_json_response(truncated)
        self.assertTrue(parsed["truncated"])
        self.assertEqual(len(parsed["claims"]), 1)
        self.assertEqual(parsed["claims"][0]["outcome"], "ischemic stroke")
        self.assertEqual(parsed["claims"][0]["effect_measure"], "RR 1.41")

    def test_removes_trailing_commas(self):
        raw = '{"claims": [{"intervention": "Drug A", "outcome": "mortality",},],}'
        parsed = _parse_json_response(raw)
        self.assertEqual(len(parsed["claims"]), 1)
        self.assertEqual(parsed["claims"][0]["intervention"], "Drug A")

    def test_raises_when_no_complete_claim_in_truncated_json(self):
        with self.assertRaises(ValueError):
            _parse_json_response('{"claims": [{"intervention": "Drug A"')

    def test_invalid_input_returns_invalid_input_status(self):
        res = extract_claims(title="", abstract="Some abstract", pmid=123)
        self.assertEqual(res["status"], "invalid_input")
        self.assertEqual(res["pmid"], "123")
        self.assertEqual(res["claims"], [])

    def test_connection_error_and_timeout_fail_gracefully(self):
        with patch("evidence.claim_extractor.requests.post", side_effect=requests.exceptions.ConnectionError):
            res = extract_claims("Title", "Abstract", pmid="42545711")
        self.assertEqual(res["status"], "failed")
        self.assertIn("unavailable", res["error"].lower())

        with patch("evidence.claim_extractor.requests.post", side_effect=requests.exceptions.Timeout):
            res = extract_claims("Title", "Abstract", pmid="42545711")
        self.assertEqual(res["status"], "failed")
        self.assertIn("timed out", res["error"].lower())

    def test_extract_claims_parses_mocked_llm_response(self):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"claims":[{"intervention":"thrombectomy","comparator":"medical management","population":"acute ischemic stroke with large-core infarcts","outcome":"1-year safety and efficacy","effect_direction":"UNCERTAIN","effect_measure":null,"confidence_interval":null,"p_value":null,"study_design":"randomized clinical trial","sample_size":null,"timepoint":"1 year","supporting_text":"Examines 1-year outcomes."}]}'
                    }
                }
            ]
        }
        with patch("evidence.claim_extractor.requests.post", return_value=mock_resp):
            res = extract_claims("TESLA Trial", "Abstract text", pmid="42545711")
        self.assertEqual(res["status"], "success")
        self.assertEqual(len(res["claims"]), 1)
        self.assertEqual(res["claims"][0]["comparator"], "medical management")


if __name__ == "__main__":
    unittest.main(verbosity=2)
