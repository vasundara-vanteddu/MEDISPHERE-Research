"""
Stage 2 Integration Tests: Lightweight DEMO mode startup, synthetic corpus,
deterministic patient seeding, and preserved FULL mode configuration.

All data in `demo/` and `patient_data/` seed helpers is synthetic and for
software verification only — NOT clinical validation.
"""

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestRuntimeModeConfig(unittest.TestCase):
    def test_runtime_mode_defaults_to_demo_and_falls_back_safely(self):
        from config import get_runtime_mode

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MEDISPHERE_MODE", None)
            self.assertEqual(get_runtime_mode(), "demo")

        with patch.dict(os.environ, {"MEDISPHERE_MODE": "FULL"}):
            self.assertEqual(get_runtime_mode(), "full")

        with patch.dict(os.environ, {"MEDISPHERE_MODE": "unknown_mode"}):
            with self.assertLogs("config", level="WARNING"):
                self.assertEqual(get_runtime_mode(), "demo")


class TestSyntheticPatientSeeding(unittest.TestCase):
    def test_deterministic_seeding_and_repository_lookup(self):
        from patient_data import patient_repository
        from patient_data.seed_synthetic_patients import (
            SYNTHETIC_DEMO_PATIENTS,
            seed_synthetic_patients,
        )

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "patients.db"
            seeded_path = seed_synthetic_patients(db_path)
            self.assertEqual(seeded_path, db_path)
            self.assertTrue(db_path.exists())

            # Idempotent second run keeps exactly 3 deterministic rows
            seed_synthetic_patients(db_path)
            with sqlite3.connect(db_path) as conn:
                rows = conn.execute("SELECT id, age, conditions FROM patients ORDER BY id").fetchall()
            conn.close()
            self.assertEqual(len(rows), 3)
            self.assertEqual([r[0] for r in rows], ["MRG-1042", "MRG-2087", "MRG-3119"])

            with patch.dict(os.environ, {"MEDISPHERE_PATIENTS_DB": str(db_path)}):
                all_pts = patient_repository.get_all_patients()
                self.assertEqual(len(all_pts), len(SYNTHETIC_DEMO_PATIENTS))
                self.assertEqual(all_pts[0]["id"], "MRG-1042")
                self.assertEqual(
                    patient_repository.search_patients("atrial")[0]["id"],
                    "MRG-2087",
                )
                self.assertIsNotNone(patient_repository.get_patient("MRG-3119"))
                self.assertIsNone(patient_repository.get_patient("NONEXISTENT"))


class TestDemoPipelineAndApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._tmp_db = Path(cls._tmpdir.name) / "demo_patients.db"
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

    def test_synthetic_corpus_is_marked_synthetic(self):
        corpus_path = REPO_ROOT / "demo" / "synthetic_biomedical_corpus.json"
        payload = json.loads(corpus_path.read_text(encoding="utf-8"))
        self.assertTrue(payload["is_synthetic"])
        self.assertIn("NOT REAL CLINICAL EVIDENCE", payload["clinical_disclaimer"])
        self.assertGreaterEqual(len(payload["documents"]), 8)

    def test_demo_pipeline_uses_toolkit_retrievers_and_routes_tristate(self):
        from medisphere_evidence.retrieval import BM25Retriever, HybridRetriever, TfidfDenseEncoder
        from demo.demo_pipeline import DemoRAGPipeline

        pipeline = DemoRAGPipeline(REPO_ROOT / "demo" / "synthetic_biomedical_corpus.json")
        self.assertIsInstance(pipeline.bm25_retriever, BM25Retriever)
        self.assertIsInstance(pipeline.dense_encoder, TfidfDenseEncoder)
        self.assertIsInstance(pipeline.hybrid_retriever, HybridRetriever)

        ans = pipeline.query_with_tristate("SGLT2 inhibitors empagliflozin adult heart failure")
        self.assertEqual(ans["gate_state"], "ANSWER")
        self.assertFalse(ans["insufficient_evidence"])
        self.assertGreaterEqual(len(ans["citations"]), 2)
        self.assertIn("SYNTHETIC DEMO MODE", ans["answer"])
        json.dumps(ans, allow_nan=False)

        conf = pipeline.query_with_tristate("colchicine therapy adult chronic coronary disease")
        self.assertEqual(conf["gate_state"], "CONFLICT")
        self.assertTrue(conf["conflict_status"])
        self.assertGreaterEqual(len(conf["conflicting_evidence"]), 2)
        json.dumps(conf, allow_nan=False)

        abst = pipeline.query_with_tristate("Emergency vasopressor dosing protocol acute cardiogenic shock")
        self.assertEqual(abst["gate_state"], "ABSTAIN")
        self.assertTrue(abst["insufficient_evidence"])
        self.assertEqual(abst["citations"], [])
        self.assertEqual(abst["claim_analysis"]["status"], "skipped")
        json.dumps(abst, allow_nan=False)

        legacy = pipeline.query("SGLT2 inhibitors empagliflozin adult heart failure")
        self.assertEqual(set(legacy.keys()), {"answer", "citations", "insufficient_evidence"})

    def test_fastapi_demo_startup_and_endpoints_without_corpus_or_models(self):
        from fastapi.testclient import TestClient
        from backend.app import create_runtime_app

        app = create_runtime_app("demo")
        client = TestClient(app)

        self.assertEqual(client.get("/health").json(), {"status": "healthy"})
        patients = client.get("/patients").json()
        self.assertEqual([p["id"] for p in patients], ["MRG-1042", "MRG-2087", "MRG-3119"])

        resp = client.post("/query", json={"question": "SGLT2 inhibitors empagliflozin adult heart failure"})
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["gate_state"], "ANSWER")
        self.assertEqual(body["claim_analysis"]["status"], "skipped")

    def test_full_mode_preserves_artifact_checks_with_clear_error(self):
        from backend.app import create_full_pipeline, create_runtime_app

        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp)
            with self.assertRaises(FileNotFoundError) as ctx:
                create_full_pipeline(
                    corpus_path=missing_dir / "missing_corpus.json",
                    bm25_path=missing_dir / "missing_bm25.pkl",
                    faiss_path=missing_dir / "missing_faiss.bin",
                )
            msg = str(ctx.exception)
            self.assertIn("MEDISPHERE_MODE=demo", msg)
            self.assertIn("missing_corpus.json", msg)

            with patch.dict(
                os.environ,
                {
                    "MEDISPHERE_MODE": "full",
                    "MEDISPHERE_CORPUS_PATH": str(missing_dir / "missing_corpus.json"),
                },
            ):
                with self.assertRaises(FileNotFoundError):
                    create_runtime_app()


if __name__ == "__main__":
    unittest.main(verbosity=2)
