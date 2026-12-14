"""
Unit and integration tests for retrieval evaluation metrics (Recall@K, Precision@K,
MRR, nDCG@K) and reproducible evaluation CLI scripts.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from medisphere_evidence.evaluation import (
    evaluate_retrieval_metrics,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


EVAL_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "evaluation_scripts"


class TestRetrievalEvaluationMetrics(unittest.TestCase):
    def test_recall_precision_mrr_and_ndcg_exact_values(self) -> None:
        qrels = {"D1": 2.0, "D2": 1.0, "D3": 0.0}
        ranked = ["D3", "D1", "D2"]

        # D1 is at rank 2 (first relevant >= 1.0), D2 is at rank 3
        self.assertEqual(reciprocal_rank(ranked, qrels), 0.5)
        self.assertEqual(recall_at_k(ranked, qrels, 1), 0.0)
        self.assertEqual(recall_at_k(ranked, qrels, 2), 0.5)
        self.assertEqual(recall_at_k(ranked, qrels, 3), 1.0)

        self.assertEqual(precision_at_k(ranked, qrels, 1), 0.0)
        self.assertEqual(precision_at_k(ranked, qrels, 2), 0.5)
        self.assertAlmostEqual(precision_at_k(ranked, qrels, 3), 0.6667, places=4)

        # Graded nDCG@3 check:
        # ranked DCG@3: 0 + (2^2-1)/log2(3) + (2^1-1)/log2(4) = 3/log2(3) + 0.5 = 2.392789
        # ideal [D1(2), D2(1)]: 3/log2(2) + 1/log2(3) = 3 + 0.630930 = 3.630930
        self.assertAlmostEqual(ndcg_at_k(ranked, qrels, 3), 0.659, places=3)

        # Strict binary threshold=2.0 excludes grade 1.0
        self.assertEqual(recall_at_k(ranked, qrels, 3, binary_relevance_threshold=2.0), 1.0)
        self.assertEqual(precision_at_k(ranked, qrels, 2, binary_relevance_threshold=2.0), 0.5)

    def test_zero_relevant_empty_rankings_and_validation(self) -> None:
        no_rel = {"D1": 0.0, "D2": 0.0}
        self.assertIsNone(recall_at_k(["D1"], no_rel, 1))
        self.assertIsNone(reciprocal_rank(["D1"], no_rel))
        self.assertIsNone(ndcg_at_k(["D1"], no_rel, 1))
        self.assertIsNone(precision_at_k([], {"D1": 1.0}, 5))

        with self.assertRaises(ValueError):
            recall_at_k(["D1"], {"D1": 1.0}, 0)
        with self.assertRaises(ValueError):
            ndcg_at_k(["D1"], {"D1": -1.0}, 1)
        with self.assertRaises(ValueError):
            precision_at_k(["D1"], {"D1": True}, 1)

    def test_evaluate_retrieval_metrics_batch_aggregation(self) -> None:
        batch = evaluate_retrieval_metrics(
            [
                {"query_id": "q1", "ranked_ids": ["a", "b"], "relevance_map": {"a": 1.0}},
                {"query_id": "q2", "ranked_ids": ["x", "y"], "relevance_map": {"y": 2.0}},
                {"query_id": "q3", "ranked_ids": ["z"], "relevance_map": {"z": 0.0}},
            ],
            ks=(1, 2),
        )
        self.assertEqual(batch["query_count"], 3)
        self.assertEqual(batch["metric_denominators"]["mrr"], 2)
        self.assertEqual(batch["mrr"], 0.75)
        self.assertEqual(batch["recall_at_k"]["2"], 1.0)
        self.assertEqual(batch["precision_at_k"]["1"], round(1.0 / 3.0, 4))

    def test_evaluation_scripts_run_cleanly_to_temp_outputs(self) -> None:
        sys.path.insert(0, str(EVAL_SCRIPTS_DIR))
        try:
            import run_evidence_and_abstention_eval
            import run_retrieval_eval

            with tempfile.TemporaryDirectory() as tmpdir:
                ret_out = Path(tmpdir) / "ret.json"
                ev_out = Path(tmpdir) / "ev.json"
                rc1 = run_retrieval_eval.main(["--output", str(ret_out)])
                rc2 = run_evidence_and_abstention_eval.main(["--output", str(ev_out)])
                self.assertEqual(rc1, 0)
                self.assertEqual(rc2, 0)
                ret_data = json.loads(ret_out.read_text(encoding="utf-8"))
                ev_data = json.loads(ev_out.read_text(encoding="utf-8"))
                self.assertTrue(ret_data["synthetic_retrieval"]["dataset_metadata"]["is_synthetic"])
                self.assertEqual(ev_data["synthetic_benchmark_summary"]["decision_metrics"]["accuracy"], 1.0)
        finally:
            if str(EVAL_SCRIPTS_DIR) in sys.path:
                sys.path.remove(str(EVAL_SCRIPTS_DIR))


if __name__ == "__main__":
    unittest.main(verbosity=2)
