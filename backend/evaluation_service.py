"""
Backend evaluation reporting & safe in-memory benchmark runner for MEDISPHERE.

Strictly reads existing verified benchmark JSON files on disk or executes
deterministic synthetic evaluations in-memory via `medisphere_evidence.evaluation`.
Never invents metrics or overwrites repository report artifacts.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

from config import PROJECT_ROOT
from medisphere_evidence.evaluation.benchmark import run_expanded_benchmark
from medisphere_evidence.evaluation.metrics import evaluate_retrieval_metrics
from medisphere_evidence.reranking import LexicalOverlapReranker
from medisphere_evidence.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, TfidfDenseEncoder
from medisphere_evidence.schemas import _sanitize_json_value


TOOLKIT_ROOT = PROJECT_ROOT / "medisphere-evidence"


def _load_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def get_evaluation_reports() -> Dict[str, Any]:
    """
    Collect available evaluation reports from disk and clearly separate:
      1. Synthetic benchmarks
      2. Human-annotated pooled relevance assessments (Batch 5)
      3. Real-corpus / metadata-pilot offline experiment records
    """
    phase11 = _load_json_if_exists(PROJECT_ROOT / "evaluation" / "phase11_benchmark_report.json")
    retrieval_rep = _load_json_if_exists(TOOLKIT_ROOT / "benchmarks" / "retrieval_eval_report.json")
    evid_rep = _load_json_if_exists(TOOLKIT_ROOT / "benchmarks" / "evidence_abstention_eval_report.json")
    host_rep = _load_json_if_exists(PROJECT_ROOT / "evaluation" / "eval_report.json")
    pilot_md = (PROJECT_ROOT / "evaluation" / "metadata_enrichment_pilot_report.md")

    available: List[str] = []
    missing: List[str] = []

    def _track(name: str, val: Any) -> None:
        (available if val is not None else missing).append(name)

    _track("evaluation/phase11_benchmark_report.json", phase11)
    _track("medisphere-evidence/benchmarks/retrieval_eval_report.json", retrieval_rep)
    _track("medisphere-evidence/benchmarks/evidence_abstention_eval_report.json", evid_rep)
    _track("evaluation/eval_report.json", host_rep)

    synthetic_benchmarks: Dict[str, Any] = {}
    if phase11 is not None:
        synthetic_benchmarks["phase11_synthetic_benchmark"] = {
            "is_synthetic": True,
            "metadata": phase11.get("benchmark_metadata"),
            "aggregate_metrics": phase11.get("aggregate_metrics"),
            "per_category_breakdown": phase11.get("per_category_breakdown"),
            "ablation_study": phase11.get("ablation_study"),
            "disclaimers": phase11.get("scientific_disclaimers"),
        }
    if retrieval_rep is not None and "synthetic_retrieval" in retrieval_rep:
        synthetic_benchmarks["synthetic_retrieval_qrels"] = retrieval_rep["synthetic_retrieval"]
    if evid_rep is not None and "synthetic_benchmark_summary" in evid_rep:
        synthetic_benchmarks["synthetic_evidence_abstention"] = evid_rep["synthetic_benchmark_summary"]
    if host_rep is not None:
        synthetic_benchmarks["host_synthetic_framework"] = host_rep

    human_relevance_assessments: Dict[str, Any] = {}
    if retrieval_rep is not None and "human_annotated_pooled_retrieval" in retrieval_rep:
        human_relevance_assessments["batch5_pooled_retrieval"] = retrieval_rep["human_annotated_pooled_retrieval"]
    if evid_rep is not None:
        if "human_annotated_batch5_default_policy" in evid_rep:
            human_relevance_assessments["batch5_evidence_default_policy"] = {
                k: v
                for k, v in evid_rep["human_annotated_batch5_default_policy"].items()
                if k != "per_query"
            }
        if "human_annotated_batch5_logit_mode" in evid_rep:
            human_relevance_assessments["batch5_evidence_logit_mode"] = {
                k: v
                for k, v in evid_rep["human_annotated_batch5_logit_mode"].items()
                if k != "per_query"
            }

    real_corpus_experiments: Dict[str, Any] = {
        "note": (
            "Full ~39,994-abstract PubMed corpus and NCBI eSummary pilot experiments run via "
            "offline scripts (enrich_pubmed_metadata.py, run_shadow_mode_evaluation.py) and are "
            "not executed dynamically inside the API."
        ),
        "metadata_enrichment_pilot_report_available": pilot_md.is_file(),
        "batch5_csv_available": (
            PROJECT_ROOT / "experiments" / "relevance_threshold_100_doc_labels_batch5.csv"
        ).is_file(),
        "pilot_corpus_available": (
            PROJECT_ROOT / "experiments" / "metadata_pilot_corpus.json"
        ).is_file(),
    }

    return _sanitize_json_value(
        {
            "available_reports": available,
            "missing_reports": missing,
            "scientific_disclaimers": [
                "Synthetic benchmark results verify software logic and safety invariants only; they do not prove clinical efficacy or safety.",
                "Human Batch 5 annotations evaluate topical relevance within 5-document pools rather than full-corpus PubMed recall or outcome validity.",
            ],
            "synthetic_benchmarks": synthetic_benchmarks,
            "human_relevance_assessments": human_relevance_assessments,
            "real_corpus_experiments": real_corpus_experiments,
        }
    )


def run_safe_evaluation(
    kind: str = "synthetic_benchmark",
    *,
    include_ablations: bool = True,
) -> Dict[str, Any]:
    """
    Execute a bounded, deterministic, in-memory synthetic evaluation using
    `medisphere_evidence.evaluation` without writing files or calling external APIs.
    """
    norm = (kind or "synthetic_benchmark").strip().lower()
    if norm == "synthetic_benchmark":
        rep = run_expanded_benchmark(include_ablations=include_ablations)
        return _sanitize_json_value(
            {
                "evaluation_kind": "synthetic_benchmark",
                "is_synthetic": True,
                "benchmark_metadata": rep.get("benchmark_metadata"),
                "scientific_disclaimers": rep.get("scientific_disclaimers"),
                "aggregate_metrics": rep.get("aggregate_metrics"),
                "per_category_breakdown": rep.get("per_category_breakdown"),
                "ablation_study": rep.get("ablation_study"),
            }
        )

    if norm == "synthetic_retrieval":
        qrel_path = TOOLKIT_ROOT / "benchmarks" / "synthetic_retrieval_benchmark_v1.json"
        if not qrel_path.is_file():
            raise FileNotFoundError(f"Bundled synthetic retrieval dataset missing: {qrel_path}")
        payload = json.loads(qrel_path.read_text(encoding="utf-8"))
        corpus = payload["corpus"]
        queries = payload["queries"]
        bm25 = BM25Retriever(corpus, backend="pure_python")
        dense = DenseRetriever(corpus, encoder=TfidfDenseEncoder())
        hybrid = HybridRetriever(sparse_retriever=bm25, dense_retriever=dense, rrf_k=60)
        reranker = LexicalOverlapReranker()

        recs: Dict[str, List[Dict[str, Any]]] = {
            "bm25": [],
            "dense_tfidf_cosine": [],
            "hybrid_rrf": [],
            "hybrid_rrf_lexical_rerank": [],
        }
        for q_row in queries:
            qid = q_row["query_id"]
            qt = q_row["query"]
            qrels = q_row["relevance_map"]
            b = bm25.retrieve(qt, top_k=10)
            d = dense.retrieve(qt, top_k=10)
            h = hybrid.retrieve(qt, top_k=10, per_retriever_k=10)
            r = reranker.rerank(qt, h, top_k=10)
            recs["bm25"].append({"query_id": qid, "ranked_ids": [x.doc_id for x in b], "relevance_map": qrels})
            recs["dense_tfidf_cosine"].append({"query_id": qid, "ranked_ids": [x.doc_id for x in d], "relevance_map": qrels})
            recs["hybrid_rrf"].append({"query_id": qid, "ranked_ids": [x.doc_id for x in h], "relevance_map": qrels})
            recs["hybrid_rrf_lexical_rerank"].append({"query_id": qid, "ranked_ids": [x.doc_id for x in r], "relevance_map": qrels})

        methods = {
            m: evaluate_retrieval_metrics(rows, ks=(1, 3, 5, 10), binary_relevance_threshold=1.0)
            for m, rows in recs.items()
        }
        return _sanitize_json_value(
            {
                "evaluation_kind": "synthetic_retrieval",
                "is_synthetic": True,
                "dataset_metadata": {
                    "dataset_version": payload.get("dataset_version"),
                    "corpus_size": len(corpus),
                    "query_count": len(queries),
                },
                "methods": methods,
            }
        )

    raise ValueError(
        f"Unsupported evaluation kind={kind!r}; expected 'synthetic_benchmark' or 'synthetic_retrieval'."
    )
