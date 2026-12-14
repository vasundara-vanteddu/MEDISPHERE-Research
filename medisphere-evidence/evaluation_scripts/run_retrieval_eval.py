"""
Reproducible Retrieval Evaluation Script for medisphere-evidence.

Evaluates Recall@K, Precision@K, MRR, and nDCG@K across:
  1. Bundled deterministic synthetic retrieval corpus (`benchmarks/synthetic_retrieval_benchmark_v1.json`), OR
  2. Optional human-annotated pooled MedCPT retrieval CSV (e.g. `relevance_threshold_100_doc_labels_batch5.csv`).

Usage:
  python evaluation_scripts/run_retrieval_eval.py
  python evaluation_scripts/run_retrieval_eval.py --human-batch5-csv ../experiments/relevance_threshold_100_doc_labels_batch5.csv
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from medisphere_evidence.evaluation.metrics import evaluate_retrieval_metrics
from medisphere_evidence.evaluation.runner import _check_json_finite
from medisphere_evidence.reranking import CrossEncoderReranker, LexicalOverlapReranker
from medisphere_evidence.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, TfidfDenseEncoder


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYNTHETIC_DATASET = PACKAGE_ROOT / "benchmarks" / "synthetic_retrieval_benchmark_v1.json"

HUMAN_LABEL_GRADE_MAP = {
    "Relevant": 2.0,
    "Partially Relevant": 1.0,
    "Irrelevant": 0.0,
}


def evaluate_synthetic_retrieval(
    dataset_path: Path = DEFAULT_SYNTHETIC_DATASET,
    *,
    ks: Sequence[int] = (1, 3, 5, 10),
    top_k: int = 10,
    use_medcpt: bool = False,
) -> Dict[str, Any]:
    """Run BM25, Dense, Hybrid RRF, and Reranked evaluation on a synthetic QREL JSON file."""
    payload = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    corpus = payload["corpus"]
    queries = payload["queries"]

    bm25 = BM25Retriever(corpus)
    if use_medcpt:
        from medisphere_evidence.retrieval import MedCPTEncoder
        encoder: Any = MedCPTEncoder()
        reranker: Any = CrossEncoderReranker()
        dense_label = "dense_medcpt"
        rerank_label = "hybrid_rrf_medcpt_rerank"
    else:
        encoder = TfidfDenseEncoder()
        reranker = LexicalOverlapReranker()
        dense_label = "dense_tfidf_cosine"
        rerank_label = "hybrid_rrf_lexical_rerank"

    dense = DenseRetriever(corpus, encoder=encoder)
    hybrid = HybridRetriever(sparse_retriever=bm25, dense_retriever=dense, rrf_k=60)

    records_by_method: Dict[str, List[Dict[str, Any]]] = {
        "bm25": [],
        dense_label: [],
        "hybrid_rrf": [],
        rerank_label: [],
    }

    for q_row in queries:
        qid = q_row["query_id"]
        q_text = q_row["query"]
        qrels = q_row["relevance_map"]

        bm25_res = bm25.retrieve(q_text, top_k=top_k)
        dense_res = dense.retrieve(q_text, top_k=top_k)
        hyb_res = hybrid.retrieve(q_text, top_k=top_k, per_retriever_k=top_k)
        rr_res = reranker.rerank(q_text, hyb_res, top_k=top_k)

        records_by_method["bm25"].append({"query_id": qid, "ranked_ids": [r.doc_id for r in bm25_res], "relevance_map": qrels})
        records_by_method[dense_label].append({"query_id": qid, "ranked_ids": [r.doc_id for r in dense_res], "relevance_map": qrels})
        records_by_method["hybrid_rrf"].append({"query_id": qid, "ranked_ids": [r.doc_id for r in hyb_res], "relevance_map": qrels})
        records_by_method[rerank_label].append({"query_id": qid, "ranked_ids": [r.doc_id for r in rr_res], "relevance_map": qrels})

    summary = {
        method: evaluate_retrieval_metrics(recs, ks=ks, binary_relevance_threshold=1.0)
        for method, recs in records_by_method.items()
    }
    return {
        "evaluation_type": "retrieval_benchmark",
        "dataset_metadata": {
            "dataset_version": payload.get("dataset_version", "unknown"),
            "dataset_path": str(Path(dataset_path).name),
            "is_synthetic": bool(payload.get("is_synthetic", True)),
            "corpus_size": len(corpus),
            "query_count": len(queries),
            "grading_scale": payload.get("grading_scale"),
        },
        "scientific_disclaimers": [
            "Bundled retrieval benchmark uses a deterministic synthetic corpus with researcher-assigned QRELs.",
            "Do not interpret synthetic retrieval scores as real-world PubMed corpus performance.",
        ],
        "methods": summary,
    }


def evaluate_human_batch5_retrieval(
    csv_path: Path,
    *,
    ks: Sequence[int] = (1, 3, 5),
) -> Dict[str, Any]:
    """
    Evaluate ranking metrics on the human-annotated MEDISPHERE batch-5 dataset
    (20 real clinical queries x 5 MedCPT-reranked PubMed documents per query).

    IMPORTANT LIMITATION:
    Each query contains ONLY the top-5 pooled documents retrieved by MediRAG-Trust;
    Recall@K therefore measures recall within the judged top-5 candidate pool rather
    than full-corpus recall over ~39,994 PubMed abstracts.
    """
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            grouped[str(row["query_id"])].append({
                "query": row["query"],
                "doc_id": str(row["pmid"]).strip(),
                "pmid": str(row["pmid"]).strip(),
                "title": row["title"],
                "abstract": row["abstract"],
                "score": float(row["score"]),
                "rank": int(row["rank"]),
                "relevance_label": row["relevance_label"],
            })

    strict_records_medcpt: List[Dict[str, Any]] = []
    lenient_records_medcpt: List[Dict[str, Any]] = []
    strict_records_bm25_pool: List[Dict[str, Any]] = []
    strict_records_hybrid_pool: List[Dict[str, Any]] = []

    for qid, rows in grouped.items():
        q_text = rows[0]["query"]
        qrels_graded = {
            r["doc_id"]: HUMAN_LABEL_GRADE_MAP.get(r["relevance_label"], 0.0)
            for r in rows
        }
        medcpt_ranked = [r["doc_id"] for r in sorted(rows, key=lambda x: (-x["score"], x["rank"]))]

        # Also compare local pure-Python BM25 and Hybrid RRF re-scoring within the same 5-doc pool
        bm25_pool = BM25Retriever(rows)
        dense_pool = DenseRetriever(rows, encoder=TfidfDenseEncoder())
        hybrid_pool = HybridRetriever(sparse_retriever=bm25_pool, dense_retriever=dense_pool, rrf_k=60)
        bm25_ranked = [r.doc_id for r in bm25_pool.retrieve(q_text, top_k=len(rows))]
        hybrid_ranked = [r.doc_id for r in hybrid_pool.retrieve(q_text, top_k=len(rows))]

        strict_records_medcpt.append({"query_id": qid, "ranked_ids": medcpt_ranked, "relevance_map": qrels_graded})
        lenient_records_medcpt.append({"query_id": qid, "ranked_ids": medcpt_ranked, "relevance_map": qrels_graded})
        strict_records_bm25_pool.append({"query_id": qid, "ranked_ids": bm25_ranked, "relevance_map": qrels_graded})
        strict_records_hybrid_pool.append({"query_id": qid, "ranked_ids": hybrid_ranked, "relevance_map": qrels_graded})

    return {
        "evaluation_type": "human_annotated_pooled_retrieval",
        "dataset_metadata": {
            "dataset_name": Path(csv_path).name,
            "is_synthetic": False,
            "is_pooled_topk_judgment": True,
            "query_count": len(grouped),
            "judged_documents": sum(len(v) for v in grouped.values()),
            "human_label_mapping": HUMAN_LABEL_GRADE_MAP,
        },
        "scientific_disclaimers": [
            "Labels come from manual relevance annotations in relevance_threshold_100_doc_labels_batch5.csv.",
            "Pool-bounded evaluation (5 retrieved docs per query): Recall@K reflects within-pool recall, not full-corpus PubMed recall.",
        ],
        "medcpt_recorded_strict_relevant_only": evaluate_retrieval_metrics(
            strict_records_medcpt, ks=ks, binary_relevance_threshold=2.0
        ),
        "medcpt_recorded_relevant_or_partial": evaluate_retrieval_metrics(
            lenient_records_medcpt, ks=ks, binary_relevance_threshold=1.0
        ),
        "within_pool_bm25_strict_relevant": evaluate_retrieval_metrics(
            strict_records_bm25_pool, ks=ks, binary_relevance_threshold=2.0
        ),
        "within_pool_hybrid_rrf_strict_relevant": evaluate_retrieval_metrics(
            strict_records_hybrid_pool, ks=ks, binary_relevance_threshold=2.0
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible retrieval evaluation.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_SYNTHETIC_DATASET)
    parser.add_argument("--human-batch5-csv", type=Path, default=None)
    parser.add_argument("--use-medcpt", action="store_true")
    parser.add_argument("--output", type=Path, default=PACKAGE_ROOT / "benchmarks" / "retrieval_eval_report.json")
    args = parser.parse_args(argv)

    bundle: Dict[str, Any] = {
        "synthetic_retrieval": evaluate_synthetic_retrieval(args.dataset, use_medcpt=args.use_medcpt),
    }
    if args.human_batch5_csv is not None:
        bundle["human_annotated_pooled_retrieval"] = evaluate_human_batch5_retrieval(args.human_batch5_csv)

    _check_json_finite(bundle, "retrieval_eval_report")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved retrieval evaluation report to {args.output}")
    for m_name, m_data in bundle["synthetic_retrieval"]["methods"].items():
        print(
            f"[SYNTHETIC] {m_name:28s} | MRR={m_data['mrr']} | "
            f"R@5={m_data['recall_at_k']['5']} | P@5={m_data['precision_at_k']['5']} | nDCG@5={m_data['ndcg_at_k']['5']}"
        )
    if "human_annotated_pooled_retrieval" in bundle:
        hm = bundle["human_annotated_pooled_retrieval"]["medcpt_recorded_strict_relevant_only"]
        print(
            f"[HUMAN-BATCH5 MedCPT strict] MRR={hm['mrr']} | R@5(pool)={hm['recall_at_k']['5']} | "
            f"P@5={hm['precision_at_k']['5']} | nDCG@5={hm['ndcg_at_k']['5']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
