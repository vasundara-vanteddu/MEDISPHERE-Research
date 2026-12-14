"""Example: Hybrid BM25 + Dense retrieval fused with Reciprocal Rank Fusion (RRF)."""

from medisphere_evidence.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    reciprocal_rank_fusion,
)


def main():
    corpus = [
        {"pmid": "201", "title": "Warfarin Reversal with Prothrombin Complex Concentrate", "abstract": "Randomized trial comparing 4F-PCC vs plasma in urgent warfarin bleeding.", "publication_year": 2024},
        {"pmid": "202", "title": "Anticoagulation in Acute Pulmonary Embolism", "abstract": "Meta-analysis comparing DOAC vs LMWH outcomes in pulmonary embolism.", "publication_year": 2023},
        {"pmid": "203", "title": "Metformin Lactic Acidosis Surveillance", "abstract": "Cohort study of metformin safety in renal dysfunction.", "publication_year": 2024},
    ]

    bm25 = BM25Retriever(corpus)
    dense = DenseRetriever(corpus)
    hybrid = HybridRetriever(sparse_retriever=bm25, dense_retriever=dense, rrf_k=60)

    fused = hybrid.retrieve("urgent warfarin bleeding anticoagulation", top_k=2, per_retriever_k=3)
    for item in fused:
        print(
            f"Rank {item.rank} | pmid={item.doc_id} | norm_score={item.score:.4f} | "
            f"rrf_raw={item.metadata['rrf_raw_score']} | ranks={item.metadata['retriever_ranks']}"
        )

    # Low-level standalone RRF over arbitrary ID lists
    direct_rrf = reciprocal_rank_fusion([["201", "202"], ["202", "201", "203"]], k=60)
    print("Direct RRF fusion:", direct_rrf)


if __name__ == "__main__":
    main()
