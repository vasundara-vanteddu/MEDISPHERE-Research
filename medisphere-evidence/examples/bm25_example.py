"""Example: Standalone BM25 lexical retrieval over biomedical documents (zero third-party deps)."""

from medisphere_evidence.ingestion import preprocess_corpus
from medisphere_evidence.retrieval import BM25Retriever


def main():
    docs = preprocess_corpus([
        {
            "pmid": "1001",
            "title": "Empagliflozin in Adult Chronic Heart Failure",
            "abstract": "Randomized controlled trial showing empagliflozin reduced mortality and heart failure hospitalization.",
            "publication_year": 2024,
            "study_type": "rct",
        },
        {
            "pmid": "1002",
            "title": "Metformin Dosing in Chronic Kidney Disease",
            "abstract": "Cohort study evaluating renal dose reduction thresholds for metformin in CKD.",
            "publication_year": 2023,
            "study_type": "cohort",
        },
        {
            "pmid": "1003",
            "title": "Alteplase Thrombolysis in Acute Ischemic Stroke",
            "abstract": "Randomized clinical trial analyzing functional recovery and hemorrhagic risk.",
            "publication_year": 2024,
            "study_type": "rct",
        },
    ])

    bm25 = BM25Retriever(docs)
    results = bm25.retrieve("empagliflozin mortality in heart failure", top_k=2)
    for r in results:
        print(f"Rank {r.rank} | doc_id={r.doc_id} | score={r.score:.4f} ({r.score_scale}) | {r.document.title}")


if __name__ == "__main__":
    main()
