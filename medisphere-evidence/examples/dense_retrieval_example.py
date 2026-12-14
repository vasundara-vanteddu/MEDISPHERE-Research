"""Example: Standalone dense cosine retrieval with built-in TF-IDF or custom TextEncoder."""

from medisphere_evidence.retrieval import CallableTextEncoder, DenseRetriever


CORPUS = [
    {
        "doc_id": "D-1",
        "title": "Endovascular Thrombectomy in Large Vessel Ischemic Stroke",
        "abstract": "Multicenter clinical trial demonstrating improved 90-day functional independence.",
        "publication_year": 2024,
        "study_type": "rct",
    },
    {
        "doc_id": "D-2",
        "title": "Intravenous Contrast and Acute Kidney Injury",
        "abstract": "Prospective cohort comparing contrast CT vs non-contrast imaging in CKD patients.",
        "publication_year": 2023,
        "study_type": "cohort",
    },
]


def main():
    # 1. Built-in zero-dependency dense cosine search (TfidfDenseEncoder)
    dense = DenseRetriever(CORPUS)
    for r in dense.retrieve("thrombectomy ischemic stroke functional recovery", top_k=2):
        print(f"[TfidfDense] doc={r.doc_id} score={r.score:.4f} ({r.score_scale})")

    # 2. Custom TextEncoder (replace with MedCPTEncoder, SentenceTransformers, OpenAI embeddings, etc.)
    custom_encoder = CallableTextEncoder(
        lambda texts: [[0.9, 0.1] if "kidney" in t.lower() or "contrast" in t.lower() else [0.1, 0.9] for t in texts]
    )
    custom_dense = DenseRetriever(CORPUS, encoder=custom_encoder)
    for r in custom_dense.retrieve("contrast kidney injury", top_k=2):
        print(f"[CustomEncoder] doc={r.doc_id} score={r.score:.4f} ({r.score_scale})")


if __name__ == "__main__":
    main()
