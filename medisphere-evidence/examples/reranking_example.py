"""Example: Standalone reranking with LexicalOverlapReranker and custom CallableReranker."""

from medisphere_evidence.config import ScoreScale
from medisphere_evidence.reranking import CallableReranker, LexicalOverlapReranker


def main():
    candidates = [
        {"doc_id": "R-1", "title": "General Cardiology Overview", "abstract": "Broad notes on hypertension."},
        {"doc_id": "R-2", "title": "Tranexamic Acid Mortality Trial", "abstract": "Randomized trial demonstrating tranexamic acid reduces hemorrhage deaths."},
    ]

    lex_rr = LexicalOverlapReranker()
    for item in lex_rr.rerank("tranexamic acid hemorrhage mortality", candidates, top_k=2):
        print(f"[Lexical] rank={item.rank} doc={item.doc_id} score={item.score:.4f} ({item.score_scale})")

    # Replace with `CrossEncoderReranker(model_name="ncbi/MedCPT-Cross-Encoder")` when `[rerank]` extra is installed.
    custom_logit_rr = CallableReranker(
        lambda query, text: 8.4 if "tranexamic" in text.lower() else 1.2,
        score_scale=ScoreScale.CROSS_ENCODER_LOGIT.value,
    )
    for item in custom_logit_rr.rerank("tranexamic acid hemorrhage mortality", candidates, top_k=2):
        print(f"[CustomLogit] rank={item.rank} doc={item.doc_id} score={item.score:.4f} ({item.score_scale})")


if __name__ == "__main__":
    main()
