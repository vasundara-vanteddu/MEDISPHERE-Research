"""
MEDISPHERE FastAPI runtime entrypoint supporting configurable DEMO and FULL modes.

Environment variables:
    MEDISPHERE_MODE               "demo" (default, lightweight CPU synthetic) or "full"
    MEDISPHERE_DEMO_CORPUS_PATH   Override synthetic demo corpus JSON path
    MEDISPHERE_PATIENTS_DB        Override SQLite path for patient lookup
    MEDISPHERE_SEED_DEMO_PATIENTS "true" (default in demo) to seed 3 synthetic patients
    MEDISPHERE_ENABLE_LLM         "false" (default in demo) or "true" to call local Qwen
    MEDISPHERE_CORPUS_PATH        FULL mode PubMed abstracts JSON path
    MEDISPHERE_BM25_INDEX_PATH    FULL mode pickled BM25 index path
    MEDISPHERE_FAISS_INDEX_PATH   FULL mode FAISS index binary path
"""

import json
import logging
import os
import pickle
from pathlib import Path
from typing import Optional

from backend.main import create_app
from config import (
    BM25_INDEX_PATH,
    CORPUS_PATH,
    DEMO_CORPUS_PATH,
    FAISS_INDEX_PATH,
    MEDCPT_QUERY_MODEL,
    MEDCPT_RERANKER_MODEL,
    get_runtime_mode,
    is_env_flag_enabled,
)
from demo.demo_pipeline import DemoRAGPipeline
from patient_data.seed_synthetic_patients import seed_synthetic_patients


logger = logging.getLogger(__name__)


def create_demo_pipeline(
    *,
    corpus_path: Optional[Path] = None,
    seed_patients: Optional[bool] = None,
    enable_llm: Optional[bool] = None,
) -> DemoRAGPipeline:
    """Create the lightweight, CPU-only synthetic DEMO pipeline."""
    resolved_corpus = Path(corpus_path) if corpus_path is not None else DEMO_CORPUS_PATH
    if not resolved_corpus.exists():
        resolved_corpus = Path(os.getenv("MEDISPHERE_DEMO_CORPUS_PATH", str(DEMO_CORPUS_PATH)))

    should_seed = (
        seed_patients
        if seed_patients is not None
        else is_env_flag_enabled("MEDISPHERE_SEED_DEMO_PATIENTS", True)
    )
    if should_seed:
        try:
            db_target = seed_synthetic_patients()
            logger.info("DEMO mode: ensured synthetic demo patients exist at %s", db_target)
        except Exception as exc:
            logger.warning("DEMO mode: unable to seed synthetic patients DB cleanly: %s", exc)

    use_llm = (
        enable_llm
        if enable_llm is not None
        else is_env_flag_enabled("MEDISPHERE_ENABLE_LLM", False)
    )
    logger.warning(
        "Starting MEDISPHERE in DEMO mode using synthetic corpus (%s). "
        "Outputs are synthetic software demonstrations, NOT clinical evidence.",
        resolved_corpus,
    )
    return DemoRAGPipeline(corpus_path=resolved_corpus, enable_llm=use_llm)


def create_full_pipeline(
    *,
    corpus_path: Optional[Path] = None,
    bm25_path: Optional[Path] = None,
    faiss_path: Optional[Path] = None,
    query_model_name: str = MEDCPT_QUERY_MODEL,
    reranker_model_name: str = MEDCPT_RERANKER_MODEL,
):
    """Load the full PubMed + BM25 + FAISS + MedCPT + Qwen `MediRAGPipeline`."""
    resolved_corpus = Path(
        corpus_path
        if corpus_path is not None
        else os.getenv("MEDISPHERE_CORPUS_PATH", str(CORPUS_PATH))
    )
    resolved_bm25 = Path(
        bm25_path
        if bm25_path is not None
        else os.getenv("MEDISPHERE_BM25_INDEX_PATH", str(BM25_INDEX_PATH))
    )
    resolved_faiss = Path(
        faiss_path
        if faiss_path is not None
        else os.getenv("MEDISPHERE_FAISS_INDEX_PATH", str(FAISS_INDEX_PATH))
    )

    missing = [
        str(p)
        for p in (resolved_corpus, resolved_bm25, resolved_faiss)
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "FULL mode requires local PubMed corpus and prebuilt retrieval indexes, "
            f"missing: {', '.join(missing)}. Set MEDISPHERE_MODE=demo for lightweight startup."
        )

    import faiss
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    from pipeline import MediRAGPipeline

    with open(resolved_corpus, "r", encoding="utf-8") as f:
        corpus = json.load(f)
    with open(resolved_bm25, "rb") as f:
        bm25 = pickle.load(f)
    faiss_index = faiss.read_index(str(resolved_faiss))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    query_tokenizer = AutoTokenizer.from_pretrained(query_model_name)
    query_model = AutoModel.from_pretrained(query_model_name).to(device)
    query_model.eval()

    reranker_tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
    reranker_model = AutoModelForSequenceClassification.from_pretrained(reranker_model_name).to(device)
    reranker_model.eval()

    return MediRAGPipeline(
        bm25=bm25,
        query_tokenizer=query_tokenizer,
        query_model=query_model,
        faiss_index=faiss_index,
        reranker_tokenizer=reranker_tokenizer,
        reranker_model=reranker_model,
        corpus=corpus,
        device=device,
        candidate_k=10,
        top_k=5,
        evidence_threshold=5.0,
        min_evidence=2,
    )


def build_pipeline(mode: Optional[str] = None):
    """Build either the DEMO or FULL pipeline according to `mode` / `MEDISPHERE_MODE`."""
    resolved = get_runtime_mode(mode)
    if resolved == "full":
        return create_full_pipeline()
    return create_demo_pipeline()


def create_runtime_app(mode: Optional[str] = None):
    """Create the configured FastAPI application for the selected runtime mode."""
    return create_app(build_pipeline(mode))


app = create_runtime_app()
